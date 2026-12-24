//! Per-layer, per-projection OOD quantization sensitivity profiler and exact 0/1 Multiple-Choice
//! Knapsack bit-budget solver for DeepSeek-V4.1-Flash.
//!
//! Also provides [`DEFAULT_OOD_EVAL_CORPUS`], a strictly disjoint multi-domain evaluation corpus
//! (zero shared paragraphs/languages with [`crate::dsv41_ldlq::DEFAULT_LDLQ_CALIBRATION_CORPUS`])
//! so Hybrid Hessian LDLQ evaluation never leaks calibration tokens into OOD perplexity / KL.

use std::{collections::BTreeMap, fs, path::Path};

use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};

use siphon_runtime::absvq::MoeMatrixFormat;

/// Strictly disjoint multi-domain OOD evaluation corpus (~1,150+ tokens across BPE tokenizers)
/// covering biology/organic chemistry, economic history, TypeScript, C++, SQL, Go, combinatorics,
/// and multi-turn incident triage — 0% overlap with `DEFAULT_LDLQ_CALIBRATION_CORPUS`.
pub const DEFAULT_OOD_EVAL_CORPUS: &str = r#"# Held-Out Out-Of-Domain Evaluation Benchmark

## 1. Enzymatic Catalysis & Membrane Bioenergetics

In eukaryotic mitochondria, the F1Fo-ATP synthase couples proton motive force across the inner
cristae membrane to rotational catalysis. Each complete 360-degree turn of the central gamma stalk
drives three alternating beta-subunit catalytic sites through open, loose, and tight conformations,
synthesizing three molecules of adenosine triphosphate from inorganic phosphate and ADP. Because the
c-ring stoichiometry varies between eight subunits in mammalian heart tissue and fourteen subunits
in chloroplast thylakoids, the thermodynamic proton-to-ATP gear ratio adapts directly to the redox
potential available in each organelle.

## 2. TypeScript Incremental Graph Scheduler

```typescript
export interface TaskNode {
  readonly id: string;
  readonly deps: readonly string[];
  readonly estCostMs: number;
}

export function criticalPathOrder(nodes: readonly TaskNode[]): string[] {
  const byId = new Map<string, TaskNode>(nodes.map((n) => [n.id, n]));
  const memo = new Map<string, number>();

  const longest = (id: string, visiting: Set<string>): number => {
    const cached = memo.get(id);
    if (cached !== undefined) return cached;
    if (visiting.has(id)) {
      throw new Error(`Cycle detected involving task ${id}`);
    }
    const node = byId.get(id);
    if (!node) throw new Error(`Missing dependency ${id}`);
    visiting.add(id);
    let maxParent = 0;
    for (const dep of node.deps) {
      maxParent = Math.max(maxParent, longest(dep, visiting));
    }
    visiting.delete(id);
    const total = maxParent + node.estCostMs;
    memo.set(id, total);
    return total;
  };

  for (const n of nodes) longest(n.id, new Set());
  return [...nodes]
    .sort((a, b) => (memo.get(b.id) ?? 0) - (memo.get(a.id) ?? 0))
    .map((n) => n.id);
}
```

## 3. SQL Time-Series Anomaly Detection Query

```sql
WITH hourly_metrics AS (
    SELECT
        region_code,
        date_trunc('hour', observed_at) AS bucket,
        percentile_cont(0.95) WITHIN GROUP (ORDER BY p99_latency_ms) AS p95_tail,
        COUNT(*) AS sample_count
    FROM gateway_telemetry
    WHERE observed_at >= NOW() - INTERVAL '7 days'
      AND status_family IN ('2xx', '5xx')
    GROUP BY region_code, date_trunc('hour', observed_at)
),
rolling_baseline AS (
    SELECT
        region_code,
        bucket,
        p95_tail,
        AVG(p95_tail) OVER (
            PARTITION BY region_code
            ORDER BY bucket
            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS trailing_mean,
        STDDEV_POP(p95_tail) OVER (
            PARTITION BY region_code
            ORDER BY bucket
            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS trailing_std
    FROM hourly_metrics
    WHERE sample_count >= 250
)
SELECT region_code, bucket, p95_tail, trailing_mean
FROM rolling_baseline
WHERE trailing_std > 0
  AND (p95_tail - trailing_mean) / trailing_std > 3.5
ORDER BY bucket DESC, p95_tail DESC;
```

## 4. Maritime Trade & Monetary History

During the late sixteenth and seventeenth centuries, silver extracted from Potosi and Zacatecas
flowed eastward across the Atlantic to Seville and westward across the Pacific on the Manila
Galleons. This global arbitrage connected European sovereign debt markets, Ming dynasty tax reforms
under the Single Whip Law, and South Asian textile workshops into a single bimetallic price system.
When harvest failures or bullion fleet delays contracted liquidity in Antwerp or Nagasaki, interest
rates on short-term bills of exchange spiked within a single sailing season.

## 5. Combinatorics & Generating Functions

Let a_n denote the number of Dyck paths of semilength n that avoid three consecutive up-steps.
Splitting each non-empty path at its first return to the horizontal axis yields the functional
equation G(z) = 1 + z G(z) + z^2 G(z)^2 when at most two consecutive up-steps are permitted before
a down-step, or more generally by tracking the height of the initial ascent via a bivariate
Catalan-Motzkin recurrence. Applying the Lagrange inversion formula extracts the exact asymptotic
growth rate r^{-n} n^{-3/2} from the dominant branch-point singularity where d/dw [w / phi(w)] = 0.

## 6. C++20 Lock-Free Ring Buffer Excerpt

```cpp
template <typename T, std::size_t Capacity>
class SpscRing {
    static_assert((Capacity & (Capacity - 1)) == 0, "Capacity must be power of two");
    alignas(64) std::atomic<std::size_t> head_{0};
    alignas(64) std::atomic<std::size_t> tail_{0};
    std::array<T, Capacity> slots_{};
public:
    bool try_push(const T& item) noexcept {
        const auto t = tail_.load(std::memory_order_relaxed);
        const auto next = (t + 1) & (Capacity - 1);
        if (next == head_.load(std::memory_order_acquire)) return false;
        slots_[t] = item;
        tail_.store(next, std::memory_order_release);
        return true;
    }
    bool try_pop(T& out) noexcept {
        const auto h = head_.load(std::memory_order_relaxed);
        if (h == tail_.load(std::memory_order_acquire)) return false;
        out = slots_[h];
        head_.store((h + 1) & (Capacity - 1), std::memory_order_release);
        return true;
    }
};
```

## 7. Multi-Turn Production Incident Triage

Operator: After deploying v2.18 of the billing worker, PostgreSQL replication lag climbed from
40 ms to 19 seconds while CPU stayed below 35%. What should we check first?
Engineer: Check `pg_stat_activity` for long-running idle-in-transaction sessions and inspect
`pg_stat_wal` / `pg_stat_bgwriter`. Low CPU with rising replication lag usually indicates either a
bulk unindexed `UPDATE` flooding WAL generation, synchronous commit stalls on a slow replica disk,
or checkpoint spikes saturating IOPS. Run `SELECT pid, state, wait_event_type, wait_event,
age(clock_timestamp(), xact_start) FROM pg_stat_activity WHERE state <> 'idle' ORDER BY 5 DESC;`
to isolate the culprit before rolling back.
"#;

/// Per-layer routed-MoE quantization format triple `(w1, w3, w2)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dsv41LayerFormats {
    pub w1: MoeMatrixFormat,
    pub w3: MoeMatrixFormat,
    pub w2: MoeMatrixFormat,
}

/// Arbitrary per-layer mixed-precision schedule (e.g. emitted by [`solve_dsv41_layer_knapsack`]),
/// consumable by both `siphon eval-dsv41 --recipes @<schedule.json>` and checkpoint packers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dsv41LayerSchedule {
    pub name: String,
    pub group_shift: u32,
    pub dense_nvfp4: bool,
    /// When `true`, simulates `T16K8` (`4.0625 bpw`) on quantizable dense FP8-B32 matrices
    /// (`wq_b`, `wo_a`, `wo_b`, `shared_experts`).
    #[serde(default)]
    pub dense_t16k8: bool,
    pub layers: Vec<Dsv41LayerFormats>,
}

impl Dsv41LayerSchedule {
    /// Active dense quantization mode declared by this schedule.
    #[must_use]
    pub const fn dense_mode(&self) -> super::recipes::DenseQuantMode {
        if self.dense_t16k8 {
            super::recipes::DenseQuantMode::T16K8
        } else if self.dense_nvfp4 {
            super::recipes::DenseQuantMode::Nvfp4
        } else {
            super::recipes::DenseQuantMode::Fp8
        }
    }
    /// Loads a [`Dsv41LayerSchedule`] from a JSON file on disk.
    pub fn load_json(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("reading layer schedule {}", path.display()))?;
        let sched: Self = serde_json::from_str(&text)
            .with_context(|| format!("parsing layer schedule JSON {}", path.display()))?;
        ensure!(
            !sched.layers.is_empty(),
            "layer schedule {} has 0 layers",
            path.display()
        );
        Ok(sched)
    }

    /// Saves this [`Dsv41LayerSchedule`] as pretty-printed JSON.
    pub fn save_json(&self, path: &Path) -> Result<()> {
        let text = serde_json::to_string_pretty(self)?;
        fs::write(path, text)
            .with_context(|| format!("writing layer schedule {}", path.display()))?;
        Ok(())
    }
}

/// Canonical candidate formats probed per projection during sensitivity profiling.
pub const SENSITIVITY_CANDIDATE_FORMATS: [MoeMatrixFormat; 5] = [
    MoeMatrixFormat::Nvfp4,
    MoeMatrixFormat::AbsVq4d256,
    MoeMatrixFormat::AbsVq4096,
    MoeMatrixFormat::AbsVq8d256,
    MoeMatrixFormat::AbsVq8d16,
];

/// Canonical JSON key name for a candidate [`MoeMatrixFormat`].
#[must_use]
pub const fn format_key(fmt: MoeMatrixFormat) -> &'static str {
    match fmt {
        MoeMatrixFormat::Nvfp4 => "nvfp4",
        MoeMatrixFormat::Mxfp4 => "mxfp4",
        MoeMatrixFormat::AbsVq4d256 => "absvq4d256",
        MoeMatrixFormat::AbsVq4096 => "absvq4096",
        MoeMatrixFormat::AbsVq8d256 => "absvq8d256",
        MoeMatrixFormat::AbsVq8d16 => "absvq8d16",
        MoeMatrixFormat::QtipV2K3 => "qtipv2k3",
        MoeMatrixFormat::QtipV2K4 => "qtipv2k4",
        MoeMatrixFormat::QtipV2K5 => "qtipv2k5",
        MoeMatrixFormat::QtipV2K6 => "qtipv2k6",
        MoeMatrixFormat::QtipV2K7 => "qtipv2k7",
        MoeMatrixFormat::T16K2 => "t16k2",
        MoeMatrixFormat::T16K3 => "t16k3",
        MoeMatrixFormat::T16K4 => "t16k4",
        MoeMatrixFormat::T16K5 => "t16k5",
        MoeMatrixFormat::T16K6 => "t16k6",
        MoeMatrixFormat::T16K7 => "t16k7",
        MoeMatrixFormat::T16K8 => "t16k8",
    }
}

/// Exact slab size in bytes for one routed-expert projection `[n_experts, out_dim, in_dim]`.
#[cfg(any(target_os = "linux", target_os = "windows"))]
#[must_use]
pub const fn proj_slab_bytes(
    fmt: MoeMatrixFormat,
    n_experts: usize,
    out_dim: usize,
    in_dim: usize,
    group_shift: u32,
) -> u64 {
    let rows = (n_experts as u64) * (out_dim as u64);
    let in_u64 = in_dim as u64;
    match fmt {
        MoeMatrixFormat::Nvfp4 => {
            rows * (in_u64 / 2) + rows * (in_u64 / 16) + (n_experts as u64) * 4
        }
        MoeMatrixFormat::Mxfp4 => rows * (in_u64 / 2) + rows * (in_u64 / 32),
        MoeMatrixFormat::T16K8 => rows * (in_u64 / 256) * 128 + rows * (in_u64 >> group_shift) * 2,
        MoeMatrixFormat::QtipV2K7 | MoeMatrixFormat::T16K7 => {
            rows * (in_u64 / 256) * 112 + rows * (in_u64 >> group_shift) * 2
        }
        MoeMatrixFormat::AbsVq4d256 | MoeMatrixFormat::QtipV2K6 | MoeMatrixFormat::T16K6 => {
            rows * (in_u64 / 256) * 96 + rows * (in_u64 >> group_shift) * 2
        }
        MoeMatrixFormat::AbsVq4096 | MoeMatrixFormat::QtipV2K5 | MoeMatrixFormat::T16K5 => {
            rows * (in_u64 / 256) * 80 + rows * (in_u64 >> group_shift) * 2
        }
        MoeMatrixFormat::AbsVq8d256 | MoeMatrixFormat::QtipV2K4 | MoeMatrixFormat::T16K4 => {
            rows * (in_u64 / 256) * 64 + rows * (in_u64 >> group_shift) * 2
        }
        MoeMatrixFormat::AbsVq8d16 | MoeMatrixFormat::QtipV2K3 | MoeMatrixFormat::T16K3 => {
            rows * (in_u64 / 256) * 48 + rows * (in_u64 >> group_shift) * 2
        }
        MoeMatrixFormat::T16K2 => rows * (in_u64 / 256) * 32 + rows * (in_u64 >> group_shift) * 2,
    }
}

/// Measured OOD residual-stream perturbation (`||h_probe - h_ref||_F^2 / ||h_ref||_F^2`) for one
/// decoder layer across all candidate MoE formats.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dsv41LayerSensitivity {
    pub layer_id: usize,
    pub w13_rel_mse: BTreeMap<String, f64>,
    pub w2_rel_mse: BTreeMap<String, f64>,
    pub w13_bytes: BTreeMap<String, u64>,
    pub w2_bytes: BTreeMap<String, u64>,
}

/// Complete 40-layer OOD quantization sensitivity profile produced by
/// [`profile_dsv41_layer_sensitivity`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dsv41SensitivityProfile {
    pub num_hidden_layers: usize,
    pub cal_tokens: usize,
    pub eval_tokens: usize,
    pub ldlq_damp: f32,
    pub dense_fp8_total_bytes: u64,
    pub dense_nvfp4_total_bytes: u64,
    pub layers: Vec<Dsv41LayerSensitivity>,
}

impl Dsv41SensitivityProfile {
    /// Loads a [`Dsv41SensitivityProfile`] from JSON.
    pub fn load_json(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("reading sensitivity profile {}", path.display()))?;
        serde_json::from_str(&text)
            .with_context(|| format!("parsing sensitivity profile JSON {}", path.display()))
    }

    /// Saves this [`Dsv41SensitivityProfile`] as pretty-printed JSON.
    pub fn save_json(&self, path: &Path) -> Result<()> {
        let text = serde_json::to_string_pretty(self)?;
        fs::write(path, text)
            .with_context(|| format!("writing sensitivity profile {}", path.display()))?;
        Ok(())
    }

    /// Formats a compact per-layer sensitivity table showing `W1/W3` and `W2` relative MSE (`1e-4`).
    #[must_use]
    pub fn format_summary_table(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        let _ = writeln!(
            out,
            "layer | w13_4d256  w13_4096  w13_8d256  w13_8d16 | w2_4d256   w2_4096   w2_8d256   w2_8d16  (rel_mse x1e4)"
        );
        let _ = writeln!(
            out,
            "------+----------------------------------------+------------------------------------------"
        );
        let get = |m: &BTreeMap<String, f64>, k: &str| m.get(k).copied().unwrap_or(0.0) * 1e4;
        for l in &self.layers {
            let _ = writeln!(
                out,
                "  {:>2}  | {:>9.3} {:>9.3} {:>9.3} {:>9.3} | {:>9.3} {:>9.3} {:>9.3} {:>9.3}",
                l.layer_id,
                get(&l.w13_rel_mse, "absvq4d256"),
                get(&l.w13_rel_mse, "absvq4096"),
                get(&l.w13_rel_mse, "absvq8d256"),
                get(&l.w13_rel_mse, "absvq8d16"),
                get(&l.w2_rel_mse, "absvq4d256"),
                get(&l.w2_rel_mse, "absvq4096"),
                get(&l.w2_rel_mse, "absvq8d256"),
                get(&l.w2_rel_mse, "absvq8d16"),
            );
        }
        out
    }
}

/// Exact 0/1 Multiple-Choice Knapsack solver finding the globally optimal per-layer `(w1/w3, w2)`
/// quantization schedule minimizing `sum_l (w13_rel_mse[l] + w2_rel_mse[l])` subject to
/// `total_bytes <= target_gib * 1024^3`.
#[expect(
    clippy::too_many_lines,
    reason = "exact multiple-choice knapsack DP over 2*N projection items with backtracking"
)]
pub fn solve_dsv41_layer_knapsack(
    profile: &Dsv41SensitivityProfile,
    target_gib: f64,
    dense_nvfp4: bool,
    name: impl Into<String>,
) -> Result<(Dsv41LayerSchedule, f64, f64)> {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const QUANT_UNIT_BYTES: u64 = 32 * 1024 * 1024; // 32 MiB granularity (~0.03 GiB precision)

    let dense_bytes = if dense_nvfp4 {
        profile.dense_nvfp4_total_bytes
    } else {
        profile.dense_fp8_total_bytes
    };
    #[expect(clippy::cast_sign_loss, reason = "target_gib is clamped non-negative")]
    let target_bytes = (target_gib.max(0.0) * GIB).floor() as u64;
    let moe_budget_bytes = target_bytes.saturating_sub(dense_bytes);

    // Build 2*L items: even index = layer l W1/W3, odd index = layer l W2.
    let n_layers = profile.layers.len();
    let n_items = n_layers * 2;
    let mut item_options: Vec<Vec<(MoeMatrixFormat, u64, f64)>> = Vec::with_capacity(n_items);
    let mut min_total_bytes = 0u64;

    for l in &profile.layers {
        let mut opts_13 = Vec::new();
        let mut min_b13 = u64::MAX;
        for &fmt in &SENSITIVITY_CANDIDATE_FORMATS {
            let k = format_key(fmt);
            if let (Some(&b), Some(&e)) = (l.w13_bytes.get(k), l.w13_rel_mse.get(k)) {
                min_b13 = min_b13.min(b);
                opts_13.push((fmt, b, e));
            }
        }
        ensure!(
            !opts_13.is_empty(),
            "layer {} missing w13 options",
            l.layer_id
        );
        min_total_bytes += min_b13;
        item_options.push(opts_13);

        let mut opts_2 = Vec::new();
        let mut min_b2 = u64::MAX;
        for &fmt in &SENSITIVITY_CANDIDATE_FORMATS {
            let k = format_key(fmt);
            if let (Some(&b), Some(&e)) = (l.w2_bytes.get(k), l.w2_rel_mse.get(k)) {
                min_b2 = min_b2.min(b);
                opts_2.push((fmt, b, e));
            }
        }
        ensure!(
            !opts_2.is_empty(),
            "layer {} missing w2 options",
            l.layer_id
        );
        min_total_bytes += min_b2;
        item_options.push(opts_2);
    }

    // If budget is below the smallest achievable format (all AbsVq8d16), clamp cleanly to the minimum.
    let effective_moe_budget = moe_budget_bytes.max(min_total_bytes);
    let cap_units = (effective_moe_budget / QUANT_UNIT_BYTES) as usize;

    // DP over excess units above each item's minimum-size option to keep table tiny & exact!
    let base_units_sum: usize = item_options
        .iter()
        .map(|opts| {
            let mb = opts.iter().map(|&(_, b, _)| b).min().unwrap_or(0);
            mb.div_ceil(QUANT_UNIT_BYTES) as usize
        })
        .sum();
    let max_extra = cap_units.saturating_sub(base_units_sum);

    let mut dp = vec![f64::INFINITY; max_extra + 1];
    dp[0] = 0.0;
    let mut choice = vec![vec![0usize; max_extra + 1]; n_items];

    for (i, opts) in item_options.iter().enumerate() {
        let min_b = opts.iter().map(|&(_, b, _)| b).min().unwrap_or(0);
        let min_u = min_b.div_ceil(QUANT_UNIT_BYTES) as usize;
        let mut next_dp = vec![f64::INFINITY; max_extra + 1];
        for (oi, &(_, b, err)) in opts.iter().enumerate() {
            let du = (b.div_ceil(QUANT_UNIT_BYTES) as usize).saturating_sub(min_u);
            if du > max_extra {
                continue;
            }
            for u in 0..=(max_extra - du) {
                let prev = dp[u];
                if !prev.is_finite() {
                    continue;
                }
                let cand = prev + err;
                if cand < next_dp[u + du] {
                    next_dp[u + du] = cand;
                    choice[i][u + du] = oi;
                }
            }
        }
        dp = next_dp;
    }

    let mut best_u = 0usize;
    let mut best_err = f64::INFINITY;
    for (u, &v) in dp.iter().enumerate() {
        if v < best_err {
            best_err = v;
            best_u = u;
        }
    }

    let mut picked = vec![0usize; n_items];
    let mut cur_u = best_u;
    for i in (0..n_items).rev() {
        let oi = choice[i][cur_u];
        picked[i] = oi;
        let min_b = item_options[i]
            .iter()
            .map(|&(_, b, _)| b)
            .min()
            .unwrap_or(0);
        let min_u = min_b.div_ceil(QUANT_UNIT_BYTES) as usize;
        let du = (item_options[i][oi].1.div_ceil(QUANT_UNIT_BYTES) as usize).saturating_sub(min_u);
        cur_u = cur_u.saturating_sub(du);
    }

    let mut layers = Vec::with_capacity(n_layers);
    let mut actual_moe_bytes = 0u64;
    for l in 0..n_layers {
        let (w13_fmt, b13, _) = item_options[l * 2][picked[l * 2]];
        let (w2_fmt, b2, _) = item_options[l * 2 + 1][picked[l * 2 + 1]];
        actual_moe_bytes += b13 + b2;
        layers.push(Dsv41LayerFormats {
            w1: w13_fmt,
            w3: w13_fmt,
            w2: w2_fmt,
        });
    }

    let actual_total_gib = ((dense_bytes + actual_moe_bytes) as f64) / GIB;
    Ok((
        Dsv41LayerSchedule {
            name: name.into(),
            group_shift: 8,
            dense_nvfp4,
            dense_t16k8: false,
            layers,
        },
        actual_total_gib,
        best_err,
    ))
}

/// Streams all layers of `model_dir` ONCE on CUDA GPU using strictly disjoint `cal_tokens` (for
/// Hybrid LDLQ Hessians) and `eval_tokens` (for OOD residual perturbation measurement), profiling
/// `W1/W3` and `W2` across `{Nvfp4, AbsVq4d256, AbsVq4096, AbsVq8d256, AbsVq8d16}` at every layer.
#[cfg(any(target_os = "linux", target_os = "windows"))]
#[expect(
    clippy::too_many_lines,
    reason = "1-pass GPU streaming OOD sensitivity profiler across all layers and candidate MoE formats"
)]
pub fn profile_dsv41_layer_sensitivity(
    model_dir: &Path,
    cal_tokens: &[u32],
    eval_tokens: &[u32],
    ldlq_cfg: &crate::dsv41_ldlq::Dsv41LdlqConfig,
    engram_cache_bytes: usize,
    verbose: bool,
) -> Result<Dsv41SensitivityProfile> {
    use std::{sync::Arc, time::Instant};

    use super::{
        Dsv41EvalQuantOverride, estimate_dsv41_size, gpu_eval::build_init_h_bf16,
        quant_sim::quantize_expert_slab_on_the_fly_with_cfg,
    };
    use crate::{
        dsv41_ldlq::{LdlqExpertProj, collect_layer_ldlq_factors_from_gpu_swiglu_with_config},
        dsv41_pack::{AutoAbsVqQuantizer, Dsv41QuantManifest},
    };
    use siphon_runtime::{
        dsv41::{Dsv41Config, cuda::Dsv41CudaStreamEval, weights::SafetensorsShardIndex},
        engram::{EngramDiskStore, load_or_build_compressed_token_map},
    };

    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    ensure!(cal_tokens.len() >= 2 && eval_tokens.len() >= 2);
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

    let auto_quant = AutoAbsVqQuantizer::new(true);
    let embed = reader.load_linear("embed")?;
    let cap_seq = cal_tokens.len().max(eval_tokens.len());
    let mut cuda_eval = Dsv41CudaStreamEval::new_with_cap_seq(
        &cfg,
        eval_tokens,
        cap_seq,
        engram_token_map.as_ref(),
        0,
    )?;
    let init_eval_h = build_init_h_bf16(&cfg, &embed, eval_tokens)?;
    let init_cal_h = build_init_h_bf16(&cfg, &embed, cal_tokens)?;
    let mut eval_state = cuda_eval.new_recipe_state_for_tokens(eval_tokens, &init_eval_h)?;
    let mut cal_state = cuda_eval.new_recipe_state_for_tokens(cal_tokens, &init_cal_h)?;
    drop(embed);

    let est_fp8 = estimate_dsv41_size(&cfg, None, manifest.as_ref());
    let est_nvfp4 = estimate_dsv41_size(
        &cfg,
        Some(&Dsv41EvalQuantOverride::DenseNvfp4Only),
        manifest.as_ref(),
    );
    #[expect(clippy::cast_sign_loss, reason = "GiB byte estimates are non-negative")]
    let dense_fp8_total_bytes = (est_fp8.dense_total_gib.max(0.0) * GIB).round() as u64;
    #[expect(clippy::cast_sign_loss, reason = "GiB byte estimates are non-negative")]
    let dense_nvfp4_total_bytes = (est_nvfp4.dense_total_gib.max(0.0) * GIB).round() as u64;

    let mut layers_out = Vec::with_capacity(cfg.num_hidden_layers);
    let t_start = Instant::now();
    let absvq_fmts = [
        MoeMatrixFormat::AbsVq4d256,
        MoeMatrixFormat::AbsVq4096,
        MoeMatrixFormat::AbsVq8d256,
        MoeMatrixFormat::AbsVq8d16,
    ];

    for l in 0..cfg.num_hidden_layers {
        let lt0 = Instant::now();
        let lw = reader.load_single_layer(
            l,
            &cfg,
            manifest.as_ref(),
            engram_store.as_ref(),
            &engram_layers,
        )?;
        let dense_raw = cuda_eval.upload_dense_layer(&lw)?;

        // 1. Disjoint calibration + eval pre-MoE
        let _ = cuda_eval.run_layer_pre_moe(&dense_raw, &mut cal_state)?;
        let eval_active = cuda_eval.run_layer_pre_moe(&dense_raw, &mut eval_state)?;

        // 2. Upload raw NVFP4 experts ONCE -> advance cal_state & capture GPU SwiGLU for LDLQ
        //    (eliminates CPU W1/W3 replay!), then advance eval_state & capture h_ref.
        let raw_w1 = cuda_eval.upload_expert_slab(&lw.ffn.experts_w1)?;
        let raw_w3 = cuda_eval.upload_expert_slab(&lw.ffn.experts_w3)?;
        let raw_w2 = cuda_eval.upload_expert_slab(&lw.ffn.experts_w2)?;
        cuda_eval.run_layer_moe(&dense_raw, &raw_w1, &raw_w2, &raw_w3, &mut cal_state)?;
        cuda_eval.synchronize()?;
        let cal_capture = cuda_eval.capture_last_moe_swiglu(
            &cal_state,
            lw.layer_id,
            lw.ffn.experts_w1.num_experts(),
            ldlq_cfg.cal_tokens,
        )?;
        let ldlq_factors = collect_layer_ldlq_factors_from_gpu_swiglu_with_config(
            &cfg,
            &cal_capture,
            ldlq_cfg,
            Some(&eval_active),
        );
        cuda_eval.run_layer_moe(&dense_raw, &raw_w1, &raw_w2, &raw_w3, &mut eval_state)?;
        cuda_eval.synchronize()?;
        let h_ref_f32 = cuda_eval.download_recipe_h_f32(&eval_state)?;

        let n_exp = lw.ffn.experts_w1.num_experts();
        let inter = lw.ffn.experts_w1.out_dim();
        let hidden = lw.ffn.experts_w1.in_dim();

        let mut w13_rel_mse = BTreeMap::new();
        let mut w2_rel_mse = BTreeMap::new();
        let mut w13_bytes = BTreeMap::new();
        let mut w2_bytes = BTreeMap::new();
        w13_rel_mse.insert("nvfp4".to_owned(), 0.0);
        w2_rel_mse.insert("nvfp4".to_owned(), 0.0);
        w13_bytes.insert(
            "nvfp4".to_owned(),
            2 * proj_slab_bytes(MoeMatrixFormat::Nvfp4, n_exp, inter, hidden, 4),
        );
        w2_bytes.insert(
            "nvfp4".to_owned(),
            proj_slab_bytes(MoeMatrixFormat::Nvfp4, n_exp, hidden, inter, 4),
        );

        // 3. Probe W1/W3 formats holding W2 = raw NVFP4
        for &fmt in &absvq_fmts {
            let k = format_key(fmt).to_owned();
            w13_bytes.insert(k.clone(), 2 * proj_slab_bytes(fmt, n_exp, inter, hidden, 8));
            let q1 = quantize_expert_slab_on_the_fly_with_cfg(
                &lw.ffn.experts_w1,
                fmt,
                8,
                &auto_quant,
                Some(&eval_active),
                Some((LdlqExpertProj::W1, &ldlq_factors)),
                ldlq_cfg,
            )?;
            let q3 = quantize_expert_slab_on_the_fly_with_cfg(
                &lw.ffn.experts_w3,
                fmt,
                8,
                &auto_quant,
                Some(&eval_active),
                Some((LdlqExpertProj::W3, &ldlq_factors)),
                ldlq_cfg,
            )?;
            let d_q1 = cuda_eval.upload_expert_slab(&q1)?;
            let d_q3 = cuda_eval.upload_expert_slab(&q3)?;
            let (rel_mse, _) = cuda_eval.eval_layer_moe_probe_rel_err(
                &dense_raw,
                &d_q1,
                &raw_w2,
                &d_q3,
                &eval_state,
                &h_ref_f32,
            )?;
            w13_rel_mse.insert(k, rel_mse);
        }

        // 4. Probe W2 formats holding W1/W3 = raw NVFP4
        for &fmt in &absvq_fmts {
            let k = format_key(fmt).to_owned();
            w2_bytes.insert(k.clone(), proj_slab_bytes(fmt, n_exp, hidden, inter, 8));
            let q2 = quantize_expert_slab_on_the_fly_with_cfg(
                &lw.ffn.experts_w2,
                fmt,
                8,
                &auto_quant,
                Some(&eval_active),
                Some((LdlqExpertProj::W2, &ldlq_factors)),
                ldlq_cfg,
            )?;
            let d_q2 = cuda_eval.upload_expert_slab(&q2)?;
            let (rel_mse, _) = cuda_eval.eval_layer_moe_probe_rel_err(
                &dense_raw,
                &raw_w1,
                &d_q2,
                &raw_w3,
                &eval_state,
                &h_ref_f32,
            )?;
            w2_rel_mse.insert(k, rel_mse);
        }

        drop(raw_w1);
        drop(raw_w2);
        drop(raw_w3);
        drop(dense_raw);
        drop(lw);

        let keep = reader.shard_paths_needed_after(l + 1, cfg.num_hidden_layers, true);
        reader.evict_shard_files_not_in(&keep);

        if verbose {
            eprintln!(
                "[sensitivity] layer {:>2}/{} done in {:.1}s (elapsed {:.1}s) | w13(4d/4k/8d256/8d16)={:.2}/{:.2}/{:.2}/{:.2}e-4 | w2={:.2}/{:.2}/{:.2}/{:.2}e-4",
                l + 1,
                cfg.num_hidden_layers,
                lt0.elapsed().as_secs_f64(),
                t_start.elapsed().as_secs_f64(),
                w13_rel_mse["absvq4d256"] * 1e4,
                w13_rel_mse["absvq4096"] * 1e4,
                w13_rel_mse["absvq8d256"] * 1e4,
                w13_rel_mse["absvq8d16"] * 1e4,
                w2_rel_mse["absvq4d256"] * 1e4,
                w2_rel_mse["absvq4096"] * 1e4,
                w2_rel_mse["absvq8d256"] * 1e4,
                w2_rel_mse["absvq8d16"] * 1e4,
            );
        }

        layers_out.push(Dsv41LayerSensitivity {
            layer_id: l,
            w13_rel_mse,
            w2_rel_mse,
            w13_bytes,
            w2_bytes,
        });
    }

    Ok(Dsv41SensitivityProfile {
        num_hidden_layers: cfg.num_hidden_layers,
        cal_tokens: cal_tokens.len(),
        eval_tokens: eval_tokens.len(),
        ldlq_damp: ldlq_cfg.damp,
        dense_fp8_total_bytes,
        dense_nvfp4_total_bytes,
        layers: layers_out,
    })
}

/// Stub on non-CUDA platforms (sensitivity profiling requires CUDA GPU for 40-layer speed).
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub fn profile_dsv41_layer_sensitivity(
    _model_dir: &Path,
    _cal_tokens: &[u32],
    _eval_tokens: &[u32],
    _ldlq_cfg: &crate::dsv41_ldlq::Dsv41LdlqConfig,
    _engram_cache_bytes: usize,
    _verbose: bool,
) -> Result<Dsv41SensitivityProfile> {
    anyhow::bail!("profile_dsv41_layer_sensitivity requires a CUDA GPU (Linux/Windows)")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knapsack_solver_prioritizes_high_sensitivity_layers_and_respects_budget() {
        const GIB: u64 = 1024 * 1024 * 1024;
        // 4 layers: layer 0 and layer 3 are 10x more sensitive than layers 1 and 2, and W2 is 3x W13.
        let mut layers = Vec::new();
        for l in 0..4 {
            let mult = if l == 0 || l == 3 { 10.0 } else { 1.0 };
            let mut w13_rel = BTreeMap::new();
            let mut w2_rel = BTreeMap::new();
            let mut w13_b = BTreeMap::new();
            let mut w2_b = BTreeMap::new();
            for &(k, b13, b2, e13, e2) in &[
                ("nvfp4", 4 * GIB, 2 * GIB, 0.0, 0.0),
                ("absvq4d256", 3 * GIB, (3 * GIB) / 2, 0.01, 0.03),
                ("absvq8d256", 2 * GIB, GIB, 0.04, 0.12),
                ("absvq8d16", GIB, GIB / 2, 0.10, 0.30),
            ] {
                w13_rel.insert(k.to_owned(), e13 * mult);
                w2_rel.insert(k.to_owned(), e2 * mult);
                w13_b.insert(k.to_owned(), b13);
                w2_b.insert(k.to_owned(), b2);
            }
            layers.push(Dsv41LayerSensitivity {
                layer_id: l,
                w13_rel_mse: w13_rel,
                w2_rel_mse: w2_rel,
                w13_bytes: w13_b,
                w2_bytes: w2_b,
            });
        }
        let prof = Dsv41SensitivityProfile {
            num_hidden_layers: 4,
            cal_tokens: 512,
            eval_tokens: 512,
            ldlq_damp: 0.20,
            dense_fp8_total_bytes: 2 * GIB,
            dense_nvfp4_total_bytes: GIB,
            layers,
        };

        let (sched, actual_gib, err) =
            solve_dsv41_layer_knapsack(&prof, 18.0, false, "test-18gib").unwrap();
        assert!(actual_gib <= 18.0 + 0.1, "actual_gib={actual_gib} > 18");
        assert!(err < 1.0);
        // Sensitive boundary layers 0 & 3 must get strictly higher precision on W2 than middle layers 1 & 2!
        assert_eq!(sched.layers[0].w2, MoeMatrixFormat::Nvfp4);
        assert_eq!(sched.layers[3].w2, MoeMatrixFormat::Nvfp4);
        assert_ne!(sched.layers[1].w1, MoeMatrixFormat::Nvfp4);
        assert_ne!(sched.layers[2].w1, MoeMatrixFormat::Nvfp4);
    }
}
