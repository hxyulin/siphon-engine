//! Compatibility adapters bridging DeepSeek-V4.1 checkpoint types onto the generic
//! [`crate::moe_cache`] zero-copy `T16` store, telemetry, and slot budget planner.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::Result;
use cudarc::driver::CudaStream;

use super::Dsv41CudaOptions;
use crate::dsv41::quant_manifest::{Dsv41LayerQuantSpec, Dsv41QuantManifest};
use crate::dsv41::weights::SafetensorsShardIndex;
use crate::dsv41::{Dsv41Config, Dsv41ExpertWeight, Dsv41LayerWeights};
use crate::moe_cache::t16_store::{
    ExpertShardReader, ExpertTensorLoc, ExpertTensorSpec, T16MmapPool, T16WeightStore,
    t16_expert_strides, u16_slice_to_le_bytes,
};
use crate::moe_cache::{
    LayerExpertQuantSpec, MoeCacheStats, MoeLayerGeometry, plan_layer_expert_slots,
};

const AUTO_RESERVE_BYTES_LARGE_GPU: u64 = 1792 * 1024 * 1024;
const LARGE_GPU_VRAM_THRESHOLD: u64 = 20 * 1024 * 1024 * 1024;

// ---------------------------------------------------------------------------
// 1. Public Hybrid Telemetry (Adapter over MoeCacheStats)
// ---------------------------------------------------------------------------

/// Aggregated residency and hit-rate telemetry for Hybrid GPU+CPU `T16` MoE layers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Dsv41HybridMoeStats {
    pub num_hybrid_layers: usize,
    pub slots_per_layer_min: usize,
    pub slots_per_layer_max: usize,
    pub total_experts_per_layer: usize,
    pub gpu_cache_bytes: u64,
    pub host_store_bytes: u64,
    pub total_expert_calls: u64,
    pub gpu_hits: u64,
    pub cpu_misses: u64,
    pub prefetch_launched: u64,
    pub prefetch_hits: u64,
    pub promotions: u64,
}

impl From<Dsv41HybridMoeStats> for MoeCacheStats {
    fn from(s: Dsv41HybridMoeStats) -> Self {
        Self {
            num_layers: s.num_hybrid_layers,
            slots_per_layer_min: s.slots_per_layer_min,
            slots_per_layer_max: s.slots_per_layer_max,
            total_slots: s.num_hybrid_layers * s.slots_per_layer_min,
            total_experts: s.num_hybrid_layers * s.total_experts_per_layer,
            total_experts_per_layer: s.total_experts_per_layer,
            device_cache_bytes: s.gpu_cache_bytes,
            backing_store_bytes: s.host_store_bytes,
            total_expert_calls: s.total_expert_calls,
            hits: s.gpu_hits,
            misses: s.cpu_misses,
            prefetch_launched: s.prefetch_launched,
            prefetch_hits: s.prefetch_hits,
            promotions: s.promotions,
            evictions: 0,
            bytes_read: 0,
            io_wait_ns: 0,
        }
    }
}

impl From<MoeCacheStats> for Dsv41HybridMoeStats {
    fn from(s: MoeCacheStats) -> Self {
        Self {
            num_hybrid_layers: s.num_layers,
            slots_per_layer_min: s.slots_per_layer_min,
            slots_per_layer_max: s.slots_per_layer_max,
            total_experts_per_layer: s.total_experts_per_layer,
            gpu_cache_bytes: s.device_cache_bytes,
            host_store_bytes: s.backing_store_bytes,
            total_expert_calls: s.total_expert_calls,
            gpu_hits: s.hits,
            cpu_misses: s.misses,
            prefetch_launched: s.prefetch_launched,
            prefetch_hits: s.prefetch_hits,
            promotions: s.promotions,
        }
    }
}

impl Dsv41HybridMoeStats {
    /// Converts to the unified [`MoeCacheStats`] representation.
    #[must_use]
    pub fn to_moe_cache_stats(self) -> MoeCacheStats {
        MoeCacheStats::from(self)
    }

    /// Fraction of routed expert invocations served from GPU VRAM (`0.0..=1.0`).
    #[must_use]
    pub fn gpu_hit_rate(&self) -> f64 {
        if self.total_expert_calls == 0 {
            0.0
        } else {
            self.gpu_hits as f64 / self.total_expert_calls as f64
        }
    }

    /// Fraction of launched Rung-0 lookahead prefetches that resulted in a GPU cache hit.
    #[must_use]
    pub fn prefetch_hit_rate(&self) -> f64 {
        if self.prefetch_launched == 0 {
            0.0
        } else {
            self.prefetch_hits as f64 / self.prefetch_launched as f64
        }
    }

    /// Formats a concise single-line `[dsv41-hybrid]` summary.
    #[must_use]
    pub fn format_summary(&self) -> String {
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        let slots_str = if self.slots_per_layer_min == self.slots_per_layer_max {
            format!(
                "{}/{}",
                self.slots_per_layer_min, self.total_experts_per_layer
            )
        } else {
            format!(
                "{}..{}/{}",
                self.slots_per_layer_min, self.slots_per_layer_max, self.total_experts_per_layer
            )
        };
        if self.total_expert_calls == 0 {
            format!(
                "[dsv41-hybrid] layers={} slots/layer={slots_str} | GPU cache={:.2} GiB | Host store={:.2} GiB",
                self.num_hybrid_layers,
                self.gpu_cache_bytes as f64 / GIB,
                self.host_store_bytes as f64 / GIB,
            )
        } else {
            let miss_pct = 100.0 * (self.cpu_misses as f64 / self.total_expert_calls as f64);
            format!(
                "[dsv41-hybrid] layers={} slots/layer={slots_str} | GPU cache={:.2} GiB | Host store={:.2} GiB | calls={} gpu_hit={:.1}% cpu_miss={:.1}% prefetch_hit={:.1}% ({}/{}) promotions={}",
                self.num_hybrid_layers,
                self.gpu_cache_bytes as f64 / GIB,
                self.host_store_bytes as f64 / GIB,
                self.total_expert_calls,
                100.0 * self.gpu_hit_rate(),
                miss_pct,
                100.0 * self.prefetch_hit_rate(),
                self.prefetch_hits,
                self.prefetch_launched,
                self.promotions,
            )
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Thin Compatibility Aliases & Adapters over moe_cache::t16_store
// ---------------------------------------------------------------------------

impl ExpertShardReader for SafetensorsShardIndex {
    fn tensor_loc(&self, name: &str) -> Result<ExpertTensorLoc> {
        let loc = self.tensor_loc(name)?;
        Ok(ExpertTensorLoc {
            shard_path: loc.shard_path.clone(),
            dtype: loc.dtype.clone(),
            abs_offset: loc.abs_offset,
            byte_len: loc.byte_len,
        })
    }
}

/// Shared file/`mmap` registry delegated directly to [`T16MmapPool`].
pub(super) type HostT16MmapPool = T16MmapPool;

/// Per-layer host `T16` store delegated directly to [`T16WeightStore`].
pub(super) type HostT16LayerStore = T16WeightStore;

struct InMemoryT16Ref<'a> {
    k_bits: u32,
    group_shift: u32,
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
    codes: &'a [u8],
    scales: &'a [u16],
}

fn extract_in_memory_t16(w: &Dsv41ExpertWeight) -> Option<InMemoryT16Ref<'_>> {
    macro_rules! arm {
        ($k:expr, $c:expr, $s:expr, $ne:expr, $od:expr, $id:expr, $gs:expr) => {
            Some(InMemoryT16Ref {
                k_bits: $k,
                group_shift: *$gs,
                num_experts: *$ne,
                out_dim: *$od,
                in_dim: *$id,
                codes: $c,
                scales: $s,
            })
        };
    }
    match w {
        Dsv41ExpertWeight::T16K2 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        } => arm!(2, codes, scales, num_experts, out_dim, in_dim, group_shift),
        Dsv41ExpertWeight::T16K3 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        } => arm!(3, codes, scales, num_experts, out_dim, in_dim, group_shift),
        Dsv41ExpertWeight::T16K4 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        } => arm!(4, codes, scales, num_experts, out_dim, in_dim, group_shift),
        Dsv41ExpertWeight::T16K5 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        } => arm!(5, codes, scales, num_experts, out_dim, in_dim, group_shift),
        Dsv41ExpertWeight::T16K6 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        } => arm!(6, codes, scales, num_experts, out_dim, in_dim, group_shift),
        Dsv41ExpertWeight::T16K7 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        } => arm!(7, codes, scales, num_experts, out_dim, in_dim, group_shift),
        Dsv41ExpertWeight::T16K8 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        } => arm!(8, codes, scales, num_experts, out_dim, in_dim, group_shift),
        _ => None,
    }
}

/// Opens a zero-copy [`T16WeightStore`] from a DeepSeek-V4.1 [`SafetensorsShardIndex`] +
/// [`Dsv41LayerQuantSpec`].
pub(super) fn open_dsv41_t16_store_from_reader(
    reader: &SafetensorsShardIndex,
    mmap_pool: &mut HostT16MmapPool,
    prefix: &str,
    spec: &Dsv41LayerQuantSpec,
    num_experts: usize,
    d: usize,
    inter: usize,
) -> Result<Option<HostT16LayerStore>> {
    let (Some(w1_k), Some(w3_k), Some(w2_k)) = (
        spec.w1.t16_k_bits(),
        spec.w3.t16_k_bits(),
        spec.w2.t16_k_bits(),
    ) else {
        return Ok(None);
    };
    let t_spec = ExpertTensorSpec {
        w1_k,
        w3_k,
        w2_k,
        group_shift: spec.effective_group_shift(spec.w1),
        geometry: MoeLayerGeometry {
            num_experts,
            hidden: d,
            inter,
        },
    };
    T16WeightStore::from_reader(reader, mmap_pool, prefix, t_spec)
}

/// Builds an owned [`T16WeightStore`] from in-memory [`Dsv41ExpertWeight`]s (for synthetic tests).
pub(super) fn build_dsv41_t16_store_in_memory(
    w1: &Dsv41ExpertWeight,
    w2: &Dsv41ExpertWeight,
    w3: &Dsv41ExpertWeight,
    d: usize,
    inter: usize,
) -> Result<Option<HostT16LayerStore>> {
    let (Some(r1), Some(r2), Some(r3)) = (
        extract_in_memory_t16(w1),
        extract_in_memory_t16(w2),
        extract_in_memory_t16(w3),
    ) else {
        return Ok(None);
    };
    let n = r1.num_experts;
    if r1.group_shift != r2.group_shift
        || r1.group_shift != r3.group_shift
        || n != r2.num_experts
        || n != r3.num_experts
        || r1.out_dim != inter
        || r1.in_dim != d
        || r3.out_dim != inter
        || r3.in_dim != d
        || r2.out_dim != d
        || r2.in_dim != inter
    {
        return Ok(None);
    }
    if t16_expert_strides(r1.k_bits, r3.k_bits, r2.k_bits, r1.group_shift, d, inter).is_none() {
        return Ok(None);
    }
    let spec = ExpertTensorSpec {
        w1_k: r1.k_bits,
        w3_k: r3.k_bits,
        w2_k: r2.k_bits,
        group_shift: r1.group_shift,
        geometry: MoeLayerGeometry {
            num_experts: n,
            hidden: d,
            inter,
        },
    };
    Ok(Some(T16WeightStore::from_raw_parts(
        spec,
        r1.codes.to_vec(),
        u16_slice_to_le_bytes(r1.scales),
        r3.codes.to_vec(),
        u16_slice_to_le_bytes(r3.scales),
        r2.codes.to_vec(),
        u16_slice_to_le_bytes(r2.scales),
    )?))
}

// ---------------------------------------------------------------------------
// 3. Auto-Sizing Planner (Delegates to moe_cache::plan_layer_expert_slots)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
pub(super) struct HybridSlotPlan {
    pub(super) slots_by_layer: BTreeMap<usize, usize>,
}

impl HybridSlotPlan {
    #[inline]
    pub(super) fn slots_for(&self, layer_id: usize) -> Option<usize> {
        self.slots_by_layer.get(&layer_id).copied()
    }
}

fn plan_from_budget(
    eligible: &[LayerExpertQuantSpec],
    budget: u64,
) -> (HybridSlotPlan, usize, usize, u64) {
    let slots_by_layer = plan_layer_expert_slots(budget, eligible);
    let mut min_slots = usize::MAX;
    let mut max_slots = 0usize;
    let mut cache_bytes = 0u64;
    for l in eligible {
        if let Some(&slots) = slots_by_layer.get(&l.layer_id) {
            min_slots = min_slots.min(slots);
            max_slots = max_slots.max(slots);
            cache_bytes += (slots as u64) * (l.bytes_per_expert as u64);
        }
    }
    (
        HybridSlotPlan { slots_by_layer },
        min_slots,
        max_slots,
        cache_bytes,
    )
}

fn sum_stage_dense_bytes(
    reader: &SafetensorsShardIndex,
    stage_start: usize,
    stage_end: usize,
    cfg: &Dsv41Config,
    options: Dsv41CudaOptions,
) -> u64 {
    let (is_first, is_last) = (stage_start == 0, stage_end == cfg.num_hidden_layers);
    let reserve_mtp = is_last
        && options.reserve_dspark_vram
        && cfg.dspark_block_size > 0
        && cfg.num_nextn_predict_layers > 0;
    let mut dense_bytes = 0u64;
    let mut has_mtp_tensors = false;
    for (name, loc) in &reader.tensors {
        if let Some(rest) = name.strip_prefix("layers.") {
            if let Some((num_str, tail)) = rest.split_once('.')
                && let Ok(lid) = num_str.parse::<usize>()
                && lid >= stage_start
                && lid < stage_end
                && !tail.starts_with("ffn.experts.")
                && !tail.starts_with("engram.embed.")
            {
                dense_bytes += loc.byte_len as u64;
            }
        } else if reserve_mtp && name.starts_with("mtp.") {
            has_mtp_tensors = true;
            dense_bytes += if options.int8_lm_head && name.ends_with("markov_head.head.weight") {
                (loc.byte_len / 2) as u64
            } else {
                loc.byte_len as u64
            };
        } else if is_last && name.starts_with("norm.") {
            dense_bytes += loc.byte_len as u64;
        } else if is_last && name.starts_with("head.") {
            dense_bytes += if options.int8_lm_head {
                (loc.byte_len / 2) as u64
            } else {
                loc.byte_len as u64
            };
        } else if (is_first || is_last) && !options.host_embed && name.starts_with("embed.") {
            dense_bytes += loc.byte_len as u64;
        }
    }
    if has_mtp_tensors {
        dense_bytes = dense_bytes.saturating_add(64 * 1024 * 1024);
    }
    dense_bytes
}

/// Computes the per-layer hybrid slot plan from checkpoint headers + live `cuMemGetInfo_v2`.
pub(super) fn plan_hybrid_slots_from_reader(
    stream: &Arc<CudaStream>,
    reader: &SafetensorsShardIndex,
    stage_start: usize,
    stage_end: usize,
    cfg: &Dsv41Config,
    manifest: Option<&Dsv41QuantManifest>,
    options: Dsv41CudaOptions,
) -> HybridSlotPlan {
    let Some(m) = manifest else {
        return HybridSlotPlan::default();
    };
    let (d, inter) = (cfg.hidden_size, cfg.moe_intermediate_size);
    let mut eligible: Vec<LayerExpertQuantSpec> = Vec::new();
    let mut total_routed_bytes = 0u64;
    for l in stage_start..stage_end {
        if let Some(spec) = m.layers.get(&l)
            && let (Some(k1), Some(k3), Some(k2)) = (
                spec.w1.t16_k_bits(),
                spec.w3.t16_k_bits(),
                spec.w2.t16_k_bits(),
            )
            && let Some(strides) = t16_expert_strides(k1, k3, k2, spec.group_shift, d, inter)
        {
            let bpe: usize = strides.iter().sum();
            let (n_exp, top_k) = cfg.moe_counts_for_layer(l);
            if n_exp > 1 {
                eligible.push(LayerExpertQuantSpec {
                    layer_id: l,
                    geometry: MoeLayerGeometry {
                        num_experts: n_exp,
                        hidden: d,
                        inter,
                    },
                    top_k,
                    bytes_per_expert: bpe,
                });
                total_routed_bytes += (n_exp as u64) * (bpe as u64);
            }
        }
    }
    if eligible.is_empty() || options.hybrid_moe_vram_bytes == Some(0) {
        return HybridSlotPlan::default();
    }
    if let Some(cap) = options.hybrid_expert_slots {
        let mut plan = HybridSlotPlan::default();
        if cap > 0 {
            for l in &eligible {
                if cap < l.geometry.num_experts {
                    plan.slots_by_layer.insert(l.layer_id, cap);
                }
            }
        }
        return plan;
    }

    let dense_bytes = sum_stage_dense_bytes(reader, stage_start, stage_end, cfg, options);
    let (free_usize, total_usize) = stream.context().mem_get_info().unwrap_or((0, 0));
    let (free_vram, total_vram) = (free_usize as u64, total_usize as u64);
    let base_reserve = if total_vram >= LARGE_GPU_VRAM_THRESHOLD {
        AUTO_RESERVE_BYTES_LARGE_GPU
    } else {
        free_vram / 8
    };
    let reserve_bytes = base_reserve.saturating_add(options.extra_vram_reserve_bytes);
    let expert_budget = if let Some(explicit) = options.hybrid_moe_vram_bytes {
        explicit
    } else {
        let full_needed = dense_bytes
            .saturating_add(total_routed_bytes)
            .saturating_add(reserve_bytes);
        let free_88 = (free_vram / 100) * 88;
        if free_vram == 0 || full_needed <= free_88 {
            return HybridSlotPlan::default();
        }
        let free_93 = (free_vram / 100) * 93;
        free_vram
            .saturating_sub(dense_bytes)
            .saturating_sub(reserve_bytes)
            .min(
                free_93
                    .saturating_sub(dense_bytes)
                    .saturating_sub(options.extra_vram_reserve_bytes),
            )
    };

    let (plan, min_slots, max_slots, cache_bytes) = plan_from_budget(&eligible, expert_budget);
    if !plan.slots_by_layer.is_empty() {
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        eprintln!(
            "[dsv41-hybrid] enabled for {} T16 layers | free_vram={:.2} GiB dense={:.2} GiB reserve={:.2} GiB budget={:.2} GiB -> slots={min_slots}..{max_slots} (GPU cache={:.2} GiB, host mmap={:.2} GiB, prefetch={})",
            plan.slots_by_layer.len(),
            free_vram as f64 / GIB,
            dense_bytes as f64 / GIB,
            reserve_bytes as f64 / GIB,
            expert_budget as f64 / GIB,
            cache_bytes as f64 / GIB,
            total_routed_bytes as f64 / GIB,
            options.hybrid_prefetch,
        );
    }
    plan
}

/// Computes the per-layer hybrid slot plan for in-memory synthetic weights (`new_with_options`).
pub(super) fn plan_hybrid_slots_in_memory(
    cfg: &Dsv41Config,
    layers: &[Dsv41LayerWeights],
    options: Dsv41CudaOptions,
) -> HybridSlotPlan {
    let (d, inter) = (cfg.hidden_size, cfg.moe_intermediate_size);
    let mut eligible: Vec<LayerExpertQuantSpec> = Vec::new();
    for lw in layers {
        if let (Some(r1), Some(r2), Some(r3)) = (
            extract_in_memory_t16(&lw.ffn.experts_w1),
            extract_in_memory_t16(&lw.ffn.experts_w2),
            extract_in_memory_t16(&lw.ffn.experts_w3),
        ) && r1.group_shift == r2.group_shift
            && r1.group_shift == r3.group_shift
            && r1.num_experts == r2.num_experts
            && r1.num_experts == r3.num_experts
            && r1.num_experts > 1
            && r1.out_dim == inter
            && r1.in_dim == d
            && r3.out_dim == inter
            && r3.in_dim == d
            && r2.out_dim == d
            && r2.in_dim == inter
            && let Some(strides) =
                t16_expert_strides(r1.k_bits, r3.k_bits, r2.k_bits, r1.group_shift, d, inter)
        {
            let (_, top_k) = cfg.moe_counts_for_layer(lw.layer_id);
            eligible.push(LayerExpertQuantSpec {
                layer_id: lw.layer_id,
                geometry: MoeLayerGeometry {
                    num_experts: r1.num_experts,
                    hidden: d,
                    inter,
                },
                top_k,
                bytes_per_expert: strides.iter().sum(),
            });
        }
    }
    if eligible.is_empty() {
        return HybridSlotPlan::default();
    }
    if let Some(cap) = options.hybrid_expert_slots {
        let mut plan = HybridSlotPlan::default();
        if cap > 0 {
            for l in &eligible {
                if cap < l.geometry.num_experts {
                    plan.slots_by_layer.insert(l.layer_id, cap);
                }
            }
        }
        return plan;
    }
    if let Some(budget) = options.hybrid_moe_vram_bytes
        && budget > 0
    {
        return plan_from_budget(&eligible, budget).0;
    }
    HybridSlotPlan::default()
}
