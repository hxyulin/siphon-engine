//! Shared GPU SLRU cache + hybrid AVX-512 CPU miss executor for host-offloaded 3D stacked
//! symmetric INT4-G128 MoE experts (e.g. `tencent/Hy4.1-flash-INT4`: 41 layers × 512 experts =
//! 71.35 GiB host-mmap'd).
//!
//! Uses Siphon's BFS-verified [`ExpertSlruTracker`] over a single unified VRAM pool across all
//! offloaded MoE layers (`global_id = local_layer * num_experts + expert_id`):
//! - **VRAM hits (~75–85%)**: dispatched directly to canonical Laminar GPU kernels
//!   (`laminar_moe_int4_g128_gate_up_swiglu_bf16`, `laminar_moe_int4_g128_down_combine_bf16`).
//! - **Host DDR5 misses (~15–25%)**: executed concurrently on [`Hy41CpuInt4MoePool`] (16-core
//!   AVX-512 at ~70 GB/s DDR5) in parallel with GPU hits + shared expert, avoiding PCIe HtoD
//!   stalls on cold one-off misses and promoting recurring hot experts (`miss_hits >= 2` or
//!   initial empty-slot warmup) into the VRAM SLRU slab.

use std::time::Instant;

use anyhow::{Result, ensure};

use super::{
    driver::DeviceDriver,
    hy41_cpu_moe::{CpuMissExpert, Hy41CpuInt4MoePool},
};
use crate::{
    linear_weights::{
        DeviceBuffer, GenericFfnWeights, GenericLayerWeights, HostSlabBytes, StackedExpertWeights,
    },
    moe_cache::{ExpertSlruTracker, MoeCacheStats},
};

/// Default VRAM headroom reserved when auto-sizing the INT4-G128 expert SLRU cache (`3.0 GiB`).
const DEFAULT_VRAM_HEADROOM_BYTES: usize = 3 * 1024 * 1024 * 1024;
/// Default fallback SLRU cache budget when the driver does not report free VRAM (`2.0 GiB`).
const DEFAULT_FALLBACK_CACHE_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// Default consecutive miss threshold before promoting a cold expert into a full VRAM SLRU cache.
const DEFAULT_PROMOTE_HITS: u16 = 4;
/// Default max decode promotions per layer per step to keep tail latency smooth.
const DEFAULT_MAX_PROMOTE_PER_LAYER: usize = 1;
/// Default max empty-slot warmup promotions per layer during prefill (`n_toks > 8`).
const DEFAULT_PREFILL_WARMUP_PER_LAYER: usize = 134;

/// Partitioned hybrid GPU+CPU execution plan for one MoE layer step.
pub(super) struct HybridMoePlan {
    /// Little-endian `u32` `[n_toks * top_k]` GPU slot IDs (`cap_slots` sentinel for CPU misses).
    pub(super) gpu_topk_ids_le: Vec<u8>,
    /// Little-endian `f32` `[n_toks * top_k]` weights (`0.0` for CPU misses).
    pub(super) gpu_topk_weights_le: Vec<u8>,
    /// Whether at least one routed expert hit resident GPU VRAM.
    pub(super) has_gpu_hits: bool,
    /// Cold-miss experts to evaluate concurrently on the AVX-512 CPU pool.
    pub(super) cpu_misses: Vec<CpuMissExpert>,
    /// Local expert IDs selected for VRAM SLRU promotion after this step.
    pub(super) promote_after: Vec<usize>,
    /// Tracker tick at which hits were pinned for this step.
    pub(super) pin_tick: u64,
}

/// Shared GPU SLRU expert slab + persistent AVX-512 CPU miss pool for host-offloaded
/// `Int4G128HostOffloaded` MoE layers.
pub(super) struct Int4G128ExpertSlruCache<B> {
    num_layers: usize,
    num_experts_per_layer: usize,
    cap_slots: usize,
    filled_slots: usize,
    gu_packed_expert_bytes: usize,
    gu_scales_expert_bytes: usize,
    dn_packed_expert_bytes: usize,
    dn_scales_expert_bytes: usize,
    gu_packed: B,
    gu_scales: B,
    dn_packed: B,
    dn_scales: B,
    tracker: ExpertSlruTracker,
    stats: MoeCacheStats,
    cpu_pool: Hy41CpuInt4MoePool,
    hybrid_cpu: bool,
    promote_hits: u16,
    max_promote_per_layer: usize,
    prefill_warmup_per_layer: usize,
    cpu_miss_experts: u64,
    cpu_miss_ns: u64,
}

impl<B: DeviceBuffer> Int4G128ExpertSlruCache<B> {
    /// Inspects `layers` for `StackedExpertWeights::Int4G128HostOffloaded` and allocates a single
    /// unified GPU SLRU expert cache sized from `SIPHON_HY41_EXPERT_CACHE_MIB` or free VRAM.
    #[expect(
        clippy::too_many_lines,
        reason = "inspects offloaded Int4G128 MoE geometry, computes VRAM budget, and allocates 4 cache slabs"
    )]
    pub(super) fn try_new<D: DeviceDriver<Buf = B>>(
        driver: &D,
        layers: &[GenericLayerWeights<B>],
        max_top_k: usize,
    ) -> Result<Option<Self>> {
        let mut geom: Option<(usize, usize, usize, usize)> = None;
        let mut offloaded_layers = 0usize;
        let mut backing_bytes = 0u64;

        for lw in layers {
            let Some(GenericFfnWeights::Moe(ref mw)) = lw.ffn else {
                continue;
            };
            if let (
                StackedExpertWeights::Int4G128HostOffloaded {
                    num_experts,
                    out_dim: gu_out,
                    in_dim: exp_in,
                    w_packed: gu_p,
                    scales: gu_s,
                },
                StackedExpertWeights::Int4G128HostOffloaded {
                    num_experts: dn_e,
                    out_dim: dn_out,
                    in_dim: inter,
                    w_packed: dn_p,
                    scales: dn_s,
                },
            ) = (&mw.expert_up_slab, &mw.expert_down_slab)
            {
                ensure!(
                    num_experts == dn_e && *gu_out == 2 * *inter && *dn_out == *exp_in,
                    "mismatched Int4G128HostOffloaded geometry: gu=({num_experts},{gu_out},{exp_in}) dn=({dn_e},{dn_out},{inter})"
                );
                let g = (*num_experts, *exp_in, *inter, layers.len());
                if let Some(prev) = geom {
                    ensure!(
                        prev == g,
                        "heterogeneous Int4G128HostOffloaded layer geometries not supported: {prev:?} vs {g:?}"
                    );
                } else {
                    geom = Some(g);
                }
                offloaded_layers += 1;
                backing_bytes = backing_bytes
                    .saturating_add(gu_p.len() as u64)
                    .saturating_add(gu_s.len() as u64)
                    .saturating_add(dn_p.len() as u64)
                    .saturating_add(dn_s.len() as u64);
            }
        }

        let Some((num_experts_per_layer, exp_in_dim, inter_dim, num_layers)) = geom else {
            return Ok(None);
        };

        let gu_k_words = exp_in_dim.div_ceil(8);
        let gu_k_groups = exp_in_dim.div_ceil(128);
        let dn_k_words = inter_dim.div_ceil(8);
        let dn_k_groups = inter_dim.div_ceil(128);

        let gu_packed_expert_bytes = (2 * inter_dim) * gu_k_words * 4;
        let gu_scales_expert_bytes = (2 * inter_dim) * gu_k_groups * 2;
        let dn_packed_expert_bytes = exp_in_dim * dn_k_words * 4;
        let dn_scales_expert_bytes = exp_in_dim * dn_k_groups * 2;
        let bytes_per_expert = gu_packed_expert_bytes
            + gu_scales_expert_bytes
            + dn_packed_expert_bytes
            + dn_scales_expert_bytes;

        let total_global_experts = num_layers * num_experts_per_layer;
        let budget_bytes = if let Some(mib) = std::env::var("SIPHON_HY41_EXPERT_CACHE_MIB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
        {
            mib.saturating_mul(1024 * 1024)
        } else if let Some(free) = driver.free_device_memory_bytes() {
            free.saturating_sub(DEFAULT_VRAM_HEADROOM_BYTES)
        } else {
            DEFAULT_FALLBACK_CACHE_BYTES
        };

        let min_slots = max_top_k.max(1).min(total_global_experts);
        let max_useful = offloaded_layers * num_experts_per_layer;
        let cap_slots =
            (budget_bytes / bytes_per_expert.max(1)).clamp(min_slots, max_useful.max(min_slots));

        let gu_packed = driver.alloc_zeros(cap_slots * gu_packed_expert_bytes)?;
        let gu_scales = driver.alloc_zeros(cap_slots * gu_scales_expert_bytes)?;
        let dn_packed = driver.alloc_zeros(cap_slots * dn_packed_expert_bytes)?;
        let dn_scales = driver.alloc_zeros(cap_slots * dn_scales_expert_bytes)?;

        let device_cache_bytes = (cap_slots * bytes_per_expert) as u64;
        let stats = MoeCacheStats {
            num_layers: offloaded_layers,
            slots_per_layer_min: cap_slots / offloaded_layers.max(1),
            slots_per_layer_max: cap_slots,
            total_slots: cap_slots,
            total_experts: offloaded_layers * num_experts_per_layer,
            total_experts_per_layer: num_experts_per_layer,
            device_cache_bytes,
            backing_store_bytes: backing_bytes,
            ..MoeCacheStats::default()
        };

        let hybrid_cpu = std::env::var("SIPHON_HY41_HYBRID_CPU").ok().as_deref() != Some("0");
        let promote_hits = std::env::var("SIPHON_HYBRID_PROMOTE_HITS")
            .ok()
            .and_then(|s| s.trim().parse::<u16>().ok())
            .unwrap_or(DEFAULT_PROMOTE_HITS);
        let max_promote_per_layer = std::env::var("SIPHON_HYBRID_MAX_PROMOTE")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_MAX_PROMOTE_PER_LAYER);
        let prefill_warmup_per_layer = std::env::var("SIPHON_HYBRID_PREFILL_WARMUP")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_PREFILL_WARMUP_PER_LAYER);
        let cpu_pool = Hy41CpuInt4MoePool::new();

        eprintln!(
            "[{}] INT4-G128 MoE SLRU cache: {} slots ({:.2} GiB VRAM, {:.2} MiB/expert) covering {} experts ({:.2} GiB host mmap) | hybrid_cpu={} ({} threads, promote_hits={})",
            driver.caps().backend_name,
            cap_slots,
            device_cache_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            bytes_per_expert as f64 / (1024.0 * 1024.0),
            stats.total_experts,
            backing_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            hybrid_cpu,
            cpu_pool.num_threads(),
            promote_hits,
        );

        Ok(Some(Self {
            num_layers,
            num_experts_per_layer,
            cap_slots,
            filled_slots: 0,
            gu_packed_expert_bytes,
            gu_scales_expert_bytes,
            dn_packed_expert_bytes,
            dn_scales_expert_bytes,
            gu_packed,
            gu_scales,
            dn_packed,
            dn_scales,
            tracker: ExpertSlruTracker::new_empty(total_global_experts, cap_slots),
            stats,
            cpu_pool,
            hybrid_cpu,
            promote_hits,
            max_promote_per_layer,
            prefill_warmup_per_layer,
            cpu_miss_experts: 0,
            cpu_miss_ns: 0,
        }))
    }

    #[inline]
    pub(super) const fn cap_slots(&self) -> usize {
        self.cap_slots
    }

    #[inline]
    pub(super) const fn is_hybrid_cpu(&self) -> bool {
        self.hybrid_cpu
    }

    #[inline]
    pub(super) const fn total_device_bytes(&self) -> usize {
        self.stats.device_cache_bytes as usize
    }

    #[inline]
    pub(super) const fn gu_packed(&self) -> &B {
        &self.gu_packed
    }

    #[inline]
    pub(super) const fn gu_scales(&self) -> &B {
        &self.gu_scales
    }

    #[inline]
    pub(super) const fn dn_packed(&self) -> &B {
        &self.dn_packed
    }

    #[inline]
    pub(super) const fn dn_scales(&self) -> &B {
        &self.dn_scales
    }

    /// Partitions one MoE layer step into resident GPU SLRU hits (pinned at `cur_tick`) and
    /// host DDR5 cold misses to execute concurrently on the AVX-512 CPU pool, plus a bounded list
    /// of hot misses to promote into VRAM after execution.
    pub(super) fn plan_hybrid_step(
        &mut self,
        local_l: usize,
        topk_ids_le: &[u8],
        topk_weights_le: &[u8],
        n_toks: usize,
        top_k: usize,
    ) -> Result<HybridMoePlan> {
        debug_assert!(local_l < self.num_layers);
        let n_entries = n_toks * top_k;
        ensure!(topk_ids_le.len() >= n_entries * 4 && topk_weights_le.len() >= n_entries * 4);

        let cur_tick = self.tracker.advance_tick(true);
        let base_gid = local_l * self.num_experts_per_layer;
        let sentinel = self.cap_slots as u32;

        let mut gpu_topk_ids_le = vec![0u8; n_entries * 4];
        let mut gpu_topk_weights_le = vec![0u8; n_entries * 4];
        let mut has_gpu_hits = false;
        let mut miss_index: Vec<(usize, usize)> = Vec::new(); // (expert_id, idx into cpu_misses)
        let mut cpu_misses: Vec<CpuMissExpert> = Vec::new();
        let mut hit_seen: Vec<usize> = Vec::new();

        for tok in 0..n_toks {
            for k in 0..top_k {
                let idx = tok * top_k + k;
                let off = idx * 4;
                let e = u32::from_le_bytes(topk_ids_le[off..off + 4].try_into().unwrap()) as usize;
                let w = f32::from_le_bytes(topk_weights_le[off..off + 4].try_into().unwrap());
                ensure!(
                    e < self.num_experts_per_layer,
                    "routed expert id {e} out of bounds ({})",
                    self.num_experts_per_layer
                );
                let gid = base_gid + e;
                if let Some(slot) = self.tracker.slot_of(gid) {
                    has_gpu_hits = true;
                    gpu_topk_ids_le[off..off + 4].copy_from_slice(&(slot as u32).to_le_bytes());
                    gpu_topk_weights_le[off..off + 4].copy_from_slice(&w.to_le_bytes());
                    if !hit_seen.contains(&e) {
                        hit_seen.push(e);
                        self.stats.total_expert_calls += 1;
                        self.stats.hits += 1;
                        let _ = self.tracker.touch_hit(slot, gid, true, true, true);
                    }
                } else {
                    gpu_topk_ids_le[off..off + 4].copy_from_slice(&sentinel.to_le_bytes());
                    gpu_topk_weights_le[off..off + 4].copy_from_slice(&0.0_f32.to_le_bytes());
                    if let Some(&(_, mi)) = miss_index.iter().find(|&&(me, _)| me == e) {
                        cpu_misses[mi].routes.push((tok, w));
                    } else {
                        let mi = cpu_misses.len();
                        miss_index.push((e, mi));
                        cpu_misses.push(CpuMissExpert {
                            expert_id: e,
                            routes: vec![(tok, w)],
                        });
                        self.stats.total_expert_calls += 1;
                        self.stats.misses += 1;
                        self.tracker.record_freq(gid);
                    }
                }
            }
        }

        // Select bounded promotions:
        // - Prefill (`n_toks > 8`): warm empty VRAM slots with the most frequently routed prompt
        //   experts (sorted by token route count descending), never evicting/thrashing.
        // - Decode (`n_toks <= 8`): fill empty slots eagerly (up to `max_promote_per_layer * 2`),
        //   and once full promote only recurring misses (`miss_hits >= promote_hits`) capped at
        //   `max_promote_per_layer` per layer per step.
        let mut promote_after = Vec::new();
        let empty_slots = self.cap_slots.saturating_sub(self.filled_slots);
        if n_toks > 8 {
            if empty_slots > 0 && self.prefill_warmup_per_layer > 0 {
                let mut by_pop: Vec<(usize, usize)> = cpu_misses
                    .iter()
                    .map(|m| (m.routes.len(), m.expert_id))
                    .collect();
                by_pop.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let budget = empty_slots.min(self.prefill_warmup_per_layer);
                for &(_, eid) in by_pop.iter().take(budget) {
                    promote_after.push(eid);
                }
            }
        } else if self.promote_hits > 0 && self.max_promote_per_layer > 0 {
            let cap = if empty_slots > 0 {
                (self.max_promote_per_layer * 4).min(empty_slots.max(self.max_promote_per_layer))
            } else {
                self.max_promote_per_layer
            };
            for miss in &cpu_misses {
                let gid = base_gid + miss.expert_id;
                let mh = self.tracker.record_miss_hit(gid);
                let eligible = if empty_slots > promote_after.len() {
                    true
                } else {
                    mh >= self.promote_hits
                };
                if eligible && promote_after.len() < cap {
                    promote_after.push(miss.expert_id);
                }
            }
        }

        Ok(HybridMoePlan {
            gpu_topk_ids_le,
            gpu_topk_weights_le,
            has_gpu_hits,
            cpu_misses,
            promote_after,
            pin_tick: cur_tick,
        })
    }

    /// Evaluates `misses` on the persistent multi-core AVX-512 CPU pool and records telemetry.
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards slab slices and geometry directly to Hy41CpuInt4MoePool::eval_misses"
    )]
    pub(super) fn eval_cpu_misses(
        &mut self,
        exp_in_bf16: &[u8],
        gu_packed_host: &[u8],
        gu_scales_host: &HostSlabBytes,
        dn_packed_host: &[u8],
        dn_scales_host: &HostSlabBytes,
        misses: &[CpuMissExpert],
        out_bf16: &mut [u8],
        n_toks: usize,
        exp_in_dim: usize,
        inter_dim: usize,
        swiglu_limit: f32,
    ) {
        if misses.is_empty() {
            return;
        }
        let t0 = Instant::now();
        self.cpu_pool.eval_misses(
            exp_in_bf16,
            gu_packed_host,
            gu_scales_host.as_bytes(),
            dn_packed_host,
            dn_scales_host.as_bytes(),
            misses,
            out_bf16,
            n_toks,
            exp_in_dim,
            inter_dim,
            swiglu_limit,
        );
        self.cpu_miss_experts += misses.len() as u64;
        self.cpu_miss_ns += t0.elapsed().as_nanos() as u64;
    }

    /// Promotes `experts` into the GPU SLRU cache (using `driver.copy_htod` pinned staging).
    #[expect(
        clippy::too_many_arguments,
        reason = "copies all 4 sub-tensors for promoted experts into GPU SLRU slots"
    )]
    pub(super) fn promote_experts<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        local_l: usize,
        gu_packed_host: &[u8],
        gu_scales_host: &HostSlabBytes,
        dn_packed_host: &[u8],
        dn_scales_host: &HostSlabBytes,
        experts: &[usize],
        pin_tick: u64,
    ) -> Result<()> {
        if experts.is_empty() {
            return Ok(());
        }
        let t0 = Instant::now();
        let base_gid = local_l * self.num_experts_per_layer;
        let gu_s_bytes = gu_scales_host.as_bytes();
        let dn_s_bytes = dn_scales_host.as_bytes();
        let per_exp_bytes = (self.gu_packed_expert_bytes
            + self.gu_scales_expert_bytes
            + self.dn_packed_expert_bytes
            + self.dn_scales_expert_bytes) as u64;

        for &e in experts {
            let gid = base_gid + e;
            if self.tracker.slot_of(gid).is_some() {
                continue;
            }
            let Some(slot) = self.tracker.select_victim(&[], None, true, Some(pin_tick)) else {
                break;
            };
            let evicted = self.tracker.reserve_victim(slot).is_some();
            if evicted {
                self.stats.evictions += 1;
            } else {
                self.filled_slots = (self.filled_slots + 1).min(self.cap_slots);
            }

            let copy_res = self.copy_expert_into_slot(
                driver,
                e,
                slot,
                gu_packed_host,
                gu_s_bytes,
                dn_packed_host,
                dn_s_bytes,
            );
            if let Err(err) = copy_res {
                self.tracker.set_slot_loading(slot, false);
                return Err(err);
            }
            self.tracker.install_expert(slot, gid, false, false, false);
            self.stats.promotions += 1;
            self.stats.bytes_read += per_exp_bytes;
        }
        self.stats.io_wait_ns += t0.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// Pure-GPU fallback path (`SIPHON_HY41_HYBRID_CPU=0`): promotes every missing expert into GPU
    /// VRAM synchronously before running GPU kernels.
    #[expect(
        clippy::too_many_arguments,
        reason = "pure-GPU fallback streaming all missing experts into VRAM SLRU slots"
    )]
    pub(super) fn prepare_step_gpu_only<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        local_l: usize,
        gu_packed_host: &[u8],
        gu_scales_host: &HostSlabBytes,
        dn_packed_host: &[u8],
        dn_scales_host: &HostSlabBytes,
        topk_ids_le: &mut [u8],
        n_toks: usize,
        top_k: usize,
    ) -> Result<()> {
        debug_assert!(local_l < self.num_layers);
        let n_entries = n_toks * top_k;
        ensure!(topk_ids_le.len() >= n_entries * 4);

        let cur_tick = self.tracker.advance_tick(true);
        let base_gid = local_l * self.num_experts_per_layer;

        let mut unique: Vec<usize> = Vec::with_capacity(n_entries.min(self.num_experts_per_layer));
        for i in 0..n_entries {
            let e = u32::from_le_bytes(topk_ids_le[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
            ensure!(
                e < self.num_experts_per_layer,
                "routed expert id {e} out of bounds ({})",
                self.num_experts_per_layer
            );
            if !unique.contains(&e) {
                unique.push(e);
            }
        }
        ensure!(
            unique.len() <= self.cap_slots,
            "unique active experts ({}) exceed INT4-G128 GPU SLRU cache capacity ({})",
            unique.len(),
            self.cap_slots
        );

        let mut misses: Vec<usize> = Vec::new();
        for &e in &unique {
            let gid = base_gid + e;
            self.stats.total_expert_calls += 1;
            if let Some(slot) = self.tracker.slot_of(gid) {
                self.stats.hits += 1;
                let _ = self.tracker.touch_hit(slot, gid, true, true, true);
            } else {
                self.stats.misses += 1;
                misses.push(e);
            }
        }

        if !misses.is_empty() {
            let t0 = Instant::now();
            let gu_s_bytes = gu_scales_host.as_bytes();
            let dn_s_bytes = dn_scales_host.as_bytes();
            let per_exp_bytes = (self.gu_packed_expert_bytes
                + self.gu_scales_expert_bytes
                + self.dn_packed_expert_bytes
                + self.dn_scales_expert_bytes) as u64;

            for &e in &misses {
                let gid = base_gid + e;
                let slot = self
                    .tracker
                    .select_victim(&[], None, true, Some(cur_tick))
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "INT4-G128 SLRU cache exhausted: all {} slots pinned at tick {cur_tick}",
                            self.cap_slots
                        )
                    })?;
                if self.tracker.reserve_victim(slot).is_some() {
                    self.stats.evictions += 1;
                } else {
                    self.filled_slots = (self.filled_slots + 1).min(self.cap_slots);
                }

                let copy_res = self.copy_expert_into_slot(
                    driver,
                    e,
                    slot,
                    gu_packed_host,
                    gu_s_bytes,
                    dn_packed_host,
                    dn_s_bytes,
                );
                if let Err(err) = copy_res {
                    self.tracker.set_slot_loading(slot, false);
                    return Err(err);
                }
                self.tracker.install_expert(slot, gid, false, false, true);
                self.stats.promotions += 1;
                self.stats.bytes_read += per_exp_bytes;
            }
            self.stats.io_wait_ns += t0.elapsed().as_nanos() as u64;
        }

        for i in 0..n_entries {
            let e = u32::from_le_bytes(topk_ids_le[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
            let gid = base_gid + e;
            let slot = self
                .tracker
                .slot_of(gid)
                .expect("expert pinned in SLRU cache");
            topk_ids_le[i * 4..i * 4 + 4].copy_from_slice(&(slot as u32).to_le_bytes());
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "copies all 4 sub-tensors for one INT4-G128 expert into GPU SLRU cache slot"
    )]
    fn copy_expert_into_slot<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        expert_id: usize,
        slot: usize,
        gu_packed_host: &[u8],
        gu_scales_bytes: &[u8],
        dn_packed_host: &[u8],
        dn_scales_bytes: &[u8],
    ) -> Result<()> {
        let gu_pack_off = expert_id * self.gu_packed_expert_bytes;
        driver.copy_htod(
            &gu_packed_host[gu_pack_off..gu_pack_off + self.gu_packed_expert_bytes],
            &mut self.gu_packed,
            slot * self.gu_packed_expert_bytes,
        )?;
        let gu_scale_off = expert_id * self.gu_scales_expert_bytes;
        driver.copy_htod(
            &gu_scales_bytes[gu_scale_off..gu_scale_off + self.gu_scales_expert_bytes],
            &mut self.gu_scales,
            slot * self.gu_scales_expert_bytes,
        )?;
        let dn_pack_off = expert_id * self.dn_packed_expert_bytes;
        driver.copy_htod(
            &dn_packed_host[dn_pack_off..dn_pack_off + self.dn_packed_expert_bytes],
            &mut self.dn_packed,
            slot * self.dn_packed_expert_bytes,
        )?;
        let dn_scale_off = expert_id * self.dn_scales_expert_bytes;
        driver.copy_htod(
            &dn_scales_bytes[dn_scale_off..dn_scale_off + self.dn_scales_expert_bytes],
            &mut self.dn_scales,
            slot * self.dn_scales_expert_bytes,
        )?;
        Ok(())
    }
}

impl<B> Drop for Int4G128ExpertSlruCache<B> {
    fn drop(&mut self) {
        if self.stats.total_expert_calls > 0 {
            let gb = self.stats.bytes_read as f64 / (1024.0 * 1024.0 * 1024.0);
            let io_s = self.stats.io_wait_ns as f64 / 1e9;
            let gbps = if io_s > 0.0 { gb / io_s } else { 0.0 };
            let cpu_s = self.cpu_miss_ns as f64 / 1e9;
            let cpu_gb = (self.cpu_miss_experts as f64
                * (self.gu_packed_expert_bytes
                    + self.gu_scales_expert_bytes
                    + self.dn_packed_expert_bytes
                    + self.dn_scales_expert_bytes) as f64)
                / (1024.0 * 1024.0 * 1024.0);
            let cpu_gbps = if cpu_s > 0.0 { cpu_gb / cpu_s } else { 0.0 };
            eprintln!(
                "[hy41-slru] calls={} hits={} misses={} ({:.1}% hit) promos={} evict={} htod={:.2} GiB in {:.2}s ({:.1} GB/s) | cpu_misses={} ({:.2} GiB in {:.2}s, {:.1} GB/s)",
                self.stats.total_expert_calls,
                self.stats.hits,
                self.stats.misses,
                self.stats.hit_rate() * 100.0,
                self.stats.promotions,
                self.stats.evictions,
                gb,
                io_s,
                gbps,
                self.cpu_miss_experts,
                cpu_gb,
                cpu_s,
                cpu_gbps,
            );
        }
    }
}
