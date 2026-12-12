//! Static buffer liveness analysis and best-fit decreasing activation arena memory planner.
//!
//! Given a validated [`ModelGraph`] and concrete `(batch, seq_len)`, [`plan_memory`] computes
//! exact live intervals `[def_step, last_use_step]` for every transient activation tensor,
//! packs them into a single shared [`ActivationArena`] with zero aliasing between overlapping
//! lifetimes, and splits parameter weights into device vs. CPU-SIMD offloaded pools.

use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
    fmt::Write as _,
};

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

use super::ir::{BufferKind, DEFAULT_BUFFER_ALIGN, ExecTarget, ModelGraph, TensorId};

/// Static byte placement of one activation tensor inside an [`ActivationArena`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferAllocation {
    /// Tensor placed at this offset.
    pub tensor_id: TensorId,
    /// Human-readable tensor name.
    pub name: String,
    /// Byte offset from the start of the shared activation arena.
    pub offset: usize,
    /// Exact payload size in bytes (unaligned).
    pub byte_size: usize,
    /// Reserved span in bytes (rounded up to alignment).
    pub aligned_size: usize,
    /// Effective byte alignment applied to `offset`.
    pub align: usize,
    /// Topological node index where this tensor is written.
    pub def_step: usize,
    /// Last topological node index where this tensor is read (`nodes.len()` if graph output).
    pub last_use_step: usize,
}

impl BufferAllocation {
    /// Returns `true` if `self` and `other` have overlapping live intervals.
    #[must_use]
    pub const fn lifetimes_overlap(&self, other: &Self) -> bool {
        self.def_step <= other.last_use_step && other.def_step <= self.last_use_step
    }

    /// Returns `true` if `self` and `other` occupy overlapping byte ranges in the arena.
    #[must_use]
    pub const fn ranges_overlap(&self, other: &Self) -> bool {
        let a_end = self.offset.saturating_add(self.aligned_size);
        let b_end = other.offset.saturating_add(other.aligned_size);
        self.offset < b_end && other.offset < a_end
    }
}

/// Packed shared activation arena produced by [`plan_memory`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActivationArena {
    /// Peak packed arena size in bytes (aligned to `align`).
    pub arena_bytes: usize,
    /// Sum of all aligned activation buffer sizes without reuse.
    pub naive_bytes: usize,
    /// Memory reuse factor (`naive_bytes / arena_bytes`, `>= 1.0`).
    pub reuse_ratio: f64,
    /// Base arena alignment in bytes.
    pub align: usize,
    /// Per-tensor static placements ordered by [`TensorId`].
    pub allocations: Vec<BufferAllocation>,
}

impl ActivationArena {
    /// Looks up the static allocation for an activation tensor, if present.
    #[must_use]
    pub fn get(&self, id: TensorId) -> Option<&BufferAllocation> {
        self.allocations
            .binary_search_by_key(&id, |a| a.tensor_id)
            .ok()
            .map(|idx| &self.allocations[idx])
    }

    /// Verifies that no two simultaneously live tensors overlap in `[offset, offset + aligned_size)`,
    /// that every allocation respects its alignment, and that all ranges lie within `arena_bytes`.
    pub fn verify_no_overlap(&self) -> anyhow::Result<()> {
        for alloc in &self.allocations {
            ensure!(
                alloc.align > 0 && alloc.align.is_power_of_two(),
                "allocation {} ({}) has invalid alignment {}",
                alloc.tensor_id,
                alloc.name,
                alloc.align
            );
            ensure!(
                alloc.offset.is_multiple_of(alloc.align),
                "allocation {} ({}) offset {} is not aligned to {}",
                alloc.tensor_id,
                alloc.name,
                alloc.offset,
                alloc.align
            );
            ensure!(
                alloc.offset.saturating_add(alloc.aligned_size) <= self.arena_bytes,
                "allocation {} ({}) [{}, {}) exceeds arena_bytes {}",
                alloc.tensor_id,
                alloc.name,
                alloc.offset,
                alloc.offset.saturating_add(alloc.aligned_size),
                self.arena_bytes
            );
        }

        for i in 0..self.allocations.len() {
            let a = &self.allocations[i];
            for b in &self.allocations[(i + 1)..] {
                if a.lifetimes_overlap(b) && a.ranges_overlap(b) {
                    bail!(
                        "arena aliasing bug: {} ({}, live [{}..={}], bytes [{}..{})) overlaps {} ({}, live [{}..={}], bytes [{}..{}))",
                        a.tensor_id,
                        a.name,
                        a.def_step,
                        a.last_use_step,
                        a.offset,
                        a.offset + a.aligned_size,
                        b.tensor_id,
                        b.name,
                        b.def_step,
                        b.last_use_step,
                        b.offset,
                        b.offset + b.aligned_size,
                    );
                }
            }
        }

        Ok(())
    }
}

/// Complete static memory plan for a [`ModelGraph`] at concrete `(batch, seq_len)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryPlan {
    /// Batch size (`B`) used to resolve symbolic shapes.
    pub batch: usize,
    /// Sequence length per stream (`S`) used to resolve symbolic shapes.
    pub seq_len: usize,
    /// Packed transient activation arena.
    pub arena: ActivationArena,
    /// Peak packed activation arena bytes (`arena.arena_bytes`).
    pub arena_bytes: usize,
    /// Unpacked activation bytes without reuse (`arena.naive_bytes`).
    pub naive_bytes: usize,
    /// Activation reuse ratio (`naive_bytes / arena_bytes`).
    pub reuse_ratio: f64,
    /// Total parameter weight bytes (`device_weight_bytes + cpu_offload_weight_bytes`).
    pub weight_bytes: usize,
    /// Parameter weights resident on the primary accelerator.
    pub device_weight_bytes: usize,
    /// Parameter weights offloaded to host RAM for [`ExecTarget::CpuSimd`] execution.
    pub cpu_offload_weight_bytes: usize,
    /// Persistent recurrent / causal-convolution state bytes across `batch` streams.
    pub state_bytes: usize,
    /// Persistent KV-cache bytes across `batch` streams.
    pub kv_cache_bytes: usize,
}

impl MemoryPlan {
    /// Total device-resident bytes (`device_weight_bytes + arena_bytes + state_bytes + kv_cache_bytes`).
    #[must_use]
    pub const fn total_device_bytes(&self) -> usize {
        self.device_weight_bytes
            .saturating_add(self.arena_bytes)
            .saturating_add(self.state_bytes)
            .saturating_add(self.kv_cache_bytes)
    }

    /// Returns `true` if [`Self::total_device_bytes`] fits within `budget_gib` GiB of VRAM.
    #[must_use]
    pub fn fits_vram_gib(&self, budget_gib: f64) -> bool {
        let budget_bytes = budget_gib * (1024.0 * 1024.0 * 1024.0);
        (self.total_device_bytes() as f64) <= budget_bytes
    }

    /// Remaining VRAM headroom in GiB (negative when exceeding `budget_gib`).
    #[must_use]
    pub fn vram_headroom_gib(&self, budget_gib: f64) -> f64 {
        budget_gib - (self.total_device_bytes() as f64) / (1024.0 * 1024.0 * 1024.0)
    }

    /// Delegates to [`ActivationArena::verify_no_overlap`].
    pub fn verify_no_overlap(&self) -> anyhow::Result<()> {
        self.arena.verify_no_overlap()
    }

    /// Formats a human-readable summary of arena reuse, weights, state, and VRAM tier fit.
    #[must_use]
    pub fn format_summary(&self) -> String {
        const MIB: f64 = 1024.0 * 1024.0;
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

        let mut out = String::new();
        let _ = writeln!(
            out,
            "memory plan (batch={}, seq_len={}, align={}B):",
            self.batch, self.seq_len, self.arena.align
        );
        let _ = writeln!(
            out,
            "  activation arena : {:>8.2} MiB packed / {:>8.2} MiB naive ({:.1}x reuse, {} buffers)",
            self.arena_bytes as f64 / MIB,
            self.naive_bytes as f64 / MIB,
            self.reuse_ratio,
            self.arena.allocations.len()
        );
        let _ = writeln!(
            out,
            "  weights          : {:>8.2} GiB total ({:.2} GiB device, {:.2} GiB cpu-simd offload)",
            self.weight_bytes as f64 / GIB,
            self.device_weight_bytes as f64 / GIB,
            self.cpu_offload_weight_bytes as f64 / GIB
        );
        let _ = writeln!(
            out,
            "  recurrent state  : {:>8.2} MiB",
            self.state_bytes as f64 / MIB
        );
        let _ = writeln!(
            out,
            "  kv cache         : {:>8.2} GiB",
            self.kv_cache_bytes as f64 / GIB
        );
        let _ = writeln!(
            out,
            "  total device     : {:>8.2} GiB",
            self.total_device_bytes() as f64 / GIB
        );
        let tier_str = [32.0_f64, 24.0, 16.0]
            .into_iter()
            .map(|gib| {
                let status = if self.fits_vram_gib(gib) {
                    "FIT"
                } else {
                    "OVER"
                };
                format!(
                    "{gib:.0}GB={status}({:+.2} GiB)",
                    self.vram_headroom_gib(gib)
                )
            })
            .collect::<Vec<_>>()
            .join(" | ");
        let _ = writeln!(out, "  vram tiers       : {tier_str}");
        out
    }
}

/// Runs static liveness analysis and best-fit decreasing arena packing on `graph`.
#[expect(
    clippy::too_many_lines,
    reason = "liveness interval analysis, best-fit packing, and device/CPU weight classification"
)]
pub fn plan_memory(
    graph: &ModelGraph,
    batch: usize,
    seq_len: usize,
    align: usize,
) -> anyhow::Result<MemoryPlan> {
    ensure!(batch > 0, "batch must be >= 1");
    ensure!(seq_len > 0, "seq_len must be >= 1");
    let align = if align == 0 {
        DEFAULT_BUFFER_ALIGN
    } else {
        align
    };
    ensure!(
        align.is_power_of_two(),
        "arena alignment {align} must be a power of two"
    );
    graph.validate()?;

    let num_nodes = graph.nodes.len();
    let outputs: HashSet<TensorId> = graph.outputs.iter().copied().collect();

    // 1. Compute live intervals [def_step, last_use_step] for Activation tensors.
    let mut intervals: HashMap<TensorId, (usize, usize)> = HashMap::new();
    for (step, node) in graph.nodes.iter().enumerate() {
        for &in_id in &node.inputs {
            if graph.tensor(in_id).kind == BufferKind::Activation
                && let Some(entry) = intervals.get_mut(&in_id)
            {
                entry.1 = entry.1.max(step);
            }
        }
        for &out_id in &node.outputs {
            if graph.tensor(out_id).kind == BufferKind::Activation {
                let last = if outputs.contains(&out_id) {
                    num_nodes
                } else {
                    step
                };
                intervals.entry(out_id).or_insert((step, last));
            }
        }
    }

    // 2. Build candidate allocations sorted by decreasing aligned size (best-fit decreasing).
    let mut pending: Vec<BufferAllocation> = intervals
        .into_iter()
        .map(|(tensor_id, (def_step, last_use_step))| {
            let desc = graph.tensor(tensor_id);
            let eff_align = desc.align.max(align);
            let byte_size = desc.shape.byte_size(desc.dtype, batch, seq_len);
            let aligned_size = align_up(byte_size, eff_align);
            BufferAllocation {
                tensor_id,
                name: desc.name.clone(),
                offset: 0,
                byte_size,
                aligned_size,
                align: eff_align,
                def_step,
                last_use_step,
            }
        })
        .collect();

    let naive_bytes: usize = pending.iter().map(|a| a.aligned_size).sum();

    pending.sort_by_key(|a| (Reverse(a.aligned_size), a.def_step, a.tensor_id));

    let mut placed: Vec<BufferAllocation> = Vec::with_capacity(pending.len());
    let mut max_end = 0usize;

    for mut cur in pending {
        let mut busy: Vec<(usize, usize)> = placed
            .iter()
            .filter(|p| p.lifetimes_overlap(&cur) && p.aligned_size > 0)
            .map(|p| (p.offset, p.offset.saturating_add(p.aligned_size)))
            .collect();
        busy.sort_unstable();

        // Merge overlapping/adjacent busy spans (already disjoint, defensive merge).
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(busy.len());
        for (start, end) in busy {
            if let Some(last) = merged.last_mut()
                && start <= last.1
            {
                last.1 = last.1.max(end);
                continue;
            }
            merged.push((start, end));
        }

        // Best-fit search across free gaps between merged busy spans.
        let mut best: Option<(usize, usize)> = None; // (slack, candidate_offset)
        let mut cursor = 0usize;
        for (busy_start, busy_end) in &merged {
            let cand = align_up(cursor, cur.align);
            if cand.saturating_add(cur.aligned_size) <= *busy_start {
                let slack = busy_start - (cand + cur.aligned_size);
                if best.is_none_or(|(b_slack, b_off)| (slack, cand) < (b_slack, b_off)) {
                    best = Some((slack, cand));
                }
            }
            cursor = cursor.max(*busy_end);
        }

        let chosen_offset = best.map_or_else(|| align_up(cursor, cur.align), |(_, off)| off);
        cur.offset = chosen_offset;
        max_end = max_end.max(chosen_offset.saturating_add(cur.aligned_size));
        placed.push(cur);
    }

    placed.sort_by_key(|a| a.tensor_id);
    let arena_bytes = align_up(max_end, align);
    let reuse_ratio = if arena_bytes > 0 {
        naive_bytes as f64 / arena_bytes as f64
    } else {
        1.0
    };

    let arena = ActivationArena {
        arena_bytes,
        naive_bytes,
        reuse_ratio,
        align,
        allocations: placed,
    };
    arena.verify_no_overlap()?;

    // 3. Classify parameter weights into device vs. CPU-SIMD offloaded pools.
    let mut used_on_device = vec![false; graph.tensors.len()];
    let mut used_on_cpu = vec![false; graph.tensors.len()];
    for node in &graph.nodes {
        let is_cpu = node.op.exec_target() == ExecTarget::CpuSimd;
        for &in_id in &node.inputs {
            if graph.tensor(in_id).kind == BufferKind::Weight {
                if is_cpu {
                    used_on_cpu[in_id.index()] = true;
                } else {
                    used_on_device[in_id.index()] = true;
                }
            }
        }
    }

    let mut device_weight_bytes = 0usize;
    let mut cpu_offload_weight_bytes = 0usize;
    let mut state_bytes = 0usize;
    let mut kv_cache_bytes = 0usize;

    for desc in &graph.tensors {
        match desc.kind {
            BufferKind::Weight => {
                let sz = desc.shape.byte_size(desc.dtype, 1, 1);
                if used_on_cpu[desc.id.index()] && !used_on_device[desc.id.index()] {
                    cpu_offload_weight_bytes = cpu_offload_weight_bytes.saturating_add(sz);
                } else {
                    device_weight_bytes = device_weight_bytes.saturating_add(sz);
                }
            }
            BufferKind::RecurrentState => {
                state_bytes =
                    state_bytes.saturating_add(desc.shape.byte_size(desc.dtype, batch, seq_len));
            }
            BufferKind::KvCache => {
                kv_cache_bytes =
                    kv_cache_bytes.saturating_add(desc.shape.byte_size(desc.dtype, batch, seq_len));
            }
            BufferKind::Activation | BufferKind::Input | BufferKind::Output => {}
        }
    }

    let weight_bytes = device_weight_bytes.saturating_add(cpu_offload_weight_bytes);

    Ok(MemoryPlan {
        batch,
        seq_len,
        arena,
        arena_bytes,
        naive_bytes,
        reuse_ratio,
        weight_bytes,
        device_weight_bytes,
        cpu_offload_weight_bytes,
        state_bytes,
        kv_cache_bytes,
    })
}

/// Rounds `value` up to the next multiple of power-of-two `align`.
#[must_use]
pub const fn align_up(value: usize, align: usize) -> usize {
    if align <= 1 {
        return value;
    }
    let mask = align - 1;
    value.saturating_add(mask) & !mask
}
