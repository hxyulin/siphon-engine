//! CUDA Graph keys, caches, and capture/replay statistics for DeepSeek-V4.1.

use super::kernels::Dsv41CudaKernels;
use crate::gpu::GraphCache;
use crate::prompt_lookup::DEFAULT_TILE8_MAX_DRAFT;
use std::collections::HashMap;
use std::sync::Arc;

/// Opt-out environment variable controlling CUDA Graph capture & replay in [`super::Dsv41CudaEngine`].
///
/// Enabled by default (`1`); set `SIPHON_DSV41_CUDA_GRAPH=0` for eager A/B benchmarking.
pub const ENV_DSV41_CUDA_GRAPH: &str = "SIPHON_DSV41_CUDA_GRAPH";

/// Maximum batch/verify sequence length captured into CUDA graphs (`M = 1..=8`, matching `T_TILE=8`).
pub(super) const MAX_DSV41_GRAPH_SEQ_LEN: usize = DEFAULT_TILE8_MAX_DRAFT + 1;

#[must_use]
pub(super) fn dsv41_cuda_graph_env_enabled() -> bool {
    match std::env::var(ENV_DSV41_CUDA_GRAPH) {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

/// Cumulative CUDA Graph capture & replay statistics for a [`super::Dsv41CudaState`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Dsv41CudaGraphStats {
    /// Number of distinct CUDA graphs currently cached on this state.
    pub num_graphs: usize,
    /// Total number of CUDA kernel/memcpy nodes across all currently cached graphs.
    pub total_captured_nodes: usize,
    /// Number of multi-layer / full-layer super-segment graphs currently cached.
    pub super_segment_graphs: usize,
    /// Cumulative `cuGraphLaunch` executions performed by this state.
    pub graph_launches: usize,
    /// Cumulative CUDA graph captures (cache misses) performed by this state.
    pub graph_captures: usize,
    /// Cumulative individual CUDA kernel/memcpy ops executed via `cuGraphLaunch`.
    pub nodes_replayed: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct PreAttnGraphKey {
    pub(super) li: usize,
    pub(super) seq_len: usize,
    pub(super) dspark_target_idx: Option<usize>,
    pub(super) h_ptr: u64,
    pub(super) pre_mix_ptr: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct PostAttnGraphKey {
    pub(super) li: usize,
    pub(super) seq_len: usize,
    pub(super) h_ptr: u64,
    pub(super) pre_mix_ptr: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct SuperSegGraphKey {
    pub(super) li_start: usize,
    pub(super) li_end: usize,
    pub(super) seq_len: usize,
    pub(super) has_comp: bool,
    pub(super) kv_src_local: usize,
    pub(super) record_rollback: bool,
    pub(super) capture_dspark: bool,
    pub(super) tree_branch: Option<usize>,
    pub(super) h_ptr: u64,
    pub(super) pre_mix_ptr: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct FinalHeadGraphKey {
    pub(super) seq_len: usize,
    pub(super) want_all_rows: bool,
    pub(super) run_argmax: bool,
    pub(super) record_rollback: bool,
    pub(super) h_ptr: u64,
    pub(super) pre_mix_ptr: u64,
}

/// Fused steady-state hybrid `T16` follower pre-MoE graph (`start_pos >= win`, `!is_kv_src &&
/// !is_idx_src`, no Engram/host taps): captures `PreAttn + FollowerAttnCore + PostAttnPreMoe +
/// HybridRouters` into ONE `cuGraphLaunch` right up to the router DtoH + sync boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct HybridFollowerPreMoeGraphKey {
    pub(super) li: usize,
    pub(super) seq_len: usize,
    pub(super) kv_src_local: usize,
    pub(super) record_rollback: bool,
    pub(super) dspark_target_idx: Option<usize>,
    pub(super) tree_branch: Option<usize>,
    pub(super) h_ptr: u64,
    pub(super) pre_mix_ptr: u64,
}

/// Non-follower hybrid `T16` Part A graph: captures `PostAttnPreMoe + HybridRouters` right up
/// to the router DtoH + sync boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct HybridPostAttnPreMoeGraphKey {
    pub(super) li: usize,
    pub(super) seq_len: usize,
    pub(super) h_ptr: u64,
    pub(super) pre_mix_ptr: u64,
}

/// Hybrid `T16` Part C graph (shared across all hybrid layers): captures FFN `mhc_post` writing
/// updated hidden streams back into `h_gpu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct HybridPostMoeGraphKey {
    pub(super) seq_len: usize,
    pub(super) h_ptr: u64,
    pub(super) h_alt_ptr: u64,
}

/// Per-state CUDA Graph executable cache invalidated automatically on kernel hot-reload
/// (`kernel_generation`) or any GPU scratch/KV/RoPE buffer reallocation (`buffers_gen`).
pub(super) struct Dsv41CudaGraphCache {
    pub(super) kernel_generation: u64,
    pub(super) buffers_gen: u64,
    /// Keeps the `Dsv41CudaKernels` (and its `CudaModule`s) alive while any cached `CudaGraph`
    /// references its functions. Dropped strictly AFTER clearing all `GraphCache`s!
    bound_kernels: Option<Arc<Dsv41CudaKernels>>,
    pub(super) pre_attn: GraphCache<PreAttnGraphKey>,
    pub(super) post_attn: GraphCache<PostAttnGraphKey>,
    pub(super) super_seg: GraphCache<SuperSegGraphKey>,
    pub(super) final_head: GraphCache<FinalHeadGraphKey>,
    pub(super) hybrid_follower_pre_moe: GraphCache<HybridFollowerPreMoeGraphKey>,
    pub(super) hybrid_post_attn_pre_moe: GraphCache<HybridPostAttnPreMoeGraphKey>,
    pub(super) hybrid_post_moe: GraphCache<HybridPostMoeGraphKey>,
    pub(super) pre_attn_nodes: HashMap<PreAttnGraphKey, usize>,
    pub(super) post_attn_nodes: HashMap<PostAttnGraphKey, usize>,
    pub(super) super_seg_nodes: HashMap<SuperSegGraphKey, usize>,
    pub(super) final_head_nodes: HashMap<FinalHeadGraphKey, usize>,
    pub(super) hybrid_follower_pre_moe_nodes: HashMap<HybridFollowerPreMoeGraphKey, usize>,
    pub(super) hybrid_post_attn_pre_moe_nodes: HashMap<HybridPostAttnPreMoeGraphKey, usize>,
    pub(super) hybrid_post_moe_nodes: HashMap<HybridPostMoeGraphKey, usize>,
    pub(super) stats: Dsv41CudaGraphStats,
}

impl Dsv41CudaGraphCache {
    pub(super) fn new(kernel_generation: u64) -> Self {
        Self {
            kernel_generation,
            buffers_gen: 0,
            bound_kernels: None,
            pre_attn: GraphCache::default(),
            post_attn: GraphCache::default(),
            super_seg: GraphCache::default(),
            final_head: GraphCache::default(),
            hybrid_follower_pre_moe: GraphCache::default(),
            hybrid_post_attn_pre_moe: GraphCache::default(),
            hybrid_post_moe: GraphCache::default(),
            pre_attn_nodes: HashMap::new(),
            post_attn_nodes: HashMap::new(),
            super_seg_nodes: HashMap::new(),
            final_head_nodes: HashMap::new(),
            hybrid_follower_pre_moe_nodes: HashMap::new(),
            hybrid_post_attn_pre_moe_nodes: HashMap::new(),
            hybrid_post_moe_nodes: HashMap::new(),
            stats: Dsv41CudaGraphStats::default(),
        }
    }

    pub(super) fn clear(&mut self, kernel_generation: u64, buffers_gen: u64) {
        // Destroy all `CUgraphExec` handles BEFORE dropping `bound_kernels` (`cuModuleUnload`).
        self.pre_attn.clear();
        self.post_attn.clear();
        self.super_seg.clear();
        self.final_head.clear();
        self.hybrid_follower_pre_moe.clear();
        self.hybrid_post_attn_pre_moe.clear();
        self.hybrid_post_moe.clear();
        self.pre_attn_nodes.clear();
        self.post_attn_nodes.clear();
        self.super_seg_nodes.clear();
        self.final_head_nodes.clear();
        self.hybrid_follower_pre_moe_nodes.clear();
        self.hybrid_post_attn_pre_moe_nodes.clear();
        self.hybrid_post_moe_nodes.clear();
        self.stats.num_graphs = 0;
        self.stats.total_captured_nodes = 0;
        self.stats.super_segment_graphs = 0;
        self.kernel_generation = kernel_generation;
        self.buffers_gen = buffers_gen;
        self.bound_kernels = None;
    }

    pub(super) fn sync_generations(
        &mut self,
        kernel_generation: u64,
        buffers_gen: u64,
        kernels: &Arc<Dsv41CudaKernels>,
    ) {
        if self.kernel_generation != kernel_generation || self.buffers_gen != buffers_gen {
            self.clear(kernel_generation, buffers_gen);
        }
        if self.bound_kernels.is_none() {
            self.bound_kernels = Some(Arc::clone(kernels));
        }
    }

    pub(super) fn record_capture(&mut self, n_nodes: usize, is_super_seg: bool) {
        self.stats.num_graphs += 1;
        self.stats.total_captured_nodes += n_nodes;
        if is_super_seg {
            self.stats.super_segment_graphs += 1;
        }
        self.stats.graph_captures += 1;
    }

    pub(super) fn record_launch(&mut self, n_nodes: usize) {
        self.stats.graph_launches += 1;
        self.stats.nodes_replayed += n_nodes;
    }
}

impl Drop for Dsv41CudaGraphCache {
    fn drop(&mut self) {
        self.clear(0, 0);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct DSparkGraphKey {
    pub(super) bsz: usize,
    pub(super) anchor_ptr: u64,
    pub(super) greedy: bool,
    pub(super) h_ptr: u64,
    pub(super) pre_mix_ptr: u64,
}

/// Per-`Dsv41CudaDSpark` CUDA Graph cache capturing all MTP layers + base LM head + greedy
/// autoregressive Markov walk into a single `cuGraphLaunch`. Automatically invalidated on
/// kernel hot-reload (`kernel_generation`) or `swa_rope` reallocation (`swa_rope_gen`).
pub(super) struct Dsv41DSparkGraphCache {
    pub(super) kernel_generation: u64,
    pub(super) swa_rope_gen: u64,
    bound_kernels: Option<Arc<Dsv41CudaKernels>>,
    pub(super) graphs: GraphCache<DSparkGraphKey>,
    pub(super) nodes: HashMap<DSparkGraphKey, usize>,
    pub(super) stats: Dsv41CudaGraphStats,
}

impl Dsv41DSparkGraphCache {
    pub(super) fn new(kernel_generation: u64) -> Self {
        Self {
            kernel_generation,
            swa_rope_gen: 0,
            bound_kernels: None,
            graphs: GraphCache::default(),
            nodes: HashMap::new(),
            stats: Dsv41CudaGraphStats::default(),
        }
    }

    pub(super) fn clear(&mut self, kernel_generation: u64, swa_rope_gen: u64) {
        self.graphs.clear();
        self.nodes.clear();
        self.stats.num_graphs = 0;
        self.stats.total_captured_nodes = 0;
        self.stats.super_segment_graphs = 0;
        self.kernel_generation = kernel_generation;
        self.swa_rope_gen = swa_rope_gen;
        self.bound_kernels = None;
    }

    pub(super) fn sync_generations(
        &mut self,
        kernel_generation: u64,
        swa_rope_gen: u64,
        kernels: &Arc<Dsv41CudaKernels>,
    ) {
        if self.kernel_generation != kernel_generation || self.swa_rope_gen != swa_rope_gen {
            self.clear(kernel_generation, swa_rope_gen);
        }
        if self.bound_kernels.is_none() {
            self.bound_kernels = Some(Arc::clone(kernels));
        }
    }

    pub(super) fn record_capture(&mut self, n_nodes: usize) {
        self.stats.num_graphs += 1;
        self.stats.total_captured_nodes += n_nodes;
        self.stats.super_segment_graphs += 1;
        self.stats.graph_captures += 1;
    }

    pub(super) fn record_launch(&mut self, n_nodes: usize) {
        self.stats.graph_launches += 1;
        self.stats.nodes_replayed += n_nodes;
    }
}

impl Drop for Dsv41DSparkGraphCache {
    fn drop(&mut self) {
        self.clear(0, 0);
    }
}
