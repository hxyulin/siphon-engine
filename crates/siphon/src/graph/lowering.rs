//! Backend-aware graph fusion and hybrid device/CPU-SIMD placement passes.
//!
//! [`optimize_graph`] applies pattern-based SSA rewrites gated by [`BackendCaps`]:
//! - Parallel `Linear(gate) + Linear(up) -> SiluMul` => `FusedGateUpSilu`
//! - `Add -> RmsNorm` => `FusedAddRmsNorm`
//! - `RmsNorm -> CastQuant` => `FusedRmsNormQuant`
//! - `Linear -> Add` => `FusedLinearAdd`
//! - Hybrid CPU-SIMD MoE expert placement (`ExecTarget::CpuSimd`) when `cpu_offload_moe` is set.
//!
//! Every fusion enforces strict single-consumer safety: intermediate activation tensors that
//! have more than one consumer or are marked as graph outputs are never eliminated.

use std::{
    collections::{BTreeSet, HashSet},
    fmt,
    str::FromStr,
};

use anyhow::bail;
use serde::{Deserialize, Serialize};

use super::ir::{BufferKind, ExecTarget, ModelGraph, Node, NodeId, OpKind, TensorId};

/// Named hardware backend profile used to derive default [`BackendCaps`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BackendProfile {
    /// NVIDIA Blackwell (`sm_120a`: RTX 5090 / RTX PRO 6000) with PDL and native MXFP8/NVFP4.
    CudaSm120,
    /// NVIDIA Ada Lovelace (`sm_89`: RTX 4090).
    CudaSm89,
    /// Apple Silicon Metal (`siphon-metal`).
    Metal,
    /// Host CPU SIMD (`siphon-cpu`: AVX-512 BF16 / AVX2+FMA / NEON).
    CpuSimd,
    /// Cross-vendor Vulkan compute (`siphon-vulkan`).
    Vulkan,
}

impl BackendProfile {
    /// Short CLI identifier for this backend profile.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::CudaSm120 => "cuda-sm120",
            Self::CudaSm89 => "cuda-sm89",
            Self::Metal => "metal",
            Self::CpuSimd => "cpu",
            Self::Vulkan => "vulkan",
        }
    }

    /// Default [`BackendCaps`] for this hardware profile.
    #[must_use]
    pub const fn caps(self) -> BackendCaps {
        match self {
            Self::CudaSm120 => BackendCaps::cuda_sm120(),
            Self::CudaSm89 => BackendCaps::cuda_sm89(),
            Self::Metal => BackendCaps::metal(),
            Self::CpuSimd => BackendCaps::cpu_simd(),
            Self::Vulkan => BackendCaps::vulkan(),
        }
    }
}

impl FromStr for BackendProfile {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> anyhow::Result<Self> {
        match s {
            "cuda-sm120" | "sm120" | "sm_120a" | "cuda" => Ok(Self::CudaSm120),
            "cuda-sm89" | "sm89" | "sm_89" => Ok(Self::CudaSm89),
            "metal" => Ok(Self::Metal),
            "cpu" | "cpu-simd" => Ok(Self::CpuSimd),
            "vulkan" => Ok(Self::Vulkan),
            _ => bail!(
                "unknown backend profile {s:?}; expected cuda-sm120, cuda-sm89, metal, cpu, or vulkan"
            ),
        }
    }
}

impl fmt::Display for BackendProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Hardware capabilities governing which operator fusions and offload placements are legal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "explicit per-fusion capability matrix for each target backend"
)]
pub struct BackendCaps {
    /// Target hardware profile.
    pub profile: BackendProfile,
    /// Supports fusing `Add -> RmsNorm` into `FusedAddRmsNorm`.
    pub fused_add_rmsnorm: bool,
    /// Supports fusing `RmsNorm -> CastQuant` into `FusedRmsNormQuant` (`sm_120a` MXFP8/NVFP4).
    pub fused_rmsnorm_quant: bool,
    /// Supports fusing parallel `Linear(gate) + Linear(up) -> SiluMul` into `FusedGateUpSilu`.
    pub fused_gate_up_silu: bool,
    /// Supports fusing `Linear -> Add` into `FusedLinearAdd`.
    pub fused_linear_add: bool,
    /// Whether MoE expert layers may be offloaded onto host CPU SIMD.
    pub cpu_offload_moe: bool,
    /// Whether Programmatic Dependent Launch (`sm_120a` PDL) overlap is supported.
    pub pdl_overlap: bool,
    /// Number of distinct MoE layers to offload to [`ExecTarget::CpuSimd`] when `cpu_offload_moe`
    /// is enabled (`0` keeps all experts on device).
    pub offload_experts: usize,
}

impl BackendCaps {
    /// Capabilities for NVIDIA Blackwell (`sm_120a`).
    #[must_use]
    pub const fn cuda_sm120() -> Self {
        Self {
            profile: BackendProfile::CudaSm120,
            fused_add_rmsnorm: true,
            fused_rmsnorm_quant: true,
            fused_gate_up_silu: true,
            fused_linear_add: true,
            cpu_offload_moe: false,
            pdl_overlap: true,
            offload_experts: 0,
        }
    }

    /// Capabilities for NVIDIA Ada Lovelace (`sm_89`).
    #[must_use]
    pub const fn cuda_sm89() -> Self {
        Self {
            profile: BackendProfile::CudaSm89,
            fused_add_rmsnorm: true,
            fused_rmsnorm_quant: false,
            fused_gate_up_silu: true,
            fused_linear_add: true,
            cpu_offload_moe: false,
            pdl_overlap: false,
            offload_experts: 0,
        }
    }

    /// Capabilities for Apple Silicon Metal.
    #[must_use]
    pub const fn metal() -> Self {
        Self {
            profile: BackendProfile::Metal,
            fused_add_rmsnorm: true,
            fused_rmsnorm_quant: false,
            fused_gate_up_silu: true,
            fused_linear_add: true,
            cpu_offload_moe: false,
            pdl_overlap: false,
            offload_experts: 0,
        }
    }

    /// Capabilities for host CPU SIMD (`AVX-512` / `AVX2` / `NEON`).
    #[must_use]
    pub const fn cpu_simd() -> Self {
        Self {
            profile: BackendProfile::CpuSimd,
            fused_add_rmsnorm: true,
            fused_rmsnorm_quant: false,
            fused_gate_up_silu: true,
            fused_linear_add: false,
            cpu_offload_moe: true,
            pdl_overlap: false,
            offload_experts: usize::MAX,
        }
    }

    /// Capabilities for Vulkan compute.
    #[must_use]
    pub const fn vulkan() -> Self {
        Self {
            profile: BackendProfile::Vulkan,
            fused_add_rmsnorm: true,
            fused_rmsnorm_quant: false,
            fused_gate_up_silu: true,
            fused_linear_add: true,
            cpu_offload_moe: false,
            pdl_overlap: false,
            offload_experts: 0,
        }
    }

    /// Returns a copy with all fusions disabled (useful for baseline / parity testing).
    #[must_use]
    pub const fn unfused(mut self) -> Self {
        self.fused_add_rmsnorm = false;
        self.fused_rmsnorm_quant = false;
        self.fused_gate_up_silu = false;
        self.fused_linear_add = false;
        self
    }

    /// Enables hybrid CPU-SIMD offloading for `layers` distinct MoE layers.
    #[must_use]
    pub const fn with_offload_experts(mut self, layers: usize) -> Self {
        self.offload_experts = layers;
        if layers > 0 {
            self.cpu_offload_moe = true;
        }
        self
    }
}

/// Result of running [`optimize_graph`] against a target [`BackendCaps`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizationReport {
    /// Optimized and compacted SSA graph.
    pub graph: ModelGraph,
    /// Node count before optimization.
    pub original_nodes: usize,
    /// Node count after optimization.
    pub optimized_nodes: usize,
    /// Number of fusion rewrites applied.
    pub fused_count: usize,
    /// Number of distinct MoE layers assigned to [`ExecTarget::CpuSimd`].
    pub offloaded_moe_layers: usize,
    /// Human-readable log of applied rewrites.
    pub rewrites: Vec<String>,
}

/// Runs backend-aware fusion and MoE placement rewrites on `graph`.
#[must_use]
pub fn optimize_graph(graph: &ModelGraph, caps: &BackendCaps) -> OptimizationReport {
    let original_nodes = graph.nodes.len();
    let mut current = graph.clone();
    let mut fused_count = 0usize;
    let mut rewrites = Vec::new();

    if caps.fused_gate_up_silu {
        let (next, count) = fuse_gate_up_silu(&current, &mut rewrites);
        current = next;
        fused_count += count;
    }

    if caps.fused_add_rmsnorm {
        let (next, count) = fuse_add_rmsnorm(&current, &mut rewrites);
        current = next;
        fused_count += count;
    }

    if caps.fused_rmsnorm_quant {
        let (next, count) = fuse_rmsnorm_quant(&current, &mut rewrites);
        current = next;
        fused_count += count;
    }

    if caps.fused_linear_add {
        let (next, count) = fuse_linear_add(&current, &mut rewrites);
        current = next;
        fused_count += count;
    }

    let offloaded_moe_layers = apply_moe_placement(&mut current, caps, &mut rewrites);
    let compacted = compact_graph(&current);
    let optimized_nodes = compacted.nodes.len();

    OptimizationReport {
        graph: compacted,
        original_nodes,
        optimized_nodes,
        fused_count,
        offloaded_moe_layers,
        rewrites,
    }
}

fn consumer_and_producer_tables(
    graph: &ModelGraph,
) -> (Vec<usize>, Vec<Option<usize>>, HashSet<TensorId>) {
    let n = graph.tensors.len();
    let mut consumers = vec![0usize; n];
    let mut producers: Vec<Option<usize>> = vec![None; n];

    for (idx, node) in graph.nodes.iter().enumerate() {
        for &in_id in &node.inputs {
            consumers[in_id.index()] += 1;
        }
        for &out_id in &node.outputs {
            if producers[out_id.index()].is_none() {
                producers[out_id.index()] = Some(idx);
            }
        }
    }

    let outputs: HashSet<TensorId> = graph.outputs.iter().copied().collect();
    (consumers, producers, outputs)
}

fn is_single_use_activation(
    graph: &ModelGraph,
    id: TensorId,
    consumers: &[usize],
    outputs: &HashSet<TensorId>,
) -> bool {
    graph.tensor(id).kind == BufferKind::Activation
        && consumers[id.index()] == 1
        && !outputs.contains(&id)
}

fn fuse_gate_up_silu(graph: &ModelGraph, rewrites: &mut Vec<String>) -> (ModelGraph, usize) {
    let (consumers, producers, outputs) = consumer_and_producer_tables(graph);
    let mut deleted = vec![false; graph.nodes.len()];
    let mut replacements: Vec<Option<Node>> = vec![None; graph.nodes.len()];
    let mut count = 0usize;

    for (idx, node) in graph.nodes.iter().enumerate() {
        if node.op != OpKind::SiluMul || node.inputs.len() != 2 || node.outputs.len() != 1 {
            continue;
        }
        let gate_t = node.inputs[0];
        let up_t = node.inputs[1];
        if gate_t == up_t
            || !is_single_use_activation(graph, gate_t, &consumers, &outputs)
            || !is_single_use_activation(graph, up_t, &consumers, &outputs)
        {
            continue;
        }
        let (Some(g_idx), Some(u_idx)) = (producers[gate_t.index()], producers[up_t.index()])
        else {
            continue;
        };
        if g_idx == u_idx || deleted[g_idx] || deleted[u_idx] {
            continue;
        }
        let g_node = &graph.nodes[g_idx];
        let u_node = &graph.nodes[u_idx];

        let (
            OpKind::Linear {
                in_features: g_in,
                out_features: g_out,
                weight_dtype: g_dt,
                has_bias: false,
            },
            OpKind::Linear {
                in_features: u_in,
                out_features: u_out,
                weight_dtype: u_dt,
                has_bias: false,
            },
        ) = (&g_node.op, &u_node.op)
        else {
            continue;
        };

        if g_node.inputs.len() != 2
            || u_node.inputs.len() != 2
            || g_node.inputs[0] != u_node.inputs[0]
            || g_in != u_in
            || g_out != u_out
            || g_dt != u_dt
        {
            continue;
        }

        let x = g_node.inputs[0];
        let gate_w = g_node.inputs[1];
        let up_w = u_node.inputs[1];

        deleted[g_idx] = true;
        deleted[u_idx] = true;
        let label = format!("fused_gate_up_silu({})", node.label);
        replacements[idx] = Some(Node {
            id: node.id,
            op: OpKind::FusedGateUpSilu {
                in_features: *g_in,
                intermediate_size: *g_out,
                weight_dtype: *g_dt,
            },
            inputs: vec![x, gate_w, up_w],
            outputs: node.outputs.clone(),
            layer: node.layer,
            label: label.clone(),
        });
        rewrites.push(format!("FusedGateUpSilu: {label} (3 -> 1 nodes)"));
        count += 1;
    }

    (rebuild_nodes(graph, &deleted, replacements), count)
}

fn fuse_add_rmsnorm(graph: &ModelGraph, rewrites: &mut Vec<String>) -> (ModelGraph, usize) {
    let (consumers, producers, outputs) = consumer_and_producer_tables(graph);
    let mut deleted = vec![false; graph.nodes.len()];
    let mut replacements: Vec<Option<Node>> = vec![None; graph.nodes.len()];
    let mut count = 0usize;

    for (idx, node) in graph.nodes.iter().enumerate() {
        let OpKind::RmsNorm {
            eps,
            one_plus_weight,
        } = node.op
        else {
            continue;
        };
        if node.inputs.len() != 2 || node.outputs.len() != 1 {
            continue;
        }
        let sum_t = node.inputs[0];
        let norm_w = node.inputs[1];
        if !is_single_use_activation(graph, sum_t, &consumers, &outputs) {
            continue;
        }
        let Some(add_idx) = producers[sum_t.index()] else {
            continue;
        };
        if deleted[add_idx] {
            continue;
        }
        let add_node = &graph.nodes[add_idx];
        if add_node.op != OpKind::Add || add_node.inputs.len() != 2 {
            continue;
        }

        deleted[add_idx] = true;
        let label = format!("fused_add_rmsnorm({})", node.label);
        replacements[idx] = Some(Node {
            id: node.id,
            op: OpKind::FusedAddRmsNorm {
                eps,
                one_plus_weight,
            },
            inputs: vec![add_node.inputs[0], add_node.inputs[1], norm_w],
            outputs: node.outputs.clone(),
            layer: node.layer,
            label: label.clone(),
        });
        rewrites.push(format!("FusedAddRmsNorm: {label} (2 -> 1 nodes)"));
        count += 1;
    }

    (rebuild_nodes(graph, &deleted, replacements), count)
}

fn fuse_rmsnorm_quant(graph: &ModelGraph, rewrites: &mut Vec<String>) -> (ModelGraph, usize) {
    let (consumers, producers, outputs) = consumer_and_producer_tables(graph);
    let mut deleted = vec![false; graph.nodes.len()];
    let mut replacements: Vec<Option<Node>> = vec![None; graph.nodes.len()];
    let mut count = 0usize;

    for (idx, node) in graph.nodes.iter().enumerate() {
        let OpKind::CastQuant { dst_dtype } = node.op else {
            continue;
        };
        if node.inputs.len() != 1 || node.outputs.len() != 1 {
            continue;
        }
        let norm_t = node.inputs[0];
        if !is_single_use_activation(graph, norm_t, &consumers, &outputs) {
            continue;
        }
        let Some(norm_idx) = producers[norm_t.index()] else {
            continue;
        };
        if deleted[norm_idx] {
            continue;
        }
        let norm_node = &graph.nodes[norm_idx];
        let OpKind::RmsNorm {
            eps,
            one_plus_weight,
        } = norm_node.op
        else {
            continue;
        };
        if norm_node.inputs.len() != 2 {
            continue;
        }

        deleted[norm_idx] = true;
        let label = format!("fused_rmsnorm_quant({})", norm_node.label);
        replacements[idx] = Some(Node {
            id: node.id,
            op: OpKind::FusedRmsNormQuant {
                eps,
                one_plus_weight,
                dst_dtype,
            },
            inputs: norm_node.inputs.clone(),
            outputs: node.outputs.clone(),
            layer: norm_node.layer,
            label: label.clone(),
        });
        rewrites.push(format!(
            "FusedRmsNormQuant({dst_dtype}): {label} (2 -> 1 nodes)"
        ));
        count += 1;
    }

    (rebuild_nodes(graph, &deleted, replacements), count)
}

fn fuse_linear_add(graph: &ModelGraph, rewrites: &mut Vec<String>) -> (ModelGraph, usize) {
    let (consumers, producers, outputs) = consumer_and_producer_tables(graph);
    let mut deleted = vec![false; graph.nodes.len()];
    let mut replacements: Vec<Option<Node>> = vec![None; graph.nodes.len()];
    let mut count = 0usize;

    for (idx, node) in graph.nodes.iter().enumerate() {
        if node.op != OpKind::Add || node.inputs.len() != 2 || node.outputs.len() != 1 {
            continue;
        }
        let lhs = node.inputs[0];
        let rhs = node.inputs[1];

        // Prefer fusing the right-hand projection (typical `Add(residual, proj_out)`),
        // falling back to left-hand (`Add(proj_out, residual)`).
        let candidate = [(rhs, lhs), (lhs, rhs)]
            .into_iter()
            .find_map(|(proj, res)| {
                if !is_single_use_activation(graph, proj, &consumers, &outputs) {
                    return None;
                }
                let lin_idx = producers[proj.index()]?;
                if deleted[lin_idx] {
                    return None;
                }
                let lin_node = &graph.nodes[lin_idx];
                match lin_node.op {
                    OpKind::Linear {
                        in_features,
                        out_features,
                        weight_dtype,
                        has_bias: false,
                    } if lin_node.inputs.len() == 2 => {
                        Some((lin_idx, res, in_features, out_features, weight_dtype))
                    }
                    _ => None,
                }
            });

        let Some((lin_idx, residual, in_features, out_features, weight_dtype)) = candidate else {
            continue;
        };
        let lin_node = &graph.nodes[lin_idx];

        deleted[lin_idx] = true;
        let label = format!("fused_linear_add({})", lin_node.label);
        replacements[idx] = Some(Node {
            id: node.id,
            op: OpKind::FusedLinearAdd {
                in_features,
                out_features,
                weight_dtype,
            },
            inputs: vec![lin_node.inputs[0], lin_node.inputs[1], residual],
            outputs: node.outputs.clone(),
            layer: node.layer.or(lin_node.layer),
            label: label.clone(),
        });
        rewrites.push(format!("FusedLinearAdd: {label} (2 -> 1 nodes)"));
        count += 1;
    }

    (rebuild_nodes(graph, &deleted, replacements), count)
}

fn apply_moe_placement(
    graph: &mut ModelGraph,
    caps: &BackendCaps,
    rewrites: &mut Vec<String>,
) -> usize {
    let mut moe_layers = BTreeSet::new();
    let mut unlayered_moe_nodes = Vec::new();

    for (idx, node) in graph.nodes.iter().enumerate() {
        if matches!(node.op, OpKind::MoeExpertFfn { .. }) {
            if let Some(layer) = node.layer {
                moe_layers.insert(layer);
            } else {
                unlayered_moe_nodes.push(idx);
            }
        }
    }

    let offload_budget = if caps.cpu_offload_moe {
        caps.offload_experts
    } else {
        0
    };

    // Offload trailing distinct MoE layers first so early / hot layers stay on device.
    let ordered_layers: Vec<usize> = moe_layers.into_iter().collect();
    let offload_layer_count = offload_budget.min(ordered_layers.len());
    let offloaded_layers: HashSet<usize> = ordered_layers
        .iter()
        .rev()
        .take(offload_layer_count)
        .copied()
        .collect();

    let remaining_budget = offload_budget.saturating_sub(offload_layer_count);
    let offloaded_unlayered: HashSet<usize> = unlayered_moe_nodes
        .iter()
        .rev()
        .take(remaining_budget.min(unlayered_moe_nodes.len()))
        .copied()
        .collect();

    for (idx, node) in graph.nodes.iter_mut().enumerate() {
        if let OpKind::MoeExpertFfn { target, .. } = &mut node.op {
            let should_offload = node.layer.map_or_else(
                || offloaded_unlayered.contains(&idx),
                |l| offloaded_layers.contains(&l),
            );
            if should_offload {
                *target = ExecTarget::CpuSimd;
                rewrites.push(format!("OffloadMoeToCpuSimd: {}", node.label));
            } else if *target == ExecTarget::Auto {
                *target = ExecTarget::Device;
            }
        }
    }

    offload_layer_count + offloaded_unlayered.len()
}

fn rebuild_nodes(
    graph: &ModelGraph,
    deleted: &[bool],
    mut replacements: Vec<Option<Node>>,
) -> ModelGraph {
    let mut next_nodes = Vec::with_capacity(graph.nodes.len());
    for (idx, node) in graph.nodes.iter().enumerate() {
        if deleted[idx] {
            continue;
        }
        let mut kept = replacements[idx].take().unwrap_or_else(|| node.clone());
        kept.id = NodeId(u32::try_from(next_nodes.len()).expect("node count fits u32"));
        next_nodes.push(kept);
    }

    ModelGraph {
        name: graph.name.clone(),
        tensors: graph.tensors.clone(),
        nodes: next_nodes,
        inputs: graph.inputs.clone(),
        outputs: graph.outputs.clone(),
    }
}

/// Removes tensors no longer referenced by any node, graph input, or graph output and
/// reindexes all remaining [`TensorId`]s and [`NodeId`]s densely from `0`.
fn compact_graph(graph: &ModelGraph) -> ModelGraph {
    let mut live = vec![false; graph.tensors.len()];
    for &id in &graph.inputs {
        live[id.index()] = true;
    }
    for &id in &graph.outputs {
        live[id.index()] = true;
    }
    for node in &graph.nodes {
        for &id in &node.inputs {
            live[id.index()] = true;
        }
        for &id in &node.outputs {
            live[id.index()] = true;
        }
    }

    let mut remap: Vec<Option<TensorId>> = vec![None; graph.tensors.len()];
    let mut new_tensors = Vec::with_capacity(graph.tensors.len());
    for (old_idx, desc) in graph.tensors.iter().enumerate() {
        if !live[old_idx] {
            continue;
        }
        let new_id = TensorId(u32::try_from(new_tensors.len()).expect("tensor count fits u32"));
        remap[old_idx] = Some(new_id);
        let mut new_desc = desc.clone();
        new_desc.id = new_id;
        new_tensors.push(new_desc);
    }

    let map_id = |id: TensorId| remap[id.index()].expect("referenced tensor must be live");

    let new_nodes = graph
        .nodes
        .iter()
        .enumerate()
        .map(|(i, node)| Node {
            id: NodeId(u32::try_from(i).expect("node count fits u32")),
            op: node.op.clone(),
            inputs: node.inputs.iter().copied().map(map_id).collect(),
            outputs: node.outputs.iter().copied().map(map_id).collect(),
            layer: node.layer,
            label: node.label.clone(),
        })
        .collect();

    ModelGraph {
        name: graph.name.clone(),
        tensors: new_tensors,
        nodes: new_nodes,
        inputs: graph.inputs.iter().copied().map(map_id).collect(),
        outputs: graph.outputs.iter().copied().map(map_id).collect(),
    }
}
