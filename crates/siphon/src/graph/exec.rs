//! Backend execution contract ([`GraphBackend`]) and reference CPU `f32` interpreter
//! ([`ReferenceCpuBackend`]).
//!
//! Future backends (`siphon-metal`, `siphon-cpu`, `siphon-vulkan`, `siphon-runtime`) implement
//! [`GraphBackend`] against a [`ModelGraph`] and its static [`MemoryPlan`].
//! [`ReferenceCpuBackend`] executes directly on the planned shared activation arena buffer,
//! validating both numerical equivalence across fusion passes and arena zero-aliasing at runtime.

use std::collections::HashMap;

use anyhow::{Context as _, bail, ensure};

use super::{
    ir::{BufferKind, ModelGraph, OpKind, TensorId},
    lowering::BackendCaps,
    planner::MemoryPlan,
};

/// Host-side typed tensor payload passed into or returned from a [`GraphBackend`].
#[derive(Debug, Clone, PartialEq)]
pub enum TensorData {
    /// 32-bit floating point elements.
    F32(Vec<f32>),
    /// Unsigned 32-bit integer elements (e.g. token IDs, MoE expert indices).
    U32(Vec<u32>),
    /// Signed 32-bit integer elements (e.g. position IDs).
    I32(Vec<i32>),
}

impl TensorData {
    /// Borrows the underlying `f32` slice, or returns an error if the variant differs.
    pub fn as_f32(&self) -> anyhow::Result<&[f32]> {
        match self {
            Self::F32(v) => Ok(v),
            _ => bail!("expected TensorData::F32, got different variant"),
        }
    }

    /// Borrows the underlying `u32` slice, or returns an error if the variant differs.
    pub fn as_u32(&self) -> anyhow::Result<&[u32]> {
        match self {
            Self::U32(v) => Ok(v),
            _ => bail!("expected TensorData::U32, got different variant"),
        }
    }
}

/// Inputs and parameter weights supplied to [`GraphBackend::execute`].
#[derive(Debug, Clone, Default)]
pub struct GraphInputs {
    /// Concrete batch size `B` (must match [`MemoryPlan::batch`]).
    pub batch: usize,
    /// Concrete sequence length `S` (must match [`MemoryPlan::seq_len`]).
    pub seq_len: usize,
    /// Graph-level input tensor payloads keyed by [`TensorId`].
    pub tensors: HashMap<TensorId, TensorData>,
    /// Parameter weights keyed by `weight_key` (or tensor `name` fallback), stored as `f32`.
    pub weights: HashMap<String, Vec<f32>>,
}

/// Outputs produced by [`GraphBackend::execute`].
#[derive(Debug, Clone, Default)]
pub struct GraphOutputs {
    /// Materialized graph output tensors keyed by [`TensorId`].
    pub tensors: HashMap<TensorId, TensorData>,
}

/// Execution backend contract for lowered [`ModelGraph`]s.
pub trait GraphBackend {
    /// Human-readable backend identifier (e.g. `"reference-cpu"`, `"metal"`, `"cuda-sm120"`).
    fn name(&self) -> &'static str;

    /// Fusion and hardware placement capabilities advertised by this backend.
    fn caps(&self) -> BackendCaps;

    /// Executes `graph` using `plan`'s static activation arena layout on `inputs`.
    fn execute(
        &mut self,
        graph: &ModelGraph,
        plan: &MemoryPlan,
        inputs: &GraphInputs,
    ) -> anyhow::Result<GraphOutputs>;
}

/// Pure-Rust `f32` reference graph interpreter executing directly on [`MemoryPlan::arena`].
#[derive(Debug, Clone)]
pub struct ReferenceCpuBackend {
    caps: BackendCaps,
}

impl Default for ReferenceCpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl ReferenceCpuBackend {
    /// Creates a reference CPU backend advertising full fusion support so both unfused and
    /// fused graphs can be executed and numerically compared.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            caps: BackendCaps::cpu_simd(),
        }
    }

    /// Creates a reference CPU backend with custom [`BackendCaps`].
    #[must_use]
    pub const fn with_caps(caps: BackendCaps) -> Self {
        Self { caps }
    }
}

impl GraphBackend for ReferenceCpuBackend {
    fn name(&self) -> &'static str {
        "reference-cpu-f32"
    }

    fn caps(&self) -> BackendCaps {
        self.caps
    }

    #[expect(
        clippy::too_many_lines,
        reason = "reference interpreter dispatch over canonical and fused graph operators"
    )]
    fn execute(
        &mut self,
        graph: &ModelGraph,
        plan: &MemoryPlan,
        inputs: &GraphInputs,
    ) -> anyhow::Result<GraphOutputs> {
        graph.validate()?;
        plan.verify_no_overlap()?;
        ensure!(
            inputs.batch == plan.batch && inputs.seq_len == plan.seq_len,
            "input dims ({}, {}) do not match memory plan ({}, {})",
            inputs.batch,
            inputs.seq_len,
            plan.batch,
            plan.seq_len
        );

        let rows = inputs.batch * inputs.seq_len;
        let mut arena = vec![0u8; plan.arena_bytes];

        for node in &graph.nodes {
            match &node.op {
                OpKind::Embed {
                    vocab_size,
                    hidden_size,
                } => {
                    let tokens = read_u32(graph, plan, inputs, &arena, node.inputs[0])?;
                    let w = read_f32(graph, plan, inputs, &arena, node.inputs[1])?;
                    ensure!(
                        w.len() == vocab_size * hidden_size,
                        "embed weight len {} != {}*{}",
                        w.len(),
                        vocab_size,
                        hidden_size
                    );
                    let mut out = vec![0.0_f32; tokens.len() * hidden_size];
                    for (r, &tok) in tokens.iter().enumerate() {
                        let t = tok as usize;
                        ensure!(t < *vocab_size, "token id {t} >= vocab_size {vocab_size}");
                        out[r * hidden_size..(r + 1) * hidden_size]
                            .copy_from_slice(&w[t * hidden_size..(t + 1) * hidden_size]);
                    }
                    write_f32(plan, &mut arena, node.outputs[0], &out)?;
                }

                OpKind::RmsNorm {
                    eps,
                    one_plus_weight,
                }
                | OpKind::FusedRmsNormQuant {
                    eps,
                    one_plus_weight,
                    ..
                } => {
                    let x = read_f32(graph, plan, inputs, &arena, node.inputs[0])?;
                    let w = read_f32(graph, plan, inputs, &arena, node.inputs[1])?;
                    let out = rms_norm_rows(&x, &w, rows, *eps, *one_plus_weight)?;
                    write_f32(plan, &mut arena, node.outputs[0], &out)?;
                }

                OpKind::Linear {
                    in_features,
                    out_features,
                    has_bias,
                    ..
                } => {
                    let x = read_f32(graph, plan, inputs, &arena, node.inputs[0])?;
                    let w = read_f32(graph, plan, inputs, &arena, node.inputs[1])?;
                    let bias = if *has_bias {
                        Some(read_f32(graph, plan, inputs, &arena, node.inputs[2])?)
                    } else {
                        None
                    };
                    let out =
                        linear_rows(&x, &w, bias.as_deref(), rows, *in_features, *out_features)?;
                    write_f32(plan, &mut arena, node.outputs[0], &out)?;
                }

                OpKind::Rope {
                    head_dim,
                    rope_theta,
                    partial_rotary_dim,
                    ..
                } => {
                    let q = read_f32(graph, plan, inputs, &arena, node.inputs[0])?;
                    let k = read_f32(graph, plan, inputs, &arena, node.inputs[1])?;
                    let rot_dim = partial_rotary_dim.unwrap_or(*head_dim);
                    let q_rot = apply_rope(
                        &q,
                        inputs.batch,
                        inputs.seq_len,
                        *head_dim,
                        rot_dim,
                        *rope_theta,
                    )?;
                    let k_rot = apply_rope(
                        &k,
                        inputs.batch,
                        inputs.seq_len,
                        *head_dim,
                        rot_dim,
                        *rope_theta,
                    )?;
                    write_f32(plan, &mut arena, node.outputs[0], &q_rot)?;
                    write_f32(plan, &mut arena, node.outputs[1], &k_rot)?;
                }

                OpKind::Sdpa {
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    causal,
                    sliding_window,
                    ..
                } => {
                    let q = read_f32(graph, plan, inputs, &arena, node.inputs[0])?;
                    let k = read_f32(graph, plan, inputs, &arena, node.inputs[1])?;
                    let v = read_f32(graph, plan, inputs, &arena, node.inputs[2])?;
                    let out = sdpa_f32(
                        &q,
                        &k,
                        &v,
                        inputs.batch,
                        inputs.seq_len,
                        *num_q_heads,
                        *num_kv_heads,
                        *head_dim,
                        *causal,
                        *sliding_window,
                    )?;
                    write_f32(plan, &mut arena, node.outputs[0], &out)?;
                }

                OpKind::SiluMul => {
                    let gate = read_f32(graph, plan, inputs, &arena, node.inputs[0])?;
                    let up = read_f32(graph, plan, inputs, &arena, node.inputs[1])?;
                    ensure!(gate.len() == up.len(), "SiluMul shape mismatch");
                    let out: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
                    write_f32(plan, &mut arena, node.outputs[0], &out)?;
                }

                OpKind::Gelu => {
                    let x = read_f32(graph, plan, inputs, &arena, node.inputs[0])?;
                    let out: Vec<f32> = x.iter().map(|&v| gelu_tanh(v)).collect();
                    write_f32(plan, &mut arena, node.outputs[0], &out)?;
                }

                OpKind::Add => {
                    let lhs = read_f32(graph, plan, inputs, &arena, node.inputs[0])?;
                    let rhs = read_f32(graph, plan, inputs, &arena, node.inputs[1])?;
                    ensure!(lhs.len() == rhs.len(), "Add shape mismatch");
                    let out: Vec<f32> = lhs.iter().zip(&rhs).map(|(&a, &b)| a + b).collect();
                    write_f32(plan, &mut arena, node.outputs[0], &out)?;
                }

                OpKind::Mul => {
                    let lhs = read_f32(graph, plan, inputs, &arena, node.inputs[0])?;
                    let rhs = read_f32(graph, plan, inputs, &arena, node.inputs[1])?;
                    ensure!(lhs.len() == rhs.len(), "Mul shape mismatch");
                    let out: Vec<f32> = lhs.iter().zip(&rhs).map(|(&a, &b)| a * b).collect();
                    write_f32(plan, &mut arena, node.outputs[0], &out)?;
                }

                OpKind::CastQuant { .. } => {
                    let x = read_f32(graph, plan, inputs, &arena, node.inputs[0])?;
                    write_f32(plan, &mut arena, node.outputs[0], &x)?;
                }

                OpKind::MoeRoute {
                    num_experts,
                    top_k,
                    norm_topk_prob,
                } => {
                    let x = read_f32(graph, plan, inputs, &arena, node.inputs[0])?;
                    let w = read_f32(graph, plan, inputs, &arena, node.inputs[1])?;
                    let hidden = x.len() / rows;
                    let logits = linear_rows(&x, &w, None, rows, hidden, *num_experts)?;
                    let (indices, weights) =
                        moe_route_rows(&logits, rows, *num_experts, *top_k, *norm_topk_prob)?;
                    write_u32(plan, &mut arena, node.outputs[0], &indices)?;
                    write_f32(plan, &mut arena, node.outputs[1], &weights)?;
                }

                OpKind::MoeExpertFfn {
                    num_experts,
                    top_k,
                    hidden_size,
                    intermediate_size,
                    ..
                } => {
                    let x = read_f32(graph, plan, inputs, &arena, node.inputs[0])?;
                    let indices = read_u32(graph, plan, inputs, &arena, node.inputs[1])?;
                    let weights = read_f32(graph, plan, inputs, &arena, node.inputs[2])?;
                    let experts_w = read_f32(graph, plan, inputs, &arena, node.inputs[3])?;
                    let out = moe_expert_ffn_rows(
                        &x,
                        &indices,
                        &weights,
                        &experts_w,
                        rows,
                        *num_experts,
                        *top_k,
                        *hidden_size,
                        *intermediate_size,
                    )?;
                    write_f32(plan, &mut arena, node.outputs[0], &out)?;
                }

                OpKind::LmHead {
                    vocab_size,
                    hidden_size,
                    ..
                } => {
                    let x = read_f32(graph, plan, inputs, &arena, node.inputs[0])?;
                    let w = read_f32(graph, plan, inputs, &arena, node.inputs[1])?;
                    let out = linear_rows(&x, &w, None, rows, *hidden_size, *vocab_size)?;
                    write_f32(plan, &mut arena, node.outputs[0], &out)?;
                }

                OpKind::Sample => {
                    let logits = read_f32(graph, plan, inputs, &arena, node.inputs[0])?;
                    let vocab = logits.len() / rows;
                    let mut toks = Vec::with_capacity(rows);
                    for r in 0..rows {
                        let row = &logits[r * vocab..(r + 1) * vocab];
                        let best = row
                            .iter()
                            .enumerate()
                            .max_by(|(_, a), (_, b)| a.total_cmp(b))
                            .map_or(0, |(idx, _)| idx);
                        toks.push(u32::try_from(best).expect("vocab index fits u32"));
                    }
                    write_u32(plan, &mut arena, node.outputs[0], &toks)?;
                }

                OpKind::FusedAddRmsNorm {
                    eps,
                    one_plus_weight,
                } => {
                    let lhs = read_f32(graph, plan, inputs, &arena, node.inputs[0])?;
                    let rhs = read_f32(graph, plan, inputs, &arena, node.inputs[1])?;
                    let w = read_f32(graph, plan, inputs, &arena, node.inputs[2])?;
                    ensure!(lhs.len() == rhs.len(), "FusedAddRmsNorm shape mismatch");
                    let sum: Vec<f32> = lhs.iter().zip(&rhs).map(|(&a, &b)| a + b).collect();
                    let out = rms_norm_rows(&sum, &w, rows, *eps, *one_plus_weight)?;
                    write_f32(plan, &mut arena, node.outputs[0], &out)?;
                }

                OpKind::FusedGateUpSilu {
                    in_features,
                    intermediate_size,
                    ..
                } => {
                    let x = read_f32(graph, plan, inputs, &arena, node.inputs[0])?;
                    let gate_w = read_f32(graph, plan, inputs, &arena, node.inputs[1])?;
                    let up_w = read_f32(graph, plan, inputs, &arena, node.inputs[2])?;
                    let gate =
                        linear_rows(&x, &gate_w, None, rows, *in_features, *intermediate_size)?;
                    let up = linear_rows(&x, &up_w, None, rows, *in_features, *intermediate_size)?;
                    let out: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
                    write_f32(plan, &mut arena, node.outputs[0], &out)?;
                }

                OpKind::FusedLinearAdd {
                    in_features,
                    out_features,
                    ..
                } => {
                    let x = read_f32(graph, plan, inputs, &arena, node.inputs[0])?;
                    let w = read_f32(graph, plan, inputs, &arena, node.inputs[1])?;
                    let res = read_f32(graph, plan, inputs, &arena, node.inputs[2])?;
                    let mut out = linear_rows(&x, &w, None, rows, *in_features, *out_features)?;
                    ensure!(out.len() == res.len(), "FusedLinearAdd residual mismatch");
                    for (o, &r) in out.iter_mut().zip(&res) {
                        *o += r;
                    }
                    write_f32(plan, &mut arena, node.outputs[0], &out)?;
                }

                other => {
                    bail!(
                        "ReferenceCpuBackend does not yet implement op {} (node {})",
                        other.canonical_name(),
                        node.label
                    );
                }
            }
        }

        let mut outputs = HashMap::new();
        for &out_id in &graph.outputs {
            let desc = graph.tensor(out_id);
            let data = match desc.dtype {
                super::ir::DType::U32 => {
                    TensorData::U32(read_u32(graph, plan, inputs, &arena, out_id)?)
                }
                _ => TensorData::F32(read_f32(graph, plan, inputs, &arena, out_id)?),
            };
            outputs.insert(out_id, data);
        }

        Ok(GraphOutputs { tensors: outputs })
    }
}

fn read_f32(
    graph: &ModelGraph,
    plan: &MemoryPlan,
    inputs: &GraphInputs,
    arena: &[u8],
    id: TensorId,
) -> anyhow::Result<Vec<f32>> {
    let desc = graph.tensor(id);
    match desc.kind {
        BufferKind::Input => inputs
            .tensors
            .get(&id)
            .with_context(|| format!("missing graph input {id} ({})", desc.name))?
            .as_f32()
            .map(<[f32]>::to_vec),
        BufferKind::Weight => {
            let key = desc.weight_key.as_deref().unwrap_or(&desc.name);
            inputs
                .weights
                .get(key)
                .or_else(|| inputs.weights.get(&desc.name))
                .cloned()
                .with_context(|| format!("missing weight {key:?} (tensor {})", desc.name))
        }
        BufferKind::Activation => {
            let alloc = plan
                .arena
                .get(id)
                .with_context(|| format!("activation {id} ({}) missing from arena", desc.name))?;
            let bytes = &arena[alloc.offset..alloc.offset + alloc.byte_size];
            ensure!(
                bytes.len().is_multiple_of(4),
                "f32 activation {} byte_size {} not divisible by 4",
                desc.name,
                bytes.len()
            );
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect())
        }
        other => bail!(
            "unsupported read_f32 buffer kind {other:?} for {}",
            desc.name
        ),
    }
}

fn read_u32(
    graph: &ModelGraph,
    plan: &MemoryPlan,
    inputs: &GraphInputs,
    arena: &[u8],
    id: TensorId,
) -> anyhow::Result<Vec<u32>> {
    let desc = graph.tensor(id);
    match desc.kind {
        BufferKind::Input => inputs
            .tensors
            .get(&id)
            .with_context(|| format!("missing graph input {id} ({})", desc.name))?
            .as_u32()
            .map(<[u32]>::to_vec),
        BufferKind::Activation => {
            let alloc = plan
                .arena
                .get(id)
                .with_context(|| format!("activation {id} ({}) missing from arena", desc.name))?;
            let bytes = &arena[alloc.offset..alloc.offset + alloc.byte_size];
            ensure!(
                bytes.len().is_multiple_of(4),
                "u32 activation {} byte_size {} not divisible by 4",
                desc.name,
                bytes.len()
            );
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect())
        }
        other => bail!(
            "unsupported read_u32 buffer kind {other:?} for {}",
            desc.name
        ),
    }
}

fn write_f32(
    plan: &MemoryPlan,
    arena: &mut [u8],
    id: TensorId,
    data: &[f32],
) -> anyhow::Result<()> {
    let alloc = plan
        .arena
        .get(id)
        .with_context(|| format!("activation {id} missing from memory plan"))?;
    let expected = data.len() * 4;
    ensure!(
        alloc.byte_size == expected,
        "arena write mismatch for {id} ({}): planned {} B, writing {} B",
        alloc.name,
        alloc.byte_size,
        expected
    );
    let dst = &mut arena[alloc.offset..alloc.offset + alloc.byte_size];
    for (chunk, &val) in dst.as_chunks_mut::<4>().0.iter_mut().zip(data) {
        *chunk = val.to_le_bytes();
    }
    Ok(())
}

fn write_u32(
    plan: &MemoryPlan,
    arena: &mut [u8],
    id: TensorId,
    data: &[u32],
) -> anyhow::Result<()> {
    let alloc = plan
        .arena
        .get(id)
        .with_context(|| format!("activation {id} missing from memory plan"))?;
    let expected = data.len() * 4;
    ensure!(
        alloc.byte_size == expected,
        "arena write mismatch for {id} ({}): planned {} B, writing {} B",
        alloc.name,
        alloc.byte_size,
        expected
    );
    let dst = &mut arena[alloc.offset..alloc.offset + alloc.byte_size];
    for (chunk, &val) in dst.as_chunks_mut::<4>().0.iter_mut().zip(data) {
        *chunk = val.to_le_bytes();
    }
    Ok(())
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

fn rms_norm_rows(
    x: &[f32],
    w: &[f32],
    rows: usize,
    eps: f32,
    one_plus_weight: bool,
) -> anyhow::Result<Vec<f32>> {
    ensure!(
        rows > 0 && x.len().is_multiple_of(rows),
        "invalid rmsnorm rows"
    );
    let cols = x.len() / rows;
    ensure!(w.len() == cols, "rmsnorm weight len {} != {cols}", w.len());
    let mut out = vec![0.0_f32; x.len()];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let mean_sq = row.iter().map(|&v| v * v).sum::<f32>() / (cols as f32);
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        let dst = &mut out[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let scale = if one_plus_weight { 1.0 + w[c] } else { w[c] };
            dst[c] = row[c] * inv_rms * scale;
        }
    }
    Ok(out)
}

fn linear_rows(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    in_features: usize,
    out_features: usize,
) -> anyhow::Result<Vec<f32>> {
    ensure!(
        x.len() == rows * in_features,
        "linear input len {} != {}*{}",
        x.len(),
        rows,
        in_features
    );
    ensure!(
        w.len() == out_features * in_features,
        "linear weight len {} != {}*{}",
        w.len(),
        out_features,
        in_features
    );
    if let Some(b) = bias {
        ensure!(b.len() == out_features, "linear bias len mismatch");
    }
    let mut out = vec![0.0_f32; rows * out_features];
    for r in 0..rows {
        let x_row = &x[r * in_features..(r + 1) * in_features];
        for o in 0..out_features {
            let w_row = &w[o * in_features..(o + 1) * in_features];
            let mut acc = bias.map_or(0.0, |b| b[o]);
            for k in 0..in_features {
                acc += x_row[k] * w_row[k];
            }
            out[r * out_features + o] = acc;
        }
    }
    Ok(out)
}

fn apply_rope(
    x: &[f32],
    batch: usize,
    seq_len: usize,
    head_dim: usize,
    rot_dim: usize,
    theta: f64,
) -> anyhow::Result<Vec<f32>> {
    let rows = batch * seq_len;
    ensure!(
        x.len().is_multiple_of(rows * head_dim),
        "rope shape mismatch"
    );
    let num_heads = x.len() / (rows * head_dim);
    let half = rot_dim / 2;
    let mut out = x.to_vec();

    for b in 0..batch {
        for s in 0..seq_len {
            let row = b * seq_len + s;
            let pos = s as f64;
            for h in 0..num_heads {
                let base = (row * num_heads + h) * head_dim;
                for i in 0..half {
                    let freq = 1.0 / theta.powf((2 * i) as f64 / (rot_dim as f64));
                    let angle = pos * freq;
                    let (sin_a, cos_a) = (angle.sin() as f32, angle.cos() as f32);
                    let x0 = x[base + i];
                    let x1 = x[base + i + half];
                    out[base + i] = x0 * cos_a - x1 * sin_a;
                    out[base + i + half] = x0 * sin_a + x1 * cos_a;
                }
            }
        }
    }
    Ok(out)
}

#[expect(
    clippy::too_many_arguments,
    reason = "self-contained reference GQA scaled dot-product attention kernel"
)]
fn sdpa_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    seq_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    causal: bool,
    sliding_window: Option<usize>,
) -> anyhow::Result<Vec<f32>> {
    ensure!(
        num_q_heads.is_multiple_of(num_kv_heads),
        "invalid GQA ratio"
    );
    let group_size = num_q_heads / num_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0_f32; batch * seq_len * num_q_heads * head_dim];

    for b in 0..batch {
        for q_pos in 0..seq_len {
            let k_end = if causal { q_pos + 1 } else { seq_len };
            let k_start = sliding_window.map_or(0, |w| k_end.saturating_sub(w));
            for qh in 0..num_q_heads {
                let kvh = qh / group_size;
                let q_off = ((b * seq_len + q_pos) * num_q_heads + qh) * head_dim;
                let q_vec = &q[q_off..q_off + head_dim];

                let mut scores = Vec::with_capacity(k_end - k_start);
                let mut max_score = f32::NEG_INFINITY;
                for k_pos in k_start..k_end {
                    let k_off = ((b * seq_len + k_pos) * num_kv_heads + kvh) * head_dim;
                    let k_vec = &k[k_off..k_off + head_dim];
                    let dot: f32 = q_vec.iter().zip(k_vec).map(|(&a, &c)| a * c).sum();
                    let s = dot * scale;
                    max_score = max_score.max(s);
                    scores.push(s);
                }

                let mut denom = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - max_score).exp();
                    denom += *s;
                }

                let o_off = ((b * seq_len + q_pos) * num_q_heads + qh) * head_dim;
                for (idx, k_pos) in (k_start..k_end).enumerate() {
                    let prob = scores[idx] / denom;
                    let v_off = ((b * seq_len + k_pos) * num_kv_heads + kvh) * head_dim;
                    for d in 0..head_dim {
                        out[o_off + d] += prob * v[v_off + d];
                    }
                }
            }
        }
    }
    Ok(out)
}

fn moe_route_rows(
    logits: &[f32],
    rows: usize,
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
) -> anyhow::Result<(Vec<u32>, Vec<f32>)> {
    ensure!(
        top_k <= num_experts,
        "top_k {top_k} > num_experts {num_experts}"
    );
    let mut indices = Vec::with_capacity(rows * top_k);
    let mut weights = Vec::with_capacity(rows * top_k);

    for r in 0..rows {
        let row = &logits[r * num_experts..(r + 1) * num_experts];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|&v| (v - max_v).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let mut pairs: Vec<(usize, f32)> = exps
            .iter()
            .enumerate()
            .map(|(i, &e)| (i, e / sum))
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        pairs.truncate(top_k);
        let norm = if norm_topk_prob {
            pairs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-12)
        } else {
            1.0
        };
        for (idx, prob) in pairs {
            indices.push(u32::try_from(idx).expect("expert idx fits u32"));
            weights.push(prob / norm);
        }
    }
    Ok((indices, weights))
}

#[expect(
    clippy::too_many_arguments,
    reason = "reference routed SwiGLU MoE expert FFN execution"
)]
fn moe_expert_ffn_rows(
    x: &[f32],
    indices: &[u32],
    weights: &[f32],
    experts_w: &[f32],
    rows: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
) -> anyhow::Result<Vec<f32>> {
    let mat_elems = intermediate_size * hidden_size;
    let expert_stride = 3 * mat_elems;
    ensure!(
        experts_w.len() == num_experts * expert_stride,
        "experts weight len {} != {}*3*{}*{}",
        experts_w.len(),
        num_experts,
        intermediate_size,
        hidden_size
    );
    let mut out = vec![0.0_f32; rows * hidden_size];
    for r in 0..rows {
        let x_row = &x[r * hidden_size..(r + 1) * hidden_size];
        for slot in 0..top_k {
            let e = indices[r * top_k + slot] as usize;
            let w_scale = weights[r * top_k + slot];
            let base = e * expert_stride;
            let gate_w = &experts_w[base..base + mat_elems];
            let up_w = &experts_w[base + mat_elems..base + 2 * mat_elems];
            let down_w = &experts_w[base + 2 * mat_elems..base + 3 * mat_elems];

            let mut act = vec![0.0_f32; intermediate_size];
            for i in 0..intermediate_size {
                let g_row = &gate_w[i * hidden_size..(i + 1) * hidden_size];
                let u_row = &up_w[i * hidden_size..(i + 1) * hidden_size];
                let mut g = 0.0_f32;
                let mut u = 0.0_f32;
                for k in 0..hidden_size {
                    g += x_row[k] * g_row[k];
                    u += x_row[k] * u_row[k];
                }
                act[i] = silu(g) * u;
            }
            for o in 0..hidden_size {
                let d_row = &down_w[o * intermediate_size..(o + 1) * intermediate_size];
                let mut acc = 0.0_f32;
                for i in 0..intermediate_size {
                    acc += act[i] * d_row[i];
                }
                out[r * hidden_size + o] += w_scale * acc;
            }
        }
    }
    Ok(out)
}
