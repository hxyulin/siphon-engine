//! Multi-core SIMD [`GraphBackend`] for Siphon (`ARM64 NEON`, `x86_64 AVX-512 / AVX2+FMA`,
//! and scalar fallback) parallelized across CPU cores via `rayon`.
//!
//! [`CpuSimdBackend`] executes directly on [`MemoryPlan`]'s packed [`ActivationArena`] with
//! zero-copy aligned tensor slices and reusable scratch memory across invocations.

pub mod simd;

/// Build-time Laminar-generated C++20 SIMD kernel sources emitted by `siphon-kernels`.
pub mod laminar_kernels {
    include!(concat!(env!("OUT_DIR"), "/laminar_cpu_kernels.rs"));

    /// Content hash of all build-time Laminar CPU kernels.
    pub const KERNELS_HASH: &str = env!("SIPHON_CPU_KERNELS_HASH");
}

use std::collections::HashMap;

use anyhow::{Context as _, bail, ensure};
use rayon::prelude::*;
use siphon::graph::{
    BackendCaps, BufferKind, DType, GraphBackend, GraphInputs, GraphOutputs, MemoryPlan,
    ModelGraph, OpKind, TensorData, TensorId,
};

pub use simd::{
    CpuIsa, Q4_BLOCK_BYTES, Q4_BLOCK_SIZE, Q4Block, dot_f32, dot_q4, fused_gate_up_silu_q4_f32,
    gemv_f32, gemv_q4_f32, quantize_q4_matrix,
};

/// 64-byte cache-line-aligned backing block for the shared activation arena.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct CacheLine([u32; 16]);

/// Reusable 64-byte aligned activation arena supporting zero-copy `&[f32]` / `&mut [f32]`
/// and `&[u32]` / `&mut [u32]` views over non-overlapping planned allocations.
#[derive(Default)]
struct AlignedArena {
    blocks: Vec<CacheLine>,
    byte_len: usize,
}

impl AlignedArena {
    fn ensure_len(&mut self, bytes: usize) {
        let needed_blocks = bytes.div_ceil(64);
        if self.blocks.len() < needed_blocks {
            self.blocks.resize(needed_blocks, CacheLine([0u32; 16]));
        }
        self.byte_len = bytes;
    }

    fn as_u32_ptr(&self) -> *const u32 {
        self.blocks.as_ptr().cast::<u32>()
    }

    fn as_u32_mut_ptr(&mut self) -> *mut u32 {
        self.blocks.as_mut_ptr().cast::<u32>()
    }

    fn read_f32_slice(&self, offset: usize, byte_size: usize) -> anyhow::Result<&[f32]> {
        ensure!(
            offset.is_multiple_of(4) && byte_size.is_multiple_of(4),
            "unaligned f32 arena access offset={offset} byte_size={byte_size}"
        );
        ensure!(
            offset.saturating_add(byte_size) <= self.byte_len,
            "arena read [{offset}..{}) exceeds arena len {}",
            offset.saturating_add(byte_size),
            self.byte_len
        );
        // SAFETY: `self.blocks` is 64-byte aligned (`[u32; 16]`), `offset` and `byte_size` are
        // multiples of 4, and the range is strictly within `self.byte_len <= self.blocks.len() * 64`.
        Ok(unsafe {
            std::slice::from_raw_parts(
                self.as_u32_ptr().add(offset / 4).cast::<f32>(),
                byte_size / 4,
            )
        })
    }

    fn read_u32_slice(&self, offset: usize, byte_size: usize) -> anyhow::Result<&[u32]> {
        ensure!(
            offset.is_multiple_of(4) && byte_size.is_multiple_of(4),
            "unaligned u32 arena access offset={offset} byte_size={byte_size}"
        );
        ensure!(
            offset.saturating_add(byte_size) <= self.byte_len,
            "arena read [{offset}..{}) exceeds arena len {}",
            offset.saturating_add(byte_size),
            self.byte_len
        );
        // SAFETY: `self.blocks` is 64-byte aligned (`[u32; 16]`), `offset` and `byte_size` are
        // multiples of 4, and the range is strictly within `self.byte_len <= self.blocks.len() * 64`.
        Ok(unsafe { std::slice::from_raw_parts(self.as_u32_ptr().add(offset / 4), byte_size / 4) })
    }

    fn write_f32_slice_mut(
        &mut self,
        offset: usize,
        byte_size: usize,
    ) -> anyhow::Result<&mut [f32]> {
        ensure!(
            offset.is_multiple_of(4) && byte_size.is_multiple_of(4),
            "unaligned f32 arena write offset={offset} byte_size={byte_size}"
        );
        ensure!(
            offset.saturating_add(byte_size) <= self.byte_len,
            "arena write [{offset}..{}) exceeds arena len {}",
            offset.saturating_add(byte_size),
            self.byte_len
        );
        // SAFETY: `self.blocks` is 64-byte aligned (`[u32; 16]`), `offset` and `byte_size` are
        // multiples of 4, and `&mut self` grants exclusive access.
        Ok(unsafe {
            std::slice::from_raw_parts_mut(
                self.as_u32_mut_ptr().add(offset / 4).cast::<f32>(),
                byte_size / 4,
            )
        })
    }

    fn write_u32_slice_mut(
        &mut self,
        offset: usize,
        byte_size: usize,
    ) -> anyhow::Result<&mut [u32]> {
        ensure!(
            offset.is_multiple_of(4) && byte_size.is_multiple_of(4),
            "unaligned u32 arena write offset={offset} byte_size={byte_size}"
        );
        ensure!(
            offset.saturating_add(byte_size) <= self.byte_len,
            "arena write [{offset}..{}) exceeds arena len {}",
            offset.saturating_add(byte_size),
            self.byte_len
        );
        // SAFETY: `self.blocks` is 64-byte aligned (`[u32; 16]`), `offset` and `byte_size` are
        // multiples of 4, and `&mut self` grants exclusive access.
        Ok(unsafe {
            std::slice::from_raw_parts_mut(self.as_u32_mut_ptr().add(offset / 4), byte_size / 4)
        })
    }
}

/// Multi-core SIMD CPU implementation of [`GraphBackend`].
pub struct CpuSimdBackend {
    isa: CpuIsa,
    caps: BackendCaps,
    arena: AlignedArena,
    /// Reusable temporary output buffer for nodes whose inputs reside in the same arena,
    /// keeping aliasing 100% impossible in safe Rust before copying or writing directly.
    scratch_f32: Vec<f32>,
    scratch_u32: Vec<u32>,
}

impl Default for CpuSimdBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuSimdBackend {
    /// Creates a new `CpuSimdBackend` using the widest detected host SIMD ISA.
    #[must_use]
    pub fn new() -> Self {
        Self {
            isa: CpuIsa::detect(),
            caps: BackendCaps::cpu_simd(),
            arena: AlignedArena::default(),
            scratch_f32: Vec::new(),
            scratch_u32: Vec::new(),
        }
    }

    /// Creates a `CpuSimdBackend` advertising custom [`BackendCaps`].
    #[must_use]
    pub fn with_caps(caps: BackendCaps) -> Self {
        Self {
            isa: CpuIsa::detect(),
            caps,
            arena: AlignedArena::default(),
            scratch_f32: Vec::new(),
            scratch_u32: Vec::new(),
        }
    }

    /// Returns the detected host SIMD ISA (`Neon`, `Avx512`, `Avx2Fma`, or `Scalar`).
    #[must_use]
    pub const fn isa(&self) -> CpuIsa {
        self.isa
    }

    /// Returns the number of `rayon` worker threads available for parallel execution.
    #[must_use]
    pub fn num_threads(&self) -> usize {
        rayon::current_num_threads()
    }
}

impl GraphBackend for CpuSimdBackend {
    fn name(&self) -> &'static str {
        match self.isa {
            CpuIsa::Neon => "cpu-simd-neon",
            CpuIsa::Avx512 => "cpu-simd-avx512",
            CpuIsa::Avx2Fma => "cpu-simd-avx2",
            CpuIsa::Scalar => "cpu-simd-scalar",
        }
    }

    fn caps(&self) -> BackendCaps {
        self.caps
    }

    #[expect(
        clippy::too_many_lines,
        reason = "full canonical and fused operator dispatch on the planned activation arena"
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
        self.arena.ensure_len(plan.arena_bytes);

        for node in &graph.nodes {
            match &node.op {
                OpKind::Embed {
                    vocab_size,
                    hidden_size,
                } => {
                    let tokens = read_u32_ref(graph, plan, inputs, &self.arena, node.inputs[0])?;
                    let w = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[1])?;
                    ensure!(
                        w.len() == vocab_size * hidden_size,
                        "embed weight len {} != {}*{}",
                        w.len(),
                        vocab_size,
                        hidden_size
                    );
                    self.scratch_f32.resize(tokens.len() * hidden_size, 0.0);
                    for (r, &tok) in tokens.iter().enumerate() {
                        let t = tok as usize;
                        ensure!(t < *vocab_size, "token id {t} >= vocab_size {vocab_size}");
                        self.scratch_f32[r * hidden_size..(r + 1) * hidden_size]
                            .copy_from_slice(&w[t * hidden_size..(t + 1) * hidden_size]);
                    }
                    write_f32_arena(plan, &mut self.arena, node.outputs[0], &self.scratch_f32)?;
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
                    let x = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[0])?;
                    let w = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[1])?;
                    ensure!(
                        rows > 0 && x.len().is_multiple_of(rows),
                        "invalid rmsnorm rows"
                    );
                    let cols = x.len() / rows;
                    ensure!(w.len() == cols, "rmsnorm weight len {} != {cols}", w.len());
                    self.scratch_f32.resize(x.len(), 0.0);
                    simd::rmsnorm_f32(x, w, &mut self.scratch_f32, rows, *eps, *one_plus_weight);
                    write_f32_arena(plan, &mut self.arena, node.outputs[0], &self.scratch_f32)?;
                }

                OpKind::Linear {
                    in_features,
                    out_features,
                    has_bias,
                    ..
                } => {
                    let x = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[0])?;
                    let w = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[1])?;
                    let bias = if *has_bias {
                        Some(read_f32_ref(
                            graph,
                            plan,
                            inputs,
                            &self.arena,
                            node.inputs[2],
                        )?)
                    } else {
                        None
                    };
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
                        ensure!(b.len() == *out_features, "linear bias len mismatch");
                    }
                    self.scratch_f32.resize(rows * out_features, 0.0);
                    simd::linear_f32(
                        x,
                        w,
                        bias,
                        &mut self.scratch_f32,
                        rows,
                        *in_features,
                        *out_features,
                    );
                    write_f32_arena(plan, &mut self.arena, node.outputs[0], &self.scratch_f32)?;
                }

                OpKind::Rope {
                    head_dim,
                    rope_theta,
                    partial_rotary_dim,
                    ..
                } => {
                    let rot_dim = partial_rotary_dim.unwrap_or(*head_dim);
                    let q = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[0])?;
                    self.scratch_f32.resize(q.len(), 0.0);
                    apply_rope_par(
                        q,
                        &mut self.scratch_f32,
                        inputs.batch,
                        inputs.seq_len,
                        *head_dim,
                        rot_dim,
                        *rope_theta,
                    )?;
                    write_f32_arena(plan, &mut self.arena, node.outputs[0], &self.scratch_f32)?;

                    let k = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[1])?;
                    self.scratch_f32.resize(k.len(), 0.0);
                    apply_rope_par(
                        k,
                        &mut self.scratch_f32,
                        inputs.batch,
                        inputs.seq_len,
                        *head_dim,
                        rot_dim,
                        *rope_theta,
                    )?;
                    write_f32_arena(plan, &mut self.arena, node.outputs[1], &self.scratch_f32)?;
                }

                OpKind::Sdpa {
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    causal,
                    sliding_window,
                    ..
                } => {
                    let q = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[0])?;
                    let k = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[1])?;
                    let v = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[2])?;
                    self.scratch_f32
                        .resize(inputs.batch * inputs.seq_len * num_q_heads * head_dim, 0.0);
                    sdpa_par(
                        q,
                        k,
                        v,
                        &mut self.scratch_f32,
                        inputs.batch,
                        inputs.seq_len,
                        *num_q_heads,
                        *num_kv_heads,
                        *head_dim,
                        *causal,
                        *sliding_window,
                    )?;
                    write_f32_arena(plan, &mut self.arena, node.outputs[0], &self.scratch_f32)?;
                }

                OpKind::SiluMul => {
                    let gate = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[0])?;
                    let up = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[1])?;
                    ensure!(gate.len() == up.len(), "SiluMul shape mismatch");
                    self.scratch_f32.resize(gate.len(), 0.0);
                    simd::silu_mul_f32(gate, up, &mut self.scratch_f32);
                    write_f32_arena(plan, &mut self.arena, node.outputs[0], &self.scratch_f32)?;
                }

                OpKind::Gelu => {
                    let x = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[0])?;
                    self.scratch_f32.resize(x.len(), 0.0);
                    simd::gelu_f32(x, &mut self.scratch_f32);
                    write_f32_arena(plan, &mut self.arena, node.outputs[0], &self.scratch_f32)?;
                }

                OpKind::Add => {
                    let lhs = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[0])?;
                    let rhs = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[1])?;
                    ensure!(lhs.len() == rhs.len(), "Add shape mismatch");
                    self.scratch_f32.resize(lhs.len(), 0.0);
                    simd::add_f32(lhs, rhs, &mut self.scratch_f32);
                    write_f32_arena(plan, &mut self.arena, node.outputs[0], &self.scratch_f32)?;
                }

                OpKind::Mul => {
                    let lhs = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[0])?;
                    let rhs = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[1])?;
                    ensure!(lhs.len() == rhs.len(), "Mul shape mismatch");
                    self.scratch_f32.resize(lhs.len(), 0.0);
                    simd::mul_f32(lhs, rhs, &mut self.scratch_f32);
                    write_f32_arena(plan, &mut self.arena, node.outputs[0], &self.scratch_f32)?;
                }

                OpKind::CastQuant { .. } => {
                    let x = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[0])?;
                    self.scratch_f32.resize(x.len(), 0.0);
                    self.scratch_f32.copy_from_slice(x);
                    write_f32_arena(plan, &mut self.arena, node.outputs[0], &self.scratch_f32)?;
                }

                OpKind::MoeRoute {
                    num_experts,
                    top_k,
                    norm_topk_prob,
                } => {
                    let x = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[0])?;
                    let w = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[1])?;
                    let hidden = x.len() / rows;
                    let mut logits = vec![0.0_f32; rows * num_experts];
                    simd::linear_f32(x, w, None, &mut logits, rows, hidden, *num_experts);
                    let (indices, weights) =
                        moe_route_rows(&logits, rows, *num_experts, *top_k, *norm_topk_prob)?;
                    write_u32_arena(plan, &mut self.arena, node.outputs[0], &indices)?;
                    write_f32_arena(plan, &mut self.arena, node.outputs[1], &weights)?;
                }

                OpKind::MoeExpertFfn {
                    num_experts,
                    top_k,
                    hidden_size,
                    intermediate_size,
                    ..
                } => {
                    let x = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[0])?;
                    let indices = read_u32_ref(graph, plan, inputs, &self.arena, node.inputs[1])?;
                    let weights = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[2])?;
                    let experts_w = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[3])?;
                    self.scratch_f32.resize(rows * hidden_size, 0.0);
                    moe_expert_ffn_par(
                        x,
                        indices,
                        weights,
                        experts_w,
                        &mut self.scratch_f32,
                        rows,
                        *num_experts,
                        *top_k,
                        *hidden_size,
                        *intermediate_size,
                    )?;
                    write_f32_arena(plan, &mut self.arena, node.outputs[0], &self.scratch_f32)?;
                }

                OpKind::LmHead {
                    vocab_size,
                    hidden_size,
                    ..
                } => {
                    let x = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[0])?;
                    let w = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[1])?;
                    self.scratch_f32.resize(rows * vocab_size, 0.0);
                    simd::linear_f32(
                        x,
                        w,
                        None,
                        &mut self.scratch_f32,
                        rows,
                        *hidden_size,
                        *vocab_size,
                    );
                    write_f32_arena(plan, &mut self.arena, node.outputs[0], &self.scratch_f32)?;
                }

                OpKind::Sample => {
                    let logits = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[0])?;
                    let vocab = logits.len() / rows;
                    self.scratch_u32.clear();
                    self.scratch_u32.reserve(rows);
                    for r in 0..rows {
                        let row = &logits[r * vocab..(r + 1) * vocab];
                        let best = row
                            .iter()
                            .enumerate()
                            .max_by(|(_, a), (_, b)| a.total_cmp(b))
                            .map_or(0, |(idx, _)| idx);
                        self.scratch_u32
                            .push(u32::try_from(best).expect("vocab index fits u32"));
                    }
                    write_u32_arena(plan, &mut self.arena, node.outputs[0], &self.scratch_u32)?;
                }

                OpKind::FusedAddRmsNorm {
                    eps,
                    one_plus_weight,
                } => {
                    let lhs = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[0])?;
                    let rhs = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[1])?;
                    let w = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[2])?;
                    ensure!(lhs.len() == rhs.len(), "FusedAddRmsNorm shape mismatch");
                    self.scratch_f32.resize(lhs.len(), 0.0);
                    simd::fused_add_rmsnorm_f32(
                        lhs,
                        rhs,
                        w,
                        &mut self.scratch_f32,
                        rows,
                        *eps,
                        *one_plus_weight,
                    );
                    write_f32_arena(plan, &mut self.arena, node.outputs[0], &self.scratch_f32)?;
                }

                OpKind::FusedGateUpSilu {
                    in_features,
                    intermediate_size,
                    ..
                } => {
                    let x = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[0])?;
                    let gate_w = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[1])?;
                    let up_w = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[2])?;
                    self.scratch_f32.resize(rows * intermediate_size, 0.0);
                    simd::fused_gate_up_silu_f32(
                        x,
                        gate_w,
                        up_w,
                        &mut self.scratch_f32,
                        rows,
                        *in_features,
                        *intermediate_size,
                    );
                    write_f32_arena(plan, &mut self.arena, node.outputs[0], &self.scratch_f32)?;
                }

                OpKind::FusedLinearAdd {
                    in_features,
                    out_features,
                    ..
                } => {
                    let x = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[0])?;
                    let w = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[1])?;
                    let res = read_f32_ref(graph, plan, inputs, &self.arena, node.inputs[2])?;
                    ensure!(
                        res.len() == rows * out_features,
                        "FusedLinearAdd residual mismatch"
                    );
                    self.scratch_f32.resize(rows * out_features, 0.0);
                    simd::fused_linear_add_f32(
                        x,
                        w,
                        res,
                        &mut self.scratch_f32,
                        rows,
                        *in_features,
                        *out_features,
                    );
                    write_f32_arena(plan, &mut self.arena, node.outputs[0], &self.scratch_f32)?;
                }

                other => {
                    bail!(
                        "CpuSimdBackend does not yet implement op {} (node {})",
                        other.canonical_name(),
                        node.label
                    );
                }
            }
        }

        let mut outputs = HashMap::with_capacity(graph.outputs.len());
        for &out_id in &graph.outputs {
            let desc = graph.tensor(out_id);
            let data = match desc.dtype {
                DType::U32 => TensorData::U32(
                    read_u32_ref(graph, plan, inputs, &self.arena, out_id)?.to_vec(),
                ),
                _ => TensorData::F32(
                    read_f32_ref(graph, plan, inputs, &self.arena, out_id)?.to_vec(),
                ),
            };
            outputs.insert(out_id, data);
        }

        Ok(GraphOutputs { tensors: outputs })
    }
}

fn read_f32_ref<'a>(
    graph: &ModelGraph,
    plan: &MemoryPlan,
    inputs: &'a GraphInputs,
    arena: &'a AlignedArena,
    id: TensorId,
) -> anyhow::Result<&'a [f32]> {
    let desc = graph.tensor(id);
    match desc.kind {
        BufferKind::Input => inputs
            .tensors
            .get(&id)
            .with_context(|| format!("missing graph input {id} ({})", desc.name))?
            .as_f32(),
        BufferKind::Weight => {
            let key = desc.weight_key.as_deref().unwrap_or(&desc.name);
            inputs
                .weights
                .get(key)
                .or_else(|| inputs.weights.get(&desc.name))
                .map(Vec::as_slice)
                .with_context(|| format!("missing weight {key:?} (tensor {})", desc.name))
        }
        BufferKind::Activation => {
            let alloc = plan
                .arena
                .get(id)
                .with_context(|| format!("activation {id} ({}) missing from arena", desc.name))?;
            arena.read_f32_slice(alloc.offset, alloc.byte_size)
        }
        other => bail!(
            "unsupported read_f32 buffer kind {other:?} for {}",
            desc.name
        ),
    }
}

fn read_u32_ref<'a>(
    graph: &ModelGraph,
    plan: &MemoryPlan,
    inputs: &'a GraphInputs,
    arena: &'a AlignedArena,
    id: TensorId,
) -> anyhow::Result<&'a [u32]> {
    let desc = graph.tensor(id);
    match desc.kind {
        BufferKind::Input => inputs
            .tensors
            .get(&id)
            .with_context(|| format!("missing graph input {id} ({})", desc.name))?
            .as_u32(),
        BufferKind::Activation => {
            let alloc = plan
                .arena
                .get(id)
                .with_context(|| format!("activation {id} ({}) missing from arena", desc.name))?;
            arena.read_u32_slice(alloc.offset, alloc.byte_size)
        }
        other => bail!(
            "unsupported read_u32 buffer kind {other:?} for {}",
            desc.name
        ),
    }
}

fn write_f32_arena(
    plan: &MemoryPlan,
    arena: &mut AlignedArena,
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
    let dst = arena.write_f32_slice_mut(alloc.offset, alloc.byte_size)?;
    dst.copy_from_slice(data);
    Ok(())
}

fn write_u32_arena(
    plan: &MemoryPlan,
    arena: &mut AlignedArena,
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
    let dst = arena.write_u32_slice_mut(alloc.offset, alloc.byte_size)?;
    dst.copy_from_slice(data);
    Ok(())
}

fn apply_rope_par(
    x: &[f32],
    out: &mut [f32],
    batch: usize,
    seq_len: usize,
    head_dim: usize,
    rot_dim: usize,
    theta: f64,
) -> anyhow::Result<()> {
    let rows = batch * seq_len;
    ensure!(
        x.len().is_multiple_of(rows * head_dim),
        "rope shape mismatch"
    );
    let num_heads = x.len() / (rows * head_dim);
    let half = rot_dim / 2;
    let inv_freqs: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / (rot_dim as f64)))
        .collect();

    out.copy_from_slice(x);
    out.par_chunks_mut(num_heads * head_dim)
        .enumerate()
        .for_each(|(row, row_out)| {
            let s = row % seq_len;
            let pos = s as f64;
            let row_in = &x[row * num_heads * head_dim..(row + 1) * num_heads * head_dim];
            for h in 0..num_heads {
                let base = h * head_dim;
                for (i, &freq) in inv_freqs.iter().enumerate() {
                    let angle = pos * freq;
                    let (sin_a, cos_a) = (angle.sin() as f32, angle.cos() as f32);
                    let x0 = row_in[base + i];
                    let x1 = row_in[base + i + half];
                    row_out[base + i] = x0 * cos_a - x1 * sin_a;
                    row_out[base + i + half] = x0 * sin_a + x1 * cos_a;
                }
            }
        });

    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "parallel GQA scaled dot-product attention kernel"
)]
fn sdpa_par(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    batch: usize,
    seq_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    causal: bool,
    sliding_window: Option<usize>,
) -> anyhow::Result<()> {
    ensure!(
        num_q_heads.is_multiple_of(num_kv_heads),
        "invalid GQA ratio"
    );
    ensure!(
        q.len() == batch * seq_len * num_q_heads * head_dim,
        "sdpa q shape mismatch"
    );
    let group_size = num_q_heads / num_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();

    out.par_chunks_mut(head_dim)
        .enumerate()
        .for_each(|(flat_head, o_vec)| {
            let qh = flat_head % num_q_heads;
            let row = flat_head / num_q_heads;
            let batch_idx = row / seq_len;
            let q_pos = row % seq_len;
            let kvh = qh / group_size;

            let k_end = if causal { q_pos + 1 } else { seq_len };
            let k_start = sliding_window.map_or(0, |w| k_end.saturating_sub(w));

            let q_off = flat_head * head_dim;
            let q_vec = &q[q_off..q_off + head_dim];

            let mut scores = Vec::with_capacity(k_end - k_start);
            let mut max_score = f32::NEG_INFINITY;
            for k_pos in k_start..k_end {
                let k_off = ((batch_idx * seq_len + k_pos) * num_kv_heads + kvh) * head_dim;
                let k_vec = &k[k_off..k_off + head_dim];
                let score = simd::dot_f32(q_vec, k_vec) * scale;
                max_score = max_score.max(score);
                scores.push(score);
            }

            let mut denom = 0.0_f32;
            for score in &mut scores {
                *score = (*score - max_score).exp();
                denom += *score;
            }
            let inv_denom = 1.0 / denom;

            o_vec.fill(0.0);
            for (idx, k_pos) in (k_start..k_end).enumerate() {
                let prob = scores[idx] * inv_denom;
                let v_off = ((batch_idx * seq_len + k_pos) * num_kv_heads + kvh) * head_dim;
                let v_vec = &v[v_off..v_off + head_dim];
                for (o, &vv) in o_vec.iter_mut().zip(v_vec) {
                    *o += prob * vv;
                }
            }
        });

    Ok(())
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
    reason = "parallel routed SwiGLU MoE expert FFN kernel"
)]
fn moe_expert_ffn_par(
    x: &[f32],
    indices: &[u32],
    weights: &[f32],
    experts_w: &[f32],
    out: &mut [f32],
    rows: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
) -> anyhow::Result<()> {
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

    out.fill(0.0);
    for r in 0..rows {
        let x_row = &x[r * hidden_size..(r + 1) * hidden_size];
        let out_row = &mut out[r * hidden_size..(r + 1) * hidden_size];
        let mut act = vec![0.0_f32; intermediate_size];
        let mut expert_out = vec![0.0_f32; hidden_size];

        for slot in 0..top_k {
            let e = indices[r * top_k + slot] as usize;
            let w_scale = weights[r * top_k + slot];
            let base = e * expert_stride;
            let gate_w = &experts_w[base..base + mat_elems];
            let up_w = &experts_w[base + mat_elems..base + 2 * mat_elems];
            let down_w = &experts_w[base + 2 * mat_elems..base + 3 * mat_elems];

            simd::fused_gate_up_silu_f32(
                x_row,
                gate_w,
                up_w,
                &mut act,
                1,
                hidden_size,
                intermediate_size,
            );
            simd::gemv_f32(
                &act,
                down_w,
                None,
                &mut expert_out,
                intermediate_size,
                hidden_size,
            );
            for (o, &eo) in out_row.iter_mut().zip(&expert_out) {
                *o += w_scale * eo;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use siphon::{
        TransformerConfig,
        graph::{
            BackendCaps, BufferKind, DEFAULT_BUFFER_ALIGN, GraphBackend, GraphBuildOptions,
            GraphInputs, ModelGraph, ReferenceCpuBackend, TensorData, build_transformer_graph,
            optimize_graph, plan_memory,
        },
    };

    use super::*;

    fn deterministic_weights(graph: &ModelGraph) -> HashMap<String, Vec<f32>> {
        let mut weights = HashMap::new();
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bits = ((seed >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            (bits - 0.5) * 0.25
        };

        for desc in &graph.tensors {
            if desc.kind != BufferKind::Weight {
                continue;
            }
            let key = desc.weight_key.clone().unwrap_or_else(|| desc.name.clone());
            let numel = desc.shape.numel(1, 1);
            let is_norm = desc.name.contains("norm");
            let data: Vec<f32> = (0..numel)
                .map(|_| {
                    if is_norm {
                        1.0 + next_f32() * 0.1
                    } else {
                        next_f32()
                    }
                })
                .collect();
            weights.insert(key, data);
        }
        weights
    }

    #[test]
    fn cpu_isa_detection() {
        let isa = CpuIsa::detect();
        #[cfg(target_arch = "aarch64")]
        assert_eq!(isa, CpuIsa::Neon);
        println!("detected CPU ISA: {isa}");
    }

    #[test]
    fn simd_dot_f32_and_q4_parity() {
        let n = 1024;
        let a: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013).sin()).collect();
        let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.029).cos()).collect();

        let simd_val = simd::dot_f32(&a, &b);
        let scalar_val = simd::dot_f32_scalar(&a, &b);
        assert!(
            (simd_val - scalar_val).abs() < 1e-4,
            "dot_f32 mismatch: simd={simd_val} scalar={scalar_val}"
        );

        let blocks = quantize_q4_matrix(&b, 1, n);
        let q4_simd = simd::dot_q4(&a, &blocks);
        let q4_scalar = simd::dot_q4_scalar(&a, &blocks);
        assert!(
            (q4_simd - q4_scalar).abs() < 1e-4,
            "dot_q4 mismatch: simd={q4_simd} scalar={q4_scalar}"
        );

        // Also check gemv_q4_f32 across multiple output rows (including non-multiple-of-4 tail)
        // and fused_gate_up_silu_q4_f32 parity against scalar reference.
        let out_features = 67;
        let w_mat: Vec<f32> = (0..out_features * n)
            .map(|i| ((i as f32) * 0.017).sin() * 0.5)
            .collect();
        let w_up_mat: Vec<f32> = (0..out_features * n)
            .map(|i| ((i as f32) * 0.023).cos() * 0.5)
            .collect();
        let w_q4 = quantize_q4_matrix(&w_mat, out_features, n);
        let w_up_q4 = quantize_q4_matrix(&w_up_mat, out_features, n);
        let mut out_q4 = vec![0.0_f32; out_features];
        gemv_q4_f32(&a, &w_q4, &mut out_q4, n, out_features);

        let blocks_per_row = n / Q4_BLOCK_SIZE;
        for (o, &got) in out_q4.iter().enumerate() {
            let expected =
                simd::dot_q4_scalar(&a, &w_q4[o * blocks_per_row..(o + 1) * blocks_per_row]);
            assert!(
                (got - expected).abs() < 1e-4,
                "gemv_q4 row {o} mismatch: got={got} expected={expected}"
            );
        }

        let mut fused_out = vec![0.0_f32; out_features];
        fused_gate_up_silu_q4_f32(&a, &w_q4, &w_up_q4, &mut fused_out, n, out_features);
        for (o, &got) in fused_out.iter().enumerate() {
            let gate_val =
                simd::dot_q4_scalar(&a, &w_q4[o * blocks_per_row..(o + 1) * blocks_per_row]);
            let up_val =
                simd::dot_q4_scalar(&a, &w_up_q4[o * blocks_per_row..(o + 1) * blocks_per_row]);
            let expected = simd::silu(gate_val) * up_val;
            let tol = 1e-4 * expected.abs().max(1.0);
            assert!(
                (got - expected).abs() < tol,
                "fused_gate_up_silu_q4 row {o} mismatch: got={got} expected={expected}"
            );
        }
    }

    #[test]
    fn dense_transformer_unfused_and_fused_parity() {
        let cfg = TransformerConfig {
            model_type: "llama".to_owned(),
            hidden_size: 64,
            num_hidden_layers: 2,
            vocab_size: 48,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(16),
            intermediate_size: Some(96),
            moe_intermediate_size: None,
            num_experts: None,
            num_experts_per_tok: None,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            tie_word_embeddings: false,
        };

        let opts = GraphBuildOptions::f32_reference();
        let unfused = build_transformer_graph(&cfg, &opts).unwrap();
        let fused_rep = optimize_graph(&unfused, &BackendCaps::metal());
        let fused = &fused_rep.graph;
        assert!(fused_rep.fused_count >= 5);

        let batch = 2;
        let seq_len = 4;
        let weights = deterministic_weights(&unfused);
        let tokens = vec![1u32, 7, 13, 29, 3, 19, 41, 5];

        let mut ref_backend = ReferenceCpuBackend::new();
        let mut simd_backend = CpuSimdBackend::new();

        for (label, g) in [("unfused", &unfused), ("fused", fused)] {
            let plan = plan_memory(g, batch, seq_len, DEFAULT_BUFFER_ALIGN).unwrap();
            let mut inputs = GraphInputs {
                batch,
                seq_len,
                tensors: HashMap::new(),
                weights: weights.clone(),
            };
            inputs
                .tensors
                .insert(g.inputs[0], TensorData::U32(tokens.clone()));

            let ref_out = ref_backend.execute(g, &plan, &inputs).unwrap();
            let simd_out = simd_backend.execute(g, &plan, &inputs).unwrap();

            let a = ref_out.tensors[&g.outputs[0]].as_f32().unwrap();
            let b = simd_out.tensors[&g.outputs[0]].as_f32().unwrap();
            let max_diff = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "dense {label} parity failed: max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn moe_transformer_unfused_and_fused_parity() {
        let cfg = TransformerConfig {
            model_type: "qwen3_moe".to_owned(),
            hidden_size: 64,
            num_hidden_layers: 2,
            vocab_size: 32,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(16),
            intermediate_size: None,
            moe_intermediate_size: Some(48),
            num_experts: Some(4),
            num_experts_per_tok: Some(2),
            max_position_embeddings: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            tie_word_embeddings: false,
        };

        let opts = GraphBuildOptions::f32_reference();
        let unfused = build_transformer_graph(&cfg, &opts).unwrap();
        let fused_rep = optimize_graph(&unfused, &BackendCaps::cpu_simd());
        let fused = &fused_rep.graph;

        let batch = 1;
        let seq_len = 4;
        let weights = deterministic_weights(&unfused);
        let tokens = vec![2u32, 9, 14, 0];

        let mut ref_backend = ReferenceCpuBackend::new();
        let mut simd_backend = CpuSimdBackend::new();

        for (label, g) in [("unfused", &unfused), ("fused", fused)] {
            let plan = plan_memory(g, batch, seq_len, DEFAULT_BUFFER_ALIGN).unwrap();
            let mut inputs = GraphInputs {
                batch,
                seq_len,
                tensors: HashMap::new(),
                weights: weights.clone(),
            };
            inputs
                .tensors
                .insert(g.inputs[0], TensorData::U32(tokens.clone()));

            let ref_out = ref_backend.execute(g, &plan, &inputs).unwrap();
            let simd_out = simd_backend.execute(g, &plan, &inputs).unwrap();

            let a = ref_out.tensors[&g.outputs[0]].as_f32().unwrap();
            let b = simd_out.tensors[&g.outputs[0]].as_f32().unwrap();
            let max_diff = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "MoE {label} parity failed: max_diff={max_diff}"
            );
        }
    }
}
