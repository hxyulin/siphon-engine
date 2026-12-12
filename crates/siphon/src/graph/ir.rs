//! Canonical declarative graph IR for Siphon model lowering, optimization, and planning.
//!
//! A [`ModelGraph`] represents a model's forward pass as a topologically ordered SSA DAG of
//! ~20 canonical [`OpKind`] operators (plus backend-fused operators produced by
//! [`crate::graph::lowering`]). Tensor shapes use symbolic dimensions ([`Dim`]) so one graph
//! can be statically analyzed and memory-planned for any `(batch, seq_len)` configuration.

use std::{collections::BTreeMap, fmt, fmt::Write as _};

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

use crate::{KvFormat, LmHeadFormat, WeightFormat};

/// Default byte alignment for device activation buffers (256 B for CUDA/Metal/Vulkan coalescing).
pub const DEFAULT_BUFFER_ALIGN: usize = 256;

/// Opaque identifier for a tensor in a [`ModelGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TensorId(pub u32);

impl TensorId {
    /// Zero-based index into [`ModelGraph::tensors`].
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for TensorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "t{}", self.0)
    }
}

/// Opaque identifier for a node in a [`ModelGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeId(pub u32);

impl NodeId {
    /// Zero-based index into [`ModelGraph::nodes`].
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "n{}", self.0)
    }
}

/// Element / block-quantized storage format for tensors in a [`ModelGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    /// IEEE 754 32-bit float (4 B/elem).
    F32,
    /// Brain float 16 (2 B/elem).
    Bf16,
    /// IEEE 754 16-bit float (2 B/elem).
    F16,
    /// FP8 E4M3 without block scales (1 B/elem).
    Fp8E4m3,
    /// Microscaling FP8: E4M3 payload + 1 byte UE8M0 scale per 32 elements (1.03125 B/elem).
    Mxfp8,
    /// NVIDIA FP4: packed 4-bit E2M1 payload + 1 byte E4M3 scale per 16 elements (4.5 bits/elem).
    Nvfp4,
    /// Block-quantized 4-bit integer: packed 4-bit payload + FP16 scale per 32 elements (4.5 bits/elem).
    Int4,
    /// Unsigned 32-bit integer (4 B/elem).
    U32,
    /// Signed 32-bit integer (4 B/elem).
    I32,
}

impl DType {
    /// Storage size in bytes for `elems` logical elements, including block scales for
    /// sub-byte / microscaling formats.
    #[must_use]
    pub const fn bytes_for(self, elems: usize) -> usize {
        match self {
            Self::F32 | Self::U32 | Self::I32 => elems.saturating_mul(4),
            Self::Bf16 | Self::F16 => elems.saturating_mul(2),
            Self::Fp8E4m3 => elems,
            Self::Mxfp8 => elems.saturating_add(elems.div_ceil(32)),
            Self::Nvfp4 => elems.div_ceil(2).saturating_add(elems.div_ceil(16)),
            Self::Int4 => elems
                .div_ceil(2)
                .saturating_add(elems.div_ceil(32).saturating_mul(2)),
        }
    }

    /// Whether this dtype is a quantized low-precision format (`<= 8` bits/element).
    #[must_use]
    pub const fn is_quantized(self) -> bool {
        matches!(self, Self::Fp8E4m3 | Self::Mxfp8 | Self::Nvfp4 | Self::Int4)
    }

    /// Converts a runtime [`WeightFormat`] into the corresponding graph [`DType`].
    #[must_use]
    pub const fn from_weight_format(fmt: WeightFormat) -> Self {
        match fmt {
            WeightFormat::Bf16 => Self::Bf16,
            WeightFormat::Fp8 => Self::Fp8E4m3,
        }
    }

    /// Converts a runtime [`KvFormat`] into the corresponding graph [`DType`].
    #[must_use]
    pub const fn from_kv_format(fmt: KvFormat) -> Self {
        match fmt {
            KvFormat::Bf16 => Self::Bf16,
            KvFormat::Fp8 => Self::Fp8E4m3,
            KvFormat::Nvfp4
            | KvFormat::Nvfp4All
            | KvFormat::Nvfp4G32
            | KvFormat::Nvfp4G32All
            | KvFormat::Mixed => Self::Nvfp4,
        }
    }

    /// Converts a runtime [`LmHeadFormat`] into the corresponding graph [`DType`].
    #[must_use]
    pub const fn from_lm_head_format(fmt: LmHeadFormat) -> Self {
        match fmt {
            LmHeadFormat::Bf16 => Self::Bf16,
            LmHeadFormat::Fp8 => Self::Fp8E4m3,
            LmHeadFormat::Nvfp4 => Self::Nvfp4,
        }
    }

    /// Short lowercase identifier for display and reporting.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Mxfp8 => "mxfp8",
            Self::Nvfp4 => "nvfp4",
            Self::Int4 => "int4",
            Self::U32 => "u32",
            Self::I32 => "i32",
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Memory lifetime class of a tensor buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BufferKind {
    /// Transient intermediate activation eligible for static arena reuse.
    Activation,
    /// Immutable model parameter loaded from a checkpoint.
    Weight,
    /// Persistent per-stream attention key/value cache.
    KvCache,
    /// Persistent per-stream recurrent or causal-convolution state.
    RecurrentState,
    /// Caller-supplied graph input (e.g. token IDs, positions).
    Input,
    /// Graph output retained past the final node.
    Output,
}

/// Execution device target for an operator, supporting hybrid GPU + CPU-SIMD offload.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecTarget {
    /// Let the lowering pass assign placement based on backend capabilities.
    #[default]
    Auto,
    /// Execute on the primary accelerator (CUDA / Metal / Vulkan).
    Device,
    /// Execute on host CPU using SIMD (e.g. AVX-512 BF16 / AVX2+FMA offloaded MoE experts).
    CpuSimd,
}

impl ExecTarget {
    /// Human-readable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Device => "device",
            Self::CpuSimd => "cpu-simd",
        }
    }
}

impl fmt::Display for ExecTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Symbolic tensor dimension resolved at memory-planning time for a concrete `(batch, seq_len)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Dim {
    /// Compile-time constant extent.
    Const(usize),
    /// Concurrent stream / batch size `B`.
    Batch,
    /// Sequence tokens per stream `S` (1 during plain decode, `> 1` during prefill/verify).
    SeqLen,
    /// Flattened token rows `B * S`.
    BatchSeq,
    /// Scaled symbolic dimension `dim * factor`.
    Mul(Box<Self>, usize),
    /// Ceiling-divided symbolic dimension `ceil(dim / divisor)`.
    DivCeil(Box<Self>, usize),
}

impl Dim {
    /// Resolves this symbolic dimension for concrete `(batch, seq_len)`.
    #[must_use]
    pub fn resolve(&self, batch: usize, seq_len: usize) -> usize {
        match self {
            Self::Const(n) => *n,
            Self::Batch => batch,
            Self::SeqLen => seq_len,
            Self::BatchSeq => batch.saturating_mul(seq_len),
            Self::Mul(inner, factor) => inner.resolve(batch, seq_len).saturating_mul(*factor),
            Self::DivCeil(inner, divisor) => {
                let d = (*divisor).max(1);
                inner.resolve(batch, seq_len).div_ceil(d)
            }
        }
    }
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Const(n) => write!(f, "{n}"),
            Self::Batch => f.write_str("B"),
            Self::SeqLen => f.write_str("S"),
            Self::BatchSeq => f.write_str("B*S"),
            Self::Mul(inner, factor) => write!(f, "({inner}*{factor})"),
            Self::DivCeil(inner, divisor) => write!(f, "ceil({inner}/{divisor})"),
        }
    }
}

/// Symbolic tensor shape composed of [`Dim`] extents.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Shape(pub Vec<Dim>);

impl Shape {
    /// Creates a shape from a vector of symbolic dimensions.
    #[must_use]
    pub fn new(dims: impl Into<Vec<Dim>>) -> Self {
        Self(dims.into())
    }

    /// 2D flattened token activation shape `[B*S, cols]`.
    #[must_use]
    pub fn tokens(cols: usize) -> Self {
        Self(vec![Dim::BatchSeq, Dim::Const(cols)])
    }

    /// 2D constant matrix shape `[rows, cols]`.
    #[must_use]
    pub fn matrix(rows: usize, cols: usize) -> Self {
        Self(vec![Dim::Const(rows), Dim::Const(cols)])
    }

    /// 1D constant vector shape `[len]`.
    #[must_use]
    pub fn vector(len: usize) -> Self {
        Self(vec![Dim::Const(len)])
    }

    /// Tensor rank (number of dimensions).
    #[must_use]
    pub fn rank(&self) -> usize {
        self.0.len()
    }

    /// Slice of symbolic dimensions.
    #[must_use]
    pub fn dims(&self) -> &[Dim] {
        &self.0
    }

    /// Resolves every dimension for concrete `(batch, seq_len)`.
    #[must_use]
    pub fn resolve(&self, batch: usize, seq_len: usize) -> Vec<usize> {
        self.0.iter().map(|d| d.resolve(batch, seq_len)).collect()
    }

    /// Total number of logical elements for concrete `(batch, seq_len)`.
    #[must_use]
    pub fn numel(&self, batch: usize, seq_len: usize) -> usize {
        self.0.iter().fold(1usize, |acc, d| {
            acc.saturating_mul(d.resolve(batch, seq_len))
        })
    }

    /// Total storage size in bytes for `dtype` at concrete `(batch, seq_len)`.
    #[must_use]
    pub fn byte_size(&self, dtype: DType, batch: usize, seq_len: usize) -> usize {
        dtype.bytes_for(self.numel(batch, seq_len))
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[")?;
        for (i, dim) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{dim}")?;
        }
        f.write_str("]")
    }
}

/// Metadata describing a single tensor buffer in a [`ModelGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorDesc {
    /// Unique identifier matching its index in [`ModelGraph::tensors`].
    pub id: TensorId,
    /// Human-readable tensor name.
    pub name: String,
    /// Element or block-quantized storage dtype.
    pub dtype: DType,
    /// Symbolic tensor dimensions.
    pub shape: Shape,
    /// Buffer lifetime classification.
    pub kind: BufferKind,
    /// Optional checkpoint safetensors key for [`BufferKind::Weight`] tensors.
    pub weight_key: Option<String>,
    /// Required byte alignment (power of two, typically [`DEFAULT_BUFFER_ALIGN`]).
    pub align: usize,
}

/// Direction of a distributed KV-cache transfer for disaggregated prefill/decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvTransferDirection {
    /// Send KV cache pages to a peer rank/node.
    Send,
    /// Receive KV cache pages from a peer rank/node.
    Recv,
}

/// Canonical and backend-fused operators in the `siphon-graph` IR.
///
/// The first 21 variants form the canonical architecture-agnostic operator set covering
/// dense transformers, Mixture-of-Experts, hybrid GDN/QSA, looped transformers, vision,
/// and distributed collective/KV-transfer hooks. The final 4 `Fused*` variants are produced
/// exclusively by [`crate::graph::lowering::optimize_graph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum OpKind {
    // -- Canonical Operators (~20) --
    /// Token embedding lookup: `inputs = [token_ids, embed_weight]`, `outputs = [hidden]`.
    Embed {
        vocab_size: usize,
        hidden_size: usize,
    },
    /// Root-mean-square layer normalization: `inputs = [x, weight]`, `outputs = [normed]`.
    RmsNorm { eps: f32, one_plus_weight: bool },
    /// Dense linear projection `x @ W^T (+ b)`: `inputs = [x, weight(, bias)]`, `outputs = [y]`.
    Linear {
        in_features: usize,
        out_features: usize,
        weight_dtype: DType,
        has_bias: bool,
    },
    /// Rotary position embedding (standard, partial, or 3D M-RoPE): `inputs = [q, k]`, `outputs = [q_rot, k_rot]`.
    Rope {
        head_dim: usize,
        rope_theta: f64,
        partial_rotary_dim: Option<usize>,
        mrope: bool,
    },
    /// Scaled dot-product attention (MHA/GQA, full or sliding-window): `inputs = [q, k, v, kv_cache]`, `outputs = [attn_out]`.
    Sdpa {
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        causal: bool,
        sliding_window: Option<usize>,
        kv_dtype: DType,
    },
    /// Qwen Sparse Attention (compressed indexer + top-k sparse attention): `inputs = [q, k, v, kv_cache]`, `outputs = [attn_out]`.
    Qsa {
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        topk: usize,
        compress_ratio: usize,
        kv_dtype: DType,
    },
    /// Gated DeltaNet recurrent linear attention update: `inputs = [qkv, recurrent_state]`, `outputs = [out]`.
    GdnRecurrent {
        num_key_heads: usize,
        num_value_heads: usize,
        head_dim: usize,
        state_dtype: DType,
    },
    /// Causal depthwise 1D convolution with rolling state: `inputs = [x, weight, conv_state]`, `outputs = [out]`.
    Conv1d {
        channels: usize,
        kernel_size: usize,
        dilation: usize,
    },
    /// SwiGLU elementwise gate activation `silu(gate) * up`: `inputs = [gate, up]`, `outputs = [out]`.
    SiluMul,
    /// Elementwise Gaussian Error Linear Unit: `inputs = [x]`, `outputs = [out]`.
    Gelu,
    /// Elementwise addition `lhs + rhs`: `inputs = [lhs, rhs]`, `outputs = [out]`.
    Add,
    /// Elementwise multiplication `lhs * rhs`: `inputs = [lhs, rhs]`, `outputs = [out]`.
    Mul,
    /// Hyper-Connections multi-stream residual mix/inject: `inputs = [streams, ...mix]`, `outputs = [out]`.
    ResidualMix { width: usize },
    /// Mixture-of-Experts top-k router: `inputs = [x, router_weight]`, `outputs = [indices, weights]`.
    MoeRoute {
        num_experts: usize,
        top_k: usize,
        norm_topk_prob: bool,
    },
    /// Mixture-of-Experts routed SwiGLU expert FFN: `inputs = [x, indices, weights, experts_weight]`, `outputs = [out]`.
    MoeExpertFfn {
        num_experts: usize,
        top_k: usize,
        hidden_size: usize,
        intermediate_size: usize,
        weight_dtype: DType,
        target: ExecTarget,
    },
    /// Per-Layer N-gram Embedding (PLE) gated residual injection: `inputs = [x, ple_conv, ple_weight]`, `outputs = [out]`.
    PleGate { ple_dim: usize },
    /// Cast / block-quantize activations to `dst_dtype`: `inputs = [x]`, `outputs = [out]`.
    CastQuant { dst_dtype: DType },
    /// Output vocabulary projection `x @ lm_head^T`: `inputs = [x, lm_head_weight]`, `outputs = [logits]`.
    LmHead {
        vocab_size: usize,
        hidden_size: usize,
        weight_dtype: DType,
    },
    /// Token sampling (greedy argmax or temperature/top-p/top-k): `inputs = [logits]`, `outputs = [token_ids]`.
    Sample,
    /// Tensor-parallel collective all-reduce hook (Phase 4 `siphon-comm`): `inputs = [x]`, `outputs = [out]`.
    AllReduce { world_size: usize },
    /// Disaggregated KV-cache RDMA transfer hook (Phase 4 `siphon-comm`): `inputs = [kv_cache]`, `outputs = [out]`.
    KvTransfer { direction: KvTransferDirection },

    // -- Backend-Fused Operators --
    /// Fused `Add -> RmsNorm`: `inputs = [lhs, rhs, norm_weight]`, `outputs = [normed]`.
    FusedAddRmsNorm { eps: f32, one_plus_weight: bool },
    /// Fused `RmsNorm -> CastQuant`: `inputs = [x, norm_weight]`, `outputs = [quantized]`.
    FusedRmsNormQuant {
        eps: f32,
        one_plus_weight: bool,
        dst_dtype: DType,
    },
    /// Fused parallel `Linear(gate) + Linear(up) -> SiluMul`: `inputs = [x, gate_weight, up_weight]`, `outputs = [out]`.
    FusedGateUpSilu {
        in_features: usize,
        intermediate_size: usize,
        weight_dtype: DType,
    },
    /// Fused `Linear -> Add`: `inputs = [x, weight, residual]`, `outputs = [out]`.
    FusedLinearAdd {
        in_features: usize,
        out_features: usize,
        weight_dtype: DType,
    },
}

impl OpKind {
    /// Canonical static name of this operator for statistics and reporting.
    #[must_use]
    pub const fn canonical_name(&self) -> &'static str {
        match self {
            Self::Embed { .. } => "Embed",
            Self::RmsNorm { .. } => "RmsNorm",
            Self::Linear { .. } => "Linear",
            Self::Rope { .. } => "Rope",
            Self::Sdpa { .. } => "Sdpa",
            Self::Qsa { .. } => "Qsa",
            Self::GdnRecurrent { .. } => "GdnRecurrent",
            Self::Conv1d { .. } => "Conv1d",
            Self::SiluMul => "SiluMul",
            Self::Gelu => "Gelu",
            Self::Add => "Add",
            Self::Mul => "Mul",
            Self::ResidualMix { .. } => "ResidualMix",
            Self::MoeRoute { .. } => "MoeRoute",
            Self::MoeExpertFfn { .. } => "MoeExpertFfn",
            Self::PleGate { .. } => "PleGate",
            Self::CastQuant { .. } => "CastQuant",
            Self::LmHead { .. } => "LmHead",
            Self::Sample => "Sample",
            Self::AllReduce { .. } => "AllReduce",
            Self::KvTransfer { .. } => "KvTransfer",
            Self::FusedAddRmsNorm { .. } => "FusedAddRmsNorm",
            Self::FusedRmsNormQuant { .. } => "FusedRmsNormQuant",
            Self::FusedGateUpSilu { .. } => "FusedGateUpSilu",
            Self::FusedLinearAdd { .. } => "FusedLinearAdd",
        }
    }

    /// Whether this operator is a backend-fused composite op.
    #[must_use]
    pub const fn is_fused(&self) -> bool {
        matches!(
            self,
            Self::FusedAddRmsNorm { .. }
                | Self::FusedRmsNormQuant { .. }
                | Self::FusedGateUpSilu { .. }
                | Self::FusedLinearAdd { .. }
        )
    }

    /// Execution target of this operator (`CpuSimd` for offloaded MoE experts, otherwise `Device`).
    #[must_use]
    pub const fn exec_target(&self) -> ExecTarget {
        match self {
            Self::MoeExpertFfn { target, .. } => *target,
            _ => ExecTarget::Device,
        }
    }
}

/// A single operation node in a [`ModelGraph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Node {
    /// Unique identifier matching its index in [`ModelGraph::nodes`].
    pub id: NodeId,
    /// Operator kind and static attributes.
    pub op: OpKind,
    /// Ordered input tensor identifiers.
    pub inputs: Vec<TensorId>,
    /// Ordered output tensor identifiers.
    pub outputs: Vec<TensorId>,
    /// Optional physical decoder layer index (shared across visits in looped models).
    pub layer: Option<usize>,
    /// Human-readable label for diagnostics and profiling.
    pub label: String,
}

/// Declarative, topologically ordered SSA computation graph for an inference model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelGraph {
    /// Human-readable model/graph name.
    pub name: String,
    /// Dense table of tensor descriptors indexed by [`TensorId`].
    pub tensors: Vec<TensorDesc>,
    /// Topologically ordered nodes indexed by [`NodeId`].
    pub nodes: Vec<Node>,
    /// Graph-level input tensors.
    pub inputs: Vec<TensorId>,
    /// Graph-level output tensors.
    pub outputs: Vec<TensorId>,
}

impl ModelGraph {
    /// Creates a new empty [`ModelGraph`].
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            tensors: Vec::new(),
            nodes: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        }
    }

    /// Adds a tensor descriptor with explicit kind, optional weight key, and alignment.
    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Shape,
        kind: BufferKind,
        weight_key: Option<String>,
        align: usize,
    ) -> TensorId {
        let id = TensorId(
            u32::try_from(self.tensors.len()).expect("graph tensor count exceeds u32::MAX"),
        );
        self.tensors.push(TensorDesc {
            id,
            name: name.into(),
            dtype,
            shape,
            kind,
            weight_key,
            align: align.max(1),
        });
        id
    }

    /// Declares a graph input tensor and registers it in [`Self::inputs`].
    pub fn add_input(&mut self, name: impl Into<String>, dtype: DType, shape: Shape) -> TensorId {
        let id = self.add_tensor(
            name,
            dtype,
            shape,
            BufferKind::Input,
            None,
            DEFAULT_BUFFER_ALIGN,
        );
        self.inputs.push(id);
        id
    }

    /// Declares an immutable weight tensor with an optional checkpoint key.
    pub fn add_weight(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Shape,
        weight_key: Option<String>,
    ) -> TensorId {
        self.add_tensor(
            name,
            dtype,
            shape,
            BufferKind::Weight,
            weight_key,
            DEFAULT_BUFFER_ALIGN,
        )
    }

    /// Declares a persistent per-stream KV cache buffer.
    pub fn add_kv_cache(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Shape,
    ) -> TensorId {
        self.add_tensor(
            name,
            dtype,
            shape,
            BufferKind::KvCache,
            None,
            DEFAULT_BUFFER_ALIGN,
        )
    }

    /// Declares a persistent per-stream recurrent or causal-convolution state buffer.
    pub fn add_state(&mut self, name: impl Into<String>, dtype: DType, shape: Shape) -> TensorId {
        self.add_tensor(
            name,
            dtype,
            shape,
            BufferKind::RecurrentState,
            None,
            DEFAULT_BUFFER_ALIGN,
        )
    }

    /// Declares a transient activation buffer eligible for static arena reuse.
    pub fn add_activation(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Shape,
    ) -> TensorId {
        self.add_tensor(
            name,
            dtype,
            shape,
            BufferKind::Activation,
            None,
            DEFAULT_BUFFER_ALIGN,
        )
    }

    /// Appends a computation node in topological order.
    pub fn add_node(
        &mut self,
        op: OpKind,
        inputs: Vec<TensorId>,
        outputs: Vec<TensorId>,
        layer: Option<usize>,
        label: impl Into<String>,
    ) -> NodeId {
        let id =
            NodeId(u32::try_from(self.nodes.len()).expect("graph node count exceeds u32::MAX"));
        self.nodes.push(Node {
            id,
            op,
            inputs,
            outputs,
            layer,
            label: label.into(),
        });
        id
    }

    /// Marks a tensor as a graph-level output.
    pub fn mark_output(&mut self, id: TensorId) {
        if !self.outputs.contains(&id) {
            self.outputs.push(id);
        }
    }

    /// Looks up a tensor descriptor by [`TensorId`].
    #[must_use]
    pub fn tensor(&self, id: TensorId) -> &TensorDesc {
        &self.tensors[id.index()]
    }

    /// Looks up a node by [`NodeId`].
    #[must_use]
    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.index()]
    }

    /// Validates structural, topological, and SSA invariants of the graph.
    ///
    /// Specifically checks:
    /// - Tensor and node IDs match their dense storage indices.
    /// - All referenced tensor IDs are in bounds.
    /// - Every tensor alignment is a non-zero power of two.
    /// - Every node input is already defined before the node executes (topological order).
    /// - Every activation/output tensor has at most one producing node (SSA single assignment).
    /// - Weights and graph inputs are never overwritten by nodes.
    /// - Every marked graph output is defined.
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive structural, alignment, topological, and SSA validation"
    )]
    pub fn validate(&self) -> anyhow::Result<()> {
        let num_tensors = self.tensors.len();

        for (i, desc) in self.tensors.iter().enumerate() {
            ensure!(
                desc.id.index() == i,
                "tensor index mismatch: tensors[{i}] has id {}",
                desc.id
            );
            ensure!(
                desc.align > 0 && desc.align.is_power_of_two(),
                "tensor {} ({}) has invalid alignment {} (must be power of two)",
                desc.id,
                desc.name,
                desc.align
            );
        }

        for &id in &self.inputs {
            ensure!(
                id.index() < num_tensors,
                "graph input {id} out of bounds (tensors={num_tensors})"
            );
        }
        for &id in &self.outputs {
            ensure!(
                id.index() < num_tensors,
                "graph output {id} out of bounds (tensors={num_tensors})"
            );
        }

        let mut defined = vec![false; num_tensors];
        for desc in &self.tensors {
            if matches!(
                desc.kind,
                BufferKind::Input
                    | BufferKind::Weight
                    | BufferKind::KvCache
                    | BufferKind::RecurrentState
            ) {
                defined[desc.id.index()] = true;
            }
        }
        for &id in &self.inputs {
            defined[id.index()] = true;
        }

        let mut producer: Vec<Option<NodeId>> = vec![None; num_tensors];

        for (i, node) in self.nodes.iter().enumerate() {
            ensure!(
                node.id.index() == i,
                "node index mismatch: nodes[{i}] has id {}",
                node.id
            );

            for &in_id in &node.inputs {
                ensure!(
                    in_id.index() < num_tensors,
                    "node {} ({}) input {in_id} out of bounds",
                    node.id,
                    node.label
                );
                if !defined[in_id.index()] {
                    bail!(
                        "topological violation: node {} ({}) reads undefined tensor {in_id} ({})",
                        node.id,
                        node.label,
                        self.tensors[in_id.index()].name
                    );
                }
            }

            for &out_id in &node.outputs {
                ensure!(
                    out_id.index() < num_tensors,
                    "node {} ({}) output {out_id} out of bounds",
                    node.id,
                    node.label
                );
                let desc = &self.tensors[out_id.index()];
                match desc.kind {
                    BufferKind::Weight | BufferKind::Input => {
                        bail!(
                            "SSA violation: node {} ({}) writes immutable {:?} tensor {out_id} ({})",
                            node.id,
                            node.label,
                            desc.kind,
                            desc.name
                        );
                    }
                    BufferKind::Activation | BufferKind::Output => {
                        if let Some(prev) = producer[out_id.index()] {
                            bail!(
                                "SSA violation: tensor {out_id} ({}) defined twice by {prev} and {}",
                                desc.name,
                                node.id
                            );
                        }
                        producer[out_id.index()] = Some(node.id);
                        defined[out_id.index()] = true;
                    }
                    BufferKind::KvCache | BufferKind::RecurrentState => {
                        defined[out_id.index()] = true;
                    }
                }
            }
        }

        for &out_id in &self.outputs {
            ensure!(
                defined[out_id.index()],
                "graph output {out_id} ({}) is never defined",
                self.tensors[out_id.index()].name
            );
        }

        Ok(())
    }

    /// Counts occurrences of each operator name across all nodes.
    #[must_use]
    pub fn op_counts(&self) -> BTreeMap<&'static str, usize> {
        let mut counts = BTreeMap::new();
        for node in &self.nodes {
            *counts.entry(node.op.canonical_name()).or_insert(0) += 1;
        }
        counts
    }

    /// Number of fused operator nodes currently in the graph.
    #[must_use]
    pub fn fused_node_count(&self) -> usize {
        self.nodes.iter().filter(|n| n.op.is_fused()).count()
    }

    /// Total storage size in bytes of all [`BufferKind::Weight`] tensors in the graph.
    #[must_use]
    pub fn total_weight_bytes(&self) -> usize {
        self.tensors
            .iter()
            .filter(|t| t.kind == BufferKind::Weight)
            .map(|t| t.shape.byte_size(t.dtype, 1, 1))
            .sum()
    }

    /// Serializes the graph to pretty-printed JSON.
    pub fn to_json_pretty(&self) -> anyhow::Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Formats a concise multi-line human-readable summary of the graph.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        let weight_gib = self.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        let _ = writeln!(
            out,
            "graph {}: {} nodes ({} fused), {} tensors, weights {:.2} GiB",
            self.name,
            self.nodes.len(),
            self.fused_node_count(),
            self.tensors.len(),
            weight_gib
        );
        for (op, count) in self.op_counts() {
            let _ = writeln!(out, "  {op:<22} {count:>5}");
        }
        out
    }
}
