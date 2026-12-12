//! Composable self-hosted standard library of reusable [`ModelGraph`] architecture blocks.
//!
//! [`GraphStdlib`] and the free builder functions in this module let model definitions
//! snap together embeddings, RMSNorm, GQA (with optional QK-norm & sliding window),
//! SwiGLU/GeGLU MLPs, MoE layers (with optional shared expert), Gated DeltaNet (GDN),
//! Qwen Sparse Attention (QSA), and LM head + sampling — enabling brand-new hybrid
//! architectures (such as Gemma-3 alternating sliding/global attention or DeepSeek-style
//! dense-prelude + MoE-body models) in ~25 lines while composing cleanly with
//! [`crate::graph::optimize_graph`], [`crate::graph::plan_memory`], and
//! [`crate::graph::ReferenceCpuBackend`].

use anyhow::ensure;

use super::ir::{DType, Dim, ExecTarget, ModelGraph, OpKind, Shape, TensorId};

/// Default per-stream KV cache length used when a block spec does not specify one explicitly.
pub const DEFAULT_STDLIB_KV_LEN: usize = 4096;

/// Trait implemented by composable [`ModelGraph`] blocks transforming an input activation tensor
/// into an output activation tensor.
pub trait GraphBlock {
    /// Appends this block's weights, states, and canonical IR nodes to `g`, returning its output tensor.
    fn emit(&self, g: &mut ModelGraph, x: TensorId) -> TensorId;
}

/// Namespace handle providing associated-function access to Siphon's composable graph stdlib.
#[derive(Debug, Clone, Copy, Default)]
pub struct GraphStdlib;

impl GraphStdlib {
    /// Emits token input (if absent) and token embedding lookup.
    pub fn embed_tokens(
        g: &mut ModelGraph,
        vocab: usize,
        hidden: usize,
        dtype: DType,
        key: &str,
    ) -> (TensorId, TensorId) {
        embed_tokens(g, vocab, hidden, dtype, key)
    }

    /// Emits an RMSNorm block.
    pub fn rms_norm_block(
        g: &mut ModelGraph,
        x: TensorId,
        hidden: usize,
        eps: f32,
        one_plus_weight: bool,
        weight_key: &str,
        layer: Option<usize>,
    ) -> TensorId {
        rms_norm_block(g, x, hidden, eps, one_plus_weight, weight_key, layer)
    }

    /// Emits a grouped-query attention block (with optional QK-norm, RoPE, and sliding window).
    pub fn gqa_attention_block(g: &mut ModelGraph, x: TensorId, spec: &GqaBlockSpec) -> TensorId {
        gqa_attention_block(g, x, spec)
    }

    /// Emits a SwiGLU dense MLP block.
    pub fn swiglu_mlp_block(g: &mut ModelGraph, x: TensorId, spec: &MlpBlockSpec) -> TensorId {
        swiglu_mlp_block(g, x, spec)
    }

    /// Emits a GeGLU dense MLP block.
    pub fn geglu_mlp_block(g: &mut ModelGraph, x: TensorId, spec: &MlpBlockSpec) -> TensorId {
        geglu_mlp_block(g, x, spec)
    }

    /// Emits a routed Mixture-of-Experts layer with optional dense SwiGLU shared expert.
    pub fn moe_layer_block(g: &mut ModelGraph, x: TensorId, spec: &MoeBlockSpec) -> TensorId {
        moe_layer_block(g, x, spec)
    }

    /// Emits a Gated DeltaNet (GDN) linear-attention recurrent block.
    pub fn gdn_recurrent_block(g: &mut ModelGraph, x: TensorId, spec: &GdnBlockSpec) -> TensorId {
        gdn_recurrent_block(g, x, spec)
    }

    /// Emits a Qwen Sparse Attention (QSA) block.
    pub fn qsa_sparse_attn_block(g: &mut ModelGraph, x: TensorId, spec: &QsaBlockSpec) -> TensorId {
        qsa_sparse_attn_block(g, x, spec)
    }

    /// Emits an LM head projection followed by token sampling.
    pub fn lm_head_and_sample(
        g: &mut ModelGraph,
        x: TensorId,
        vocab: usize,
        hidden: usize,
        weight_dtype: DType,
        tied_embed_weight: Option<TensorId>,
        key: &str,
    ) -> (TensorId, TensorId) {
        lm_head_and_sample(g, x, vocab, hidden, weight_dtype, tied_embed_weight, key)
    }

    /// Builds a complete decoder stack from an arbitrary heterogeneous slice of [`LayerBlockSpec`]s.
    pub fn build_hybrid_decoder_stack(
        g: &mut ModelGraph,
        layers: &[LayerBlockSpec],
        cfg: &BlockConfig,
    ) -> anyhow::Result<TensorId> {
        build_hybrid_decoder_stack(g, layers, cfg)
    }
}

/// Top-level precision, normalization, tying, and parallelism configuration for
/// [`build_hybrid_decoder_stack`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "Orthogonal model architecture toggles (one_plus_weight, tie_word_embeddings, quantize_activations, include_sample)."
)]
#[derive(Debug, Clone, PartialEq)]
pub struct BlockConfig {
    /// Vocabulary size for embedding and LM head.
    pub vocab_size: usize,
    /// Model residual hidden dimension.
    pub hidden_size: usize,
    /// Storage dtype for embedding weights.
    pub embed_dtype: DType,
    /// Storage dtype for intermediate activations.
    pub act_dtype: DType,
    /// Storage dtype for untied LM head weights.
    pub lm_head_dtype: DType,
    /// RMSNorm epsilon for pre/post layer norms and final norm.
    pub rms_norm_eps: f32,
    /// Whether RMSNorm uses `(1 + weight)` parameterization (Gemma / Qwen 4 style).
    pub one_plus_weight: bool,
    /// Tie LM head weights to the token embedding weight matrix.
    pub tie_word_embeddings: bool,
    /// Emit `CastQuant` ahead of quantized linear/MoE blocks to enable `FusedRmsNormQuant`.
    pub quantize_activations: bool,
    /// Append [`OpKind::Sample`] after [`OpKind::LmHead`].
    pub include_sample: bool,
    /// Tensor-parallel world size (`> 1` inserts [`OpKind::AllReduce`] after attention & FFN).
    pub tp_world_size: usize,
    /// Per-stream KV-cache length used for static memory planning.
    pub kv_cache_len: usize,
    /// Checkpoint key for the token embedding weight tensor.
    pub embed_weight_key: String,
    /// Checkpoint key for the final RMSNorm weight tensor.
    pub final_norm_weight_key: String,
    /// Checkpoint key for the untied LM head weight tensor.
    pub lm_head_weight_key: String,
}

impl BlockConfig {
    /// Creates a standard BF16/FP8 decoder stack configuration for `(vocab_size, hidden_size)`.
    #[must_use]
    pub fn new(vocab_size: usize, hidden_size: usize) -> Self {
        Self {
            vocab_size,
            hidden_size,
            embed_dtype: DType::Bf16,
            act_dtype: DType::Bf16,
            lm_head_dtype: DType::Bf16,
            rms_norm_eps: 1e-6,
            one_plus_weight: false,
            tie_word_embeddings: false,
            quantize_activations: false,
            include_sample: true,
            tp_world_size: 1,
            kv_cache_len: DEFAULT_STDLIB_KV_LEN,
            embed_weight_key: "model.embed_tokens.weight".to_owned(),
            final_norm_weight_key: "model.norm.weight".to_owned(),
            lm_head_weight_key: "lm_head.weight".to_owned(),
        }
    }

    /// Creates a pure `F32` configuration suitable for numerical parity testing with
    /// [`crate::graph::ReferenceCpuBackend`].
    #[must_use]
    pub fn f32_reference(vocab_size: usize, hidden_size: usize) -> Self {
        Self {
            embed_dtype: DType::F32,
            act_dtype: DType::F32,
            lm_head_dtype: DType::F32,
            quantize_activations: false,
            include_sample: false,
            kv_cache_len: 64,
            ..Self::new(vocab_size, hidden_size)
        }
    }
}

/// Specification for a grouped-query attention (GQA) block with optional QK-norm and sliding window.
#[derive(Debug, Clone, PartialEq)]
pub struct GqaBlockSpec {
    /// Residual hidden dimension.
    pub hidden: usize,
    /// Number of query attention heads.
    pub num_q_heads: usize,
    /// Number of key/value heads (`num_q_heads % num_kv_heads == 0`).
    pub num_kv_heads: usize,
    /// Dimension per attention head.
    pub head_dim: usize,
    /// Apply per-projection RMSNorm to Q and K before RoPE (Qwen 3 / Gemma 3 style).
    pub qk_norm: bool,
    /// Rotary embedding base frequency (`rope_theta`).
    pub rope_theta: f64,
    /// Optional causal sliding window length (`None` = global causal attention).
    pub sliding_window: Option<usize>,
    /// Storage dtype for Q/K/V/O projection weights.
    pub weight_dtype: DType,
    /// Storage dtype for the persistent KV cache.
    pub kv_dtype: DType,
    /// Checkpoint / tensor naming prefix (e.g. `"model.layers.0.self_attn"`).
    pub prefix: String,
    /// Optional decoder layer index attached to emitted nodes.
    pub layer: Option<usize>,
}

/// Specification for a dense gated MLP block (SwiGLU or GeGLU).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlpBlockSpec {
    /// Residual hidden dimension.
    pub hidden: usize,
    /// Intermediate FFN dimension.
    pub intermediate: usize,
    /// Storage dtype for gate/up/down projection weights.
    pub weight_dtype: DType,
    /// Checkpoint / tensor naming prefix (e.g. `"model.layers.0.mlp"`).
    pub prefix: String,
    /// Optional decoder layer index attached to emitted nodes.
    pub layer: Option<usize>,
}

/// Specification for a Mixture-of-Experts FFN block with optional dense SwiGLU shared expert.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeBlockSpec {
    /// Residual hidden dimension.
    pub hidden: usize,
    /// Routed expert intermediate dimension.
    pub intermediate: usize,
    /// Total number of routed experts.
    pub num_experts: usize,
    /// Number of active experts selected per token (`top_k`).
    pub top_k: usize,
    /// Optional dense SwiGLU shared expert intermediate dimension (Qwen 4 / DeepSeek style).
    pub shared_intermediate: Option<usize>,
    /// Storage dtype for routed expert weights.
    pub weight_dtype: DType,
    /// Preferred execution placement (`Auto`, `Device`, or `CpuSimd`).
    pub target: ExecTarget,
    /// Checkpoint / tensor naming prefix (e.g. `"model.layers.1.mlp"`).
    pub prefix: String,
    /// Optional decoder layer index attached to emitted nodes.
    pub layer: Option<usize>,
}

/// Specification for a Gated DeltaNet (GDN) linear-attention recurrent block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GdnBlockSpec {
    /// Residual hidden dimension.
    pub hidden: usize,
    /// Number of linear-attention key heads.
    pub num_key_heads: usize,
    /// Number of linear-attention value heads.
    pub num_value_heads: usize,
    /// Key head dimension.
    pub key_head_dim: usize,
    /// Value head dimension.
    pub value_head_dim: usize,
    /// Causal depthwise Conv1d kernel size.
    pub conv_kernel_size: usize,
    /// Storage dtype for input/output linear projections.
    pub weight_dtype: DType,
    /// Storage dtype for the persistent recurrent state.
    pub state_dtype: DType,
    /// Checkpoint / tensor naming prefix (e.g. `"model.layers.0.linear_attn"`).
    pub prefix: String,
    /// Optional decoder layer index attached to emitted nodes.
    pub layer: Option<usize>,
}

/// Specification for a Qwen Sparse Attention (QSA) block.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaBlockSpec {
    /// Residual hidden dimension.
    pub hidden: usize,
    /// Number of query heads.
    pub num_q_heads: usize,
    /// Number of KV heads.
    pub num_kv_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// Sparse attention top-k token budget.
    pub topk: usize,
    /// Indexer key compression ratio.
    pub compress_ratio: usize,
    /// Rotary embedding base frequency.
    pub rope_theta: f64,
    /// Optional partial rotary dimension (`None` = full `head_dim`).
    pub partial_rotary_dim: Option<usize>,
    /// Storage dtype for Q/K/V/O projection weights.
    pub weight_dtype: DType,
    /// Storage dtype for persistent KV cache.
    pub kv_dtype: DType,
    /// Checkpoint / tensor naming prefix (e.g. `"model.layers.3.self_attn"`).
    pub prefix: String,
    /// Optional decoder layer index attached to emitted nodes.
    pub layer: Option<usize>,
}

/// Attention mechanism variant selectable per layer in [`LayerBlockSpec`].
#[derive(Debug, Clone, PartialEq)]
pub enum LayerAttention {
    /// Standard grouped-query attention (global or sliding-window, optional QK-norm).
    Gqa(GqaBlockSpec),
    /// Gated DeltaNet linear-attention recurrent block.
    Gdn(GdnBlockSpec),
    /// Qwen Sparse Attention block.
    Qsa(QsaBlockSpec),
}

/// Feed-forward / expert mechanism variant selectable per layer in [`LayerBlockSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayerFfn {
    /// Dense SwiGLU MLP.
    SwiGlu(MlpBlockSpec),
    /// Dense GeGLU MLP.
    GeGlu(MlpBlockSpec),
    /// Routed Mixture-of-Experts with optional shared expert.
    Moe(MoeBlockSpec),
}

/// Heterogeneous decoder layer recipe consumed by [`build_hybrid_decoder_stack`].
#[derive(Debug, Clone, PartialEq)]
pub struct LayerBlockSpec {
    /// Physical decoder layer index.
    pub layer: usize,
    /// Attention / sequence-mixing block for this layer.
    pub attention: LayerAttention,
    /// Feed-forward / channel-mixing block for this layer.
    pub ffn: LayerFfn,
    /// Optional per-layer RMSNorm epsilon override (defaults to [`BlockConfig::rms_norm_eps`]).
    pub rms_norm_eps: Option<f32>,
    /// Optional per-layer `(1 + weight)` RMSNorm override (defaults to [`BlockConfig::one_plus_weight`]).
    pub one_plus_weight: Option<bool>,
}

impl GraphBlock for GqaBlockSpec {
    fn emit(&self, g: &mut ModelGraph, x: TensorId) -> TensorId {
        gqa_attention_block(g, x, self)
    }
}

impl GraphBlock for MoeBlockSpec {
    fn emit(&self, g: &mut ModelGraph, x: TensorId) -> TensorId {
        moe_layer_block(g, x, self)
    }
}

impl GraphBlock for GdnBlockSpec {
    fn emit(&self, g: &mut ModelGraph, x: TensorId) -> TensorId {
        gdn_recurrent_block(g, x, self)
    }
}

impl GraphBlock for QsaBlockSpec {
    fn emit(&self, g: &mut ModelGraph, x: TensorId) -> TensorId {
        qsa_sparse_attn_block(g, x, self)
    }
}

/// Emits a `token_ids` graph input (if not already present), declares the embedding weight matrix
/// `[vocab, hidden]`, emits [`OpKind::Embed`], and returns `(hidden_out, embed_weight)`.
pub fn embed_tokens(
    g: &mut ModelGraph,
    vocab: usize,
    hidden: usize,
    dtype: DType,
    key: &str,
) -> (TensorId, TensorId) {
    embed_tokens_with_act_dtype(g, vocab, hidden, dtype, dtype, key)
}

/// Same as [`embed_tokens`] with an explicit output activation dtype distinct from `weight_dtype`.
pub fn embed_tokens_with_act_dtype(
    g: &mut ModelGraph,
    vocab: usize,
    hidden: usize,
    weight_dtype: DType,
    act_dtype: DType,
    key: &str,
) -> (TensorId, TensorId) {
    let token_ids = if let Some(&existing) = g.inputs.first() {
        existing
    } else {
        g.add_input("token_ids", DType::U32, Shape::new(vec![Dim::BatchSeq]))
    };
    let embed_w = g.add_weight(
        "embed_tokens.weight",
        weight_dtype,
        Shape::matrix(vocab, hidden),
        Some(key.to_owned()),
    );
    let out = g.add_activation("embed.out", act_dtype, Shape::tokens(hidden));
    g.add_node(
        OpKind::Embed {
            vocab_size: vocab,
            hidden_size: hidden,
        },
        vec![token_ids, embed_w],
        vec![out],
        None,
        "embed_tokens",
    );
    (out, embed_w)
}

/// Emits an [`OpKind::RmsNorm`] block over `x` (preserving `x`'s activation dtype).
pub fn rms_norm_block(
    g: &mut ModelGraph,
    x: TensorId,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    weight_key: &str,
    layer: Option<usize>,
) -> TensorId {
    let act_dtype = g.tensor(x).dtype;
    let label = weight_key.trim_end_matches(".weight");
    let w = g.add_weight(
        weight_key,
        act_dtype,
        Shape::vector(hidden),
        Some(weight_key.to_owned()),
    );
    let out = g.add_activation(format!("{label}.out"), act_dtype, Shape::tokens(hidden));
    g.add_node(
        OpKind::RmsNorm {
            eps,
            one_plus_weight,
        },
        vec![x, w],
        vec![out],
        layer,
        label,
    );
    out
}

/// Emits a grouped-query attention (GQA) block: Q/K/V projections, optional QK-norm, RoPE,
/// causal (optionally sliding-window) SDPA with persistent KV cache, and O projection.
pub fn gqa_attention_block(g: &mut ModelGraph, x: TensorId, spec: &GqaBlockSpec) -> TensorId {
    gqa_attention_block_with_kv_len(g, x, spec, DEFAULT_STDLIB_KV_LEN)
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits complete GQA block (Q/K/V, optional QK-norm, RoPE, KV cache, SDPA, O-proj)."
)]
fn gqa_attention_block_with_kv_len(
    graph: &mut ModelGraph,
    input: TensorId,
    spec: &GqaBlockSpec,
    kv_cache_len: usize,
) -> TensorId {
    let act_dtype = graph.tensor(input).dtype;
    let q_dim = spec.num_q_heads * spec.head_dim;
    let kv_dim = spec.num_kv_heads * spec.head_dim;
    let pfx = &spec.prefix;

    let mut q = emit_linear(
        graph,
        input,
        spec.hidden,
        q_dim,
        spec.weight_dtype,
        act_dtype,
        spec.layer,
        &format!("{pfx}.q_proj"),
        &format!("{pfx}.q_proj.weight"),
    );
    let mut k = emit_linear(
        graph,
        input,
        spec.hidden,
        kv_dim,
        spec.weight_dtype,
        act_dtype,
        spec.layer,
        &format!("{pfx}.k_proj"),
        &format!("{pfx}.k_proj.weight"),
    );
    let v = emit_linear(
        graph,
        input,
        spec.hidden,
        kv_dim,
        spec.weight_dtype,
        act_dtype,
        spec.layer,
        &format!("{pfx}.v_proj"),
        &format!("{pfx}.v_proj.weight"),
    );

    if spec.qk_norm {
        q = rms_norm_block(
            graph,
            q,
            q_dim,
            1e-6,
            false,
            &format!("{pfx}.q_norm.weight"),
            spec.layer,
        );
        k = rms_norm_block(
            graph,
            k,
            kv_dim,
            1e-6,
            false,
            &format!("{pfx}.k_norm.weight"),
            spec.layer,
        );
    }

    let q_rot = graph.add_activation(format!("{pfx}.q_rot"), act_dtype, Shape::tokens(q_dim));
    let k_rot = graph.add_activation(format!("{pfx}.k_rot"), act_dtype, Shape::tokens(kv_dim));
    graph.add_node(
        OpKind::Rope {
            head_dim: spec.head_dim,
            rope_theta: spec.rope_theta,
            partial_rotary_dim: None,
            mrope: false,
        },
        vec![q, k],
        vec![q_rot, k_rot],
        spec.layer,
        format!("{pfx}.rope"),
    );

    let kv_cache = graph.add_kv_cache(
        format!("{pfx}.kv_cache"),
        spec.kv_dtype,
        Shape::new(vec![
            Dim::Batch,
            Dim::Const(2),
            Dim::Const(spec.num_kv_heads),
            Dim::Const(kv_cache_len),
            Dim::Const(spec.head_dim),
        ]),
    );
    let attn_ctx = graph.add_activation(format!("{pfx}.ctx"), act_dtype, Shape::tokens(q_dim));
    graph.add_node(
        OpKind::Sdpa {
            num_q_heads: spec.num_q_heads,
            num_kv_heads: spec.num_kv_heads,
            head_dim: spec.head_dim,
            causal: true,
            sliding_window: spec.sliding_window,
            kv_dtype: spec.kv_dtype,
        },
        vec![q_rot, k_rot, v, kv_cache],
        vec![attn_ctx],
        spec.layer,
        format!("{pfx}.sdpa"),
    );

    emit_linear(
        graph,
        attn_ctx,
        q_dim,
        spec.hidden,
        spec.weight_dtype,
        act_dtype,
        spec.layer,
        &format!("{pfx}.o_proj"),
        &format!("{pfx}.o_proj.weight"),
    )
}

/// Emits a dense SwiGLU MLP block (`down_proj(silu(gate_proj(x)) * up_proj(x))`).
///
/// The emitted `Linear(gate) + Linear(up) -> SiluMul` pattern fuses automatically into
/// [`OpKind::FusedGateUpSilu`] under [`crate::graph::optimize_graph`].
pub fn swiglu_mlp_block(g: &mut ModelGraph, x: TensorId, spec: &MlpBlockSpec) -> TensorId {
    let act_dtype = g.tensor(x).dtype;
    let pfx = &spec.prefix;
    let gate = emit_linear(
        g,
        x,
        spec.hidden,
        spec.intermediate,
        spec.weight_dtype,
        act_dtype,
        spec.layer,
        &format!("{pfx}.gate_proj"),
        &format!("{pfx}.gate_proj.weight"),
    );
    let up = emit_linear(
        g,
        x,
        spec.hidden,
        spec.intermediate,
        spec.weight_dtype,
        act_dtype,
        spec.layer,
        &format!("{pfx}.up_proj"),
        &format!("{pfx}.up_proj.weight"),
    );
    let act = g.add_activation(
        format!("{pfx}.swiglu"),
        act_dtype,
        Shape::tokens(spec.intermediate),
    );
    g.add_node(
        OpKind::SiluMul,
        vec![gate, up],
        vec![act],
        spec.layer,
        format!("{pfx}.silu_mul"),
    );
    emit_linear(
        g,
        act,
        spec.intermediate,
        spec.hidden,
        spec.weight_dtype,
        act_dtype,
        spec.layer,
        &format!("{pfx}.down_proj"),
        &format!("{pfx}.down_proj.weight"),
    )
}

/// Emits a dense GeGLU MLP block (`down_proj(gelu(gate_proj(x)) * up_proj(x))`, Gemma-3 style).
pub fn geglu_mlp_block(g: &mut ModelGraph, x: TensorId, spec: &MlpBlockSpec) -> TensorId {
    let act_dtype = g.tensor(x).dtype;
    let pfx = &spec.prefix;
    let gate = emit_linear(
        g,
        x,
        spec.hidden,
        spec.intermediate,
        spec.weight_dtype,
        act_dtype,
        spec.layer,
        &format!("{pfx}.gate_proj"),
        &format!("{pfx}.gate_proj.weight"),
    );
    let up = emit_linear(
        g,
        x,
        spec.hidden,
        spec.intermediate,
        spec.weight_dtype,
        act_dtype,
        spec.layer,
        &format!("{pfx}.up_proj"),
        &format!("{pfx}.up_proj.weight"),
    );
    let gelu = g.add_activation(
        format!("{pfx}.gelu"),
        act_dtype,
        Shape::tokens(spec.intermediate),
    );
    g.add_node(
        OpKind::Gelu,
        vec![gate],
        vec![gelu],
        spec.layer,
        format!("{pfx}.gelu"),
    );
    let prod = g.add_activation(
        format!("{pfx}.geglu"),
        act_dtype,
        Shape::tokens(spec.intermediate),
    );
    g.add_node(
        OpKind::Mul,
        vec![gelu, up],
        vec![prod],
        spec.layer,
        format!("{pfx}.geglu_mul"),
    );
    emit_linear(
        g,
        prod,
        spec.intermediate,
        spec.hidden,
        spec.weight_dtype,
        act_dtype,
        spec.layer,
        &format!("{pfx}.down_proj"),
        &format!("{pfx}.down_proj.weight"),
    )
}

/// Emits a routed Mixture-of-Experts FFN layer (`MoeRoute` -> `MoeExpertFfn`) plus an optional
/// parallel dense SwiGLU shared expert summed via [`OpKind::Add`].
pub fn moe_layer_block(g: &mut ModelGraph, x: TensorId, spec: &MoeBlockSpec) -> TensorId {
    let act_dtype = g.tensor(x).dtype;
    let pfx = &spec.prefix;

    let router_w = g.add_weight(
        format!("{pfx}.gate.weight"),
        act_dtype,
        Shape::matrix(spec.num_experts, spec.hidden),
        Some(format!("{pfx}.gate.weight")),
    );
    let route_idx = g.add_activation(
        format!("{pfx}.route_indices"),
        DType::U32,
        Shape::tokens(spec.top_k),
    );
    let route_probs = g.add_activation(
        format!("{pfx}.route_weights"),
        DType::F32,
        Shape::tokens(spec.top_k),
    );
    g.add_node(
        OpKind::MoeRoute {
            num_experts: spec.num_experts,
            top_k: spec.top_k,
            norm_topk_prob: true,
        },
        vec![x, router_w],
        vec![route_idx, route_probs],
        spec.layer,
        format!("{pfx}.route"),
    );

    let experts_w = g.add_weight(
        format!("{pfx}.experts.weight"),
        spec.weight_dtype,
        Shape::new(vec![
            Dim::Const(spec.num_experts),
            Dim::Const(3),
            Dim::Const(spec.intermediate),
            Dim::Const(spec.hidden),
        ]),
        Some(format!("{pfx}.experts.weight")),
    );
    let routed_out = g.add_activation(
        format!("{pfx}.moe_out"),
        act_dtype,
        Shape::tokens(spec.hidden),
    );
    g.add_node(
        OpKind::MoeExpertFfn {
            num_experts: spec.num_experts,
            top_k: spec.top_k,
            hidden_size: spec.hidden,
            intermediate_size: spec.intermediate,
            weight_dtype: spec.weight_dtype,
            target: spec.target,
        },
        vec![x, route_idx, route_probs, experts_w],
        vec![routed_out],
        spec.layer,
        format!("{pfx}.experts"),
    );

    if let Some(sh_inter) = spec.shared_intermediate {
        let shared_spec = MlpBlockSpec {
            hidden: spec.hidden,
            intermediate: sh_inter,
            weight_dtype: spec.weight_dtype,
            prefix: format!("{pfx}.shared_expert"),
            layer: spec.layer,
        };
        let shared_out = swiglu_mlp_block(g, x, &shared_spec);
        let combined = g.add_activation(
            format!("{pfx}.routed_plus_shared"),
            act_dtype,
            Shape::tokens(spec.hidden),
        );
        g.add_node(
            OpKind::Add,
            vec![routed_out, shared_out],
            vec![combined],
            spec.layer,
            format!("{pfx}.routed_plus_shared"),
        );
        combined
    } else {
        routed_out
    }
}

/// Emits a Gated DeltaNet (GDN) recurrent linear-attention block: `in_proj_qkv` -> causal
/// `Conv1d` with rolling conv state -> `GdnRecurrent` with recurrent state -> `out_proj`.
pub fn gdn_recurrent_block(g: &mut ModelGraph, x: TensorId, spec: &GdnBlockSpec) -> TensorId {
    let act_dtype = g.tensor(x).dtype;
    let pfx = &spec.prefix;
    let key_dim = spec.num_key_heads * spec.key_head_dim;
    let val_dim = spec.num_value_heads * spec.value_head_dim;
    let conv_dim = key_dim * 2 + val_dim;

    let qkv = emit_linear(
        g,
        x,
        spec.hidden,
        conv_dim,
        spec.weight_dtype,
        act_dtype,
        spec.layer,
        &format!("{pfx}.in_proj_qkv"),
        &format!("{pfx}.in_proj_qkv.weight"),
    );
    let conv_w = g.add_weight(
        format!("{pfx}.conv1d.weight"),
        act_dtype,
        Shape::matrix(conv_dim, spec.conv_kernel_size),
        Some(format!("{pfx}.conv1d.weight")),
    );
    let conv_state = g.add_state(
        format!("{pfx}.conv_state"),
        act_dtype,
        Shape::new(vec![
            Dim::Batch,
            Dim::Const(conv_dim),
            Dim::Const(spec.conv_kernel_size.saturating_sub(1).max(1)),
        ]),
    );
    let qkv_conv = g.add_activation(
        format!("{pfx}.conv_out"),
        act_dtype,
        Shape::tokens(conv_dim),
    );
    g.add_node(
        OpKind::Conv1d {
            channels: conv_dim,
            kernel_size: spec.conv_kernel_size,
            dilation: 1,
        },
        vec![qkv, conv_w, conv_state],
        vec![qkv_conv],
        spec.layer,
        format!("{pfx}.conv1d"),
    );

    let rec_state = g.add_state(
        format!("{pfx}.recurrent_state"),
        spec.state_dtype,
        Shape::new(vec![
            Dim::Batch,
            Dim::Const(spec.num_value_heads),
            Dim::Const(spec.key_head_dim),
            Dim::Const(spec.value_head_dim),
        ]),
    );
    let gdn_out = g.add_activation(format!("{pfx}.gdn_out"), act_dtype, Shape::tokens(val_dim));
    g.add_node(
        OpKind::GdnRecurrent {
            num_key_heads: spec.num_key_heads,
            num_value_heads: spec.num_value_heads,
            head_dim: spec.value_head_dim,
            state_dtype: spec.state_dtype,
        },
        vec![qkv_conv, rec_state],
        vec![gdn_out],
        spec.layer,
        format!("{pfx}.gdn"),
    );

    emit_linear(
        g,
        gdn_out,
        val_dim,
        spec.hidden,
        spec.weight_dtype,
        act_dtype,
        spec.layer,
        &format!("{pfx}.out_proj"),
        &format!("{pfx}.out_proj.weight"),
    )
}

/// Emits a Qwen Sparse Attention (QSA) block: Q/K/V projections, partial/full RoPE, sparse
/// indexed attention (`OpKind::Qsa`) with persistent KV cache, and O projection.
pub fn qsa_sparse_attn_block(g: &mut ModelGraph, x: TensorId, spec: &QsaBlockSpec) -> TensorId {
    qsa_sparse_attn_block_with_kv_len(g, x, spec, DEFAULT_STDLIB_KV_LEN)
}

fn qsa_sparse_attn_block_with_kv_len(
    graph: &mut ModelGraph,
    input: TensorId,
    spec: &QsaBlockSpec,
    kv_cache_len: usize,
) -> TensorId {
    let act_dtype = graph.tensor(input).dtype;
    let pfx = &spec.prefix;
    let q_dim = spec.num_q_heads * spec.head_dim;
    let kv_dim = spec.num_kv_heads * spec.head_dim;

    let q = emit_linear(
        graph,
        input,
        spec.hidden,
        q_dim,
        spec.weight_dtype,
        act_dtype,
        spec.layer,
        &format!("{pfx}.q_proj"),
        &format!("{pfx}.q_proj.weight"),
    );
    let k = emit_linear(
        graph,
        input,
        spec.hidden,
        kv_dim,
        spec.weight_dtype,
        act_dtype,
        spec.layer,
        &format!("{pfx}.k_proj"),
        &format!("{pfx}.k_proj.weight"),
    );
    let v = emit_linear(
        graph,
        input,
        spec.hidden,
        kv_dim,
        spec.weight_dtype,
        act_dtype,
        spec.layer,
        &format!("{pfx}.v_proj"),
        &format!("{pfx}.v_proj.weight"),
    );

    let q_rot = graph.add_activation(format!("{pfx}.q_rot"), act_dtype, Shape::tokens(q_dim));
    let k_rot = graph.add_activation(format!("{pfx}.k_rot"), act_dtype, Shape::tokens(kv_dim));
    graph.add_node(
        OpKind::Rope {
            head_dim: spec.head_dim,
            rope_theta: spec.rope_theta,
            partial_rotary_dim: spec.partial_rotary_dim,
            mrope: true,
        },
        vec![q, k],
        vec![q_rot, k_rot],
        spec.layer,
        format!("{pfx}.rope"),
    );

    let kv_cache = graph.add_kv_cache(
        format!("{pfx}.kv_cache"),
        spec.kv_dtype,
        Shape::new(vec![
            Dim::Batch,
            Dim::Const(2),
            Dim::Const(spec.num_kv_heads),
            Dim::Const(kv_cache_len),
            Dim::Const(spec.head_dim),
        ]),
    );
    let qsa_ctx = graph.add_activation(format!("{pfx}.qsa_ctx"), act_dtype, Shape::tokens(q_dim));
    graph.add_node(
        OpKind::Qsa {
            num_q_heads: spec.num_q_heads,
            num_kv_heads: spec.num_kv_heads,
            head_dim: spec.head_dim,
            topk: spec.topk,
            compress_ratio: spec.compress_ratio,
            kv_dtype: spec.kv_dtype,
        },
        vec![q_rot, k_rot, v, kv_cache],
        vec![qsa_ctx],
        spec.layer,
        format!("{pfx}.qsa"),
    );

    emit_linear(
        graph,
        qsa_ctx,
        q_dim,
        spec.hidden,
        spec.weight_dtype,
        act_dtype,
        spec.layer,
        &format!("{pfx}.o_proj"),
        &format!("{pfx}.o_proj.weight"),
    )
}

/// Emits an [`OpKind::LmHead`] vocabulary projection (optionally tied to `tied_embed_weight`)
/// and returns the `logits` tensor.
pub fn lm_head_block(
    g: &mut ModelGraph,
    x: TensorId,
    vocab: usize,
    hidden: usize,
    weight_dtype: DType,
    tied_embed_weight: Option<TensorId>,
    key: &str,
) -> TensorId {
    let (lm_w, eff_dtype) = match tied_embed_weight {
        Some(w) => (w, g.tensor(w).dtype),
        None => (
            g.add_weight(
                key,
                weight_dtype,
                Shape::matrix(vocab, hidden),
                Some(key.to_owned()),
            ),
            weight_dtype,
        ),
    };
    let logits = g.add_activation("logits", DType::F32, Shape::tokens(vocab));
    g.add_node(
        OpKind::LmHead {
            vocab_size: vocab,
            hidden_size: hidden,
            weight_dtype: eff_dtype,
        },
        vec![x, lm_w],
        vec![logits],
        None,
        "lm_head",
    );
    logits
}

/// Emits [`OpKind::LmHead`] followed by [`OpKind::Sample`], marks both `logits` and `next_token`
/// as graph outputs, and returns `(logits, next_token)`.
pub fn lm_head_and_sample(
    g: &mut ModelGraph,
    x: TensorId,
    vocab: usize,
    hidden: usize,
    weight_dtype: DType,
    tied_embed_weight: Option<TensorId>,
    key: &str,
) -> (TensorId, TensorId) {
    let logits = lm_head_block(g, x, vocab, hidden, weight_dtype, tied_embed_weight, key);
    let next_tok = g.add_activation("next_token", DType::U32, Shape::new(vec![Dim::BatchSeq]));
    g.add_node(OpKind::Sample, vec![logits], vec![next_tok], None, "sample");
    g.mark_output(logits);
    g.mark_output(next_tok);
    (logits, next_tok)
}

/// Composes a complete heterogeneous decoder stack (`embed_tokens` -> `layers` -> final RMSNorm
/// -> LM head (+ optional sample)) from a slice of [`LayerBlockSpec`]s and validates the graph.
///
/// Returns the output `logits` [`TensorId`].
#[expect(
    clippy::too_many_lines,
    reason = "Orchestrates embed, heterogeneous attention/FFN layers, norms, TP hooks, and LM head."
)]
pub fn build_hybrid_decoder_stack(
    g: &mut ModelGraph,
    layers: &[LayerBlockSpec],
    cfg: &BlockConfig,
) -> anyhow::Result<TensorId> {
    ensure!(cfg.vocab_size > 0, "BlockConfig vocab_size must be > 0");
    ensure!(cfg.hidden_size > 0, "BlockConfig hidden_size must be > 0");

    let hidden = cfg.hidden_size;
    let (mut residual, embed_w) = embed_tokens_with_act_dtype(
        g,
        cfg.vocab_size,
        hidden,
        cfg.embed_dtype,
        cfg.act_dtype,
        &cfg.embed_weight_key,
    );

    for layer_spec in layers {
        let layer = layer_spec.layer;
        let eps = layer_spec.rms_norm_eps.unwrap_or(cfg.rms_norm_eps);
        let one_plus = layer_spec.one_plus_weight.unwrap_or(cfg.one_plus_weight);

        // Pre-attention RMSNorm (+ optional quantization cast)
        let norm1 = rms_norm_block(
            g,
            residual,
            hidden,
            eps,
            one_plus,
            &format!("model.layers.{layer}.input_layernorm.weight"),
            Some(layer),
        );
        let attn_w_dtype = match &layer_spec.attention {
            LayerAttention::Gqa(s) => s.weight_dtype,
            LayerAttention::Gdn(s) => s.weight_dtype,
            LayerAttention::Qsa(s) => s.weight_dtype,
        };
        let norm1_in = maybe_cast_quant(
            g,
            norm1,
            hidden,
            attn_w_dtype,
            cfg.quantize_activations,
            Some(layer),
            &format!("layers.{layer}.attn_quant"),
        );

        let attn_out = match &layer_spec.attention {
            LayerAttention::Gqa(spec) => {
                gqa_attention_block_with_kv_len(g, norm1_in, spec, cfg.kv_cache_len)
            }
            LayerAttention::Gdn(spec) => gdn_recurrent_block(g, norm1_in, spec),
            LayerAttention::Qsa(spec) => {
                qsa_sparse_attn_block_with_kv_len(g, norm1_in, spec, cfg.kv_cache_len)
            }
        };
        let attn_out = maybe_all_reduce(
            g,
            attn_out,
            hidden,
            cfg.act_dtype,
            cfg.tp_world_size,
            Some(layer),
            &format!("layers.{layer}.attn.all_reduce"),
        );
        residual = emit_add(
            g,
            residual,
            attn_out,
            hidden,
            cfg.act_dtype,
            Some(layer),
            &format!("layers.{layer}.attn_residual"),
        );

        // Post-attention RMSNorm (+ optional quantization cast)
        let norm2 = rms_norm_block(
            g,
            residual,
            hidden,
            eps,
            one_plus,
            &format!("model.layers.{layer}.post_attention_layernorm.weight"),
            Some(layer),
        );
        let ffn_w_dtype = match &layer_spec.ffn {
            LayerFfn::SwiGlu(s) | LayerFfn::GeGlu(s) => s.weight_dtype,
            LayerFfn::Moe(s) => s.weight_dtype,
        };
        let norm2_in = maybe_cast_quant(
            g,
            norm2,
            hidden,
            ffn_w_dtype,
            cfg.quantize_activations,
            Some(layer),
            &format!("layers.{layer}.ffn_quant"),
        );

        let ffn_out = match &layer_spec.ffn {
            LayerFfn::SwiGlu(spec) => swiglu_mlp_block(g, norm2_in, spec),
            LayerFfn::GeGlu(spec) => geglu_mlp_block(g, norm2_in, spec),
            LayerFfn::Moe(spec) => moe_layer_block(g, norm2_in, spec),
        };
        let ffn_out = maybe_all_reduce(
            g,
            ffn_out,
            hidden,
            cfg.act_dtype,
            cfg.tp_world_size,
            Some(layer),
            &format!("layers.{layer}.ffn.all_reduce"),
        );
        residual = emit_add(
            g,
            residual,
            ffn_out,
            hidden,
            cfg.act_dtype,
            Some(layer),
            &format!("layers.{layer}.ffn_residual"),
        );
    }

    let h_norm = rms_norm_block(
        g,
        residual,
        hidden,
        cfg.rms_norm_eps,
        cfg.one_plus_weight,
        &cfg.final_norm_weight_key,
        None,
    );
    let tied = if cfg.tie_word_embeddings {
        Some(embed_w)
    } else {
        None
    };

    let logits = if cfg.include_sample {
        let (logits, _) = lm_head_and_sample(
            g,
            h_norm,
            cfg.vocab_size,
            hidden,
            cfg.lm_head_dtype,
            tied,
            &cfg.lm_head_weight_key,
        );
        logits
    } else {
        let logits = lm_head_block(
            g,
            h_norm,
            cfg.vocab_size,
            hidden,
            cfg.lm_head_dtype,
            tied,
            &cfg.lm_head_weight_key,
        );
        g.mark_output(logits);
        logits
    };

    g.validate()?;
    Ok(logits)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Internal helper emitting a standard Linear weight and node."
)]
fn emit_linear(
    g: &mut ModelGraph,
    x: TensorId,
    in_features: usize,
    out_features: usize,
    weight_dtype: DType,
    act_dtype: DType,
    layer: Option<usize>,
    label: &str,
    weight_key: &str,
) -> TensorId {
    let w = g.add_weight(
        format!("{label}.weight"),
        weight_dtype,
        Shape::matrix(out_features, in_features),
        Some(weight_key.to_owned()),
    );
    let out = g.add_activation(
        format!("{label}.out"),
        act_dtype,
        Shape::tokens(out_features),
    );
    g.add_node(
        OpKind::Linear {
            in_features,
            out_features,
            weight_dtype,
            has_bias: false,
        },
        vec![x, w],
        vec![out],
        layer,
        label,
    );
    out
}

fn emit_add(
    g: &mut ModelGraph,
    lhs: TensorId,
    rhs: TensorId,
    hidden: usize,
    act_dtype: DType,
    layer: Option<usize>,
    label: &str,
) -> TensorId {
    let out = g.add_activation(format!("{label}.out"), act_dtype, Shape::tokens(hidden));
    g.add_node(OpKind::Add, vec![lhs, rhs], vec![out], layer, label);
    out
}

fn maybe_cast_quant(
    g: &mut ModelGraph,
    x: TensorId,
    hidden: usize,
    dst_dtype: DType,
    enabled: bool,
    layer: Option<usize>,
    label: &str,
) -> TensorId {
    if !enabled || !dst_dtype.is_quantized() {
        return x;
    }
    let out = g.add_activation(format!("{label}.out"), dst_dtype, Shape::tokens(hidden));
    g.add_node(
        OpKind::CastQuant { dst_dtype },
        vec![x],
        vec![out],
        layer,
        label,
    );
    out
}

fn maybe_all_reduce(
    g: &mut ModelGraph,
    x: TensorId,
    hidden: usize,
    act_dtype: DType,
    tp_world_size: usize,
    layer: Option<usize>,
    label: &str,
) -> TensorId {
    if tp_world_size <= 1 {
        return x;
    }
    let out = g.add_activation(format!("{label}.out"), act_dtype, Shape::tokens(hidden));
    g.add_node(
        OpKind::AllReduce {
            world_size: tp_world_size,
        },
        vec![x],
        vec![out],
        layer,
        label,
    );
    out
}
