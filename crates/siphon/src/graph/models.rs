//! Declarative model lowering from Siphon configuration structs to [`ModelGraph`].
//!
//! Each architecture builder emits a clean, unoptimized SSA graph composed purely of
//! canonical [`OpKind`] operators. Backend-specific fusions and hybrid CPU-SIMD offload
//! decisions are applied downstream by [`crate::graph::lowering::optimize_graph`].

use anyhow::{bail, ensure};

use crate::{ModelConfig, Qwen4Config, Qwen4LayerType, TextConfig, TransformerConfig};

use super::ir::{DType, Dim, ExecTarget, ModelGraph, OpKind, Shape, TensorId};

/// Options controlling precision, KV sizing, and lowering choices when building a [`ModelGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphBuildOptions {
    /// Storage dtype for dense linear projection weights (`q/k/v/o`, dense FFN, shared expert).
    pub weight_dtype: DType,
    /// Storage dtype for MoE routed expert weights (`Nvfp4` or `Mxfp8` for quantized MoE models).
    pub expert_dtype: DType,
    /// Storage dtype for KV caches.
    pub kv_dtype: DType,
    /// Storage dtype for the output LM head weight matrix.
    pub lm_head_dtype: DType,
    /// Storage dtype for intermediate activations.
    pub act_dtype: DType,
    /// Per-stream KV-cache capacity in token positions used for static KV sizing.
    pub kv_cache_len: usize,
    /// Emit explicit [`OpKind::CastQuant`] after `RmsNorm` when targeting quantized weights,
    /// enabling `FusedRmsNormQuant` on capable backends (`sm_120a`).
    pub quantize_activations: bool,
    /// Append a [`OpKind::Sample`] node after [`OpKind::LmHead`].
    pub include_sample: bool,
    /// Tensor-parallel world size (`> 1` inserts [`OpKind::AllReduce`] after attention and FFN).
    pub tp_world_size: usize,
}

impl Default for GraphBuildOptions {
    fn default() -> Self {
        Self {
            weight_dtype: DType::Bf16,
            expert_dtype: DType::Nvfp4,
            kv_dtype: DType::Fp8E4m3,
            lm_head_dtype: DType::Bf16,
            act_dtype: DType::Bf16,
            kv_cache_len: 4096,
            quantize_activations: false,
            include_sample: true,
            tp_world_size: 1,
        }
    }
}

impl GraphBuildOptions {
    /// Architecture-aware default build options matching Siphon's native runtime defaults.
    #[must_use]
    pub fn for_model(cfg: &ModelConfig) -> Self {
        match cfg {
            ModelConfig::Qwen4Moe(_) => Self {
                weight_dtype: DType::Bf16,
                expert_dtype: DType::Nvfp4,
                kv_dtype: DType::Fp8E4m3,
                lm_head_dtype: DType::Fp8E4m3,
                act_dtype: DType::Bf16,
                kv_cache_len: 4096,
                quantize_activations: true,
                include_sample: true,
                tp_world_size: 1,
            },
            ModelConfig::Inkling2(_) => Self {
                weight_dtype: DType::Fp8E4m3,
                expert_dtype: DType::Nvfp4,
                kv_dtype: DType::Nvfp4,
                lm_head_dtype: DType::Fp8E4m3,
                act_dtype: DType::Bf16,
                kv_cache_len: 4096,
                quantize_activations: true,
                include_sample: true,
                tp_world_size: 1,
            },
            ModelConfig::Mistral5(_) => Self {
                weight_dtype: DType::Fp8E4m3,
                expert_dtype: DType::Nvfp4,
                kv_dtype: DType::Bf16,
                lm_head_dtype: DType::Fp8E4m3,
                act_dtype: DType::Bf16,
                kv_cache_len: 4096,
                quantize_activations: false,
                include_sample: true,
                tp_world_size: 1,
            },
            ModelConfig::MuseGlimmer(_) => Self {
                weight_dtype: DType::Nvfp4,
                expert_dtype: DType::Nvfp4,
                kv_dtype: DType::Nvfp4,
                lm_head_dtype: DType::Nvfp4,
                act_dtype: DType::Bf16,
                kv_cache_len: 4096,
                quantize_activations: false,
                include_sample: true,
                tp_world_size: 1,
            },
            ModelConfig::Transformer(_, _) | ModelConfig::Other(_) => Self::default(),
        }
    }

    /// Pure `F32` options with sampling disabled, suitable for numerical parity testing via
    /// [`crate::graph::exec::ReferenceCpuBackend`].
    #[must_use]
    pub const fn f32_reference() -> Self {
        Self {
            weight_dtype: DType::F32,
            expert_dtype: DType::F32,
            kv_dtype: DType::F32,
            lm_head_dtype: DType::F32,
            act_dtype: DType::F32,
            kv_cache_len: 64,
            quantize_activations: false,
            include_sample: false,
            tp_world_size: 1,
        }
    }
}

/// Lowers any supported [`ModelConfig`] into a validated canonical [`ModelGraph`].
pub fn build_model_graph(
    cfg: &ModelConfig,
    opts: &GraphBuildOptions,
) -> anyhow::Result<ModelGraph> {
    match cfg {
        ModelConfig::Transformer(_, t) => build_transformer_graph(t, opts),
        ModelConfig::Qwen4Moe(q) => build_qwen4_graph(q, opts),
        ModelConfig::Inkling2(t) => build_inkling2_graph(t, opts),
        ModelConfig::Mistral5(m) => {
            let synth = TransformerConfig {
                model_type: "mistral5".to_owned(),
                hidden_size: m.dim,
                num_hidden_layers: m.n_layers,
                vocab_size: m.vocab_size,
                num_attention_heads: m.n_heads,
                num_key_value_heads: Some(m.n_kv_heads),
                head_dim: Some(m.head_dim),
                intermediate_size: Some(m.hidden_dim),
                moe_intermediate_size: m.moe.as_ref().map(|mc| mc.expert_hidden_dim),
                num_experts: m.moe.as_ref().map(|mc| mc.num_experts),
                num_experts_per_tok: m.moe.as_ref().map(|mc| mc.num_experts_per_tok),
                max_position_embeddings: m.max_position_embeddings,
                rms_norm_eps: m.norm_eps,
                rope_theta: 1_000_000.0,
                tie_word_embeddings: false,
            };
            build_transformer_graph(&synth, opts)
        }
        ModelConfig::MuseGlimmer(mg) => {
            let synth = TransformerConfig {
                model_type: "muse_glimmer".to_owned(),
                hidden_size: mg.hidden_size,
                num_hidden_layers: mg.num_hidden_layers,
                vocab_size: mg.vocab_size,
                num_attention_heads: mg.num_attention_heads,
                num_key_value_heads: Some(mg.num_key_value_heads),
                head_dim: Some(mg.head_dim),
                intermediate_size: Some(mg.intermediate_size),
                moe_intermediate_size: None,
                num_experts: None,
                num_experts_per_tok: None,
                max_position_embeddings: mg.max_position_embeddings,
                rms_norm_eps: mg.rms_norm_eps,
                rope_theta: f64::from(mg.rope_theta),
                tie_word_embeddings: false,
            };
            build_transformer_graph(&synth, opts)
        }
        ModelConfig::Other(g) => {
            let hidden_size = g.hidden_size.ok_or_else(|| {
                anyhow::anyhow!("generic config missing hidden_size for graph lowering")
            })?;
            let num_hidden_layers = g.num_hidden_layers.ok_or_else(|| {
                anyhow::anyhow!("generic config missing num_hidden_layers for graph lowering")
            })?;
            let vocab_size = g.vocab_size.ok_or_else(|| {
                anyhow::anyhow!("generic config missing vocab_size for graph lowering")
            })?;
            let num_attention_heads = g.num_attention_heads.ok_or_else(|| {
                anyhow::anyhow!("generic config missing num_attention_heads for graph lowering")
            })?;
            let synth = TransformerConfig {
                model_type: g.model_type.clone().unwrap_or_else(|| "generic".to_owned()),
                hidden_size,
                num_hidden_layers,
                vocab_size,
                num_attention_heads,
                num_key_value_heads: g.num_key_value_heads,
                head_dim: g.head_dim,
                intermediate_size: g.intermediate_size,
                moe_intermediate_size: g.num_experts.and(g.intermediate_size),
                num_experts: g.num_experts,
                num_experts_per_tok: g.num_experts_per_tok,
                max_position_embeddings: g.max_position_embeddings.unwrap_or(131_072),
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                tie_word_embeddings: false,
            };
            build_transformer_graph(&synth, opts)
        }
    }
}

/// Lowers a standard decoder-only GQA dense or MoE transformer (`Llama 3`, `Qwen 2.5`,
/// `Qwen 3`, `Qwen 3 MoE`, `Mistral`, `Gemma`) into a canonical [`ModelGraph`].
#[expect(
    clippy::too_many_lines,
    reason = "declarative layer-by-layer lowering of dense and MoE transformers"
)]
pub fn build_transformer_graph(
    cfg: &TransformerConfig,
    opts: &GraphBuildOptions,
) -> anyhow::Result<ModelGraph> {
    cfg.validate()?;
    let hidden = cfg.hidden_size;
    let q_heads = cfg.num_attention_heads;
    let kv_heads = cfg.kv_heads();
    let head_dim = cfg.head_dim();
    let q_dim = q_heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let is_gemma = cfg.model_type.starts_with("gemma");
    let one_plus_weight = is_gemma;
    let is_moe =
        cfg.num_experts.is_some_and(|e| e > 0) && cfg.num_experts_per_tok.is_some_and(|k| k > 0);
    let graph_name = if cfg.model_type.is_empty() {
        "transformer".to_owned()
    } else {
        cfg.model_type.clone()
    };

    let mut graph = ModelGraph::new(graph_name);
    let token_ids = graph.add_input("token_ids", DType::U32, Shape::new(vec![Dim::BatchSeq]));
    let embed_w = graph.add_weight(
        "embed_tokens.weight",
        opts.weight_dtype,
        Shape::matrix(cfg.vocab_size, hidden),
        Some("model.embed_tokens.weight".to_owned()),
    );

    let mut residual = graph.add_activation("embed.out", opts.act_dtype, Shape::tokens(hidden));
    graph.add_node(
        OpKind::Embed {
            vocab_size: cfg.vocab_size,
            hidden_size: hidden,
        },
        vec![token_ids, embed_w],
        vec![residual],
        None,
        "embed_tokens",
    );

    for layer in 0..cfg.num_hidden_layers {
        // -- Attention block --
        let in_ln_w = graph.add_weight(
            format!("layers.{layer}.input_layernorm.weight"),
            opts.act_dtype,
            Shape::vector(hidden),
            Some(format!("model.layers.{layer}.input_layernorm.weight")),
        );
        let norm1 = emit_rmsnorm(
            &mut graph,
            residual,
            in_ln_w,
            hidden,
            cfg.rms_norm_eps,
            one_plus_weight,
            opts.act_dtype,
            Some(layer),
            &format!("layers.{layer}.input_layernorm"),
        );
        let norm1_in = maybe_cast_quant(
            &mut graph,
            norm1,
            hidden,
            opts.weight_dtype,
            opts.quantize_activations,
            Some(layer),
            &format!("layers.{layer}.attn_quant"),
        );

        let q = emit_linear(
            &mut graph,
            norm1_in,
            hidden,
            q_dim,
            opts.weight_dtype,
            opts.act_dtype,
            Some(layer),
            &format!("layers.{layer}.self_attn.q_proj"),
            &format!("model.layers.{layer}.self_attn.q_proj.weight"),
        );
        let k = emit_linear(
            &mut graph,
            norm1_in,
            hidden,
            kv_dim,
            opts.weight_dtype,
            opts.act_dtype,
            Some(layer),
            &format!("layers.{layer}.self_attn.k_proj"),
            &format!("model.layers.{layer}.self_attn.k_proj.weight"),
        );
        let v = emit_linear(
            &mut graph,
            norm1_in,
            hidden,
            kv_dim,
            opts.weight_dtype,
            opts.act_dtype,
            Some(layer),
            &format!("layers.{layer}.self_attn.v_proj"),
            &format!("model.layers.{layer}.self_attn.v_proj.weight"),
        );

        let q_rot = graph.add_activation(
            format!("layers.{layer}.self_attn.q_rot"),
            opts.act_dtype,
            Shape::tokens(q_dim),
        );
        let k_rot = graph.add_activation(
            format!("layers.{layer}.self_attn.k_rot"),
            opts.act_dtype,
            Shape::tokens(kv_dim),
        );
        graph.add_node(
            OpKind::Rope {
                head_dim,
                rope_theta: cfg.rope_theta,
                partial_rotary_dim: None,
                mrope: false,
            },
            vec![q, k],
            vec![q_rot, k_rot],
            Some(layer),
            format!("layers.{layer}.self_attn.rope"),
        );

        let kv_cache = graph.add_kv_cache(
            format!("layers.{layer}.self_attn.kv_cache"),
            opts.kv_dtype,
            Shape::new(vec![
                Dim::Batch,
                Dim::Const(2),
                Dim::Const(kv_heads),
                Dim::Const(opts.kv_cache_len),
                Dim::Const(head_dim),
            ]),
        );
        let attn_ctx = graph.add_activation(
            format!("layers.{layer}.self_attn.ctx"),
            opts.act_dtype,
            Shape::tokens(q_dim),
        );
        graph.add_node(
            OpKind::Sdpa {
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                head_dim,
                causal: true,
                sliding_window: None,
                kv_dtype: opts.kv_dtype,
            },
            vec![q_rot, k_rot, v, kv_cache],
            vec![attn_ctx],
            Some(layer),
            format!("layers.{layer}.self_attn.sdpa"),
        );

        let o_out = emit_linear(
            &mut graph,
            attn_ctx,
            q_dim,
            hidden,
            opts.weight_dtype,
            opts.act_dtype,
            Some(layer),
            &format!("layers.{layer}.self_attn.o_proj"),
            &format!("model.layers.{layer}.self_attn.o_proj.weight"),
        );
        let o_out = maybe_all_reduce(
            &mut graph,
            o_out,
            hidden,
            opts.act_dtype,
            opts.tp_world_size,
            Some(layer),
            &format!("layers.{layer}.self_attn.all_reduce"),
        );
        residual = emit_add(
            &mut graph,
            residual,
            o_out,
            hidden,
            opts.act_dtype,
            Some(layer),
            &format!("layers.{layer}.attn_residual"),
        );

        // -- FFN / MoE block --
        let post_ln_w = graph.add_weight(
            format!("layers.{layer}.post_attention_layernorm.weight"),
            opts.act_dtype,
            Shape::vector(hidden),
            Some(format!(
                "model.layers.{layer}.post_attention_layernorm.weight"
            )),
        );
        let norm2 = emit_rmsnorm(
            &mut graph,
            residual,
            post_ln_w,
            hidden,
            cfg.rms_norm_eps,
            one_plus_weight,
            opts.act_dtype,
            Some(layer),
            &format!("layers.{layer}.post_attention_layernorm"),
        );

        let ffn_out = if is_moe {
            let num_experts = cfg.num_experts.unwrap_or(0);
            let top_k = cfg.num_experts_per_tok.unwrap_or(0);
            let inter = cfg
                .moe_intermediate_size
                .or(cfg.intermediate_size)
                .unwrap_or(hidden * 4);
            let norm2_in = maybe_cast_quant(
                &mut graph,
                norm2,
                hidden,
                opts.expert_dtype,
                opts.quantize_activations,
                Some(layer),
                &format!("layers.{layer}.moe_quant"),
            );
            emit_moe_block(
                &mut graph,
                norm2,
                norm2_in,
                hidden,
                inter,
                num_experts,
                top_k,
                true,
                opts.expert_dtype,
                opts.act_dtype,
                layer,
            )
        } else {
            let inter = cfg.intermediate_size.unwrap_or(hidden * 4);
            let norm2_in = maybe_cast_quant(
                &mut graph,
                norm2,
                hidden,
                opts.weight_dtype,
                opts.quantize_activations,
                Some(layer),
                &format!("layers.{layer}.mlp_quant"),
            );
            let gate = emit_linear(
                &mut graph,
                norm2_in,
                hidden,
                inter,
                opts.weight_dtype,
                opts.act_dtype,
                Some(layer),
                &format!("layers.{layer}.mlp.gate_proj"),
                &format!("model.layers.{layer}.mlp.gate_proj.weight"),
            );
            let up = emit_linear(
                &mut graph,
                norm2_in,
                hidden,
                inter,
                opts.weight_dtype,
                opts.act_dtype,
                Some(layer),
                &format!("layers.{layer}.mlp.up_proj"),
                &format!("model.layers.{layer}.mlp.up_proj.weight"),
            );
            let act = if is_gemma {
                let g_act = graph.add_activation(
                    format!("layers.{layer}.mlp.gelu"),
                    opts.act_dtype,
                    Shape::tokens(inter),
                );
                graph.add_node(
                    OpKind::Gelu,
                    vec![gate],
                    vec![g_act],
                    Some(layer),
                    format!("layers.{layer}.mlp.gelu"),
                );
                let prod = graph.add_activation(
                    format!("layers.{layer}.mlp.geglu"),
                    opts.act_dtype,
                    Shape::tokens(inter),
                );
                graph.add_node(
                    OpKind::Mul,
                    vec![g_act, up],
                    vec![prod],
                    Some(layer),
                    format!("layers.{layer}.mlp.geglu_mul"),
                );
                prod
            } else {
                let swiglu = graph.add_activation(
                    format!("layers.{layer}.mlp.swiglu"),
                    opts.act_dtype,
                    Shape::tokens(inter),
                );
                graph.add_node(
                    OpKind::SiluMul,
                    vec![gate, up],
                    vec![swiglu],
                    Some(layer),
                    format!("layers.{layer}.mlp.silu_mul"),
                );
                swiglu
            };
            emit_linear(
                &mut graph,
                act,
                inter,
                hidden,
                opts.weight_dtype,
                opts.act_dtype,
                Some(layer),
                &format!("layers.{layer}.mlp.down_proj"),
                &format!("model.layers.{layer}.mlp.down_proj.weight"),
            )
        };

        let ffn_out = maybe_all_reduce(
            &mut graph,
            ffn_out,
            hidden,
            opts.act_dtype,
            opts.tp_world_size,
            Some(layer),
            &format!("layers.{layer}.mlp.all_reduce"),
        );
        residual = emit_add(
            &mut graph,
            residual,
            ffn_out,
            hidden,
            opts.act_dtype,
            Some(layer),
            &format!("layers.{layer}.mlp_residual"),
        );
    }

    emit_lm_head_and_output(
        &mut graph,
        residual,
        hidden,
        cfg.vocab_size,
        cfg.rms_norm_eps,
        one_plus_weight,
        if cfg.tie_word_embeddings {
            Some(embed_w)
        } else {
            None
        },
        opts,
    );

    graph.validate()?;
    Ok(graph)
}

/// Lowers Alibaba Qwen 4 MoE (`qwen4_moe`: hybrid Gated DeltaNet + Qwen Sparse Attention +
/// multi-stream Hyper-Connections + Per-Layer Embeddings + routed & shared MoE) into a
/// canonical [`ModelGraph`].
#[expect(
    clippy::too_many_lines,
    reason = "declarative layer-by-layer lowering of Qwen 4 hybrid GDN + QSA + HC + PLE + MoE"
)]
pub fn build_qwen4_graph(
    cfg: &Qwen4Config,
    opts: &GraphBuildOptions,
) -> anyhow::Result<ModelGraph> {
    cfg.validate()?;
    let hidden = cfg.hidden_size;
    let hc_count = cfg.hc_count;
    let hc_hidden = cfg.hc_hidden_size();

    let mut g = ModelGraph::new("qwen4_moe");
    let token_ids = g.add_input("token_ids", DType::U32, Shape::new(vec![Dim::BatchSeq]));
    let embed_w = g.add_weight(
        "embed_tokens.weight",
        opts.weight_dtype,
        Shape::matrix(cfg.vocab_size, hidden),
        Some("model.language_model.embed_tokens.weight".to_owned()),
    );

    let embed_out = g.add_activation("embed.out", opts.act_dtype, Shape::tokens(hidden));
    g.add_node(
        OpKind::Embed {
            vocab_size: cfg.vocab_size,
            hidden_size: hidden,
        },
        vec![token_ids, embed_w],
        vec![embed_out],
        None,
        "embed_tokens",
    );

    // Expand residual stream into `hc_count` parallel Hyper-Connection lanes.
    let mut hc_state = g.add_activation("hc.init", opts.act_dtype, Shape::tokens(hc_hidden));
    g.add_node(
        OpKind::ResidualMix { width: hc_count },
        vec![embed_out],
        vec![hc_state],
        None,
        "hc_expand",
    );

    for layer in 0..cfg.num_hidden_layers {
        // Optional Per-Layer N-gram Embedding (PLE) gated residual injection.
        if cfg.has_ple(layer) {
            let ple_dim = cfg.ple_dim();
            let ple_conv_w = g.add_weight(
                format!("layers.{layer}.ple.conv1d.weight"),
                opts.act_dtype,
                Shape::matrix(ple_dim, cfg.ple_conv_kernel_size),
                Some(format!(
                    "model.language_model.layers.{layer}.ple.conv1d.weight"
                )),
            );
            let ple_conv_state = g.add_state(
                format!("layers.{layer}.ple.conv_state"),
                opts.act_dtype,
                Shape::new(vec![
                    Dim::Batch,
                    Dim::Const(ple_dim),
                    Dim::Const(cfg.ple_conv_kernel_size.saturating_sub(1).max(1)),
                ]),
            );
            let ple_conv = g.add_activation(
                format!("layers.{layer}.ple.conv_out"),
                opts.act_dtype,
                Shape::tokens(ple_dim),
            );
            g.add_node(
                OpKind::Conv1d {
                    channels: ple_dim,
                    kernel_size: cfg.ple_conv_kernel_size,
                    dilation: 1,
                },
                vec![hc_state, ple_conv_w, ple_conv_state],
                vec![ple_conv],
                Some(layer),
                format!("layers.{layer}.ple.conv1d"),
            );
            let ple_gate_w = g.add_weight(
                format!("layers.{layer}.ple.gate.weight"),
                opts.weight_dtype,
                Shape::matrix(hidden, ple_dim),
                Some(format!(
                    "model.language_model.layers.{layer}.ple.gate.weight"
                )),
            );
            let next_hc = g.add_activation(
                format!("layers.{layer}.ple.hc_out"),
                opts.act_dtype,
                Shape::tokens(hc_hidden),
            );
            g.add_node(
                OpKind::PleGate { ple_dim },
                vec![hc_state, ple_conv, ple_gate_w],
                vec![next_hc],
                Some(layer),
                format!("layers.{layer}.ple.gate"),
            );
            hc_state = next_hc;
        }

        // Pre-attention Hyper-Connection mix -> single hidden stream.
        let hc_attn_in_w = g.add_weight(
            format!("layers.{layer}.hc_attn.in.weight"),
            opts.act_dtype,
            Shape::matrix(hc_count, cfg.hc_lowrank),
            Some(format!(
                "model.language_model.layers.{layer}.hc_attn.in.weight"
            )),
        );
        let attn_in = g.add_activation(
            format!("layers.{layer}.hc_attn.in"),
            opts.act_dtype,
            Shape::tokens(hidden),
        );
        g.add_node(
            OpKind::ResidualMix { width: hc_count },
            vec![hc_state, hc_attn_in_w],
            vec![attn_in],
            Some(layer),
            format!("layers.{layer}.hc_attn.mix"),
        );

        let in_ln_w = g.add_weight(
            format!("layers.{layer}.input_layernorm.weight"),
            opts.act_dtype,
            Shape::vector(hidden),
            Some(format!(
                "model.language_model.layers.{layer}.input_layernorm.weight"
            )),
        );
        let norm1 = emit_rmsnorm(
            &mut g,
            attn_in,
            in_ln_w,
            hidden,
            cfg.rms_norm_eps,
            true,
            opts.act_dtype,
            Some(layer),
            &format!("layers.{layer}.input_layernorm"),
        );
        let norm1_in = maybe_cast_quant(
            &mut g,
            norm1,
            hidden,
            opts.weight_dtype,
            opts.quantize_activations,
            Some(layer),
            &format!("layers.{layer}.attn_quant"),
        );

        // Attention branch: Gated DeltaNet (linear) or Qwen Sparse Attention (full).
        let attn_out = match cfg.layer_types[layer] {
            Qwen4LayerType::LinearAttention => {
                let conv_dim = cfg.linear_conv_dim();
                let val_dim = cfg.linear_value_dim();
                let qkv = emit_linear(
                    &mut g,
                    norm1_in,
                    hidden,
                    conv_dim,
                    opts.weight_dtype,
                    opts.act_dtype,
                    Some(layer),
                    &format!("layers.{layer}.linear_attn.in_proj_qkv"),
                    &format!("model.language_model.layers.{layer}.linear_attn.in_proj_qkv.weight"),
                );
                let conv_w = g.add_weight(
                    format!("layers.{layer}.linear_attn.conv1d.weight"),
                    opts.act_dtype,
                    Shape::matrix(conv_dim, cfg.linear_conv_kernel_dim),
                    Some(format!(
                        "model.language_model.layers.{layer}.linear_attn.conv1d.weight"
                    )),
                );
                let conv_state = g.add_state(
                    format!("layers.{layer}.linear_attn.conv_state"),
                    opts.act_dtype,
                    Shape::new(vec![
                        Dim::Batch,
                        Dim::Const(conv_dim),
                        Dim::Const(cfg.linear_conv_kernel_dim.saturating_sub(1).max(1)),
                    ]),
                );
                let qkv_conv = g.add_activation(
                    format!("layers.{layer}.linear_attn.conv_out"),
                    opts.act_dtype,
                    Shape::tokens(conv_dim),
                );
                g.add_node(
                    OpKind::Conv1d {
                        channels: conv_dim,
                        kernel_size: cfg.linear_conv_kernel_dim,
                        dilation: 1,
                    },
                    vec![qkv, conv_w, conv_state],
                    vec![qkv_conv],
                    Some(layer),
                    format!("layers.{layer}.linear_attn.conv1d"),
                );
                let rec_state = g.add_state(
                    format!("layers.{layer}.linear_attn.recurrent_state"),
                    DType::F16,
                    Shape::new(vec![
                        Dim::Batch,
                        Dim::Const(cfg.linear_num_value_heads),
                        Dim::Const(cfg.linear_key_head_dim),
                        Dim::Const(cfg.linear_value_head_dim),
                    ]),
                );
                let gdn_out = g.add_activation(
                    format!("layers.{layer}.linear_attn.gdn_out"),
                    opts.act_dtype,
                    Shape::tokens(val_dim),
                );
                g.add_node(
                    OpKind::GdnRecurrent {
                        num_key_heads: cfg.linear_num_key_heads,
                        num_value_heads: cfg.linear_num_value_heads,
                        head_dim: cfg.linear_value_head_dim,
                        state_dtype: DType::F16,
                    },
                    vec![qkv_conv, rec_state],
                    vec![gdn_out],
                    Some(layer),
                    format!("layers.{layer}.linear_attn.gdn"),
                );
                emit_linear(
                    &mut g,
                    gdn_out,
                    val_dim,
                    hidden,
                    opts.weight_dtype,
                    opts.act_dtype,
                    Some(layer),
                    &format!("layers.{layer}.linear_attn.out_proj"),
                    &format!("model.language_model.layers.{layer}.linear_attn.out_proj.weight"),
                )
            }
            Qwen4LayerType::FullAttention => {
                let q_dim = cfg.num_attention_heads * cfg.head_dim;
                let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                let q = emit_linear(
                    &mut g,
                    norm1_in,
                    hidden,
                    q_dim,
                    opts.weight_dtype,
                    opts.act_dtype,
                    Some(layer),
                    &format!("layers.{layer}.self_attn.q_proj"),
                    &format!("model.language_model.layers.{layer}.self_attn.q_proj.weight"),
                );
                let k = emit_linear(
                    &mut g,
                    norm1_in,
                    hidden,
                    kv_dim,
                    opts.weight_dtype,
                    opts.act_dtype,
                    Some(layer),
                    &format!("layers.{layer}.self_attn.k_proj"),
                    &format!("model.language_model.layers.{layer}.self_attn.k_proj.weight"),
                );
                let v = emit_linear(
                    &mut g,
                    norm1_in,
                    hidden,
                    kv_dim,
                    opts.weight_dtype,
                    opts.act_dtype,
                    Some(layer),
                    &format!("layers.{layer}.self_attn.v_proj"),
                    &format!("model.language_model.layers.{layer}.self_attn.v_proj.weight"),
                );
                let q_rot = g.add_activation(
                    format!("layers.{layer}.self_attn.q_rot"),
                    opts.act_dtype,
                    Shape::tokens(q_dim),
                );
                let k_rot = g.add_activation(
                    format!("layers.{layer}.self_attn.k_rot"),
                    opts.act_dtype,
                    Shape::tokens(kv_dim),
                );
                g.add_node(
                    OpKind::Rope {
                        head_dim: cfg.head_dim,
                        rope_theta: cfg.rope_parameters.rope_theta,
                        partial_rotary_dim: Some(cfg.rotary_dim()),
                        mrope: true,
                    },
                    vec![q, k],
                    vec![q_rot, k_rot],
                    Some(layer),
                    format!("layers.{layer}.self_attn.mrope"),
                );
                let kv_cache = g.add_kv_cache(
                    format!("layers.{layer}.self_attn.kv_cache"),
                    opts.kv_dtype,
                    Shape::new(vec![
                        Dim::Batch,
                        Dim::Const(2),
                        Dim::Const(cfg.num_key_value_heads),
                        Dim::Const(opts.kv_cache_len),
                        Dim::Const(cfg.head_dim),
                    ]),
                );
                let qsa_ctx = g.add_activation(
                    format!("layers.{layer}.self_attn.qsa_ctx"),
                    opts.act_dtype,
                    Shape::tokens(q_dim),
                );
                g.add_node(
                    OpKind::Qsa {
                        num_q_heads: cfg.num_attention_heads,
                        num_kv_heads: cfg.num_key_value_heads,
                        head_dim: cfg.head_dim,
                        topk: cfg.indexer_budget,
                        compress_ratio: cfg.indexer_compress_ratio,
                        kv_dtype: opts.kv_dtype,
                    },
                    vec![q_rot, k_rot, v, kv_cache],
                    vec![qsa_ctx],
                    Some(layer),
                    format!("layers.{layer}.self_attn.qsa"),
                );
                emit_linear(
                    &mut g,
                    qsa_ctx,
                    q_dim,
                    hidden,
                    opts.weight_dtype,
                    opts.act_dtype,
                    Some(layer),
                    &format!("layers.{layer}.self_attn.o_proj"),
                    &format!("model.language_model.layers.{layer}.self_attn.o_proj.weight"),
                )
            }
        };

        let attn_out = maybe_all_reduce(
            &mut g,
            attn_out,
            hidden,
            opts.act_dtype,
            opts.tp_world_size,
            Some(layer),
            &format!("layers.{layer}.attn.all_reduce"),
        );

        // Post-attention Hyper-Connection inject into 4-stream state.
        let hc_attn_out_w = g.add_weight(
            format!("layers.{layer}.hc_attn.out.weight"),
            opts.act_dtype,
            Shape::matrix(hc_count, hc_count),
            Some(format!(
                "model.language_model.layers.{layer}.hc_attn.out.weight"
            )),
        );
        let hc_after_attn = g.add_activation(
            format!("layers.{layer}.hc_attn.out"),
            opts.act_dtype,
            Shape::tokens(hc_hidden),
        );
        g.add_node(
            OpKind::ResidualMix { width: hc_count },
            vec![hc_state, attn_out, hc_attn_out_w],
            vec![hc_after_attn],
            Some(layer),
            format!("layers.{layer}.hc_attn.inject"),
        );
        hc_state = hc_after_attn;

        // Pre-MoE Hyper-Connection mix + RMSNorm.
        let hc_moe_in_w = g.add_weight(
            format!("layers.{layer}.hc_moe.in.weight"),
            opts.act_dtype,
            Shape::matrix(hc_count, cfg.hc_lowrank),
            Some(format!(
                "model.language_model.layers.{layer}.hc_moe.in.weight"
            )),
        );
        let moe_in = g.add_activation(
            format!("layers.{layer}.hc_moe.in"),
            opts.act_dtype,
            Shape::tokens(hidden),
        );
        g.add_node(
            OpKind::ResidualMix { width: hc_count },
            vec![hc_state, hc_moe_in_w],
            vec![moe_in],
            Some(layer),
            format!("layers.{layer}.hc_moe.mix"),
        );

        let post_ln_w = g.add_weight(
            format!("layers.{layer}.post_attention_layernorm.weight"),
            opts.act_dtype,
            Shape::vector(hidden),
            Some(format!(
                "model.language_model.layers.{layer}.post_attention_layernorm.weight"
            )),
        );
        let norm2 = emit_rmsnorm(
            &mut g,
            moe_in,
            post_ln_w,
            hidden,
            cfg.rms_norm_eps,
            true,
            opts.act_dtype,
            Some(layer),
            &format!("layers.{layer}.post_attention_layernorm"),
        );
        let norm2_q = maybe_cast_quant(
            &mut g,
            norm2,
            hidden,
            opts.expert_dtype,
            opts.quantize_activations,
            Some(layer),
            &format!("layers.{layer}.moe_quant"),
        );

        // Routed MoE (`num_experts` top-`num_experts_per_tok`).
        let routed_out = emit_moe_block(
            &mut g,
            norm2,
            norm2_q,
            hidden,
            cfg.moe_intermediate_size,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.norm_topk_prob,
            opts.expert_dtype,
            opts.act_dtype,
            layer,
        );

        // Shared dense SwiGLU expert.
        let sh_inter = cfg.shared_expert_intermediate_size;
        let sh_gate = emit_linear(
            &mut g,
            norm2,
            hidden,
            sh_inter,
            opts.weight_dtype,
            opts.act_dtype,
            Some(layer),
            &format!("layers.{layer}.mlp.shared_expert.gate_proj"),
            &format!("model.language_model.layers.{layer}.mlp.shared_expert.gate_proj.weight"),
        );
        let sh_up = emit_linear(
            &mut g,
            norm2,
            hidden,
            sh_inter,
            opts.weight_dtype,
            opts.act_dtype,
            Some(layer),
            &format!("layers.{layer}.mlp.shared_expert.up_proj"),
            &format!("model.language_model.layers.{layer}.mlp.shared_expert.up_proj.weight"),
        );
        let sh_act = g.add_activation(
            format!("layers.{layer}.mlp.shared_expert.swiglu"),
            opts.act_dtype,
            Shape::tokens(sh_inter),
        );
        g.add_node(
            OpKind::SiluMul,
            vec![sh_gate, sh_up],
            vec![sh_act],
            Some(layer),
            format!("layers.{layer}.mlp.shared_expert.silu_mul"),
        );
        let sh_down = emit_linear(
            &mut g,
            sh_act,
            sh_inter,
            hidden,
            opts.weight_dtype,
            opts.act_dtype,
            Some(layer),
            &format!("layers.{layer}.mlp.shared_expert.down_proj"),
            &format!("model.language_model.layers.{layer}.mlp.shared_expert.down_proj.weight"),
        );

        let moe_sum = emit_add(
            &mut g,
            routed_out,
            sh_down,
            hidden,
            opts.act_dtype,
            Some(layer),
            &format!("layers.{layer}.mlp.routed_plus_shared"),
        );
        let moe_sum = maybe_all_reduce(
            &mut g,
            moe_sum,
            hidden,
            opts.act_dtype,
            opts.tp_world_size,
            Some(layer),
            &format!("layers.{layer}.mlp.all_reduce"),
        );

        let hc_moe_out_w = g.add_weight(
            format!("layers.{layer}.hc_moe.out.weight"),
            opts.act_dtype,
            Shape::matrix(hc_count, hc_count),
            Some(format!(
                "model.language_model.layers.{layer}.hc_moe.out.weight"
            )),
        );
        let hc_after_moe = g.add_activation(
            format!("layers.{layer}.hc_moe.out"),
            opts.act_dtype,
            Shape::tokens(hc_hidden),
        );
        g.add_node(
            OpKind::ResidualMix { width: hc_count },
            vec![hc_state, moe_sum, hc_moe_out_w],
            vec![hc_after_moe],
            Some(layer),
            format!("layers.{layer}.hc_moe.inject"),
        );
        hc_state = hc_after_moe;
    }

    // Collapse Hyper-Connection lanes to a single hidden stream before final RMSNorm & LM head.
    let final_h = g.add_activation("hc.collapse", opts.act_dtype, Shape::tokens(hidden));
    g.add_node(
        OpKind::ResidualMix { width: hc_count },
        vec![hc_state],
        vec![final_h],
        None,
        "hc_collapse",
    );

    emit_lm_head_and_output(
        &mut g,
        final_h,
        hidden,
        cfg.vocab_size,
        cfg.rms_norm_eps,
        true,
        None,
        opts,
    );

    g.validate()?;
    Ok(g)
}

struct InklingLayerWeights {
    sconv: TensorId,
    in_ln: TensorId,
    q_proj: TensorId,
    k_proj: TensorId,
    v_proj: TensorId,
    o_proj: TensorId,
    post_ln: TensorId,
    router: TensorId,
    experts: TensorId,
}

/// Lowers Thinking Machines Lab Inkling 2 Mini (looped short-conv + sliding/global attention +
/// MoE architecture) into a canonical [`ModelGraph`].
///
/// Repeated passes through the looped core (`loop_config.core_start..loop_config.core_end`)
/// share physical weight [`TensorId`]s while allocating distinct per-visit KV caches and
/// causal short-convolution states.
#[expect(
    clippy::too_many_lines,
    reason = "declarative lowering of Inkling 2 Mini looped conv, attention, and MoE visits"
)]
pub fn build_inkling2_graph(
    cfg: &TextConfig,
    opts: &GraphBuildOptions,
) -> anyhow::Result<ModelGraph> {
    ensure!(cfg.hidden_size > 0, "hidden_size must be positive");
    ensure!(
        cfg.num_hidden_layers > 0,
        "num_hidden_layers must be positive"
    );
    ensure!(
        cfg.loop_config.core_end <= cfg.num_hidden_layers,
        "loop core_end {} exceeds num_hidden_layers {}",
        cfg.loop_config.core_end,
        cfg.num_hidden_layers
    );

    let hidden = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    let mut graph = ModelGraph::new("inkling2");
    let token_ids = graph.add_input("token_ids", DType::U32, Shape::new(vec![Dim::BatchSeq]));
    let embed_w = graph.add_weight(
        "embed_tokens.weight",
        opts.weight_dtype,
        Shape::matrix(cfg.vocab_size, hidden),
        Some("model.language_model.embed_tokens.weight".to_owned()),
    );
    let mut residual = graph.add_activation("embed.out", opts.act_dtype, Shape::tokens(hidden));
    graph.add_node(
        OpKind::Embed {
            vocab_size: cfg.vocab_size,
            hidden_size: hidden,
        },
        vec![token_ids, embed_w],
        vec![residual],
        None,
        "embed_tokens",
    );

    // Pre-allocate physical layer weights once so looped core passes share weight tensors.
    let mut layer_weights = Vec::with_capacity(cfg.num_hidden_layers);
    for layer in 0..cfg.num_hidden_layers {
        let sconv = graph.add_weight(
            format!("layers.{layer}.sconv.weight"),
            opts.act_dtype,
            Shape::matrix(hidden, cfg.sconv_kernel_size),
            Some(format!("model.language_model.layers.{layer}.sconv.weight")),
        );
        let in_ln = graph.add_weight(
            format!("layers.{layer}.input_layernorm.weight"),
            opts.act_dtype,
            Shape::vector(hidden),
            Some(format!(
                "model.language_model.layers.{layer}.input_layernorm.weight"
            )),
        );
        let q_proj = graph.add_weight(
            format!("layers.{layer}.self_attn.q_proj.weight"),
            opts.weight_dtype,
            Shape::matrix(q_dim, hidden),
            Some(format!(
                "model.language_model.layers.{layer}.self_attn.q_proj.weight"
            )),
        );
        let k_proj = graph.add_weight(
            format!("layers.{layer}.self_attn.k_proj.weight"),
            opts.weight_dtype,
            Shape::matrix(kv_dim, hidden),
            Some(format!(
                "model.language_model.layers.{layer}.self_attn.k_proj.weight"
            )),
        );
        let v_proj = graph.add_weight(
            format!("layers.{layer}.self_attn.v_proj.weight"),
            opts.weight_dtype,
            Shape::matrix(kv_dim, hidden),
            Some(format!(
                "model.language_model.layers.{layer}.self_attn.v_proj.weight"
            )),
        );
        let o_proj = graph.add_weight(
            format!("layers.{layer}.self_attn.o_proj.weight"),
            opts.weight_dtype,
            Shape::matrix(hidden, q_dim),
            Some(format!(
                "model.language_model.layers.{layer}.self_attn.o_proj.weight"
            )),
        );
        let post_ln = graph.add_weight(
            format!("layers.{layer}.post_attention_layernorm.weight"),
            opts.act_dtype,
            Shape::vector(hidden),
            Some(format!(
                "model.language_model.layers.{layer}.post_attention_layernorm.weight"
            )),
        );
        let router = graph.add_weight(
            format!("layers.{layer}.mlp.gate.weight"),
            opts.act_dtype,
            Shape::matrix(cfg.n_routed_experts, hidden),
            Some(format!(
                "model.language_model.layers.{layer}.mlp.gate.weight"
            )),
        );
        let experts = graph.add_weight(
            format!("layers.{layer}.mlp.experts.weight"),
            opts.expert_dtype,
            Shape::new(vec![
                Dim::Const(cfg.n_routed_experts),
                Dim::Const(3),
                Dim::Const(cfg.intermediate_size),
                Dim::Const(hidden),
            ]),
            Some(format!(
                "model.language_model.layers.{layer}.mlp.experts.weight"
            )),
        );
        layer_weights.push(InklingLayerWeights {
            sconv,
            in_ln,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            post_ln,
            router,
            experts,
        });
    }

    let visits = cfg.visit_layers(cfg.loop_config.num_passes);
    if visits.is_empty() {
        bail!("inkling2 loop_config produced zero layer visits");
    }

    for (visit, layer) in visits.into_iter().enumerate() {
        let weights = &layer_weights[layer];
        let tag = format!("v{visit}_l{layer}");

        // Causal short convolution with per-visit state.
        let sconv_state = graph.add_state(
            format!("{tag}.sconv_state"),
            opts.act_dtype,
            Shape::new(vec![
                Dim::Batch,
                Dim::Const(hidden),
                Dim::Const(cfg.sconv_kernel_size.saturating_sub(1).max(1)),
            ]),
        );
        let sconv_out = graph.add_activation(
            format!("{tag}.sconv_out"),
            opts.act_dtype,
            Shape::tokens(hidden),
        );
        graph.add_node(
            OpKind::Conv1d {
                channels: hidden,
                kernel_size: cfg.sconv_kernel_size,
                dilation: 1,
            },
            vec![residual, weights.sconv, sconv_state],
            vec![sconv_out],
            Some(layer),
            format!("{tag}.sconv"),
        );

        let norm1 = emit_rmsnorm(
            &mut graph,
            sconv_out,
            weights.in_ln,
            hidden,
            cfg.rms_norm_eps,
            false,
            opts.act_dtype,
            Some(layer),
            &format!("{tag}.input_layernorm"),
        );
        let norm1_in = maybe_cast_quant(
            &mut graph,
            norm1,
            hidden,
            opts.weight_dtype,
            opts.quantize_activations,
            Some(layer),
            &format!("{tag}.attn_quant"),
        );

        let q = emit_linear_with_weight(
            &mut graph,
            norm1_in,
            weights.q_proj,
            hidden,
            q_dim,
            opts.weight_dtype,
            opts.act_dtype,
            Some(layer),
            &format!("{tag}.q_proj"),
        );
        let k = emit_linear_with_weight(
            &mut graph,
            norm1_in,
            weights.k_proj,
            hidden,
            kv_dim,
            opts.weight_dtype,
            opts.act_dtype,
            Some(layer),
            &format!("{tag}.k_proj"),
        );
        let v = emit_linear_with_weight(
            &mut graph,
            norm1_in,
            weights.v_proj,
            hidden,
            kv_dim,
            opts.weight_dtype,
            opts.act_dtype,
            Some(layer),
            &format!("{tag}.v_proj"),
        );

        let q_rot =
            graph.add_activation(format!("{tag}.q_rot"), opts.act_dtype, Shape::tokens(q_dim));
        let k_rot = graph.add_activation(
            format!("{tag}.k_rot"),
            opts.act_dtype,
            Shape::tokens(kv_dim),
        );
        graph.add_node(
            OpKind::Rope {
                head_dim: cfg.head_dim,
                rope_theta: 1_000_000.0,
                partial_rotary_dim: None,
                mrope: false,
            },
            vec![q, k],
            vec![q_rot, k_rot],
            Some(layer),
            format!("{tag}.rope"),
        );

        let is_sliding = cfg.is_sliding(layer);
        let kv_len = if is_sliding {
            cfg.sliding_window_size.min(opts.kv_cache_len)
        } else {
            opts.kv_cache_len
        };
        let kv_cache = graph.add_kv_cache(
            format!("{tag}.kv_cache"),
            opts.kv_dtype,
            Shape::new(vec![
                Dim::Batch,
                Dim::Const(2),
                Dim::Const(cfg.num_key_value_heads),
                Dim::Const(kv_len),
                Dim::Const(cfg.head_dim),
            ]),
        );
        let attn_ctx = graph.add_activation(
            format!("{tag}.attn_ctx"),
            opts.act_dtype,
            Shape::tokens(q_dim),
        );
        graph.add_node(
            OpKind::Sdpa {
                num_q_heads: cfg.num_attention_heads,
                num_kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
                causal: true,
                sliding_window: is_sliding.then_some(cfg.sliding_window_size),
                kv_dtype: opts.kv_dtype,
            },
            vec![q_rot, k_rot, v, kv_cache],
            vec![attn_ctx],
            Some(layer),
            format!("{tag}.sdpa"),
        );

        let o_out = emit_linear_with_weight(
            &mut graph,
            attn_ctx,
            weights.o_proj,
            q_dim,
            hidden,
            opts.weight_dtype,
            opts.act_dtype,
            Some(layer),
            &format!("{tag}.o_proj"),
        );
        residual = emit_add(
            &mut graph,
            residual,
            o_out,
            hidden,
            opts.act_dtype,
            Some(layer),
            &format!("{tag}.attn_residual"),
        );

        let norm2 = emit_rmsnorm(
            &mut graph,
            residual,
            weights.post_ln,
            hidden,
            cfg.rms_norm_eps,
            false,
            opts.act_dtype,
            Some(layer),
            &format!("{tag}.post_attention_layernorm"),
        );
        let norm2_in = maybe_cast_quant(
            &mut graph,
            norm2,
            hidden,
            opts.expert_dtype,
            opts.quantize_activations,
            Some(layer),
            &format!("{tag}.moe_quant"),
        );

        let route_idx = graph.add_activation(
            format!("{tag}.moe.indices"),
            DType::U32,
            Shape::tokens(cfg.num_experts_per_tok),
        );
        let route_probs = graph.add_activation(
            format!("{tag}.moe.weights"),
            DType::F32,
            Shape::tokens(cfg.num_experts_per_tok),
        );
        graph.add_node(
            OpKind::MoeRoute {
                num_experts: cfg.n_routed_experts,
                top_k: cfg.num_experts_per_tok,
                norm_topk_prob: true,
            },
            vec![norm2, weights.router],
            vec![route_idx, route_probs],
            Some(layer),
            format!("{tag}.moe.route"),
        );

        let moe_out = graph.add_activation(
            format!("{tag}.moe.out"),
            opts.act_dtype,
            Shape::tokens(hidden),
        );
        graph.add_node(
            OpKind::MoeExpertFfn {
                num_experts: cfg.n_routed_experts,
                top_k: cfg.num_experts_per_tok,
                hidden_size: hidden,
                intermediate_size: cfg.intermediate_size,
                weight_dtype: opts.expert_dtype,
                target: ExecTarget::Auto,
            },
            vec![norm2_in, route_idx, route_probs, weights.experts],
            vec![moe_out],
            Some(layer),
            format!("{tag}.moe.experts"),
        );

        residual = emit_add(
            &mut graph,
            residual,
            moe_out,
            hidden,
            opts.act_dtype,
            Some(layer),
            &format!("{tag}.moe_residual"),
        );
    }

    emit_lm_head_and_output(
        &mut graph,
        residual,
        hidden,
        cfg.vocab_size,
        cfg.rms_norm_eps,
        false,
        None,
        opts,
    );

    graph.validate()?;
    Ok(graph)
}

#[expect(
    clippy::too_many_arguments,
    reason = "helper encapsulating standard RMSNorm node emission"
)]
fn emit_rmsnorm(
    g: &mut ModelGraph,
    x: TensorId,
    weight: TensorId,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    act_dtype: DType,
    layer: Option<usize>,
    label: &str,
) -> TensorId {
    let out = g.add_activation(format!("{label}.out"), act_dtype, Shape::tokens(hidden));
    g.add_node(
        OpKind::RmsNorm {
            eps,
            one_plus_weight,
        },
        vec![x, weight],
        vec![out],
        layer,
        label,
    );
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

#[expect(
    clippy::too_many_arguments,
    reason = "helper encapsulating linear weight declaration and node emission"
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
    emit_linear_with_weight(
        g,
        x,
        w,
        in_features,
        out_features,
        weight_dtype,
        act_dtype,
        layer,
        label,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "helper emitting a linear node bound to an existing weight tensor"
)]
fn emit_linear_with_weight(
    g: &mut ModelGraph,
    x: TensorId,
    w: TensorId,
    in_features: usize,
    out_features: usize,
    weight_dtype: DType,
    act_dtype: DType,
    layer: Option<usize>,
    label: &str,
) -> TensorId {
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

#[expect(
    clippy::too_many_arguments,
    reason = "helper encapsulating standard MoE router + routed expert FFN block"
)]
fn emit_moe_block(
    g: &mut ModelGraph,
    router_in: TensorId,
    expert_in: TensorId,
    hidden: usize,
    inter: usize,
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
    expert_dtype: DType,
    act_dtype: DType,
    layer: usize,
) -> TensorId {
    let router_w = g.add_weight(
        format!("layers.{layer}.mlp.gate.weight"),
        act_dtype,
        Shape::matrix(num_experts, hidden),
        Some(format!("model.layers.{layer}.mlp.gate.weight")),
    );
    let route_idx = g.add_activation(
        format!("layers.{layer}.mlp.route_indices"),
        DType::U32,
        Shape::tokens(top_k),
    );
    let route_probs = g.add_activation(
        format!("layers.{layer}.mlp.route_weights"),
        DType::F32,
        Shape::tokens(top_k),
    );
    g.add_node(
        OpKind::MoeRoute {
            num_experts,
            top_k,
            norm_topk_prob,
        },
        vec![router_in, router_w],
        vec![route_idx, route_probs],
        Some(layer),
        format!("layers.{layer}.mlp.route"),
    );

    let experts_w = g.add_weight(
        format!("layers.{layer}.mlp.experts.weight"),
        expert_dtype,
        Shape::new(vec![
            Dim::Const(num_experts),
            Dim::Const(3),
            Dim::Const(inter),
            Dim::Const(hidden),
        ]),
        Some(format!("model.layers.{layer}.mlp.experts.weight")),
    );
    let moe_out = g.add_activation(
        format!("layers.{layer}.mlp.moe_out"),
        act_dtype,
        Shape::tokens(hidden),
    );
    g.add_node(
        OpKind::MoeExpertFfn {
            num_experts,
            top_k,
            hidden_size: hidden,
            intermediate_size: inter,
            weight_dtype: expert_dtype,
            target: ExecTarget::Auto,
        },
        vec![expert_in, route_idx, route_probs, experts_w],
        vec![moe_out],
        Some(layer),
        format!("layers.{layer}.mlp.experts"),
    );
    moe_out
}

#[expect(
    clippy::too_many_arguments,
    reason = "helper emitting final RMSNorm, LM head, and optional Sample output"
)]
fn emit_lm_head_and_output(
    g: &mut ModelGraph,
    h: TensorId,
    hidden: usize,
    vocab_size: usize,
    rms_norm_eps: f32,
    one_plus_weight: bool,
    tied_embed_w: Option<TensorId>,
    opts: &GraphBuildOptions,
) {
    let final_ln_w = g.add_weight(
        "norm.weight",
        opts.act_dtype,
        Shape::vector(hidden),
        Some("model.norm.weight".to_owned()),
    );
    let h_norm = emit_rmsnorm(
        g,
        h,
        final_ln_w,
        hidden,
        rms_norm_eps,
        one_plus_weight,
        opts.act_dtype,
        None,
        "final_norm",
    );

    let (lm_w, lm_dtype) = match tied_embed_w {
        Some(w) => (w, g.tensor(w).dtype),
        None => (
            g.add_weight(
                "lm_head.weight",
                opts.lm_head_dtype,
                Shape::matrix(vocab_size, hidden),
                Some("lm_head.weight".to_owned()),
            ),
            opts.lm_head_dtype,
        ),
    };

    let logits = g.add_activation("logits", DType::F32, Shape::tokens(vocab_size));
    g.add_node(
        OpKind::LmHead {
            vocab_size,
            hidden_size: hidden,
            weight_dtype: lm_dtype,
        },
        vec![h_norm, lm_w],
        vec![logits],
        None,
        "lm_head",
    );

    if opts.include_sample {
        let next_tok = g.add_activation("next_token", DType::U32, Shape::new(vec![Dim::BatchSeq]));
        g.add_node(OpKind::Sample, vec![logits], vec![next_tok], None, "sample");
        g.mark_output(next_tok);
    } else {
        g.mark_output(logits);
    }
}
