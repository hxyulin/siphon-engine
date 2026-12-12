//! Declarative `siphon-graph` IR, backend-aware fusion passes, static activation arena
//! memory planner, architecture builders, and reference CPU interpreter.
//!
//! # Pipeline
//!
//! 1. **Lower** a [`crate::ModelConfig`] into a canonical SSA [`ModelGraph`] via
//!    [`build_model_graph`] (or [`build_transformer_graph`], [`build_qwen4_graph`],
//!    [`build_inkling2_graph`]).
//! 2. **Optimize** the graph for a target [`BackendCaps`] via [`optimize_graph`], fusing
//!    single-consumer chains and assigning offloaded MoE layers to [`ExecTarget::CpuSimd`].
//! 3. **Plan** static activation offsets and device/host weight splits for a concrete
//!    `(batch, seq_len)` via [`plan_memory`].
//! 4. **Execute** the planned graph on any [`GraphBackend`] (starting with
//!    [`ReferenceCpuBackend`] for pure-Rust `f32` parity testing).

pub mod exec;
pub mod ir;
pub mod lowering;
pub mod models;
pub mod planner;
pub mod stdlib;

pub use exec::{GraphBackend, GraphInputs, GraphOutputs, ReferenceCpuBackend, TensorData};
pub use ir::{
    BufferKind, DEFAULT_BUFFER_ALIGN, DType, Dim, ExecTarget, KvTransferDirection, ModelGraph,
    Node, NodeId, OpKind, Shape, TensorDesc, TensorId,
};
pub use lowering::{BackendCaps, BackendProfile, OptimizationReport, optimize_graph};
pub use models::{
    GraphBuildOptions, build_inkling2_graph, build_model_graph, build_qwen4_graph,
    build_transformer_graph,
};
pub use planner::{ActivationArena, BufferAllocation, MemoryPlan, align_up, plan_memory};
pub use stdlib::{
    BlockConfig, GdnBlockSpec, GqaBlockSpec, GraphBlock, GraphStdlib, LayerAttention,
    LayerBlockSpec, LayerFfn, MlpBlockSpec, MoeBlockSpec, QsaBlockSpec, build_hybrid_decoder_stack,
    embed_tokens, gdn_recurrent_block, geglu_mlp_block, gqa_attention_block, lm_head_and_sample,
    lm_head_block, moe_layer_block, qsa_sparse_attn_block, rms_norm_block, swiglu_mlp_block,
};

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use crate::{
        LoopConfig, ModelArch, ModelConfig, Qwen4Config, Qwen4LayerType, Qwen4RopeParameters,
        TextConfig, TokenIdOrList, TransformerConfig,
    };

    use super::*;

    fn llama3_8b_config() -> TransformerConfig {
        TransformerConfig {
            model_type: "llama".to_owned(),
            hidden_size: 4096,
            num_hidden_layers: 32,
            vocab_size: 128_256,
            num_attention_heads: 32,
            num_key_value_heads: Some(8),
            head_dim: Some(128),
            intermediate_size: Some(14_336),
            moe_intermediate_size: None,
            num_experts: None,
            num_experts_per_tok: None,
            max_position_embeddings: 131_072,
            rms_norm_eps: 1e-5,
            rope_theta: 500_000.0,
            tie_word_embeddings: false,
        }
    }

    fn qwen3_30b_a3b_config() -> TransformerConfig {
        TransformerConfig {
            model_type: "qwen3_moe".to_owned(),
            hidden_size: 2048,
            num_hidden_layers: 48,
            vocab_size: 151_936,
            num_attention_heads: 32,
            num_key_value_heads: Some(4),
            head_dim: Some(128),
            intermediate_size: Some(6144),
            moe_intermediate_size: Some(768),
            num_experts: Some(128),
            num_experts_per_tok: Some(8),
            max_position_embeddings: 40_960,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            tie_word_embeddings: false,
        }
    }

    fn gemma3_sample_config() -> TransformerConfig {
        TransformerConfig {
            model_type: "gemma3_text".to_owned(),
            hidden_size: 256,
            num_hidden_layers: 2,
            vocab_size: 1024,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(64),
            intermediate_size: Some(512),
            moe_intermediate_size: None,
            num_experts: None,
            num_experts_per_tok: None,
            max_position_embeddings: 8192,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            tie_word_embeddings: true,
        }
    }

    fn qwen4_35b_a3b_config() -> Qwen4Config {
        let mut layer_types = Vec::with_capacity(40);
        for i in 0..40 {
            if (i + 1) % 4 == 0 {
                layer_types.push(Qwen4LayerType::FullAttention);
            } else {
                layer_types.push(Qwen4LayerType::LinearAttention);
            }
        }
        Qwen4Config {
            hidden_size: 2048,
            num_hidden_layers: 40,
            vocab_size: 248_320,
            eos_token_id: TokenIdOrList::Single(248_044),
            bos_token_id: Some(248_044),
            layer_types,
            hc_count: 4,
            hc_lowrank: 256,
            rms_norm_eps: 1e-6,
            max_position_embeddings: 1_048_576,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
            indexer_compress_ratio: 4,
            indexer_budget: 2048,
            partial_rotary_factor: 0.25,
            rope_parameters: Qwen4RopeParameters::default(),
            linear_conv_kernel_dim: 4,
            linear_num_key_heads: 16,
            linear_key_head_dim: 128,
            linear_num_value_heads: 32,
            linear_value_head_dim: 128,
            output_gate_type: Some("sigmoid".to_owned()),
            num_experts: 256,
            num_experts_per_tok: 8,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            norm_topk_prob: true,
            ple_layer_ids: vec![2],
            ple_embed_dim: Some(2048),
            ple_conv_kernel_size: 4,
            ngram_size: 3,
            heads_per_ngram: 8,
            ngram_vocab_size_base: 10_000_000,
            split_ngram_parts: 128,
            make_ngram_vocab_size_divisible_by: 512,
            seed: 1234,
            mtp_num_hidden_layers: 1,
        }
    }

    fn inkling2_mini_config() -> TextConfig {
        TextConfig {
            hidden_size: 2048,
            num_hidden_layers: 24,
            vocab_size: 131_072,
            unpadded_vocab_size: 131_072,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 128,
            d_rel: 64,
            rel_extent: 256,
            log_scaling_n_floor: 256,
            log_scaling_alpha: 0.1,
            qk_l2_clip_threshold: 22.627,
            rel_l2_clip_threshold: 16.0,
            sconv_kernel_size: 4,
            n_layers_per_attn_res_block: 4,
            mlp_gate_softcap: 30.0,
            mlp_up_softcap: 30.0,
            route_scale: 1.0,
            rms_norm_eps: 1e-6,
            n_routed_experts: 128,
            num_experts_per_tok: 8,
            intermediate_size: 512,
            sliding_window_size: 2048,
            local_layer_ids: (0..24).filter(|l| l % 4 != 3).collect(),
            final_logit_softcapping: 30.0,
            loop_config: LoopConfig {
                core_start: 4,
                core_end: 20,
                num_passes: 2,
                gate_rank: 64,
            },
            model_max_length: 1_048_576,
        }
    }

    #[test]
    fn dtype_bytes_and_symbolic_shapes() {
        assert_eq!(DType::F32.bytes_for(1024), 4096);
        assert_eq!(DType::Bf16.bytes_for(1024), 2048);
        assert_eq!(DType::Fp8E4m3.bytes_for(1024), 1024);
        // MXFP8: 1024 values + 32 UE8M0 scales = 1056 bytes.
        assert_eq!(DType::Mxfp8.bytes_for(1024), 1056);
        // NVFP4: 512 packed bytes + 64 E4M3 scales = 576 bytes (4.5 bits/elem).
        assert_eq!(DType::Nvfp4.bytes_for(1024), 576);
        // INT4: 512 packed bytes + 32*2 FP16 scales = 576 bytes.
        assert_eq!(DType::Int4.bytes_for(1024), 576);

        let shape = Shape::new(vec![
            Dim::Batch,
            Dim::DivCeil(Box::new(Dim::SeqLen), 4),
            Dim::Mul(Box::new(Dim::Const(64)), 2),
        ]);
        assert_eq!(shape.resolve(2, 10), vec![2, 3, 128]);
        assert_eq!(shape.byte_size(DType::Bf16, 2, 10), 2 * 3 * 128 * 2);
    }

    #[test]
    fn ir_validation_catches_ssa_and_topological_errors() {
        // Use before definition.
        let mut bad_topo = ModelGraph::new("bad_topo");
        let x = bad_topo.add_input("x", DType::F32, Shape::tokens(4));
        let a = bad_topo.add_activation("a", DType::F32, Shape::tokens(4));
        let b = bad_topo.add_activation("b", DType::F32, Shape::tokens(4));
        bad_topo.add_node(OpKind::Add, vec![x, a], vec![b], None, "reads_future_a");
        bad_topo.add_node(OpKind::Gelu, vec![x], vec![a], None, "defines_a_late");
        bad_topo.mark_output(b);
        assert!(bad_topo.validate().is_err());

        // Duplicate SSA definition.
        let mut bad_ssa = ModelGraph::new("bad_ssa");
        let x = bad_ssa.add_input("x", DType::F32, Shape::tokens(4));
        let a = bad_ssa.add_activation("a", DType::F32, Shape::tokens(4));
        bad_ssa.add_node(OpKind::Gelu, vec![x], vec![a], None, "def1");
        bad_ssa.add_node(OpKind::Gelu, vec![x], vec![a], None, "def2");
        assert!(bad_ssa.validate().is_err());

        // Immutable weight overwrite.
        let mut bad_w = ModelGraph::new("bad_w");
        let x = bad_w.add_input("x", DType::F32, Shape::tokens(4));
        let w = bad_w.add_weight("w", DType::F32, Shape::tokens(4), None);
        bad_w.add_node(OpKind::Gelu, vec![x], vec![w], None, "clobbers_weight");
        assert!(bad_w.validate().is_err());
    }

    #[test]
    fn fusion_safety_respects_multi_use_and_outputs() {
        // Build `sum = Add(x, y); norm = RmsNorm(sum, w); extra = Gelu(sum)`.
        // Because `sum` has 2 consumers (`norm` and `extra`), Add -> RmsNorm MUST NOT fuse.
        let mut g = ModelGraph::new("multi_use");
        let x = g.add_input("x", DType::F32, Shape::tokens(8));
        let y = g.add_input("y", DType::F32, Shape::tokens(8));
        let w = g.add_weight("w", DType::F32, Shape::vector(8), None);
        let sum = g.add_activation("sum", DType::F32, Shape::tokens(8));
        let norm = g.add_activation("norm", DType::F32, Shape::tokens(8));
        let extra = g.add_activation("extra", DType::F32, Shape::tokens(8));
        g.add_node(OpKind::Add, vec![x, y], vec![sum], None, "add");
        g.add_node(
            OpKind::RmsNorm {
                eps: 1e-6,
                one_plus_weight: false,
            },
            vec![sum, w],
            vec![norm],
            None,
            "norm",
        );
        g.add_node(OpKind::Gelu, vec![sum], vec![extra], None, "extra");
        g.mark_output(norm);
        g.mark_output(extra);
        g.validate().unwrap();

        let rep = optimize_graph(&g, &BackendCaps::cuda_sm120());
        assert_eq!(rep.fused_count, 0, "multi-use tensor must not be fused");
        assert_eq!(rep.optimized_nodes, 3);
        rep.graph.validate().unwrap();

        // Single-use `sum`, but marked as graph output: MUST NOT fuse.
        let mut g_out = ModelGraph::new("output_protected");
        let x = g_out.add_input("x", DType::F32, Shape::tokens(8));
        let y = g_out.add_input("y", DType::F32, Shape::tokens(8));
        let w = g_out.add_weight("w", DType::F32, Shape::vector(8), None);
        let sum = g_out.add_activation("sum", DType::F32, Shape::tokens(8));
        let norm = g_out.add_activation("norm", DType::F32, Shape::tokens(8));
        g_out.add_node(OpKind::Add, vec![x, y], vec![sum], None, "add");
        g_out.add_node(
            OpKind::RmsNorm {
                eps: 1e-6,
                one_plus_weight: false,
            },
            vec![sum, w],
            vec![norm],
            None,
            "norm",
        );
        g_out.mark_output(sum);
        g_out.mark_output(norm);
        let rep_out = optimize_graph(&g_out, &BackendCaps::cuda_sm120());
        assert_eq!(rep_out.fused_count, 0, "graph output must not be fused");

        // Single-use `sum` not in outputs: MUST fuse into FusedAddRmsNorm.
        let mut g_single = ModelGraph::new("single_use");
        let x = g_single.add_input("x", DType::F32, Shape::tokens(8));
        let y = g_single.add_input("y", DType::F32, Shape::tokens(8));
        let w = g_single.add_weight("w", DType::F32, Shape::vector(8), None);
        let sum = g_single.add_activation("sum", DType::F32, Shape::tokens(8));
        let norm = g_single.add_activation("norm", DType::F32, Shape::tokens(8));
        g_single.add_node(OpKind::Add, vec![x, y], vec![sum], None, "add");
        g_single.add_node(
            OpKind::RmsNorm {
                eps: 1e-6,
                one_plus_weight: false,
            },
            vec![sum, w],
            vec![norm],
            None,
            "norm",
        );
        g_single.mark_output(norm);
        let rep_single = optimize_graph(&g_single, &BackendCaps::cuda_sm120());
        assert_eq!(rep_single.fused_count, 1);
        assert_eq!(rep_single.optimized_nodes, 1);
        assert_eq!(rep_single.graph.fused_node_count(), 1);
        rep_single.graph.validate().unwrap();
    }

    #[test]
    fn backend_caps_gate_rmsnorm_quant_and_moe_offload() {
        let cfg = qwen3_30b_a3b_config();
        let opts = GraphBuildOptions {
            weight_dtype: DType::Mxfp8,
            expert_dtype: DType::Nvfp4,
            quantize_activations: true,
            ..GraphBuildOptions::default()
        };
        let graph = build_transformer_graph(&cfg, &opts).unwrap();

        let sm120 = optimize_graph(&graph, &BackendCaps::cuda_sm120());
        let metal = optimize_graph(&graph, &BackendCaps::metal());
        assert!(
            sm120.graph.op_counts().contains_key("FusedRmsNormQuant"),
            "sm120 should fuse RmsNorm -> CastQuant"
        );
        assert!(
            !metal.graph.op_counts().contains_key("FusedRmsNormQuant"),
            "metal must not emit FusedRmsNormQuant"
        );

        let offload_caps = BackendCaps::cuda_sm120().with_offload_experts(12);
        let offloaded = optimize_graph(&graph, &offload_caps);
        assert_eq!(offloaded.offloaded_moe_layers, 12);
        let plan = plan_memory(&offloaded.graph, 1, 1, DEFAULT_BUFFER_ALIGN).unwrap();
        assert!(plan.cpu_offload_weight_bytes > 0);
        assert!(plan.device_weight_bytes < plan.weight_bytes);
        assert_eq!(
            plan.device_weight_bytes + plan.cpu_offload_weight_bytes,
            plan.weight_bytes
        );
    }

    #[test]
    fn arena_verify_no_overlap_detects_buggy_plan() {
        let bad = ActivationArena {
            arena_bytes: 1024,
            naive_bytes: 1024,
            reuse_ratio: 1.0,
            align: 256,
            allocations: vec![
                BufferAllocation {
                    tensor_id: TensorId(0),
                    name: "a".to_owned(),
                    offset: 0,
                    byte_size: 512,
                    aligned_size: 512,
                    align: 256,
                    def_step: 0,
                    last_use_step: 2,
                },
                BufferAllocation {
                    tensor_id: TensorId(1),
                    name: "b".to_owned(),
                    offset: 256,
                    byte_size: 512,
                    aligned_size: 512,
                    align: 256,
                    def_step: 1,
                    last_use_step: 3,
                },
            ],
        };
        assert!(bad.verify_no_overlap().is_err());
    }

    #[test]
    fn all_model_builders_lower_optimize_and_plan_cleanly() {
        // 1. Llama 3 8B dense
        let llama_cfg = ModelConfig::Transformer(ModelArch::Llama, Box::new(llama3_8b_config()));
        let llama_graph =
            build_model_graph(&llama_cfg, &GraphBuildOptions::for_model(&llama_cfg)).unwrap();
        let llama_opt = optimize_graph(&llama_graph, &BackendCaps::cuda_sm120());
        let llama_plan = plan_memory(&llama_opt.graph, 1, 1, DEFAULT_BUFFER_ALIGN).unwrap();
        assert!(llama_opt.fused_count > 60);
        assert!(llama_plan.reuse_ratio > 5.0);
        assert!(llama_plan.fits_vram_gib(24.0));

        // 2. Qwen 3 30B-A3B MoE
        let qwen3_cfg =
            ModelConfig::Transformer(ModelArch::Qwen3Moe, Box::new(qwen3_30b_a3b_config()));
        let qwen3_graph =
            build_model_graph(&qwen3_cfg, &GraphBuildOptions::for_model(&qwen3_cfg)).unwrap();
        let qwen3_opt = optimize_graph(&qwen3_graph, &BackendCaps::cuda_sm120());
        let qwen3_plan = plan_memory(&qwen3_opt.graph, 1, 1, DEFAULT_BUFFER_ALIGN).unwrap();
        assert!(qwen3_opt.fused_count >= 48);
        assert!(qwen3_plan.reuse_ratio > 3.0);

        // 3. Gemma 3 (GeGLU + tied embeddings + 1+weight RMSNorm)
        let gemma_cfg =
            ModelConfig::Transformer(ModelArch::Gemma, Box::new(gemma3_sample_config()));
        let gemma_graph =
            build_model_graph(&gemma_cfg, &GraphBuildOptions::for_model(&gemma_cfg)).unwrap();
        assert!(gemma_graph.op_counts().contains_key("Gelu"));
        assert!(gemma_graph.op_counts().contains_key("Mul"));

        // 4. Qwen 4 35B-A3B (40L hybrid GDN + QSA + 4x HC + PLE + 256-expert MoE + shared)
        let qwen4_cfg = ModelConfig::Qwen4Moe(Box::new(qwen4_35b_a3b_config()));
        let qwen4_graph =
            build_model_graph(&qwen4_cfg, &GraphBuildOptions::for_model(&qwen4_cfg)).unwrap();
        let qwen4_counts = qwen4_graph.op_counts();
        assert_eq!(qwen4_counts.get("GdnRecurrent"), Some(&30));
        assert_eq!(qwen4_counts.get("Qsa"), Some(&10));
        assert_eq!(qwen4_counts.get("PleGate"), Some(&1));
        assert_eq!(qwen4_counts.get("MoeExpertFfn"), Some(&40));
        let qwen4_opt = optimize_graph(&qwen4_graph, &BackendCaps::cuda_sm120());
        let qwen4_plan = plan_memory(&qwen4_opt.graph, 1, 1, DEFAULT_BUFFER_ALIGN).unwrap();
        assert!(qwen4_opt.fused_count >= 80);
        assert!(qwen4_plan.reuse_ratio > 3.0);
        assert!(qwen4_plan.state_bytes > 0);
        // Fits on 32 GB GPU with NVFP4 experts.
        assert!(qwen4_plan.fits_vram_gib(32.0));

        // 5. Inkling 2 Mini (looped 24 physical layers -> 40 visits with shared physical weights)
        let ink_cfg = ModelConfig::Inkling2(Box::new(inkling2_mini_config()));
        let ink_graph =
            build_model_graph(&ink_cfg, &GraphBuildOptions::for_model(&ink_cfg)).unwrap();
        let ink_counts = ink_graph.op_counts();
        assert_eq!(ink_counts.get("Sdpa"), Some(&40));
        assert_eq!(ink_counts.get("Conv1d"), Some(&40));
        assert_eq!(ink_counts.get("MoeExpertFfn"), Some(&40));
        // Physical weights are shared across the 2 passes of layers 4..20, so only 24 expert
        // weight tensors exist despite 40 visits.
        let expert_weight_tensors = ink_graph
            .tensors
            .iter()
            .filter(|t| t.name.ends_with(".mlp.experts.weight"))
            .count();
        assert_eq!(expert_weight_tensors, 24);
        let ink_opt = optimize_graph(&ink_graph, &BackendCaps::cuda_sm120());
        let ink_plan = plan_memory(&ink_opt.graph, 1, 1, DEFAULT_BUFFER_ALIGN).unwrap();
        assert!(ink_opt.graph.op_counts().contains_key("FusedRmsNormQuant"));
        assert!(ink_plan.reuse_ratio > 3.0);

        // JSON serialization smoke test.
        let json = llama_opt.graph.to_json_pretty().unwrap();
        let parsed: ModelGraph = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.nodes.len(), llama_opt.graph.nodes.len());
    }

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
    fn reference_cpu_unfused_vs_fused_dense_transformer_parity() {
        let tiny = TransformerConfig {
            model_type: "llama".to_owned(),
            hidden_size: 16,
            num_hidden_layers: 2,
            vocab_size: 32,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(4),
            intermediate_size: Some(24),
            moe_intermediate_size: None,
            num_experts: None,
            num_experts_per_tok: None,
            max_position_embeddings: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            tie_word_embeddings: false,
        };

        let opts = GraphBuildOptions::f32_reference();
        let unfused = build_transformer_graph(&tiny, &opts).unwrap();
        let opt_report = optimize_graph(&unfused, &BackendCaps::cuda_sm120());
        let fused = &opt_report.graph;

        // Verify meaningful fusions actually occurred (GateUpSilu, LinearAdd, AddRmsNorm).
        assert!(
            opt_report.fused_count >= 5,
            "expected >= 5 fusions, got {}",
            opt_report.fused_count
        );
        assert!(fused.op_counts().contains_key("FusedGateUpSilu"));
        assert!(fused.op_counts().contains_key("FusedLinearAdd"));
        assert!(fused.op_counts().contains_key("FusedAddRmsNorm"));

        let batch = 2;
        let seq_len = 3;
        let unfused_plan = plan_memory(&unfused, batch, seq_len, DEFAULT_BUFFER_ALIGN).unwrap();
        let fused_plan = plan_memory(fused, batch, seq_len, DEFAULT_BUFFER_ALIGN).unwrap();
        let weights = deterministic_weights(&unfused);

        let token_payload = vec![1u32, 5, 12, 3, 19, 7];

        let mut unfused_inputs = GraphInputs {
            batch,
            seq_len,
            tensors: HashMap::new(),
            weights: weights.clone(),
        };
        unfused_inputs
            .tensors
            .insert(unfused.inputs[0], TensorData::U32(token_payload.clone()));

        let mut fused_inputs = GraphInputs {
            batch,
            seq_len,
            tensors: HashMap::new(),
            weights,
        };
        fused_inputs
            .tensors
            .insert(fused.inputs[0], TensorData::U32(token_payload));

        let mut backend = ReferenceCpuBackend::new();
        let out_unfused = backend
            .execute(&unfused, &unfused_plan, &unfused_inputs)
            .unwrap();
        let out_fused = backend.execute(fused, &fused_plan, &fused_inputs).unwrap();

        let logits_a = out_unfused.tensors[&unfused.outputs[0]].as_f32().unwrap();
        let logits_b = out_fused.tensors[&fused.outputs[0]].as_f32().unwrap();
        assert_eq!(logits_a.len(), batch * seq_len * tiny.vocab_size);
        assert_eq!(logits_a.len(), logits_b.len());

        let max_diff = logits_a
            .iter()
            .zip(logits_b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "unfused vs fused logits diverged: max_diff={max_diff}"
        );
    }

    #[test]
    fn reference_cpu_unfused_vs_fused_moe_transformer_parity() {
        let tiny_moe = TransformerConfig {
            model_type: "qwen3_moe".to_owned(),
            hidden_size: 16,
            num_hidden_layers: 2,
            vocab_size: 24,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(4),
            intermediate_size: None,
            moe_intermediate_size: Some(12),
            num_experts: Some(4),
            num_experts_per_tok: Some(2),
            max_position_embeddings: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            tie_word_embeddings: false,
        };

        let opts = GraphBuildOptions::f32_reference();
        let unfused = build_transformer_graph(&tiny_moe, &opts).unwrap();
        let opt_report =
            optimize_graph(&unfused, &BackendCaps::cuda_sm120().with_offload_experts(1));
        let fused = &opt_report.graph;
        assert!(opt_report.fused_count >= 2);
        assert_eq!(opt_report.offloaded_moe_layers, 1);

        let batch = 1;
        let seq_len = 4;
        let unfused_plan = plan_memory(&unfused, batch, seq_len, DEFAULT_BUFFER_ALIGN).unwrap();
        let fused_plan = plan_memory(fused, batch, seq_len, DEFAULT_BUFFER_ALIGN).unwrap();
        let weights = deterministic_weights(&unfused);

        let tokens = vec![2u32, 9, 14, 0];
        let mut in_a = GraphInputs {
            batch,
            seq_len,
            tensors: HashMap::new(),
            weights: weights.clone(),
        };
        in_a.tensors
            .insert(unfused.inputs[0], TensorData::U32(tokens.clone()));

        let mut in_b = GraphInputs {
            batch,
            seq_len,
            tensors: HashMap::new(),
            weights,
        };
        in_b.tensors
            .insert(fused.inputs[0], TensorData::U32(tokens));

        let mut backend = ReferenceCpuBackend::new();
        let out_a = backend.execute(&unfused, &unfused_plan, &in_a).unwrap();
        let out_b = backend.execute(fused, &fused_plan, &in_b).unwrap();

        let logits_a = out_a.tensors[&unfused.outputs[0]].as_f32().unwrap();
        let logits_b = out_b.tensors[&fused.outputs[0]].as_f32().unwrap();
        let max_diff = logits_a
            .iter()
            .zip(logits_b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "MoE unfused vs fused logits diverged: max_diff={max_diff}"
        );
    }

    #[test]
    fn reference_cpu_fused_rmsnorm_quant_and_sample_parity() {
        let mut g = ModelGraph::new("rmsnorm_quant_sample");
        let x = g.add_input("x", DType::F32, Shape::tokens(8));
        let norm_weight = g.add_weight("ln.weight", DType::F32, Shape::vector(8), None);
        let head_weight = g.add_weight("lm.weight", DType::F32, Shape::matrix(12, 8), None);

        let normed = g.add_activation("normed", DType::F32, Shape::tokens(8));
        g.add_node(
            OpKind::RmsNorm {
                eps: 1e-6,
                one_plus_weight: true,
            },
            vec![x, norm_weight],
            vec![normed],
            Some(0),
            "rmsnorm",
        );
        let q_act = g.add_activation("quant", DType::F32, Shape::tokens(8));
        g.add_node(
            OpKind::CastQuant {
                dst_dtype: DType::Mxfp8,
            },
            vec![normed],
            vec![q_act],
            Some(0),
            "cast_quant",
        );
        let logits = g.add_activation("logits", DType::F32, Shape::tokens(12));
        g.add_node(
            OpKind::LmHead {
                vocab_size: 12,
                hidden_size: 8,
                weight_dtype: DType::F32,
            },
            vec![q_act, head_weight],
            vec![logits],
            None,
            "lm_head",
        );
        let tok = g.add_activation("tok", DType::U32, Shape::new(vec![Dim::BatchSeq]));
        g.add_node(OpKind::Sample, vec![logits], vec![tok], None, "sample");
        g.mark_output(logits);
        g.mark_output(tok);

        let opt = optimize_graph(&g, &BackendCaps::cuda_sm120());
        assert_eq!(opt.fused_count, 1);
        assert!(opt.graph.op_counts().contains_key("FusedRmsNormQuant"));

        let weights = deterministic_weights(&g);
        let x_data = vec![0.1_f32, -0.3, 0.7, 0.2, -0.5, 0.4, 0.9, -0.1];
        let plan_a = plan_memory(&g, 1, 1, DEFAULT_BUFFER_ALIGN).unwrap();
        let plan_b = plan_memory(&opt.graph, 1, 1, DEFAULT_BUFFER_ALIGN).unwrap();

        let mut in_a = GraphInputs {
            batch: 1,
            seq_len: 1,
            tensors: HashMap::new(),
            weights: weights.clone(),
        };
        in_a.tensors
            .insert(g.inputs[0], TensorData::F32(x_data.clone()));

        let mut in_b = GraphInputs {
            batch: 1,
            seq_len: 1,
            tensors: HashMap::new(),
            weights,
        };
        in_b.tensors
            .insert(opt.graph.inputs[0], TensorData::F32(x_data));

        let mut backend = ReferenceCpuBackend::new();
        let out_a = backend.execute(&g, &plan_a, &in_a).unwrap();
        let out_b = backend.execute(&opt.graph, &plan_b, &in_b).unwrap();

        let la = out_a.tensors[&g.outputs[0]].as_f32().unwrap();
        let lb = out_b.tensors[&opt.graph.outputs[0]].as_f32().unwrap();
        let max_diff = la
            .iter()
            .zip(lb)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-6);
        assert_eq!(
            out_a.tensors[&g.outputs[1]].as_u32().unwrap(),
            out_b.tensors[&opt.graph.outputs[1]].as_u32().unwrap()
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Builds a custom 3-layer hybrid architecture, optimizes, plans, and runs ReferenceCpuBackend parity."
    )]
    fn graph_stdlib_composes_custom_hybrid_architecture_and_passes_fused_cpu_parity() {
        // Brand-new hybrid architecture built in < 35 LOC using GraphStdlib:
        // - Layer 0: sliding-window GQA (qk_norm=true, window=2) + dense SwiGLU prelude
        // - Layer 1: global GQA (qk_norm=true) + GeGLU MLP
        // - Layer 2: global GQA + 4-expert top-2 MoE with dense SwiGLU shared expert
        let (vocab, hidden) = (32, 16);
        let layers: Vec<LayerBlockSpec> = (0..3)
            .map(|l| LayerBlockSpec {
                layer: l,
                attention: LayerAttention::Gqa(GqaBlockSpec {
                    hidden,
                    num_q_heads: 4,
                    num_kv_heads: 2,
                    head_dim: 4,
                    qk_norm: true,
                    rope_theta: 10_000.0,
                    sliding_window: (l == 0).then_some(2),
                    weight_dtype: DType::F32,
                    kv_dtype: DType::F32,
                    prefix: format!("model.layers.{l}.self_attn"),
                    layer: Some(l),
                }),
                ffn: match l {
                    0 => LayerFfn::SwiGlu(MlpBlockSpec {
                        hidden,
                        intermediate: 24,
                        weight_dtype: DType::F32,
                        prefix: format!("model.layers.{l}.mlp"),
                        layer: Some(l),
                    }),
                    1 => LayerFfn::GeGlu(MlpBlockSpec {
                        hidden,
                        intermediate: 24,
                        weight_dtype: DType::F32,
                        prefix: format!("model.layers.{l}.mlp"),
                        layer: Some(l),
                    }),
                    _ => LayerFfn::Moe(MoeBlockSpec {
                        hidden,
                        intermediate: 12,
                        num_experts: 4,
                        top_k: 2,
                        shared_intermediate: Some(12),
                        weight_dtype: DType::F32,
                        target: ExecTarget::Auto,
                        prefix: format!("model.layers.{l}.mlp"),
                        layer: Some(l),
                    }),
                },
                rms_norm_eps: None,
                one_plus_weight: None,
            })
            .collect();

        let mut cfg = BlockConfig::f32_reference(vocab, hidden);
        cfg.tie_word_embeddings = true;
        cfg.include_sample = true;
        let mut unfused = ModelGraph::new("hybrid_deepseek_gemma_demo");
        build_hybrid_decoder_stack(&mut unfused, &layers, &cfg).expect("build hybrid stack");

        let opt = optimize_graph(&unfused, &BackendCaps::cuda_sm120());
        assert!(
            opt.fused_count >= 5,
            "expected >= 5 fusions across hybrid stack, got {}",
            opt.fused_count
        );
        let fused = &opt.graph;
        assert!(fused.op_counts().contains_key("FusedGateUpSilu"));
        assert!(fused.op_counts().contains_key("FusedAddRmsNorm"));
        assert!(fused.op_counts().contains_key("FusedLinearAdd"));

        let (batch, seq_len) = (2, 4);
        let plan_a = plan_memory(&unfused, batch, seq_len, DEFAULT_BUFFER_ALIGN).unwrap();
        let plan_b = plan_memory(fused, batch, seq_len, DEFAULT_BUFFER_ALIGN).unwrap();
        assert!(plan_b.reuse_ratio > 2.0);

        let weights = deterministic_weights(&unfused);
        let tokens = vec![1u32, 4, 9, 15, 2, 7, 11, 20];
        let mut in_a = GraphInputs {
            batch,
            seq_len,
            tensors: HashMap::new(),
            weights: weights.clone(),
        };
        in_a.tensors
            .insert(unfused.inputs[0], TensorData::U32(tokens.clone()));
        let mut in_b = GraphInputs {
            batch,
            seq_len,
            tensors: HashMap::new(),
            weights,
        };
        in_b.tensors
            .insert(fused.inputs[0], TensorData::U32(tokens));

        let mut backend = ReferenceCpuBackend::new();
        let out_a = backend.execute(&unfused, &plan_a, &in_a).unwrap();
        let out_b = backend.execute(fused, &plan_b, &in_b).unwrap();

        let la = out_a.tensors[&unfused.outputs[0]].as_f32().unwrap();
        let lb = out_b.tensors[&fused.outputs[0]].as_f32().unwrap();
        let max_diff = la
            .iter()
            .zip(lb)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "hybrid stdlib unfused vs fused diverged: max_diff={max_diff}"
        );
        assert_eq!(
            out_a.tensors[&unfused.outputs[1]].as_u32().unwrap(),
            out_b.tensors[&fused.outputs[1]].as_u32().unwrap()
        );
    }

    #[test]
    fn graph_stdlib_gdn_and_qsa_blocks_build_and_plan_cleanly() {
        let mut g = ModelGraph::new("hybrid_gdn_qsa_demo");
        let layers = vec![
            LayerBlockSpec {
                layer: 0,
                attention: LayerAttention::Gdn(GdnBlockSpec {
                    hidden: 64,
                    num_key_heads: 4,
                    num_value_heads: 8,
                    key_head_dim: 16,
                    value_head_dim: 16,
                    conv_kernel_size: 4,
                    weight_dtype: DType::Bf16,
                    state_dtype: DType::F16,
                    prefix: "model.layers.0.linear_attn".to_owned(),
                    layer: Some(0),
                }),
                ffn: LayerFfn::SwiGlu(MlpBlockSpec {
                    hidden: 64,
                    intermediate: 128,
                    weight_dtype: DType::Bf16,
                    prefix: "model.layers.0.mlp".to_owned(),
                    layer: Some(0),
                }),
                rms_norm_eps: None,
                one_plus_weight: Some(true),
            },
            LayerBlockSpec {
                layer: 1,
                attention: LayerAttention::Qsa(QsaBlockSpec {
                    hidden: 64,
                    num_q_heads: 4,
                    num_kv_heads: 2,
                    head_dim: 16,
                    topk: 64,
                    compress_ratio: 4,
                    rope_theta: 1_000_000.0,
                    partial_rotary_dim: Some(8),
                    weight_dtype: DType::Bf16,
                    kv_dtype: DType::Fp8E4m3,
                    prefix: "model.layers.1.self_attn".to_owned(),
                    layer: Some(1),
                }),
                ffn: LayerFfn::Moe(MoeBlockSpec {
                    hidden: 64,
                    intermediate: 32,
                    num_experts: 8,
                    top_k: 2,
                    shared_intermediate: Some(32),
                    weight_dtype: DType::Nvfp4,
                    target: ExecTarget::Auto,
                    prefix: "model.layers.1.mlp".to_owned(),
                    layer: Some(1),
                }),
                rms_norm_eps: None,
                one_plus_weight: Some(true),
            },
        ];
        let cfg = BlockConfig::new(256, 64);
        build_hybrid_decoder_stack(&mut g, &layers, &cfg).expect("build GDN+QSA hybrid");
        assert_eq!(g.op_counts().get("GdnRecurrent"), Some(&1));
        assert_eq!(g.op_counts().get("Qsa"), Some(&1));
        assert_eq!(g.op_counts().get("MoeExpertFfn"), Some(&1));

        let opt = optimize_graph(&g, &BackendCaps::cuda_sm120());
        let plan = plan_memory(&opt.graph, 1, 1, DEFAULT_BUFFER_ALIGN).unwrap();
        assert!(plan.state_bytes > 0);
        assert!(plan.kv_cache_bytes > 0);
        assert!(plan.reuse_ratio > 1.5);
    }
}
