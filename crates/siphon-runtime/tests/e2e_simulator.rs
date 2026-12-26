//! Tier 2 Siphon Mini-Model Simulator (`< 10s`, zero multi-GB checkpoints).
//!
//! Writes tiny, real HuggingFace-format on-disk checkpoints (`config.json` + `model.safetensors`)
//! into temporary directories and exercises Siphon's production loading & execution pipeline
//! (`DecoderArchSpec` + `ShardIndex` + `GenericDecoderEngine`) across:
//! 1. Dense GQA + QK-Norm (`Qwen 3` style, BF16)
//! 2. SWA + Global hybrid + logit softcap (`Gemma 3` style, BF16)
//! 3. NVFP4 SWA + Global hybrid (`Muse Glimmer` style) + `DFlash-2` speculative drafter parity
//! 4. Mamba-2 SSM + ReLU² MoE (`Nemotron-H` style, BF16)
//!
//! For each architecture family, verifies:
//! - Multi-backend numerical parity against the `RustCpuRuntime` oracle (finite logits, bounded
//!   max-abs error, matching greedy tokens) across CPU and available native GPUs (Metal / CUDA /
//!   ROCm / Vulkan)
//! - Prefix-cache save/restore parity PLUS a negative control proving mutated prefixes never
//!   produce false hits and loudly diverge in logit space
//! - Multi-slot continuous batching isolation (interleaved slots match solo decode with zero
//!   cross-slot KV / SWA / Mamba-2 state bleed)
//! - Rollback / rewind state integrity (advancing N speculative steps and rolling back K steps
//!   reproduces the exact logits and continuation of never advancing those K steps)

mod common;

use std::{collections::BTreeMap, fs, path::Path};

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use siphon::{
    BatchModel as _, DecoderArchSpec, Dfly2Spec, MixerSpec, ModelConfig, MuseGlimmerDflashConfig,
    ResidualSpec, SamplingParams, SpeculatorSpec,
};
use siphon_runtime::{
    decoder_engine::{
        DecoderBackend, DecoderLoadOptions, Dfly2DraftOutput, GenericCpuDecoderModel,
        GenericDecoderEngine, HostCacheConfig,
    },
    dflash2_generic::{Dflash2Stats, verify_dflash2_greedy, verify_dflash2_stochastic},
    host_sampling::argmax_f32,
    linear_weights::LinearQuantFormat,
    weight_loader::ShardIndex,
};

/// Deterministic SplitMix64 PRNG for reproducible synthetic checkpoints.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
        (u * 2.0 - 1.0) * scale
    }
}

fn bf16_vec(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn rand_bf16_matrix(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    let vals: Vec<f32> = (0..rows * cols).map(|_| rng.next_f32(scale)).collect();
    bf16_vec(&vals)
}

fn rand_norm_bf16(rng: &mut Rng, len: usize, base: f32, jitter: f32) -> Vec<u8> {
    let vals: Vec<f32> = (0..len).map(|_| base + rng.next_f32(jitter)).collect();
    bf16_vec(&vals)
}

fn rand_nvfp4_matrix(
    rng: &mut Rng,
    out_dim: usize,
    in_dim: usize,
    gs2: f32,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    const SCALES: [u8; 8] = [0x28, 0x2C, 0x30, 0x34, 0x38, 0x3C, 0x40, 0x36];
    assert!(in_dim.is_multiple_of(16));
    let mut w_u8 = vec![0u8; out_dim * (in_dim / 2)];
    let mut sc_u8 = vec![0u8; out_dim * (in_dim / 16)];
    for b in &mut w_u8 {
        let n0 = (rng.next_u64() & 0x0F) as u8;
        let n1 = (rng.next_u64() & 0x0F) as u8;
        *b = n0 | (n1 << 4);
    }
    for s in &mut sc_u8 {
        *s = SCALES[(rng.next_u64() as usize) % SCALES.len()];
    }
    (w_u8, sc_u8, gs2.to_le_bytes().to_vec())
}

fn push_nvfp4(
    tensors: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
    rng: &mut Rng,
    base: impl Into<String>,
    out_dim: usize,
    in_dim: usize,
    gs2: f32,
) {
    let base = base.into();
    let (w, sc, s2) = rand_nvfp4_matrix(rng, out_dim, in_dim, gs2);
    tensors.push((
        format!("{base}.weight"),
        Dtype::U8,
        vec![out_dim, in_dim / 2],
        w,
    ));
    tensors.push((
        format!("{base}.weight_scale"),
        Dtype::F8_E4M3,
        vec![out_dim, in_dim / 16],
        sc,
    ));
    tensors.push((format!("{base}.weight_scale_2"), Dtype::F32, vec![1], s2));
}

fn write_safetensors(dir: &Path, tensors: &[(String, Dtype, Vec<usize>, Vec<u8>)]) {
    let mut map: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
    for (name, dtype, shape, data) in tensors {
        map.insert(
            name.clone(),
            TensorView::new(*dtype, shape.clone(), data).expect("valid tensor view"),
        );
    }
    let bytes = safetensors::serialize(&map, None).expect("serialize safetensors");
    fs::write(dir.join("model.safetensors"), bytes).expect("write model.safetensors");
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "logit length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

const fn greedy() -> SamplingParams {
    SamplingParams::GREEDY
}

/// Writes a 2-layer Qwen 3 dense GQA + QK-Norm BF16 checkpoint (`dim=128`, `vocab=128`).
#[expect(
    clippy::too_many_lines,
    reason = "constructs complete 2-layer Qwen 3 BF16 safetensors fixture"
)]
/// `model_type` is `qwen3`, or `llama` for the same model without QK-norm.
fn write_qwen3_sim_ckpt(dir: &Path, model_type: &str, head_dim: usize) {
    let h = 128usize;
    let inter = 256usize;
    let n_q = 4usize;
    let n_kv = 2usize;
    let q_w = n_q * head_dim;
    let kv_w = n_kv * head_dim;
    let vocab = 128usize;
    let n_layers = 2usize;

    let cfg = format!(
        r#"{{
            "model_type": "{model_type}",
            "hidden_size": {h},
            "intermediate_size": {inter},
            "num_hidden_layers": {n_layers},
            "num_attention_heads": {n_q},
            "num_key_value_heads": {n_kv},
            "head_dim": {head_dim},
            "vocab_size": {vocab},
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": false
        }}"#
    );
    fs::write(dir.join("config.json"), cfg).expect("write qwen3 config");

    let mut rng = Rng(0x1111_2222_3333_4444);
    let mut tensors = Vec::new();
    let mut push = |name: String, shape: Vec<usize>, data: Vec<u8>| {
        tensors.push((name, Dtype::BF16, shape, data));
    };

    push(
        "model.embed_tokens.weight".to_owned(),
        vec![vocab, h],
        rand_bf16_matrix(&mut rng, vocab, h, 0.5),
    );
    let s_h = 0.35 / (h as f32).sqrt();
    let s_q = 0.35 / (q_w as f32).sqrt();
    let s_i = 0.35 / (inter as f32).sqrt();
    for l in 0..n_layers {
        let p = format!("model.layers.{l}.");
        push(
            format!("{p}input_layernorm.weight"),
            vec![h],
            rand_norm_bf16(&mut rng, h, 1.0, 0.15),
        );
        push(
            format!("{p}post_attention_layernorm.weight"),
            vec![h],
            rand_norm_bf16(&mut rng, h, 1.0, 0.15),
        );
        if model_type == "qwen3" {
            push(
                format!("{p}self_attn.q_norm.weight"),
                vec![head_dim],
                rand_norm_bf16(&mut rng, head_dim, 1.0, 0.15),
            );
            push(
                format!("{p}self_attn.k_norm.weight"),
                vec![head_dim],
                rand_norm_bf16(&mut rng, head_dim, 1.0, 0.15),
            );
        }
        push(
            format!("{p}self_attn.q_proj.weight"),
            vec![q_w, h],
            rand_bf16_matrix(&mut rng, q_w, h, s_h),
        );
        push(
            format!("{p}self_attn.k_proj.weight"),
            vec![kv_w, h],
            rand_bf16_matrix(&mut rng, kv_w, h, s_h),
        );
        push(
            format!("{p}self_attn.v_proj.weight"),
            vec![kv_w, h],
            rand_bf16_matrix(&mut rng, kv_w, h, s_h),
        );
        push(
            format!("{p}self_attn.o_proj.weight"),
            vec![h, q_w],
            rand_bf16_matrix(&mut rng, h, q_w, s_q),
        );
        push(
            format!("{p}mlp.gate_proj.weight"),
            vec![inter, h],
            rand_bf16_matrix(&mut rng, inter, h, s_h),
        );
        push(
            format!("{p}mlp.up_proj.weight"),
            vec![inter, h],
            rand_bf16_matrix(&mut rng, inter, h, s_h),
        );
        push(
            format!("{p}mlp.down_proj.weight"),
            vec![h, inter],
            rand_bf16_matrix(&mut rng, h, inter, s_i),
        );
    }
    push(
        "model.norm.weight".to_owned(),
        vec![h],
        rand_norm_bf16(&mut rng, h, 1.0, 0.1),
    );
    push(
        "lm_head.weight".to_owned(),
        vec![vocab, h],
        rand_bf16_matrix(&mut rng, vocab, h, 0.9 / (h as f32).sqrt()),
    );
    write_safetensors(dir, &tensors);
}

/// Writes a 2-layer Gemma 3 SWA + Global hybrid + logit softcap BF16 checkpoint (`dim=128`, `vocab=128`).
#[expect(
    clippy::too_many_lines,
    reason = "constructs complete 2-layer Gemma 3 SWA+Global BF16 safetensors fixture"
)]
fn write_gemma3_sim_ckpt(dir: &Path) {
    let h = 128usize;
    let inter = 256usize;
    let n_q = 4usize;
    let n_kv = 2usize;
    let head_dim = 64usize;
    let q_w = n_q * head_dim;
    let kv_w = n_kv * head_dim;
    let vocab = 128usize;
    let n_layers = 2usize;

    let cfg = format!(
        r#"{{
            "model_type": "gemma3",
            "text_config": {{
                "model_type": "gemma3_text",
                "hidden_size": {h},
                "intermediate_size": {inter},
                "num_hidden_layers": {n_layers},
                "num_attention_heads": {n_q},
                "num_key_value_heads": {n_kv},
                "head_dim": {head_dim},
                "vocab_size": {vocab},
                "sliding_window": 4,
                "sliding_window_pattern": 2,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "rope_local_base_freq": 10000.0,
                "final_logit_softcapping": 20.0,
                "tie_word_embeddings": true
            }}
        }}"#
    );
    fs::write(dir.join("config.json"), cfg).expect("write gemma3 config");

    let mut rng = Rng(0x5555_6666_7777_8888);
    let mut tensors = Vec::new();
    let mut push = |name: String, shape: Vec<usize>, data: Vec<u8>| {
        tensors.push((name, Dtype::BF16, shape, data));
    };

    push(
        "model.embed_tokens.weight".to_owned(),
        vec![vocab, h],
        rand_bf16_matrix(&mut rng, vocab, h, 0.3),
    );
    let s_h = 0.25 / (h as f32).sqrt();
    let s_q = 0.25 / (q_w as f32).sqrt();
    let s_i = 0.25 / (inter as f32).sqrt();
    for l in 0..n_layers {
        let p = format!("model.layers.{l}.");
        // Gemma 3 uses `OnePlusW` norms so weights are centered near 0.
        push(
            format!("{p}input_layernorm.weight"),
            vec![h],
            rand_norm_bf16(&mut rng, h, 0.0, 0.15),
        );
        push(
            format!("{p}post_attention_layernorm.weight"),
            vec![h],
            rand_norm_bf16(&mut rng, h, 0.0, 0.15),
        );
        push(
            format!("{p}pre_feedforward_layernorm.weight"),
            vec![h],
            rand_norm_bf16(&mut rng, h, 0.0, 0.15),
        );
        push(
            format!("{p}post_feedforward_layernorm.weight"),
            vec![h],
            rand_norm_bf16(&mut rng, h, 0.0, 0.15),
        );
        push(
            format!("{p}self_attn.q_norm.weight"),
            vec![head_dim],
            rand_norm_bf16(&mut rng, head_dim, 0.0, 0.15),
        );
        push(
            format!("{p}self_attn.k_norm.weight"),
            vec![head_dim],
            rand_norm_bf16(&mut rng, head_dim, 0.0, 0.15),
        );
        push(
            format!("{p}self_attn.q_proj.weight"),
            vec![q_w, h],
            rand_bf16_matrix(&mut rng, q_w, h, s_h),
        );
        push(
            format!("{p}self_attn.k_proj.weight"),
            vec![kv_w, h],
            rand_bf16_matrix(&mut rng, kv_w, h, s_h),
        );
        push(
            format!("{p}self_attn.v_proj.weight"),
            vec![kv_w, h],
            rand_bf16_matrix(&mut rng, kv_w, h, s_h),
        );
        push(
            format!("{p}self_attn.o_proj.weight"),
            vec![h, q_w],
            rand_bf16_matrix(&mut rng, h, q_w, s_q),
        );
        push(
            format!("{p}mlp.gate_proj.weight"),
            vec![inter, h],
            rand_bf16_matrix(&mut rng, inter, h, s_h),
        );
        push(
            format!("{p}mlp.up_proj.weight"),
            vec![inter, h],
            rand_bf16_matrix(&mut rng, inter, h, s_h),
        );
        push(
            format!("{p}mlp.down_proj.weight"),
            vec![h, inter],
            rand_bf16_matrix(&mut rng, h, inter, s_i),
        );
    }
    push(
        "model.norm.weight".to_owned(),
        vec![h],
        rand_norm_bf16(&mut rng, h, 0.0, 0.1),
    );
    write_safetensors(dir, &tensors);
}

/// Writes a tiny 5-layer Muse Glimmer NVFP4 target checkpoint (`dim=128`, `vocab=128`, SWA+Global)
/// paired with a compatible 1-layer DFlash-2 drafter checkpoint (`block_size=4`).
#[expect(
    clippy::too_many_lines,
    reason = "constructs paired synthetic Muse Glimmer NVFP4 target and DFlash-2 drafter safetensors fixtures"
)]
fn write_muse_glimmer_nvfp4_and_dflash_ckpts(target_dir: &Path, dflash_dir: &Path) {
    let h = 128usize;
    let inter = 256usize;
    let n_q = 4usize;
    let n_kv = 2usize;
    let head_dim = 128usize;
    let q_w = n_q * head_dim;
    let kv_w = n_kv * head_dim;
    let vocab = 128usize;
    let n_layers = 5usize;

    let target_cfg = format!(
        r#"{{
            "model_type": "muse_glimmer",
            "hidden_size": {h},
            "intermediate_size": {inter},
            "num_hidden_layers": {n_layers},
            "num_attention_heads": {n_q},
            "num_key_value_heads": {n_kv},
            "head_dim": {head_dim},
            "vocab_size": {vocab},
            "sliding_window": 4,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
                "sliding_attention"
            ],
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-6,
            "qk_scale_factor": 2.0,
            "output_multiplier": 0.25,
            "final_logit_softcapping": 20.0,
            "rope_theta": 500000.0
        }}"#
    );
    fs::write(target_dir.join("config.json"), target_cfg).expect("write muse_glimmer config");

    let mut rng = Rng(0xCAFE_BABE_DEAD_BEEF);
    let mut tensors = Vec::new();
    push_nvfp4(&mut tensors, &mut rng, "model.embed_tokens", vocab, h, 0.18);
    let gs_h = 0.05 / (h as f32).sqrt();
    let gs_q = 0.05 / (q_w as f32).sqrt();
    let gs_i = 0.05 / (inter as f32).sqrt();
    for l in 0..n_layers {
        let p = format!("model.layers.{l}.");
        for norm in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ] {
            tensors.push((
                format!("{p}{norm}"),
                Dtype::BF16,
                vec![h],
                rand_norm_bf16(&mut rng, h, 0.0, 0.15),
            ));
        }
        push_nvfp4(
            &mut tensors,
            &mut rng,
            format!("{p}self_attn.q_proj"),
            q_w,
            h,
            gs_h,
        );
        push_nvfp4(
            &mut tensors,
            &mut rng,
            format!("{p}self_attn.k_proj"),
            kv_w,
            h,
            gs_h,
        );
        push_nvfp4(
            &mut tensors,
            &mut rng,
            format!("{p}self_attn.v_proj"),
            kv_w,
            h,
            gs_h,
        );
        push_nvfp4(
            &mut tensors,
            &mut rng,
            format!("{p}self_attn.gate_proj"),
            q_w,
            h,
            gs_h,
        );
        push_nvfp4(
            &mut tensors,
            &mut rng,
            format!("{p}self_attn.o_proj"),
            h,
            q_w,
            gs_q,
        );
        push_nvfp4(
            &mut tensors,
            &mut rng,
            format!("{p}mlp.gate_proj"),
            inter,
            h,
            gs_h,
        );
        push_nvfp4(
            &mut tensors,
            &mut rng,
            format!("{p}mlp.up_proj"),
            inter,
            h,
            gs_h,
        );
        push_nvfp4(
            &mut tensors,
            &mut rng,
            format!("{p}mlp.down_proj"),
            h,
            inter,
            gs_i,
        );
    }
    tensors.push((
        "model.norm.weight".to_owned(),
        Dtype::BF16,
        vec![h],
        rand_norm_bf16(&mut rng, h, 0.0, 0.12),
    ));
    push_nvfp4(
        &mut tensors,
        &mut rng,
        "lm_head",
        vocab,
        h,
        0.30 / (h as f32).sqrt(),
    );
    write_safetensors(target_dir, &tensors);

    // Paired 1-layer BF16 DFlash-2 drafter tapping all 5 target layers `[0, 1, 2, 3, 4]`.
    let conv_kernel_size = 2usize;
    let conv_group_size = 16usize;
    let conv_coeffs = 2 * conv_kernel_size * (h / conv_group_size);
    let sel_rank = 256usize;
    let dflash_cfg = format!(
        r#"{{
            "architectures": ["DFlash2DraftModel"],
            "num_hidden_layers": 1,
            "hidden_size": {h},
            "intermediate_size": {inter},
            "num_attention_heads": {n_q},
            "num_key_value_heads": {n_kv},
            "head_dim": {head_dim},
            "sliding_window": 32,
            "rope_theta": 500000.0,
            "rms_norm_eps": 1e-5,
            "vocab_size": {vocab},
            "dflash_config": {{
                "block_size": 4,
                "mask_token_id": 127,
                "target_layer_ids": [0, 1, 2, 3, 4],
                "conv_kernel_size": {conv_kernel_size},
                "conv_group_size": {conv_group_size},
                "selector_rank": {sel_rank},
                "selector_top_k": 16
            }}
        }}"#
    );
    fs::write(dflash_dir.join("config.json"), dflash_cfg).expect("write dflash config");

    let mut drng = Rng(0xDF1A_5402_1234_5678);
    let mut dtensors = Vec::new();
    let mut dpush = |name: String, shape: Vec<usize>, data: Vec<u8>| {
        dtensors.push((name, Dtype::BF16, shape, data));
    };
    let ds = 0.15 / (h as f32).sqrt();
    dpush(
        "fc.weight".to_owned(),
        vec![h, 5 * h],
        rand_bf16_matrix(&mut drng, h, 5 * h, ds),
    );
    dpush(
        "hidden_norm.weight".to_owned(),
        vec![h],
        rand_norm_bf16(&mut drng, h, 1.0, 0.1),
    );
    dpush(
        "norm.weight".to_owned(),
        vec![h],
        rand_norm_bf16(&mut drng, h, 1.0, 0.1),
    );
    dpush(
        "layers.0.input_layernorm.weight".to_owned(),
        vec![h],
        rand_norm_bf16(&mut drng, h, 1.0, 0.1),
    );
    dpush(
        "layers.0.post_attention_layernorm.weight".to_owned(),
        vec![h],
        rand_norm_bf16(&mut drng, h, 1.0, 0.1),
    );
    dpush(
        "layers.0.self_attn.q_norm.weight".to_owned(),
        vec![head_dim],
        rand_norm_bf16(&mut drng, head_dim, 1.0, 0.1),
    );
    dpush(
        "layers.0.self_attn.k_norm.weight".to_owned(),
        vec![head_dim],
        rand_norm_bf16(&mut drng, head_dim, 1.0, 0.1),
    );
    dpush(
        "layers.0.self_attn.q_proj.weight".to_owned(),
        vec![q_w, h],
        rand_bf16_matrix(&mut drng, q_w, h, ds),
    );
    dpush(
        "layers.0.self_attn.k_proj.weight".to_owned(),
        vec![kv_w, h],
        rand_bf16_matrix(&mut drng, kv_w, h, ds),
    );
    dpush(
        "layers.0.self_attn.v_proj.weight".to_owned(),
        vec![kv_w, h],
        rand_bf16_matrix(&mut drng, kv_w, h, ds),
    );
    dpush(
        "layers.0.self_attn.o_proj.weight".to_owned(),
        vec![h, q_w],
        rand_bf16_matrix(&mut drng, h, q_w, 0.15 / (q_w as f32).sqrt()),
    );
    dpush(
        "layers.0.mlp.gate_proj.weight".to_owned(),
        vec![inter, h],
        rand_bf16_matrix(&mut drng, inter, h, ds),
    );
    dpush(
        "layers.0.mlp.up_proj.weight".to_owned(),
        vec![inter, h],
        rand_bf16_matrix(&mut drng, inter, h, ds),
    );
    dpush(
        "layers.0.mlp.down_proj.weight".to_owned(),
        vec![h, inter],
        rand_bf16_matrix(&mut drng, h, inter, 0.15 / (inter as f32).sqrt()),
    );
    for conv_name in ["attention_conv", "mlp_conv"] {
        dpush(
            format!("layers.0.{conv_name}.base_kernel"),
            vec![2, conv_kernel_size, h],
            rand_bf16_matrix(&mut drng, 2 * conv_kernel_size, h, 0.1),
        );
        dpush(
            format!("layers.0.{conv_name}.kernel_projection.weight"),
            vec![conv_coeffs, h],
            rand_bf16_matrix(&mut drng, conv_coeffs, h, ds),
        );
    }
    dpush(
        "candidate_selector.hidden_projection.weight".to_owned(),
        vec![sel_rank, h],
        rand_bf16_matrix(&mut drng, sel_rank, h, ds),
    );
    dpush(
        "candidate_selector.predecessor_codebook".to_owned(),
        vec![vocab, sel_rank],
        rand_bf16_matrix(&mut drng, vocab, sel_rank, 0.1),
    );
    dpush(
        "candidate_selector.successor_codebook".to_owned(),
        vec![vocab, sel_rank],
        rand_bf16_matrix(&mut drng, vocab, sel_rank, 0.1),
    );
    write_safetensors(dflash_dir, &dtensors);
}

/// Writes a 3-layer Nemotron-H (`ME*`: Mamba-2 SSM + ReLU² MoE + NoPE GQA) BF16 checkpoint
/// (`dim=64`, `vocab=128`).
#[expect(
    clippy::too_many_lines,
    reason = "constructs complete 3-layer Nemotron-H Mamba-2 + ReLU^2 MoE + GQA safetensors fixture"
)]
fn write_nemotron_h_sim_ckpt(dir: &Path) {
    let h = 64usize;
    let vocab = 128usize;
    let n_q = 4usize;
    let n_kv = 2usize;
    let attn_hd = 16usize;
    let m_heads = 4usize;
    let m_hd = 16usize;
    let d_inner = m_heads * m_hd;
    let d_state = 8usize;
    let n_groups = 2usize;
    let conv_kernel = 4usize;
    let conv_dim = d_inner + 2 * n_groups * d_state;
    let in_proj_dim = d_inner + conv_dim + m_heads;
    let n_experts = 8usize;
    let top_k = 2usize;
    let moe_inter = 32usize;
    let shared_inter = 32usize;

    let cfg = format!(
        r#"{{
            "model_type": "nemotron_h",
            "architectures": ["NemotronHForCausalLM"],
            "hidden_size": {h},
            "vocab_size": {vocab},
            "num_hidden_layers": 3,
            "hybrid_override_pattern": "ME*",
            "num_attention_heads": {n_q},
            "num_key_value_heads": {n_kv},
            "head_dim": {attn_hd},
            "mamba_num_heads": {m_heads},
            "mamba_head_dim": {m_hd},
            "ssm_state_size": {d_state},
            "n_groups": {n_groups},
            "conv_kernel": {conv_kernel},
            "use_conv_bias": true,
            "n_routed_experts": {n_experts},
            "num_experts_per_tok": {top_k},
            "moe_intermediate_size": {moe_inter},
            "moe_shared_expert_intermediate_size": {shared_inter},
            "n_shared_experts": 1,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": true,
            "routed_scaling_factor": 2.5,
            "layer_norm_epsilon": 1e-5,
            "tie_word_embeddings": false
        }}"#
    );
    fs::write(dir.join("config.json"), cfg).expect("write nemotron_h config");

    let mut rng = Rng(0x4E45_4D4F_5452_4F4E);
    let mut tensors = Vec::new();
    let mut push = |name: String, dtype: Dtype, shape: Vec<usize>, data: Vec<u8>| {
        tensors.push((name, dtype, shape, data));
    };

    push(
        "backbone.embeddings.weight".to_owned(),
        Dtype::BF16,
        vec![vocab, h],
        rand_bf16_matrix(&mut rng, vocab, h, 0.35),
    );
    push(
        "backbone.norm_f.weight".to_owned(),
        Dtype::BF16,
        vec![h],
        rand_norm_bf16(&mut rng, h, 1.0, 0.15),
    );
    push(
        "lm_head.weight".to_owned(),
        Dtype::BF16,
        vec![vocab, h],
        rand_bf16_matrix(&mut rng, vocab, h, 0.4),
    );

    // Layer 0: Mamba-2 (`M`)
    push(
        "backbone.layers.0.norm.weight".to_owned(),
        Dtype::BF16,
        vec![h],
        rand_norm_bf16(&mut rng, h, 1.0, 0.15),
    );
    push(
        "backbone.layers.0.mixer.in_proj.weight".to_owned(),
        Dtype::BF16,
        vec![in_proj_dim, h],
        rand_bf16_matrix(&mut rng, in_proj_dim, h, 0.14),
    );
    push(
        "backbone.layers.0.mixer.out_proj.weight".to_owned(),
        Dtype::BF16,
        vec![h, d_inner],
        rand_bf16_matrix(&mut rng, h, d_inner, 0.14),
    );
    push(
        "backbone.layers.0.mixer.conv1d.weight".to_owned(),
        Dtype::BF16,
        vec![conv_dim, 1, conv_kernel],
        rand_bf16_matrix(&mut rng, conv_dim, conv_kernel, 0.18),
    );
    push(
        "backbone.layers.0.mixer.conv1d.bias".to_owned(),
        Dtype::BF16,
        vec![conv_dim],
        rand_bf16_matrix(&mut rng, 1, conv_dim, 0.06),
    );
    push(
        "backbone.layers.0.mixer.dt_bias".to_owned(),
        Dtype::BF16,
        vec![m_heads],
        rand_bf16_matrix(&mut rng, 1, m_heads, 0.25),
    );
    push(
        "backbone.layers.0.mixer.A_log".to_owned(),
        Dtype::BF16,
        vec![m_heads],
        rand_bf16_matrix(&mut rng, 1, m_heads, 0.3),
    );
    push(
        "backbone.layers.0.mixer.D".to_owned(),
        Dtype::BF16,
        vec![m_heads],
        rand_bf16_matrix(&mut rng, 1, m_heads, 0.3),
    );
    push(
        "backbone.layers.0.mixer.norm.weight".to_owned(),
        Dtype::BF16,
        vec![d_inner],
        rand_norm_bf16(&mut rng, d_inner, 1.0, 0.15),
    );

    // Layer 1: ReLU² MoE (`E`)
    push(
        "backbone.layers.1.norm.weight".to_owned(),
        Dtype::BF16,
        vec![h],
        rand_norm_bf16(&mut rng, h, 1.0, 0.15),
    );
    push(
        "backbone.layers.1.mixer.gate.weight".to_owned(),
        Dtype::BF16,
        vec![n_experts, h],
        rand_bf16_matrix(&mut rng, n_experts, h, 0.25),
    );
    let bias_bytes: Vec<u8> = (0..n_experts)
        .flat_map(|i| ((i as f32 - 3.5) * 0.03_f32).to_le_bytes())
        .collect();
    push(
        "backbone.layers.1.mixer.gate.e_score_correction_bias".to_owned(),
        Dtype::F32,
        vec![n_experts],
        bias_bytes,
    );
    for e in 0..n_experts {
        push(
            format!("backbone.layers.1.mixer.experts.{e}.up_proj.weight"),
            Dtype::BF16,
            vec![moe_inter, h],
            rand_bf16_matrix(&mut rng, moe_inter, h, 0.16),
        );
        push(
            format!("backbone.layers.1.mixer.experts.{e}.down_proj.weight"),
            Dtype::BF16,
            vec![h, moe_inter],
            rand_bf16_matrix(&mut rng, h, moe_inter, 0.16),
        );
    }
    push(
        "backbone.layers.1.mixer.shared_experts.up_proj.weight".to_owned(),
        Dtype::BF16,
        vec![shared_inter, h],
        rand_bf16_matrix(&mut rng, shared_inter, h, 0.16),
    );
    push(
        "backbone.layers.1.mixer.shared_experts.down_proj.weight".to_owned(),
        Dtype::BF16,
        vec![h, shared_inter],
        rand_bf16_matrix(&mut rng, h, shared_inter, 0.16),
    );

    // Layer 2: NoPE GQA (`*`)
    let q_w = n_q * attn_hd;
    let kv_w = n_kv * attn_hd;
    push(
        "backbone.layers.2.norm.weight".to_owned(),
        Dtype::BF16,
        vec![h],
        rand_norm_bf16(&mut rng, h, 1.0, 0.15),
    );
    push(
        "backbone.layers.2.mixer.q_proj.weight".to_owned(),
        Dtype::BF16,
        vec![q_w, h],
        rand_bf16_matrix(&mut rng, q_w, h, 0.16),
    );
    push(
        "backbone.layers.2.mixer.k_proj.weight".to_owned(),
        Dtype::BF16,
        vec![kv_w, h],
        rand_bf16_matrix(&mut rng, kv_w, h, 0.16),
    );
    push(
        "backbone.layers.2.mixer.v_proj.weight".to_owned(),
        Dtype::BF16,
        vec![kv_w, h],
        rand_bf16_matrix(&mut rng, kv_w, h, 0.16),
    );
    push(
        "backbone.layers.2.mixer.o_proj.weight".to_owned(),
        Dtype::BF16,
        vec![h, q_w],
        rand_bf16_matrix(&mut rng, h, q_w, 0.16),
    );

    write_safetensors(dir, &tensors);
}

/// Captures reference per-step logits (`[prefill, step_1, ..., step_N]`) + greedy token sequence
/// from the `RustCpu` oracle.
fn capture_cpu_oracle(
    engine: &mut GenericCpuDecoderModel,
    prompt: &[u32],
    decode_steps: usize,
) -> (Vec<Vec<f32>>, Vec<u32>) {
    engine.reset();
    let prefill_logits = engine.prefill(prompt).expect("oracle prefill");
    assert!(
        prefill_logits.iter().all(|v| v.is_finite()),
        "RustCpu oracle prefill logits contain non-finite values"
    );
    let mut cur = argmax_f32(&prefill_logits);
    let mut step_logits = Vec::with_capacity(decode_steps + 1);
    step_logits.push(prefill_logits);
    let mut seq = Vec::with_capacity(decode_steps + 1);
    seq.push(cur);
    for _ in 0..decode_steps {
        let logits = engine.step(cur).expect("oracle step");
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "RustCpu oracle decode logits contain non-finite values"
        );
        cur = argmax_f32(&logits);
        step_logits.push(logits);
        seq.push(cur);
    }
    (step_logits, seq)
}

/// Verifies multi-backend parity against the `RustCpu` oracle, multi-slot batch isolation,
/// prefix-cache save/restore + negative control, and speculative rollback / rewind state integrity.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "shared end-to-end backend verifier covering oracle parity, prefix cache + negative control, batch isolation, and rollback"
)]
fn verify_backend_suite<B: DecoderBackend>(
    label: &str,
    engine: &mut GenericDecoderEngine<B>,
    prompt: &[u32],
    first_slot_prompt: &[u32],
    second_slot_prompt: &[u32],
    ref_step_logits: &[Vec<f32>],
    ref_tokens: &[u32],
    logit_tol: f32,
    savepoint: usize,
    softcap: Option<f32>,
) {
    // 1. Multi-backend parity vs RustCpu oracle across prefill AND every teacher-forced decode step.
    engine.reset();
    let logits = engine.prefill(prompt).expect("prefill");
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "[{label}] non-finite prefill logits"
    );
    if let Some(cap) = softcap {
        assert!(
            logits.iter().all(|&v| v.abs() <= cap + 1e-4),
            "[{label}] logit exceeded softcap {cap}"
        );
    }
    let prefill_diff = max_abs_diff(&logits, &ref_step_logits[0]);
    assert!(
        prefill_diff < logit_tol,
        "[{label}] prefill max_abs_diff={prefill_diff:.5} exceeds {logit_tol}"
    );
    let first_got = argmax_f32(&logits);
    let first_gap =
        ref_step_logits[0][ref_tokens[0] as usize] - ref_step_logits[0][first_got as usize];
    assert!(
        first_got == ref_tokens[0] || first_gap <= 5e-3,
        "[{label}] prefill argmax {first_got} != oracle {} (gap={first_gap:.5})",
        ref_tokens[0]
    );
    for step_idx in 1..ref_tokens.len() {
        let step_logits = engine.step(ref_tokens[step_idx - 1]).expect("step");
        assert!(
            step_logits.iter().all(|v| v.is_finite()),
            "[{label}] non-finite step {step_idx} logits"
        );
        if let Some(cap) = softcap {
            assert!(
                step_logits.iter().all(|&v| v.abs() <= cap + 1e-4),
                "[{label}] step {step_idx} logit exceeded softcap {cap}"
            );
        }
        let step_diff = max_abs_diff(&step_logits, &ref_step_logits[step_idx]);
        assert!(
            step_diff < logit_tol,
            "[{label}] step {step_idx} max_abs_diff={step_diff:.5} exceeds {logit_tol}"
        );
        let got_tok = argmax_f32(&step_logits);
        let want_tok = ref_tokens[step_idx];
        let gap = ref_step_logits[step_idx][want_tok as usize]
            - ref_step_logits[step_idx][got_tok as usize];
        assert!(
            got_tok == want_tok || gap <= 5e-3,
            "[{label}] step {step_idx} argmax {got_tok} != oracle {want_tok} (gap={gap:.5}, step_diff={step_diff:.5})"
        );
    }

    // 2. Prefix-cache save/restore + NEGATIVE CONTROL.
    engine.reset_slot(0);
    engine.reset_slot(1);
    let r1 = engine
        .prefill_slot_cached(0, prompt, prompt, &[], &[savepoint], greedy())
        .expect("turn 1 cached prefill");
    assert_eq!(
        r1.cached_tokens, 0,
        "[{label}] cold prefill must not report cache hit"
    );

    // Matching prefix fork at `savepoint` must reuse `savepoint` tokens and match cold prefill.
    let mut forked = prompt[..savepoint].to_vec();
    forked.extend_from_slice(&[31, 47, 53]);
    let r2 = engine
        .prefill_slot_cached(0, &forked, &forked, &[], &[], greedy())
        .expect("turn 2 cached prefill");
    assert_eq!(
        r2.cached_tokens, savepoint,
        "[{label}] expected prefix cache hit of {savepoint} tokens"
    );
    let mut cached_seq = vec![r2.first_token];
    let mut ctok = r2.first_token;
    for _ in 0..4 {
        ctok = engine
            .step_batch_tokens(&[0], &[ctok], &[greedy()])
            .expect("cached decode step")[0];
        cached_seq.push(ctok);
    }

    // Cold prefill on slot 1 must match cached restore token-for-token and in logits.
    engine.reset_slot(1);
    let cold_first = engine
        .prefill_slot(1, &forked, greedy())
        .expect("cold prefill slot 1");
    let mut cold_seq = vec![cold_first];
    let mut utok = cold_first;
    for _ in 0..4 {
        utok = engine
            .step_batch_tokens(&[1], &[utok], &[greedy()])
            .expect("cold decode step")[0];
        cold_seq.push(utok);
    }
    assert_eq!(
        cached_seq, cold_seq,
        "[{label}] restored prefix cache diverged from cold prefill"
    );

    // Logit-level comparison of cached restore vs cold prefill + NEGATIVE CONTROL (mutated prefix).
    engine.reset_slot(0);
    let cold_fork_logits = engine.prefill(&forked).expect("cold fork logits");
    let mut corrupted = forked.clone();
    corrupted[0] = (corrupted[0] + 17) % 120;
    corrupted[savepoint - 1] = (corrupted[savepoint - 1] + 29) % 120;
    let (corrupted_logits, corrupted_hits) = engine
        .prefill_cached(&corrupted)
        .expect("corrupted prefix prefill");
    assert_eq!(
        corrupted_hits, 0,
        "[{label}] NEGATIVE CONTROL: corrupted prefix must not reuse cached prefix"
    );
    let neg_diff = max_abs_diff(&cold_fork_logits, &corrupted_logits);
    assert!(
        neg_diff > 1e-2,
        "[{label}] NEGATIVE CONTROL failed: mutated prefix logits barely changed (max_diff={neg_diff:.6})"
    );

    // 3. Multi-slot continuous batching isolation (zero cross-slot KV / SWA / SSM bleed).
    let run_solo = |eng: &mut GenericDecoderEngine<B>, p: &[u32]| -> Vec<u32> {
        eng.reset_slot(0);
        let first = eng.prefill_slot(0, p, greedy()).expect("solo prefill");
        let mut seq = vec![first];
        let mut t = first;
        for _ in 0..5 {
            t = eng
                .step_batch_tokens(&[0], &[t], &[greedy()])
                .expect("solo step")[0];
            seq.push(t);
        }
        seq
    };
    let solo_first = run_solo(engine, first_slot_prompt);
    let solo_second = run_solo(engine, second_slot_prompt);

    for (slots, prompts, expected) in [
        (
            [0usize, 1],
            [first_slot_prompt, second_slot_prompt],
            [&solo_first, &solo_second],
        ),
        (
            [1usize, 0],
            [second_slot_prompt, first_slot_prompt],
            [&solo_second, &solo_first],
        ),
    ] {
        engine.reset_slot(0);
        engine.reset_slot(1);
        let first0 = engine
            .prefill_slot(slots[0], prompts[0], greedy())
            .expect("batch prefill 0");
        let first1 = engine
            .prefill_slot(slots[1], prompts[1], greedy())
            .expect("batch prefill 1");
        let mut got0 = vec![first0];
        let mut got1 = vec![first1];
        let mut cur_pair = vec![first0, first1];
        for _ in 0..5 {
            cur_pair = engine
                .step_batch_tokens(&slots, &cur_pair, &[greedy(), greedy()])
                .expect("batch step");
            got0.push(cur_pair[0]);
            got1.push(cur_pair[1]);
        }
        assert_eq!(
            &got0, expected[0],
            "[{label}] batch slot {} bled state from peer slot",
            slots[0]
        );
        assert_eq!(
            &got1, expected[1],
            "[{label}] batch slot {} bled state from peer slot",
            slots[1]
        );
    }

    // 4. Rollback / rewind state integrity:
    // Advance N=4 speculative steps past a committed prefix (mutating KV / SWA / Mamba-2 state),
    // then roll back those K=4 rejected tokens and commit `committed_tok`, verifying exact
    // next-token logits & continuation match a clean run that never saw the rejected steps.
    let base_prefix = &prompt[..savepoint];
    let committed_tok = prompt[savepoint];
    let rejected_tok = (committed_tok + 19) % 120;
    let mut rolled_target = base_prefix.to_vec();
    rolled_target.push(committed_tok);

    // Clean reference that never saw the rejected speculative steps (same `M=savepoint` + `M=1`
    // chunking so BF16 GPU accumulation matches bit-for-bit).
    engine.reset_slot(0);
    let _ = engine.prefill(base_prefix).expect("clean base prefill");
    let clean_logits = engine.step(committed_tok).expect("clean committed step");
    let mut clean_cur = argmax_f32(&clean_logits);
    let mut clean_seq = vec![clean_cur];
    for _ in 0..3 {
        let l = engine.step(clean_cur).expect("clean step");
        clean_cur = argmax_f32(&l);
        clean_seq.push(clean_cur);
    }

    // Speculative path: prefill `base_prefix + [rejected_tok]` with snapshot at `savepoint`,
    // advance 3 more speculative tokens (4 total speculative steps past `base_prefix`), then
    // roll back to `base_prefix` and commit `committed_tok`.
    let mut spec_branch = base_prefix.to_vec();
    spec_branch.push(rejected_tok);
    engine.reset_slot(0);
    let _ = engine
        .prefill_slot_cached(0, &spec_branch, &spec_branch, &[], &[savepoint], greedy())
        .expect("spec branch prefill");
    let spec_toks = [13u32, 27, 41];
    for &st in &spec_toks {
        let _ = engine.step(st).expect("speculative advance");
    }
    assert_eq!(
        engine.position(),
        spec_branch.len() + spec_toks.len(),
        "[{label}] expected speculative advance position"
    );

    let (rewound_logits, rewound_cached) = engine
        .prefill_cached(&rolled_target)
        .expect("rollback prefill_cached");
    assert_eq!(
        rewound_cached, savepoint,
        "[{label}] rollback should reuse cached prefix of {savepoint} tokens"
    );
    assert_eq!(
        engine.position(),
        rolled_target.len(),
        "[{label}] rollback position mismatch"
    );
    let rollback_diff = max_abs_diff(&clean_logits, &rewound_logits);
    assert!(
        rollback_diff < 1e-4,
        "[{label}] rollback logits diverged from clean path (max_diff={rollback_diff:.6})"
    );
    let mut rw_cur = argmax_f32(&rewound_logits);
    let mut rw_seq = vec![rw_cur];
    for _ in 0..3 {
        let l = engine.step(rw_cur).expect("post-rollback step");
        rw_cur = argmax_f32(&l);
        rw_seq.push(rw_cur);
    }
    assert_eq!(
        rw_seq, clean_seq,
        "[{label}] post-rollback decode tokens diverged from clean path"
    );
}

#[cfg(target_os = "linux")]
fn cuda_available() -> bool {
    std::path::Path::new("/dev/nvidiactl").exists()
}

#[cfg(target_os = "windows")]
fn cuda_available() -> bool {
    true
}

#[test]
fn simulator_qwen3_multi_backend_batch_prefix_and_rollback() {
    // CUDA and Metal run head_dim 128 on the GPU and other sizes on the host.
    for head_dim in [64, 128] {
        dense_multi_backend_batch_prefix_and_rollback("qwen3", head_dim);
    }
}

#[test]
fn simulator_llama_multi_backend_batch_prefix_and_rollback() {
    dense_multi_backend_batch_prefix_and_rollback("llama", 128);
}

fn dense_multi_backend_batch_prefix_and_rollback(model_type: &str, head_dim: usize) {
    let dir = tempfile::tempdir().expect("tempdir");
    write_qwen3_sim_ckpt(dir.path(), model_type, head_dim);

    // Validate real production config & shard loading.
    let spec = DecoderArchSpec::from_hf_config_json(dir.path()).expect("parse spec");
    assert_eq!(spec.arch_name, model_type);
    assert_eq!(spec.layers.len(), 2);
    let shard = ShardIndex::open(dir.path()).expect("open shard index");
    assert_eq!(
        shard.detect_quant_format("model.layers.0.self_attn.q_proj"),
        Some(LinearQuantFormat::Bf16)
    );

    let prompt = [2u32, 11, 23, 37, 41, 59, 67, 73];
    let slot_a = [3u32, 15, 29, 43, 51];
    let slot_b = [9u32, 21, 33, 45, 57, 69, 81];

    let mut cpu = GenericCpuDecoderModel::load(dir.path(), 128, 2).expect("load CPU");
    let (ref_logits, ref_tokens) = capture_cpu_oracle(&mut cpu, &prompt, 5);
    verify_backend_suite(
        &format!("{model_type}/RustCpu"),
        &mut cpu,
        &prompt,
        &slot_a,
        &slot_b,
        &ref_logits,
        &ref_tokens,
        1e-5,
        4,
        None,
    );

    #[cfg(target_os = "macos")]
    {
        let mut metal =
            siphon_runtime::decoder_engine::GenericMetalDecoderModel::load(dir.path(), 128, 2)
                .expect("load Metal");
        verify_backend_suite(
            &format!("{model_type}/Metal"),
            &mut metal,
            &prompt,
            &slot_a,
            &slot_b,
            &ref_logits,
            &ref_tokens,
            5e-2,
            4,
            None,
        );
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if cuda_available() {
        let mut cuda =
            siphon_runtime::decoder_engine::GenericCudaDecoderModel::load(dir.path(), 128, 2)
                .expect("load CUDA");
        verify_backend_suite(
            &format!("{model_type}/CUDA"),
            &mut cuda,
            &prompt,
            &slot_a,
            &slot_b,
            &ref_logits,
            &ref_tokens,
            5e-2,
            4,
            None,
        );
    }

    #[cfg(feature = "vulkan")]
    if laminar_runtime::vulkan::VulkanRuntime::new().is_ok() {
        let mut vk =
            siphon_runtime::decoder_engine::GenericVulkanDecoderModel::load(dir.path(), 128, 2)
                .expect("load Vulkan");
        verify_backend_suite(
            &format!("{model_type}/Vulkan"),
            &mut vk,
            &prompt,
            &slot_a,
            &slot_b,
            &ref_logits,
            &ref_tokens,
            5e-2,
            4,
            None,
        );
    }
}

#[test]
fn simulator_gemma3_swa_global_softcap_parity_prefix_batch_and_rollback() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_gemma3_sim_ckpt(dir.path());

    let spec = DecoderArchSpec::from_hf_config_json(dir.path()).expect("parse gemma3 spec");
    assert_eq!(spec.arch_name, "gemma3");
    assert_eq!(spec.lm_head.logit_softcap, Some(20.0));
    assert!(spec.lm_head.tied_embeddings);
    assert!(matches!(
        spec.layers[0].mixer,
        MixerSpec::GqaAttn {
            window: Some(4),
            ..
        }
    ));
    assert!(matches!(
        spec.layers[1].mixer,
        MixerSpec::GqaAttn { window: None, .. }
    ));

    // Savepoint at 6 > sliding_window=4 exercises SWA prefix snapshot save/restore + rollback!
    let prompt = [4u32, 12, 19, 28, 35, 44, 52, 61, 70, 79];
    let slot_a = [5u32, 14, 22, 31, 40, 49];
    let slot_b = [8u32, 17, 26, 39, 48, 57, 66, 75];

    let mut cpu = GenericCpuDecoderModel::load(dir.path(), 128, 2).expect("load gemma3 CPU");
    let (ref_logits, ref_tokens) = capture_cpu_oracle(&mut cpu, &prompt, 5);
    verify_backend_suite(
        "gemma3/RustCpu",
        &mut cpu,
        &prompt,
        &slot_a,
        &slot_b,
        &ref_logits,
        &ref_tokens,
        1e-5,
        6,
        Some(20.0),
    );

    #[cfg(target_os = "macos")]
    {
        let mut metal =
            siphon_runtime::decoder_engine::GenericMetalDecoderModel::load(dir.path(), 128, 2)
                .expect("load gemma3 Metal");
        verify_backend_suite(
            "gemma3/Metal",
            &mut metal,
            &prompt,
            &slot_a,
            &slot_b,
            &ref_logits,
            &ref_tokens,
            1e-1,
            6,
            Some(20.0),
        );
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if cuda_available() {
        let mut cuda =
            siphon_runtime::decoder_engine::GenericCudaDecoderModel::load(dir.path(), 128, 2)
                .expect("load gemma3 CUDA");
        verify_backend_suite(
            "gemma3/CUDA",
            &mut cuda,
            &prompt,
            &slot_a,
            &slot_b,
            &ref_logits,
            &ref_tokens,
            1e-1,
            6,
            Some(20.0),
        );
    }

    #[cfg(feature = "vulkan")]
    if laminar_runtime::vulkan::VulkanRuntime::new().is_ok() {
        let mut vk =
            siphon_runtime::decoder_engine::GenericVulkanDecoderModel::load(dir.path(), 128, 2)
                .expect("load gemma3 Vulkan");
        verify_backend_suite(
            "gemma3/Vulkan",
            &mut vk,
            &prompt,
            &slot_a,
            &slot_b,
            &ref_logits,
            &ref_tokens,
            1e-1,
            6,
            Some(20.0),
        );
    }
}

/// Verifies greedy DFlash-2 speculative draft + target verify + rejection rollback matches plain
/// greedy decode token-for-token on a backend that supports attached DFlash-2 drafters.
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
fn verify_dflash2_greedy_parity<B: DecoderBackend>(
    label: &str,
    model: &mut GenericDecoderEngine<B>,
    prompt: &[u32],
    ref_tokens: &[u32],
    cpu_oracle: &mut GenericCpuDecoderModel,
) {
    assert!(
        model.has_dflash(),
        "[{label}] expected attached DFlash-2 drafter"
    );
    model.reset();
    let logits = model.prefill(prompt).expect("dflash prefill");
    let first = argmax_f32(&logits);
    assert_eq!(first, ref_tokens[0], "[{label}] first token mismatch");

    let mut emitted = vec![first];
    let mut anchor = first;
    let mut rng = 0x1234_5678_u64;
    while emitted.len() < ref_tokens.len() {
        let res = model
            .step_dflash2(anchor, &greedy(), &mut rng)
            .expect("step_dflash2");
        assert!(
            !res.emitted.is_empty(),
            "[{label}] DFlash-2 round must emit at least one token"
        );
        for tok in res.emitted {
            emitted.push(tok);
            anchor = tok;
            if emitted.len() == ref_tokens.len() {
                break;
            }
        }
    }
    // Verify every emitted token against the RustCpu oracle along the emitted trajectory:
    // either exact argmax match, or a genuine near-tie (`oracle_max - oracle_got <= 5e-3`)
    // caused by ~1e-4 FP32 reduction-order differences between M=1 GEMV and M=4 MMA on tiny
    // random weights. Any rollback/SWA/KV corruption produces orders-of-magnitude larger gaps.
    cpu_oracle.reset();
    let mut oracle_logits = cpu_oracle.prefill(prompt).expect("oracle verify prefill");
    for (step_idx, &got_tok) in emitted.iter().enumerate() {
        let want_tok = argmax_f32(&oracle_logits);
        let gap = oracle_logits[want_tok as usize] - oracle_logits[got_tok as usize];
        assert!(
            got_tok == want_tok || gap <= 5e-3,
            "[{label}] DFlash-2 emitted token {got_tok} at step {step_idx}, oracle argmax={want_tok} (logit gap={gap:.5} > 5e-3)"
        );
        if step_idx + 1 < emitted.len() {
            oracle_logits = cpu_oracle.step(got_tok).expect("oracle verify step");
        }
    }

    // Same-path reproducibility: re-running from reset() yields the exact same token stream.
    model.reset();
    let first2 = argmax_f32(&model.prefill(prompt).expect("dflash repeat prefill"));
    let mut emitted2 = vec![first2];
    let mut anchor2 = first2;
    let mut rng2 = 0x1234_5678_u64;
    while emitted2.len() < ref_tokens.len() {
        let res = model
            .step_dflash2(anchor2, &greedy(), &mut rng2)
            .expect("step_dflash2 repeat");
        for tok in res.emitted {
            emitted2.push(tok);
            anchor2 = tok;
            if emitted2.len() == ref_tokens.len() {
                break;
            }
        }
    }
    assert_eq!(
        emitted2, emitted,
        "[{label}] DFlash-2 greedy replay was not same-path reproducible"
    );
    let stats = model.dflash_stats();
    assert!(stats.rounds > 0, "[{label}] expected >= 1 DFlash-2 round");
    assert_eq!(
        stats.proposed,
        stats.accepted + stats.rolled_back,
        "[{label}] DFlash-2 accepted + rolled_back accounting mismatch"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Muse Glimmer NVFP4 multi-backend parity plus DFlash-2 greedy/stochastic drafter parity"
)]
fn simulator_muse_glimmer_nvfp4_and_dflash2_parity() {
    let target_dir = tempfile::tempdir().expect("target tempdir");
    let dflash_dir = tempfile::tempdir().expect("dflash tempdir");
    write_muse_glimmer_nvfp4_and_dflash_ckpts(target_dir.path(), dflash_dir.path());

    // Validate target NVFP4 spec + DFlash-2 drafter config against real loaders.
    let spec =
        DecoderArchSpec::from_hf_config_json(target_dir.path()).expect("parse muse_glimmer spec");
    assert_eq!(spec.arch_name, "muse_glimmer");
    assert_eq!(spec.layers.len(), 5);
    let shard = ShardIndex::open(target_dir.path()).expect("open muse_glimmer shard");
    assert_eq!(
        shard.detect_quant_format("model.layers.0.self_attn.q_proj"),
        Some(LinearQuantFormat::Nvfp4)
    );
    let df_cfg = MuseGlimmerDflashConfig::load_for_spec(dflash_dir.path(), &spec)
        .expect("load dflash config");
    assert_eq!(df_cfg.block_size, 4);
    assert_eq!(df_cfg.target_layer_ids, vec![0, 1, 2, 3, 4]);

    // Exercise platform-independent DFlash-2 greedy + stochastic verification & rollback stats.
    let greedy_out = verify_dflash2_greedy(&[10, 20, 30], &[10, 25, 30, 40]);
    assert_eq!(greedy_out.accepted_drafts, 1);
    assert_eq!(greedy_out.emitted, vec![10, 25]);
    assert_eq!(greedy_out.committed_tokens, 2);
    let mut stats = Dflash2Stats::default();
    stats.record(&greedy_out);
    assert_eq!(stats.rolled_back, 2);

    // Deterministic coupled stochastic check: identical logits on candidate 5 guarantees acceptance.
    let mut logits_stoch = vec![-20.0_f32; 4 * 128];
    for pos in 0..4 {
        logits_stoch[pos * 128 + 5] = 10.0;
    }
    let mut cand_ids = vec![0u32; 3 * 16];
    let mut q_rows = vec![[0.0_f32; 16]; 3];
    for slot in 0..3 {
        cand_ids[slot * 16] = 5;
        q_rows[slot][0] = 1.0;
    }
    let mut srng = 42u64;
    let stoch_out = verify_dflash2_stochastic(
        &logits_stoch,
        &cand_ids,
        &[5, 5, 5],
        &q_rows,
        128,
        16,
        &SamplingParams {
            temperature: 0.7,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            seed: 42,
        },
        &mut srng,
    );
    assert_eq!(stoch_out.accepted_drafts, 3);
    assert_eq!(stoch_out.emitted, vec![5, 5, 5, 5]);

    let prompt = [1u32, 7, 13, 19, 29, 37, 43, 53, 61];
    let slot_a = [2u32, 9, 16, 23, 30, 37];
    let slot_b = [4u32, 11, 18, 25, 32, 39, 46];

    let mut cpu =
        GenericCpuDecoderModel::load(target_dir.path(), 128, 2).expect("load muse_glimmer CPU");
    let (ref_logits, ref_tokens) = capture_cpu_oracle(&mut cpu, &prompt, 6);
    verify_backend_suite(
        "muse_glimmer/RustCpu",
        &mut cpu,
        &prompt,
        &slot_a,
        &slot_b,
        &ref_logits,
        &ref_tokens,
        1e-5,
        6,
        Some(20.0),
    );

    #[cfg(target_os = "macos")]
    {
        let opts = DecoderLoadOptions::bf16(128, 2);
        let mut metal =
            siphon_runtime::decoder_engine::GenericMetalDecoderModel::load_with_options(
                target_dir.path(),
                opts,
            )
            .expect("load muse_glimmer Metal");
        verify_backend_suite(
            "muse_glimmer/Metal",
            &mut metal,
            &prompt,
            &slot_a,
            &slot_b,
            &ref_logits,
            &ref_tokens,
            8e-2,
            6,
            Some(20.0),
        );

        let df_opts = DecoderLoadOptions::bf16(128, 1).with_dflash(Some(dflash_dir.path()));
        let mut metal_df =
            siphon_runtime::decoder_engine::GenericMetalDecoderModel::load_with_options(
                target_dir.path(),
                df_opts,
            )
            .expect("load muse_glimmer + DFlash-2 Metal");
        verify_dflash2_greedy_parity(
            "muse_glimmer+dflash2/Metal",
            &mut metal_df,
            &prompt,
            &ref_tokens,
            &mut cpu,
        );
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if cuda_available() {
        let opts = DecoderLoadOptions::bf16(128, 2);
        let mut cuda = siphon_runtime::decoder_engine::GenericCudaDecoderModel::load_with_options(
            target_dir.path(),
            opts,
        )
        .expect("load muse_glimmer CUDA");
        verify_backend_suite(
            "muse_glimmer/CUDA",
            &mut cuda,
            &prompt,
            &slot_a,
            &slot_b,
            &ref_logits,
            &ref_tokens,
            8e-2,
            6,
            Some(20.0),
        );

        let df_opts = DecoderLoadOptions::bf16(128, 1).with_dflash(Some(dflash_dir.path()));
        let mut cuda_df =
            siphon_runtime::decoder_engine::GenericCudaDecoderModel::load_with_options(
                target_dir.path(),
                df_opts,
            )
            .expect("load muse_glimmer + DFlash-2 CUDA");
        verify_dflash2_greedy_parity(
            "muse_glimmer+dflash2/CUDA",
            &mut cuda_df,
            &prompt,
            &ref_tokens,
            &mut cpu,
        );
    }

    #[cfg(feature = "vulkan")]
    if laminar_runtime::vulkan::VulkanRuntime::new().is_ok() {
        let mut vk = siphon_runtime::decoder_engine::GenericVulkanDecoderModel::load(
            target_dir.path(),
            128,
            2,
        )
        .expect("load muse_glimmer Vulkan");
        verify_backend_suite(
            "muse_glimmer/Vulkan",
            &mut vk,
            &prompt,
            &slot_a,
            &slot_b,
            &ref_logits,
            &ref_tokens,
            8e-2,
            6,
            Some(20.0),
        );
    }
}

#[test]
fn simulator_nemotron_h_mamba2_moe_parity_snapshot_batch_and_rollback() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_nemotron_h_sim_ckpt(dir.path());

    let spec = DecoderArchSpec::from_hf_config_json(dir.path()).expect("parse nemotron_h spec");
    assert_eq!(spec.arch_name, "nemotron_h");
    assert_eq!(spec.layers.len(), 3);
    assert!(spec.has_mamba2());
    assert!(spec.has_moe());

    let prompt = [1u32, 5, 9, 13, 17, 21, 25];
    let slot_a = [3u32, 11, 19, 27, 35];
    let slot_b = [6u32, 14, 22, 30, 38, 46];

    let mut cpu = GenericCpuDecoderModel::load(dir.path(), 128, 2).expect("load nemotron_h CPU");
    let (ref_logits, ref_tokens) = capture_cpu_oracle(&mut cpu, &prompt, 5);
    verify_backend_suite(
        "nemotron_h/RustCpu",
        &mut cpu,
        &prompt,
        &slot_a,
        &slot_b,
        &ref_logits,
        &ref_tokens,
        1e-5,
        3,
        None,
    );

    #[cfg(target_os = "macos")]
    {
        let mut metal =
            siphon_runtime::decoder_engine::GenericMetalDecoderModel::load(dir.path(), 128, 2)
                .expect("load nemotron_h Metal");
        verify_backend_suite(
            "nemotron_h/Metal",
            &mut metal,
            &prompt,
            &slot_a,
            &slot_b,
            &ref_logits,
            &ref_tokens,
            5e-2,
            3,
            None,
        );
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if cuda_available() {
        let mut cuda =
            siphon_runtime::decoder_engine::GenericCudaDecoderModel::load(dir.path(), 128, 2)
                .expect("load nemotron_h CUDA");
        verify_backend_suite(
            "nemotron_h/CUDA",
            &mut cuda,
            &prompt,
            &slot_a,
            &slot_b,
            &ref_logits,
            &ref_tokens,
            5e-2,
            3,
            None,
        );
    }

    #[cfg(feature = "vulkan")]
    if laminar_runtime::vulkan::VulkanRuntime::new().is_ok() {
        let mut vk =
            siphon_runtime::decoder_engine::GenericVulkanDecoderModel::load(dir.path(), 128, 2)
                .expect("load nemotron_h Vulkan");
        verify_backend_suite(
            "nemotron_h/Vulkan",
            &mut vk,
            &prompt,
            &slot_a,
            &slot_b,
            &ref_logits,
            &ref_tokens,
            5e-2,
            3,
            None,
        );
    }
}

/// Writes a 2-block (`M-*E`, 4 sublayers) synthetic Mistral 5 (`NemoChonk`) BF16 checkpoint
/// exercising 3-stream `ResidualSpec::Wide`, `MixerSpec::Gdp` (3-Householder), `MixerSpec::SparseAttn(Dsa)`
/// with lightning indexer (`topk=4`), `FfnSpec::DenseRelu2(ClampedRelu2)`, and latent shortcut
/// `FfnSpec::Moe(ClampedRelu2)` + shared expert (`dim=128`, `vocab=128`).
#[expect(
    clippy::too_many_lines,
    reason = "constructs complete 2-block Mistral 5 params.json + safetensors fixture"
)]
fn write_mistral5_sim_ckpt(dir: &Path) {
    fn push_bf16(
        tensors: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
        name: String,
        shape: Vec<usize>,
        data: Vec<u8>,
    ) {
        tensors.push((name, Dtype::BF16, shape, data));
    }
    fn push_f32(
        tensors: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
        name: String,
        shape: Vec<usize>,
        vals: Vec<f32>,
    ) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        tensors.push((name, Dtype::F32, shape, bytes));
    }

    let h = 128usize;
    let dense_inter = 256usize;
    let vocab = 128usize;
    let streams = 3usize;
    let n_qk_heads = 2usize;
    let n_v_heads = 2usize;
    let qk_hd = 128usize;
    let v_hd = 64usize;
    let conv_k = 4usize;
    let n_hh = 3usize;
    let dsa_n_heads = 4usize;
    let dsa_n_kv = 1usize;
    let dsa_hd = 256usize;
    let dsa_topk = 4usize;
    let idx_heads = 4usize;
    let idx_dim = 128usize;
    let num_experts = 4usize;
    let moe_topk = 2usize;
    let latent_dim = 64usize;
    let exp_hidden = 64usize;

    let params = format!(
        r#"{{
            "dim": {h},
            "n_layers": 4,
            "head_dim": {dsa_hd},
            "hidden_dim": {dense_inter},
            "n_heads": {dsa_n_heads},
            "n_kv_heads": {dsa_n_kv},
            "norm_eps": 1e-5,
            "vocab_size": {vocab},
            "tied_embeddings": false,
            "max_position_embeddings": 1024,
            "hybrid_layer_pattern": "M-*E",
            "squared_relu_tanh_clamp_scale": 16.0,
            "gdp": {{
                "n_qk_heads": {n_qk_heads},
                "n_v_heads": {n_v_heads},
                "qk_head_dim": {qk_hd},
                "v_head_dim": {v_hd},
                "conv_kernel_size": {conv_k},
                "num_householder": {n_hh}
            }},
            "dsa": {{
                "n_heads": {idx_heads},
                "head_dim": {idx_dim},
                "topk": {dsa_topk},
                "norm_eps": 1e-6,
                "fp8_kv_cache": false
            }},
            "moe": {{
                "num_experts": {num_experts},
                "num_experts_per_tok": {moe_topk},
                "expert_latent_dim": {latent_dim},
                "expert_hidden_dim": {exp_hidden},
                "num_shared_experts": 1,
                "routed_scale": 1.0,
                "router_bias_space": "score"
            }},
            "residual": {{
                "wide_residual": {{
                    "num_residuals": {streams},
                    "retention": {{ "max_forget": 0.1 }}
                }}
            }}
        }}"#
    );
    fs::write(dir.join("params.json"), params).expect("write mistral5 params.json");

    let mut rng = Rng(0x5555_6666_7777_8888);
    let mut tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();

    push_bf16(
        &mut tensors,
        "embed_tokens.weight".to_owned(),
        vec![vocab, h],
        rand_bf16_matrix(&mut rng, vocab, h, 0.4),
    );
    push_f32(
        &mut tensors,
        "wide_residual_readout.read_logit".to_owned(),
        vec![streams],
        vec![0.4, 0.1, -0.3],
    );
    push_bf16(
        &mut tensors,
        "norm.weight".to_owned(),
        vec![h],
        rand_norm_bf16(&mut rng, h, 1.0, 0.1),
    );
    push_bf16(
        &mut tensors,
        "lm_head.weight".to_owned(),
        vec![vocab, h],
        rand_bf16_matrix(&mut rng, vocab, h, 0.35 / (h as f32).sqrt()),
    );

    let s_h = 0.3 / (h as f32).sqrt();
    let s_lat = 0.3 / (latent_dim as f32).sqrt();
    let s_exp = 0.3 / (exp_hidden as f32).sqrt();

    // Block 0: GDP mixer + Dense ClampedRelu2 FFN
    {
        let p = "blocks.0.";
        push_f32(
            &mut tensors,
            format!("{p}attention_wide_residual.read_logit"),
            vec![streams],
            vec![0.3, -0.2, 0.5],
        );
        push_f32(
            &mut tensors,
            format!("{p}attention_wide_residual.write_logit"),
            vec![streams],
            vec![0.2, 0.6, -0.4],
        );
        push_f32(
            &mut tensors,
            format!("{p}attention_wide_residual.retention_logit"),
            vec![streams],
            vec![2.0, 1.2, 0.5],
        );
        push_bf16(
            &mut tensors,
            format!("{p}input_layernorm.weight"),
            vec![h],
            rand_norm_bf16(&mut rng, h, 1.0, 0.1),
        );
        let q_dim = n_qk_heads * qk_hd;
        let k_dim = n_qk_heads * n_hh * qk_hd;
        let v_dim = n_v_heads * n_hh * v_hd;
        let out_dim = n_v_heads * v_hd;
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.wq.weight"),
            vec![q_dim, h],
            rand_bf16_matrix(&mut rng, q_dim, h, s_h),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.wk.weight"),
            vec![k_dim, h],
            rand_bf16_matrix(&mut rng, k_dim, h, s_h),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.wv.weight"),
            vec![v_dim, h],
            rand_bf16_matrix(&mut rng, v_dim, h, s_h),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.wo_gate.weight"),
            vec![out_dim, h],
            rand_bf16_matrix(&mut rng, out_dim, h, s_h),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.w_decay.weight"),
            vec![n_v_heads, h],
            rand_bf16_matrix(&mut rng, n_v_heads, h, s_h),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.w_beta.weight"),
            vec![n_v_heads * n_hh, h],
            rand_bf16_matrix(&mut rng, n_v_heads * n_hh, h, s_h),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.q_conv1d.weight"),
            vec![q_dim, conv_k],
            rand_bf16_matrix(&mut rng, q_dim, conv_k, 0.25),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.k_conv1d.weight"),
            vec![k_dim, conv_k],
            rand_bf16_matrix(&mut rng, k_dim, conv_k, 0.25),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.v_conv1d.weight"),
            vec![v_dim, conv_k],
            rand_bf16_matrix(&mut rng, v_dim, conv_k, 0.25),
        );
        push_f32(
            &mut tensors,
            format!("{p}self_attn.A_log"),
            vec![n_v_heads],
            vec![-0.4, 0.2],
        );
        push_f32(
            &mut tensors,
            format!("{p}self_attn.dt_bias"),
            vec![n_v_heads],
            vec![0.1, -0.2],
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.o_norm.weight"),
            vec![out_dim],
            rand_norm_bf16(&mut rng, out_dim, 1.0, 0.1),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.o_proj.weight"),
            vec![h, out_dim],
            rand_bf16_matrix(&mut rng, h, out_dim, 0.3 / (out_dim as f32).sqrt()),
        );
        push_f32(
            &mut tensors,
            format!("{p}ffn_wide_residual.read_logit"),
            vec![streams],
            vec![-0.1, 0.4, 0.2],
        );
        push_f32(
            &mut tensors,
            format!("{p}ffn_wide_residual.write_logit"),
            vec![streams],
            vec![0.5, -0.3, 0.1],
        );
        push_f32(
            &mut tensors,
            format!("{p}ffn_wide_residual.retention_logit"),
            vec![streams],
            vec![1.5, 2.2, 0.8],
        );
        push_bf16(
            &mut tensors,
            format!("{p}post_attention_layernorm.weight"),
            vec![h],
            rand_norm_bf16(&mut rng, h, 1.0, 0.1),
        );
        push_bf16(
            &mut tensors,
            format!("{p}mlp.w1.weight"),
            vec![dense_inter, h],
            rand_bf16_matrix(&mut rng, dense_inter, h, s_h),
        );
        push_bf16(
            &mut tensors,
            format!("{p}mlp.w2.weight"),
            vec![h, dense_inter],
            rand_bf16_matrix(&mut rng, h, dense_inter, 0.3 / (dense_inter as f32).sqrt()),
        );
    }

    // Block 1: DSA sparse MQA (with indexer) + Latent Shortcut MoE (ClampedRelu2) + shared expert
    {
        let p = "blocks.1.";
        push_f32(
            &mut tensors,
            format!("{p}attention_wide_residual.read_logit"),
            vec![streams],
            vec![0.6, -0.1, 0.2],
        );
        push_f32(
            &mut tensors,
            format!("{p}attention_wide_residual.write_logit"),
            vec![streams],
            vec![-0.2, 0.4, 0.7],
        );
        push_f32(
            &mut tensors,
            format!("{p}attention_wide_residual.retention_logit"),
            vec![streams],
            vec![1.8, 1.0, 2.4],
        );
        push_bf16(
            &mut tensors,
            format!("{p}input_layernorm.weight"),
            vec![h],
            rand_norm_bf16(&mut rng, h, 1.0, 0.1),
        );
        let q_w = dsa_n_heads * dsa_hd;
        let kv_w = dsa_n_kv * dsa_hd;
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.wq.weight"),
            vec![q_w, h],
            rand_bf16_matrix(&mut rng, q_w, h, s_h),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.wk.weight"),
            vec![kv_w, h],
            rand_bf16_matrix(&mut rng, kv_w, h, s_h),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.wv.weight"),
            vec![kv_w, h],
            rand_bf16_matrix(&mut rng, kv_w, h, s_h),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.o_proj.weight"),
            vec![h, q_w],
            rand_bf16_matrix(&mut rng, h, q_w, 0.3 / (q_w as f32).sqrt()),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.indexer.q_input_norm.weight"),
            vec![h],
            rand_norm_bf16(&mut rng, h, 1.0, 0.1),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.indexer.q_input_norm.bias"),
            vec![h],
            rand_norm_bf16(&mut rng, h, 0.0, 0.05),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.indexer.wq_b.weight"),
            vec![idx_heads * idx_dim, h],
            rand_bf16_matrix(&mut rng, idx_heads * idx_dim, h, s_h),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.indexer.wk.weight"),
            vec![idx_dim, h],
            rand_bf16_matrix(&mut rng, idx_dim, h, s_h),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.indexer.weights_proj.weight"),
            vec![idx_heads, h],
            rand_bf16_matrix(&mut rng, idx_heads, h, s_h),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.indexer.k_norm.weight"),
            vec![idx_dim],
            rand_norm_bf16(&mut rng, idx_dim, 1.0, 0.1),
        );
        push_bf16(
            &mut tensors,
            format!("{p}self_attn.indexer.k_norm.bias"),
            vec![idx_dim],
            rand_norm_bf16(&mut rng, idx_dim, 0.0, 0.05),
        );
        push_f32(
            &mut tensors,
            format!("{p}ffn_wide_residual.read_logit"),
            vec![streams],
            vec![0.1, 0.5, -0.2],
        );
        push_f32(
            &mut tensors,
            format!("{p}ffn_wide_residual.write_logit"),
            vec![streams],
            vec![0.4, 0.1, 0.6],
        );
        push_f32(
            &mut tensors,
            format!("{p}ffn_wide_residual.retention_logit"),
            vec![streams],
            vec![2.1, 1.6, 1.1],
        );
        push_bf16(
            &mut tensors,
            format!("{p}post_attention_layernorm.weight"),
            vec![h],
            rand_norm_bf16(&mut rng, h, 1.0, 0.1),
        );
        push_f32(
            &mut tensors,
            format!("{p}mlp.shortcut_wide_residual.read_logit"),
            vec![streams],
            vec![-0.3, 0.7, 0.2],
        );
        push_bf16(
            &mut tensors,
            format!("{p}mlp.shortcut_norm.weight"),
            vec![h],
            rand_norm_bf16(&mut rng, h, 1.0, 0.1),
        );
        push_bf16(
            &mut tensors,
            format!("{p}mlp.gate.weight"),
            vec![num_experts, h],
            rand_bf16_matrix(&mut rng, num_experts, h, 0.4),
        );
        push_f32(
            &mut tensors,
            format!("{p}mlp.router_biases"),
            vec![num_experts],
            vec![0.05, -0.02, 0.03, -0.04],
        );
        push_bf16(
            &mut tensors,
            format!("{p}mlp.routed_expert_down_proj.weight"),
            vec![latent_dim, h],
            rand_bf16_matrix(&mut rng, latent_dim, h, s_h),
        );
        push_bf16(
            &mut tensors,
            format!("{p}mlp.routed_expert_norm.weight"),
            vec![latent_dim],
            rand_norm_bf16(&mut rng, latent_dim, 1.0, 0.1),
        );
        push_bf16(
            &mut tensors,
            format!("{p}mlp.routed_expert_up_proj.weight"),
            vec![h, latent_dim],
            rand_bf16_matrix(&mut rng, h, latent_dim, s_lat),
        );
        for e in 0..num_experts {
            push_bf16(
                &mut tensors,
                format!("{p}mlp.experts.{e}.w1.weight"),
                vec![exp_hidden, latent_dim],
                rand_bf16_matrix(&mut rng, exp_hidden, latent_dim, s_lat),
            );
            push_bf16(
                &mut tensors,
                format!("{p}mlp.experts.{e}.w2.weight"),
                vec![latent_dim, exp_hidden],
                rand_bf16_matrix(&mut rng, latent_dim, exp_hidden, s_exp),
            );
        }
        push_bf16(
            &mut tensors,
            format!("{p}mlp.shared_experts.w1.weight"),
            vec![exp_hidden, h],
            rand_bf16_matrix(&mut rng, exp_hidden, h, s_h),
        );
        push_bf16(
            &mut tensors,
            format!("{p}mlp.shared_experts.w2.weight"),
            vec![h, exp_hidden],
            rand_bf16_matrix(&mut rng, h, exp_hidden, s_exp),
        );
    }

    write_safetensors(dir, &tensors);
}

#[test]
fn simulator_mistral5_wide_gdp_dsa_latent_moe_parity_snapshot_batch_and_rollback() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_mistral5_sim_ckpt(dir.path());

    let spec = DecoderArchSpec::from_hf_config_json(dir.path()).expect("parse mistral5 spec");
    assert_eq!(spec.arch_name, "mistral5");
    assert_eq!(spec.residual_streams, 3);
    assert_eq!(spec.layers.len(), 2);
    assert!(matches!(spec.layers[0].mixer, MixerSpec::Gdp { .. }));
    assert!(matches!(spec.layers[1].mixer, MixerSpec::SparseAttn { .. }));
    assert!(spec.has_moe());
    assert!(spec.is_generic_decoder_supported());

    // Prompt length 7 > topk=4 so both dense and lightning-indexer sparse DSA paths execute!
    let prompt = [1u32, 6, 11, 17, 23, 29, 35];
    let slot_a = [2u32, 8, 14, 20, 26, 32];
    let slot_b = [4u32, 10, 16, 22, 28, 34, 40];

    let mut cpu = GenericCpuDecoderModel::load(dir.path(), 128, 2).expect("load mistral5 CPU");
    let (ref_logits, ref_tokens) = capture_cpu_oracle(&mut cpu, &prompt, 5);
    verify_backend_suite(
        "mistral5/RustCpu",
        &mut cpu,
        &prompt,
        &slot_a,
        &slot_b,
        &ref_logits,
        &ref_tokens,
        1e-5,
        3,
        None,
    );

    #[cfg(target_os = "macos")]
    {
        let mut metal =
            siphon_runtime::decoder_engine::GenericMetalDecoderModel::load(dir.path(), 128, 2)
                .expect("load mistral5 Metal");
        verify_backend_suite(
            "mistral5/Metal",
            &mut metal,
            &prompt,
            &slot_a,
            &slot_b,
            &ref_logits,
            &ref_tokens,
            5e-2,
            3,
            None,
        );
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if cuda_available() {
        let mut cuda =
            siphon_runtime::decoder_engine::GenericCudaDecoderModel::load(dir.path(), 128, 2)
                .expect("load mistral5 CUDA");
        verify_backend_suite(
            "mistral5/CUDA",
            &mut cuda,
            &prompt,
            &slot_a,
            &slot_b,
            &ref_logits,
            &ref_tokens,
            5e-2,
            3,
            None,
        );
    }
}

/// Writes a synthetic on-disk 4-layer DeepSeek-V4.1 checkpoint (`config.json` +
/// `model.safetensors`) exercising SWA (`compress_ratio=0`), `r=2` compressed DSA + KV-source
/// sharing, `r=1` compressed DSA + 2-level candidate blocks, 4-stream mHC Sinkhorn-Knopp
/// residuals, and NVFP4 ClippedSwiGLU MoE + shared expert (`dim=64`, `vocab=128`).
#[expect(
    clippy::too_many_lines,
    reason = "constructs complete 4-layer DeepSeek-V4.1 config.json + safetensors fixture"
)]
fn write_deepseek_v41_sim_ckpt(dir: &Path) {
    use siphon_runtime::dsv41::{
        Dsv41Config, Dsv41ExpertWeight, Dsv41LinearWeight, Dsv41ModelWeights, Dsv41RopeScaling,
        Dsv41ScoringFunc,
        weights::{Dsv41HcWeights, quantize_linear_to_nvfp4},
    };

    fn enc_f32(xs: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 4);
        for &v in xs {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn enc_u16(xs: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 2);
        for &v in xs {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn push_linear(
        ts: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        w: &Dsv41LinearWeight,
    ) {
        match w {
            Dsv41LinearWeight::Bf16 {
                data,
                out_dim,
                in_dim,
            } => ts.push((
                format!("{prefix}.weight"),
                Dtype::BF16,
                vec![*out_dim, *in_dim],
                enc_u16(data),
            )),
            Dsv41LinearWeight::Fp32 {
                data,
                out_dim,
                in_dim,
            } => ts.push((
                format!("{prefix}.weight"),
                Dtype::F32,
                vec![*out_dim, *in_dim],
                enc_f32(data),
            )),
            other => {
                panic!("unexpected linear weight variant in synthetic dsv41 fixture: {other:?}")
            }
        }
    }

    fn push_hc(
        ts: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        hc: &Dsv41HcWeights,
    ) {
        ts.push((
            format!("{prefix}_fn"),
            Dtype::F32,
            vec![hc.fn_w.len() / hc.base.len(), hc.base.len()],
            enc_f32(&hc.fn_w),
        ));
        ts.push((
            format!("{prefix}_base"),
            Dtype::F32,
            vec![hc.base.len()],
            enc_f32(&hc.base),
        ));
        ts.push((
            format!("{prefix}_scale"),
            Dtype::F32,
            vec![3],
            enc_f32(&hc.scale),
        ));
    }

    fn push_nvfp4_experts(
        ts: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
        ffn_prefix: &str,
        proj: &str,
        ew: &Dsv41ExpertWeight,
    ) {
        let Dsv41ExpertWeight::Bf16 {
            data,
            num_experts,
            out_dim,
            in_dim,
        } = ew
        else {
            unreachable!("expected synthetic Bf16 expert weight");
        };
        let exp_elems = out_dim * in_dim;
        for e in 0..*num_experts {
            let lin = Dsv41LinearWeight::Bf16 {
                data: data[e * exp_elems..(e + 1) * exp_elems].to_vec(),
                out_dim: *out_dim,
                in_dim: *in_dim,
            };
            let Dsv41LinearWeight::Nvfp4 {
                weight, scale, gs2, ..
            } = quantize_linear_to_nvfp4(&lin).expect("quantize synthetic dsv41 expert")
            else {
                unreachable!();
            };
            ts.push((
                format!("{ffn_prefix}.experts.{e}.{proj}.weight"),
                Dtype::U8,
                vec![*out_dim, *in_dim / 2],
                weight,
            ));
            ts.push((
                format!("{ffn_prefix}.experts.{e}.{proj}.weight_scale"),
                Dtype::F8_E4M3,
                vec![*out_dim, *in_dim / 16],
                scale,
            ));
            ts.push((
                format!("{ffn_prefix}.experts.{e}.{proj}.weight_scale_2"),
                Dtype::F32,
                vec![],
                gs2.to_le_bytes().to_vec(),
            ));
        }
    }

    let cfg = Dsv41Config {
        vocab_size: 128,
        bos_token_id: 0,
        eos_token_id: 1,
        pad_token_id: 2,
        image_token_id: 127,
        hidden_size: 64,
        moe_intermediate_size: 64,
        num_hidden_layers: 4,
        num_nextn_predict_layers: 0,
        num_attention_heads: 4,
        head_dim: 32,
        qk_rope_head_dim: 8,
        q_lora_rank: 16,
        o_lora_rank: 16,
        o_groups: 2,
        rms_norm_eps: 1e-6,
        max_position_embeddings: 4096,
        sliding_window: 6,
        compress_ratios: vec![0, 2, 2, 1],
        kv_source_layer_ids: vec![1, 3],
        index_source_layer_ids: vec![1, 3],
        rope_theta: 10_000.0,
        compress_rope_theta: 160_000.0,
        rope_scaling: Dsv41RopeScaling {
            original_max_position_embeddings: 65_536,
            factor: 16.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        },
        index_n_heads: 4,
        index_head_dim: 16,
        index_topk: 4,
        candidate_source_layer_id: Some(1),
        candidate_topk_blocks: 2,
        candidate_block_size: 2,
        hc_mult: 4,
        hc_sinkhorn_iters: 20,
        hc_eps: 1e-6,
        n_routed_experts: 4,
        n_shared_experts: 1,
        num_experts_per_tok: 2,
        scoring_func: Dsv41ScoringFunc::SqrtSoftplus,
        gate_temp: 1.0,
        norm_topk_prob: true,
        routed_scaling_factor: 1.5,
        swiglu_limit: 10.0,
        engram_layer_ids: Vec::new(),
        engram_num_embeddings: Vec::new(),
        engram_max_ngram_size: 4,
        engram_vocab_size: 0,
        engram_n_heads: 0,
        engram_head_dim: 0,
        engram_pad_token_id: 2,
        engram_compressed_vocab_size: 0,
        dspark_block_size: 0,
        dspark_noise_token_id: 126,
        dspark_target_layer_ids: Vec::new(),
        dspark_markov_rank: 16,
        dspark_n_routed_experts: 0,
        dspark_num_experts_per_tok: 0,
    };

    let mut cfg_val = serde_json::to_value(&cfg).expect("serialize Dsv41Config");
    if let Some(obj) = cfg_val.as_object_mut() {
        obj.insert(
            "model_type".to_owned(),
            serde_json::Value::String("deepseek_v41".to_owned()),
        );
        obj.insert(
            "architectures".to_owned(),
            serde_json::json!(["DeepseekV41ForCausalLM"]),
        );
    }
    fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg_val).expect("pretty config.json"),
    )
    .expect("write dsv41 config.json");

    let mut synth = Dsv41ModelWeights::new_synthetic(&cfg, 0xD541_7001);
    for (li, lw) in synth.layers.iter_mut().enumerate() {
        let ne = lw.ffn.gate_bias.len();
        for (ei, b) in lw.ffn.gate_bias.iter_mut().enumerate() {
            *b += 1.0 * (((li * 3 + ei) % ne) as f32);
        }
    }

    let mut tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    push_linear(&mut tensors, "embed", synth.embed.as_ref().expect("embed"));
    for lw in &synth.layers {
        let p = format!("layers.{}", lw.layer_id);
        tensors.push((
            format!("{p}.attn_norm.weight"),
            Dtype::F32,
            vec![lw.attn_norm.len()],
            enc_f32(&lw.attn_norm),
        ));
        tensors.push((
            format!("{p}.ffn_norm.weight"),
            Dtype::F32,
            vec![lw.ffn_norm.len()],
            enc_f32(&lw.ffn_norm),
        ));
        push_hc(&mut tensors, &format!("{p}.hc_attn"), &lw.hc_attn);
        push_hc(&mut tensors, &format!("{p}.hc_ffn"), &lw.hc_ffn);

        let ap = format!("{p}.attn");
        tensors.push((
            format!("{ap}.attn_sink"),
            Dtype::F32,
            vec![lw.attn.attn_sink.len()],
            enc_f32(&lw.attn.attn_sink),
        ));
        push_linear(&mut tensors, &format!("{ap}.wq_a"), &lw.attn.wq_a);
        tensors.push((
            format!("{ap}.q_norm.weight"),
            Dtype::F32,
            vec![lw.attn.q_norm.len()],
            enc_f32(&lw.attn.q_norm),
        ));
        push_linear(&mut tensors, &format!("{ap}.wq_b"), &lw.attn.wq_b);
        push_linear(&mut tensors, &format!("{ap}.wkv"), &lw.attn.wkv);
        tensors.push((
            format!("{ap}.kv_norm.weight"),
            Dtype::F32,
            vec![lw.attn.kv_norm.len()],
            enc_f32(&lw.attn.kv_norm),
        ));
        push_linear(&mut tensors, &format!("{ap}.wo_a"), &lw.attn.wo_a);
        push_linear(&mut tensors, &format!("{ap}.wo_b"), &lw.attn.wo_b);

        if let Some(ref c) = lw.attn.compressor {
            let cp = format!("{ap}.compressor");
            tensors.push((
                format!("{cp}.norm.weight"),
                Dtype::F32,
                vec![c.norm.len()],
                enc_f32(&c.norm),
            ));
            push_linear(&mut tensors, &format!("{cp}.wkv"), &c.wkv);
            if let Some(ref wg) = c.wgate {
                push_linear(&mut tensors, &format!("{cp}.wgate"), wg);
            }
        }
        if let Some(ref idx) = lw.attn.indexer {
            let ip = format!("{ap}.indexer");
            push_linear(&mut tensors, &format!("{ip}.wq_b"), &idx.wq_b);
            push_linear(
                &mut tensors,
                &format!("{ip}.weights_proj"),
                &idx.weights_proj,
            );
            if let Some(ref wk) = idx.wk {
                push_linear(&mut tensors, &format!("{ip}.wk"), wk);
            }
            if let Some(ref kn) = idx.k_norm {
                tensors.push((
                    format!("{ip}.k_norm.weight"),
                    Dtype::F32,
                    vec![kn.len()],
                    enc_f32(kn),
                ));
            }
        }

        let fp = format!("{p}.ffn");
        push_linear(&mut tensors, &format!("{fp}.gate"), &lw.ffn.gate_weight);
        tensors.push((
            format!("{fp}.gate.bias"),
            Dtype::F32,
            vec![lw.ffn.gate_bias.len()],
            enc_f32(&lw.ffn.gate_bias),
        ));
        push_linear(
            &mut tensors,
            &format!("{fp}.shared_experts.w1"),
            &lw.ffn.shared_w1,
        );
        push_linear(
            &mut tensors,
            &format!("{fp}.shared_experts.w2"),
            &lw.ffn.shared_w2,
        );
        push_linear(
            &mut tensors,
            &format!("{fp}.shared_experts.w3"),
            &lw.ffn.shared_w3,
        );
        push_nvfp4_experts(&mut tensors, &fp, "w1", &lw.ffn.experts_w1);
        push_nvfp4_experts(&mut tensors, &fp, "w2", &lw.ffn.experts_w2);
        push_nvfp4_experts(&mut tensors, &fp, "w3", &lw.ffn.experts_w3);
    }
    let norm = synth.norm.as_ref().expect("norm");
    tensors.push((
        "norm.weight".to_owned(),
        Dtype::F32,
        vec![norm.len()],
        enc_f32(norm),
    ));
    push_linear(&mut tensors, "head", synth.head.as_ref().expect("head"));

    write_safetensors(dir, &tensors);
}

fn verify_direct_multi_step_rollback<B: DecoderBackend>(
    label: &str,
    engine: &mut GenericDecoderEngine<B>,
    prompt: &[u32],
    cut: usize,
    tol: f32,
) {
    engine.reset_slot(0);
    let _ = engine.prefill(&prompt[..cut]).expect("clean prefill");
    let expected = engine.step(prompt[cut]).expect("clean step");
    engine.reset_slot(0);
    let _ = engine.prefill(&prompt[..cut]).expect("branch prefill");
    let _ = engine.step(99).expect("spec 1");
    let _ = engine.step(101).expect("spec 2");
    let _ = engine.step(103).expect("spec 3");
    engine.rollback_slot(0, cut).expect("direct rollback_slot");
    let rolled = engine.step(prompt[cut]).expect("post-rollback step");
    let diff = max_abs_diff(&expected, &rolled);
    assert!(
        diff < tol,
        "[{label}] direct multi-step rollback_slot diverged from clean run (max_diff={diff:.3e})"
    );
}

#[test]
fn simulator_deepseek_v41_mla_dsa_mhc_moe_parity_snapshot_batch_and_rollback() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_deepseek_v41_sim_ckpt(dir.path());

    let spec = DecoderArchSpec::from_hf_config_json(dir.path()).expect("parse deepseek_v41 spec");
    assert_eq!(spec.arch_name, "deepseek_v41");
    assert_eq!(spec.residual_streams, 4);
    assert_eq!(spec.layers.len(), 4);
    assert!(matches!(
        spec.layers[0].mixer,
        MixerSpec::GqaAttn {
            window: Some(6),
            ..
        }
    ));
    assert!(matches!(
        spec.layers[1].mixer,
        MixerSpec::SparseAttn {
            compress_ratio: 2,
            ..
        }
    ));
    assert_eq!(spec.layers[2].kv_source_layer, Some(1));
    assert!(matches!(
        spec.layers[3].mixer,
        MixerSpec::SparseAttn {
            compress_ratio: 1,
            ..
        }
    ));
    assert!(spec.has_moe());
    assert!(spec.is_generic_decoder_supported());

    // Prompt length 10 > sliding_window(6) AND > index_topk(4) so SWA wrap, r=2 compressor,
    // 2-level DSA candidate blocks, 4-stream mHC, and ClippedSwiGLU MoE all execute!
    let prompt = [1u32, 6, 11, 17, 23, 29, 35, 41, 47, 53];
    let slot_a = [2u32, 8, 14, 20, 26, 32, 38, 44];
    let slot_b = [4u32, 10, 16, 22, 28, 34, 40, 46, 52];

    let mut cpu = GenericCpuDecoderModel::load(dir.path(), 128, 2).expect("load deepseek_v41 CPU");
    let (ref_logits, ref_tokens) = capture_cpu_oracle(&mut cpu, &prompt, 5);
    verify_backend_suite(
        "deepseek_v41/RustCpu",
        &mut cpu,
        &prompt,
        &slot_a,
        &slot_b,
        &ref_logits,
        &ref_tokens,
        1e-5,
        5,
        None,
    );
    verify_direct_multi_step_rollback("deepseek_v41/RustCpu", &mut cpu, &prompt, 7, 1e-6);

    #[cfg(target_os = "macos")]
    {
        let mut metal =
            siphon_runtime::decoder_engine::GenericMetalDecoderModel::load(dir.path(), 128, 2)
                .expect("load deepseek_v41 Metal");
        assert_eq!(metal.backend().backend_name(), "generic_decoder_metal");
        verify_backend_suite(
            "deepseek_v41/Metal",
            &mut metal,
            &prompt,
            &slot_a,
            &slot_b,
            &ref_logits,
            &ref_tokens,
            8e-2,
            5,
            None,
        );
        verify_direct_multi_step_rollback("deepseek_v41/Metal", &mut metal, &prompt, 7, 1e-5);
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if cuda_available() {
        let mut cuda =
            siphon_runtime::decoder_engine::GenericCudaDecoderModel::load(dir.path(), 128, 2)
                .expect("load deepseek_v41 CUDA");
        assert_eq!(cuda.backend().backend_name(), "generic_decoder_cuda");
        verify_backend_suite(
            "deepseek_v41/CUDA",
            &mut cuda,
            &prompt,
            &slot_a,
            &slot_b,
            &ref_logits,
            &ref_tokens,
            8e-2,
            5,
            None,
        );
        verify_direct_multi_step_rollback("deepseek_v41/CUDA", &mut cuda, &prompt, 7, 1e-5);
    }
}

/// Verifies `DFly2.1` speculative draft + target verify + lossless rollback equivalence against
/// plain autoregressive greedy decode, and returns the first draft round's `Dfly2DraftOutput`
/// for cross-backend numerical parity checks.
fn verify_dfly2_greedy_equivalence<B: DecoderBackend>(
    label: &str,
    model: &mut GenericDecoderEngine<B>,
    prompt: &[u32],
    ref_tokens: &[u32],
    cpu_oracle: &mut GenericCpuDecoderModel,
) -> Dfly2DraftOutput {
    assert!(
        model.has_dfly2(),
        "[{label}] expected attached DFly2.1 drafter"
    );
    model.reset();
    let logits = model.prefill(prompt).expect("dfly2 prefill");
    let first = argmax_f32(&logits);
    assert_eq!(first, ref_tokens[0], "[{label}] first token mismatch");

    let mut emitted = vec![first];
    let mut anchor = first;
    let mut first_draft: Option<Dfly2DraftOutput> = None;
    let mut rounds = 0usize;
    while emitted.len() < ref_tokens.len() {
        let (res, draft) = model.step_dfly2_greedy(anchor).expect("step_dfly2_greedy");
        assert!(
            !res.emitted.is_empty(),
            "[{label}] DFly2.1 round must emit at least one token"
        );
        assert!(
            draft
                .confidences
                .iter()
                .all(|&c| c.is_finite() && (0.0..=1.0).contains(&c)),
            "[{label}] DFly2.1 confidences out of [0, 1]: {:?}",
            draft.confidences
        );
        assert!(
            draft.draft_logits.iter().all(|v| v.is_finite()),
            "[{label}] DFly2.1 draft logits contain non-finite values"
        );
        if first_draft.is_none() {
            first_draft = Some(draft);
        }
        rounds += 1;
        for tok in res.emitted {
            emitted.push(tok);
            anchor = tok;
            if emitted.len() == ref_tokens.len() {
                break;
            }
        }
    }
    assert!(rounds >= 2, "[{label}] expected >= 2 DFly2.1 rounds");

    // Verify every emitted token against the RustCpu oracle along the emitted trajectory.
    cpu_oracle.reset();
    let mut oracle_logits = cpu_oracle.prefill(prompt).expect("oracle prefill");
    for (step_idx, &got_tok) in emitted.iter().enumerate() {
        let want_tok = argmax_f32(&oracle_logits);
        let gap = oracle_logits[want_tok as usize] - oracle_logits[got_tok as usize];
        assert!(
            got_tok == want_tok || gap <= 5e-3,
            "[{label}] DFly2.1 emitted token {got_tok} at step {step_idx}, oracle argmax={want_tok} (gap={gap:.5})"
        );
        if step_idx + 1 < emitted.len() {
            oracle_logits = cpu_oracle.step(got_tok).expect("oracle step");
        }
    }

    // Same-path reproducibility across multi-round rollback.
    model.reset();
    let first2 = argmax_f32(&model.prefill(prompt).expect("dfly2 repeat prefill"));
    let mut emitted2 = vec![first2];
    let mut anchor2 = first2;
    while emitted2.len() < ref_tokens.len() {
        let (res, _) = model
            .step_dfly2_greedy(anchor2)
            .expect("step_dfly2_greedy repeat");
        for tok in res.emitted {
            emitted2.push(tok);
            anchor2 = tok;
            if emitted2.len() == ref_tokens.len() {
                break;
            }
        }
    }
    assert_eq!(
        emitted2, emitted,
        "[{label}] DFly2.1 multi-round replay was not reproducible"
    );
    first_draft.expect("captured first DFly2.1 draft output")
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Tier-2 simulator covering full 42L config parse, mini Hy4.1-flash-INT4 multi-backend parity, prefix cache, batch isolation, rollback, and DFly2.1 speculative equivalence"
)]
fn simulator_hy41_flash_int4_and_dfly21_parity_prefix_batch_rollback() {
    // 1. Validate realistic full 42-layer `tencent/Hy4.1-flash-INT4` + `DFly2.1` HF config parsing.
    let full_42l_cfg = r#"{
        "model_type": "hy_v4_flash",
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "text_config": {
            "model_type": "hy_v4_flash_text",
            "hidden_size": 4096,
            "vocab_size": 128000,
            "num_hidden_layers": 42,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "hc_mult": 4,
            "hc_eps": 1e-6,
            "hc_magnitude": 2.0,
            "num_attention_heads": 32,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "sliding_window": 512,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_kpool": 4,
            "index_topk": 512,
            "intermediate_size": 12288,
            "first_k_dense_replace": 1,
            "moe_hidden_size": 1024,
            "moe_intermediate_size": 512,
            "n_shared_experts": 1,
            "shared_expert_intermediate_size": 1024,
            "num_local_experts": 512,
            "num_experts_per_tok": 16,
            "n_group": 8,
            "topk_group": 4,
            "norm_topk_prob": true,
            "routed_scaling_factor": 2.5,
            "swiglu_limit": 10.0,
            "ple_layer_ids": [2, 12, 22, 32]
        },
        "dfly_config": {
            "block_size": 6,
            "num_hidden_layers": 5,
            "dfly_target_kv_layers": [25, 29, 33, 37, 41],
            "index_topk": 512
        }
    }"#;
    let full_spec =
        DecoderArchSpec::from_hf_config_str(full_42l_cfg).expect("parse 42L hy_v4_flash");
    assert_eq!(full_spec.arch_name, "hy_v4_flash");
    assert_eq!(full_spec.layers.len(), 42);
    assert_eq!(full_spec.residual_streams, 4);
    assert!(matches!(
        full_spec.residual,
        ResidualSpec::Ihc { streams: 4, .. }
    ));
    assert_eq!(full_spec.embed.per_layer_embed_layers, vec![1, 11, 21, 31]);
    assert!(matches!(
        full_spec.speculator,
        SpeculatorSpec::DFly2 {
            block_size: 6,
            num_layers: 5,
            ref target_kv_layers,
            ..
        } if target_kv_layers == &[25, 29, 33, 37, 41]
    ));
    assert!(full_spec.is_generic_decoder_supported());
    let mc = ModelConfig::from_json_str(full_42l_cfg).expect("ModelConfig parse hy_v4_flash");
    assert!(mc.capabilities().serve_cuda);
    assert!(mc.capabilities().serve_metal);
    assert!(mc.capabilities().serve_cpu);
    assert!(mc.capabilities().serve_vulkan);
    assert!(mc.capabilities().dflash2);

    // 2. Write real on-disk synthetic mini-Hy4.1-flash-INT4 + DFly2.1 checkpoints.
    let target_dir = tempfile::tempdir().expect("hy41 target tempdir");
    let dfly_dir = tempfile::tempdir().expect("dfly2 tempdir");
    common::hy41_sim::write_hy41_flash_int4_and_dfly21_ckpts(target_dir.path(), dfly_dir.path());

    let spec = DecoderArchSpec::from_hf_config_json(target_dir.path()).expect("parse mini hy41");
    assert_eq!(spec.arch_name, "hy_v4_flash");
    assert_eq!(spec.layers.len(), 4);
    assert!(spec.is_generic_decoder_supported());
    assert!(matches!(
        spec.layers[0].mixer,
        MixerSpec::Mla {
            window: Some(6),
            indexer: None,
            output_gate: true,
            learnable_sink: true,
            ..
        }
    ));
    assert!(matches!(
        spec.layers[1].mixer,
        MixerSpec::Mla {
            window: None,
            indexer: Some(_),
            output_gate: true,
            learnable_sink: true,
            ..
        }
    ));
    let shard = ShardIndex::open(target_dir.path()).expect("open mini hy41 shard");
    assert_eq!(
        shard.detect_quant_format("model.layers.0.self_attn.q_a_proj"),
        Some(LinearQuantFormat::Fp8B128)
    );
    assert_eq!(
        shard.detect_quant_format("model.layers.0.self_attn.q_b_proj"),
        Some(LinearQuantFormat::Int4G128)
    );
    assert!(Dfly2Spec::is_dfly2_dir(dfly_dir.path()));

    // Prompt length 12 (> sliding_window=6, >= 3 full 4x indexer groups, > index_topk=8)
    // exercises SWA, 4x gated key pooler, top-K group selection, iHC, FP8-B128, INT4-G128,
    // and 3D stacked INT4-G128 LatentMoE.
    let prompt = [2u32, 7, 13, 19, 25, 31, 37, 43, 49, 55, 61, 67];
    let slot_a = [3u32, 11, 17, 23, 29, 35, 41, 47, 53];
    let slot_b = [5u32, 12, 20, 28, 36, 44, 52, 60, 68, 76];

    // 3. RustCpu reference oracle: parity, prefix cache + negative control, batch isolation, rollback.
    let mut cpu = GenericCpuDecoderModel::load(target_dir.path(), 128, 2).expect("load hy41 CPU");
    let (ref_logits, ref_tokens) = capture_cpu_oracle(&mut cpu, &prompt, 6);
    verify_backend_suite(
        "hy_v4_flash/RustCpu",
        &mut cpu,
        &prompt,
        &slot_a,
        &slot_b,
        &ref_logits,
        &ref_tokens,
        1e-5,
        7,
        None,
    );
    verify_direct_multi_step_rollback("hy_v4_flash/RustCpu", &mut cpu, &prompt, 9, 1e-6);

    // 4. RustCpu DFly2.1 speculative equivalence.
    let cpu_df_opts = DecoderLoadOptions::bf16(128, 1).with_dflash(Some(dfly_dir.path()));
    let mut cpu_df = GenericCpuDecoderModel::load_with_options(target_dir.path(), cpu_df_opts)
        .expect("load hy41+DFly2.1 CPU");
    let cpu_draft = verify_dfly2_greedy_equivalence(
        "hy_v4_flash+DFly2.1/RustCpu",
        &mut cpu_df,
        &prompt,
        &ref_tokens,
        &mut cpu,
    );

    // 5. Apple Silicon Metal 4 GPU parity + DFly2.1 GPU vs CPU numerical parity.
    #[cfg(target_os = "macos")]
    {
        let mut metal = siphon_runtime::decoder_engine::GenericMetalDecoderModel::load(
            target_dir.path(),
            128,
            2,
        )
        .expect("load hy41 Metal");
        verify_backend_suite(
            "hy_v4_flash/Metal",
            &mut metal,
            &prompt,
            &slot_a,
            &slot_b,
            &ref_logits,
            &ref_tokens,
            8e-2,
            7,
            None,
        );
        verify_direct_multi_step_rollback("hy_v4_flash/Metal", &mut metal, &prompt, 9, 1e-4);

        let df_opts = DecoderLoadOptions::bf16(128, 1).with_dflash(Some(dfly_dir.path()));
        let mut metal_df =
            siphon_runtime::decoder_engine::GenericMetalDecoderModel::load_with_options(
                target_dir.path(),
                df_opts,
            )
            .expect("load hy41+DFly2.1 Metal");
        let metal_draft = verify_dfly2_greedy_equivalence(
            "hy_v4_flash+DFly2.1/Metal",
            &mut metal_df,
            &prompt,
            &ref_tokens,
            &mut cpu,
        );
        let logit_diff = max_abs_diff(&cpu_draft.draft_logits, &metal_draft.draft_logits);
        let conf_diff = max_abs_diff(&cpu_draft.confidences, &metal_draft.confidences);
        assert!(
            logit_diff < 8e-2,
            "[hy_v4_flash+DFly2.1/Metal] draft logits diverged from CPU (max_diff={logit_diff:.5})"
        );
        assert!(
            conf_diff < 5e-2,
            "[hy_v4_flash+DFly2.1/Metal] confidence head diverged from CPU (max_diff={conf_diff:.5})"
        );
    }

    // 6. NVIDIA CUDA GPU parity + DFly2.1 GPU vs CPU numerical parity on Linux/Windows.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if cuda_available() {
        let mut cuda = siphon_runtime::decoder_engine::GenericCudaDecoderModel::load(
            target_dir.path(),
            128,
            2,
        )
        .expect("load hy41 CUDA");
        verify_backend_suite(
            "hy_v4_flash/CUDA",
            &mut cuda,
            &prompt,
            &slot_a,
            &slot_b,
            &ref_logits,
            &ref_tokens,
            8e-2,
            7,
            None,
        );
        verify_direct_multi_step_rollback("hy_v4_flash/CUDA", &mut cuda, &prompt, 9, 1e-4);

        let df_opts = DecoderLoadOptions::bf16(128, 1).with_dflash(Some(dfly_dir.path()));
        let mut cuda_df =
            siphon_runtime::decoder_engine::GenericCudaDecoderModel::load_with_options(
                target_dir.path(),
                df_opts,
            )
            .expect("load hy41+DFly2.1 CUDA");
        let cuda_draft = verify_dfly2_greedy_equivalence(
            "hy_v4_flash+DFly2.1/CUDA",
            &mut cuda_df,
            &prompt,
            &ref_tokens,
            &mut cpu,
        );
        let logit_diff = max_abs_diff(&cpu_draft.draft_logits, &cuda_draft.draft_logits);
        let conf_diff = max_abs_diff(&cpu_draft.confidences, &cuda_draft.confidences);
        assert!(
            logit_diff < 8e-2,
            "[hy_v4_flash+DFly2.1/CUDA] draft logits diverged from CPU (max_diff={logit_diff:.5})"
        );
        assert!(
            conf_diff < 5e-2,
            "[hy_v4_flash+DFly2.1/CUDA] confidence head diverged from CPU (max_diff={conf_diff:.5})"
        );
    }
}

/// Verifies bundled `Hy4.1-flash` `DFly2.1` (`fuse012` + `low_rank_lc` + `confidence_head_with_lc`
/// + `sample_from_anchor` + `own_lm_head` + `causal_block=true`) across:
/// - Zero-sync GPU kernels (`DflyMtpSlotAddBf16`, `DflyBuildDraftIdxI32`, `DflyLcAddArgmaxConfBf16`)
/// - CPU vs Metal/CUDA numerical parity on greedy AND coupled stochastic (`temp=0.7`) drafts
/// - Unified `SpecSession<GenericDecoderEngine, Dfly2EngineDrafter>` & `BatchModel::spec_step_solo`
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end bundled Hy4.1-flash DFly2.1 simulator across CPU, Metal, and CUDA"
)]
fn simulator_hy41_bundled_dfly21_low_rank_lc_stochastic_and_serve() {
    use siphon_runtime::{decoder_engine::Dfly2EngineDrafter, spec_session::SpecSession};

    let target_dir = tempfile::tempdir().expect("hy41 target tempdir");
    let legacy_dfly_dir = tempfile::tempdir().expect("legacy dfly tempdir");
    let bundled_dfly_dir = tempfile::tempdir().expect("bundled dfly2 tempdir");
    common::hy41_sim::write_hy41_flash_int4_and_dfly21_ckpts(
        target_dir.path(),
        legacy_dfly_dir.path(),
    );
    common::hy41_sim::write_hy41_bundled_dfly21_ckpt(bundled_dfly_dir.path());
    assert!(Dfly2Spec::is_dfly2_dir(bundled_dfly_dir.path()));

    // Prompt length 12 > index_topk=8 exercises long-context GPU top-K slab & DflyBuildDraftIdxI32!
    let prompt = [2u32, 7, 13, 19, 25, 31, 37, 43, 49, 55, 61, 67];
    let mut cpu_oracle =
        GenericCpuDecoderModel::load(target_dir.path(), 128, 1).expect("load hy41 CPU oracle");
    let (_ref_logits, ref_tokens) = capture_cpu_oracle(&mut cpu_oracle, &prompt, 8);

    // 1. CPU bundled DFly2.1 greedy equivalence + coupled stochastic + BatchModel::spec_step_solo.
    let cpu_opts = DecoderLoadOptions::bf16(128, 1).with_dflash(Some(bundled_dfly_dir.path()));
    let mut cpu_df = GenericCpuDecoderModel::load_with_options(target_dir.path(), cpu_opts)
        .expect("load hy41+bundled-DFly2.1 CPU");
    assert!(cpu_df.has_spec());
    assert!(cpu_df.solo_spec_any_slot());
    let cpu_greedy_draft = verify_dfly2_greedy_equivalence(
        "hy_v4_flash+bundled-DFly2.1/RustCpu",
        &mut cpu_df,
        &prompt,
        &ref_tokens,
        &mut cpu_oracle,
    );
    assert!(cpu_greedy_draft.draft_tokens.len() >= 2);

    // Coupled stochastic draft on CPU (captures full-vocab draft logits for cross-backend parity).
    let stoch_sampling = SamplingParams {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 40,
        seed: 0x51C0_DDF1,
        ..SamplingParams::GREEDY
    };
    cpu_df.reset();
    let first_s = argmax_f32(&cpu_df.prefill(&prompt).expect("cpu stoch prefill"));
    let mut rng_cpu = stoch_sampling.seed;
    let (res_cpu_s, cpu_stoch_draft) = cpu_df
        .step_dfly2(first_s, &stoch_sampling, &mut rng_cpu)
        .expect("cpu stoch step_dfly2");
    assert!(!res_cpu_s.emitted.is_empty(), "stochastic round emitted");
    assert_eq!(
        cpu_stoch_draft.draft_logits.len(),
        cpu_stoch_draft.draft_tokens.len() * 128
    );

    // BatchModel::spec_step_solo (`siphon serve` path!) + SpecSession<Dfly2EngineDrafter>.
    let first_srv = cpu_df
        .prefill_slot(0, &prompt, SamplingParams::GREEDY)
        .expect("serve prefill_slot");
    let srv_out = cpu_df
        .spec_step_solo(0, first_srv, 16, SamplingParams::GREEDY)
        .expect("serve spec_step_solo");
    assert!(!srv_out.tokens.is_empty(), "serve spec_step_solo emitted");
    assert!(srv_out.drafted > 0);

    let mut sess = SpecSession::new(cpu_df, Dfly2EngineDrafter)
        .with_sampling(stoch_sampling, stoch_sampling.seed);
    let sess_toks = sess
        .generate(&prompt, 8)
        .expect("SpecSession DFly2 stochastic generate");
    assert_eq!(sess_toks.len(), 8);
    assert!(sess.stats().rounds >= 1);

    // 2. Apple Silicon Metal 4 GPU parity against CPU oracle on bundled DFly2.1!
    #[cfg(target_os = "macos")]
    {
        let m_opts = DecoderLoadOptions::bf16(128, 1).with_dflash(Some(bundled_dfly_dir.path()));
        let mut metal_df =
            siphon_runtime::decoder_engine::GenericMetalDecoderModel::load_with_options(
                target_dir.path(),
                m_opts,
            )
            .expect("load hy41+bundled-DFly2.1 Metal");
        assert!(metal_df.has_spec());
        let metal_greedy_draft = verify_dfly2_greedy_equivalence(
            "hy_v4_flash+bundled-DFly2.1/Metal",
            &mut metal_df,
            &prompt,
            &ref_tokens,
            &mut cpu_oracle,
        );
        let conf_diff = max_abs_diff(
            &cpu_greedy_draft.confidences,
            &metal_greedy_draft.confidences,
        );
        assert!(
            conf_diff < 5e-2,
            "[hy_v4_flash+bundled-DFly2.1/Metal] confidence diverged from CPU (max_diff={conf_diff:.5})"
        );
        // Stochastic full-vocab draft logits parity vs CPU!
        metal_df.reset();
        let first_m = argmax_f32(&metal_df.prefill(&prompt).expect("metal stoch prefill"));
        let mut rng_m = stoch_sampling.seed;
        let (_res_m, metal_stoch_draft) = metal_df
            .step_dfly2(first_m, &stoch_sampling, &mut rng_m)
            .expect("metal stoch step_dfly2");
        assert_eq!(
            metal_stoch_draft.draft_logits.len(),
            metal_stoch_draft.draft_tokens.len() * 128
        );
        // Compare slot-0 full-vocab draft logits (before any autoregressive token tie-break).
        let slot0_diff = max_abs_diff(
            &cpu_stoch_draft.draft_logits[..128],
            &metal_stoch_draft.draft_logits[..128],
        );
        assert!(
            slot0_diff < 1.2e-1,
            "[hy_v4_flash+bundled-DFly2.1/Metal] slot-0 LC draft logits diverged from CPU (max_diff={slot0_diff:.5})"
        );
        // Verify BatchModel::spec_step_solo on Metal!
        let metal_srv_first = metal_df
            .prefill_slot(0, &prompt, SamplingParams::GREEDY)
            .expect("metal serve prefill_slot");
        let msrv_out = metal_df
            .spec_step_solo(0, metal_srv_first, 16, SamplingParams::GREEDY)
            .expect("metal serve spec_step_solo");
        assert!(
            !msrv_out.tokens.is_empty(),
            "metal serve spec_step_solo emitted"
        );
        assert!(msrv_out.drafted > 0);
    }

    // 3. NVIDIA CUDA GPU parity against CPU oracle on bundled DFly2.1!
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if cuda_available() {
        let c_opts = DecoderLoadOptions::bf16(128, 1).with_dflash(Some(bundled_dfly_dir.path()));
        let mut cuda_df =
            siphon_runtime::decoder_engine::GenericCudaDecoderModel::load_with_options(
                target_dir.path(),
                c_opts,
            )
            .expect("load hy41+bundled-DFly2.1 CUDA");
        assert!(cuda_df.has_spec());
        let cuda_greedy_draft = verify_dfly2_greedy_equivalence(
            "hy_v4_flash+bundled-DFly2.1/CUDA",
            &mut cuda_df,
            &prompt,
            &ref_tokens,
            &mut cpu_oracle,
        );
        let conf_diff = max_abs_diff(
            &cpu_greedy_draft.confidences,
            &cuda_greedy_draft.confidences,
        );
        assert!(
            conf_diff < 5e-2,
            "[hy_v4_flash+bundled-DFly2.1/CUDA] confidence diverged from CPU (max_diff={conf_diff:.5})"
        );
        cuda_df.reset();
        let first_c = argmax_f32(&cuda_df.prefill(&prompt).expect("cuda stoch prefill"));
        let mut rng_c = stoch_sampling.seed;
        let (_res_c, cuda_stoch_draft) = cuda_df
            .step_dfly2(first_c, &stoch_sampling, &mut rng_c)
            .expect("cuda stoch step_dfly2");
        let slot0_diff = max_abs_diff(
            &cpu_stoch_draft.draft_logits[..128],
            &cuda_stoch_draft.draft_logits[..128],
        );
        assert!(
            slot0_diff < 1.2e-1,
            "[hy_v4_flash+bundled-DFly2.1/CUDA] slot-0 LC draft logits diverged from CPU (max_diff={slot0_diff:.5})"
        );
    }
}

/// Verifies Apple Silicon Metal 4 concurrent dispatch (default) against `SIPHON_METAL_SERIAL=1`
/// serial dispatch on `hy41_sim` (`GenericMetalDecoderModel` + bundled `DFly2.1`) across:
/// - multi-chunk prefill (prompt > `swa_window` + continuation chunk)
/// - autoregressive decode steps (exact tokens + `< 1e-4` logits)
/// - bundled `DFly2.1` speculative rounds (emitted tokens + draft logits + confidences)
///
/// Uses an isolated child invocation for `SIPHON_METAL_SERIAL=1` so global environment state is
/// never mutated (`0` `unsafe` blocks, zero cross-test env races).
#[cfg(target_os = "macos")]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Metal 4 concurrent vs SIPHON_METAL_SERIAL=1 parity harness"
)]
fn simulator_hy41_metal4_concurrent_vs_serial_parity() {
    use serde::{Deserialize, Serialize};
    use std::path::{Path, PathBuf};
    use std::process::Command;

    #[derive(Debug, Serialize, Deserialize)]
    struct MetalParityCapture {
        prefill_logits: Vec<f32>,
        decode_tokens: Vec<u32>,
        decode_logits: Vec<Vec<f32>>,
        dfly_emitted: Vec<u32>,
        dfly_draft_logits: Vec<f32>,
        dfly_confidences: Vec<f32>,
    }

    fn run_hy41_metal_capture(target_dir: &Path, dfly_dir: &Path) -> MetalParityCapture {
        let opts = DecoderLoadOptions::bf16(256, 1).with_dflash(Some(dfly_dir));
        let mut model =
            siphon_runtime::decoder_engine::GenericMetalDecoderModel::load_with_options(
                target_dir, opts,
            )
            .expect("load hy41+DFly2.1 Metal");

        // Multi-chunk prefill (36 tokens exceeds mini hy41 `swa_window` so `prefill` splits across
        // multiple chunks, followed by an explicit second chunk append).
        let prompt_a: Vec<u32> = (0u32..36).map(|i| 2 + ((i * 7) % 120)).collect();
        let prompt_b: Vec<u32> = (0u32..12).map(|i| 5 + ((i * 11) % 120)).collect();
        let _ = model.prefill(&prompt_a).expect("prefill chunk A");
        let prefill_logits = model.prefill(&prompt_b).expect("prefill chunk B");

        let mut cur = argmax_f32(&prefill_logits);
        let mut decode_tokens = vec![cur];
        let mut decode_logits = Vec::with_capacity(6);
        for _ in 0..6 {
            let logits = model.step(cur).expect("metal decode step");
            cur = argmax_f32(&logits);
            decode_tokens.push(cur);
            decode_logits.push(logits);
        }

        // Bundled DFly2.1 speculative rounds from a fresh multi-chunk prefill.
        model.reset();
        let df_first = argmax_f32(&model.prefill(&prompt_a).expect("dfly prefill"));
        let mut anchor = df_first;
        let mut dfly_emitted = vec![anchor];
        let mut dfly_draft_logits = Vec::new();
        let mut dfly_confidences = Vec::new();
        for _ in 0..2 {
            let (res, draft) = model
                .step_dfly2_greedy(anchor)
                .expect("metal step_dfly2_greedy");
            dfly_emitted.extend_from_slice(&res.emitted);
            dfly_draft_logits.extend_from_slice(&draft.draft_logits);
            dfly_confidences.extend_from_slice(&draft.confidences);
            if let Some(&last) = res.emitted.last() {
                anchor = last;
            }
        }

        MetalParityCapture {
            prefill_logits,
            decode_tokens,
            decode_logits,
            dfly_emitted,
            dfly_draft_logits,
            dfly_confidences,
        }
    }

    // Child subprocess branch: runs under `SIPHON_METAL_SERIAL=1` (or explicit concurrent mode)
    // and writes its capture to `SIPHON_TEST_HY41_SERIAL_OUT`.
    if let Some(out_path) = std::env::var_os("SIPHON_TEST_HY41_SERIAL_OUT") {
        let target_dir = PathBuf::from(
            std::env::var_os("SIPHON_TEST_HY41_TARGET_DIR")
                .expect("SIPHON_TEST_HY41_TARGET_DIR set for child"),
        );
        let dfly_dir = PathBuf::from(
            std::env::var_os("SIPHON_TEST_HY41_DFLY_DIR")
                .expect("SIPHON_TEST_HY41_DFLY_DIR set for child"),
        );
        let cap = run_hy41_metal_capture(&target_dir, &dfly_dir);
        let bytes = serde_json::to_vec(&cap).expect("serialize capture");
        std::fs::write(&out_path, bytes).expect("write capture");
        return;
    }

    let target_dir = tempfile::tempdir().expect("hy41 target tempdir");
    let legacy_dfly_dir = tempfile::tempdir().expect("legacy dfly tempdir");
    let bundled_dfly_dir = tempfile::tempdir().expect("bundled dfly2 tempdir");
    common::hy41_sim::write_hy41_flash_int4_and_dfly21_ckpts(
        target_dir.path(),
        legacy_dfly_dir.path(),
    );
    common::hy41_sim::write_hy41_bundled_dfly21_ckpt(bundled_dfly_dir.path());

    let exe = std::env::current_exe().expect("test binary path");
    let capture_dir = tempfile::tempdir().expect("capture tempdir");

    // Run concurrent mode in-process unless caller forced `SIPHON_METAL_SERIAL=1`.
    let concurrent = if std::env::var("SIPHON_METAL_SERIAL").as_deref() == Ok("1") {
        let conc_out = capture_dir.path().join("concurrent.json");
        let status = Command::new(&exe)
            .args([
                "--exact",
                "simulator_hy41_metal4_concurrent_vs_serial_parity",
                "--nocapture",
            ])
            .env_remove("SIPHON_METAL_SERIAL")
            .env("SIPHON_TEST_HY41_TARGET_DIR", target_dir.path())
            .env("SIPHON_TEST_HY41_DFLY_DIR", bundled_dfly_dir.path())
            .env("SIPHON_TEST_HY41_SERIAL_OUT", &conc_out)
            .status()
            .expect("spawn concurrent child");
        assert!(status.success(), "concurrent child failed: {status}");
        serde_json::from_slice(&std::fs::read(&conc_out).expect("read concurrent capture"))
            .expect("parse concurrent capture")
    } else {
        run_hy41_metal_capture(target_dir.path(), bundled_dfly_dir.path())
    };

    let serial_out = capture_dir.path().join("serial.json");
    let status = Command::new(&exe)
        .args([
            "--exact",
            "simulator_hy41_metal4_concurrent_vs_serial_parity",
            "--nocapture",
        ])
        .env("SIPHON_METAL_SERIAL", "1")
        .env("SIPHON_TEST_HY41_TARGET_DIR", target_dir.path())
        .env("SIPHON_TEST_HY41_DFLY_DIR", bundled_dfly_dir.path())
        .env("SIPHON_TEST_HY41_SERIAL_OUT", &serial_out)
        .status()
        .expect("spawn serial child");
    assert!(status.success(), "serial child failed: {status}");
    let serial: MetalParityCapture =
        serde_json::from_slice(&std::fs::read(&serial_out).expect("read serial capture"))
            .expect("parse serial capture");

    let prefill_diff = max_abs_diff(&concurrent.prefill_logits, &serial.prefill_logits);
    assert!(
        prefill_diff < 1e-4,
        "Metal 4 concurrent vs serial multi-chunk prefill logits diverged: max_diff={prefill_diff:.6}"
    );
    assert_eq!(
        concurrent.decode_tokens, serial.decode_tokens,
        "Metal 4 concurrent vs serial decode tokens diverged"
    );
    for (step_idx, (c_logits, s_logits)) in concurrent
        .decode_logits
        .iter()
        .zip(&serial.decode_logits)
        .enumerate()
    {
        let d = max_abs_diff(c_logits, s_logits);
        assert!(
            d < 1e-4,
            "Metal 4 concurrent vs serial decode step {step_idx} logits diverged: max_diff={d:.6}"
        );
    }
    assert_eq!(
        concurrent.dfly_emitted, serial.dfly_emitted,
        "Metal 4 concurrent vs serial DFly2.1 emitted tokens diverged"
    );
    let draft_diff = max_abs_diff(&concurrent.dfly_draft_logits, &serial.dfly_draft_logits);
    assert!(
        draft_diff < 1e-4,
        "Metal 4 concurrent vs serial DFly2.1 draft logits diverged: max_diff={draft_diff:.6}"
    );
    let conf_diff = max_abs_diff(&concurrent.dfly_confidences, &serial.dfly_confidences);
    assert!(
        conf_diff < 1e-4,
        "Metal 4 concurrent vs serial DFly2.1 confidences diverged: max_diff={conf_diff:.6}"
    );
}

/// Verifies dynamic load-time dense quantization (`DenseWeightQuant::Fp8` and Recipe A2
/// `DenseWeightQuant::Nvfp4`) and `--max-layers` truncation on `hy41_sim` (`GenericMetalDecoderModel`).
#[cfg(target_os = "macos")]
#[test]
fn simulator_hy41_metal_dynamic_dense_quant_and_max_layers() {
    use siphon_runtime::decoder_engine::{DenseWeightQuant, GenericMetalDecoderModel};

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (&x, &y) in a.iter().zip(b) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        if na <= 0.0 || nb <= 0.0 {
            0.0
        } else {
            dot / (na.sqrt() * nb.sqrt())
        }
    }

    let target_dir = tempfile::tempdir().expect("hy41 target tempdir");
    let dfly_dir = tempfile::tempdir().expect("hy41 dfly tempdir");
    common::hy41_sim::write_hy41_flash_int4_and_dfly21_ckpts(target_dir.path(), dfly_dir.path());

    let prompt: Vec<u32> = (0u32..16).map(|i| 3 + ((i * 5) % 120)).collect();

    // 1. Native baseline.
    let mut native = GenericMetalDecoderModel::load_with_options(
        target_dir.path(),
        DecoderLoadOptions::bf16(128, 1),
    )
    .expect("load native hy41 Metal");
    assert_eq!(native.arch_spec().layers.len(), 4);
    let nat_prefill = native.prefill(&prompt).expect("native prefill");
    let nat_tok = argmax_f32(&nat_prefill);
    let nat_step = native.step(nat_tok).expect("native decode step");
    assert!(nat_prefill.iter().all(|v| v.is_finite()));
    assert!(nat_step.iter().all(|v| v.is_finite()));

    // 2. Dynamic FP8-B128 dense quantization.
    let fp8_opts = DecoderLoadOptions::bf16(128, 1).with_dense_quant(DenseWeightQuant::Fp8);
    let mut fp8_model = GenericMetalDecoderModel::load_with_options(target_dir.path(), fp8_opts)
        .expect("load dynamic FP8 hy41 Metal");
    let fp8_prefill = fp8_model.prefill(&prompt).expect("fp8 prefill");
    let fp8_step = fp8_model.step(nat_tok).expect("fp8 decode step");
    assert!(fp8_prefill.iter().all(|v| v.is_finite()));
    assert!(fp8_step.iter().all(|v| v.is_finite()));
    let fp8_pre_cos = cosine_sim(&nat_prefill, &fp8_prefill);
    let fp8_dec_cos = cosine_sim(&nat_step, &fp8_step);
    assert!(
        fp8_pre_cos >= 0.99 && fp8_dec_cos >= 0.99,
        "dynamic FP8-B128 logits drifted vs native: prefill_cos={fp8_pre_cos:.5}, decode_cos={fp8_dec_cos:.5}"
    );

    // 3. Dynamic NVFP4 (Recipe A2) dense quantization.
    let nv_opts = DecoderLoadOptions::bf16(128, 1).with_dense_quant(DenseWeightQuant::Nvfp4);
    let mut nv_model = GenericMetalDecoderModel::load_with_options(target_dir.path(), nv_opts)
        .expect("load dynamic NVFP4 hy41 Metal");
    let nv_prefill = nv_model.prefill(&prompt).expect("nvfp4 prefill");
    let nv_step = nv_model.step(nat_tok).expect("nvfp4 decode step");
    assert!(nv_prefill.iter().all(|v| v.is_finite()));
    assert!(nv_step.iter().all(|v| v.is_finite()));
    let nv_pre_cos = cosine_sim(&nat_prefill, &nv_prefill);
    let nv_dec_cos = cosine_sim(&nat_step, &nv_step);
    assert!(
        nv_pre_cos >= 0.90 && nv_dec_cos >= 0.90,
        "dynamic NVFP4 (Recipe A2) logits drifted vs native: prefill_cos={nv_pre_cos:.5}, decode_cos={nv_dec_cos:.5}"
    );

    // 4. `--max-layers 2` truncation smoke test.
    let trunc_opts = DecoderLoadOptions::bf16(128, 1).with_max_layers(Some(2));
    let mut trunc_model =
        GenericMetalDecoderModel::load_with_options(target_dir.path(), trunc_opts)
            .expect("load 2-layer truncated hy41 Metal");
    assert_eq!(trunc_model.arch_spec().layers.len(), 2);
    let trunc_prefill = trunc_model.prefill(&prompt).expect("truncated prefill");
    let trunc_tok = argmax_f32(&trunc_prefill);
    let trunc_step = trunc_model.step(trunc_tok).expect("truncated decode step");
    assert!(trunc_prefill.iter().all(|v| v.is_finite()));
    assert!(trunc_step.iter().all(|v| v.is_finite()));
    assert!(
        max_abs_diff(&nat_prefill, &trunc_prefill) > 1e-4,
        "2-layer truncated logits should differ from 4-layer native model"
    );
}

/// What one turn of a conversation gave.
#[derive(PartialEq)]
struct HostCacheTurn {
    logits: Vec<f32>,
    cached: usize,
    tokens: Vec<u32>,
    /// Draft rounds and accepted draft tokens.
    drafted: (usize, usize),
}

/// Runs `prompt` on slot 0 and decodes at least 6 more greedy tokens, with the drafter if any.
fn host_cache_turn<B: DecoderBackend>(
    engine: &mut GenericDecoderEngine<B>,
    prompt: &[u32],
) -> HostCacheTurn {
    let before = *engine.dflash_stats();
    let (logits, cached) = engine.prefill_cached(prompt).expect("turn prefill");
    let mut tokens = vec![argmax_f32(&logits)];
    let mut rng = 7u64;
    while tokens.len() < 7 {
        let last = *tokens.last().expect("one token");
        if engine.has_dflash() {
            let round = engine
                .step_dflash2(last, &greedy(), &mut rng)
                .expect("draft round");
            tokens.extend(round.emitted);
        } else {
            tokens.push(argmax_f32(&engine.step(last).expect("step")));
        }
    }
    engine.release_slot(0);
    let after = engine.dflash_stats();
    HostCacheTurn {
        logits,
        cached,
        tokens,
        drafted: (
            after.rounds - before.rounds,
            after.accepted - before.accepted,
        ),
    }
}

fn host_cache_prompt(seed: u32, len: usize) -> Vec<u32> {
    (0..len as u32)
        .map(|i| 1 + (i * i * 7 + i * 13 + seed * 31) % 100)
        .collect()
}

/// Conversation lengths around the sliding window (4), its ring (36), the drafter's window (32) and
/// a KV chunk (1024).
const HOST_CACHE_LENGTHS: [usize; 9] = [4, 5, 32, 33, 36, 37, 90, 1024, 1025];
/// A sample of them, for models and backends that share the paths of the fully checked ones.
const FEW_HOST_CACHE_LENGTHS: [usize; 4] = [5, 36, 90, 1025];

/// A conversation that lost its slot must go on exactly like one that never did: same reused
/// tokens, bit-identical logits, same tokens and draft acceptance.
fn verify_host_cache<B: DecoderBackend>(
    label: &str,
    lengths: &[usize],
    mut load: impl FnMut() -> GenericDecoderEngine<B>,
) {
    let mut live = load();
    let mut evicted = load();
    let config = HostCacheConfig {
        max_bytes: Some(1 << 30),
        min_tokens: 2,
        ..HostCacheConfig::default()
    };
    for (seed, &len) in (2..).zip(lengths) {
        let first = host_cache_prompt(seed, len);
        let side = host_cache_prompt(seed + 50, len.max(45));
        // The next turn keeps the whole reply, part of it, none of it, or not even all the prompt.
        let keeps = [len + 6, len + 3, len, len - 1];
        for keep in &keeps[..if len > 90 { 1 } else { 4 }] {
            live.reset();
            evicted.reset();
            assert!(evicted.set_host_cache(Some(config)), "[{label}] supported");
            let reply = host_cache_turn(&mut live, &first).tokens;
            host_cache_turn(&mut evicted, &first);
            let mut next = first.clone();
            next.extend_from_slice(&reply[..6]);
            next.truncate(*keep);
            next.extend(host_cache_prompt(seed + 90, 9));
            for turn in 0..2 {
                host_cache_turn(&mut evicted, &side);
                let want = host_cache_turn(&mut live, &next);
                let got = host_cache_turn(&mut evicted, &next);
                let at = format!("[{label}] len={len} keep={keep} turn={turn}");
                assert_eq!(got.cached, want.cached, "{at}: reused tokens");
                assert!(got.logits == want.logits, "{at}: logits differ");
                assert_eq!(got.tokens, want.tokens, "{at}: tokens");
                assert_eq!(got.drafted, want.drafted, "{at}: draft rounds");
                next.extend_from_slice(&got.tokens[..5]);
                next.extend(host_cache_prompt(
                    seed + 91,
                    if len == 1025 { 1100 } else { 4 },
                ));
            }
        }
    }

    // The same tokens under another key, as with another image, reuse nothing past the change.
    evicted.reset();
    assert!(evicted.set_host_cache(Some(config)));
    let prompt = host_cache_prompt(1, 60);
    let mut other_key = prompt.clone();
    other_key[20] = 1 << 30;
    let run = |engine: &mut GenericDecoderEngine<B>, tokens: &[u32], key: &[u32]| {
        let run = engine
            .prefill_slot_cached(0, tokens, key, &[], &[10, 40], greedy())
            .expect("keyed prefill");
        engine.release_slot(0);
        run.cached_tokens
    };
    let side = host_cache_prompt(70, 60);
    assert_eq!(run(&mut evicted, &prompt, &prompt), 0, "[{label}] cold");
    assert_eq!(run(&mut evicted, &side, &side), 0, "[{label}] side");
    let reused = run(&mut evicted, &prompt, &other_key);
    assert!(
        reused <= 20,
        "[{label}] reused {reused} tokens of another image"
    );
    run(&mut evicted, &side, &side);
    let reused = run(&mut evicted, &prompt, &prompt);
    assert!((40..60).contains(&reused), "[{label}] reused {reused}");
}

/// Conversations that outgrow the budget push each other out, and never change a reply.
fn verify_host_cache_budget<B: DecoderBackend>(
    label: &str,
    engine: &mut GenericDecoderEngine<B>,
    conversation_bytes: usize,
) {
    let prompts: Vec<Vec<u32>> = (0..6).map(|c| host_cache_prompt(c + 3, 200)).collect();
    engine.reset();
    assert!(engine.set_host_cache(None));
    let want: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| host_cache_turn(engine, p).tokens)
        .collect();
    for (budget, some_hit) in [
        (conversation_bytes / 2, false),
        (conversation_bytes * 5 / 2, false),
        (conversation_bytes * 40, true),
    ] {
        engine.reset();
        assert!(engine.set_host_cache(Some(HostCacheConfig {
            max_bytes: Some(budget),
            min_tokens: 2,
            ..HostCacheConfig::default()
        })));
        let mut cached = 0;
        for round in 0..3 {
            for (prompt, want) in prompts.iter().zip(&want) {
                let got = host_cache_turn(engine, prompt);
                assert_eq!(&got.tokens, want, "[{label}] budget {budget} round {round}");
                assert!(
                    engine.host_cache_bytes() <= budget,
                    "[{label}] {} bytes exceed the budget {budget}",
                    engine.host_cache_bytes()
                );
                cached += got.cached;
            }
        }
        assert_eq!(cached > 0, some_hit, "[{label}] budget {budget}: {cached}");
        assert_eq!(engine.host_cache_bytes() > 0, budget > conversation_bytes);
    }
}

#[test]
fn simulator_host_cache_restores_the_live_state() {
    type Write = fn(&Path);
    let models: [(&str, Write, &[usize]); 4] = [
        ("gemma3", write_gemma3_sim_ckpt, &HOST_CACHE_LENGTHS),
        (
            "qwen3",
            |p| write_qwen3_sim_ckpt(p, "qwen3", 128),
            &FEW_HOST_CACHE_LENGTHS,
        ),
        (
            "nemotron_h",
            write_nemotron_h_sim_ckpt,
            &FEW_HOST_CACHE_LENGTHS,
        ),
        ("mistral5", write_mistral5_sim_ckpt, &FEW_HOST_CACHE_LENGTHS),
    ];
    for (name, write, lengths) in models {
        let dir = tempfile::tempdir().expect("tempdir");
        write(dir.path());
        verify_host_cache(
            &format!("{name}/RustCpu"),
            &FEW_HOST_CACHE_LENGTHS[..3],
            || GenericCpuDecoderModel::load(dir.path(), 4096, 1).expect("load CPU"),
        );
        #[cfg(target_os = "macos")]
        verify_host_cache(&format!("{name}/Metal"), lengths, || {
            siphon_runtime::decoder_engine::GenericMetalDecoderModel::load(dir.path(), 4096, 1)
                .expect("load Metal")
        });
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if cuda_available() {
            verify_host_cache(&format!("{name}/CUDA"), lengths, || {
                siphon_runtime::decoder_engine::GenericCudaDecoderModel::load(dir.path(), 4096, 1)
                    .expect("load CUDA")
            });
        }
        #[cfg(feature = "vulkan")]
        if name != "mistral5" && laminar_runtime::vulkan::VulkanRuntime::new().is_ok() {
            verify_host_cache(
                &format!("{name}/Vulkan"),
                &FEW_HOST_CACHE_LENGTHS[..3],
                || {
                    siphon_runtime::decoder_engine::GenericVulkanDecoderModel::load(
                        dir.path(),
                        4096,
                        1,
                    )
                    .expect("load Vulkan")
                },
            );
        }
    }

    let dir = tempfile::tempdir().expect("tempdir");
    write_gemma3_sim_ckpt(dir.path());
    let mut cpu = GenericCpuDecoderModel::load(dir.path(), 1024, 1).expect("load CPU");
    assert!(cpu.set_host_cache(Some(HostCacheConfig {
        max_bytes: Some(1 << 30),
        min_tokens: 2,
        ..HostCacheConfig::default()
    })));
    host_cache_turn(&mut cpu, &host_cache_prompt(1, 200));
    host_cache_turn(&mut cpu, &host_cache_prompt(2, 200));
    let bytes = cpu.host_cache_bytes();
    assert!(bytes > 0);
    verify_host_cache_budget("gemma3/RustCpu", &mut cpu, bytes);
}

#[test]
fn simulator_host_cache_restores_nvfp4_kv_and_the_drafter() {
    let target = tempfile::tempdir().expect("target tempdir");
    let dflash = tempfile::tempdir().expect("dflash tempdir");
    write_muse_glimmer_nvfp4_and_dflash_ckpts(target.path(), dflash.path());
    let opts = |draft: bool| {
        DecoderLoadOptions::bf16(4096, 1)
            .with_kv_mode(siphon::DecoderKvMode::Nvfp4)
            .with_dflash(draft.then(|| dflash.path()))
    };
    verify_host_cache("muse_glimmer/RustCpu", &FEW_HOST_CACHE_LENGTHS[..3], || {
        GenericCpuDecoderModel::load(target.path(), 4096, 1).expect("load CPU")
    });
    for (draft, lengths) in [
        (false, &FEW_HOST_CACHE_LENGTHS[..]),
        (true, &HOST_CACHE_LENGTHS),
    ] {
        #[cfg(target_os = "macos")]
        verify_host_cache(
            &format!("muse_glimmer/Metal draft={draft}"),
            lengths,
            || {
                siphon_runtime::decoder_engine::GenericMetalDecoderModel::load_with_options(
                    target.path(),
                    opts(draft),
                )
                .expect("load Metal")
            },
        );
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if cuda_available() {
            verify_host_cache(&format!("muse_glimmer/CUDA draft={draft}"), lengths, || {
                siphon_runtime::decoder_engine::GenericCudaDecoderModel::load_with_options(
                    target.path(),
                    opts(draft),
                )
                .expect("load CUDA")
            });
        }
    }
}

#[test]
fn simulator_swa_prefill_matches_tokenwise_across_wraps() {
    fn check<B: DecoderBackend>(
        label: &str,
        prompt: &[u32],
        mut chunked: GenericDecoderEngine<B>,
        mut stepwise: GenericDecoderEngine<B>,
    ) {
        let chunked_logits = chunked.prefill(prompt).expect("chunked prefill");
        let mut step_logits = Vec::new();
        for &tok in prompt {
            step_logits = stepwise.step(tok).expect("stepwise decode");
        }
        let max_diff = chunked_logits
            .iter()
            .zip(&step_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 5e-2,
            "[{label}] SWA chunked vs tokenwise prefill diverged (max_diff={max_diff})"
        );
    }

    let dir = tempfile::tempdir().expect("tempdir");
    write_gemma3_sim_ckpt(dir.path());
    // Set sliding_window = 64 (> SWA_RING_EXTRA + 1 = 33) to catch ring overwrites during
    // chunked prefill past `window` tokens.
    let cfg_path = dir.path().join("config.json");
    let cfg = fs::read_to_string(&cfg_path).expect("read config");
    fs::write(
        &cfg_path,
        cfg.replace("\"sliding_window\": 4", "\"sliding_window\": 64"),
    )
    .expect("rewrite sliding_window");
    let prompt: Vec<u32> = (0u32..140).map(|i| (i * 19 + 7) % 128).collect();

    check(
        "gemma3_w64/RustCpu",
        &prompt,
        GenericCpuDecoderModel::load(dir.path(), 256, 1).expect("load CPU"),
        GenericCpuDecoderModel::load(dir.path(), 256, 1).expect("load CPU"),
    );
    #[cfg(target_os = "macos")]
    check(
        "gemma3_w64/Metal",
        &prompt,
        siphon_runtime::decoder_engine::GenericMetalDecoderModel::load(dir.path(), 256, 1)
            .expect("load Metal"),
        siphon_runtime::decoder_engine::GenericMetalDecoderModel::load(dir.path(), 256, 1)
            .expect("load Metal"),
    );
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if cuda_available() {
        check(
            "gemma3_w64/CUDA",
            &prompt,
            siphon_runtime::decoder_engine::GenericCudaDecoderModel::load(dir.path(), 256, 1)
                .expect("load CUDA"),
            siphon_runtime::decoder_engine::GenericCudaDecoderModel::load(dir.path(), 256, 1)
                .expect("load CUDA"),
        );
    }
}
