//! Synthetic on-disk checkpoint builders for Tier-2 `Hy4.1-flash-INT4` + `DFly2.1` simulator tests.

use std::{collections::BTreeMap, fs, path::Path};

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};

struct SimRng(u64);

impl SimRng {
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

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn rand_bf16(rng: &mut SimRng, n: usize, scale: f32) -> Vec<u8> {
    let vals: Vec<f32> = (0..n).map(|_| rng.next_f32(scale)).collect();
    bf16_bytes(&vals)
}

fn rand_norm_bf16(rng: &mut SimRng, n: usize, base: f32, jitter: f32) -> Vec<u8> {
    let vals: Vec<f32> = (0..n).map(|_| base + rng.next_f32(jitter)).collect();
    bf16_bytes(&vals)
}

fn rand_f32(rng: &mut SimRng, n: usize, scale: f32) -> Vec<u8> {
    let vals: Vec<f32> = (0..n).map(|_| rng.next_f32(scale)).collect();
    f32_bytes(&vals)
}

/// Encodes a block-128×128 FP8 E4M3fn linear projection (`weight` + `weight_scale_inv`).
fn push_fp8_b128(
    ts: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
    rng: &mut SimRng,
    base: impl Into<String>,
    out_dim: usize,
    in_dim: usize,
    scale: f32,
) {
    // Non-NaN E4M3fn byte codes spanning positive and negative moderate magnitudes.
    const CODES: [u8; 16] = [
        0x28, 0x2C, 0x30, 0x34, 0x38, 0x3C, 0x40, 0x44, 0xA8, 0xAC, 0xB0, 0xB4, 0xB8, 0xBC, 0xC0,
        0xC4,
    ];
    let base = base.into();
    let q: Vec<u8> = (0..out_dim * in_dim)
        .map(|_| CODES[(rng.next_u64() as usize) % CODES.len()])
        .collect();
    let n_blk = out_dim.div_ceil(128);
    let k_blk = in_dim.div_ceil(128);
    let sc: Vec<f32> = (0..n_blk * k_blk)
        .map(|_| scale * (0.7 + ((rng.next_u64() & 0xFF) as f32) * (0.6 / 255.0)))
        .collect();
    ts.push((
        format!("{base}.weight"),
        Dtype::F8_E4M3,
        vec![out_dim, in_dim],
        q,
    ));
    ts.push((
        format!("{base}.weight_scale_inv"),
        Dtype::F32,
        vec![n_blk, k_blk],
        f32_bytes(&sc),
    ));
}

/// Encodes a `compressed-tensors` symmetric INT4 group-128 linear projection
/// (`weight_packed` U32 `[out_dim, ceil(in_dim/8)]` + `weight_scale` BF16 `[out_dim, ceil(in_dim/128)]`).
fn push_int4_g128(
    ts: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
    rng: &mut SimRng,
    base: impl Into<String>,
    out_dim: usize,
    in_dim: usize,
    scale: f32,
) {
    let base = base.into();
    let k_words = in_dim.div_ceil(8);
    let k_groups = in_dim.div_ceil(128);
    let mut packed = Vec::with_capacity(out_dim * k_words * 4);
    for _ in 0..out_dim * k_words {
        let mut word = 0u32;
        for j in 0..8 {
            // Signed range [-7, +7] -> unsigned nibble [1, 15] (zero-point 8).
            let nib = 1u32 + ((rng.next_u64() as u32) % 15);
            word |= nib << (j * 4);
        }
        packed.extend_from_slice(&word.to_le_bytes());
    }
    let sc: Vec<f32> = (0..out_dim * k_groups)
        .map(|_| scale * (0.7 + ((rng.next_u64() & 0xFF) as f32) * (0.6 / 255.0)))
        .collect();
    ts.push((
        format!("{base}.weight_packed"),
        Dtype::U32,
        vec![out_dim, k_words],
        packed,
    ));
    ts.push((
        format!("{base}.weight_scale"),
        Dtype::BF16,
        vec![out_dim, k_groups],
        bf16_bytes(&sc),
    ));
}

/// Encodes a 3D stacked symmetric INT4 group-128 expert weight tensor
/// (`{base}_packed` `[E, out_dim, ceil(in_dim/8)]` U32 + `{base}_scale` `[E, out_dim, ceil(in_dim/128)]` BF16).
fn push_int4_g128_3d(
    ts: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
    rng: &mut SimRng,
    base: impl Into<String>,
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
    scale: f32,
) {
    let base = base.into();
    let k_words = in_dim.div_ceil(8);
    let k_groups = in_dim.div_ceil(128);
    let mut packed = Vec::with_capacity(num_experts * out_dim * k_words * 4);
    for _ in 0..num_experts * out_dim * k_words {
        let mut word = 0u32;
        for j in 0..8 {
            let nib = 1u32 + ((rng.next_u64() as u32) % 15);
            word |= nib << (j * 4);
        }
        packed.extend_from_slice(&word.to_le_bytes());
    }
    let sc: Vec<f32> = (0..num_experts * out_dim * k_groups)
        .map(|_| scale * (0.7 + ((rng.next_u64() & 0xFF) as f32) * (0.6 / 255.0)))
        .collect();
    ts.push((
        format!("{base}_packed"),
        Dtype::U32,
        vec![num_experts, out_dim, k_words],
        packed,
    ));
    ts.push((
        format!("{base}_scale"),
        Dtype::BF16,
        vec![num_experts, out_dim, k_groups],
        bf16_bytes(&sc),
    ));
}

fn push_ihc(
    ts: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
    rng: &mut SimRng,
    prefix: &str,
    streams: usize,
    hidden: usize,
) {
    let flat = streams * hidden;
    ts.push((
        format!("{prefix}.fn"),
        Dtype::F32,
        vec![2 * streams, flat],
        rand_f32(rng, 2 * streams * flat, 0.08),
    ));
    ts.push((
        format!("{prefix}.base"),
        Dtype::F32,
        vec![2 * streams],
        rand_f32(rng, 2 * streams, 0.25),
    ));
    ts.push((
        format!("{prefix}.scale"),
        Dtype::F32,
        vec![2],
        f32_bytes(&[0.5, 0.5]),
    ));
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

/// Writes a realistic 4-layer mini-`Hy4.1-flash-INT4` target checkpoint (`dim=64`, `vocab=128`,
/// 4-stream `iHC`, 2× SWA + 2× Sparse Gated MLA with 4× compressed gated key pooler, FP8-B128 +
/// symmetric INT4-G128 linears, and 3D stacked INT4-G128 LatentMoE + SwiGLU shared experts)
/// paired with a 1-layer `DFly2.1` KV-share / Index-share speculative drafter (`block_size=4`).
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "builds complete paired on-disk Hy4.1-flash-INT4 and DFly2.1 synthetic checkpoints"
)]
pub fn write_hy41_flash_int4_and_dfly21_ckpts(target_dir: &Path, dfly_dir: &Path) {
    let h = 64usize;
    let vocab = 128usize;
    let streams = 4usize;
    let n_layers = 4usize;
    let n_q = 4usize;
    let q_lora = 16usize;
    let kv_lora = 16usize;
    let qk_nope = 8usize;
    let qk_rope = 8usize;
    let qk_dim = qk_nope + qk_rope;
    let v_head = 8usize;
    let swa_window = 6usize;
    let idx_n_heads = 2usize;
    let idx_head_dim = 16usize;
    let idx_kpool = 4usize;
    let idx_topk = 8usize;
    let dense_inter = 128usize;
    let moe_hidden = 32usize;
    let moe_inter = 32usize;
    let shared_inter = 32usize;
    let num_experts = 8usize;
    let top_k = 2usize;
    let n_group = 2usize;
    let topk_group = 1usize;

    // Target config uses `HYV4FlashForConditionalGeneration` + `text_config` + optional `ple_layer_ids`
    // (without Engram shards on disk) to verify both multimodal config unwrapping and optional Engram.
    let target_cfg = format!(
        r#"{{
            "model_type": "hy_v4_flash",
            "architectures": ["HYV4FlashForConditionalGeneration"],
            "text_config": {{
                "model_type": "hy_v4_flash_text",
                "hidden_size": {h},
                "vocab_size": {vocab},
                "num_hidden_layers": {n_layers},
                "max_position_embeddings": 4096,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "tie_word_embeddings": false,
                "hc_mult": {streams},
                "hc_eps": 1e-6,
                "hc_magnitude": 2.0,
                "num_attention_heads": {n_q},
                "q_lora_rank": {q_lora},
                "kv_lora_rank": {kv_lora},
                "qk_nope_head_dim": {qk_nope},
                "qk_rope_head_dim": {qk_rope},
                "v_head_dim": {v_head},
                "sliding_window": {swa_window},
                "index_n_heads": {idx_n_heads},
                "index_head_dim": {idx_head_dim},
                "index_kpool": {idx_kpool},
                "index_topk": {idx_topk},
                "layer_types": [
                    "sliding_attention",
                    "indexed_attention",
                    "sliding_attention",
                    "indexed_attention"
                ],
                "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
                "intermediate_size": {dense_inter},
                "moe_hidden_size": {moe_hidden},
                "moe_intermediate_size": {moe_inter},
                "n_shared_experts": 1,
                "shared_expert_intermediate_size": {shared_inter},
                "num_local_experts": {num_experts},
                "num_experts_per_tok": {top_k},
                "n_group": {n_group},
                "topk_group": {topk_group},
                "norm_topk_prob": true,
                "routed_scaling_factor": 1.5,
                "swiglu_limit": 10.0,
                "ple_layer_ids": [2, 4]
            }}
        }}"#
    );
    fs::write(target_dir.join("config.json"), target_cfg).expect("write hy41 config");

    let mut rng = SimRng(0x4859_3431_F1A5_4001);
    let mut ts: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight".to_owned(),
            Dtype::BF16,
            vec![vocab, h],
            rand_bf16(&mut rng, vocab * h, 0.45),
        ),
        (
            "model.hc_head.hc_fn".to_owned(),
            Dtype::F32,
            vec![streams, streams * h],
            rand_f32(&mut rng, streams * streams * h, 0.08),
        ),
        (
            "model.hc_head.hc_base".to_owned(),
            Dtype::F32,
            vec![streams],
            rand_f32(&mut rng, streams, 0.2),
        ),
        (
            "model.hc_head.hc_scale".to_owned(),
            Dtype::F32,
            vec![1],
            f32_bytes(&[0.5]),
        ),
        (
            "model.norm.weight".to_owned(),
            Dtype::BF16,
            vec![h],
            rand_norm_bf16(&mut rng, h, 1.0, 0.12),
        ),
        (
            "lm_head.weight".to_owned(),
            Dtype::BF16,
            vec![vocab, h],
            rand_bf16(&mut rng, vocab * h, 0.55 / (h as f32).sqrt()),
        ),
    ];

    let s_h = 0.035;
    let s_q = 0.035;
    for l in 0..n_layers {
        let p = format!("model.layers.{l}");
        let is_indexed = l == 1 || l == 3;
        let is_moe = l > 0;

        ts.push((
            format!("{p}.input_layernorm.weight"),
            Dtype::BF16,
            vec![h],
            rand_norm_bf16(&mut rng, h, 1.0, 0.12),
        ));
        ts.push((
            format!("{p}.post_self_attn_layernorm.weight"),
            Dtype::BF16,
            vec![h],
            rand_norm_bf16(&mut rng, h, 1.0, 0.12),
        ));
        ts.push((
            format!("{p}.post_attention_layernorm.weight"),
            Dtype::BF16,
            vec![h],
            rand_norm_bf16(&mut rng, h, 1.0, 0.12),
        ));
        if is_moe {
            ts.push((
                format!("{p}.mlp.post_experts_norm.weight"),
                Dtype::BF16,
                vec![h],
                rand_norm_bf16(&mut rng, h, 1.0, 0.12),
            ));
        } else {
            ts.push((
                format!("{p}.post_mlp_layernorm.weight"),
                Dtype::BF16,
                vec![h],
                rand_norm_bf16(&mut rng, h, 1.0, 0.12),
            ));
        }

        push_ihc(&mut ts, &mut rng, &format!("{p}.attn_hc"), streams, h);
        push_ihc(&mut ts, &mut rng, &format!("{p}.ffn_hc"), streams, h);

        // Gated MLA projections (mixing FP8-B128, symmetric INT4-G128, and BF16).
        push_fp8_b128(
            &mut ts,
            &mut rng,
            format!("{p}.self_attn.q_a_proj"),
            q_lora,
            h,
            s_h,
        );
        ts.push((
            format!("{p}.self_attn.q_a_layernorm.weight"),
            Dtype::BF16,
            vec![q_lora],
            rand_norm_bf16(&mut rng, q_lora, 1.0, 0.12),
        ));
        push_int4_g128(
            &mut ts,
            &mut rng,
            format!("{p}.self_attn.q_b_proj"),
            n_q * qk_dim,
            q_lora,
            s_q,
        );
        push_fp8_b128(
            &mut ts,
            &mut rng,
            format!("{p}.self_attn.kv_a_proj_with_mqa"),
            kv_lora + qk_rope,
            h,
            s_h,
        );
        ts.push((
            format!("{p}.self_attn.kv_a_layernorm.weight"),
            Dtype::BF16,
            vec![kv_lora],
            rand_norm_bf16(&mut rng, kv_lora, 1.0, 0.12),
        ));
        ts.push((
            format!("{p}.self_attn.kv_b_proj.weight"),
            Dtype::BF16,
            vec![n_q * (qk_nope + v_head), kv_lora],
            rand_bf16(&mut rng, n_q * (qk_nope + v_head) * kv_lora, 0.2),
        ));
        push_int4_g128(
            &mut ts,
            &mut rng,
            format!("{p}.self_attn.gate_proj"),
            n_q * v_head,
            h,
            s_h,
        );
        push_fp8_b128(
            &mut ts,
            &mut rng,
            format!("{p}.self_attn.o_proj"),
            h,
            n_q * v_head,
            s_q,
        );
        ts.push((
            format!("{p}.self_attn.sinks"),
            Dtype::F32,
            vec![n_q],
            rand_f32(&mut rng, n_q, 0.5),
        ));

        if is_indexed {
            let ip = format!("{p}.self_attn.indexer");
            ts.push((
                format!("{ip}.wq_b.weight"),
                Dtype::BF16,
                vec![idx_n_heads * idx_head_dim, q_lora],
                rand_bf16(&mut rng, idx_n_heads * idx_head_dim * q_lora, 0.25),
            ));
            ts.push((
                format!("{ip}.wk.weight"),
                Dtype::BF16,
                vec![idx_head_dim, h],
                rand_bf16(&mut rng, idx_head_dim * h, 0.25),
            ));
            ts.push((
                format!("{ip}.k_norm.weight"),
                Dtype::BF16,
                vec![idx_head_dim],
                rand_norm_bf16(&mut rng, idx_head_dim, 1.0, 0.12),
            ));
            ts.push((
                format!("{ip}.selector.weights_proj.weight"),
                Dtype::BF16,
                vec![idx_n_heads, h],
                rand_bf16(&mut rng, idx_n_heads * h, 0.25),
            ));
            let kc = format!("{ip}.key_compressor");
            ts.push((
                format!("{kc}.value_proj.weight"),
                Dtype::F32,
                vec![idx_head_dim, idx_head_dim],
                rand_f32(&mut rng, idx_head_dim * idx_head_dim, 0.2),
            ));
            ts.push((
                format!("{kc}.gate_proj.weight"),
                Dtype::F32,
                vec![idx_head_dim, idx_head_dim],
                rand_f32(&mut rng, idx_head_dim * idx_head_dim, 0.2),
            ));
            ts.push((
                format!("{kc}.position_bias"),
                Dtype::F32,
                vec![idx_kpool, idx_head_dim],
                rand_f32(&mut rng, idx_kpool * idx_head_dim, 0.15),
            ));
            ts.push((
                format!("{kc}.norm.weight"),
                Dtype::F32,
                vec![idx_head_dim],
                f32_bytes(
                    &(0..idx_head_dim)
                        .map(|_| 1.0 + rng.next_f32(0.1))
                        .collect::<Vec<_>>(),
                ),
            ));
        }

        if is_moe {
            // Distinct router bias spacing avoids fragile expert-selection ties between CPU & GPU.
            ts.push((
                format!("{p}.mlp.gate.weight"),
                Dtype::BF16,
                vec![num_experts, h],
                rand_bf16(&mut rng, num_experts * h, 0.18),
            ));
            let bias: Vec<f32> = (0..num_experts)
                .map(|e| ((l * 3 + e) % num_experts) as f32 * 0.45 - 1.5)
                .collect();
            ts.push((
                format!("{p}.mlp.gate.e_score_correction_bias"),
                Dtype::F32,
                vec![num_experts],
                f32_bytes(&bias),
            ));
            push_int4_g128(
                &mut ts,
                &mut rng,
                format!("{p}.mlp.pre_expert_proj"),
                moe_hidden,
                h,
                s_h,
            );
            push_int4_g128(
                &mut ts,
                &mut rng,
                format!("{p}.mlp.post_expert_proj"),
                h,
                moe_hidden,
                s_h,
            );
            push_int4_g128_3d(
                &mut ts,
                &mut rng,
                format!("{p}.mlp.experts.gate_up_proj"),
                num_experts,
                2 * moe_inter,
                moe_hidden,
                0.04,
            );
            push_int4_g128_3d(
                &mut ts,
                &mut rng,
                format!("{p}.mlp.experts.down_proj"),
                num_experts,
                moe_hidden,
                moe_inter,
                0.04,
            );
            push_int4_g128(
                &mut ts,
                &mut rng,
                format!("{p}.mlp.shared_experts.gate_proj"),
                shared_inter,
                h,
                s_h,
            );
            push_int4_g128(
                &mut ts,
                &mut rng,
                format!("{p}.mlp.shared_experts.up_proj"),
                shared_inter,
                h,
                s_h,
            );
            push_int4_g128(
                &mut ts,
                &mut rng,
                format!("{p}.mlp.shared_experts.down_proj"),
                h,
                shared_inter,
                s_h,
            );
        } else {
            push_fp8_b128(
                &mut ts,
                &mut rng,
                format!("{p}.mlp.gate_proj"),
                dense_inter,
                h,
                s_h,
            );
            push_fp8_b128(
                &mut ts,
                &mut rng,
                format!("{p}.mlp.up_proj"),
                dense_inter,
                h,
                s_h,
            );
            push_fp8_b128(
                &mut ts,
                &mut rng,
                format!("{p}.mlp.down_proj"),
                h,
                dense_inter,
                s_h,
            );
        }
    }
    write_safetensors(target_dir, &ts);

    // Paired 1-layer DFly2.1 KV-share / Index-share drafter tapping indexed layer 3.
    let block_size = 4usize;
    let dfly_cfg = format!(
        r#"{{
            "model_type": "dfly2",
            "architectures": ["DFly2DraftModel"],
            "hidden_size": {h},
            "vocab_size": {vocab},
            "num_hidden_layers": 1,
            "num_attention_heads": {n_q},
            "q_lora_rank": {q_lora},
            "kv_lora_rank": {kv_lora},
            "qk_nope_head_dim": {qk_nope},
            "qk_rope_head_dim": {qk_rope},
            "v_head_dim": {v_head},
            "intermediate_size": {dense_inter},
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "dfly_config": {{
                "block_size": {block_size},
                "mask_token_id": 127,
                "target_kv_layers": [3],
                "target_index_layers": [3],
                "index_topk": {idx_topk},
                "gated_mla": true,
                "learnable_sink": true,
                "enable_logit_correction": true,
                "enable_confidence_head": true,
                "causal_block": false
            }}
        }}"#
    );
    fs::write(dfly_dir.join("config.json"), dfly_cfg).expect("write dfly2 config");

    let mut drng = SimRng(0xDF12_2100_ABCD_EF01);
    let mut dts: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.mtp_fusion.enorm.weight".to_owned(),
            Dtype::BF16,
            vec![h],
            rand_norm_bf16(&mut drng, h, 1.0, 0.1),
        ),
        (
            "model.mtp_fusion.hnorm.weight".to_owned(),
            Dtype::BF16,
            vec![h],
            rand_norm_bf16(&mut drng, h, 1.0, 0.1),
        ),
        (
            "model.mtp_fusion.gate_e".to_owned(),
            Dtype::F32,
            vec![h],
            f32_bytes(&(0..h).map(|_| 0.9 + drng.next_f32(0.2)).collect::<Vec<_>>()),
        ),
        (
            "model.mtp_fusion.gate_h".to_owned(),
            Dtype::F32,
            vec![h],
            f32_bytes(&(0..h).map(|_| 0.9 + drng.next_f32(0.2)).collect::<Vec<_>>()),
        ),
    ];
    push_fp8_b128(
        &mut dts,
        &mut drng,
        "model.mtp_fusion.eh_proj",
        h,
        2 * h,
        0.03,
    );

    let lp = "model.layers.0";
    dts.push((
        format!("{lp}.input_layernorm.weight"),
        Dtype::BF16,
        vec![h],
        rand_norm_bf16(&mut drng, h, 1.0, 0.1),
    ));
    dts.push((
        format!("{lp}.post_self_attn_layernorm.weight"),
        Dtype::BF16,
        vec![h],
        rand_norm_bf16(&mut drng, h, 1.0, 0.1),
    ));
    dts.push((
        format!("{lp}.post_attention_layernorm.weight"),
        Dtype::BF16,
        vec![h],
        rand_norm_bf16(&mut drng, h, 1.0, 0.1),
    ));
    dts.push((
        format!("{lp}.post_mlp_layernorm.weight"),
        Dtype::BF16,
        vec![h],
        rand_norm_bf16(&mut drng, h, 1.0, 0.1),
    ));
    push_fp8_b128(
        &mut dts,
        &mut drng,
        format!("{lp}.self_attn.q_a_proj"),
        q_lora,
        h,
        0.03,
    );
    dts.push((
        format!("{lp}.self_attn.q_a_layernorm.weight"),
        Dtype::BF16,
        vec![q_lora],
        rand_norm_bf16(&mut drng, q_lora, 1.0, 0.1),
    ));
    push_int4_g128(
        &mut dts,
        &mut drng,
        format!("{lp}.self_attn.q_b_proj"),
        n_q * qk_dim,
        q_lora,
        0.03,
    );
    push_fp8_b128(
        &mut dts,
        &mut drng,
        format!("{lp}.self_attn.kv_a_proj_with_mqa"),
        kv_lora + qk_rope,
        h,
        0.03,
    );
    dts.push((
        format!("{lp}.self_attn.kv_a_layernorm.weight"),
        Dtype::BF16,
        vec![kv_lora],
        rand_norm_bf16(&mut drng, kv_lora, 1.0, 0.1),
    ));
    dts.push((
        format!("{lp}.self_attn.kv_b_proj.weight"),
        Dtype::BF16,
        vec![n_q * (qk_nope + v_head), kv_lora],
        rand_bf16(&mut drng, n_q * (qk_nope + v_head) * kv_lora, 0.2),
    ));
    push_int4_g128(
        &mut dts,
        &mut drng,
        format!("{lp}.self_attn.gate_proj"),
        n_q * v_head,
        h,
        0.03,
    );
    push_fp8_b128(
        &mut dts,
        &mut drng,
        format!("{lp}.self_attn.o_proj"),
        h,
        n_q * v_head,
        0.03,
    );
    dts.push((
        format!("{lp}.self_attn.sinks"),
        Dtype::F32,
        vec![n_q],
        rand_f32(&mut drng, n_q, 0.4),
    ));
    push_int4_g128(
        &mut dts,
        &mut drng,
        format!("{lp}.mlp.gate_proj"),
        dense_inter,
        h,
        0.03,
    );
    push_int4_g128(
        &mut dts,
        &mut drng,
        format!("{lp}.mlp.up_proj"),
        dense_inter,
        h,
        0.03,
    );
    push_int4_g128(
        &mut dts,
        &mut drng,
        format!("{lp}.mlp.down_proj"),
        h,
        dense_inter,
        0.03,
    );

    dts.push((
        "model.norm.weight".to_owned(),
        Dtype::BF16,
        vec![h],
        rand_norm_bf16(&mut drng, h, 1.0, 0.1),
    ));
    dts.push((
        "model.logit_correction.proj.weight".to_owned(),
        Dtype::BF16,
        vec![h, h],
        rand_bf16(&mut drng, h * h, 0.15),
    ));
    dts.push((
        "model.logit_correction.slot_scale".to_owned(),
        Dtype::F32,
        vec![block_size],
        f32_bytes(&[0.0, 0.25, 0.35, 0.45]),
    ));
    dts.push((
        "model.confidence_head.weight".to_owned(),
        Dtype::F32,
        vec![h],
        rand_f32(&mut drng, h, 0.15),
    ));
    dts.push((
        "model.confidence_head.bias".to_owned(),
        Dtype::F32,
        vec![1],
        f32_bytes(&[0.12]),
    ));

    write_safetensors(dfly_dir, &dts);
}

/// Writes a realistic bundled-style `Hy4.1-flash` `DFly2.1` drafter checkpoint exercising
/// `fuse012` (`gate`/`gate1`/`gate2`), `own_lm_head`, `low_rank_lc` (INT4-G128 SwiGLU + rank-16
/// `out_proj` + `slot_scale`), `confidence_head_with_lc`, `sample_from_anchor = true`, and
/// `causal_block = true`, paired with the mini `Hy4.1-flash-INT4` target geometry.
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "emits complete bundled Hy4.1-flash DFly2.1 config + all fuse012/MLA/low_rank_lc/conf tensors"
)]
pub fn write_hy41_bundled_dfly21_ckpt(dfly_dir: &Path) {
    let h = 64usize;
    let vocab = 128usize;
    let n_q = 4usize;
    let q_lora = 16usize;
    let kv_lora = 16usize;
    let qk_nope = 8usize;
    let qk_rope = 8usize;
    let qk_dim = qk_nope + qk_rope;
    let v_head = 8usize;
    let dense_inter = 128usize;
    let idx_topk = 8usize;
    let block_size = 6usize;
    let lc_inter = 64usize;
    let lc_rank = 16usize;

    let dfly_cfg = format!(
        r#"{{
            "model_type": "dfly2",
            "architectures": ["DFly2DraftModel"],
            "hidden_size": {h},
            "vocab_size": {vocab},
            "dfly_num_hidden_layers": 1,
            "num_attention_heads": {n_q},
            "q_lora_rank": {q_lora},
            "kv_lora_rank": {kv_lora},
            "qk_nope_head_dim": {qk_nope},
            "qk_rope_head_dim": {qk_rope},
            "v_head_dim": {v_head},
            "dfly_intermediate_size": {dense_inter},
            "dfly_rms_norm_eps": 1e-5,
            "rope_theta": 10000000.0,
            "dfly_block_size": {block_size},
            "dfly_mask_token_id": 127,
            "dfly_target_kv_layers": [3],
            "dfly_target_index_layer": [3],
            "dfly_target_index_topk": {idx_topk},
            "gated_mla": true,
            "learnable_sink": true,
            "dfly_attn_causal": true,
            "dfly_use_mtp_fuse012": true,
            "dfly_mtp_fusion": "fuse012",
            "dfly_has_own_lm_head": true,
            "dfly_sample_from_anchor": true,
            "dfly_enable_logit_correction": true,
            "dfly_logit_correction_intermediate_size": {lc_inter},
            "dfly_logit_correction_rank": {lc_rank},
            "dfly_logit_correction_num_slots": 5,
            "dfly_enable_confidence_head": true,
            "dfly_confidence_head_with_lc": true
        }}"#
    );
    fs::write(dfly_dir.join("config.json"), dfly_cfg).expect("write bundled dfly2 config");

    let mut drng = SimRng(0xDF21_B00D_1234_5678);
    let mut dts: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.dfly_layers.mtp_fusion.enorm.weight".to_owned(),
            Dtype::BF16,
            vec![h],
            rand_norm_bf16(&mut drng, h, 1.0, 0.1),
        ),
        (
            "model.dfly_layers.mtp_fusion.hnorm.weight".to_owned(),
            Dtype::BF16,
            vec![h],
            rand_norm_bf16(&mut drng, h, 1.0, 0.1),
        ),
        (
            "model.dfly_layers.mtp_fusion.gate".to_owned(),
            Dtype::BF16,
            vec![h],
            rand_bf16(&mut drng, h, 0.2),
        ),
        (
            "model.dfly_layers.mtp_fusion.gate1".to_owned(),
            Dtype::BF16,
            vec![h],
            rand_bf16(&mut drng, h, 0.05),
        ),
        (
            "model.dfly_layers.mtp_fusion.gate2".to_owned(),
            Dtype::BF16,
            vec![h],
            rand_bf16(&mut drng, h, 0.05),
        ),
        (
            "model.dfly_layers.mtp_fusion.eh_proj.weight".to_owned(),
            Dtype::BF16,
            vec![h, 2 * h],
            rand_bf16(&mut drng, h * 2 * h, 0.08),
        ),
    ];

    let lp = "model.dfly_layers.0";
    dts.push((
        format!("{lp}.input_layernorm.weight"),
        Dtype::BF16,
        vec![h],
        rand_norm_bf16(&mut drng, h, 1.0, 0.1),
    ));
    dts.push((
        format!("{lp}.self_attn.post_proj_norm.weight"),
        Dtype::BF16,
        vec![h],
        rand_norm_bf16(&mut drng, h, 1.0, 0.1),
    ));
    dts.push((
        format!("{lp}.post_attention_layernorm.weight"),
        Dtype::BF16,
        vec![h],
        rand_norm_bf16(&mut drng, h, 1.0, 0.1),
    ));
    dts.push((
        format!("{lp}.self_attn.q_a_proj.weight"),
        Dtype::BF16,
        vec![q_lora, h],
        rand_bf16(&mut drng, q_lora * h, 0.08),
    ));
    dts.push((
        format!("{lp}.self_attn.q_a_layernorm.weight"),
        Dtype::BF16,
        vec![q_lora],
        rand_norm_bf16(&mut drng, q_lora, 1.0, 0.1),
    ));
    push_fp8_b128(
        &mut dts,
        &mut drng,
        format!("{lp}.self_attn.q_b_proj"),
        n_q * qk_dim,
        q_lora,
        0.03,
    );
    dts.push((
        format!("{lp}.self_attn.kv_a_proj_with_mqa.weight"),
        Dtype::BF16,
        vec![kv_lora + qk_rope, h],
        rand_bf16(&mut drng, (kv_lora + qk_rope) * h, 0.08),
    ));
    dts.push((
        format!("{lp}.self_attn.kv_a_layernorm.weight"),
        Dtype::BF16,
        vec![kv_lora],
        rand_norm_bf16(&mut drng, kv_lora, 1.0, 0.1),
    ));
    dts.push((
        format!("{lp}.self_attn.kv_b_proj.weight"),
        Dtype::BF16,
        vec![n_q * (qk_nope + v_head), kv_lora],
        rand_bf16(&mut drng, n_q * (qk_nope + v_head) * kv_lora, 0.15),
    ));
    push_fp8_b128(
        &mut dts,
        &mut drng,
        format!("{lp}.self_attn.linear_gate"),
        n_q * v_head,
        h,
        0.03,
    );
    push_fp8_b128(
        &mut dts,
        &mut drng,
        format!("{lp}.self_attn.o_proj"),
        h,
        n_q * v_head,
        0.03,
    );
    dts.push((
        format!("{lp}.self_attn.learnable_sink_param"),
        Dtype::BF16,
        vec![n_q],
        rand_bf16(&mut drng, n_q, 0.4),
    ));
    push_fp8_b128(
        &mut dts,
        &mut drng,
        format!("{lp}.mlp.gate_proj"),
        dense_inter,
        h,
        0.03,
    );
    push_fp8_b128(
        &mut dts,
        &mut drng,
        format!("{lp}.mlp.up_proj"),
        dense_inter,
        h,
        0.03,
    );
    push_fp8_b128(
        &mut dts,
        &mut drng,
        format!("{lp}.mlp.down_proj"),
        h,
        dense_inter,
        0.03,
    );

    dts.push((
        "model.dfly_layers.final_norm.weight".to_owned(),
        Dtype::BF16,
        vec![h],
        rand_norm_bf16(&mut drng, h, 1.0, 0.1),
    ));
    push_fp8_b128(
        &mut dts,
        &mut drng,
        "model.dfly_layers.lm_head",
        vocab,
        h,
        0.04,
    );

    // Low-rank SwiGLU logit correction (INT4-G128 projections + BF16 norms/scales).
    dts.push((
        "model.dfly_layers.logit_correction.hidden_norm.weight".to_owned(),
        Dtype::BF16,
        vec![h],
        rand_norm_bf16(&mut drng, h, 1.0, 0.1),
    ));
    dts.push((
        "model.dfly_layers.logit_correction.embed_norm.weight".to_owned(),
        Dtype::BF16,
        vec![h],
        rand_norm_bf16(&mut drng, h, 1.0, 0.1),
    ));
    push_int4_g128(
        &mut dts,
        &mut drng,
        "model.dfly_layers.logit_correction.gate_proj",
        lc_inter,
        2 * h,
        0.03,
    );
    push_int4_g128(
        &mut dts,
        &mut drng,
        "model.dfly_layers.logit_correction.up_proj",
        lc_inter,
        2 * h,
        0.03,
    );
    push_int4_g128(
        &mut dts,
        &mut drng,
        "model.dfly_layers.logit_correction.down_proj",
        lc_rank,
        lc_inter,
        0.03,
    );
    push_int4_g128(
        &mut dts,
        &mut drng,
        "model.dfly_layers.logit_correction.out_proj",
        vocab,
        lc_rank,
        0.04,
    );
    dts.push((
        "model.dfly_layers.logit_correction.slot_scale".to_owned(),
        Dtype::F32,
        vec![5],
        f32_bytes(&[0.91, 1.15, 1.20, 1.24, 1.27]),
    ));

    // Confidence head taking `[h_slot, lc_feat]` (`128 + 16 = 144`).
    // Positive bias ensures high confidence (> 0.70) so all 5 slots run during parity tests.
    dts.push((
        "model.dfly_layers.confidence_head.proj.weight".to_owned(),
        Dtype::F32,
        vec![1, h + lc_rank],
        rand_f32(&mut drng, h + lc_rank, 0.05),
    ));
    dts.push((
        "model.dfly_layers.confidence_head.proj.bias".to_owned(),
        Dtype::F32,
        vec![1],
        f32_bytes(&[2.2]),
    ));

    write_safetensors(dfly_dir, &dts);
}
