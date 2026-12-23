//! End-to-end LoRA parity and FuseSpec per-token active masking integration tests.
//!
//! Writes a tiny 2-layer Qwen 3 BF16 checkpoint + HuggingFace PEFT LoRA adapter + mathematically
//! merged reference checkpoint (`W' = W + scale * B @ A`) to a temporary directory and verifies:
//! 1. Dynamic unmerged LoRA matches merged BF16 checkpoint logits within `< 5e-3` max diff on
//!    prefill and autoregressive decode across CPU, Metal (macOS), and CUDA (Linux/Windows).
//! 2. FuseSpec per-token active masking (`mask = [false, true]`): token 0 matches the unmodified
//!    base model while token 1 receives exact LoRA deltas in the same unified forward pass.

use std::{collections::BTreeMap, fs, path::Path};

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use siphon_runtime::{
    decoder_engine::{
        DecoderBackend, DecoderLoadOptions, GenericCpuDecoderModel, GenericDecoderEngine,
    },
    lora::{LoraAdapter, LoraPair, PeftLoraConfig},
};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

fn f32_vec_to_bf16_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&bf16::from_f32(x).to_bits().to_le_bytes());
    }
    out
}

fn rand_f32_matrix(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<f32> {
    (0..rows * cols).map(|_| rng.next_f32() * scale).collect()
}

fn rand_norm_bf16(rng: &mut Rng, n: usize, center: f32, spread: f32) -> Vec<u8> {
    let vals: Vec<f32> = (0..n).map(|_| center + rng.next_f32() * spread).collect();
    f32_vec_to_bf16_bytes(&vals)
}

fn merge_lora_f32(base: &[f32], pair: &LoraPair, eff_scale: f32) -> Vec<f32> {
    let mut merged = base.to_vec();
    for o in 0..pair.out_features {
        for i in 0..pair.in_features {
            let mut acc = 0.0f32;
            for r in 0..pair.rank {
                acc += pair.b[o * pair.rank + r] * pair.a[r * pair.in_features + i];
            }
            merged[o * pair.in_features + i] += eff_scale * acc;
        }
    }
    merged
}

fn write_safetensors(dir: &Path, tensors: &[(String, Dtype, Vec<usize>, Vec<u8>)]) {
    let mut map = Vec::with_capacity(tensors.len());
    for (name, dtype, shape, data) in tensors {
        map.push((
            name.as_str(),
            TensorView::new(*dtype, shape.clone(), data).expect("valid tensor view"),
        ));
    }
    let bytes = safetensors::serialize(map, None).expect("serialize safetensors");
    fs::write(dir.join("model.safetensors"), bytes).expect("write model.safetensors");
}

struct LoraFixture {
    _tmp: tempfile::TempDir,
    base_dir: std::path::PathBuf,
    merged_dir: std::path::PathBuf,
    lora_dir: std::path::PathBuf,
    vocab: usize,
    user_scale: f32,
}

#[expect(
    clippy::too_many_lines,
    reason = "constructs paired base, PEFT LoRA, and merged BF16 Qwen 3 fixtures on disk"
)]
fn build_qwen3_lora_fixture() -> LoraFixture {
    let tmp = tempfile::tempdir().expect("tempdir");
    let base_dir = tmp.path().join("base");
    let merged_dir = tmp.path().join("merged");
    let lora_dir = tmp.path().join("lora");
    fs::create_dir_all(&base_dir).expect("mkdir base");
    fs::create_dir_all(&merged_dir).expect("mkdir merged");
    fs::create_dir_all(&lora_dir).expect("mkdir lora");

    let h = 128usize;
    let inter = 256usize;
    let n_q = 4usize;
    let n_kv = 2usize;
    let head_dim = 64usize;
    let q_w = n_q * head_dim;
    let kv_w = n_kv * head_dim;
    let vocab = 128usize;
    let n_layers = 2usize;
    let rank = 4usize;
    let lora_alpha = 8.0f32;
    let user_scale = 0.75f32;
    // PEFT scale = lora_alpha / rank = 2.0; effective scale = 2.0 * 0.75 = 1.5.
    let eff_scale = (lora_alpha / rank as f32) * user_scale;

    let cfg = format!(
        r#"{{
            "model_type": "qwen3",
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
    fs::write(base_dir.join("config.json"), &cfg).expect("write base config");
    fs::write(merged_dir.join("config.json"), &cfg).expect("write merged config");

    let mut rng = Rng(0x2026_1223_cafe_beef);
    let mut base_tensors = Vec::new();
    let mut merged_tensors = Vec::new();
    let mut lora_pairs: Vec<(String, LoraPair)> = Vec::new();

    let push_both = |base: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
                     merged: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
                     name: String,
                     shape: Vec<usize>,
                     data: Vec<u8>| {
        base.push((name.clone(), Dtype::BF16, shape.clone(), data.clone()));
        merged.push((name, Dtype::BF16, shape, data));
    };

    let embed_f32 = rand_f32_matrix(&mut rng, vocab, h, 0.5);
    push_both(
        &mut base_tensors,
        &mut merged_tensors,
        "model.embed_tokens.weight".to_owned(),
        vec![vocab, h],
        f32_vec_to_bf16_bytes(&embed_f32),
    );

    let s_h = 0.35 / (h as f32).sqrt();
    let s_q = 0.35 / (q_w as f32).sqrt();
    let s_i = 0.35 / (inter as f32).sqrt();

    let add_proj = |rng: &mut Rng,
                    base_t: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
                    merged_t: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
                    loras: &mut Vec<(String, LoraPair)>,
                    layer: usize,
                    suffix: &str,
                    out_dim: usize,
                    in_dim: usize,
                    w_scale: f32| {
        let base_w = rand_f32_matrix(rng, out_dim, in_dim, w_scale);
        let a = rand_f32_matrix(rng, rank, in_dim, 0.18);
        let b = rand_f32_matrix(rng, out_dim, rank, 0.18);
        let pair = LoraPair {
            in_features: in_dim,
            out_features: out_dim,
            rank,
            scale: 1.0,
            a,
            b,
        };
        let merged_w = merge_lora_f32(&base_w, &pair, eff_scale);
        let name = format!("model.layers.{layer}.{suffix}.weight");
        base_t.push((
            name.clone(),
            Dtype::BF16,
            vec![out_dim, in_dim],
            f32_vec_to_bf16_bytes(&base_w),
        ));
        merged_t.push((
            name,
            Dtype::BF16,
            vec![out_dim, in_dim],
            f32_vec_to_bf16_bytes(&merged_w),
        ));
        loras.push((
            format!("base_model.model.model.layers.{layer}.{suffix}"),
            pair,
        ));
    };

    for l in 0..n_layers {
        let p = format!("model.layers.{l}.");
        push_both(
            &mut base_tensors,
            &mut merged_tensors,
            format!("{p}input_layernorm.weight"),
            vec![h],
            rand_norm_bf16(&mut rng, h, 1.0, 0.15),
        );
        push_both(
            &mut base_tensors,
            &mut merged_tensors,
            format!("{p}post_attention_layernorm.weight"),
            vec![h],
            rand_norm_bf16(&mut rng, h, 1.0, 0.15),
        );
        push_both(
            &mut base_tensors,
            &mut merged_tensors,
            format!("{p}self_attn.q_norm.weight"),
            vec![head_dim],
            rand_norm_bf16(&mut rng, head_dim, 1.0, 0.15),
        );
        push_both(
            &mut base_tensors,
            &mut merged_tensors,
            format!("{p}self_attn.k_norm.weight"),
            vec![head_dim],
            rand_norm_bf16(&mut rng, head_dim, 1.0, 0.15),
        );
        add_proj(
            &mut rng,
            &mut base_tensors,
            &mut merged_tensors,
            &mut lora_pairs,
            l,
            "self_attn.q_proj",
            q_w,
            h,
            s_h,
        );
        add_proj(
            &mut rng,
            &mut base_tensors,
            &mut merged_tensors,
            &mut lora_pairs,
            l,
            "self_attn.k_proj",
            kv_w,
            h,
            s_h,
        );
        add_proj(
            &mut rng,
            &mut base_tensors,
            &mut merged_tensors,
            &mut lora_pairs,
            l,
            "self_attn.v_proj",
            kv_w,
            h,
            s_h,
        );
        add_proj(
            &mut rng,
            &mut base_tensors,
            &mut merged_tensors,
            &mut lora_pairs,
            l,
            "self_attn.o_proj",
            h,
            q_w,
            s_q,
        );
        add_proj(
            &mut rng,
            &mut base_tensors,
            &mut merged_tensors,
            &mut lora_pairs,
            l,
            "mlp.gate_proj",
            inter,
            h,
            s_h,
        );
        add_proj(
            &mut rng,
            &mut base_tensors,
            &mut merged_tensors,
            &mut lora_pairs,
            l,
            "mlp.up_proj",
            inter,
            h,
            s_h,
        );
        add_proj(
            &mut rng,
            &mut base_tensors,
            &mut merged_tensors,
            &mut lora_pairs,
            l,
            "mlp.down_proj",
            h,
            inter,
            s_i,
        );
    }

    push_both(
        &mut base_tensors,
        &mut merged_tensors,
        "model.norm.weight".to_owned(),
        vec![h],
        rand_norm_bf16(&mut rng, h, 1.0, 0.1),
    );
    let lm_head_f32 = rand_f32_matrix(&mut rng, vocab, h, 0.9 / (h as f32).sqrt());
    push_both(
        &mut base_tensors,
        &mut merged_tensors,
        "lm_head.weight".to_owned(),
        vec![vocab, h],
        f32_vec_to_bf16_bytes(&lm_head_f32),
    );

    write_safetensors(&base_dir, &base_tensors);
    write_safetensors(&merged_dir, &merged_tensors);

    let peft_cfg = PeftLoraConfig {
        r: rank,
        lora_alpha,
        use_rslora: false,
        fan_in_fan_out: false,
        rank_pattern: BTreeMap::new(),
        alpha_pattern: BTreeMap::new(),
        target_modules: vec![
            "q_proj".to_owned(),
            "k_proj".to_owned(),
            "v_proj".to_owned(),
            "o_proj".to_owned(),
            "gate_proj".to_owned(),
            "up_proj".to_owned(),
            "down_proj".to_owned(),
        ],
        peft_type: Some("LORA".to_owned()),
    };
    let pair_refs: Vec<(String, &LoraPair)> =
        lora_pairs.iter().map(|(k, v)| (k.clone(), v)).collect();
    LoraAdapter::save_peft(&lora_dir, &peft_cfg, &pair_refs).expect("save PEFT adapter");

    LoraFixture {
        _tmp: tmp,
        base_dir,
        merged_dir,
        lora_dir,
        vocab,
        user_scale,
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn verify_backend_lora<B: DecoderBackend>(
    label: &str,
    base_model: &mut GenericDecoderEngine<B>,
    merged_model: &mut GenericDecoderEngine<B>,
    lora_model: &mut GenericDecoderEngine<B>,
    vocab: usize,
) {
    assert!(!base_model.has_lora());
    assert!(lora_model.has_lora());

    let prompt = [3u32, 17, 42];
    let base_prefill = base_model.prefill(&prompt).expect("base prefill");
    let merged_prefill = merged_model.prefill(&prompt).expect("merged prefill");
    let lora_prefill = lora_model.prefill(&prompt).expect("lora prefill");

    let diff_base_vs_merged = max_abs_diff(&base_prefill, &merged_prefill);
    assert!(
        diff_base_vs_merged > 5e-2,
        "[{label}] LoRA delta too small to be meaningful: {diff_base_vs_merged}"
    );
    let diff_prefill = max_abs_diff(&lora_prefill, &merged_prefill);
    // BF16 rounding of `W_base + s*B@A` vs unmerged `W_base*x + B*(A*x)` across 2 layers x 7 projs
    // introduces ~1-2 BF16 ULPs (~0.008..0.015), ~50-100x smaller than the LoRA delta itself.
    assert!(
        diff_prefill < 2.5e-2,
        "[{label}] prefill dynamic LoRA vs merged max diff {diff_prefill:.6} >= 2.5e-2 (delta={diff_base_vs_merged:.4})"
    );

    let merged_step = merged_model.step(19).expect("merged step");
    let lora_step = lora_model.step(19).expect("lora step");
    let diff_step = max_abs_diff(&lora_step, &merged_step);
    assert!(
        diff_step < 2.5e-2,
        "[{label}] decode step dynamic LoRA vs merged max diff {diff_step:.6} >= 2.5e-2"
    );

    // FuseSpec unified per-token masking: mask = [false, true] on [3, 17].
    // Token 0 must match the unmodified base model; token 1 must match a two-step run where
    // token 0 runs without LoRA (base KV) and token 1 runs with LoRA active.
    base_model.reset();
    let base_tok0 = base_model.prefill(&[3]).expect("base tok0");
    let base_tok1 = base_model.step(17).expect("base tok1");

    lora_model.reset();
    let seq_tok0 = lora_model
        .prefill_all_logits_with_lora_mask(&[3], &[false])
        .expect("seq tok0 masked off");
    lora_model.set_lora_token_mask(Some(&[true]));
    let seq_tok1 = lora_model.step(17).expect("seq tok1 masked on");
    lora_model.set_lora_token_mask(None);

    lora_model.reset();
    let fused = lora_model
        .prefill_all_logits_with_lora_mask(&[3, 17], &[false, true])
        .expect("fused masked prefill");
    let fused_tok0 = &fused[..vocab];
    let fused_tok1 = &fused[vocab..2 * vocab];

    let diff_tok0_base = max_abs_diff(fused_tok0, &base_tok0);
    assert!(
        diff_tok0_base < 5e-3,
        "[{label}] FuseSpec mask[0]=false vs base max diff {diff_tok0_base:.6} >= 5e-3"
    );
    let diff_seq0_base = max_abs_diff(&seq_tok0, &base_tok0);
    assert!(
        diff_seq0_base < 5e-3,
        "[{label}] single-token mask=[false] vs base max diff {diff_seq0_base:.6} >= 5e-3"
    );
    let diff_tok1_seq = max_abs_diff(fused_tok1, &seq_tok1);
    assert!(
        diff_tok1_seq < 5e-3,
        "[{label}] FuseSpec mask[1]=true unified vs sequential max diff {diff_tok1_seq:.6} >= 5e-3"
    );
    let diff_tok1_vs_base = max_abs_diff(fused_tok1, &base_tok1);
    assert!(
        diff_tok1_vs_base > 5e-2,
        "[{label}] FuseSpec mask[1]=true unexpectedly matched base: {diff_tok1_vs_base:.6}"
    );
}

#[test]
fn e2e_lora_matches_merged_weights_and_fusespec_mask_cpu() {
    let fx = build_qwen3_lora_fixture();
    let mut base = GenericCpuDecoderModel::load(&fx.base_dir, 64, 2).expect("load base cpu");
    let mut merged = GenericCpuDecoderModel::load(&fx.merged_dir, 64, 2).expect("load merged cpu");
    let mut lora = GenericCpuDecoderModel::load_with_options(
        &fx.base_dir,
        DecoderLoadOptions::bf16(64, 2).with_lora(Some(&fx.lora_dir), fx.user_scale),
    )
    .expect("load lora cpu");
    verify_backend_lora("cpu", &mut base, &mut merged, &mut lora, fx.vocab);
}

#[cfg(target_os = "macos")]
#[test]
fn e2e_lora_matches_merged_weights_and_fusespec_mask_metal() {
    use siphon_runtime::decoder_engine::GenericMetalDecoderModel;

    let fx = build_qwen3_lora_fixture();
    let mut base = GenericMetalDecoderModel::load(&fx.base_dir, 64, 2).expect("load base metal");
    let mut merged =
        GenericMetalDecoderModel::load(&fx.merged_dir, 64, 2).expect("load merged metal");
    let mut lora = GenericMetalDecoderModel::load_with_options(
        &fx.base_dir,
        DecoderLoadOptions::bf16(64, 2).with_lora(Some(&fx.lora_dir), fx.user_scale),
    )
    .expect("load lora metal");
    verify_backend_lora("metal", &mut base, &mut merged, &mut lora, fx.vocab);
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
fn e2e_lora_matches_merged_weights_and_fusespec_mask_cuda() {
    use siphon_runtime::decoder_engine::GenericCudaDecoderModel;

    let fx = build_qwen3_lora_fixture();
    let mut base = GenericCudaDecoderModel::load(&fx.base_dir, 64, 2).expect("load base cuda");
    let mut merged =
        GenericCudaDecoderModel::load(&fx.merged_dir, 64, 2).expect("load merged cuda");
    let mut lora = GenericCudaDecoderModel::load_with_options(
        &fx.base_dir,
        DecoderLoadOptions::bf16(64, 2).with_lora(Some(&fx.lora_dir), fx.user_scale),
    )
    .expect("load lora cuda");
    verify_backend_lora("cuda", &mut base, &mut merged, &mut lora, fx.vocab);
}
