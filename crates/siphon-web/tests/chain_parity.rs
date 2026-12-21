//! Live GPU parity test: verifies that `prefill_batch` + GPU-chained `forward_greedy_chunk(16)`
//! produces bit-exact identical token IDs to step-by-step `forward()` + CPU argmax!

#![cfg(not(target_arch = "wasm32"))]

use siphon_web::manifest::{Manifest, ModelConfig, ShardMeta, TensorEntry};
use siphon_web::wgpu_backend::WgpuBackend;
use std::collections::HashMap;

#[expect(
    clippy::too_many_lines,
    reason = "builds a synthetic 2-layer Q4_0/Q8_0 test manifest and shard"
)]
fn build_synthetic_model() -> (Manifest, Vec<Vec<u8>>) {
    let cfg = ModelConfig {
        vocab_size: 256,
        seq_len: 128,
        n_layer: 2,
        n_head: 4,
        n_kv_head: 2,
        n_embd: 256,
        mlp_hidden: 512,
        rope_base: 10000.0,
        rms_eps: 1e-6,
        tie_weights: true,
        use_qk_norm: true,
        use_attn_gate: true,
        use_branch_scale: true,
        use_value_residual: true,
        use_x0_skip: true,
    };
    let d = cfg.n_embd;
    let hd = d / cfg.n_head;
    let kv_dim = cfg.n_kv_head * hd;
    let mut shard0 = Vec::<u8>::new();
    let mut tensors = HashMap::new();
    let mut rng: u64 = 0x1234_5678_9abc_def0;
    let mut next_u32 = || -> u32 {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (rng >> 32) as u32
    };

    let mut push_bytes = |name: &str, bytes: &[u8], shape: Vec<usize>, dtype: &str| {
        while !shard0.len().is_multiple_of(4) {
            shard0.push(0);
        }
        let off = shard0.len();
        shard0.extend_from_slice(bytes);
        tensors.insert(
            name.to_owned(),
            TensorEntry {
                shard: 0,
                byte_offset: off,
                byte_length: bytes.len(),
                shape,
                dtype: dtype.to_owned(),
            },
        );
    };

    // Deterministic non-trivial Q8_0 wte
    let wte_q: Vec<u32> = (0..(cfg.vocab_size * d / 4)).map(|_| next_u32()).collect();
    // f16 0.05 (~0x2A66) packed in pairs
    let f16_pair: u32 = 0x2A66_2A66;
    let wte_s = vec![f16_pair; cfg.vocab_size * d / 64];
    push_bytes(
        "wte.quants",
        bytemuck::cast_slice(&wte_q),
        vec![cfg.vocab_size, d],
        "q8_0",
    );
    push_bytes(
        "wte.scales",
        bytemuck::cast_slice(&wte_s),
        vec![cfg.vocab_size, d / 32],
        "f16",
    );

    for i in 0..cfg.n_layer {
        if i > 0 {
            push_bytes(
                &format!("blocks.{i}.x0_lambda_r"),
                bytemuck::bytes_of(&0.9_f32),
                vec![1],
                "f32",
            );
            push_bytes(
                &format!("blocks.{i}.x0_lambda_0"),
                bytemuck::bytes_of(&0.1_f32),
                vec![1],
                "f32",
            );
            let vlam = vec![0.2_f32; cfg.n_kv_head];
            push_bytes(
                &format!("blocks.{i}.attn.v_lambda_logit"),
                bytemuck::cast_slice(&vlam),
                vec![cfg.n_kv_head],
                "f32",
            );
        }
        let gate: Vec<f32> = (0..(cfg.n_head * d))
            .map(|j| ((j as f32) * 0.03).sin() * 0.05)
            .collect();
        push_bytes(
            &format!("blocks.{i}.attn.c_gate.weight"),
            bytemuck::cast_slice(&gate),
            vec![cfg.n_head, d],
            "f32",
        );
        push_bytes(
            &format!("blocks.{i}.alpha_attn"),
            bytemuck::bytes_of(&0.8_f32),
            vec![1],
            "f32",
        );
        push_bytes(
            &format!("blocks.{i}.alpha_mlp"),
            bytemuck::bytes_of(&0.8_f32),
            vec![1],
            "f32",
        );

        for (suffix, m, k) in [
            ("attn.c_attn.weight", d + 2 * kv_dim, d),
            ("attn.c_proj.weight", d, d),
            ("mlp.c_fc.weight", cfg.mlp_hidden, d),
            ("mlp.c_proj.weight", d, cfg.mlp_hidden),
        ] {
            let q: Vec<u32> = (0..(m * k / 8)).map(|_| next_u32()).collect();
            let s = vec![0x2666_2666_u32; m * k / 64]; // ~0.025 f16
            push_bytes(
                &format!("blocks.{i}.{suffix}.quants"),
                bytemuck::cast_slice(&q),
                vec![m, k],
                "q4_0",
            );
            push_bytes(
                &format!("blocks.{i}.{suffix}.scales"),
                bytemuck::cast_slice(&s),
                vec![m, k / 32],
                "f16",
            );
        }
    }

    let total_bytes = shard0.len();
    let manifest = Manifest {
        format: "laminar-webgpu-q4_0-v1".to_owned(),
        group_size: 32,
        config: cfg,
        total_bytes,
        shards: vec![ShardMeta {
            file: "shard_0.bin".to_owned(),
            byte_length: total_bytes,
        }],
        tensors,
    };
    (manifest, vec![shard0])
}

#[test]
fn gpu_chained_greedy_16_matches_step_by_step_exactly() {
    pollster::block_on(async {
        let (manifest, shards) = build_synthetic_model();
        let mut gpu = WgpuBackend::new(manifest, &shards, 128)
            .await
            .expect("WgpuBackend init");

        let prompt = [3u32, 17, 42, 99, 5, 128, 7, 200, 11];

        // 1. Reference: 1-by-1 prefill + 1-by-1 forward() + CPU argmax for 16 tokens
        gpu.reset();
        for &tok in &prompt[..prompt.len() - 1] {
            let _ = gpu.forward(tok, false).await.unwrap();
        }
        let mut ref_gen = Vec::new();
        let mut cur = *prompt.last().unwrap();
        for _ in 0..16 {
            let logits = gpu.forward(cur, true).await.unwrap();
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            ref_gen.push(next);
            cur = next;
        }
        let ref_pos = gpu.pos();

        // 2. Optimized: prefill_batch + GPU-chained forward_greedy_chunk(16) (ONE mapAsync!)
        gpu.reset();
        gpu.prefill_batch(&prompt[..prompt.len() - 1]).unwrap();
        let chain_gen = gpu
            .forward_greedy_chunk(*prompt.last().unwrap(), 16)
            .await
            .unwrap();
        assert_eq!(gpu.pos(), ref_pos);
        assert_eq!(
            chain_gen, ref_gen,
            "GPU-chained 16-token decode must be bit-exact with 1-by-1 forward!"
        );

        // 3. Also verify diagnostic breakdown runs cleanly
        let (empty_ms, diag) = gpu.bench_breakdown(|| 0.0).await.unwrap();
        assert!(empty_ms >= 0.0);
        assert!(diag.contains("chain16="), "diag={diag}");
    });
}
