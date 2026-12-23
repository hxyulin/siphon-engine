//! Synthetic CPU == Metal parity, T16 + NVFP4 KV + INT8 lm_head, speculative session,
//! and zero-copy `mmap` Metal buffer unit tests (macOS Apple Silicon).

use std::fs::File;
use std::io::Write as _;
use std::sync::Arc;

use half::f16;
use memmap2::Mmap;

use super::{Dsv41MetalBatchSession, Dsv41MetalEngine, Dsv41MetalOptions, Dsv41MetalSpecSession};
use crate::dsv41::{
    Dsv41CaptureOpts, Dsv41Config, Dsv41CpuEngine, Dsv41ExpertWeight, Dsv41ModelWeights,
    Dsv41SpecMode,
};
use crate::metal::device::MetalDevice;
use crate::nvfp4_host::bf16_bits_to_f32;
use crate::t16::{encode_row_t16, t16_chunk_bytes};

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map_or(0, |(i, _)| i as u32)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom == 0.0 {
        1.0
    } else {
        (dot / denom) as f32
    }
}

fn make_separated_synthetic_small(seed: u64) -> (Dsv41Config, Arc<Dsv41ModelWeights>) {
    // Same pattern as `dsv41_cuda_matches_cpu_parity`: clear per-expert router bias separation
    // and vocab_size=32 so synthetic Gaussian ties don't sit below BF16 ULP (~0.002).
    let mut cfg = Dsv41Config::synthetic_small();
    cfg.vocab_size = 32;
    cfg.image_token_id = 31;
    cfg.dspark_noise_token_id = 30;
    cfg.engram_compressed_vocab_size = 32;
    let mut raw = Dsv41ModelWeights::new_synthetic(&cfg, seed);
    for (li, lw) in raw.layers.iter_mut().enumerate() {
        let ne = lw.ffn.gate_bias.len();
        for (ei, b) in lw.ffn.gate_bias.iter_mut().enumerate() {
            *b += 0.15 * (((li * 3 + ei) % ne) as f32);
        }
    }
    (cfg, Arc::new(raw))
}

#[test]
fn dsv41_metal_matches_cpu_bf16_decode_and_prefill() {
    let (cfg, weights) = make_separated_synthetic_small(7001);

    let cpu_eng = Dsv41CpuEngine::new(Arc::clone(&weights)).expect("cpu engine");
    let mut cpu_st = cpu_eng.new_state().expect("cpu state");

    let mut opts = Dsv41MetalOptions::for_config(&cfg);
    opts.kv_nvfp4 = false;
    opts.int8_lm_head = false;
    opts.host_embed = false;
    let metal_eng =
        Dsv41MetalEngine::from_weights(Arc::clone(&weights), opts).expect("metal engine");
    let mut metal_st = metal_eng.new_state().expect("metal state");

    let prompt = [4u32, 9, 15, 22, 4, 9, 15, 22, 4, 9];
    let capture = Dsv41CaptureOpts {
        full_logits: true,
        ..Dsv41CaptureOpts::default()
    };

    let cpu_pre = cpu_eng
        .forward_tokens(&mut cpu_st, &prompt, 0, &capture)
        .expect("cpu prefill");
    let metal_pre = metal_eng
        .forward_tokens_metal(&mut metal_st, &prompt, 0, &capture)
        .expect("metal prefill");

    let cpu_pre_logits = cpu_pre.logits.as_ref().expect("cpu logits");
    let metal_pre_logits = metal_pre.logits.as_ref().expect("metal logits");
    let pre_diff = max_abs_diff(cpu_pre_logits, metal_pre_logits);
    let pre_cos = cosine_sim(cpu_pre_logits, metal_pre_logits);
    eprintln!("[bf16-metal] prefill: max_abs_diff={pre_diff:.5} cos={pre_cos:.6}");
    assert!(
        pre_diff < 1e-2,
        "prefill max_abs_diff too large: {pre_diff}"
    );
    assert!(pre_cos > 0.9995, "prefill cosine sim too low: {pre_cos}");
    let vocab = cfg.vocab_size;
    for t in 0..prompt.len() {
        let ct = argmax(&cpu_pre_logits[t * vocab..(t + 1) * vocab]);
        let mt = argmax(&metal_pre_logits[t * vocab..(t + 1) * vocab]);
        assert_eq!(ct, mt, "prefill greedy token mismatch at t={t}");
    }

    let mut cur = argmax(&cpu_pre_logits[(prompt.len() - 1) * vocab..]);
    for (pos, step) in (prompt.len()..).zip(0..8) {
        let c_out = cpu_eng
            .forward_tokens(&mut cpu_st, &[cur], pos, &Dsv41CaptureOpts::default())
            .expect("cpu decode");
        let m_out = metal_eng
            .forward_tokens_metal(&mut metal_st, &[cur], pos, &Dsv41CaptureOpts::default())
            .expect("metal decode");
        let cl = c_out.logits.as_ref().expect("cpu logits");
        let ml = m_out.logits.as_ref().expect("metal logits");
        let diff = max_abs_diff(cl, ml);
        let cos = cosine_sim(cl, ml);
        eprintln!("[bf16-metal] decode step {step}: max_abs_diff={diff:.5} cos={cos:.6}");
        assert!(diff < 1e-2, "decode step {step} max_abs_diff={diff}");
        assert!(cos > 0.9995, "decode step {step} cos={cos}");
        let ct = argmax(cl);
        let mt = argmax(ml);
        assert_eq!(ct, mt, "decode greedy mismatch at step {step}");
        cur = ct;
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end T16 K3/K4 + NVFP4 KV + INT8 lm_head + host_embed parity test"
)]
fn dsv41_metal_matches_cpu_t16_k3_and_k4_with_nvfp4_kv_and_int8_lm_head() {
    // FWHT-256 requires hidden_size and moe_intermediate_size divisible by 256; NVFP4 KV requires
    // head_dim divisible by 16.
    let mut cfg = Dsv41Config::synthetic_small();
    cfg.hidden_size = 256;
    cfg.moe_intermediate_size = 256;
    cfg.num_hidden_layers = 4;
    cfg.num_nextn_predict_layers = 0;
    cfg.head_dim = 64;
    cfg.qk_rope_head_dim = 16;
    cfg.q_lora_rank = 32;
    cfg.o_lora_rank = 32;
    cfg.compress_ratios = vec![0, 2, 1, 1];
    cfg.kv_source_layer_ids = vec![1, 2];
    cfg.index_source_layer_ids = vec![1, 2, 3];
    cfg.candidate_source_layer_id = Some(2);
    cfg.engram_layer_ids = Vec::new();
    cfg.dspark_block_size = 0;
    cfg.dspark_target_layer_ids = Vec::new();

    let mut weights = Dsv41ModelWeights::new_synthetic(&cfg, 0x7160_0003);

    let encode_expert_bf16_to_t16 = |w: &Dsv41ExpertWeight, k_bits: u32| -> Dsv41ExpertWeight {
        let Dsv41ExpertWeight::Bf16 {
            data,
            num_experts,
            out_dim,
            in_dim,
        } = w
        else {
            panic!("expected synthetic Bf16 expert weight");
        };
        let n_rows = num_experts * out_dim;
        let n_chunks = in_dim / 256;
        let row_c = n_chunks * t16_chunk_bytes(k_bits);
        let mut codes = vec![0u8; n_rows * row_c];
        let mut scales_f16 = vec![f16::ZERO; n_rows * n_chunks];
        let mut row_f32 = vec![0.0f32; *in_dim];
        for r in 0..n_rows {
            for (dst, &b) in row_f32
                .iter_mut()
                .zip(&data[r * *in_dim..(r + 1) * *in_dim])
            {
                *dst = bf16_bits_to_f32(b);
            }
            encode_row_t16(
                k_bits,
                &row_f32,
                8,
                &mut codes[r * row_c..(r + 1) * row_c],
                &mut scales_f16[r * n_chunks..(r + 1) * n_chunks],
            );
        }
        let scales: Vec<u16> = scales_f16.into_iter().map(f16::to_bits).collect();
        match k_bits {
            3 => Dsv41ExpertWeight::T16K3 {
                codes,
                scales,
                num_experts: *num_experts,
                out_dim: *out_dim,
                in_dim: *in_dim,
                group_shift: 8,
            },
            4 => Dsv41ExpertWeight::T16K4 {
                codes,
                scales,
                num_experts: *num_experts,
                out_dim: *out_dim,
                in_dim: *in_dim,
                group_shift: 8,
            },
            other => panic!("unexpected k_bits {other}"),
        }
    };

    // Exercise symmetric and asymmetric (K3,K3), (K3,K4), (K4,K4), (K4,K3) T16 layers!
    let layer_ks = [(3u32, 3u32), (3u32, 4u32), (4u32, 4u32), (4u32, 3u32)];
    for (lw, &(k13, k2)) in weights.layers.iter_mut().zip(&layer_ks) {
        lw.ffn.experts_w1 = encode_expert_bf16_to_t16(&lw.ffn.experts_w1, k13);
        lw.ffn.experts_w3 = encode_expert_bf16_to_t16(&lw.ffn.experts_w3, k13);
        lw.ffn.experts_w2 = encode_expert_bf16_to_t16(&lw.ffn.experts_w2, k2);
    }

    let weights = Arc::new(weights);
    let cpu_eng = Dsv41CpuEngine::new(Arc::clone(&weights)).expect("cpu engine");

    // 1. Exact T16 parity (BF16 KV + BF16 lm_head + host_embed=true) on both T=4 verify & T=1 decode.
    let opts_exact = Dsv41MetalOptions {
        kv_nvfp4: false,
        int8_lm_head: false,
        host_embed: true,
        nocopy_mmap: true,
        load_dspark: false,
        index_k_i8: false,
        expert_cache_bytes: None,
        expert_cache_slots: None,
        expert_cache_prefetch: true,
    };
    let metal_exact =
        Dsv41MetalEngine::from_weights(Arc::clone(&weights), opts_exact).expect("metal t16 exact");
    let mut cpu_st = cpu_eng.new_state().expect("cpu state");
    let mut metal_st = metal_exact.new_state().expect("metal state");

    let prompt = [1u32, 5, 9, 13, 17, 21, 25, 29];
    let c_pre = cpu_eng
        .forward_tokens(&mut cpu_st, &prompt, 0, &Dsv41CaptureOpts::default())
        .expect("cpu prefill");
    let m_pre = metal_exact
        .forward_tokens_metal(&mut metal_st, &prompt, 0, &Dsv41CaptureOpts::default())
        .expect("metal prefill");
    let diff_pre = max_abs_diff(
        c_pre.logits.as_ref().unwrap(),
        m_pre.logits.as_ref().unwrap(),
    );
    assert!(diff_pre < 5e-2, "T16 prefill diff={diff_pre}");
    assert_eq!(
        argmax(c_pre.logits.as_ref().unwrap()),
        argmax(m_pre.logits.as_ref().unwrap())
    );

    // Multi-token verify chunk (T=4) crossing SWA ring wrap + single-token decode (T=1).
    let verify_chunk = [2u32, 14, 33, 61];
    let c_ver = cpu_eng
        .forward_tokens(
            &mut cpu_st,
            &verify_chunk,
            prompt.len(),
            &Dsv41CaptureOpts {
                full_logits: true,
                ..Dsv41CaptureOpts::default()
            },
        )
        .expect("cpu verify T=4");
    let m_ver = metal_exact
        .forward_tokens_metal(
            &mut metal_st,
            &verify_chunk,
            prompt.len(),
            &Dsv41CaptureOpts {
                full_logits: true,
                ..Dsv41CaptureOpts::default()
            },
        )
        .expect("metal verify T=4");
    let diff_ver = max_abs_diff(
        c_ver.logits.as_ref().unwrap(),
        m_ver.logits.as_ref().unwrap(),
    );
    assert!(diff_ver < 5e-2, "T16 T=4 verify diff={diff_ver}");

    let c_dec = cpu_eng
        .forward_tokens(
            &mut cpu_st,
            &[44u32],
            prompt.len() + verify_chunk.len(),
            &Dsv41CaptureOpts::default(),
        )
        .expect("cpu decode T=1");
    let m_dec = metal_exact
        .forward_tokens_metal(
            &mut metal_st,
            &[44u32],
            prompt.len() + verify_chunk.len(),
            &Dsv41CaptureOpts::default(),
        )
        .expect("metal decode T=1");
    let diff_dec = max_abs_diff(
        c_dec.logits.as_ref().unwrap(),
        m_dec.logits.as_ref().unwrap(),
    );
    assert!(diff_dec < 5e-2, "T16 T=1 decode diff={diff_dec}");
    assert_eq!(
        argmax(c_dec.logits.as_ref().unwrap()),
        argmax(m_dec.logits.as_ref().unwrap())
    );

    // 2. Compressed mode: T16 + kv_nvfp4=true + int8_lm_head=true + host_embed=true on T=4 & T=1.
    let opts_quant = Dsv41MetalOptions {
        kv_nvfp4: true,
        int8_lm_head: true,
        host_embed: true,
        nocopy_mmap: true,
        load_dspark: false,
        index_k_i8: false,
        expert_cache_bytes: None,
        expert_cache_slots: None,
        expert_cache_prefetch: true,
    };
    let metal_quant =
        Dsv41MetalEngine::from_weights(Arc::clone(&weights), opts_quant).expect("metal t16 quant");
    let mut mq_st = metal_quant.new_state().expect("metal quant state");
    let quant_pre = metal_quant
        .forward_tokens_metal(&mut mq_st, &prompt, 0, &Dsv41CaptureOpts::default())
        .expect("metal quant prefill");
    let quant_ver = metal_quant
        .forward_tokens_metal(
            &mut mq_st,
            &verify_chunk,
            prompt.len(),
            &Dsv41CaptureOpts {
                full_logits: true,
                ..Dsv41CaptureOpts::default()
            },
        )
        .expect("metal quant verify T=4");
    let quant_dec = metal_quant
        .forward_tokens_metal(
            &mut mq_st,
            &[44u32],
            prompt.len() + verify_chunk.len(),
            &Dsv41CaptureOpts::default(),
        )
        .expect("metal quant decode T=1");

    // NVFP4 KV + INT8 lm_head introduces small bounded quantization noise vs FP32 CPU.
    let q_pre_diff = max_abs_diff(
        c_pre.logits.as_ref().unwrap(),
        quant_pre.logits.as_ref().unwrap(),
    );
    let q_ver_diff = max_abs_diff(
        c_ver.logits.as_ref().unwrap(),
        quant_ver.logits.as_ref().unwrap(),
    );
    let q_dec_diff = max_abs_diff(
        c_dec.logits.as_ref().unwrap(),
        quant_dec.logits.as_ref().unwrap(),
    );
    assert!(
        q_pre_diff < 0.25 && q_ver_diff < 0.25 && q_dec_diff < 0.25,
        "T16+NVFP4-KV+INT8-head diffs too large: pre={q_pre_diff} ver={q_ver_diff} dec={q_dec_diff}"
    );
    assert!(
        quant_dec
            .logits
            .as_ref()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn dsv41_metal_spec_session_dspark_and_lookup_match_plain_greedy() {
    let (_cfg, weights) = make_separated_synthetic_small(7001);

    // Reference CPU greedy trajectory.
    let cpu_eng = Dsv41CpuEngine::new(Arc::clone(&weights)).expect("cpu engine");
    let mut cpu_st = cpu_eng.new_state().expect("cpu state");
    // Prompt with repeated span so PromptLookup actively triggers & rolls back!
    let prompt = [4u32, 9, 15, 22, 4, 9, 15, 22, 4, 9];
    let n_gen = 16usize;

    let pre = cpu_eng
        .forward_tokens(&mut cpu_st, &prompt, 0, &Dsv41CaptureOpts::default())
        .expect("cpu prefill");
    let mut cpu_toks = vec![argmax(pre.logits.as_ref().unwrap())];
    let mut pos = prompt.len();
    while cpu_toks.len() < n_gen {
        let last = *cpu_toks.last().unwrap();
        let out = cpu_eng
            .forward_tokens(&mut cpu_st, &[last], pos, &Dsv41CaptureOpts::default())
            .expect("cpu decode");
        cpu_toks.push(argmax(out.logits.as_ref().unwrap()));
        pos += 1;
    }

    let opts = Dsv41MetalOptions {
        kv_nvfp4: false,
        int8_lm_head: false,
        host_embed: true,
        nocopy_mmap: true,
        load_dspark: true,
        index_k_i8: false,
        expert_cache_bytes: None,
        expert_cache_slots: None,
        expert_cache_prefetch: true,
    };
    let metal_eng =
        Arc::new(Dsv41MetalEngine::from_weights(Arc::clone(&weights), opts).expect("metal engine"));

    let mut plain_toks: Option<Vec<u32>> = None;
    for mode in [
        Dsv41SpecMode::None,
        Dsv41SpecMode::PromptLookup,
        Dsv41SpecMode::DSpark,
        Dsv41SpecMode::DSparkWithLookup,
        Dsv41SpecMode::DSparkTree,
    ] {
        let mut session =
            Dsv41MetalSpecSession::new(Arc::clone(&metal_eng), mode).expect("metal spec session");
        let got = session.generate(&prompt, n_gen).expect("metal generate");
        if let Some(ref plain) = plain_toks {
            assert_eq!(
                &got, plain,
                "Metal spec session mode {mode:?} diverged from Metal Plain!"
            );
        } else {
            plain_toks = Some(got.clone());
        }
        assert_eq!(
            got, cpu_toks,
            "Metal spec session mode {mode:?} diverged from CPU greedy reference!"
        );
        let st = session.stats();
        assert_eq!(st.total_tokens, n_gen - 1);
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end ratio=4 multi-wrap rollback vs direct Metal and CPU parity test"
)]
fn dsv41_metal_r4_compressor_multi_wrap_rollback_matches_cpu() {
    // Exercise `dsv41_comp_pool_rmsnorm` + GPU undo buffers when `seq_len (6) > ratio (4)`
    // wraps the compressor ring buffer and rolls back to every intermediate `delta in 0..=6`.
    let (mut cfg, _) = make_separated_synthetic_small(7001);
    cfg.compress_ratios = vec![0, 0, 4, 4, 1, 1, 0, 0];
    let mut raw = Dsv41ModelWeights::new_synthetic(&cfg, 7001);
    for (li, lw) in raw.layers.iter_mut().enumerate() {
        let ne = lw.ffn.gate_bias.len();
        for (ei, b) in lw.ffn.gate_bias.iter_mut().enumerate() {
            *b += 0.35 * (((li * 3 + ei) % ne) as f32);
        }
    }
    let weights = Arc::new(raw);
    let cpu_eng = Dsv41CpuEngine::new(Arc::clone(&weights)).expect("cpu engine");
    let opts = Dsv41MetalOptions {
        kv_nvfp4: false,
        int8_lm_head: false,
        host_embed: false,
        nocopy_mmap: true,
        load_dspark: false,
        index_k_i8: false,
        expert_cache_bytes: None,
        expert_cache_slots: None,
        expert_cache_prefetch: true,
    };
    let metal_eng =
        Dsv41MetalEngine::from_weights(Arc::clone(&weights), opts).expect("metal engine");

    let prefix = [3u32, 7, 11, 19, 25, 2]; // start_pos = 6 (slot 2 of ratio 4)
    let draft = [5u32, 9, 13, 17, 21, 27]; // seq_len = 6 > ratio = 4 (wraps slots 2,3,0,1,2,3)
    let followup = [14u32, 28];
    let cap0 = Dsv41CaptureOpts::default();
    let snap_cap = Dsv41CaptureOpts {
        record_rollback_snapshot: true,
        ..cap0.clone()
    };
    let full_cap = Dsv41CaptureOpts {
        full_logits: true,
        ..cap0.clone()
    };

    for delta in 0..=draft.len() {
        let mut cpu_st = cpu_eng.new_state().expect("cpu state");
        let mut metal_roll_st = metal_eng.new_state().expect("metal rollback state");
        let mut metal_dir_st = metal_eng.new_state().expect("metal direct state");

        let _ = cpu_eng
            .forward_tokens(&mut cpu_st, &prefix, 0, &cap0)
            .expect("cpu prefix");
        let _ = metal_eng
            .forward_tokens_metal(&mut metal_roll_st, &prefix, 0, &cap0)
            .expect("metal roll prefix");
        let _ = metal_eng
            .forward_tokens_metal(&mut metal_dir_st, &prefix, 0, &cap0)
            .expect("metal dir prefix");

        // Metal rollback path: run full 6-token draft with snapshot, then rollback to `prefix + delta`.
        let _ = metal_eng
            .forward_tokens_metal(&mut metal_roll_st, &draft, prefix.len(), &snap_cap)
            .expect("metal draft");
        metal_roll_st
            .rollback_to(prefix.len() + delta)
            .expect("metal rollback");

        // Direct CPU & Metal paths advance by `delta` tokens without rollback.
        if delta > 0 {
            let _ = cpu_eng
                .forward_tokens(&mut cpu_st, &draft[..delta], prefix.len(), &cap0)
                .expect("cpu accepted");
            let _ = metal_eng
                .forward_tokens_metal(&mut metal_dir_st, &draft[..delta], prefix.len(), &cap0)
                .expect("metal direct accepted");
        }
        let c_out = cpu_eng
            .forward_tokens(&mut cpu_st, &followup, prefix.len() + delta, &full_cap)
            .expect("cpu followup");
        let m_roll = metal_eng
            .forward_tokens_metal(
                &mut metal_roll_st,
                &followup,
                prefix.len() + delta,
                &full_cap,
            )
            .expect("metal roll followup");
        let m_dir = metal_eng
            .forward_tokens_metal(
                &mut metal_dir_st,
                &followup,
                prefix.len() + delta,
                &full_cap,
            )
            .expect("metal dir followup");

        let cl = c_out.logits.as_ref().unwrap();
        let mrl = m_roll.logits.as_ref().unwrap();
        let mdl = m_dir.logits.as_ref().unwrap();
        let roll_vs_dir = max_abs_diff(mrl, mdl);
        assert!(
            roll_vs_dir == 0.0,
            "r=4 multi-wrap rollback delta={delta} Metal rollback vs direct not bit-exact: max_abs_diff={roll_vs_dir}"
        );
        let diff = max_abs_diff(cl, mrl);
        let cos = cosine_sim(cl, mrl);
        assert!(
            diff < 5e-2 && cos > 0.995,
            "r=4 multi-wrap rollback delta={delta} vs CPU diverged: max_abs_diff={diff} cos={cos}"
        );
        let vocab = cfg.vocab_size;
        for t in 0..followup.len() {
            assert_eq!(
                argmax(&cl[t * vocab..(t + 1) * vocab]),
                argmax(&mrl[t * vocab..(t + 1) * vocab]),
                "r=4 multi-wrap rollback delta={delta} greedy mismatch at followup t={t}"
            );
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "direct MSL kernel vs CPU reference parity test for dsv41_comp_pool_rmsnorm"
)]
fn dsv41_metal_comp_pool_rmsnorm_exact_parity_vs_cpu() {
    use super::glue::Dsv41MetalGlueKernels;
    use super::{f32_slice_as_bytes, f32_slice_to_bf16_bits, u16_slice_as_bytes};
    use crate::dsv41::cpu::rms_norm_f32;
    use half::bf16;

    let dev = MetalDevice::system_default().expect("metal device");
    let glue = Dsv41MetalGlueKernels::compile(&dev).expect("compile glue");

    let hd = 512usize;
    let ratio = 4usize;
    let start_pos = 6usize;
    let seq_len = 6usize; // wraps slots 2, 3, 0, 1, 2, 3 and emits 2 latents at cpos = [4, 8]
    let eps = 1e-6_f32;
    let n_new = (start_pos + seq_len) / ratio - start_pos / ratio;
    assert_eq!(n_new, 2);

    let init_kv: Vec<f32> = (0..ratio * hd)
        .map(|i| ((i as f32) * 0.013).sin() * 0.7)
        .collect();
    let init_sc: Vec<f32> = (0..ratio * hd)
        .map(|i| ((i as f32) * 0.029).cos() * 1.5)
        .collect();
    let norm_w: Vec<f32> = (0..hd)
        .map(|i| 0.8 + 0.4 * ((i as f32) * 0.017).sin())
        .collect();
    let raw_f32: Vec<f32> = (0..seq_len * hd)
        .map(|i| ((i as f32) * 0.019 + 0.3).sin() * 1.2)
        .collect();
    let sc_f32: Vec<f32> = (0..seq_len * hd)
        .map(|i| ((i as f32) * 0.031 - 0.5).cos() * 2.0)
        .collect();
    let raw_bf16 = f32_slice_to_bf16_bits(&raw_f32);
    let sc_bf16 = f32_slice_to_bf16_bits(&sc_f32);

    // CPU reference
    let mut ref_kv = init_kv.clone();
    let mut ref_sc = init_sc.clone();
    let mut ref_undo_kv = vec![0.0f32; seq_len * hd];
    let mut ref_undo_sc = vec![0.0f32; seq_len * hd];
    let mut ref_out_f32 = Vec::with_capacity(n_new * hd);
    let mut ref_cpos = Vec::with_capacity(n_new);
    let mut pooled = vec![0.0f32; hd];
    let mut normed = vec![0.0f32; hd];
    for t in 0..seq_len {
        let pos = start_pos + t;
        let slot = pos % ratio;
        ref_undo_kv[t * hd..(t + 1) * hd].copy_from_slice(&ref_kv[slot * hd..(slot + 1) * hd]);
        ref_undo_sc[t * hd..(t + 1) * hd].copy_from_slice(&ref_sc[slot * hd..(slot + 1) * hd]);
        for j in 0..hd {
            ref_kv[slot * hd + j] = bf16_bits_to_f32(raw_bf16[t * hd + j]);
            ref_sc[slot * hd + j] = bf16_bits_to_f32(sc_bf16[t * hd + j]);
        }
        if (pos + 1).is_multiple_of(ratio) {
            for j in 0..hd {
                let mut m = f32::NEG_INFINITY;
                for s in 0..ratio {
                    m = m.max(ref_sc[s * hd + j]);
                }
                let mut sum = 0.0f32;
                let mut val = 0.0f32;
                for s in 0..ratio {
                    let e = (ref_sc[s * hd + j] - m).exp();
                    sum += e;
                    val += e * ref_kv[s * hd + j];
                }
                pooled[j] = val / sum;
            }
            rms_norm_f32(&pooled, &norm_w, eps, &mut normed);
            ref_out_f32.extend(
                normed
                    .iter()
                    .map(|&v| bf16_bits_to_f32(bf16::from_f32(v).to_bits())),
            );
            ref_cpos.push((pos + 1 - ratio) as u32);
        }
    }

    // Metal GPU kernel
    let comp_raw_buf = dev
        .buffer_from_bytes(u16_slice_as_bytes(&raw_bf16))
        .expect("raw");
    let comp_sc_buf = dev
        .buffer_from_bytes(u16_slice_as_bytes(&sc_bf16))
        .expect("sc");
    let kv_state_buf = dev
        .buffer_from_bytes(f32_slice_as_bytes(&init_kv))
        .expect("kv_state");
    let sc_state_buf = dev
        .buffer_from_bytes(f32_slice_as_bytes(&init_sc))
        .expect("sc_state");
    let norm_w_buf = dev
        .buffer_from_bytes(f32_slice_as_bytes(&norm_w))
        .expect("norm_w");
    let out_buf = dev
        .alloc_buffer(n_new * hd * size_of::<u16>())
        .expect("out");
    let cpos_buf = dev.alloc_buffer(n_new * size_of::<u32>()).expect("cpos");
    let undo_kv_buf = dev
        .alloc_buffer(seq_len * hd * size_of::<f32>())
        .expect("undo_kv");
    let undo_sc_buf = dev
        .alloc_buffer(seq_len * hd * size_of::<f32>())
        .expect("undo_sc");

    let mut cmd = dev.begin_cmd().expect("cmd");
    glue.comp_pool_rmsnorm(
        &mut cmd,
        (&comp_raw_buf, 0),
        (&comp_sc_buf, 0),
        (&kv_state_buf, 0),
        (&sc_state_buf, 0),
        (&norm_w_buf, 0),
        (&out_buf, 0),
        (&cpos_buf, 0),
        (&undo_kv_buf, 0),
        (&undo_sc_buf, 0),
        seq_len,
        hd,
        start_pos,
        ratio,
        eps,
        true,
    );
    cmd.commit_and_wait().expect("commit");

    assert_eq!(&cpos_buf.as_u32()[..n_new], &ref_cpos);
    assert_eq!(&kv_state_buf.as_f32()[..ratio * hd], &ref_kv);
    assert_eq!(&sc_state_buf.as_f32()[..ratio * hd], &ref_sc);
    assert_eq!(&undo_kv_buf.as_f32()[..seq_len * hd], &ref_undo_kv);
    assert_eq!(&undo_sc_buf.as_f32()[..seq_len * hd], &ref_undo_sc);
    let gpu_out_f32: Vec<f32> = out_buf.as_u16()[..n_new * hd]
        .iter()
        .map(|&b| bf16_bits_to_f32(b))
        .collect();
    let diff = max_abs_diff(&ref_out_f32, &gpu_out_f32);
    assert!(
        diff <= 1e-2,
        "dsv41_comp_pool_rmsnorm output diff vs CPU too large: {diff}"
    );
}

#[test]
fn metal_buffer_from_mmap_nocopy_roundtrip() {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ScaleParams {
        n: u32,
        gain: f32,
    }

    let dev = MetalDevice::system_default().expect("metal device");
    let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
    // Deliberately non-page-multiple size (> 16 KiB) to verify `aligned_len` rounding on Apple Silicon!
    let n_floats = 5003usize;
    let expected: Vec<f32> = (0..n_floats).map(|i| (i as f32) * 0.25 - 10.0).collect();
    let bytes: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
    tmp.write_all(&bytes).expect("write temp file");
    tmp.flush().expect("flush temp file");

    let file = File::open(tmp.path()).expect("reopen temp file");
    // SAFETY: temp file is immutable for the duration of this test.
    let mmap = Arc::new(unsafe { Mmap::map(&file) }.expect("mmap temp file"));
    let src_buf = dev
        .buffer_from_mmap_nocopy(Arc::clone(&mmap))
        .expect("zero-copy mmap MetalBuffer");
    assert!(src_buf.is_mmap_nocopy());
    assert_eq!(src_buf.len(), bytes.len());
    assert!(src_buf.capacity() >= bytes.len());

    // Execute a live GPU compute shader reading directly from the zero-copy mmap buffer!
    let lib = dev
        .compile_source(
            r"
            #include <metal_stdlib>
            using namespace metal;
            struct ScaleParams { uint n; float gain; };
            kernel void test_nocopy_read(
                device const float* src [[buffer(0)]],
                device float* dst [[buffer(1)]],
                constant ScaleParams& p [[buffer(2)]],
                uint gid [[thread_position_in_grid]]
            ) {
                if (gid < p.n) {
                    dst[gid] = src[gid] * p.gain + 1.5f;
                }
            }
            ",
        )
        .expect("compile test shader");
    let pso = dev
        .create_pipeline(&lib, "test_nocopy_read")
        .expect("pipeline");
    let dst_buf = dev.alloc_buffer(bytes.len()).expect("alloc output buffer");

    let mut cmd = dev.begin_cmd().expect("begin cmd");
    cmd.dispatch(
        &pso,
        ((n_floats as u32).div_ceil(256), 1, 1),
        (256, 1, 1),
        &[(&src_buf, 0), (&dst_buf, 0)],
        Some(&ScaleParams {
            n: n_floats as u32,
            gain: 2.0,
        }),
    );
    cmd.commit_and_wait().expect("gpu commit");

    let got = dst_buf.as_f32();
    for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
        let want = e * 2.0 + 1.5;
        assert!(
            (g - want).abs() < 1e-5,
            "mismatch at index {i}: got {g}, want {want}"
        );
    }
    // Verify clean drop order: `src_buf` drops MTLBuffer BEFORE `mmap` drops.
    drop(src_buf);
    drop(mmap);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end synthetic NVFP4->T16K4 MTP pack + repack_mtp_only + Dsv41ModelWeights::load_dir + Metal streaming DSpark spec parity vs CPU"
)]
fn dsv41_metal_dspark_t16_mtp_full_and_repack_matches_cpu() {
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::Path;

    use crate::dsv41::weights::Dsv41HcWeights;
    use crate::dsv41::{Dsv41AttentionWeights, Dsv41LinearWeight, Dsv41SpecMode};
    use crate::dsv41_pack::{Dsv41PackOptions, Dsv41PackRecipe, pack_dsv41_checkpoint};

    fn write_shard(path: &Path, tensors: &[(String, &str, Vec<usize>, Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut off = 0usize;
        for (name, dtype, shape, bytes) in tensors {
            let end = off + bytes.len();
            header.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [off, end],
                }),
            );
            off = end;
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + off);
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        for (_, _, _, bytes) in tensors {
            out.extend_from_slice(bytes);
        }
        fs::write(path, out).unwrap();
    }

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
        ts: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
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
                "BF16",
                vec![*out_dim, *in_dim],
                enc_u16(data),
            )),
            Dsv41LinearWeight::Fp32 {
                data,
                out_dim,
                in_dim,
            } => ts.push((
                format!("{prefix}.weight"),
                "F32",
                vec![*out_dim, *in_dim],
                enc_f32(data),
            )),
            other => panic!("unexpected linear weight variant in synthetic model: {other:?}"),
        }
    }

    fn push_hc(
        ts: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        hc: &Dsv41HcWeights,
    ) {
        ts.push((
            format!("{prefix}_fn"),
            "F32",
            vec![hc.fn_w.len() / hc.base.len(), hc.base.len()],
            enc_f32(&hc.fn_w),
        ));
        ts.push((
            format!("{prefix}_base"),
            "F32",
            vec![hc.base.len()],
            enc_f32(&hc.base),
        ));
        ts.push((
            format!("{prefix}_scale"),
            "F32",
            vec![3],
            enc_f32(&hc.scale),
        ));
    }

    fn push_attn_core(
        ts: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        a: &Dsv41AttentionWeights,
    ) {
        ts.push((
            format!("{prefix}.attn_sink"),
            "F32",
            vec![a.attn_sink.len()],
            enc_f32(&a.attn_sink),
        ));
        push_linear(ts, &format!("{prefix}.wq_a"), &a.wq_a);
        ts.push((
            format!("{prefix}.q_norm.weight"),
            "F32",
            vec![a.q_norm.len()],
            enc_f32(&a.q_norm),
        ));
        push_linear(ts, &format!("{prefix}.wq_b"), &a.wq_b);
        push_linear(ts, &format!("{prefix}.wkv"), &a.wkv);
        ts.push((
            format!("{prefix}.kv_norm.weight"),
            "F32",
            vec![a.kv_norm.len()],
            enc_f32(&a.kv_norm),
        ));
        push_linear(ts, &format!("{prefix}.wo_a"), &a.wo_a);
        push_linear(ts, &format!("{prefix}.wo_b"), &a.wo_b);
    }

    fn push_raw_nvfp4_experts(
        ts: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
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
            let slice = &data[e * exp_elems..(e + 1) * exp_elems];
            let lin = Dsv41LinearWeight::Bf16 {
                data: slice.to_vec(),
                out_dim: *out_dim,
                in_dim: *in_dim,
            };
            let packed = crate::dsv41_eval::quantize_linear_to_nvfp4(&lin)
                .expect("quantize synthetic expert to NVFP4");
            let Dsv41LinearWeight::Nvfp4 {
                weight, scale, gs2, ..
            } = packed
            else {
                unreachable!();
            };
            ts.push((
                format!("{ffn_prefix}.experts.{e}.{proj}.weight"),
                "U8",
                vec![*out_dim, *in_dim / 2],
                weight,
            ));
            ts.push((
                format!("{ffn_prefix}.experts.{e}.{proj}.weight_scale"),
                "F8_E4M3",
                vec![*out_dim, *in_dim / 16],
                scale,
            ));
            ts.push((
                format!("{ffn_prefix}.experts.{e}.{proj}.weight_scale_2"),
                "F32",
                vec![],
                gs2.to_le_bytes().to_vec(),
            ));
        }
    }

    let mut cfg = Dsv41Config::synthetic_small();
    cfg.vocab_size = 32;
    cfg.image_token_id = 31;
    cfg.dspark_noise_token_id = 30;
    cfg.hidden_size = 256;
    cfg.moe_intermediate_size = 256;
    cfg.num_hidden_layers = 2;
    cfg.num_nextn_predict_layers = 1;
    cfg.dspark_block_size = 4;
    cfg.dspark_target_layer_ids = vec![0, 1];
    cfg.dspark_markov_rank = 16;
    cfg.head_dim = 64;
    cfg.qk_rope_head_dim = 16;
    cfg.q_lora_rank = 32;
    cfg.o_lora_rank = 32;
    cfg.compress_ratios = vec![0, 1, 0];
    cfg.kv_source_layer_ids = vec![1];
    cfg.index_source_layer_ids = vec![1];
    cfg.candidate_source_layer_id = None;
    cfg.engram_layer_ids = Vec::new();
    cfg.engram_num_embeddings = Vec::new();
    cfg.n_routed_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.dspark_n_routed_experts = 4;
    cfg.dspark_num_experts_per_tok = 2;

    let mut synth = Dsv41ModelWeights::new_synthetic(&cfg, 0xD594_7164);
    for (li, lw) in synth.layers.iter_mut().enumerate() {
        let ne = lw.ffn.gate_bias.len();
        for (ei, b) in lw.ffn.gate_bias.iter_mut().enumerate() {
            *b += 0.35 * (((li * 3 + ei) % ne) as f32);
        }
    }
    for (mi, mtp) in synth.mtp.iter_mut().enumerate() {
        let ne = mtp.ffn.gate_bias.len();
        for (ei, b) in mtp.ffn.gate_bias.iter_mut().enumerate() {
            *b += 0.35 * (((mi * 5 + ei) % ne) as f32);
        }
    }

    let raw_dir = tempfile::tempdir().unwrap();
    let mut cfg_val = serde_json::to_value(&cfg).unwrap();
    if let Some(obj) = cfg_val.as_object_mut() {
        obj.insert(
            "model_type".to_owned(),
            serde_json::Value::String("deepseek_v41".to_owned()),
        );
    }
    fs::write(
        raw_dir.path().join("config.json"),
        serde_json::to_string_pretty(&cfg_val).unwrap(),
    )
    .unwrap();

    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();
    let mut emit_shard = |fname: &str, ts: &[(String, &str, Vec<usize>, Vec<u8>)]| {
        write_shard(&raw_dir.path().join(fname), ts);
        for (n, _, _, _) in ts {
            weight_map.insert(n.clone(), fname.to_owned());
        }
    };

    // Shard 1: embed
    let mut s_embed = Vec::new();
    push_linear(&mut s_embed, "embed", synth.embed.as_ref().unwrap());
    emit_shard("model-00001-of-00005.safetensors", &s_embed);

    // Shards 2..3: backbone layers with raw NVFP4 experts
    for (l, lw) in synth.layers.iter().enumerate() {
        let p = format!("layers.{l}");
        let mut ts = Vec::new();
        ts.push((
            format!("{p}.attn_norm.weight"),
            "F32",
            vec![cfg.hidden_size],
            enc_f32(&lw.attn_norm),
        ));
        ts.push((
            format!("{p}.ffn_norm.weight"),
            "F32",
            vec![cfg.hidden_size],
            enc_f32(&lw.ffn_norm),
        ));
        push_attn_core(&mut ts, &format!("{p}.attn"), &lw.attn);
        if let Some(ref comp) = lw.attn.compressor {
            ts.push((
                format!("{p}.attn.compressor.norm.weight"),
                "F32",
                vec![comp.norm.len()],
                enc_f32(&comp.norm),
            ));
            push_linear(&mut ts, &format!("{p}.attn.compressor.wkv"), &comp.wkv);
            if let Some(ref wg) = comp.wgate {
                push_linear(&mut ts, &format!("{p}.attn.compressor.wgate"), wg);
            }
        }
        if let Some(ref idx) = lw.attn.indexer {
            push_linear(&mut ts, &format!("{p}.attn.indexer.wq_b"), &idx.wq_b);
            push_linear(
                &mut ts,
                &format!("{p}.attn.indexer.weights_proj"),
                &idx.weights_proj,
            );
            if let Some(ref wk) = idx.wk {
                push_linear(&mut ts, &format!("{p}.attn.indexer.wk"), wk);
            }
            if let Some(ref kn) = idx.k_norm {
                ts.push((
                    format!("{p}.attn.indexer.k_norm.weight"),
                    "F32",
                    vec![kn.len()],
                    enc_f32(kn),
                ));
            }
        }
        push_hc(&mut ts, &format!("{p}.hc_attn"), &lw.hc_attn);
        push_hc(&mut ts, &format!("{p}.hc_ffn"), &lw.hc_ffn);
        push_linear(&mut ts, &format!("{p}.ffn.gate"), &lw.ffn.gate_weight);
        ts.push((
            format!("{p}.ffn.gate.bias"),
            "F32",
            vec![lw.ffn.gate_bias.len()],
            enc_f32(&lw.ffn.gate_bias),
        ));
        push_linear(
            &mut ts,
            &format!("{p}.ffn.shared_experts.w1"),
            &lw.ffn.shared_w1,
        );
        push_linear(
            &mut ts,
            &format!("{p}.ffn.shared_experts.w2"),
            &lw.ffn.shared_w2,
        );
        push_linear(
            &mut ts,
            &format!("{p}.ffn.shared_experts.w3"),
            &lw.ffn.shared_w3,
        );
        push_raw_nvfp4_experts(&mut ts, &format!("{p}.ffn"), "w1", &lw.ffn.experts_w1);
        push_raw_nvfp4_experts(&mut ts, &format!("{p}.ffn"), "w3", &lw.ffn.experts_w3);
        push_raw_nvfp4_experts(&mut ts, &format!("{p}.ffn"), "w2", &lw.ffn.experts_w2);
        emit_shard(&format!("model-{:05}-of-00005.safetensors", l + 2), &ts);
    }

    // Shard 4: head + norm
    let mut s_head = Vec::new();
    s_head.push((
        "norm.weight".to_owned(),
        "F32",
        vec![cfg.hidden_size],
        enc_f32(synth.norm.as_ref().unwrap()),
    ));
    push_linear(&mut s_head, "head", synth.head.as_ref().unwrap());
    emit_shard("model-00004-of-00005.safetensors", &s_head);

    // Shard 5: mtp.0 with raw NVFP4 experts
    let mtp0 = &synth.mtp[0];
    let mut s_mtp = Vec::new();
    push_linear(
        &mut s_mtp,
        "mtp.0.main_proj",
        mtp0.main_proj.as_ref().unwrap(),
    );
    s_mtp.push((
        "mtp.0.main_norm.weight".to_owned(),
        "F32",
        vec![cfg.hidden_size],
        enc_f32(mtp0.main_norm.as_ref().unwrap()),
    ));
    s_mtp.push((
        "mtp.0.attn_norm.weight".to_owned(),
        "F32",
        vec![cfg.hidden_size],
        enc_f32(&mtp0.attn_norm),
    ));
    s_mtp.push((
        "mtp.0.ffn_norm.weight".to_owned(),
        "F32",
        vec![cfg.hidden_size],
        enc_f32(&mtp0.ffn_norm),
    ));
    push_attn_core(&mut s_mtp, "mtp.0.attn", &mtp0.attn);
    push_hc(&mut s_mtp, "mtp.0.hc_attn", &mtp0.hc_attn);
    push_hc(&mut s_mtp, "mtp.0.hc_ffn", &mtp0.hc_ffn);
    push_linear(&mut s_mtp, "mtp.0.ffn.gate", &mtp0.ffn.gate_weight);
    s_mtp.push((
        "mtp.0.ffn.gate.bias".to_owned(),
        "F32",
        vec![mtp0.ffn.gate_bias.len()],
        enc_f32(&mtp0.ffn.gate_bias),
    ));
    push_linear(
        &mut s_mtp,
        "mtp.0.ffn.shared_experts.w1",
        &mtp0.ffn.shared_w1,
    );
    push_linear(
        &mut s_mtp,
        "mtp.0.ffn.shared_experts.w2",
        &mtp0.ffn.shared_w2,
    );
    push_linear(
        &mut s_mtp,
        "mtp.0.ffn.shared_experts.w3",
        &mtp0.ffn.shared_w3,
    );
    push_raw_nvfp4_experts(&mut s_mtp, "mtp.0.ffn", "w1", &mtp0.ffn.experts_w1);
    push_raw_nvfp4_experts(&mut s_mtp, "mtp.0.ffn", "w3", &mtp0.ffn.experts_w3);
    push_raw_nvfp4_experts(&mut s_mtp, "mtp.0.ffn", "w2", &mtp0.ffn.experts_w2);
    s_mtp.push((
        "mtp.0.norm.weight".to_owned(),
        "F32",
        vec![cfg.hidden_size],
        enc_f32(mtp0.final_norm.as_ref().unwrap()),
    ));
    let mh = mtp0.markov_head.as_ref().unwrap();
    push_linear(&mut s_mtp, "mtp.0.markov_head.embed", &mh.embed);
    push_linear(&mut s_mtp, "mtp.0.markov_head.head", &mh.head);
    s_mtp.push((
        "mtp.0.confidence_head.proj.weight".to_owned(),
        "F32",
        vec![mtp0.confidence_head.as_ref().unwrap().proj.len()],
        enc_f32(&mtp0.confidence_head.as_ref().unwrap().proj),
    ));
    emit_shard("model-00005-of-00005.safetensors", &s_mtp);

    fs::write(
        raw_dir.path().join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "metadata": { "total_size": 0 },
            "weight_map": weight_map,
        }))
        .unwrap(),
    )
    .unwrap();

    // Path A: Full pack (backbone T16 K=4 + MTP T16 K=4).
    let full_dir = tempfile::tempdir().unwrap();
    let _ = pack_dsv41_checkpoint(
        raw_dir.path(),
        full_dir.path(),
        &Dsv41PackOptions::full(Dsv41PackRecipe::T16206Bpw).with_mtp_t16_k(4),
    )
    .expect("full pack with mtp-t16=4");

    // Path B: Base pack without --mtp-t16, then fast --repack-mtp-only --mtp-t16 4.
    let base_dir = tempfile::tempdir().unwrap();
    let _ = pack_dsv41_checkpoint(
        raw_dir.path(),
        base_dir.path(),
        &Dsv41PackOptions::full(Dsv41PackRecipe::T16206Bpw),
    )
    .expect("base pack without mtp-t16");
    let repack_dir = tempfile::tempdir().unwrap();
    let repack_sum = pack_dsv41_checkpoint(
        base_dir.path(),
        repack_dir.path(),
        &Dsv41PackOptions::full(Dsv41PackRecipe::T16206Bpw)
            .with_mtp_t16_k(4)
            .with_repack_mtp_only(true),
    )
    .expect("fast repack-mtp-only");
    assert_eq!(repack_sum.num_shards, 1);
    assert!(repack_sum.num_reused_shards >= 4);

    let prompt = [2u32, 7, 13, 19, 25];
    let n_gen = 8usize;
    let metal_opts = Dsv41MetalOptions {
        kv_nvfp4: false,
        int8_lm_head: false,
        host_embed: true,
        nocopy_mmap: true,
        load_dspark: true,
        index_k_i8: false,
        expert_cache_bytes: None,
        expert_cache_slots: None,
        expert_cache_prefetch: true,
    };

    for (label, packed_dir) in [
        ("full", full_dir.path()),
        ("repack_mtp_only", repack_dir.path()),
    ] {
        let loaded = Arc::new(
            Dsv41ModelWeights::load_dir(packed_dir, None, 0)
                .unwrap_or_else(|e| panic!("{label}: load_dir failed: {e:#}")),
        );
        assert_eq!(loaded.mtp.len(), 1);
        assert!(
            matches!(
                loaded.mtp[0].ffn.experts_w1,
                Dsv41ExpertWeight::T16K4 { .. }
            ),
            "{label}: expected T16K4 mtp.0 w1"
        );
        assert!(
            matches!(
                loaded.mtp[0].ffn.experts_w2,
                Dsv41ExpertWeight::T16K4 { .. }
            ),
            "{label}: expected T16K4 mtp.0 w2"
        );

        let cpu_eng = Dsv41CpuEngine::new(Arc::clone(&loaded)).expect("cpu engine");
        let mut cpu_st = cpu_eng.new_state().expect("cpu state");
        let mut cpu_toks = Vec::with_capacity(n_gen);
        let pre = cpu_eng
            .forward_tokens(&mut cpu_st, &prompt, 0, &Dsv41CaptureOpts::default())
            .expect("cpu prefill");
        let mut tok = argmax(pre.logits.as_ref().unwrap());
        cpu_toks.push(tok);
        for step in 1..n_gen {
            let out = cpu_eng
                .forward_tokens(
                    &mut cpu_st,
                    &[tok],
                    prompt.len() + step - 1,
                    &Dsv41CaptureOpts::default(),
                )
                .expect("cpu step");
            tok = argmax(out.logits.as_ref().unwrap());
            cpu_toks.push(tok);
        }

        let metal_eng = Arc::new(
            Dsv41MetalEngine::load_dir_streaming_with_options(
                packed_dir,
                0,
                cfg.num_hidden_layers,
                0,
                metal_opts,
            )
            .unwrap_or_else(|e| panic!("{label}: Metal streaming load failed: {e:#}")),
        );
        let mut session = Dsv41MetalSpecSession::new(Arc::clone(&metal_eng), Dsv41SpecMode::DSpark)
            .unwrap_or_else(|e| panic!("{label}: Metal DSpark spec session failed: {e:#}"));
        let metal_toks = session
            .generate(&prompt, n_gen)
            .unwrap_or_else(|e| panic!("{label}: Metal DSpark generate failed: {e:#}"));
        assert_eq!(
            metal_toks, cpu_toks,
            "{label}: Metal DSpark (T16 K=4 MTP) greedy tokens diverged from CPU reference!"
        );
        let st = session.stats();
        assert!(
            st.rounds > 0 && st.drafted > 0,
            "{label}: expected active DSpark draft rounds (rounds={}, drafted={})",
            st.rounds,
            st.drafted
        );
        assert_eq!(st.total_tokens, n_gen - 1);
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end FP8 grouped wo_a + FP8 shared experts + hd=512 direct NVFP4 wrapped-ring + rollback parity test"
)]
fn dsv41_metal_fp8_hd512_nvfp4_wrapped_ring_and_rollback_matches_cpu() {
    use crate::dsv41::Dsv41LinearWeight;
    use crate::nvfp4_host::fp8_e4m3_to_f32;

    let f32_to_fp8_e4m3_bits = |v: f32| -> u8 {
        let sign: u8 = if v.is_sign_negative() { 0x80 } else { 0 };
        let a = v.abs().min(448.0);
        let mut best_b = 0u8;
        let mut best_err = f32::INFINITY;
        for b in 0u8..127u8 {
            let err = (fp8_e4m3_to_f32(b) - a).abs();
            if err < best_err {
                best_err = err;
                best_b = b;
            }
        }
        sign | best_b
    };

    let mut cfg = Dsv41Config::synthetic_small();
    cfg.vocab_size = 32;
    cfg.image_token_id = 31;
    cfg.dspark_noise_token_id = 30;
    cfg.engram_compressed_vocab_size = 32;
    cfg.hidden_size = 128;
    cfg.moe_intermediate_size = 64;
    cfg.num_hidden_layers = 4;
    cfg.num_nextn_predict_layers = 0;
    cfg.num_attention_heads = 4;
    cfg.head_dim = 512;
    cfg.qk_rope_head_dim = 64;
    cfg.index_head_dim = 128;
    cfg.q_lora_rank = 64;
    cfg.o_groups = 2;
    cfg.o_lora_rank = 64;
    cfg.sliding_window = 8;
    cfg.compress_ratios = vec![0, 2, 1, 1];
    cfg.kv_source_layer_ids = vec![1, 2];
    cfg.index_source_layer_ids = vec![1, 2, 3];
    cfg.candidate_source_layer_id = Some(2);
    cfg.engram_layer_ids = Vec::new();
    cfg.dspark_block_size = 0;
    cfg.dspark_target_layer_ids = Vec::new();

    let encode_fp8_b32 = |w: &Dsv41LinearWeight| -> Dsv41LinearWeight {
        let Dsv41LinearWeight::Bf16 {
            data,
            out_dim,
            in_dim,
        } = w
        else {
            panic!("expected Bf16 linear weight");
        };
        let n_rb = out_dim.div_ceil(32);
        let s_stride = in_dim.div_ceil(32);
        let mut weight = vec![0u8; out_dim * in_dim];
        let mut scale = vec![127u8; n_rb * s_stride];
        for rb in 0..n_rb {
            let r0 = rb * 32;
            let r1 = (r0 + 32).min(*out_dim);
            for cb in 0..s_stride {
                let c0 = cb * 32;
                let c1 = (c0 + 32).min(*in_dim);
                let mut amax = 0.0f32;
                for r in r0..r1 {
                    for c in c0..c1 {
                        amax = amax.max(bf16_bits_to_f32(data[r * *in_dim + c]).abs());
                    }
                }
                let ratio = (amax / 448.0).max(1.0e-30);
                let exp_i = u8::try_from((ratio.log2().ceil() as i32 + 127).clamp(1, 254))
                    .expect("clamped 1..=254");
                scale[rb * s_stride + cb] = exp_i;
                let sc = f32::from_bits(u32::from(exp_i) << 23);
                let inv_sc = 1.0 / sc;
                for r in r0..r1 {
                    for c in c0..c1 {
                        let v = bf16_bits_to_f32(data[r * *in_dim + c]) * inv_sc;
                        weight[r * *in_dim + c] = f32_to_fp8_e4m3_bits(v);
                    }
                }
            }
        }
        Dsv41LinearWeight::Fp8B32Ue8m0 {
            weight,
            scale,
            out_dim: *out_dim,
            in_dim: *in_dim,
        }
    };

    let mut raw = Dsv41ModelWeights::new_synthetic(&cfg, 0x5120_F804);
    for (li, lw) in raw.layers.iter_mut().enumerate() {
        lw.attn.wo_a = encode_fp8_b32(&lw.attn.wo_a);
        lw.attn.wo_b = encode_fp8_b32(&lw.attn.wo_b);
        lw.ffn.shared_w1 = encode_fp8_b32(&lw.ffn.shared_w1);
        lw.ffn.shared_w2 = encode_fp8_b32(&lw.ffn.shared_w2);
        lw.ffn.shared_w3 = encode_fp8_b32(&lw.ffn.shared_w3);
        let ne = lw.ffn.gate_bias.len();
        for (ei, b) in lw.ffn.gate_bias.iter_mut().enumerate() {
            *b += 0.2 * (((li * 3 + ei) % ne) as f32);
        }
    }
    let weights = Arc::new(raw);
    let cpu_eng = Dsv41CpuEngine::new(Arc::clone(&weights)).expect("cpu engine");
    let mut cpu_st = cpu_eng.new_state().expect("cpu state");

    let opts = Dsv41MetalOptions {
        kv_nvfp4: true,
        int8_lm_head: false,
        host_embed: true,
        nocopy_mmap: true,
        load_dspark: false,
        index_k_i8: false,
        expert_cache_bytes: None,
        expert_cache_slots: None,
        expert_cache_prefetch: true,
    };
    let metal_eng =
        Dsv41MetalEngine::from_weights(Arc::clone(&weights), opts).expect("metal engine");
    let mut metal_st = metal_eng.new_state().expect("metal state");

    // 1. Prefill 10 tokens (wraps win=8 via ring_wrapped_large).
    let prompt = [2u32, 5, 8, 11, 14, 17, 20, 23, 26, 29];
    let _ = cpu_eng
        .forward_tokens(&mut cpu_st, &prompt, 0, &Dsv41CaptureOpts::default())
        .expect("cpu prefill");
    let _ = metal_eng
        .forward_tokens_metal(&mut metal_st, &prompt, 0, &Dsv41CaptureOpts::default())
        .expect("metal prefill");

    // 2. Speculative T=5 wrapped-ring batch (1 < seq_len=5 <= win=8 && pos+5=15 > 8) with undo!
    let cap_full_undo = Dsv41CaptureOpts {
        full_logits: true,
        record_rollback_snapshot: true,
        ..Dsv41CaptureOpts::default()
    };
    let draft5 = [3u32, 7, 12, 18, 25];
    let c5 = cpu_eng
        .forward_tokens(&mut cpu_st, &draft5, 10, &cap_full_undo)
        .expect("cpu T=5");
    let m5 = metal_eng
        .forward_tokens_metal(&mut metal_st, &draft5, 10, &cap_full_undo)
        .expect("metal T=5");
    let c5_l = c5.logits.as_ref().expect("cpu T=5 logits");
    let m5_l = m5.logits.as_ref().expect("metal T=5 logits");
    let cos5 = cosine_sim(c5_l, m5_l);
    eprintln!(
        "[fp8-hd512-nvfp4] T=5 wrapped: cos={cos5:.6} max_diff={:.5}",
        max_abs_diff(c5_l, m5_l)
    );
    assert!(cos5 > 0.995, "T=5 wrapped hd512 NVFP4 cos too low: {cos5}");

    // 3. Roll back to pos=12 (accept 2 of 5), then run T=1 decode and verify exact match vs fresh CPU!
    cpu_st.rollback_to(12).expect("cpu rollback");
    metal_st.rollback_to(12).expect("metal rollback");
    let c_after = cpu_eng
        .forward_tokens(&mut cpu_st, &[19u32], 12, &Dsv41CaptureOpts::default())
        .expect("cpu post-rollback T=1");
    let m_after = metal_eng
        .forward_tokens_metal(&mut metal_st, &[19u32], 12, &Dsv41CaptureOpts::default())
        .expect("metal post-rollback T=1");
    let cos1 = cosine_sim(
        c_after.logits.as_ref().unwrap(),
        m_after.logits.as_ref().unwrap(),
    );
    eprintln!(
        "[fp8-hd512-nvfp4] post-rollback T=1: cos={cos1:.6} max_diff={:.5}",
        max_abs_diff(
            c_after.logits.as_ref().unwrap(),
            m_after.logits.as_ref().unwrap()
        )
    );
    assert!(
        cos1 > 0.995,
        "post-rollback T=1 hd512 NVFP4 cos too low: {cos1}"
    );

    // 4. Verify rollback restored NVFP4 SWA ring cleanly by comparing against an un-speculated Metal state!
    let mut clean_st = metal_eng.new_state().expect("clean metal state");
    let _ = metal_eng
        .forward_tokens_metal(&mut clean_st, &prompt, 0, &Dsv41CaptureOpts::default())
        .expect("clean prefill");
    let _ = metal_eng
        .forward_tokens_metal(
            &mut clean_st,
            &draft5[..2],
            10,
            &Dsv41CaptureOpts::default(),
        )
        .expect("clean 2-tok");
    let clean_after = metal_eng
        .forward_tokens_metal(&mut clean_st, &[19u32], 12, &Dsv41CaptureOpts::default())
        .expect("clean T=1");
    let rb_diff = max_abs_diff(
        m_after.logits.as_ref().unwrap(),
        clean_after.logits.as_ref().unwrap(),
    );
    eprintln!("[fp8-hd512-nvfp4] rollback vs clean Metal diff={rb_diff:.6}");
    assert!(
        rb_diff < 1e-4,
        "NVFP4 SWA ring rollback diverged from clean Metal state: {rb_diff}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Metal 4 FP8 (64x32x64 + 128x64x64, grouped wo_a, shared_w13) and two-bucket T16 (K=2/K=3, bc<8 + bc>=8) prefill parity vs CPU"
)]
fn dsv41_metal_m4_fp8_and_t16_prefill_matches_cpu() {
    use crate::dsv41::Dsv41LinearWeight;
    use crate::nvfp4_host::fp8_e4m3_to_f32;

    let f32_to_fp8_e4m3_bits = |val: f32| -> u8 {
        if val == 0.0 {
            return 0;
        }
        let sign = if val < 0.0 { 0x80u8 } else { 0u8 };
        let a = val.abs();
        let mut best_b = 0u8;
        let mut best_err = f32::INFINITY;
        for b in 0u8..127u8 {
            let err = (fp8_e4m3_to_f32(b) - a).abs();
            if err < best_err {
                best_err = err;
                best_b = b;
            }
        }
        sign | best_b
    };

    let encode_fp8_b32 = |w: &Dsv41LinearWeight| -> Dsv41LinearWeight {
        let Dsv41LinearWeight::Bf16 {
            data,
            out_dim,
            in_dim,
        } = w
        else {
            panic!("expected Bf16 linear weight");
        };
        let n_rb = out_dim.div_ceil(32);
        let s_stride = in_dim.div_ceil(32);
        let mut weight = vec![0u8; out_dim * in_dim];
        let mut scale = vec![127u8; n_rb * s_stride];
        for rb in 0..n_rb {
            let r0 = rb * 32;
            let r1 = (r0 + 32).min(*out_dim);
            for cb in 0..s_stride {
                let c0 = cb * 32;
                let c1 = (c0 + 32).min(*in_dim);
                let mut amax = 0.0f32;
                for r in r0..r1 {
                    for c in c0..c1 {
                        amax = amax.max(bf16_bits_to_f32(data[r * *in_dim + c]).abs());
                    }
                }
                let ratio = (amax / 448.0).max(1.0e-30);
                let exp_i = u8::try_from((ratio.log2().ceil() as i32 + 127).clamp(1, 254))
                    .expect("clamped 1..=254");
                scale[rb * s_stride + cb] = exp_i;
                let sc = f32::from_bits(u32::from(exp_i) << 23);
                let inv_sc = 1.0 / sc;
                for r in r0..r1 {
                    for c in c0..c1 {
                        let v = bf16_bits_to_f32(data[r * *in_dim + c]) * inv_sc;
                        weight[r * *in_dim + c] = f32_to_fp8_e4m3_bits(v);
                    }
                }
            }
        }
        Dsv41LinearWeight::Fp8B32Ue8m0 {
            weight,
            scale,
            out_dim: *out_dim,
            in_dim: *in_dim,
        }
    };

    let encode_t16 = |w: &Dsv41ExpertWeight, k_bits: u32| -> Dsv41ExpertWeight {
        let Dsv41ExpertWeight::Bf16 {
            data,
            num_experts,
            out_dim,
            in_dim,
        } = w
        else {
            panic!("expected Bf16 expert weight");
        };
        let n_rows = num_experts * out_dim;
        let n_chunks = in_dim / 256;
        let n_scales = n_chunks;
        let row_c = n_chunks * t16_chunk_bytes(k_bits);
        let mut codes = vec![0u8; n_rows * row_c];
        let mut scales_f16 = vec![f16::ZERO; n_rows * n_scales];
        let mut row_f32 = vec![0.0f32; *in_dim];
        for r in 0..n_rows {
            for c in 0..*in_dim {
                row_f32[c] = bf16_bits_to_f32(data[r * *in_dim + c]);
            }
            encode_row_t16(
                k_bits,
                &row_f32,
                8,
                &mut codes[r * row_c..(r + 1) * row_c],
                &mut scales_f16[r * n_scales..(r + 1) * n_scales],
            );
        }
        let scales: Vec<u16> = scales_f16.into_iter().map(f16::to_bits).collect();
        match k_bits {
            2 => Dsv41ExpertWeight::T16K2 {
                codes,
                scales,
                num_experts: *num_experts,
                out_dim: *out_dim,
                in_dim: *in_dim,
                group_shift: 8,
            },
            3 => Dsv41ExpertWeight::T16K3 {
                codes,
                scales,
                num_experts: *num_experts,
                out_dim: *out_dim,
                in_dim: *in_dim,
                group_shift: 8,
            },
            _ => unreachable!(),
        }
    };

    let mut cfg = Dsv41Config::synthetic_small();
    cfg.vocab_size = 32;
    cfg.image_token_id = 31;
    cfg.dspark_noise_token_id = 30;
    cfg.engram_compressed_vocab_size = 32;
    cfg.hidden_size = 512;
    cfg.moe_intermediate_size = 256;
    cfg.num_hidden_layers = 2;
    cfg.num_nextn_predict_layers = 0;
    cfg.num_attention_heads = 4;
    cfg.head_dim = 64;
    cfg.qk_rope_head_dim = 16;
    cfg.q_lora_rank = 128;
    cfg.o_groups = 2;
    cfg.o_lora_rank = 64;
    cfg.n_routed_experts = 8;
    cfg.num_experts_per_tok = 2;
    cfg.sliding_window = 256;
    cfg.compress_ratios = vec![0, 0];
    cfg.kv_source_layer_ids = Vec::new();
    cfg.index_source_layer_ids = Vec::new();
    cfg.candidate_source_layer_id = None;
    cfg.engram_layer_ids = Vec::new();
    cfg.dspark_block_size = 0;
    cfg.dspark_target_layer_ids = Vec::new();

    let mut raw = Dsv41ModelWeights::new_synthetic(&cfg, 0xA4F8_7160);
    for (li, lw) in raw.layers.iter_mut().enumerate() {
        let k_bits = if li == 0 { 2 } else { 3 };
        lw.attn.wq_a = encode_fp8_b32(&lw.attn.wq_a);
        lw.attn.wkv = encode_fp8_b32(&lw.attn.wkv);
        lw.attn.wq_b = encode_fp8_b32(&lw.attn.wq_b);
        lw.attn.wo_a = encode_fp8_b32(&lw.attn.wo_a);
        lw.attn.wo_b = encode_fp8_b32(&lw.attn.wo_b);
        lw.ffn.shared_w1 = encode_fp8_b32(&lw.ffn.shared_w1);
        lw.ffn.shared_w2 = encode_fp8_b32(&lw.ffn.shared_w2);
        lw.ffn.shared_w3 = encode_fp8_b32(&lw.ffn.shared_w3);
        lw.ffn.experts_w1 = encode_t16(&lw.ffn.experts_w1, k_bits);
        lw.ffn.experts_w3 = encode_t16(&lw.ffn.experts_w3, k_bits);
        lw.ffn.experts_w2 = encode_t16(&lw.ffn.experts_w2, k_bits);
        // Skew router bias so some experts get bc >= 8 (Metal 4 path) and others get bc < 8 (scalar path).
        lw.ffn.gate_bias[0] += 0.6;
        lw.ffn.gate_bias[1] += 0.4;
        for (ei, b) in lw.ffn.gate_bias.iter_mut().enumerate().skip(2) {
            *b += 0.05 * (ei as f32);
        }
    }
    let weights = Arc::new(raw);
    let cpu_eng = Dsv41CpuEngine::new(Arc::clone(&weights)).expect("cpu engine");
    let metal_eng = Dsv41MetalEngine::from_weights(
        Arc::clone(&weights),
        Dsv41MetalOptions {
            kv_nvfp4: false,
            int8_lm_head: false,
            host_embed: false,
            nocopy_mmap: false,
            load_dspark: false,
            index_k_i8: false,
            expert_cache_bytes: None,
            expert_cache_slots: None,
            expert_cache_prefetch: true,
        },
    )
    .expect("metal engine");

    // 1. M = 32: exercises FP8 M4 64x32x64 (wq_a/wkv/wq_b/wo_a/wo_b/sh13/sh2) + T16 K2/K3 two-bucket prefill!
    for &seq_len in &[32usize, 200usize] {
        let mut cpu_st = cpu_eng.new_state().expect("cpu state");
        let mut metal_st = metal_eng.new_state().expect("metal state");
        let prompt: Vec<u32> = (0..seq_len).map(|i| ((i * 7 + 3) % 28) as u32).collect();
        let cap = Dsv41CaptureOpts {
            full_logits: false,
            ..Dsv41CaptureOpts::default()
        };
        let c_out = cpu_eng
            .forward_tokens(&mut cpu_st, &prompt, 0, &cap)
            .expect("cpu prefill");
        let m_out = metal_eng
            .forward_tokens_metal(&mut metal_st, &prompt, 0, &cap)
            .expect("metal prefill");
        let cl = c_out.logits.as_ref().expect("cpu logits");
        let ml = m_out.logits.as_ref().expect("metal logits");
        let diff = max_abs_diff(cl, ml);
        let cos = cosine_sim(cl, ml);
        eprintln!("[m4-fp8+t16-prefill] M={seq_len}: max_diff={diff:.5} cos={cos:.6}");
        assert!(
            cos > 0.999,
            "M={seq_len} M4 FP8+T16 prefill cosine too low: {cos} (diff={diff})"
        );
        assert!(
            diff < 2.5e-2,
            "M={seq_len} M4 FP8+T16 prefill max_diff too large: {diff}"
        );
        assert_eq!(
            argmax(cl),
            argmax(ml),
            "M={seq_len} M4 FP8+T16 prefill greedy token mismatch"
        );
    }
}

#[test]
fn dsv41_metal_m4_32q_attn_nvfp4_hd512_matches_cpu() {
    let mut cfg = Dsv41Config::synthetic_small();
    cfg.vocab_size = 32;
    cfg.image_token_id = 31;
    cfg.dspark_noise_token_id = 30;
    cfg.engram_compressed_vocab_size = 32;
    cfg.hidden_size = 256;
    cfg.moe_intermediate_size = 256;
    cfg.num_hidden_layers = 2;
    cfg.num_nextn_predict_layers = 0;
    cfg.num_attention_heads = 64;
    cfg.head_dim = 512;
    cfg.qk_rope_head_dim = 64;
    cfg.q_lora_rank = 64;
    cfg.o_groups = 4;
    cfg.o_lora_rank = 32;
    cfg.n_routed_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.sliding_window = 8;
    cfg.compress_ratios = vec![2, 2];
    cfg.kv_source_layer_ids = vec![0];
    cfg.index_source_layer_ids = vec![0];
    cfg.candidate_source_layer_id = None;
    cfg.index_n_heads = 4;
    cfg.index_head_dim = 128;
    cfg.index_topk = 20;
    cfg.engram_layer_ids = Vec::new();
    cfg.dspark_block_size = 0;
    cfg.dspark_target_layer_ids = Vec::new();

    let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 0x3200_4451));
    let cpu_eng = Dsv41CpuEngine::new(Arc::clone(&weights)).expect("cpu engine");
    let metal_eng = Dsv41MetalEngine::from_weights(
        Arc::clone(&weights),
        Dsv41MetalOptions {
            kv_nvfp4: true,
            int8_lm_head: false,
            host_embed: true,
            nocopy_mmap: false,
            load_dspark: false,
            index_k_i8: false,
            expert_cache_bytes: None,
            expert_cache_slots: None,
            expert_cache_prefetch: true,
        },
    )
    .expect("metal engine");

    let mut cpu_st = cpu_eng.new_state().expect("cpu state");
    let mut metal_st = metal_eng.new_state().expect("metal state");

    // Chunk 1 (24 tokens > win=8): exercises 32Q Metal 4 MQA NVFP4 FlashAttention (wrapped SWA +
    // active_topk compressed KV with partial-16 tail + attn_sink).
    let p1: Vec<u32> = (0u32..24).map(|i| (i * 5 + 1) % 28).collect();
    let cap = Dsv41CaptureOpts {
        full_logits: true,
        ..Dsv41CaptureOpts::default()
    };
    let c1 = cpu_eng
        .forward_tokens(&mut cpu_st, &p1, 0, &cap)
        .expect("cpu p1");
    let m1 = metal_eng
        .forward_tokens_metal(&mut metal_st, &p1, 0, &cap)
        .expect("metal p1");
    let cos1 = cosine_sim(c1.logits.as_ref().unwrap(), m1.logits.as_ref().unwrap());
    eprintln!("[m4-32q-attn-nvfp4] chunk1 (T=24, pos=0): cos={cos1:.6}");
    assert!(cos1 > 0.995, "32Q M4 attn chunk1 cos too low: {cos1}");

    // Chunk 2 (20 tokens at pos=24): exercises 32Q M4 attn with >16 compressed KV entries (multi-BKV loop)!
    let p2: Vec<u32> = (0u32..20).map(|i| (i * 3 + 7) % 28).collect();
    let c2 = cpu_eng
        .forward_tokens(&mut cpu_st, &p2, 24, &cap)
        .expect("cpu p2");
    let m2 = metal_eng
        .forward_tokens_metal(&mut metal_st, &p2, 24, &cap)
        .expect("metal p2");
    let cos2 = cosine_sim(c2.logits.as_ref().unwrap(), m2.logits.as_ref().unwrap());
    eprintln!("[m4-32q-attn-nvfp4] chunk2 (T=20, pos=24): cos={cos2:.6}");
    assert!(cos2 > 0.995, "32Q M4 attn chunk2 cos too low: {cos2}");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies heterogeneous 4-stream Metal batched decode across SWA wrap, compressor, candidate blocks, Engram, and INT8 LM head"
)]
fn dsv41_metal_batched_decode_matches_single_stream() {
    let mut cfg = Dsv41Config::synthetic_small();
    cfg.vocab_size = 48;
    cfg.image_token_id = 47;
    cfg.dspark_noise_token_id = 46;
    cfg.engram_compressed_vocab_size = 48;
    cfg.hidden_size = 256;
    cfg.moe_intermediate_size = 256;
    cfg.num_hidden_layers = 3;
    cfg.num_nextn_predict_layers = 0;
    cfg.num_attention_heads = 4;
    cfg.head_dim = 512;
    cfg.qk_rope_head_dim = 64;
    cfg.q_lora_rank = 64;
    cfg.o_groups = 2;
    cfg.o_lora_rank = 32;
    cfg.n_routed_experts = 6;
    cfg.num_experts_per_tok = 2;
    cfg.sliding_window = 8;
    cfg.compress_ratios = vec![0, 2, 2];
    cfg.kv_source_layer_ids = vec![1];
    cfg.index_source_layer_ids = vec![1];
    cfg.candidate_source_layer_id = Some(1);
    cfg.candidate_block_size = 2;
    cfg.candidate_topk_blocks = 2;
    cfg.index_n_heads = 4;
    cfg.index_head_dim = 128;
    cfg.index_topk = 6;
    cfg.engram_layer_ids = vec![1];
    cfg.dspark_block_size = 0;
    cfg.dspark_target_layer_ids = Vec::new();

    let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 0xBA7C_4004));
    let metal_eng = Arc::new(
        Dsv41MetalEngine::from_weights(
            Arc::clone(&weights),
            Dsv41MetalOptions {
                kv_nvfp4: true,
                int8_lm_head: true,
                host_embed: true,
                nocopy_mmap: false,
                load_dspark: false,
                index_k_i8: false,
                expert_cache_bytes: None,
                expert_cache_slots: None,
                expert_cache_prefetch: true,
            },
        )
        .expect("metal engine"),
    );

    // 4 heterogeneous prompts with different lengths crossing win=8 and ratio=2 boundaries!
    let prompts: [Vec<u32>; 4] = [
        vec![2, 5, 8, 11, 14],
        vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43],
        vec![4, 9, 14, 19, 24, 29, 34, 39, 4, 9, 14, 19, 24, 29],
        vec![
            1, 6, 11, 16, 21, 26, 31, 36, 41, 2, 7, 12, 17, 22, 27, 32, 37, 42, 3,
        ],
    ];
    let bsz = prompts.len();
    let mut batch = Dsv41MetalBatchSession::new(Arc::clone(&metal_eng), bsz).expect("batch");
    let mut single_states: Vec<_> = (0..bsz)
        .map(|_| metal_eng.new_state().expect("single state"))
        .collect();

    let mut cur_toks = Vec::with_capacity(bsz);
    for b in 0..bsz {
        let bt = batch.prefill_stream(b, &prompts[b]).expect("batch prefill");
        let st_out = metal_eng
            .forward_tokens_metal(
                &mut single_states[b],
                &prompts[b],
                0,
                &Dsv41CaptureOpts::default(),
            )
            .expect("single prefill");
        let st_tok = argmax(st_out.logits.as_ref().unwrap()) as u32;
        assert_eq!(bt, st_tok, "prefill first token mismatch on stream {b}");
        assert_eq!(batch.stream_seq_len(b), single_states[b].seq_len);
        cur_toks.push(bt);
    }

    // Step 6 decode rounds in lockstep and verify exact greedy token + high-cosine logits parity!
    let vocab = cfg.vocab_size;
    for step in 0..6 {
        let (batch_ids, batch_logits) = batch.step_batch_logits(&cur_toks).expect("batch step");
        for b in 0..bsz {
            let pos = single_states[b].seq_len;
            let s_out = metal_eng
                .forward_tokens_metal(
                    &mut single_states[b],
                    &[cur_toks[b]],
                    pos,
                    &Dsv41CaptureOpts::default(),
                )
                .expect("single step");
            let s_logits = s_out.logits.as_ref().unwrap();
            let b_logits = &batch_logits[b * vocab..(b + 1) * vocab];
            let cos = cosine_sim(s_logits, b_logits);
            let diff = max_abs_diff(s_logits, b_logits);
            assert!(
                cos > 0.9999,
                "step={step} stream={b} cos too low: {cos} (max_diff={diff})"
            );
            assert!(
                diff < 5e-3,
                "step={step} stream={b} max_diff too large: {diff}"
            );
            assert_eq!(
                batch_ids[b],
                argmax(s_logits) as u32,
                "step={step} stream={b} greedy token mismatch"
            );
        }
        cur_toks = batch_ids;
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end hc=4 hd=512 FP8 wq_b macro-fusion CPU parity test"
)]
fn dsv41_metal_macro_fused_hc4_fp8_wqb_hd512_matches_cpu() {
    use crate::dsv41::weights::Dsv41LinearWeight;
    use crate::nvfp4_host::{bf16_bits_to_f32, fp8_e4m3_to_f32};

    let f32_to_fp8_e4m3_bits = |v: f32| -> u8 {
        let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
        let a = v.abs().min(448.0);
        let mut best_b = 0u8;
        let mut best_err = f32::INFINITY;
        for b in 0u8..127u8 {
            let err = (fp8_e4m3_to_f32(b) - a).abs();
            if err < best_err {
                best_err = err;
                best_b = b;
            }
        }
        sign | best_b
    };

    let encode_fp8_b32 = |w: &Dsv41LinearWeight| -> Dsv41LinearWeight {
        let Dsv41LinearWeight::Bf16 {
            data,
            out_dim,
            in_dim,
        } = w
        else {
            panic!("expected Bf16 linear weight");
        };
        let n_rb = out_dim.div_ceil(32);
        let s_stride = in_dim.div_ceil(32);
        let mut weight = vec![0u8; out_dim * in_dim];
        let mut scale = vec![127u8; n_rb * s_stride];
        for rb in 0..n_rb {
            let r0 = rb * 32;
            let r1 = (r0 + 32).min(*out_dim);
            for cb in 0..s_stride {
                let c0 = cb * 32;
                let c1 = (c0 + 32).min(*in_dim);
                let mut amax = 0.0f32;
                for r in r0..r1 {
                    for c in c0..c1 {
                        amax = amax.max(bf16_bits_to_f32(data[r * *in_dim + c]).abs());
                    }
                }
                let ratio = (amax / 448.0).max(1.0e-30);
                let exp_i = u8::try_from((ratio.log2().ceil() as i32 + 127).clamp(1, 254))
                    .expect("clamped 1..=254");
                scale[rb * s_stride + cb] = exp_i;
                let inv_sc = 1.0 / f32::from_bits(u32::from(exp_i) << 23);
                for r in r0..r1 {
                    for c in c0..c1 {
                        let v = bf16_bits_to_f32(data[r * *in_dim + c]) * inv_sc;
                        weight[r * *in_dim + c] = f32_to_fp8_e4m3_bits(v);
                    }
                }
            }
        }
        Dsv41LinearWeight::Fp8B32Ue8m0 {
            weight,
            scale,
            out_dim: *out_dim,
            in_dim: *in_dim,
        }
    };

    let mut cfg = Dsv41Config::synthetic_small();
    cfg.vocab_size = 32;
    cfg.image_token_id = 31;
    cfg.dspark_noise_token_id = 30;
    cfg.engram_compressed_vocab_size = 32;
    cfg.hc_mult = 4;
    cfg.hidden_size = 512;
    cfg.moe_intermediate_size = 128;
    cfg.num_hidden_layers = 4;
    cfg.num_nextn_predict_layers = 0;
    cfg.num_attention_heads = 8; // n = 8 * 512 = 4096 -> triggers M4 64x32x64_rope at m >= 12!
    cfg.head_dim = 512;
    cfg.qk_rope_head_dim = 64;
    cfg.index_head_dim = 128;
    cfg.q_lora_rank = 128; // k % 128 == 0 -> triggers fused 2r_rope & M4_rope!
    cfg.o_groups = 2;
    cfg.o_lora_rank = 128;
    cfg.sliding_window = 16;
    cfg.compress_ratios = vec![0, 1, 2, 2];
    cfg.kv_source_layer_ids = vec![1, 2];
    cfg.index_source_layer_ids = vec![1, 2, 3];
    cfg.candidate_source_layer_id = Some(2);
    cfg.engram_layer_ids = vec![1]; // tests Engram transition (prev_fused_attn_pre=false) AND non-Engram transitions!
    cfg.dspark_block_size = 0;
    cfg.dspark_target_layer_ids = Vec::new();

    let mut raw = Dsv41ModelWeights::new_synthetic(&cfg, 0x4444_5120);
    for lw in &mut raw.layers {
        lw.attn.wq_a = encode_fp8_b32(&lw.attn.wq_a);
        lw.attn.wq_b = encode_fp8_b32(&lw.attn.wq_b);
        lw.attn.wkv = encode_fp8_b32(&lw.attn.wkv);
        lw.attn.wo_a = encode_fp8_b32(&lw.attn.wo_a);
        lw.attn.wo_b = encode_fp8_b32(&lw.attn.wo_b);
        lw.ffn.shared_w1 = encode_fp8_b32(&lw.ffn.shared_w1);
        lw.ffn.shared_w2 = encode_fp8_b32(&lw.ffn.shared_w2);
        lw.ffn.shared_w3 = encode_fp8_b32(&lw.ffn.shared_w3);
    }
    let weights = Arc::new(raw);
    let cpu_eng = Dsv41CpuEngine::new(Arc::clone(&weights)).expect("cpu engine");
    let mut cpu_st = cpu_eng.new_state().expect("cpu state");
    let metal_eng = Dsv41MetalEngine::from_weights(
        Arc::clone(&weights),
        Dsv41MetalOptions {
            kv_nvfp4: true,
            int8_lm_head: false,
            host_embed: true,
            nocopy_mmap: true,
            load_dspark: false,
            index_k_i8: false,
            expert_cache_bytes: None,
            expert_cache_slots: None,
            expert_cache_prefetch: true,
        },
    )
    .expect("metal engine");
    let mut metal_st = metal_eng.new_state().expect("metal state");

    // 1. m=18 prefill (exercises m4_64x32x64_rope + 32Q M4 attn + hc=4 macro-fusions + Engram).
    let prompt: Vec<u32> = (0u32..18u32).map(|i| (i * 5 + 3) % 30).collect();
    let cap_all = Dsv41CaptureOpts {
        full_logits: true,
        ..Dsv41CaptureOpts::default()
    };
    let c_pf = cpu_eng
        .forward_tokens(&mut cpu_st, &prompt, 0, &cap_all)
        .expect("cpu prefill");
    let m_pf = metal_eng
        .forward_tokens_metal(&mut metal_st, &prompt, 0, &cap_all)
        .expect("metal prefill");
    let c_pf_l = c_pf.logits.as_ref().expect("cpu logits");
    let m_pf_l = m_pf.logits.as_ref().expect("metal logits");
    let cos_pf = cosine_sim(c_pf_l, m_pf_l);
    let diff_pf = max_abs_diff(c_pf_l, m_pf_l);
    eprintln!("[macro-fused hc4 fp8 wqb] m=18 prefill: cos={cos_pf:.6} max_diff={diff_pf:.5}");
    assert!(cos_pf > 0.995, "m=18 prefill cos too low: {cos_pf}");

    // 2. m=5 verify (exercises 2r_rope_t5 + 2Q attn + wkv_norm_rope_swa + hc4 macro-fusions).
    let draft5 = [4u32, 9, 14, 19, 24];
    let c5 = cpu_eng
        .forward_tokens(&mut cpu_st, &draft5, 18, &cap_all)
        .expect("cpu T=5");
    let m5 = metal_eng
        .forward_tokens_metal(&mut metal_st, &draft5, 18, &cap_all)
        .expect("metal T=5");
    let cos5 = cosine_sim(c5.logits.as_ref().unwrap(), m5.logits.as_ref().unwrap());
    let diff5 = max_abs_diff(c5.logits.as_ref().unwrap(), m5.logits.as_ref().unwrap());
    eprintln!("[macro-fused hc4 fp8 wqb] m=5 verify: cos={cos5:.6} max_diff={diff5:.5}");
    assert!(cos5 > 0.995, "m=5 verify cos too low: {cos5}");

    // 3. m=1 decode (exercises 2r_rope_t1 + 1Q attn + wkv_norm_rope_swa + hc4 macro-fusions).
    let c1 = cpu_eng
        .forward_tokens(&mut cpu_st, &[7], 23, &cap_all)
        .expect("cpu T=1");
    let m1 = metal_eng
        .forward_tokens_metal(&mut metal_st, &[7], 23, &cap_all)
        .expect("metal T=1");
    let cos1 = cosine_sim(c1.logits.as_ref().unwrap(), m1.logits.as_ref().unwrap());
    let diff1 = max_abs_diff(c1.logits.as_ref().unwrap(), m1.logits.as_ref().unwrap());
    eprintln!("[macro-fused hc4 fp8 wqb] m=1 decode: cos={cos1:.6} max_diff={diff1:.5}");
    assert!(cos1 > 0.995, "m=1 decode cos too low: {cos1}");
}

#[test]
fn dsv41_metal_nvfp4_fast_dense_and_lm_head_matches_cpu() {
    use crate::dsv41_eval::quantize_linear_to_nvfp4;

    let mut cfg = Dsv41Config::synthetic_small();
    cfg.vocab_size = 32;
    cfg.image_token_id = 31;
    cfg.dspark_noise_token_id = 30;
    cfg.engram_compressed_vocab_size = 32;
    cfg.hc_mult = 4;
    cfg.hidden_size = 512;
    cfg.moe_intermediate_size = 256;
    cfg.num_hidden_layers = 4;
    cfg.num_nextn_predict_layers = 0;
    cfg.num_attention_heads = 8;
    cfg.head_dim = 512;
    cfg.qk_rope_head_dim = 64;
    cfg.index_head_dim = 128;
    cfg.q_lora_rank = 256;
    cfg.o_groups = 2;
    cfg.o_lora_rank = 128;
    cfg.sliding_window = 16;
    cfg.compress_ratios = vec![0, 1, 2, 2];
    cfg.kv_source_layer_ids = vec![1, 2];
    cfg.index_source_layer_ids = vec![1, 2, 3];
    cfg.candidate_source_layer_id = Some(2);
    cfg.engram_layer_ids = vec![1];
    cfg.dspark_block_size = 0;
    cfg.dspark_target_layer_ids = Vec::new();

    let mut raw = Dsv41ModelWeights::new_synthetic(&cfg, 0x5555_4444);
    for lw in &mut raw.layers {
        lw.attn.wq_b = quantize_linear_to_nvfp4(&lw.attn.wq_b).expect("nvfp4 wq_b");
        lw.attn.wo_a = quantize_linear_to_nvfp4(&lw.attn.wo_a).expect("nvfp4 wo_a");
        lw.attn.wo_b = quantize_linear_to_nvfp4(&lw.attn.wo_b).expect("nvfp4 wo_b");
        lw.ffn.shared_w1 = quantize_linear_to_nvfp4(&lw.ffn.shared_w1).expect("nvfp4 sh_w1");
        lw.ffn.shared_w2 = quantize_linear_to_nvfp4(&lw.ffn.shared_w2).expect("nvfp4 sh_w2");
        lw.ffn.shared_w3 = quantize_linear_to_nvfp4(&lw.ffn.shared_w3).expect("nvfp4 sh_w3");
    }
    if let Some(ref mut h) = raw.head {
        *h = quantize_linear_to_nvfp4(h).expect("nvfp4 head");
    }

    let weights = Arc::new(raw);
    let cpu_eng = Dsv41CpuEngine::new(Arc::clone(&weights)).expect("cpu engine");
    let mut cpu_st = cpu_eng.new_state().expect("cpu state");
    let metal_eng = Dsv41MetalEngine::from_weights(
        Arc::clone(&weights),
        Dsv41MetalOptions {
            kv_nvfp4: true,
            int8_lm_head: false,
            host_embed: true,
            nocopy_mmap: true,
            load_dspark: false,
            index_k_i8: false,
            expert_cache_bytes: None,
            expert_cache_slots: None,
            expert_cache_prefetch: true,
        },
    )
    .expect("metal engine");
    let mut metal_st = metal_eng.new_state().expect("metal state");

    let cap_all = Dsv41CaptureOpts {
        full_logits: true,
        ..Dsv41CaptureOpts::default()
    };

    // 1. m=28 prefill (exercises ALL Metal 4 NVFP4 prefill kernels: gemm_m4, gemm_m4_rope, grouped_m4, gate_up_m4, gemm_m4_f32!).
    let prompt: Vec<u32> = (0u32..28u32).map(|i| (i * 7 + 1) % 30).collect();
    let c_pf = cpu_eng
        .forward_tokens(&mut cpu_st, &prompt, 0, &cap_all)
        .expect("cpu prefill");
    let m_pf = metal_eng
        .forward_tokens_metal(&mut metal_st, &prompt, 0, &cap_all)
        .expect("metal prefill");
    let cos_pf = cosine_sim(c_pf.logits.as_ref().unwrap(), m_pf.logits.as_ref().unwrap());
    let diff_pf = max_abs_diff(c_pf.logits.as_ref().unwrap(), m_pf.logits.as_ref().unwrap());
    eprintln!("[nvfp4_fast] m=28 prefill: cos={cos_pf:.6} max_diff={diff_pf:.5}");
    assert!(
        cos_pf > 0.995,
        "nvfp4_fast m=28 prefill cos too low: {cos_pf}"
    );

    // 2. m=6 verify (exercises ALL 4r_h4/2r_h4 verify NVFP4 kernels + direct-F32 NVFP4 lm_head!).
    let draft6 = [2u32, 8, 13, 19, 25, 3];
    let c6 = cpu_eng
        .forward_tokens(&mut cpu_st, &draft6, 28, &cap_all)
        .expect("cpu T=6");
    let m6 = metal_eng
        .forward_tokens_metal(&mut metal_st, &draft6, 28, &cap_all)
        .expect("metal T=6");
    let cos6 = cosine_sim(c6.logits.as_ref().unwrap(), m6.logits.as_ref().unwrap());
    let diff6 = max_abs_diff(c6.logits.as_ref().unwrap(), m6.logits.as_ref().unwrap());
    eprintln!("[nvfp4_fast] m=6 verify: cos={cos6:.6} max_diff={diff6:.5}");
    assert!(cos6 > 0.995, "nvfp4_fast m=6 verify cos too low: {cos6}");

    // 3. m=1 decode (exercises ALL t1 decode NVFP4 kernels + direct-F32 NVFP4 lm_head!).
    let c1 = cpu_eng
        .forward_tokens(&mut cpu_st, &[11], 34, &cap_all)
        .expect("cpu T=1");
    let m1 = metal_eng
        .forward_tokens_metal(&mut metal_st, &[11], 34, &cap_all)
        .expect("metal T=1");
    let cos1 = cosine_sim(c1.logits.as_ref().unwrap(), m1.logits.as_ref().unwrap());
    let diff1 = max_abs_diff(c1.logits.as_ref().unwrap(), m1.logits.as_ref().unwrap());
    eprintln!("[nvfp4_fast] m=1 decode: cos={cos1:.6} max_diff={diff1:.5}");
    assert!(cos1 > 0.995, "nvfp4_fast m=1 decode cos too low: {cos1}");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end synthetic CPU == Metal parity for T16 S=12 Gaussian across prefill, verify, and decode"
)]
fn dsv41_metal_matches_cpu_t16_gauss_s12_decode_verify_prefill() {
    use crate::t16::{T16_GAUSS_S12_FLAG, t16_chunk_bytes};

    let make_s12_t16 = |src: &Dsv41ExpertWeight, k_bits: u32, seed: u64| -> Dsv41ExpertWeight {
        let Dsv41ExpertWeight::Bf16 {
            num_experts,
            out_dim,
            in_dim,
            ..
        } = src
        else {
            unreachable!()
        };
        let n_rows = *num_experts * *out_dim;
        let n_chunks = *in_dim / 256;
        let row_c = n_chunks * t16_chunk_bytes(k_bits);
        let mut st = seed;
        let mut next_u64 = || {
            st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            st
        };
        let codes: Vec<u8> = (0..n_rows * row_c)
            .map(|_| (next_u64() >> 56) as u8)
            .collect();
        let scales: Vec<u16> = (0..n_rows * n_chunks)
            .map(|_| {
                let f = 0.015 + (((next_u64() >> 40) as f32) / ((1u32 << 24) as f32)) * 0.04;
                siphon_kernels::t16_ue4m4_to_f16_bits(siphon_kernels::t16_f32_to_ue4m4(f))
            })
            .collect();
        let gs = 8u32 | T16_GAUSS_S12_FLAG;
        match k_bits {
            2 => Dsv41ExpertWeight::T16K2 {
                codes,
                scales,
                num_experts: *num_experts,
                out_dim: *out_dim,
                in_dim: *in_dim,
                group_shift: gs,
            },
            3 => Dsv41ExpertWeight::T16K3 {
                codes,
                scales,
                num_experts: *num_experts,
                out_dim: *out_dim,
                in_dim: *in_dim,
                group_shift: gs,
            },
            _ => unreachable!(),
        }
    };

    let mut cfg = Dsv41Config::synthetic_small();
    cfg.vocab_size = 32;
    cfg.image_token_id = 31;
    cfg.dspark_noise_token_id = 30;
    cfg.engram_compressed_vocab_size = 32;
    cfg.hidden_size = 512;
    cfg.moe_intermediate_size = 256;
    cfg.num_hidden_layers = 2;
    cfg.num_nextn_predict_layers = 0;
    cfg.num_attention_heads = 4;
    cfg.head_dim = 64;
    cfg.qk_rope_head_dim = 16;
    cfg.q_lora_rank = 128;
    cfg.o_groups = 2;
    cfg.o_lora_rank = 64;
    cfg.n_routed_experts = 8;
    cfg.num_experts_per_tok = 2;
    cfg.sliding_window = 256;
    cfg.compress_ratios = vec![0, 0];
    cfg.kv_source_layer_ids = Vec::new();
    cfg.index_source_layer_ids = Vec::new();
    cfg.candidate_source_layer_id = None;
    cfg.engram_layer_ids = Vec::new();
    cfg.dspark_block_size = 0;
    cfg.dspark_target_layer_ids = Vec::new();

    let mut raw = Dsv41ModelWeights::new_synthetic(&cfg, 0x5120_6a05);
    for (li, lw) in raw.layers.iter_mut().enumerate() {
        let k_bits = if li == 0 { 2 } else { 3 };
        lw.ffn.experts_w1 = make_s12_t16(&lw.ffn.experts_w1, k_bits, 0x100 + li as u64);
        lw.ffn.experts_w3 = make_s12_t16(&lw.ffn.experts_w3, k_bits, 0x200 + li as u64);
        lw.ffn.experts_w2 = make_s12_t16(&lw.ffn.experts_w2, k_bits, 0x300 + li as u64);
        lw.ffn.gate_bias[0] += 0.6;
        lw.ffn.gate_bias[1] += 0.4;
    }
    let weights = Arc::new(raw);
    let cpu_eng = Dsv41CpuEngine::new(Arc::clone(&weights)).expect("cpu engine");
    let metal_eng =
        Dsv41MetalEngine::from_weights(Arc::clone(&weights), Dsv41MetalOptions::for_config(&cfg))
            .expect("metal engine");

    let mut cpu_st = cpu_eng.new_state().expect("cpu state");
    let mut metal_st = metal_eng.new_state().expect("metal state");
    let cap_all = Dsv41CaptureOpts {
        full_logits: true,
        ..Dsv41CaptureOpts::default()
    };

    // 1. Prefill T=20 (exercises Metal 4 S=12 32 KiB Pair-LUT prefill + scalar sc_r2)
    let prompt: Vec<u32> = (0..20).map(|i| (i * 5 + 1) % 30).collect();
    let c_pf = cpu_eng
        .forward_tokens(&mut cpu_st, &prompt, 0, &cap_all)
        .expect("cpu prefill");
    let m_pf = metal_eng
        .forward_tokens_metal(&mut metal_st, &prompt, 0, &cap_all)
        .expect("metal prefill");
    let cos_pf = cosine_sim(c_pf.logits.as_ref().unwrap(), m_pf.logits.as_ref().unwrap());
    assert!(cos_pf > 0.995, "T16 S=12 prefill cos too low: {cos_pf}");

    // 2. Verify T=6 (exercises Metal Verify IS_S12=true 32 KiB Pair-LUT fast path)
    let draft6 = [3u32, 7, 11, 15, 19, 23];
    let c6 = cpu_eng
        .forward_tokens(&mut cpu_st, &draft6, 20, &cap_all)
        .expect("cpu T=6");
    let m6 = metal_eng
        .forward_tokens_metal(&mut metal_st, &draft6, 20, &cap_all)
        .expect("metal T=6");
    let cos6 = cosine_sim(c6.logits.as_ref().unwrap(), m6.logits.as_ref().unwrap());
    assert!(cos6 > 0.995, "T16 S=12 verify cos too low: {cos6}");

    // 3. Decode T=1 (exercises Metal CSR LUT_MODE=3 T12P fast path)
    let c1 = cpu_eng
        .forward_tokens(&mut cpu_st, &[9], 26, &cap_all)
        .expect("cpu T=1");
    let m1 = metal_eng
        .forward_tokens_metal(&mut metal_st, &[9], 26, &cap_all)
        .expect("metal T=1");
    let cos1 = cosine_sim(c1.logits.as_ref().unwrap(), m1.logits.as_ref().unwrap());
    assert!(cos1 > 0.995, "T16 S=12 decode cos too low: {cos1}");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Metal INT8 index_k prefill, decode, batch decode parity, and 64K growth test"
)]
fn dsv41_metal_index_k_i8_parity_and_64k_chunked_growth() {
    use super::state::grow_cap_chunked;

    // 1. Verify 64K-chunked growth avoids 512K -> 1M doubling cliff.
    assert_eq!(grow_cap_chunked(256, 257), 512);
    assert_eq!(grow_cap_chunked(32_768, 40_000), 65_536);
    assert_eq!(grow_cap_chunked(65_536, 65_537), 131_072);
    assert_eq!(grow_cap_chunked(524_288, 524_289), 589_824);
    assert_eq!(grow_cap_chunked(589_824, 1_048_576), 1_048_576);

    // 2. Live Metal parity: index_k_i8 (130 B/latent) vs BF16 (256 B/latent) with hd128 indexer.
    let mut cfg = Dsv41Config::synthetic_small();
    cfg.vocab_size = 32;
    cfg.image_token_id = 31;
    cfg.dspark_noise_token_id = 30;
    cfg.engram_compressed_vocab_size = 32;
    cfg.hidden_size = 256;
    cfg.moe_intermediate_size = 128;
    cfg.num_hidden_layers = 4;
    cfg.num_nextn_predict_layers = 0;
    cfg.num_attention_heads = 4;
    cfg.head_dim = 128;
    cfg.qk_rope_head_dim = 32;
    cfg.q_lora_rank = 64;
    cfg.o_groups = 2;
    cfg.o_lora_rank = 32;
    cfg.index_n_heads = 4;
    cfg.index_head_dim = 128;
    cfg.index_topk = 4;
    cfg.sliding_window = 8;
    cfg.compress_ratios = vec![0, 1, 2, 2];
    cfg.kv_source_layer_ids = vec![1, 2];
    cfg.index_source_layer_ids = vec![1, 2];
    cfg.candidate_source_layer_id = None;
    cfg.n_routed_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.engram_layer_ids = Vec::new();
    cfg.dspark_block_size = 0;
    cfg.dspark_target_layer_ids = Vec::new();

    let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 0x1812_8a5e));
    let opts_bf16 = Dsv41MetalOptions {
        kv_nvfp4: true,
        int8_lm_head: false,
        host_embed: true,
        nocopy_mmap: false,
        load_dspark: false,
        index_k_i8: false,
        expert_cache_bytes: None,
        expert_cache_slots: None,
        expert_cache_prefetch: true,
    };
    let opts_i8 = Dsv41MetalOptions {
        index_k_i8: true,
        ..opts_bf16
    };
    let eng_bf16 = Dsv41MetalEngine::from_weights(Arc::clone(&weights), opts_bf16).expect("bf16");
    let eng_i8 = Dsv41MetalEngine::from_weights(Arc::clone(&weights), opts_i8).expect("i8");
    let mut st_bf16 = eng_bf16.new_state().expect("st bf16");
    let mut st_i8 = eng_i8.new_state().expect("st i8");
    assert!(
        st_i8.kv_bytes() < st_bf16.kv_bytes(),
        "INT8 index_k must reduce initial KV footprint ({} vs {})",
        st_i8.kv_bytes(),
        st_bf16.kv_bytes()
    );

    let cap = Dsv41CaptureOpts {
        full_logits: true,
        ..Dsv41CaptureOpts::default()
    };
    let prompt: Vec<u32> = (0..24).map(|i| (i * 7 + 3) % 30).collect();
    let o_bf16 = eng_bf16
        .forward_tokens_metal(&mut st_bf16, &prompt, 0, &cap)
        .expect("pf bf16");
    let o_i8 = eng_i8
        .forward_tokens_metal(&mut st_i8, &prompt, 0, &cap)
        .expect("pf i8");
    let cos_pf = cosine_sim(
        o_bf16.logits.as_ref().unwrap(),
        o_i8.logits.as_ref().unwrap(),
    );
    assert!(cos_pf > 0.999, "index_k_i8 prefill cos too low: {cos_pf}");

    // Decode 4 single tokens (including odd/even index_k_len appends past sliding_window).
    for step in 0..4u32 {
        let tok = [(step * 5 + 2) % 30];
        let pos = 24 + step as usize;
        let d_bf16 = eng_bf16
            .forward_tokens_metal(&mut st_bf16, &tok, pos, &cap)
            .expect("dec bf16");
        let d_i8 = eng_i8
            .forward_tokens_metal(&mut st_i8, &tok, pos, &cap)
            .expect("dec i8");
        let cos_d = cosine_sim(
            d_bf16.logits.as_ref().unwrap(),
            d_i8.logits.as_ref().unwrap(),
        );
        // Hard top-K selection on near-tied random synthetic weights can occasionally swap the
        // K-th boundary slot under 1/127 INT8 rounding while preserving >0.99 logit cosine.
        assert!(cos_d > 0.99, "index_k_i8 decode step {step} cos={cos_d}");
    }

    // Batched decode (B=2) parity with index_k_i8 enabled.
    let mut b_bf16 = Dsv41MetalBatchSession::new(Arc::new(eng_bf16), 2).expect("batch bf16");
    let mut b_i8 = Dsv41MetalBatchSession::new(Arc::new(eng_i8), 2).expect("batch i8");
    b_bf16.prefill_stream(0, &prompt[..18]).expect("b0 bf16");
    b_bf16.prefill_stream(1, &prompt[4..22]).expect("b1 bf16");
    b_i8.prefill_stream(0, &prompt[..18]).expect("b0 i8");
    b_i8.prefill_stream(1, &prompt[4..22]).expect("b1 i8");
    let t_bf16 = b_bf16.step_batch_greedy(&[5, 11]).expect("step bf16");
    let t_i8 = b_i8.step_batch_greedy(&[5, 11]).expect("step i8");
    assert_eq!(
        t_bf16, t_i8,
        "index_k_i8 batched decode tokens must match BF16"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Metal Expert SLRU Cache prefill auto-chunk, verify, decode parity, and stats test"
)]
fn dsv41_metal_expert_slru_cache_exact_parity_and_prefetch() {
    use siphon_kernels::T16_GAUSS_S12_FLAG;

    let make_s12_t16 = |w: &Dsv41ExpertWeight, k_bits: u32, seed: u64| -> Dsv41ExpertWeight {
        let Dsv41ExpertWeight::Bf16 {
            num_experts,
            out_dim,
            in_dim,
            ..
        } = *w
        else {
            panic!("expected Bf16 synthetic expert weight");
        };
        let n_chunks = in_dim / 256;
        let ch_bytes = 16 * (k_bits as usize);
        let mut codes = vec![0u8; num_experts * out_dim * n_chunks * ch_bytes];
        let mut scales = vec![0u16; num_experts * out_dim * n_chunks];
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut next = || {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            s
        };
        for b in &mut codes {
            *b = (next() >> 56) as u8;
        }
        for sc in &mut scales {
            let v = 0.04 + ((next() >> 48) as f32 / 65535.0) * 0.12;
            *sc = half::f16::from_f32(v).to_bits();
        }
        let gshift = 8u32 | T16_GAUSS_S12_FLAG;
        match k_bits {
            2 => Dsv41ExpertWeight::T16K2 {
                num_experts,
                out_dim,
                in_dim,
                group_shift: gshift,
                codes,
                scales,
            },
            3 => Dsv41ExpertWeight::T16K3 {
                num_experts,
                out_dim,
                in_dim,
                group_shift: gshift,
                codes,
                scales,
            },
            _ => unreachable!(),
        }
    };

    let mut cfg = Dsv41Config::synthetic_small();
    cfg.vocab_size = 32;
    cfg.image_token_id = 31;
    cfg.dspark_noise_token_id = 30;
    cfg.engram_compressed_vocab_size = 32;
    cfg.hidden_size = 512;
    cfg.moe_intermediate_size = 256;
    cfg.num_hidden_layers = 3;
    cfg.num_nextn_predict_layers = 0;
    cfg.num_attention_heads = 4;
    cfg.head_dim = 64;
    cfg.qk_rope_head_dim = 16;
    cfg.q_lora_rank = 128;
    cfg.o_groups = 2;
    cfg.o_lora_rank = 64;
    cfg.n_routed_experts = 8;
    cfg.num_experts_per_tok = 2;
    cfg.sliding_window = 256;
    cfg.compress_ratios = vec![0, 0, 0];
    cfg.kv_source_layer_ids = Vec::new();
    cfg.index_source_layer_ids = Vec::new();
    cfg.candidate_source_layer_id = None;
    cfg.engram_layer_ids = Vec::new();
    cfg.dspark_block_size = 0;
    cfg.dspark_target_layer_ids = Vec::new();

    let mut raw = Dsv41ModelWeights::new_synthetic(&cfg, 0x51a0_ca5e);
    for (li, lw) in raw.layers.iter_mut().enumerate() {
        lw.ffn.experts_w1 = make_s12_t16(&lw.ffn.experts_w1, 3, 0x100 + li as u64);
        lw.ffn.experts_w3 = make_s12_t16(&lw.ffn.experts_w3, 3, 0x200 + li as u64);
        lw.ffn.experts_w2 = make_s12_t16(&lw.ffn.experts_w2, 3, 0x300 + li as u64);
    }
    let weights = Arc::new(raw);

    let opts_full = Dsv41MetalOptions::for_config(&cfg);
    let opts_lru = Dsv41MetalOptions {
        expert_cache_slots: Some(4), // 4 of 8 experts/layer => 2x smaller wired footprint + evictions!
        expert_cache_prefetch: true,
        ..opts_full
    };
    let eng_full =
        Dsv41MetalEngine::from_weights(Arc::clone(&weights), opts_full).expect("full metal");
    let eng_lru =
        Dsv41MetalEngine::from_weights(Arc::clone(&weights), opts_lru).expect("lru metal");
    let lru_init = eng_lru.expert_lru_stats().expect("lru stats active");
    assert_eq!(lru_init.total_slots, 12);
    assert_eq!(lru_init.total_experts, 24);
    assert!(
        eng_lru.mem_stats(None, None).total_metal_bytes()
            < eng_full.mem_stats(None, None).total_metal_bytes(),
        "Metal Expert SLRU cache must reduce wired backbone bytes"
    );

    let mut st_full = eng_full.new_state().expect("st full");
    let mut st_lru = eng_lru.new_state().expect("st lru");
    let cap = Dsv41CaptureOpts {
        full_logits: true,
        ..Dsv41CaptureOpts::default()
    };

    // 1. Prefill T=12 (automatically chunked into 2-token chunks under n_slots=4, top_k=2!)
    let prompt: Vec<u32> = (0..12).map(|i| (i * 5 + 1) % 30).collect();
    let o_full = eng_full
        .forward_tokens_metal(&mut st_full, &prompt, 0, &cap)
        .expect("pf full");
    let o_lru = eng_lru
        .forward_tokens_metal(&mut st_lru, &prompt, 0, &cap)
        .expect("pf lru");
    let cos_pf = cosine_sim(
        o_full.logits.as_ref().unwrap(),
        o_lru.logits.as_ref().unwrap(),
    );
    assert!(cos_pf > 0.9999, "SLRU prefill cos too low: {cos_pf}");

    // 2. Verify T=2 + 6 decode steps across repeated/varied tokens (exercises hits, misses, evictions, prefetch).
    let v_full = eng_full
        .forward_tokens_metal(&mut st_full, &[3, 7], 12, &cap)
        .expect("v full");
    let v_lru = eng_lru
        .forward_tokens_metal(&mut st_lru, &[3, 7], 12, &cap)
        .expect("v lru");
    let cos_v = cosine_sim(
        v_full.logits.as_ref().unwrap(),
        v_lru.logits.as_ref().unwrap(),
    );
    assert!(cos_v > 0.9999, "SLRU verify T=2 cos too low: {cos_v}");

    for step in 0..6u32 {
        let tok = [(step * 3 + 2) % 30];
        let pos = 14 + step as usize;
        let d_full = eng_full
            .forward_tokens_metal(&mut st_full, &tok, pos, &cap)
            .expect("d full");
        let d_lru = eng_lru
            .forward_tokens_metal(&mut st_lru, &tok, pos, &cap)
            .expect("d lru");
        let cos_d = cosine_sim(
            d_full.logits.as_ref().unwrap(),
            d_lru.logits.as_ref().unwrap(),
        );
        assert!(
            cos_d > 0.9999,
            "SLRU decode step {step} cos too low: {cos_d}"
        );
    }

    let stats = eng_lru.expert_lru_stats().expect("lru stats");
    assert!(
        stats.hits > 0 && stats.misses > 0,
        "expected both hits and misses: {stats:?}"
    );
    assert!(
        stats.bytes_read > 0,
        "expected non-zero backing reads: {stats:?}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Metal dsv41_gumbel_sample_softmax_prob_f32 softmax accuracy, temperature diversity, and single-submit Dsv41MetalDSpark stochastic drafting"
)]
fn dsv41_metal_gumbel_sample_softmax_prob_f32_accuracy_and_diversity() {
    use std::collections::HashSet;

    use super::Dsv41MetalDSpark;
    use super::glue::Dsv41MetalGlueKernels;

    let dev = MetalDevice::system_default().expect("metal device");
    let glue = Dsv41MetalGlueKernels::compile(&dev).expect("compile glue");

    // 1. Direct kernel test on a non-multiple-of-4 vocab (4099) to cover float4 + scalar tail.
    let vocab = 4099usize;
    let n_slots = 64usize;
    let mut logits_host = vec![0.0_f32; vocab];
    for (i, slot) in logits_host.iter_mut().enumerate() {
        *slot = -2.0 + 0.5 * ((i as f32) * 0.13).sin();
    }
    logits_host[77] = 6.0;
    logits_host[123] = 5.4;
    logits_host[4098] = 5.2; // right in the scalar tail

    let max_l = logits_host
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let sum_e: f64 = logits_host
        .iter()
        .map(|&v| f64::from(v - max_l).exp())
        .sum();
    let cpu_probs: Vec<f32> = logits_host
        .iter()
        .map(|&v| (f64::from(v - max_l).exp() / sum_e) as f32)
        .collect();

    let mut logits_buf = dev
        .alloc_buffer(vocab * size_of::<f32>())
        .expect("logits buf");
    logits_buf.as_f32_mut()[..vocab].copy_from_slice(&logits_host);
    let out_toks = dev
        .alloc_buffer(n_slots * size_of::<u32>())
        .expect("out_toks");
    let out_probs = dev
        .alloc_buffer(n_slots * size_of::<f32>())
        .expect("out_probs");

    // 1a. Very low temperature (0.01): should concentrate tightly on argmax=77 with exact prob.
    {
        let mut cmd = dev.begin_cmd().expect("cmd");
        for s in 0..n_slots {
            let tok_off = (s * size_of::<u32>()) as u64;
            glue.gumbel_sample_softmax_prob_f32(
                &mut cmd,
                (&logits_buf, 0),
                (&out_toks, tok_off),
                (&out_probs, 0),
                vocab,
                s,
                100.0,
                0x1234_5678,
                0x9abc_def0,
            );
        }
        cmd.commit_and_wait().expect("commit low temp");
        let toks = &out_toks.as_u32()[..n_slots];
        let probs = &out_probs.as_f32()[..n_slots];
        let mut argmax_hits = 0usize;
        for (&tok, &prob) in toks.iter().zip(probs) {
            assert!(
                (tok as usize) < vocab,
                "sampled token {tok} out of range (vocab={vocab})"
            );
            if tok == 77 {
                argmax_hits += 1;
            }
            let expected = cpu_probs[tok as usize];
            assert!(
                (prob - expected).abs() < 1e-4,
                "low-temp softmax prob mismatch for tok={tok}: got {prob}, expected {expected}"
            );
        }
        assert!(
            argmax_hits >= 60,
            "expected >= 60/64 argmax hits at temp=0.01, got {argmax_hits}"
        );
    }

    // 1b. Unit temperature (1.0): diverse draws across slots + different seeds, exact probs.
    let run_temp1 = |seed_lo: u32, seed_hi: u32| -> (Vec<u32>, Vec<f32>) {
        let mut cmd = dev.begin_cmd().expect("cmd");
        for s in 0..n_slots {
            let tok_off = (s * size_of::<u32>()) as u64;
            glue.gumbel_sample_softmax_prob_f32(
                &mut cmd,
                (&logits_buf, 0),
                (&out_toks, tok_off),
                (&out_probs, 0),
                vocab,
                s,
                1.0,
                seed_lo,
                seed_hi,
            );
        }
        cmd.commit_and_wait().expect("commit temp=1");
        (
            out_toks.as_u32()[..n_slots].to_vec(),
            out_probs.as_f32()[..n_slots].to_vec(),
        )
    };
    let (toks_a, probs_a) = run_temp1(0x1111_2222, 0x3333_4444);
    let (toks_b, probs_b) = run_temp1(0x5555_6666, 0x7777_8888);
    assert_ne!(
        toks_a, toks_b,
        "different seeds must produce distinct stochastic draws"
    );
    let uniq_a: HashSet<u32> = toks_a.iter().copied().collect();
    assert!(
        uniq_a.len() >= 3,
        "expected >= 3 unique tokens at temp=1.0 across {n_slots} slots, got {}",
        uniq_a.len()
    );
    for (&tok, &prob) in toks_a
        .iter()
        .zip(&probs_a)
        .chain(toks_b.iter().zip(&probs_b))
    {
        assert!((tok as usize) < vocab, "sampled token {tok} out of range");
        let expected = cpu_probs[tok as usize];
        assert!(
            (prob - expected).abs() < 1e-4,
            "temp=1 softmax prob mismatch for tok={tok}: got {prob}, expected {expected}"
        );
    }

    // 1c. Empirical frequency ordering on a 3-token skewed distribution at temp=1.0.
    let small_logits = [2.0_f32, 1.0_f32, 0.0_f32];
    let s_max = 2.0_f32;
    let s_sum: f64 = small_logits
        .iter()
        .map(|&v| f64::from(v - s_max).exp())
        .sum();
    let s_probs: Vec<f32> = small_logits
        .iter()
        .map(|&v| (f64::from(v - s_max).exp() / s_sum) as f32)
        .collect();
    let n_draws = 256usize;
    let mut small_buf = dev
        .alloc_buffer(small_logits.len() * size_of::<f32>())
        .expect("small logits");
    small_buf.as_f32_mut()[..3].copy_from_slice(&small_logits);
    let small_toks = dev
        .alloc_buffer(n_draws * size_of::<u32>())
        .expect("small toks");
    let small_out_p = dev
        .alloc_buffer(n_draws * size_of::<f32>())
        .expect("small probs");
    let mut cmd = dev.begin_cmd().expect("cmd small");
    for s in 0..n_draws {
        let tok_off = (s * size_of::<u32>()) as u64;
        glue.gumbel_sample_softmax_prob_f32(
            &mut cmd,
            (&small_buf, 0),
            (&small_toks, tok_off),
            (&small_out_p, 0),
            3,
            s,
            1.0,
            0xdead_beef,
            0xcafe_babe,
        );
    }
    cmd.commit_and_wait().expect("commit small");
    let mut counts = [0usize; 3];
    for (&tok, &prob) in small_toks.as_u32()[..n_draws]
        .iter()
        .zip(&small_out_p.as_f32()[..n_draws])
    {
        assert!(tok < 3, "small vocab token {tok} out of range");
        counts[tok as usize] += 1;
        let expected = s_probs[tok as usize];
        assert!(
            (prob - expected).abs() < 1e-5,
            "small vocab prob mismatch for tok={tok}: got {prob}, expected {expected}"
        );
    }
    assert!(
        counts[0] > counts[1] && counts[1] > counts[2] && counts[2] > 0,
        "expected counts[0] > counts[1] > counts[2] > 0, got {counts:?}"
    );

    // 2. End-to-end single-submit Dsv41MetalDSpark stochastic drafting with and without logits.
    let (cfg, weights) = make_separated_synthetic_small(7077);
    let mut opts = Dsv41MetalOptions::for_config(&cfg);
    opts.kv_nvfp4 = false;
    opts.int8_lm_head = false;
    opts.host_embed = false;
    let engine = Dsv41MetalEngine::from_weights(weights, opts).expect("metal engine");
    let mut st = engine.new_state().expect("metal state");
    let prompt = [4u32, 9, 15, 22, 4, 9];
    let cap = Dsv41CaptureOpts {
        capture_dspark_hidden: true,
        ..Dsv41CaptureOpts::default()
    };
    let _ = engine
        .forward_tokens_metal(&mut st, &prompt, 0, &cap)
        .expect("prefill");
    let row_bytes = cfg.dspark_target_layer_ids.len() * cfg.hidden_size * size_of::<u16>();
    let last_off = (prompt.len() - 1) * row_bytes;
    st.last_dspark_tap.as_bytes_mut()[..row_bytes]
        .copy_from_slice(&st.scratch.dspark_taps.as_bytes()[last_off..last_off + row_bytes]);

    let mut dspark = Dsv41MetalDSpark::new(&engine).expect("metal dspark");
    assert!(dspark.return_stochastic_logits());
    dspark
        .seed_prefill_metal(&engine, &st.scratch.dspark_taps, prompt.len())
        .expect("seed dspark");

    let mut rng_with = 0xfeed_face_1234_5678u64;
    let out_with = dspark
        .draft_block_metal(
            &engine,
            prompt[prompt.len() - 1],
            &st.last_dspark_tap,
            prompt.len() - 1,
            0.8,
            None,
            &mut rng_with,
        )
        .expect("stochastic draft with logits");
    assert_eq!(out_with.tokens.len(), cfg.dspark_block_size);
    assert_eq!(out_with.logits.len(), out_with.tokens.len());
    assert_eq!(out_with.top1_probs.len(), out_with.tokens.len());
    for (s, (&tok, &prob)) in out_with.tokens.iter().zip(&out_with.top1_probs).enumerate() {
        assert!((tok as usize) < cfg.vocab_size);
        let row = &out_with.logits[s];
        assert_eq!(row.len(), cfg.vocab_size);
        let rmax = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let rsum: f64 = row.iter().map(|&v| f64::from(v - rmax).exp()).sum();
        let expected = (f64::from(row[tok as usize] - rmax).exp() / rsum) as f32;
        assert!(
            (prob - expected).abs() < 1e-4,
            "slot {s} top1_prob mismatch: got {prob}, expected {expected}"
        );
    }

    // Disabling stochastic logits must skip host logits while returning identical tokens & probs.
    dspark.set_return_stochastic_logits(false);
    assert!(!dspark.return_stochastic_logits());
    dspark
        .seed_prefill_metal(&engine, &st.scratch.dspark_taps, prompt.len())
        .expect("re-seed dspark");
    let mut rng_without = 0xfeed_face_1234_5678u64;
    let out_without = dspark
        .draft_block_metal(
            &engine,
            prompt[prompt.len() - 1],
            &st.last_dspark_tap,
            prompt.len() - 1,
            0.8,
            None,
            &mut rng_without,
        )
        .expect("stochastic draft without logits");
    assert_eq!(out_without.logits, Vec::<Vec<f32>>::new());
    assert_eq!(out_without.tokens, out_with.tokens);
    assert_eq!(out_without.top1_probs, out_with.top1_probs);
}
