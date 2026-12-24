#![cfg(target_os = "macos")]
//! End-to-end Metal DSpark `T16` MTP pack + repack parity tests against CPU reference.

use std::sync::Arc;

use siphon_runtime::dsv41::{
    Dsv41CaptureOpts, Dsv41Config, Dsv41CpuEngine, Dsv41ExpertWeight, Dsv41MetalEngine,
    Dsv41MetalOptions, Dsv41MetalSpecSession, Dsv41ModelWeights,
};

fn argmax(xs: &[f32]) -> u32 {
    xs.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(i, _)| i as u32)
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

    use siphon_quant::dsv41_pack::{Dsv41PackOptions, Dsv41PackRecipe, pack_dsv41_checkpoint};
    use siphon_runtime::dsv41::weights::Dsv41HcWeights;
    use siphon_runtime::dsv41::{Dsv41AttentionWeights, Dsv41LinearWeight, Dsv41SpecMode};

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
            let packed = siphon_runtime::dsv41::weights::quantize_linear_to_nvfp4(&lin)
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
