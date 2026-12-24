use std::sync::Arc;

use anyhow::Result;
use half::f16;
use siphon::SamplingParams;

use crate::{
    absvq::{
        ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB, AbsVqCodebook,
        dequant_row_absvq4d256, dequant_row_absvq8d16, dequant_row_absvq256, dequant_row_absvq4096,
        encode_row_absvq4096, quantize_nvfp4_slab_to_absvq4d256, quantize_nvfp4_slab_to_absvq8d16,
        quantize_nvfp4_slab_to_absvq8d256, quantize_nvfp4_slab_to_absvq4096,
    },
    dflash2_generic::{Dflash2DraftStep, Dflash2Spec},
    dsv41::{
        Dfly2Config, Dfly2Drafter, Dfly2Weights, Dsv41CaptureOpts, Dsv41Config, Dsv41CpuEngine,
        Dsv41Dflash2Bridge, Dsv41ExpertWeight, Dsv41ModelWeights, Dsv41SpecMode, Dsv41SpecSession,
        Dsv41Stage0Client, Dsv41Stage0Server, Dsv41WireFormat,
        cpu::{
            apply_rope_inplace, hc_split_sinkhorn, precompute_rope_inv_freq,
            select_candidate_blocks,
        },
        pp_net::{decode_boundary_payload, encode_boundary_payload},
    },
    host_sampling::{argmax_f32, splitmix64_f32},
    nvfp4_host::bf16_bits_to_f32,
};

/// Minimal synthetic DFlash-2 bridge consuming `dflash_taps` for end-to-end verification tests.
struct SyntheticDflash2Bridge {
    spec: Dflash2Spec,
    tap_layers: Vec<usize>,
    observed_tokens: usize,
    last_tap_hash: u32,
    vocab: usize,
    cand_ids: Vec<u32>,
}

impl SyntheticDflash2Bridge {
    fn new(tap_layers: Vec<usize>, block_size: usize, vocab: usize) -> Self {
        Self {
            spec: Dflash2Spec::new(block_size, 4),
            tap_layers,
            observed_tokens: 0,
            last_tap_hash: 0,
            vocab,
            cand_ids: Vec::new(),
        }
    }
}

impl Dsv41Dflash2Bridge for SyntheticDflash2Bridge {
    fn spec(&self) -> Dflash2Spec {
        self.spec
    }

    fn tap_layer_ids(&self) -> &[usize] {
        &self.tap_layers
    }

    fn reset(&mut self) {
        self.observed_tokens = 0;
        self.last_tap_hash = 0;
        self.cand_ids.clear();
    }

    fn observe_accepted_taps(
        &mut self,
        taps: &[Vec<f32>],
        n_accepted: usize,
        start_pos: usize,
    ) -> Result<()> {
        assert_eq!(taps.len(), self.tap_layers.len());
        assert_eq!(start_pos, self.observed_tokens);
        let mut h = 0u32;
        for t in taps {
            for &v in t.iter().take(8) {
                h = h.wrapping_add(v.to_bits());
            }
        }
        self.last_tap_hash = h;
        self.observed_tokens += n_accepted;
        Ok(())
    }

    fn propose_draft(
        &mut self,
        anchor_tok: u32,
        _anchor_pos: usize,
        _sampling: &SamplingParams,
        _rng: &mut u64,
    ) -> Result<Dflash2DraftStep> {
        let n = self.spec.num_draft_tokens;
        let top_k = self.spec.selector_top_k;
        let mut draft_tokens = Vec::with_capacity(n);
        let mut proposal_q_rows = Vec::with_capacity(n);
        self.cand_ids.clear();
        for s in 0..n {
            let base =
                ((anchor_tok as usize + s + (self.last_tap_hash as usize)) % self.vocab) as u32;
            draft_tokens.push(base);
            let mut q = [0.0f32; 16];
            q[0] = 0.7;
            q[1] = 0.1;
            q[2] = 0.1;
            q[3] = 0.1;
            proposal_q_rows.push(q);
            for c in 0..top_k {
                self.cand_ids
                    .push(((base as usize + c) % self.vocab) as u32);
            }
        }
        Ok(Dflash2DraftStep {
            anchor_tok,
            draft_tokens,
            proposal_q_rows,
        })
    }

    fn last_cand_ids(&self) -> Option<&[u32]> {
        Some(&self.cand_ids)
    }
}

/// Converts a BF16 `[E, out_dim, in_dim]` expert slab into ModelOpt NVFP4 bytes (`E2M1` +
/// block-16 `F8_E4M3` + per-expert `gs2`) so we can test NVFP4, AbsVQ-4D-256, and AbsVQ-8D-4096.
fn bf16_experts_to_nvfp4(
    data: &[u16],
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let q_cols = in_dim / 2;
    let s_cols = in_dim / 16;
    let n_rows = num_experts * out_dim;
    let mut weight = vec![0u8; n_rows * q_cols];
    let mut scale = vec![0u8; n_rows * s_cols];
    let gs2 = vec![1.0f32; num_experts];

    let encode_e2m1 = |v: f32| -> u8 {
        const MAGS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let sign = if v < 0.0 { 8u8 } else { 0u8 };
        let av = v.abs();
        let mut best = 0u8;
        let mut best_d = f32::INFINITY;
        for (i, &m) in MAGS.iter().enumerate() {
            let d = (av - m).abs();
            if d < best_d {
                best_d = d;
                best = i as u8;
            }
        }
        sign | best
    };

    // Simple positive E4M3FN encoder (1..=448 / subnormals) for block-16 scales.
    let encode_e4m3_pos = |val: f32| -> (u8, f32) {
        let mut best_b = 0x38u8;
        let mut best_v = 1.0f32;
        let mut best_err = f32::INFINITY;
        for b in 1u8..0x7Fu8 {
            let v = crate::nvfp4_host::fp8_e4m3_to_f32(b);
            if v <= 0.0 {
                continue;
            }
            let err = (v - val).abs();
            if err < best_err {
                best_err = err;
                best_b = b;
                best_v = v;
            }
        }
        (best_b, best_v)
    };

    for r in 0..n_rows {
        let src = &data[r * in_dim..(r + 1) * in_dim];
        for b in 0..s_cols {
            let mut amax = 0.0f32;
            for j in 0..16 {
                amax = amax.max(bf16_bits_to_f32(src[b * 16 + j]).abs());
            }
            let (sb, sc) = encode_e4m3_pos((amax / 6.0).max(1.0 / 512.0));
            scale[r * s_cols + b] = sb;
            let inv_sc = 1.0 / sc;
            for j in 0..8 {
                let lo = encode_e2m1(bf16_bits_to_f32(src[b * 16 + 2 * j]) * inv_sc);
                let hi = encode_e2m1(bf16_bits_to_f32(src[b * 16 + 2 * j + 1]) * inv_sc);
                weight[r * q_cols + b * 8 + j] = lo | (hi << 4);
            }
        }
    }

    (weight, scale, gs2)
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

#[test]
fn hf_config_and_dfly2_config_parse_reference_json() {
    let ref_cfg = std::path::Path::new("/tmp/ds41_ref/config.json");
    if ref_cfg.is_file() {
        let text = std::fs::read_to_string(ref_cfg).unwrap();
        let cfg = Dsv41Config::from_hf_config_str(&text).unwrap();
        assert_eq!(cfg.num_hidden_layers, 40);
        assert_eq!(cfg.num_nextn_predict_layers, 3);
        assert_eq!(cfg.hidden_size, 5120);
        assert_eq!(cfg.moe_intermediate_size, 2304);
        assert_eq!(cfg.n_routed_experts, 384);
        assert_eq!(cfg.num_experts_per_tok, 6);
        assert_eq!(cfg.kv_source_layer_ids, vec![2, 8, 14, 20]);
        assert_eq!(
            cfg.index_source_layer_ids,
            vec![2, 8, 14, 20, 24, 28, 32, 36]
        );
        assert_eq!(cfg.candidate_source_layer_id, Some(20));
        assert_eq!(cfg.engram_layer_ids, vec![1, 14]);
        assert_eq!(cfg.dspark_block_size, 5);
        assert_eq!(cfg.dspark_target_layer_ids, vec![37, 38, 39]);
        assert_eq!(cfg.dspark_n_routed_experts, 128);
        assert_eq!(cfg.dspark_num_experts_per_tok, 3);
        assert_eq!(cfg.kv_source_for_layer(28), Some(20));
        assert_eq!(cfg.kv_source_for_layer(1), None);
    }

    let ref_dfly = std::path::Path::new("/tmp/ds41_ref/dfly2/config.json");
    if ref_dfly.is_file() {
        let text = std::fs::read_to_string(ref_dfly).unwrap();
        let dcfg = Dfly2Config::from_hf_config_str(&text).unwrap();
        assert_eq!(dcfg.block_size, 6);
        assert!(!dcfg.causal_block);
        assert_eq!(dcfg.target_kv_layers, vec![28, 32, 36]);
        assert_eq!(dcfg.target_index_layers, vec![28, 32, 36]);
        assert_eq!(dcfg.index_topk, 512);
        assert_eq!(dcfg.mtp_fusion.as_deref(), Some("slot0"));
        assert_eq!(dcfg.hidden_correction_intermediate_size, Some(5120));
        let ac = dcfg.attentive_correction.as_ref().unwrap();
        assert_eq!(ac.source_layer, -1);
        assert!(ac.block_keys);
        assert_eq!(ac.block_mode, "gated");
        assert_eq!(ac.block_kv_in, "hidden_embed");
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "checks Sinkhorn, plain/YaRN RoPE inverse, candidate pinning, and Python golden vectors"
)]
fn math_invariants_sinkhorn_rope_inverse_and_candidate_pinning() {
    // 1. Sinkhorn-Knopp column sums == 1.0 (±1e-5) and doubly stochasticity.
    let mut rng = 42u64;
    let hc = 4usize;
    let mix_len = (2 + hc) * hc;
    let mixes: Vec<f32> = (0..mix_len)
        .map(|_| (splitmix64_f32(&mut rng) - 0.5) * 4.0)
        .collect();
    let base: Vec<f32> = (0..mix_len)
        .map(|_| (splitmix64_f32(&mut rng) - 0.5) * 1.5)
        .collect();
    let (pre, post, comb) = hc_split_sinkhorn(&mixes, &[0.7, 0.5, 0.9], &base, hc, 20, 1e-6);
    assert!(pre.iter().all(|&p| p > 0.0 && p <= 1.0 + 1e-5));
    assert!(post.iter().all(|&p| (0.0..=2.0).contains(&p)));
    for k in 0..hc {
        let col_sum: f32 = (0..hc).map(|j| comb[j * hc + k]).sum();
        assert!((col_sum - 1.0).abs() < 1e-5, "col {k} sum = {col_sum}");
    }
    for j in 0..hc {
        let row_sum: f32 = (0..hc).map(|k| comb[j * hc + k]).sum();
        assert!((row_sum - 1.0).abs() < 2e-4, "row {j} sum = {row_sum}");
    }

    // 2. RoPE forward then inverse recovers x (±1e-5) for both plain and YaRN RoPE.
    for (orig_len, base_theta, factor) in [(0usize, 10_000.0f32, 1.0f32), (65_536, 160_000.0, 16.0)]
    {
        let inv_freq = precompute_rope_inv_freq(64, base_theta, orig_len, factor, 32.0, 1.0);
        for &pos in &[0usize, 1, 77, 65_536, 140_000] {
            let orig: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.13).sin() - 0.3).collect();
            let mut v = orig.clone();
            apply_rope_inplace(&mut v, &inv_freq, pos, false);
            apply_rope_inplace(&mut v, &inv_freq, pos, true);
            let max_err = orig
                .iter()
                .zip(&v)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-5,
                "rope inverse error {max_err} at pos={pos}, orig_len={orig_len}"
            );
        }
    }

    // 3. select_candidate_blocks ALWAYS pins the newest block even with the lowest score.
    let scores = vec![
        10.0, 9.0, 8.0, 7.0, // block 0 (highest)
        6.0, 5.0, 4.0, 3.0, // block 1 (2nd highest)
        2.0, 1.0, 0.5, 0.2, // block 2
        -99.0, -98.0, // block 3 (partial newest block with terrible scores!)
    ];
    let keep = select_candidate_blocks(&scores, scores.len(), 2, 4);
    assert_eq!(keep.len(), scores.len());
    // Block 0 (best) and Block 3 (pinned newest!) must be kept; Blocks 1 & 2 dropped.
    assert!(keep[0..4].iter().all(|&k| k));
    assert!(keep[4..12].iter().all(|&k| !k));
    assert!(keep[12..14].iter().all(|&k| k));

    // 4. Cross-check Sinkhorn & YaRN frequencies against Python reference golden vectors.
    let py_mixes: Vec<f32> = (0..24)
        .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.15)
        .collect();
    let py_base: Vec<f32> = (0..24)
        .map(|i| (((i * 11 + 5) % 19) as f32 - 9.0) * 0.08)
        .collect();
    let (g_pre, g_post, g_comb) =
        hc_split_sinkhorn(&py_mixes, &[0.7, 0.5, 0.9], &py_base, 4, 20, 1e-6);
    let want_pre = [0.186_184_8_f32, 0.766_742_1, 0.329_599_8, 0.607_068];
    let want_post = [1.042_474_4_f32, 0.378_466_5, 1.336_375_5, 0.603_069_6];
    let want_comb = [
        0.342_677_4_f32,
        0.175_695_7,
        0.305_930_9,
        0.175_694_9,
        0.004_163_5,
        0.489_419_5,
        0.016_994_2,
        0.489_421_8,
        0.163_736_9,
        0.083_951_7,
        0.668_36,
        0.083_950_4,
        0.489_421_1,
        0.250_932_1,
        0.008_713_9,
        0.250_931_9,
    ];
    for (a, b) in g_pre.iter().zip(&want_pre) {
        assert!((a - b).abs() < 1e-5, "pre mismatch: {a} vs {b}");
    }
    for (a, b) in g_post.iter().zip(&want_post) {
        assert!((a - b).abs() < 1e-5, "post mismatch: {a} vs {b}");
    }
    for (a, b) in g_comb.iter().zip(&want_comb) {
        assert!((a - b).abs() < 1e-5, "comb mismatch: {a} vs {b}");
    }

    let yarn = precompute_rope_inv_freq(64, 160_000.0, 65_536, 16.0, 32.0, 1.0);
    let want_yarn = [
        (0usize, 1.0_f32),
        (1, 0.687_656_02),
        (8, 0.05),
        (15, 0.003_635_538_6),
        (24, 1.953_12e-5),
        (31, 5.681e-7),
    ];
    for (idx, want) in want_yarn {
        assert!(
            (yarn[idx] - want).abs() < 1e-6,
            "yarn[{idx}] mismatch: {} vs {want}",
            yarn[idx]
        );
    }
}

#[test]
fn backbone_two_stage_pipeline_parity_is_bit_exact() {
    let cfg = Dsv41Config::synthetic_small();
    let full_weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 101));
    let stage0_weights = Arc::new(full_weights.slice_stage(0, 4).unwrap());
    let stage1_weights = Arc::new(full_weights.slice_stage(4, 6).unwrap());

    let full_engine = Dsv41CpuEngine::new(full_weights).unwrap();
    let s0_engine = Dsv41CpuEngine::new(stage0_weights).unwrap();
    let s1_engine = Dsv41CpuEngine::new(stage1_weights).unwrap();

    let mut full_st = full_engine.new_state().unwrap();
    let mut s0_st = s0_engine.new_state().unwrap();
    let mut s1_st = s1_engine.new_state().unwrap();

    // Prompt length 15 > sliding_window (8) AND odd (tests r=2 compressor remainder + ring wrap!).
    let prompt: Vec<u32> = (0..15)
        .map(|i| (i * 7 + 3) % (cfg.vocab_size as u32))
        .collect();
    let opts = Dsv41CaptureOpts {
        full_logits: true,
        capture_dspark_hidden: true,
        ..Dsv41CaptureOpts::default()
    };

    let full_pre = full_engine
        .forward_tokens(&mut full_st, &prompt, 0, &opts)
        .unwrap();
    let s0_pre = s0_engine
        .forward_stage(
            &mut s0_st,
            Some(&prompt),
            None,
            0,
            &Dsv41CaptureOpts::default(),
        )
        .unwrap();
    let s1_pre = s1_engine
        .forward_stage(&mut s1_st, None, Some(&s0_pre.boundary), 0, &opts)
        .unwrap();

    let fl = full_pre.logits.as_ref().unwrap();
    let pl = s1_pre.logits.as_ref().unwrap();
    let pre_max_diff = fl
        .iter()
        .zip(pl)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        pre_max_diff, 0.0,
        "prefill 2-stage pipeline diff = {pre_max_diff}"
    );

    let mut next_tok = argmax_f32(&fl[(prompt.len() - 1) * cfg.vocab_size..]);
    for step in 0..10 {
        let pos = prompt.len() + step;
        let f_out = full_engine
            .forward_tokens(&mut full_st, &[next_tok], pos, &opts)
            .unwrap();
        let s0_out = s0_engine
            .forward_stage(
                &mut s0_st,
                Some(&[next_tok]),
                None,
                pos,
                &Dsv41CaptureOpts::default(),
            )
            .unwrap();
        let s1_out = s1_engine
            .forward_stage(&mut s1_st, None, Some(&s0_out.boundary), pos, &opts)
            .unwrap();

        let fl = f_out.logits.as_ref().unwrap();
        let pl = s1_out.logits.as_ref().unwrap();
        let diff = fl
            .iter()
            .zip(pl)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(diff, 0.0, "step {step} 2-stage pipeline diff = {diff}");
        next_tok = argmax_f32(fl);
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies NVFP4, AbsVQ-4D-256, and AbsVQ-8D-4096 expert slabs end-to-end against BF16"
)]
fn absvq_4d256_and_4096_and_nvfp4_moe_paths_correlate_with_bf16() {
    let mut cfg = Dsv41Config::synthetic_small();
    cfg.num_hidden_layers = 2;
    cfg.num_nextn_predict_layers = 0;
    cfg.dspark_block_size = 0;
    cfg.dspark_target_layer_ids.clear();
    cfg.engram_layer_ids.clear();
    cfg.compress_ratios = vec![0, 0];
    cfg.kv_source_layer_ids.clear();
    cfg.index_source_layer_ids.clear();
    cfg.candidate_source_layer_id = None;
    cfg.hidden_size = 256;
    cfg.moe_intermediate_size = 256;
    cfg.n_routed_experts = 4;
    cfg.num_experts_per_tok = 2;

    let base_weights = Dsv41ModelWeights::new_synthetic(&cfg, 777);

    // Build NVFP4, AbsVQ-4D-256, and AbsVQ-8D-4096 clones from base BF16 experts.
    let mut nvfp4_weights = base_weights.clone();
    let mut avq4d_weights = base_weights.clone();
    let mut avq4096_weights = base_weights.clone();

    let cb4096 = AbsVqCodebook::from_u8_bytes(ABSVQ_4096_CB);
    for l in 0..cfg.num_hidden_layers {
        for proj in 0..3 {
            let src_exp = match proj {
                0 => &base_weights.layers[l].ffn.experts_w1,
                1 => &base_weights.layers[l].ffn.experts_w2,
                _ => &base_weights.layers[l].ffn.experts_w3,
            };
            let Dsv41ExpertWeight::Bf16 {
                data,
                num_experts,
                out_dim,
                in_dim,
            } = src_exp
            else {
                unreachable!()
            };

            let (nq, ns, gs2) = bf16_experts_to_nvfp4(data, *num_experts, *out_dim, *in_dim);
            let n_rows = num_experts * out_dim;
            let (q4d, s4d_bytes) =
                quantize_nvfp4_slab_to_absvq4d256(&nq, &ns, &gs2, n_rows, *in_dim, 8);
            let s4d: Vec<u16> = s4d_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();

            let (q4096, s4096_bytes) =
                quantize_nvfp4_slab_to_absvq4096(&nq, &ns, &gs2, n_rows, *in_dim, 8);
            let s4096: Vec<u16> = s4096_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();

            // Verify our fast orthogonal H_256 expert_matvec matches dequant_row_absvq* bit-closely!
            if l == 0 && proj == 0 {
                let x: Vec<f32> = (0..*in_dim).map(|i| ((i as f32) * 0.17).cos()).collect();
                let exp_4d = Dsv41ExpertWeight::AbsVq4d256 {
                    codes: q4d.clone(),
                    scales: s4d.clone(),
                    num_experts: *num_experts,
                    out_dim: *out_dim,
                    in_dim: *in_dim,
                    group_shift: 8,
                };
                let mut fast_out = vec![0.0f32; *out_dim];
                exp_4d.expert_matvec(0, &x, &mut fast_out);
                let scales_f16: Vec<f16> = s4d.iter().map(|&b| f16::from_bits(b)).collect();
                let deq_r0 =
                    dequant_row_absvq4d256(&q4d[..96], &scales_f16[..1], ABSVQ_4D256_CB, 8);
                let ref_dot: f32 = deq_r0.iter().zip(&x).map(|(a, b)| a * b).sum();
                assert!(
                    (fast_out[0] - ref_dot).abs() < 1e-4,
                    "AbsVq4d256 fast matvec ({}) != dequant dot ({ref_dot})",
                    fast_out[0]
                );

                // Also test direct encode_row_absvq4096 + dequant_row_absvq4096 consistency.
                let mut payload = vec![0u8; 80];
                let mut sc_f16 = vec![f16::ZERO; 1];
                let row0_f32: Vec<f32> = data[..256].iter().map(|&b| bf16_bits_to_f32(b)).collect();
                encode_row_absvq4096(&row0_f32, &cb4096, 8, &mut payload, &mut sc_f16);
                let deq_4096 = dequant_row_absvq4096(&payload, &sc_f16, ABSVQ_4096_CB, 8);
                assert!(cosine_sim(&row0_f32, &deq_4096) > 0.90);

                // Verify AbsVq8d256 and AbsVq8d16 CPU fast matvec == dequant dot.
                let (q8d256, s8d256_b) =
                    quantize_nvfp4_slab_to_absvq8d256(&nq, &ns, &gs2, n_rows, *in_dim, 8);
                let s8d256: Vec<u16> = s8d256_b
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect();
                let exp_8d256 = Dsv41ExpertWeight::AbsVq8d256 {
                    codes: q8d256.clone(),
                    scales: s8d256.clone(),
                    num_experts: *num_experts,
                    out_dim: *out_dim,
                    in_dim: *in_dim,
                    group_shift: 8,
                };
                let mut fast_8d256 = vec![0.0f32; *out_dim];
                exp_8d256.expert_matvec(0, &x, &mut fast_8d256);
                let u16_r0: Vec<u16> = q8d256[..64]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect();
                let sc8d256_f16 = [f16::from_bits(s8d256[0])];
                let deq_8d256 = dequant_row_absvq256(&u16_r0, &sc8d256_f16, ABSVQ_8D256_CB, 8);
                let ref_dot_8d256: f32 = deq_8d256.iter().zip(&x).map(|(a, b)| a * b).sum();
                assert!(
                    (fast_8d256[0] - ref_dot_8d256).abs() < 1e-4,
                    "AbsVq8d256 fast matvec ({}) != dequant dot ({ref_dot_8d256})",
                    fast_8d256[0]
                );

                let (codes_16, sc_bytes_16) =
                    quantize_nvfp4_slab_to_absvq8d16(&nq, &ns, &gs2, n_rows, *in_dim, 8);
                let vq16_scales: Vec<u16> = sc_bytes_16
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect();
                let exp_8d16 = Dsv41ExpertWeight::AbsVq8d16 {
                    codes: codes_16.clone(),
                    scales: vq16_scales.clone(),
                    num_experts: *num_experts,
                    out_dim: *out_dim,
                    in_dim: *in_dim,
                    group_shift: 8,
                };
                let mut fast_8d16 = vec![0.0f32; *out_dim];
                exp_8d16.expert_matvec(0, &x, &mut fast_8d16);
                let sc8d16_f16 = [f16::from_bits(vq16_scales[0])];
                let row0_8d16 =
                    dequant_row_absvq8d16(&codes_16[..48], &sc8d16_f16, ABSVQ_8D16_CB, 8);
                let ref_dot_8d16: f32 = row0_8d16.iter().zip(&x).map(|(a, b)| a * b).sum();
                assert!(
                    (fast_8d16[0] - ref_dot_8d16).abs() < 1e-4,
                    "AbsVq8d16 fast matvec ({}) != dequant dot ({ref_dot_8d16})",
                    fast_8d16[0]
                );
            }

            let nv = Dsv41ExpertWeight::Nvfp4 {
                weight: nq,
                weight_scale: ns,
                weight_scale_2: gs2,
                num_experts: *num_experts,
                out_dim: *out_dim,
                in_dim: *in_dim,
            };
            let a4d = Dsv41ExpertWeight::AbsVq4d256 {
                codes: q4d,
                scales: s4d,
                num_experts: *num_experts,
                out_dim: *out_dim,
                in_dim: *in_dim,
                group_shift: 8,
            };
            let a4096 = Dsv41ExpertWeight::AbsVq4096 {
                codes: q4096,
                scales: s4096,
                num_experts: *num_experts,
                out_dim: *out_dim,
                in_dim: *in_dim,
                group_shift: 8,
            };

            match proj {
                0 => {
                    nvfp4_weights.layers[l].ffn.experts_w1 = nv;
                    avq4d_weights.layers[l].ffn.experts_w1 = a4d;
                    avq4096_weights.layers[l].ffn.experts_w1 = a4096;
                }
                1 => {
                    nvfp4_weights.layers[l].ffn.experts_w2 = nv;
                    avq4d_weights.layers[l].ffn.experts_w2 = a4d;
                    avq4096_weights.layers[l].ffn.experts_w2 = a4096;
                }
                _ => {
                    nvfp4_weights.layers[l].ffn.experts_w3 = nv;
                    avq4d_weights.layers[l].ffn.experts_w3 = a4d;
                    avq4096_weights.layers[l].ffn.experts_w3 = a4096;
                }
            }
        }
    }

    let prompt = vec![3u32, 11, 27, 45];
    let run = |w: Dsv41ModelWeights| -> Vec<f32> {
        let eng = Dsv41CpuEngine::new(Arc::new(w)).unwrap();
        let mut st = eng.new_state().unwrap();
        eng.forward_tokens(&mut st, &prompt, 0, &Dsv41CaptureOpts::default())
            .unwrap()
            .logits
            .unwrap()
    };

    let l_bf16 = run(base_weights);
    let l_nvfp4 = run(nvfp4_weights);
    let l_4d = run(avq4d_weights);
    let l_4096 = run(avq4096_weights);

    assert!(
        cosine_sim(&l_bf16, &l_nvfp4) > 0.99,
        "NVFP4 cosine sim too low: {}",
        cosine_sim(&l_bf16, &l_nvfp4)
    );
    assert!(
        cosine_sim(&l_bf16, &l_4d) > 0.98,
        "AbsVQ-4D-256 cosine sim too low: {}",
        cosine_sim(&l_bf16, &l_4d)
    );
    assert!(
        cosine_sim(&l_bf16, &l_4096) > 0.98,
        "AbsVQ-8D-4096 cosine sim too low: {}",
        cosine_sim(&l_bf16, &l_4096)
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies bit-exact greedy parity and coupled stochastic runs across all 7 speculative modes"
)]
fn speculative_modes_all_match_plain_greedy_bit_exact_and_rollback_caches_exactly() {
    let cfg = Dsv41Config::synthetic_small();
    let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 2026));
    let engine = Arc::new(Dsv41CpuEngine::new(Arc::clone(&weights)).unwrap());
    let dfly_cfg = Dfly2Config::synthetic_for_target(&cfg, vec![4, 5]);
    let dfly_weights = Dfly2Weights::new_synthetic(&dfly_cfg, 3030);

    // 1. Plain baseline over a prompt (len 11, crosses SWA window & r=2 remainder during 24 steps!).
    let base_prompt: Vec<u32> = vec![5, 12, 23, 34, 45, 56, 67, 78, 89, 10, 21];
    let n_gen = 24usize;
    let mut plain_sess = Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::None).unwrap();
    let plain_tokens = plain_sess.generate(&base_prompt, n_gen).unwrap();
    assert_eq!(plain_tokens.len(), n_gen);

    // Build a second prompt that embeds a repeated span matching the model's own greedy output so
    // PromptLookup, DSparkWithLookup, and DFly2WithLookup are GUARANTEED to fire lookup hits!
    let mut copy_prompt = Vec::new();
    copy_prompt.extend_from_slice(&base_prompt);
    copy_prompt.extend_from_slice(&plain_tokens[..10]);
    // Re-run Plain on `copy_prompt` for exact reference on the copy-heavy prompt too.
    let mut plain_copy_sess =
        Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::None).unwrap();
    let plain_copy_tokens = plain_copy_sess.generate(&copy_prompt, n_gen).unwrap();

    // Also construct a prompt whose tail repeats a 10-token span from earlier in the SAME prompt
    // (guaranteed standalone 7-gram lookup trigger on step 1!).
    let mut lookup_prompt = Vec::new();
    lookup_prompt.extend_from_slice(&[11, 22, 33, 44, 55, 66, 77, 88, 99, 101, 102, 103, 104, 105]);
    lookup_prompt.extend_from_slice(&[3, 4, 11, 22, 33, 44, 55, 66, 77]); // 7-gram match!
    let mut plain_lookup_sess =
        Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::None).unwrap();
    let plain_lookup_tokens = plain_lookup_sess.generate(&lookup_prompt, n_gen).unwrap();

    // 2. DSpark (full block + adaptive confidence truncation).
    let mut dspark_sess =
        Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::DSpark).unwrap();
    let dspark_tokens = dspark_sess.generate(&base_prompt, n_gen).unwrap();
    assert_eq!(
        dspark_tokens, plain_tokens,
        "DSpark tokens diverged from Plain!"
    );
    assert!(dspark_sess.stats().drafted > 0);
    // Target KV / Compressor / SWA / Engram caches after 24 tokens MUST match Plain bit-for-bit!
    assert!(
        dspark_sess
            .target_state()
            .max_cache_diff(plain_sess.target_state())
            < 1e-6,
        "DSpark rollback cache drift = {}",
        dspark_sess
            .target_state()
            .max_cache_diff(plain_sess.target_state())
    );

    let mut dspark_adapt = Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::DSpark)
        .unwrap()
        .with_adaptive_conf_threshold(Some(0.55));
    let dspark_adapt_tokens = dspark_adapt.generate(&base_prompt, n_gen).unwrap();
    assert_eq!(
        dspark_adapt_tokens, plain_tokens,
        "DSpark adaptive-confidence tokens diverged from Plain!"
    );

    // 3. DFly-2 (zero drafter KV cache, reads target [4, 5] KV + topk indices + mtp_fusion +
    //    hidden_correction + gated attentive_correction).
    let dfly_drafter = Dfly2Drafter::new(Arc::clone(&weights), dfly_weights.clone()).unwrap();
    let mut dfly_sess = Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::DFly2)
        .unwrap()
        .with_dfly2(dfly_drafter);
    let dfly_tokens = dfly_sess.generate(&base_prompt, n_gen).unwrap();
    assert_eq!(
        dfly_tokens, plain_tokens,
        "DFly-2 tokens diverged from Plain!"
    );
    assert!(dfly_sess.stats().drafted > 0);
    assert!(
        dfly_sess
            .target_state()
            .max_cache_diff(plain_sess.target_state())
            < 1e-6,
        "DFly-2 rollback cache drift = {}",
        dfly_sess
            .target_state()
            .max_cache_diff(plain_sess.target_state())
    );

    // 4. Standalone PromptLookup (on both base_prompt and lookup_prompt).
    let mut pl_sess =
        Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::PromptLookup).unwrap();
    let pl_tokens = pl_sess.generate(&lookup_prompt, n_gen).unwrap();
    assert_eq!(
        pl_tokens, plain_lookup_tokens,
        "PromptLookup tokens diverged from Plain!"
    );
    assert!(
        pl_sess
            .target_state()
            .max_cache_diff(plain_lookup_sess.target_state())
            < 1e-6,
        "PromptLookup rollback cache drift"
    );

    // 5. DSparkWithLookup & DFly2WithLookup (hybrid neural + T1-gated PromptLookup).
    let mut dspark_pl =
        Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::DSparkWithLookup).unwrap();
    let dspark_pl_tokens = dspark_pl.generate(&copy_prompt, n_gen).unwrap();
    assert_eq!(
        dspark_pl_tokens, plain_copy_tokens,
        "DSparkWithLookup tokens diverged from Plain!"
    );
    assert!(
        dspark_pl
            .target_state()
            .max_cache_diff(plain_copy_sess.target_state())
            < 1e-6
    );

    let dfly_drafter2 = Dfly2Drafter::new(Arc::clone(&weights), dfly_weights.clone()).unwrap();
    let mut dfly_pl = Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::DFly2WithLookup)
        .unwrap()
        .with_dfly2(dfly_drafter2);
    let dfly_pl_tokens = dfly_pl.generate(&copy_prompt, n_gen).unwrap();
    assert_eq!(
        dfly_pl_tokens, plain_copy_tokens,
        "DFly2WithLookup tokens diverged from Plain!"
    );
    assert!(
        dfly_pl
            .target_state()
            .max_cache_diff(plain_copy_sess.target_state())
            < 1e-6
    );

    // 6. DFlash-2 bridge consuming `dflash_taps` + `verify_dflash2_greedy`.
    let bridge = SyntheticDflash2Bridge::new(vec![1, 3, 5], 5, cfg.vocab_size);
    let mut dflash_sess = Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::DFlash2)
        .unwrap()
        .with_dflash2(Box::new(bridge));
    let dflash_tokens = dflash_sess.generate(&base_prompt, n_gen).unwrap();
    assert_eq!(
        dflash_tokens, plain_tokens,
        "DFlash-2 tokens diverged from Plain!"
    );
    assert!(dflash_sess.stats().dflash2_stats.rounds > 0);
    assert!(
        dflash_sess
            .target_state()
            .max_cache_diff(plain_sess.target_state())
            < 1e-6
    );

    // 7. Coupled stochastic verification (temperature > 0) across DSpark, DFly-2, and DFlash-2.
    let stoch = SamplingParams {
        temperature: 0.8,
        top_p: 0.95,
        ..SamplingParams::default()
    };
    let mut stoch_dspark = Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::DSpark)
        .unwrap()
        .with_sampling(stoch, 999);
    let s1 = stoch_dspark.generate(&base_prompt, 12).unwrap();
    assert_eq!(s1.len(), 12);

    let dfly_drafter3 = Dfly2Drafter::new(Arc::clone(&weights), dfly_weights).unwrap();
    let mut stoch_dfly = Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::DFly2)
        .unwrap()
        .with_dfly2(dfly_drafter3)
        .with_sampling(stoch, 1001);
    let s2 = stoch_dfly.generate(&base_prompt, 12).unwrap();
    assert_eq!(s2.len(), 12);

    let bridge2 = SyntheticDflash2Bridge::new(vec![2, 5], 4, cfg.vocab_size);
    let mut stoch_dflash = Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::DFlash2)
        .unwrap()
        .with_dflash2(Box::new(bridge2))
        .with_sampling(stoch, 1003);
    let s3 = stoch_dflash.generate(&base_prompt, 12).unwrap();
    assert_eq!(s3.len(), 12);
}

#[test]
fn rollback_restores_exact_cache_state_across_swa_wrap_and_r2_compressor() {
    let cfg = Dsv41Config::synthetic_small();
    let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 5150));
    let engine = Dsv41CpuEngine::new(weights).unwrap();

    let mut st_ref = engine.new_state().unwrap();
    let mut st_rb = engine.new_state().unwrap();

    // Prefill 9 tokens (> sliding_window=8, odd length so r=2 compressor has partial state!).
    let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
    let opts = Dsv41CaptureOpts {
        capture_dfly2_target_layers: vec![4, 5],
        ..Dsv41CaptureOpts::default()
    };
    engine
        .forward_tokens(&mut st_ref, &prompt, 0, &opts)
        .unwrap();
    engine
        .forward_tokens(&mut st_rb, &prompt, 0, &opts)
        .unwrap();

    // Advance reference by 2 tokens sequentially (9 -> 10 -> 11).
    engine.forward_tokens(&mut st_ref, &[10], 9, &opts).unwrap();
    engine
        .forward_tokens(&mut st_ref, &[20], 10, &opts)
        .unwrap();

    // Advance rollback state by 6 tokens in one verify pass ([10, 20, 30, 40, 50, 60] at 9..15),
    // overwriting SWA ring slots and advancing r=2 compressor by 3 groups, then roll back to 11!
    let verify_opts = Dsv41CaptureOpts {
        full_logits: true,
        capture_dfly2_target_layers: vec![4, 5],
        record_rollback_snapshot: true,
        ..Dsv41CaptureOpts::default()
    };
    engine
        .forward_tokens(&mut st_rb, &[10, 20, 30, 40, 50, 60], 9, &verify_opts)
        .unwrap();
    st_rb.rollback_to(11).unwrap();

    assert_eq!(st_rb.seq_len, st_ref.seq_len);
    assert_eq!(
        st_rb.max_cache_diff(&st_ref),
        0.0,
        "rollback_to must restore SWA/Compressor/Indexer/Engram caches bit-exact!"
    );
    assert_eq!(st_rb.dfly2_last_topk_idxs, st_ref.dfly2_last_topk_idxs);
    assert_eq!(
        st_rb.dfly2_last_final_norm_hidden,
        st_ref.dfly2_last_final_norm_hidden
    );

    // Next decode token after rollback MUST produce bit-exact identical logits!
    let l_ref = engine
        .forward_tokens(&mut st_ref, &[77], 11, &opts)
        .unwrap()
        .logits
        .unwrap();
    let l_rb = engine
        .forward_tokens(&mut st_rb, &[77], 11, &opts)
        .unwrap()
        .logits
        .unwrap();
    let max_d = l_ref
        .iter()
        .zip(&l_rb)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(max_d, 0.0, "post-rollback logits differed by {max_d}");
}

/// Generates a binary De Bruijn sequence `B(2, n)` containing every `n`-bit tuple as a contiguous
/// window, extended by `extra` wrap-around bits so every window has continuation tokens.
fn de_bruijn_binary(n: usize, extra: usize) -> Vec<u32> {
    fn db(t: usize, p: usize, n: usize, a: &mut [usize], seq: &mut Vec<u32>) {
        if t > n {
            if n.is_multiple_of(p) {
                for &v in &a[1..=p] {
                    seq.push(v as u32);
                }
            }
        } else {
            a[t] = a[t - p];
            db(t + 1, p, n, a, seq);
            for j in (a[t - p] + 1)..2 {
                a[t] = j;
                db(t + 1, t, n, a, seq);
            }
        }
    }
    let mut a = vec![0usize; 2 * n];
    let mut seq = Vec::with_capacity((1usize << n) + n + extra);
    db(1, 1, n, &mut a, &mut seq);
    let wrap = n + extra;
    for i in 0..wrap {
        seq.push(seq[i]);
    }
    seq
}

#[test]
fn prompt_lookup_and_hybrid_modes_fire_hits_and_match_plain_bit_exact() {
    let mut cfg = Dsv41Config::synthetic_small();
    cfg.vocab_size = 4;
    cfg.bos_token_id = 0;
    cfg.eos_token_id = 1;
    cfg.pad_token_id = 0;
    cfg.engram_pad_token_id = 0;
    cfg.image_token_id = 3;
    cfg.dspark_noise_token_id = 2;
    cfg.engram_compressed_vocab_size = 4;
    let mut weights = Dsv41ModelWeights::new_synthetic(&cfg, 9090);
    // Make row 1 = -row 0 and rows 2..4 = 0 in `head` & `markov_head.head` so argmax is always
    // in {0, 1} (max(x, -x) >= 0), matching B(2, 7) on EVERY round!
    if let Some(crate::dsv41::Dsv41LinearWeight::Fp32 {
        ref mut data,
        in_dim,
        ..
    }) = weights.head
    {
        for c in 0..in_dim {
            let v0 = data[c];
            data[in_dim + c] = -v0;
            data[2 * in_dim + c] = 0.0;
            data[3 * in_dim + c] = 0.0;
        }
    }
    if let Some(last_mtp) = weights.mtp.last_mut()
        && let Some(ref mut mh) = last_mtp.markov_head
        && let crate::dsv41::Dsv41LinearWeight::Fp32 {
            ref mut data,
            in_dim,
            ..
        } = mh.head
    {
        for c in 0..in_dim {
            let v0 = data[c];
            data[in_dim + c] = -v0;
            data[2 * in_dim + c] = 0.0;
            data[3 * in_dim + c] = 0.0;
        }
    }
    let weights = Arc::new(weights);
    let engine = Arc::new(Dsv41CpuEngine::new(Arc::clone(&weights)).unwrap());
    let dfly_cfg = Dfly2Config::synthetic_for_target(&cfg, vec![4, 5]);
    let dfly_weights = Dfly2Weights::new_synthetic(&dfly_cfg, 9191);

    // Every 7-gram of {0, 1} (and every 6-gram + T1 in {0, 1}) appears in B(2, 7)!
    let prompt = de_bruijn_binary(7, 10);
    let n_gen = 16usize;

    let mut plain = Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::None).unwrap();
    let plain_toks = plain.generate(&prompt, n_gen).unwrap();
    assert!(plain_toks.iter().all(|&t| t <= 1));

    // 1. Standalone PromptLookup fires hits and matches Plain bit-exact.
    let mut pl = Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::PromptLookup).unwrap();
    let pl_toks = pl.generate(&prompt, n_gen).unwrap();
    assert_eq!(pl_toks, plain_toks, "PromptLookup diverged from Plain!");
    assert!(
        pl.stats().lookup_rounds > 0,
        "expected PromptLookup hits on B(2, 7), got {:?}",
        pl.stats()
    );
    assert!(pl.target_state().max_cache_diff(plain.target_state()) < 1e-6);

    // 2. Hybrid DSparkWithLookup fires T1-gated lookup hits and matches Plain bit-exact.
    let mut dspark_pl =
        Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::DSparkWithLookup).unwrap();
    let dspark_pl_toks = dspark_pl.generate(&prompt, n_gen).unwrap();
    assert_eq!(dspark_pl_toks, plain_toks, "DSparkWithLookup diverged!");
    assert!(
        dspark_pl.stats().lookup_rounds > 0,
        "expected DSparkWithLookup hits on B(2, 7), got {:?}",
        dspark_pl.stats()
    );
    assert!(
        dspark_pl
            .target_state()
            .max_cache_diff(plain.target_state())
            < 1e-6
    );

    // 3. Hybrid DFly2WithLookup fires T1-gated lookup hits and matches Plain bit-exact.
    let dfly_dr = Dfly2Drafter::new(Arc::clone(&weights), dfly_weights).unwrap();
    let mut dfly_pl = Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::DFly2WithLookup)
        .unwrap()
        .with_dfly2(dfly_dr);
    let dfly_pl_toks = dfly_pl.generate(&prompt, n_gen).unwrap();
    assert_eq!(dfly_pl_toks, plain_toks, "DFly2WithLookup diverged!");
    assert!(
        dfly_pl.stats().lookup_rounds > 0,
        "expected DFly2WithLookup hits on B(2, 7), got {:?}",
        dfly_pl.stats()
    );
    assert!(dfly_pl.target_state().max_cache_diff(plain.target_state()) < 1e-6);
}

fn bf16_experts_to_mxfp4(
    data: &[u16],
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
) -> (Vec<u8>, Vec<u8>) {
    let q_cols = in_dim / 2;
    let s_cols = in_dim / 32;
    let n_rows = num_experts * out_dim;
    let mut weight = vec![0u8; n_rows * q_cols];
    let mut scale = vec![0u8; n_rows * s_cols];
    let encode_e2m1 = |v: f32| -> u8 {
        const MAGS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let sign = if v < 0.0 { 8u8 } else { 0u8 };
        let av = v.abs();
        let mut best = 0u8;
        let mut best_d = f32::INFINITY;
        for (i, &m) in MAGS.iter().enumerate() {
            let d = (av - m).abs();
            if d < best_d {
                best_d = d;
                best = i as u8;
            }
        }
        sign | best
    };
    for r in 0..n_rows {
        let src = &data[r * in_dim..(r + 1) * in_dim];
        for b in 0..s_cols {
            let mut amax = 0.0f32;
            for j in 0..32 {
                amax = amax.max(bf16_bits_to_f32(src[b * 32 + j]).abs());
            }
            let target_sc = (amax / 6.0).max(2.0f32.powi(-126));
            let exp_i = target_sc.log2().ceil().clamp(-126.0, 127.0) as i32;
            let sb = u8::try_from(exp_i + 127).expect("exp_i in -126..=127");
            let sc = 2.0f32.powi(exp_i);
            scale[r * s_cols + b] = sb;
            let inv_sc = 1.0 / sc;
            for j in 0..16 {
                let lo = encode_e2m1(bf16_bits_to_f32(src[b * 32 + 2 * j]) * inv_sc);
                let hi = encode_e2m1(bf16_bits_to_f32(src[b * 32 + 2 * j + 1]) * inv_sc);
                weight[r * q_cols + b * 16 + j] = lo | (hi << 4);
            }
        }
    }
    (weight, scale)
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive live CUDA vs CPU parity test across all 5 MoE formats, 2-stage PP, and DSpark/DFly-2/Lookup spec"
)]
fn dsv41_cuda_matches_cpu_parity() {
    use crate::dsv41::{Dsv41CudaEngine, Dsv41CudaSpecSession};

    let assert_cpu_cuda_parity = |label: &str, weights: Arc<Dsv41ModelWeights>, prompt: &[u32]| {
        let cpu = Dsv41CpuEngine::new(Arc::clone(&weights)).expect("cpu engine");
        let cuda = Dsv41CudaEngine::new(weights, 0).expect("cuda engine");

        let mut cpu_st = cpu.new_state().expect("cpu state");
        let mut cuda_st = cuda.new_state().expect("cuda state");
        let opts = Dsv41CaptureOpts::default();

        // Prefill
        let cpu_pre = cpu
            .forward_tokens(&mut cpu_st, prompt, 0, &opts)
            .expect("cpu prefill")
            .logits
            .expect("cpu prefill logits");
        let cuda_pre = cuda
            .forward_tokens_cuda(&mut cuda_st, prompt, 0, &opts)
            .expect("cuda prefill")
            .logits
            .expect("cuda prefill logits");

        let pre_max_diff = cpu_pre
            .iter()
            .zip(&cuda_pre)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let pre_cos = cosine_sim(&cpu_pre, &cuda_pre);
        let pre_cpu_tok = argmax_f32(&cpu_pre);
        let pre_cuda_tok = argmax_f32(&cuda_pre);
        eprintln!(
            "[{label}] prefill: max_abs_diff={pre_max_diff:.5} cos={pre_cos:.6} cpu_tok={pre_cpu_tok} cuda_tok={pre_cuda_tok}"
        );
        assert!(
            pre_max_diff < 5e-2,
            "[{label}] prefill max_abs_diff {pre_max_diff} >= 5e-2"
        );
        assert!(
            pre_cos > 0.999,
            "[{label}] prefill cosine sim {pre_cos} <= 0.999"
        );
        assert_eq!(
            pre_cuda_tok, pre_cpu_tok,
            "[{label}] prefill argmax token mismatch"
        );

        // Multi-step decode (4 steps crossing SWA wrap and r=2 compressor boundaries)
        let mut tok = pre_cpu_tok;
        for step in 0..4usize {
            let pos = prompt.len() + step;
            let cpu_l = cpu
                .forward_tokens(&mut cpu_st, &[tok], pos, &opts)
                .expect("cpu step")
                .logits
                .expect("cpu step logits");
            let cuda_l = cuda
                .forward_tokens_cuda(&mut cuda_st, &[tok], pos, &opts)
                .expect("cuda step")
                .logits
                .expect("cuda step logits");
            let md = cpu_l
                .iter()
                .zip(&cuda_l)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let cs = cosine_sim(&cpu_l, &cuda_l);
            let ct = argmax_f32(&cpu_l);
            let gt = argmax_f32(&cuda_l);
            eprintln!(
                "[{label}] decode step {step} (pos={pos}): max_abs_diff={md:.5} cos={cs:.6} cpu_tok={ct} cuda_tok={gt}"
            );
            assert!(md < 5e-2, "[{label}] step {step} max_abs_diff {md} >= 5e-2");
            assert!(cs > 0.999, "[{label}] step {step} cos {cs} <= 0.999");
            assert_eq!(gt, ct, "[{label}] step {step} argmax mismatch");
            tok = ct;
        }
    };

    let prompt: Vec<u32> = vec![3, 7, 11, 5, 19, 2, 13, 29, 4];

    // 1. BF16 routed experts (full 6-layer synthetic_small with SWA + r=2 + r=1 + Engram + mHC-4).
    //    Use vocab_size=32 so synthetic Gaussian top-1/top-2 logit margins stay above BF16 ULP (~0.002).
    let mut cfg = Dsv41Config::synthetic_small();
    cfg.vocab_size = 32;
    cfg.image_token_id = 31;
    cfg.dspark_noise_token_id = 30;
    cfg.engram_compressed_vocab_size = 32;
    let mut bf16_raw = Dsv41ModelWeights::new_synthetic(&cfg, 7001);
    // Give synthetic router biases clear per-expert separation so BF16 vs FP32 doesn't flip
    // near-0.0005 random Gaussian ties across 6 layers × 8 experts.
    for (li, lw) in bf16_raw.layers.iter_mut().enumerate() {
        let ne = lw.ffn.gate_bias.len();
        for (ei, b) in lw.ffn.gate_bias.iter_mut().enumerate() {
            *b += 0.15 * (((li * 3 + ei) % ne) as f32);
        }
    }
    let bf16_weights = Arc::new(bf16_raw);
    assert_cpu_cuda_parity("bf16", Arc::clone(&bf16_weights), &prompt);

    // 2. NVFP4-PE routed experts
    let mut nvfp4_w = (*bf16_weights).clone();
    for lw in &mut nvfp4_w.layers {
        let to_nvfp4 = |ew: &Dsv41ExpertWeight| -> Dsv41ExpertWeight {
            match ew {
                Dsv41ExpertWeight::Bf16 {
                    data,
                    num_experts,
                    out_dim,
                    in_dim,
                } => {
                    let (weight, weight_scale, weight_scale_2) =
                        bf16_experts_to_nvfp4(data, *num_experts, *out_dim, *in_dim);
                    Dsv41ExpertWeight::Nvfp4 {
                        weight,
                        weight_scale,
                        weight_scale_2,
                        num_experts: *num_experts,
                        out_dim: *out_dim,
                        in_dim: *in_dim,
                    }
                }
                other => other.clone(),
            }
        };
        lw.ffn.experts_w1 = to_nvfp4(&lw.ffn.experts_w1);
        lw.ffn.experts_w3 = to_nvfp4(&lw.ffn.experts_w3);
        lw.ffn.experts_w2 = to_nvfp4(&lw.ffn.experts_w2);
    }
    assert_cpu_cuda_parity("nvfp4_pe", Arc::new(nvfp4_w), &prompt);

    // 3. MXFP4 routed experts
    let mut mxfp4_w = (*bf16_weights).clone();
    for lw in &mut mxfp4_w.layers {
        let to_mxfp4 = |ew: &Dsv41ExpertWeight| -> Dsv41ExpertWeight {
            match ew {
                Dsv41ExpertWeight::Bf16 {
                    data,
                    num_experts,
                    out_dim,
                    in_dim,
                } => {
                    let (weight, scale) =
                        bf16_experts_to_mxfp4(data, *num_experts, *out_dim, *in_dim);
                    Dsv41ExpertWeight::Mxfp4 {
                        weight,
                        scale,
                        num_experts: *num_experts,
                        out_dim: *out_dim,
                        in_dim: *in_dim,
                    }
                }
                other => other.clone(),
            }
        };
        lw.ffn.experts_w1 = to_mxfp4(&lw.ffn.experts_w1);
        lw.ffn.experts_w3 = to_mxfp4(&lw.ffn.experts_w3);
        lw.ffn.experts_w2 = to_mxfp4(&lw.ffn.experts_w2);
    }
    assert_cpu_cuda_parity("mxfp4", Arc::new(mxfp4_w), &prompt);

    // 4. AbsVQ-4D-256 (w1/w3/w2) AND AbsVQ-4D-256 (w1/w3) + AbsVQ-8D-4096 (w2)
    //    (requires hidden_size & moe_intermediate_size divisible by 256 for H_256)
    let mut cfg_vq = cfg.clone();
    cfg_vq.hidden_size = 256;
    cfg_vq.moe_intermediate_size = 256;
    cfg_vq.num_hidden_layers = 2;
    cfg_vq.num_nextn_predict_layers = 0;
    cfg_vq.compress_ratios = vec![0, 1];
    cfg_vq.kv_source_layer_ids = vec![1];
    cfg_vq.index_source_layer_ids = vec![1];
    cfg_vq.candidate_source_layer_id = None;
    cfg_vq.engram_layer_ids = vec![1];
    cfg_vq.n_routed_experts = 4;
    cfg_vq.num_experts_per_tok = 2;
    let mut base_vq = Dsv41ModelWeights::new_synthetic(&cfg_vq, 7002);
    for (li, lw) in base_vq.layers.iter_mut().enumerate() {
        let ne = lw.ffn.gate_bias.len();
        for (ei, b) in lw.ffn.gate_bias.iter_mut().enumerate() {
            *b += 0.25 * (((li + ei) % ne) as f32);
        }
    }

    let mut absvq_3bpw = base_vq.clone();
    let mut absvq_29bpw = base_vq.clone();
    let mut absvq_4096_all = base_vq.clone();
    let mut absvq_24bpw_asym = base_vq.clone();
    let mut absvq_1x_extreme = base_vq.clone();
    let mut absvq_16_pure = base_vq;
    for l in 0..absvq_3bpw.layers.len() {
        let quant_to_4d256 = |ew: &Dsv41ExpertWeight| -> Dsv41ExpertWeight {
            let Dsv41ExpertWeight::Bf16 {
                data,
                num_experts,
                out_dim,
                in_dim,
            } = ew
            else {
                unreachable!()
            };
            let (wq, ws, gs2) = bf16_experts_to_nvfp4(data, *num_experts, *out_dim, *in_dim);
            let (codes, scale_bytes) = quantize_nvfp4_slab_to_absvq4d256(
                &wq,
                &ws,
                &gs2,
                *num_experts * *out_dim,
                *in_dim,
                8,
            );
            let scales: Vec<u16> = scale_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            Dsv41ExpertWeight::AbsVq4d256 {
                codes,
                scales,
                num_experts: *num_experts,
                out_dim: *out_dim,
                in_dim: *in_dim,
                group_shift: 8,
            }
        };
        let quant_to_4096 = |ew: &Dsv41ExpertWeight| -> Dsv41ExpertWeight {
            let Dsv41ExpertWeight::Bf16 {
                data,
                num_experts,
                out_dim,
                in_dim,
            } = ew
            else {
                unreachable!()
            };
            let (wq, ws, gs2) = bf16_experts_to_nvfp4(data, *num_experts, *out_dim, *in_dim);
            let (codes, scale_bytes) = quantize_nvfp4_slab_to_absvq4096(
                &wq,
                &ws,
                &gs2,
                *num_experts * *out_dim,
                *in_dim,
                8,
            );
            let scales: Vec<u16> = scale_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            Dsv41ExpertWeight::AbsVq4096 {
                codes,
                scales,
                num_experts: *num_experts,
                out_dim: *out_dim,
                in_dim: *in_dim,
                group_shift: 8,
            }
        };
        let quant_to_8d256 = |ew: &Dsv41ExpertWeight| -> Dsv41ExpertWeight {
            let Dsv41ExpertWeight::Bf16 {
                data,
                num_experts,
                out_dim,
                in_dim,
            } = ew
            else {
                unreachable!()
            };
            let (wq, ws, gs2) = bf16_experts_to_nvfp4(data, *num_experts, *out_dim, *in_dim);
            let (codes, scale_bytes) = quantize_nvfp4_slab_to_absvq8d256(
                &wq,
                &ws,
                &gs2,
                *num_experts * *out_dim,
                *in_dim,
                8,
            );
            let scales: Vec<u16> = scale_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            Dsv41ExpertWeight::AbsVq8d256 {
                codes,
                scales,
                num_experts: *num_experts,
                out_dim: *out_dim,
                in_dim: *in_dim,
                group_shift: 8,
            }
        };
        let enc_8d16 = |ew: &Dsv41ExpertWeight| -> Dsv41ExpertWeight {
            let Dsv41ExpertWeight::Bf16 {
                data,
                num_experts,
                out_dim,
                in_dim,
            } = ew
            else {
                unreachable!()
            };
            let (wq, ws, gs2) = bf16_experts_to_nvfp4(data, *num_experts, *out_dim, *in_dim);
            let (codes, scale_bytes) = quantize_nvfp4_slab_to_absvq8d16(
                &wq,
                &ws,
                &gs2,
                *num_experts * *out_dim,
                *in_dim,
                8,
            );
            let scales: Vec<u16> = scale_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            Dsv41ExpertWeight::AbsVq8d16 {
                codes,
                scales,
                num_experts: *num_experts,
                out_dim: *out_dim,
                in_dim: *in_dim,
                group_shift: 8,
            }
        };
        let src_w1 = &absvq_3bpw.layers[l].ffn.experts_w1;
        let src_w3 = &absvq_3bpw.layers[l].ffn.experts_w3;
        let src_w2 = &absvq_3bpw.layers[l].ffn.experts_w2;

        let w1_4d = quant_to_4d256(src_w1);
        let w3_4d = quant_to_4d256(src_w3);
        let w2_4d = quant_to_4d256(src_w2);
        let w1_4096 = quant_to_4096(src_w1);
        let w3_4096 = quant_to_4096(src_w3);
        let w2_4096 = quant_to_4096(src_w2);
        let w1_8d256 = quant_to_8d256(src_w1);
        let w3_8d256 = quant_to_8d256(src_w3);
        let w2_8d256 = quant_to_8d256(src_w2);
        let gate_16 = enc_8d16(src_w1);
        let up_16 = enc_8d16(src_w3);
        let down_16 = enc_8d16(src_w2);

        absvq_3bpw.layers[l].ffn.experts_w1 = w1_4d;
        absvq_3bpw.layers[l].ffn.experts_w3 = w3_4d;
        absvq_3bpw.layers[l].ffn.experts_w2 = w2_4d.clone();

        // Real `spark-2x-2.9bpw` recipe: w1/w3 = AbsVQ-8D-4096, w2 = AbsVQ-4D-256!
        absvq_29bpw.layers[l].ffn.experts_w1 = w1_4096.clone();
        absvq_29bpw.layers[l].ffn.experts_w3 = w3_4096.clone();
        absvq_29bpw.layers[l].ffn.experts_w2 = w2_4d.clone();

        // Pure AbsVQ-8D-4096 on w1, w3, AND w2 (exercises both GateUp+CSR and W2+CSR!)
        absvq_4096_all.layers[l].ffn.experts_w1 = w1_4096;
        absvq_4096_all.layers[l].ffn.experts_w3 = w3_4096;
        absvq_4096_all.layers[l].ffn.experts_w2 = w2_4096;

        // Asymmetric `spark-2x-2.4bpw-asym`: w1/w3 = AbsVQ-8D-256, w2 = AbsVQ-4D-256!
        absvq_24bpw_asym.layers[l].ffn.experts_w1 = w1_8d256;
        absvq_24bpw_asym.layers[l].ffn.experts_w3 = w3_8d256;
        absvq_24bpw_asym.layers[l].ffn.experts_w2 = w2_4d;

        // Asymmetric `spark-1x-extreme`: w1/w3 = AbsVQ-8D-16, w2 = AbsVQ-8D-256!
        absvq_1x_extreme.layers[l].ffn.experts_w1 = gate_16.clone();
        absvq_1x_extreme.layers[l].ffn.experts_w3 = up_16.clone();
        absvq_1x_extreme.layers[l].ffn.experts_w2 = w2_8d256;

        // Pure AbsVQ-8D-16 on w1, w3, AND w2 (exercises 8d16 W2 direct + CSR!)
        absvq_16_pure.layers[l].ffn.experts_w1 = gate_16;
        absvq_16_pure.layers[l].ffn.experts_w3 = up_16;
        absvq_16_pure.layers[l].ffn.experts_w2 = down_16;
    }
    let short_prompt = &[3u32, 7, 11, 5, 19];
    // Also convert Engram wkv & attention wo_b to FP8 block-32x32 UE8M0 on `absvq_3bpw`
    // so `laminar_gemm_fp8_b32_ue8m0_bf16` is live-verified end-to-end on CUDA vs CPU!
    let bf16_linear_to_fp8_b32 =
        |w: &crate::dsv41::Dsv41LinearWeight| -> crate::dsv41::Dsv41LinearWeight {
            let crate::dsv41::Dsv41LinearWeight::Bf16 {
                data,
                out_dim,
                in_dim,
            } = w
            else {
                return w.clone();
            };
            let s_rows = out_dim.div_ceil(32);
            let s_cols = in_dim.div_ceil(32);
            let mut weight = vec![0u8; out_dim * in_dim];
            let mut scale = vec![127u8; s_rows * s_cols];
            for rb in 0..s_rows {
                for cb in 0..s_cols {
                    let r0 = rb * 32;
                    let r1 = (r0 + 32).min(*out_dim);
                    let c0 = cb * 32;
                    let c1 = (c0 + 32).min(*in_dim);
                    let mut amax = 0.0f32;
                    for r in r0..r1 {
                        for c in c0..c1 {
                            amax = amax.max(bf16_bits_to_f32(data[r * *in_dim + c]).abs());
                        }
                    }
                    let target_sc = (amax / 240.0).max(2.0f32.powi(-126));
                    let exp_i = target_sc.log2().ceil().clamp(-126.0, 127.0) as i32;
                    let sb = u8::try_from(exp_i + 127).expect("exp_i in range");
                    let sc = 2.0f32.powi(exp_i);
                    scale[rb * s_cols + cb] = sb;
                    let inv_sc = 1.0 / sc;
                    for r in r0..r1 {
                        for c in c0..c1 {
                            let v = bf16_bits_to_f32(data[r * *in_dim + c]) * inv_sc;
                            let sign = if v < 0.0 { 0x80u8 } else { 0u8 };
                            let av = v.abs();
                            let mut best_b = 0u8;
                            let mut best_err = f32::INFINITY;
                            for b in 0u8..0x7Fu8 {
                                let fv = crate::nvfp4_host::fp8_e4m3_to_f32(b);
                                let err = (fv - av).abs();
                                if err < best_err {
                                    best_err = err;
                                    best_b = b;
                                }
                            }
                            weight[r * *in_dim + c] = sign | best_b;
                        }
                    }
                }
            }
            crate::dsv41::Dsv41LinearWeight::Fp8B32Ue8m0 {
                weight,
                scale,
                out_dim: *out_dim,
                in_dim: *in_dim,
            }
        };
    for lw in &mut absvq_3bpw.layers {
        lw.attn.wo_b = bf16_linear_to_fp8_b32(&lw.attn.wo_b);
        if let Some(ref mut eng) = lw.engram {
            eng.wkv = bf16_linear_to_fp8_b32(&eng.wkv);
        }
    }
    assert_cpu_cuda_parity("absvq4d256_fp8b32_3bpw", Arc::new(absvq_3bpw), short_prompt);
    assert_cpu_cuda_parity("absvq4096_2.9bpw", Arc::new(absvq_29bpw), short_prompt);
    assert_cpu_cuda_parity("absvq4096_all", Arc::new(absvq_4096_all), short_prompt);
    let absvq8d_prompt = &[3u32, 7, 11, 5, 19, 2];
    assert_cpu_cuda_parity(
        "absvq8d256_2.4bpw_asym",
        Arc::new(absvq_24bpw_asym),
        absvq8d_prompt,
    );
    assert_cpu_cuda_parity(
        "absvq8d16_extreme",
        Arc::new(absvq_1x_extreme),
        absvq8d_prompt,
    );
    assert_cpu_cuda_parity("absvq8d16_all", Arc::new(absvq_16_pure), absvq8d_prompt);

    // 5. 2-stage Pipeline Parallelism `[0..4] -> [4..6]` on CUDA GPU vs single-stage CPU & CUDA
    let stage0_w = Arc::new(bf16_weights.slice_stage(0, 4).expect("slice 0..4"));
    let stage1_w = Arc::new(bf16_weights.slice_stage(4, 6).expect("slice 4..6"));
    let cuda_s0 = Dsv41CudaEngine::new(stage0_w, 0).expect("cuda stage 0");
    let cuda_s1 = Dsv41CudaEngine::new(stage1_w, 0).expect("cuda stage 1");
    let cpu_full = Dsv41CpuEngine::new(Arc::clone(&bf16_weights)).expect("cpu full");

    let mut st0 = cuda_s0.new_state().expect("st0");
    let mut st1 = cuda_s1.new_state().expect("st1");
    let mut st_cpu = cpu_full.new_state().expect("st_cpu");
    let opts = Dsv41CaptureOpts::default();

    let o0 = cuda_s0
        .forward_stage_cuda(&mut st0, Some(&prompt), None, 0, &opts)
        .expect("stage0 prefill");
    let o1 = cuda_s1
        .forward_stage_cuda(&mut st1, None, Some(&o0.boundary), 0, &opts)
        .expect("stage1 prefill");
    let ref_pre = cpu_full
        .forward_tokens(&mut st_cpu, &prompt, 0, &opts)
        .expect("cpu prefill")
        .logits
        .expect("cpu logits");
    let pp_pre = o1.logits.expect("stage1 logits");
    let pp_md = ref_pre
        .iter()
        .zip(&pp_pre)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let pp_cos = cosine_sim(&ref_pre, &pp_pre);
    eprintln!("[pp_2stage] prefill: max_abs_diff={pp_md:.5} cos={pp_cos:.6}");
    assert!(pp_md < 5e-2, "2-stage PP prefill diff {pp_md} >= 5e-2");
    assert!(pp_cos > 0.999, "2-stage PP prefill cos {pp_cos} <= 0.999");
    assert_eq!(argmax_f32(&pp_pre), argmax_f32(&ref_pre));

    let mut tok = argmax_f32(&ref_pre);
    for step in 0..3usize {
        let pos = prompt.len() + step;
        let s0 = cuda_s0
            .forward_stage_cuda(&mut st0, Some(&[tok]), None, pos, &opts)
            .expect("stage0 step");
        let s1 = cuda_s1
            .forward_stage_cuda(&mut st1, None, Some(&s0.boundary), pos, &opts)
            .expect("stage1 step");
        let rc = cpu_full
            .forward_tokens(&mut st_cpu, &[tok], pos, &opts)
            .expect("cpu step")
            .logits
            .expect("cpu step logits");
        let pl = s1.logits.expect("stage1 step logits");
        let md = rc
            .iter()
            .zip(&pl)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cs = cosine_sim(&rc, &pl);
        assert!(md < 5e-2, "2-stage PP step {step} diff {md} >= 5e-2");
        assert!(cs > 0.999, "2-stage PP step {step} cos {cs} <= 0.999");
        assert_eq!(argmax_f32(&pl), argmax_f32(&rc));
        tok = argmax_f32(&rc);
    }

    // 6. Speculative decoding on CUDA GPU: Plain == DSpark == DFly-2 == PromptLookup == Hybrids == CPU Plain!
    let cuda_full =
        Arc::new(Dsv41CudaEngine::new(Arc::clone(&bf16_weights), 0).expect("cuda full"));
    let cpu_arc = Arc::new(cpu_full);
    let dfly_cfg = Dfly2Config::synthetic_for_target(&cfg, vec![4, 5]);
    let dfly_weights = Dfly2Weights::new_synthetic(&dfly_cfg, 7003);

    let n_cpu_gpu = 6usize;
    let n_gen = 12usize;
    let mut cpu_plain = Dsv41SpecSession::new(cpu_arc, Dsv41SpecMode::None).unwrap();
    let cpu_tokens = cpu_plain.generate(&prompt, n_cpu_gpu).unwrap();

    let mut gpu_plain =
        Dsv41CudaSpecSession::new(Arc::clone(&cuda_full), Dsv41SpecMode::None).unwrap();
    let gpu_plain_tokens = gpu_plain.generate(&prompt, n_gen).unwrap();
    assert_eq!(
        &gpu_plain_tokens[..n_cpu_gpu],
        cpu_tokens.as_slice(),
        "GPU plain decode tokens diverged from CPU plain"
    );

    let mut gpu_dspark =
        Dsv41CudaSpecSession::new(Arc::clone(&cuda_full), Dsv41SpecMode::DSpark).unwrap();
    let gpu_dspark_tokens = gpu_dspark.generate(&prompt, n_gen).unwrap();
    assert_eq!(
        gpu_dspark_tokens, gpu_plain_tokens,
        "GPU DSpark greedy decode diverged from GPU plain"
    );
    assert!(gpu_dspark.stats().drafted > 0);

    let dfly_dr1 = Dfly2Drafter::new(Arc::clone(&bf16_weights), dfly_weights.clone()).unwrap();
    let mut gpu_dfly = Dsv41CudaSpecSession::new(Arc::clone(&cuda_full), Dsv41SpecMode::DFly2)
        .unwrap()
        .with_dfly2(dfly_dr1);
    let gpu_dfly_tokens = gpu_dfly.generate(&prompt, n_gen).unwrap();
    assert_eq!(
        gpu_dfly_tokens, gpu_plain_tokens,
        "GPU DFly-2 greedy decode diverged from GPU plain"
    );
    assert!(gpu_dfly.stats().drafted > 0);

    let mut gpu_dspark_pl =
        Dsv41CudaSpecSession::new(Arc::clone(&cuda_full), Dsv41SpecMode::DSparkWithLookup).unwrap();
    let gpu_dspark_pl_tokens = gpu_dspark_pl.generate(&prompt, n_gen).unwrap();
    assert_eq!(
        gpu_dspark_pl_tokens, gpu_plain_tokens,
        "GPU DSparkWithLookup greedy decode diverged from GPU plain"
    );

    let dfly_dr2 = Dfly2Drafter::new(Arc::clone(&bf16_weights), dfly_weights.clone()).unwrap();
    let mut gpu_dfly_pl =
        Dsv41CudaSpecSession::new(Arc::clone(&cuda_full), Dsv41SpecMode::DFly2WithLookup)
            .unwrap()
            .with_dfly2(dfly_dr2);
    let gpu_dfly_pl_tokens = gpu_dfly_pl.generate(&prompt, n_gen).unwrap();
    assert_eq!(
        gpu_dfly_pl_tokens, gpu_plain_tokens,
        "GPU DFly2WithLookup greedy decode diverged from GPU plain"
    );

    // 7. Direct GPU vs CPU drafter parity for `Dsv41CudaDSpark` (including confidence head) and
    //    `Dsv41CudaDfly2` (BF16 AND MXFP4 experts, zero target KV download, gated attentive
    //    correction), plus stochastic temperature > 0.0 GPU spec smoke verification.
    {
        use crate::dsv41::{DSparkDrafter, Dsv41CudaDSpark, Dsv41CudaDfly2};

        let mut dspark_bf16_w = (*bf16_weights).clone();
        // Give MTP routers clean per-expert separation so BF16 vs FP32 doesn't flip random ties.
        for (mi, mtp) in dspark_bf16_w.mtp.iter_mut().enumerate() {
            let ne = mtp.ffn.gate_bias.len();
            for (ei, b) in mtp.ffn.gate_bias.iter_mut().enumerate() {
                *b += 0.2 * (((mi * 2 + ei) % ne) as f32);
            }
        }
        let dspark_w_arc = Arc::new(dspark_bf16_w);
        let cpu_eng = Dsv41CpuEngine::new(Arc::clone(&dspark_w_arc)).unwrap();
        let gpu_eng = Dsv41CudaEngine::new(Arc::clone(&dspark_w_arc), 0).unwrap();
        let mut cpu_st = cpu_eng.new_state().unwrap();
        let mut gpu_st = gpu_eng.new_state().unwrap();

        let cap_opts = Dsv41CaptureOpts {
            full_logits: false,
            capture_dspark_hidden: true,
            dflash_tap_layers: Vec::new(),
            capture_dfly2_target_layers: dfly_cfg.target_index_layers.clone(),
            record_rollback_snapshot: false,
        };
        let cpu_pre = cpu_eng
            .forward_tokens(&mut cpu_st, &prompt, 0, &cap_opts)
            .unwrap();
        let gpu_pre = gpu_eng
            .forward_tokens_cuda(&mut gpu_st, &prompt, 0, &cap_opts)
            .unwrap();
        let anchor_tok = argmax_f32(cpu_pre.logits.as_ref().unwrap());
        assert_eq!(argmax_f32(gpu_pre.logits.as_ref().unwrap()), anchor_tok);

        // 7a. Direct DSpark GPU vs CPU parity (tokens + confidence head).
        let cpu_dspark = DSparkDrafter::new(Arc::clone(&dspark_w_arc)).unwrap();
        let mut cpu_dsp_st = cpu_dspark.new_state();
        let mh = cpu_pre.dspark_main_hidden.as_ref().unwrap();
        cpu_dspark
            .seed_prefill(&mut cpu_dsp_st, mh, prompt.len())
            .unwrap();
        let row_dim = cfg.dspark_target_layer_ids.len() * cfg.hidden_size;
        let last_mh = &mh[(prompt.len() - 1) * row_dim..];
        let mut cpu_seed = 11u64;
        let cpu_dsp_out = cpu_dspark
            .draft_block(
                &mut cpu_dsp_st,
                anchor_tok,
                last_mh,
                prompt.len() - 1,
                0.0,
                None,
                &mut cpu_seed,
            )
            .unwrap();

        let mut gpu_dspark = Dsv41CudaDSpark::new(&gpu_eng).unwrap();
        gpu_dspark
            .seed_prefill_gpu(&gpu_eng, gpu_st.dspark_taps_gpu(), prompt.len())
            .unwrap();
        // Copy last prefill tap row into `last_dspark_tap_gpu` (just as `Dsv41CudaSpecSession` does).
        let last_tap_gpu = gpu_eng
            .gpu()
            .stream()
            .clone_htod(
                &last_mh
                    .iter()
                    .map(|&v| half::bf16::from_f32(v).to_bits())
                    .collect::<Vec<u16>>(),
            )
            .unwrap();
        let _ = gpu_st.last_dspark_tap_gpu();
        let mut gpu_seed = 11u64;
        let gpu_dsp_out = gpu_dspark
            .draft_block_gpu(
                &gpu_eng,
                anchor_tok,
                &last_tap_gpu,
                prompt.len() - 1,
                0.0,
                None,
                &mut gpu_seed,
            )
            .unwrap();
        let conf_diff = cpu_dsp_out
            .confidence
            .iter()
            .zip(&gpu_dsp_out.confidence)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[dspark_gpu_parity] cpu_toks={:?} gpu_toks={:?} conf_max_diff={conf_diff:.5}",
            cpu_dsp_out.tokens, gpu_dsp_out.tokens
        );
        assert_eq!(
            gpu_dsp_out.tokens, cpu_dsp_out.tokens,
            "GPU DSpark drafted tokens diverged from CPU DSpark"
        );
        assert!(
            conf_diff < 5e-2,
            "GPU DSpark confidence diverged from CPU ({conf_diff} >= 5e-2)"
        );
        // Verify slot-0 full-vocab post-Markov logits cosine & max_abs_diff directly.
        let mut r_tmp = 99u64;
        let gpu_dsp_s0 = gpu_dspark
            .draft_block_gpu(
                &gpu_eng,
                anchor_tok,
                &last_tap_gpu,
                prompt.len() - 1,
                1.0,
                None,
                &mut r_tmp,
            )
            .unwrap();
        let dsp_l_md = cpu_dsp_out.logits[0]
            .iter()
            .zip(&gpu_dsp_s0.logits[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let dsp_l_cos = cosine_sim(&cpu_dsp_out.logits[0], &gpu_dsp_s0.logits[0]);
        eprintln!(
            "[dspark_gpu_parity] slot0 logits: max_abs_diff={dsp_l_md:.5} cos={dsp_l_cos:.6}"
        );
        assert!(dsp_l_md < 5e-2 && dsp_l_cos > 0.999);

        // 7b. Direct DFly-2 GPU vs CPU parity (BF16 AND MXFP4 experts on BF16 target!).
        let mut dfly_sep_w = dfly_weights;
        for (li, lw) in dfly_sep_w.layers.iter_mut().enumerate() {
            let ne = lw.ffn.gate_bias.len();
            for (ei, b) in lw.ffn.gate_bias.iter_mut().enumerate() {
                *b += 0.2 * (((li * 2 + ei) % ne) as f32);
            }
        }
        let target_st_cpu = cpu_eng
            .build_dfly2_target_state(
                &cpu_st,
                &dfly_cfg.target_kv_layers,
                &dfly_cfg.target_index_layers,
            )
            .unwrap();
        let cpu_dfly = Dfly2Drafter::new(Arc::clone(&dspark_w_arc), dfly_sep_w.clone()).unwrap();
        let cpu_dfly_out = cpu_dfly
            .draft_block(
                anchor_tok,
                &target_st_cpu.last_final_norm_hidden,
                &target_st_cpu.layer_contexts,
                prompt.len(),
                0.0,
                &mut cpu_seed,
            )
            .unwrap();

        let mut gpu_dfly_dr = Dsv41CudaDfly2::new(&gpu_eng, &dfly_sep_w).unwrap();
        let gpu_dfly_out = gpu_dfly_dr
            .draft_block_gpu(
                &gpu_eng,
                &gpu_st,
                anchor_tok,
                prompt.len(),
                0.0,
                &mut gpu_seed,
            )
            .unwrap();
        let gpu_dfly_s0 = gpu_dfly_dr
            .draft_block_gpu(&gpu_eng, &gpu_st, anchor_tok, prompt.len(), 1.0, &mut r_tmp)
            .unwrap();
        let dfly_l_md = cpu_dfly_out.logits[0]
            .iter()
            .zip(&gpu_dfly_s0.logits[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let dfly_l_cos = cosine_sim(&cpu_dfly_out.logits[0], &gpu_dfly_s0.logits[0]);
        eprintln!(
            "[dfly2_bf16_gpu_parity] cpu_toks={:?} gpu_toks={:?} slot0_md={dfly_l_md:.5} slot0_cos={dfly_l_cos:.6}",
            cpu_dfly_out.tokens, gpu_dfly_out.tokens
        );
        assert_eq!(
            gpu_dfly_out.tokens, cpu_dfly_out.tokens,
            "GPU DFly-2 (BF16) drafted tokens diverged from CPU DFly-2"
        );
        assert!(
            dfly_l_md < 5e-2 && dfly_l_cos > 0.999,
            "GPU DFly-2 (BF16) slot0 logits diverged (md={dfly_l_md}, cos={dfly_l_cos})"
        );

        // Convert DFly-2 routed experts to MXFP4 (while target stays BF16 -> exercises cross-format
        // kernel compilation AND MXFP4 drafter MoE parity!).
        let mut dfly_mxfp4_w = dfly_sep_w;
        for lw in &mut dfly_mxfp4_w.layers {
            let to_mxfp4 = |ew: &Dsv41ExpertWeight| -> Dsv41ExpertWeight {
                match ew {
                    Dsv41ExpertWeight::Bf16 {
                        data,
                        num_experts,
                        out_dim,
                        in_dim,
                    } => {
                        let (weight, scale) =
                            bf16_experts_to_mxfp4(data, *num_experts, *out_dim, *in_dim);
                        Dsv41ExpertWeight::Mxfp4 {
                            weight,
                            scale,
                            num_experts: *num_experts,
                            out_dim: *out_dim,
                            in_dim: *in_dim,
                        }
                    }
                    other => other.clone(),
                }
            };
            lw.ffn.experts_w1 = to_mxfp4(&lw.ffn.experts_w1);
            lw.ffn.experts_w3 = to_mxfp4(&lw.ffn.experts_w3);
            lw.ffn.experts_w2 = to_mxfp4(&lw.ffn.experts_w2);
        }
        let cpu_dfly_mx =
            Dfly2Drafter::new(Arc::clone(&dspark_w_arc), dfly_mxfp4_w.clone()).unwrap();
        let cpu_dfly_mx_out = cpu_dfly_mx
            .draft_block(
                anchor_tok,
                &target_st_cpu.last_final_norm_hidden,
                &target_st_cpu.layer_contexts,
                prompt.len(),
                0.0,
                &mut cpu_seed,
            )
            .unwrap();
        let mut gpu_dfly_mx = Dsv41CudaDfly2::new(&gpu_eng, &dfly_mxfp4_w).unwrap();
        let gpu_dfly_mx_out = gpu_dfly_mx
            .draft_block_gpu(
                &gpu_eng,
                &gpu_st,
                anchor_tok,
                prompt.len(),
                0.0,
                &mut gpu_seed,
            )
            .unwrap();
        let gpu_dfly_mx_s0 = gpu_dfly_mx
            .draft_block_gpu(&gpu_eng, &gpu_st, anchor_tok, prompt.len(), 1.0, &mut r_tmp)
            .unwrap();
        let dfly_mx_md = cpu_dfly_mx_out.logits[0]
            .iter()
            .zip(&gpu_dfly_mx_s0.logits[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let dfly_mx_cos = cosine_sim(&cpu_dfly_mx_out.logits[0], &gpu_dfly_mx_s0.logits[0]);
        eprintln!(
            "[dfly2_mxfp4_gpu_parity] cpu_toks={:?} gpu_toks={:?} slot0_md={dfly_mx_md:.5} slot0_cos={dfly_mx_cos:.6}",
            cpu_dfly_mx_out.tokens, gpu_dfly_mx_out.tokens
        );
        assert_eq!(
            gpu_dfly_mx_out.tokens, cpu_dfly_mx_out.tokens,
            "GPU DFly-2 (MXFP4) drafted tokens diverged from CPU DFly-2"
        );
        assert!(
            dfly_mx_md < 5e-2 && dfly_mx_cos > 0.999,
            "GPU DFly-2 (MXFP4) slot0 logits diverged (md={dfly_mx_md}, cos={dfly_mx_cos})"
        );

        // 7c. Stochastic (temperature > 0.0) GPU DSpark & DFly-2 smoke test.
        let stoch_sampling = siphon::SamplingParams {
            temperature: 0.7,
            top_k: 16,
            top_p: 0.9,
            ..siphon::SamplingParams::default()
        };
        let gpu_arc = Arc::new(gpu_eng);
        let mut stoch_dsp = Dsv41CudaSpecSession::new(Arc::clone(&gpu_arc), Dsv41SpecMode::DSpark)
            .unwrap()
            .with_sampling(stoch_sampling, 12345);
        let s1 = stoch_dsp.generate(&prompt, 8).unwrap();
        assert_eq!(s1.len(), 8);

        let mut stoch_dfly = Dsv41CudaSpecSession::new(gpu_arc, Dsv41SpecMode::DFly2)
            .unwrap()
            .with_cuda_dfly2(&dfly_mxfp4_w)
            .unwrap()
            .with_sampling(stoch_sampling, 12345);
        let s2 = stoch_dfly.generate(&prompt, 8).unwrap();
        assert_eq!(s2.len(), 8);

        // 8. Model-native packed NVFP4 compressed KV (`kv_nvfp4 = true`) + DFly-2 reading
        //    packed NVFP4 target KV (`laminar_quant_pack_nvfp4_b16_bf16` +
        //    `laminar_sparse_kv_attn_sink_nvfp4`)!
        let kv_nvfp4_eng = Arc::new(
            Dsv41CudaEngine::new_with_options(
                Arc::clone(&dspark_w_arc),
                0,
                crate::dsv41::Dsv41CudaOptions {
                    kv_nvfp4: true,
                    int8_lm_head: false,
                    host_embed: true,
                    ..crate::dsv41::Dsv41CudaOptions::for_config(&cfg)
                },
            )
            .unwrap(),
        );
        let mut cpu_st_kv = cpu_eng.new_state().unwrap();
        let mut gpu_st_kv = kv_nvfp4_eng.new_state().unwrap();
        let cpu_pre_kv = cpu_eng
            .forward_tokens(&mut cpu_st_kv, &prompt, 0, &opts)
            .unwrap()
            .logits
            .unwrap();
        let gpu_pre_kv = kv_nvfp4_eng
            .forward_tokens_cuda(&mut gpu_st_kv, &prompt, 0, &opts)
            .unwrap()
            .logits
            .unwrap();
        let kv_pre_cos = cosine_sim(&cpu_pre_kv, &gpu_pre_kv);
        eprintln!("[kv_nvfp4] prefill cos={kv_pre_cos:.6}");
        assert!(
            kv_pre_cos > 0.99,
            "[kv_nvfp4] prefill cos {kv_pre_cos} <= 0.99"
        );
        let mut tok_kv = argmax_f32(&gpu_pre_kv);
        for step in 0..4usize {
            let pos = prompt.len() + step;
            let cl = cpu_eng
                .forward_tokens(&mut cpu_st_kv, &[tok_kv], pos, &opts)
                .unwrap()
                .logits
                .unwrap();
            let gl = kv_nvfp4_eng
                .forward_tokens_cuda(&mut gpu_st_kv, &[tok_kv], pos, &opts)
                .unwrap()
                .logits
                .unwrap();
            let cs = cosine_sim(&cl, &gl);
            assert!(cs > 0.99, "[kv_nvfp4] step {step} cos {cs} <= 0.99");
            tok_kv = argmax_f32(&gl);
        }
        // Speculative Plain == DSpark == DFly-2 under packed NVFP4 compressed KV!
        let mut kv_plain =
            Dsv41CudaSpecSession::new(Arc::clone(&kv_nvfp4_eng), Dsv41SpecMode::None).unwrap();
        let kv_plain_toks = kv_plain.generate(&prompt, 10).unwrap();
        let mut kv_dspark =
            Dsv41CudaSpecSession::new(Arc::clone(&kv_nvfp4_eng), Dsv41SpecMode::DSpark).unwrap();
        assert_eq!(kv_dspark.generate(&prompt, 10).unwrap(), kv_plain_toks);
        let mut kv_dfly = Dsv41CudaSpecSession::new(kv_nvfp4_eng, Dsv41SpecMode::DFly2)
            .unwrap()
            .with_cuda_dfly2(&dfly_mxfp4_w)
            .unwrap();
        assert_eq!(kv_dfly.generate(&prompt, 10).unwrap(), kv_plain_toks);
        eprintln!("[kv_nvfp4] Plain == DSpark == DFly-2 greedy tokens exact match!");

        // 9. Fast Row-Wise INT8 `lm_head` (`int8_lm_head = true`, `laminar_gemv_int8_rowwise_f32`)
        //    across Backbone, DSpark, and DFly-2!
        let int8_head_eng = Arc::new(
            Dsv41CudaEngine::new_with_options(
                Arc::clone(&dspark_w_arc),
                0,
                crate::dsv41::Dsv41CudaOptions {
                    kv_nvfp4: false,
                    int8_lm_head: true,
                    host_embed: true,
                    ..crate::dsv41::Dsv41CudaOptions::for_config(&cfg)
                },
            )
            .unwrap(),
        );
        let mut cpu_st_i8 = cpu_eng.new_state().unwrap();
        let mut gpu_st_i8 = int8_head_eng.new_state().unwrap();
        let cpu_pre_i8 = cpu_eng
            .forward_tokens(&mut cpu_st_i8, &prompt, 0, &opts)
            .unwrap()
            .logits
            .unwrap();
        let gpu_pre_i8 = int8_head_eng
            .forward_tokens_cuda(&mut gpu_st_i8, &prompt, 0, &opts)
            .unwrap()
            .logits
            .unwrap();
        let i8_md = cpu_pre_i8
            .iter()
            .zip(&gpu_pre_i8)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let i8_cos = cosine_sim(&cpu_pre_i8, &gpu_pre_i8);
        eprintln!("[int8_lm_head] prefill max_abs_diff={i8_md:.5} cos={i8_cos:.6}");
        assert!(i8_md < 5e-2 && i8_cos > 0.999);
        assert_eq!(argmax_f32(&gpu_pre_i8), argmax_f32(&cpu_pre_i8));
        let mut i8_plain =
            Dsv41CudaSpecSession::new(Arc::clone(&int8_head_eng), Dsv41SpecMode::None).unwrap();
        let i8_plain_toks = i8_plain.generate(&prompt, 10).unwrap();
        let mut i8_dspark =
            Dsv41CudaSpecSession::new(Arc::clone(&int8_head_eng), Dsv41SpecMode::DSpark).unwrap();
        assert_eq!(i8_dspark.generate(&prompt, 10).unwrap(), i8_plain_toks);
        let mut i8_dfly = Dsv41CudaSpecSession::new(int8_head_eng, Dsv41SpecMode::DFly2)
            .unwrap()
            .with_cuda_dfly2(&dfly_mxfp4_w)
            .unwrap();
        assert_eq!(i8_dfly.generate(&prompt, 10).unwrap(), i8_plain_toks);
        eprintln!("[int8_lm_head] Plain == DSpark == DFly-2 greedy tokens exact match!");
    }

    eprintln!(
        "[dsv41_cuda_matches_cpu_parity] ALL PASSED (BF16, NVFP4-PE+CSR, MXFP4+CSR, AbsVQ-4D-256+CSR, AbsVQ-8D-4096+CSR+HoistedFWHT, GPU TopK, NVFP4 Packed KV, INT8 lm_head, 2-stage PP, GPU DSpark, GPU DFly-2 BF16+MXFP4, Hybrids, Stochastic)!"
    );
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "writes a full packed synthetic DeepSeek-V4.1 + DFly-2 directory and asserts bit-exact streaming CUDA loader parity vs load_dir + new"
)]
fn dsv41_cuda_streaming_loader_matches_load_dir() {
    use std::{collections::BTreeMap, fs, io::Write as _};

    use crate::{
        absvq::MoeMatrixFormat,
        dsv41::{
            Dsv41CudaEngine, Dsv41CudaOptions, Dsv41CudaSpecSession,
            quant_manifest::{
                DSV41_MANIFEST_FILENAME, DSV41_MANIFEST_FORMAT, Dsv41LayerQuantSpec,
                Dsv41QuantManifest,
            },
        },
    };

    fn write_safetensors_file(
        path: &std::path::Path,
        tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
    ) {
        let mut hdr = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, data) in tensors {
            let end = offset + data.len();
            hdr.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        let mut f = fs::File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(&hdr_bytes).unwrap();
        for (_, _, _, data) in tensors {
            f.write_all(data).unwrap();
        }
        f.flush().unwrap();
    }

    let encode_f32 = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let encode_bf16 = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let push_linear = |ts: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                       prefix: &str,
                       w: &crate::dsv41::Dsv41LinearWeight| match w {
        crate::dsv41::Dsv41LinearWeight::Bf16 {
            data,
            out_dim,
            in_dim,
        } => {
            ts.push((
                format!("{prefix}.weight"),
                "BF16",
                vec![*out_dim, *in_dim],
                encode_bf16(data),
            ));
        }
        crate::dsv41::Dsv41LinearWeight::Fp32 {
            data,
            out_dim,
            in_dim,
        } => {
            ts.push((
                format!("{prefix}.weight"),
                "F32",
                vec![*out_dim, *in_dim],
                encode_f32(data),
            ));
        }
        crate::dsv41::Dsv41LinearWeight::Fp8B32Ue8m0 {
            weight,
            scale,
            out_dim,
            in_dim,
        } => {
            ts.push((
                format!("{prefix}.weight"),
                "F8_E4M3",
                vec![*out_dim, *in_dim],
                weight.clone(),
            ));
            ts.push((
                format!("{prefix}.scale"),
                "F8_E8M0",
                vec![out_dim.div_ceil(32), in_dim.div_ceil(32)],
                scale.clone(),
            ));
        }
        crate::dsv41::Dsv41LinearWeight::Nvfp4 {
            weight,
            scale,
            gs2,
            out_dim,
            in_dim,
        } => {
            ts.push((
                format!("{prefix}.weight"),
                "U8",
                vec![*out_dim, *in_dim / 2],
                weight.clone(),
            ));
            ts.push((
                format!("{prefix}.weight_scale"),
                "F8_E4M3",
                vec![*out_dim, *in_dim / 16],
                scale.clone(),
            ));
            ts.push((
                format!("{prefix}.weight_scale_2"),
                "F32",
                vec![1],
                gs2.to_le_bytes().to_vec(),
            ));
        }
    };
    let push_hc = |ts: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                   prefix: &str,
                   hc: &crate::dsv41::weights::Dsv41HcWeights| {
        ts.push((
            format!("{prefix}_fn"),
            "F32",
            vec![hc.fn_w.len()],
            encode_f32(&hc.fn_w),
        ));
        ts.push((
            format!("{prefix}_base"),
            "F32",
            vec![hc.base.len()],
            encode_f32(&hc.base),
        ));
        ts.push((
            format!("{prefix}_scale"),
            "F32",
            vec![3],
            encode_f32(&hc.scale),
        ));
    };
    let push_attn_core = |ts: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                          prefix: &str,
                          a: &crate::dsv41::Dsv41AttentionWeights| {
        ts.push((
            format!("{prefix}.attn_sink"),
            "F32",
            vec![a.attn_sink.len()],
            encode_f32(&a.attn_sink),
        ));
        push_linear(ts, &format!("{prefix}.wq_a"), &a.wq_a);
        ts.push((
            format!("{prefix}.q_norm.weight"),
            "F32",
            vec![a.q_norm.len()],
            encode_f32(&a.q_norm),
        ));
        push_linear(ts, &format!("{prefix}.wq_b"), &a.wq_b);
        push_linear(ts, &format!("{prefix}.wkv"), &a.wkv);
        ts.push((
            format!("{prefix}.kv_norm.weight"),
            "F32",
            vec![a.kv_norm.len()],
            encode_f32(&a.kv_norm),
        ));
        push_linear(ts, &format!("{prefix}.wo_a"), &a.wo_a);
        push_linear(ts, &format!("{prefix}.wo_b"), &a.wo_b);
    };

    // Build a 2-layer + 1-MTP synthetic model (hidden=256, inter=256) with packed AbsVQ-4096
    // w1/w3 + AbsVQ-4D-256 w2 on layer 0, AbsVQ-4D-256 w1/w3 + NVFP4 w2 on layer 1, and MXFP4
    // experts on mtp.0 & DFly-2!
    let mut cfg = Dsv41Config::synthetic_small();
    cfg.vocab_size = 32;
    cfg.image_token_id = 31;
    cfg.dspark_noise_token_id = 30;
    cfg.hidden_size = 256;
    cfg.moe_intermediate_size = 256;
    cfg.num_hidden_layers = 2;
    cfg.num_nextn_predict_layers = 1;
    cfg.dspark_target_layer_ids = vec![0, 1];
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
    let w = Dsv41ModelWeights::new_synthetic(&cfg, 8181);

    let model_dir = tempfile::tempdir().unwrap();
    let mut cfg_val = serde_json::to_value(&cfg).unwrap();
    if let Some(obj) = cfg_val.as_object_mut() {
        obj.insert(
            "model_type".to_owned(),
            serde_json::Value::String("deepseek_v41".to_owned()),
        );
    }
    fs::write(
        model_dir.path().join("config.json"),
        serde_json::to_string_pretty(&cfg_val).unwrap(),
    )
    .unwrap();

    let mut ts: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    push_linear(&mut ts, "embed", w.embed.as_ref().unwrap());
    ts.push((
        "norm.weight".to_owned(),
        "F32",
        vec![cfg.hidden_size],
        encode_f32(w.norm.as_ref().unwrap()),
    ));
    push_linear(&mut ts, "head", w.head.as_ref().unwrap());

    let mut manifest_layers = BTreeMap::new();
    for (l, lw) in w.layers.iter().enumerate() {
        let p = format!("layers.{l}");
        ts.push((
            format!("{p}.attn_norm.weight"),
            "F32",
            vec![cfg.hidden_size],
            encode_f32(&lw.attn_norm),
        ));
        ts.push((
            format!("{p}.ffn_norm.weight"),
            "F32",
            vec![cfg.hidden_size],
            encode_f32(&lw.ffn_norm),
        ));
        push_attn_core(&mut ts, &format!("{p}.attn"), &lw.attn);
        if let Some(ref comp) = lw.attn.compressor {
            ts.push((
                format!("{p}.attn.compressor.norm.weight"),
                "F32",
                vec![comp.norm.len()],
                encode_f32(&comp.norm),
            ));
            push_linear(&mut ts, &format!("{p}.attn.compressor.wkv"), &comp.wkv);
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
                    encode_f32(kn),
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
            encode_f32(&lw.ffn.gate_bias),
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

        let (f1, f3, f2) = if l == 0 {
            (
                MoeMatrixFormat::AbsVq4096,
                MoeMatrixFormat::AbsVq4096,
                MoeMatrixFormat::AbsVq4d256,
            )
        } else {
            (
                MoeMatrixFormat::AbsVq4d256,
                MoeMatrixFormat::AbsVq4d256,
                MoeMatrixFormat::Nvfp4,
            )
        };
        for (proj, ew, fmt) in [
            ("w1", &lw.ffn.experts_w1, f1),
            ("w3", &lw.ffn.experts_w3, f3),
            ("w2", &lw.ffn.experts_w2, f2),
        ] {
            let Dsv41ExpertWeight::Bf16 {
                data,
                num_experts,
                out_dim,
                in_dim,
            } = ew
            else {
                unreachable!()
            };
            let (wq, ws, gs2) = bf16_experts_to_nvfp4(data, *num_experts, *out_dim, *in_dim);
            match fmt {
                MoeMatrixFormat::AbsVq4d256 => {
                    let (q, s) = quantize_nvfp4_slab_to_absvq4d256(
                        &wq,
                        &ws,
                        &gs2,
                        *num_experts * *out_dim,
                        *in_dim,
                        8,
                    );
                    ts.push((
                        format!("{p}.ffn.experts.{proj}.weight"),
                        "U8",
                        vec![*num_experts, *out_dim, (*in_dim / 256) * 96],
                        q,
                    ));
                    ts.push((
                        format!("{p}.ffn.experts.{proj}.scale"),
                        "F16",
                        vec![*num_experts, *out_dim, *in_dim >> 8],
                        s,
                    ));
                }
                MoeMatrixFormat::AbsVq4096 => {
                    let (q, s) = quantize_nvfp4_slab_to_absvq4096(
                        &wq,
                        &ws,
                        &gs2,
                        *num_experts * *out_dim,
                        *in_dim,
                        8,
                    );
                    ts.push((
                        format!("{p}.ffn.experts.{proj}.weight"),
                        "U8",
                        vec![*num_experts, *out_dim, (*in_dim / 256) * 80],
                        q,
                    ));
                    ts.push((
                        format!("{p}.ffn.experts.{proj}.scale"),
                        "F16",
                        vec![*num_experts, *out_dim, *in_dim >> 8],
                        s,
                    ));
                }
                MoeMatrixFormat::Nvfp4 => {
                    ts.push((
                        format!("{p}.ffn.experts.{proj}.weight"),
                        "U8",
                        vec![*num_experts, *out_dim, *in_dim / 2],
                        wq,
                    ));
                    ts.push((
                        format!("{p}.ffn.experts.{proj}.weight_scale"),
                        "F8_E4M3",
                        vec![*num_experts, *out_dim, *in_dim / 16],
                        ws,
                    ));
                    ts.push((
                        format!("{p}.ffn.experts.{proj}.weight_scale_2"),
                        "F32",
                        vec![*num_experts],
                        encode_f32(&gs2),
                    ));
                }
                _ => unreachable!(),
            }
        }
        manifest_layers.insert(
            l,
            Dsv41LayerQuantSpec {
                w1: f1,
                w3: f3,
                w2: f2,
                group_shift: 8,
                t16_codebook: None,
            },
        );
    }

    // Serialize mtp.0 with MXFP4 experts (exercises streaming DSpark MTP upload too!).
    let mtp0 = &w.mtp[0];
    push_linear(&mut ts, "mtp.0.main_proj", mtp0.main_proj.as_ref().unwrap());
    ts.push((
        "mtp.0.main_norm.weight".to_owned(),
        "F32",
        vec![cfg.hidden_size],
        encode_f32(mtp0.main_norm.as_ref().unwrap()),
    ));
    ts.push((
        "mtp.0.attn_norm.weight".to_owned(),
        "F32",
        vec![cfg.hidden_size],
        encode_f32(&mtp0.attn_norm),
    ));
    ts.push((
        "mtp.0.ffn_norm.weight".to_owned(),
        "F32",
        vec![cfg.hidden_size],
        encode_f32(&mtp0.ffn_norm),
    ));
    push_attn_core(&mut ts, "mtp.0.attn", &mtp0.attn);
    push_hc(&mut ts, "mtp.0.hc_attn", &mtp0.hc_attn);
    push_hc(&mut ts, "mtp.0.hc_ffn", &mtp0.hc_ffn);
    push_linear(&mut ts, "mtp.0.ffn.gate", &mtp0.ffn.gate_weight);
    ts.push((
        "mtp.0.ffn.gate.bias".to_owned(),
        "F32",
        vec![mtp0.ffn.gate_bias.len()],
        encode_f32(&mtp0.ffn.gate_bias),
    ));
    push_linear(&mut ts, "mtp.0.ffn.shared_experts.w1", &mtp0.ffn.shared_w1);
    push_linear(&mut ts, "mtp.0.ffn.shared_experts.w2", &mtp0.ffn.shared_w2);
    push_linear(&mut ts, "mtp.0.ffn.shared_experts.w3", &mtp0.ffn.shared_w3);
    for (proj, ew) in [
        ("w1", &mtp0.ffn.experts_w1),
        ("w3", &mtp0.ffn.experts_w3),
        ("w2", &mtp0.ffn.experts_w2),
    ] {
        let Dsv41ExpertWeight::Bf16 {
            data,
            num_experts,
            out_dim,
            in_dim,
        } = ew
        else {
            unreachable!()
        };
        let (wq, ws) = bf16_experts_to_mxfp4(data, *num_experts, *out_dim, *in_dim);
        let q_stride = *out_dim * (*in_dim / 2);
        let s_stride = *out_dim * (*in_dim / 32);
        for e in 0..*num_experts {
            ts.push((
                format!("mtp.0.ffn.experts.{e}.{proj}.weight"),
                "U8",
                vec![*out_dim, *in_dim / 2],
                wq[e * q_stride..(e + 1) * q_stride].to_vec(),
            ));
            ts.push((
                format!("mtp.0.ffn.experts.{e}.{proj}.scale"),
                "F8_E8M0",
                vec![*out_dim, *in_dim / 32],
                ws[e * s_stride..(e + 1) * s_stride].to_vec(),
            ));
        }
    }
    ts.push((
        "mtp.0.norm.weight".to_owned(),
        "F32",
        vec![cfg.hidden_size],
        encode_f32(mtp0.final_norm.as_ref().unwrap()),
    ));
    let mh = mtp0.markov_head.as_ref().unwrap();
    push_linear(&mut ts, "mtp.0.markov_head.embed", &mh.embed);
    push_linear(&mut ts, "mtp.0.markov_head.head", &mh.head);
    ts.push((
        "mtp.0.confidence_head.proj.weight".to_owned(),
        "F32",
        vec![mtp0.confidence_head.as_ref().unwrap().proj.len()],
        encode_f32(&mtp0.confidence_head.as_ref().unwrap().proj),
    ));

    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = ts
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
        .collect();
    write_safetensors_file(&model_dir.path().join("model.safetensors"), &refs);

    let manifest = Dsv41QuantManifest {
        format: DSV41_MANIFEST_FORMAT.to_owned(),
        recipe: "spark-2x-backheavy".to_owned(),
        moe_group_shift: 8,
        contiguous_moe_slabs: true,
        num_hidden_layers: 2,
        stage: None,
        layers: manifest_layers,
        mtp_layers: BTreeMap::new(),
        engram_shards: BTreeMap::new(),
        t16_state_bits: None,
        t16_mul: None,
        t16_codebook: None,
        output_gain_correction: None,
    };
    fs::write(
        model_dir.path().join(DSV41_MANIFEST_FILENAME),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    // Load via traditional `load_dir + new` AND via new `load_dir_streaming`!
    let opts = Dsv41CudaOptions {
        kv_nvfp4: true,
        int8_lm_head: true,
        host_embed: true,
        ..Dsv41CudaOptions::for_config(&cfg)
    };
    let loaded_w = Arc::new(Dsv41ModelWeights::load_dir(model_dir.path(), None, 0).unwrap());
    let eng_eager =
        Arc::new(Dsv41CudaEngine::new_with_options(loaded_w, 0, opts).expect("eager cuda"));
    let eng_stream = Arc::new(
        Dsv41CudaEngine::load_dir_streaming_with_options(model_dir.path(), None, 0, 0, opts)
            .expect("streaming cuda"),
    );

    let prompt = vec![2u32, 7, 13, 5, 19];
    let cap = Dsv41CaptureOpts::default();
    let mut st_e = eng_eager.new_state().unwrap();
    let mut st_s = eng_stream.new_state().unwrap();
    let l_e = eng_eager
        .forward_tokens_cuda(&mut st_e, &prompt, 0, &cap)
        .unwrap()
        .logits
        .unwrap();
    let l_s = eng_stream
        .forward_tokens_cuda(&mut st_s, &prompt, 0, &cap)
        .unwrap()
        .logits
        .unwrap();
    let md = l_e
        .iter()
        .zip(&l_s)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        md, 0.0,
        "load_dir_streaming prefill logits differed from load_dir + new (max_abs_diff={md})"
    );

    let mut sess_e = Dsv41CudaSpecSession::new(eng_eager, Dsv41SpecMode::DSpark).unwrap();
    let mut sess_s = Dsv41CudaSpecSession::new(eng_stream, Dsv41SpecMode::DSpark).unwrap();
    let toks_e = sess_e.generate(&prompt, 10).unwrap();
    let toks_s = sess_s.generate(&prompt, 10).unwrap();
    assert_eq!(
        toks_s, toks_e,
        "load_dir_streaming DSpark generated tokens differed from load_dir + new"
    );
    eprintln!(
        "[dsv41_cuda_streaming_loader_matches_load_dir] BIT-EXACT PASS (max_abs_diff={md:.6}, DSpark tokens={toks_s:?})!"
    );
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
#[ignore = "live GPU latency microbenchmark; run with -- --ignored --nocapture --test-threads=1"]
#[expect(
    clippy::too_many_lines,
    reason = "microbenchmark comparing plain, DSpark, and DFly-2 CUDA step/round latency"
)]
fn dsv41_cuda_latency_microbench() {
    use std::time::Instant;

    use crate::dsv41::{Dsv41CudaEngine, Dsv41CudaSpecSession};

    let cfg = Dsv41Config {
        vocab_size: 16_384,
        bos_token_id: 0,
        eos_token_id: 1,
        pad_token_id: 2,
        image_token_id: 16_383,
        hidden_size: 512,
        moe_intermediate_size: 512,
        num_hidden_layers: 8,
        num_nextn_predict_layers: 3,
        num_attention_heads: 16,
        head_dim: 128,
        qk_rope_head_dim: 32,
        q_lora_rank: 128,
        o_lora_rank: 128,
        o_groups: 4,
        rms_norm_eps: 1e-6,
        max_position_embeddings: 4096,
        sliding_window: 32,
        compress_ratios: vec![0, 0, 2, 2, 1, 1, 1, 1, 0, 0, 0],
        kv_source_layer_ids: vec![2, 4],
        index_source_layer_ids: vec![2, 4, 6],
        rope_theta: 10_000.0,
        compress_rope_theta: 160_000.0,
        rope_scaling: crate::dsv41::Dsv41RopeScaling::default(),
        index_n_heads: 8,
        index_head_dim: 64,
        index_topk: 32,
        candidate_source_layer_id: Some(4),
        candidate_topk_blocks: 8,
        candidate_block_size: 4,
        hc_mult: 4,
        hc_sinkhorn_iters: 20,
        hc_eps: 1e-6,
        n_routed_experts: 16,
        n_shared_experts: 1,
        num_experts_per_tok: 4,
        scoring_func: crate::dsv41::Dsv41ScoringFunc::SqrtSoftplus,
        gate_temp: 1.0,
        norm_topk_prob: true,
        routed_scaling_factor: 1.5,
        swiglu_limit: 10.0,
        engram_layer_ids: Vec::new(),
        engram_num_embeddings: Vec::new(),
        engram_max_ngram_size: 3,
        engram_vocab_size: 0,
        engram_n_heads: 0,
        engram_head_dim: 0,
        engram_pad_token_id: 2,
        engram_compressed_vocab_size: 0,
        dspark_block_size: 5,
        dspark_noise_token_id: 16_382,
        dspark_target_layer_ids: vec![4, 6, 7],
        dspark_markov_rank: 64,
        dspark_n_routed_experts: 16,
        dspark_num_experts_per_tok: 4,
    };
    let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 9001));
    let mut dfly_cfg = Dfly2Config::synthetic_for_target(&cfg, vec![4, 6, 7]);
    dfly_cfg.target_index_layers = vec![4, 6, 6];
    let dfly_weights = Dfly2Weights::new_synthetic(&dfly_cfg, 9002);

    let engine = Arc::new(Dsv41CudaEngine::new(Arc::clone(&weights), 0).expect("cuda engine"));
    let prompt: Vec<u32> = (0u32..16).map(|i| i * 7 + 3).collect();

    // 1. Plain greedy decode latency
    let mut plain = Dsv41CudaSpecSession::new(Arc::clone(&engine), Dsv41SpecMode::None).unwrap();
    plain.prefill(&prompt).unwrap();
    for _ in 0..3 {
        plain.step_round(64).unwrap();
    }
    let t0 = Instant::now();
    let n_plain = 20usize;
    for _ in 0..n_plain {
        plain.step_round(64).unwrap();
    }
    let plain_ms = t0.elapsed().as_secs_f64() * 1e3 / (n_plain as f64);

    // 2. DSpark speculative round latency
    let mut dspark = Dsv41CudaSpecSession::new(Arc::clone(&engine), Dsv41SpecMode::DSpark).unwrap();
    dspark.prefill(&prompt).unwrap();
    for _ in 0..2 {
        dspark.step_round(64).unwrap();
    }
    let t1 = Instant::now();
    let n_spec = 10usize;
    for _ in 0..n_spec {
        dspark.step_round(64).unwrap();
    }
    let dspark_ms = t1.elapsed().as_secs_f64() * 1e3 / (n_spec as f64);

    // 3. DFly-2 speculative round latency
    let dfly_dr = Dfly2Drafter::new(Arc::clone(&weights), dfly_weights.clone()).unwrap();
    let mut dfly = Dsv41CudaSpecSession::new(Arc::clone(&engine), Dsv41SpecMode::DFly2)
        .unwrap()
        .with_dfly2(dfly_dr);
    dfly.prefill(&prompt).unwrap();
    for _ in 0..2 {
        dfly.step_round(64).unwrap();
    }
    let t2 = Instant::now();
    for _ in 0..n_spec {
        dfly.step_round(64).unwrap();
    }
    let dfly_ms = t2.elapsed().as_secs_f64() * 1e3 / (n_spec as f64);

    eprintln!(
        "[dsv41_cuda_latency_microbench] (d=512, 8L, 16E/4, vocab=16384, BF16+BF16-KV+BF16-head): \
         plain={plain_ms:.2} ms/step, dspark_round={dspark_ms:.2} ms/round, dfly2_round={dfly_ms:.2} ms/round"
    );

    // 4. Same geometry with Packed NVFP4 KV + Row-Wise INT8 lm_head + AbsVQ-4096(w1/w3)/AbsVQ-4D-256(w2) CSR!
    let mut vq_w = (*weights).clone();
    for lw in &mut vq_w.layers {
        let q4096 = |ew: &Dsv41ExpertWeight| -> Dsv41ExpertWeight {
            let Dsv41ExpertWeight::Bf16 {
                data,
                num_experts,
                out_dim,
                in_dim,
            } = ew
            else {
                unreachable!()
            };
            let (wq, ws, gs2) = bf16_experts_to_nvfp4(data, *num_experts, *out_dim, *in_dim);
            let (codes, scale_bytes) = quantize_nvfp4_slab_to_absvq4096(
                &wq,
                &ws,
                &gs2,
                *num_experts * *out_dim,
                *in_dim,
                8,
            );
            let scales: Vec<u16> = scale_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            Dsv41ExpertWeight::AbsVq4096 {
                codes,
                scales,
                num_experts: *num_experts,
                out_dim: *out_dim,
                in_dim: *in_dim,
                group_shift: 8,
            }
        };
        let q4d = |ew: &Dsv41ExpertWeight| -> Dsv41ExpertWeight {
            let Dsv41ExpertWeight::Bf16 {
                data,
                num_experts,
                out_dim,
                in_dim,
            } = ew
            else {
                unreachable!()
            };
            let (wq, ws, gs2) = bf16_experts_to_nvfp4(data, *num_experts, *out_dim, *in_dim);
            let (codes, scale_bytes) = quantize_nvfp4_slab_to_absvq4d256(
                &wq,
                &ws,
                &gs2,
                *num_experts * *out_dim,
                *in_dim,
                8,
            );
            let scales: Vec<u16> = scale_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            Dsv41ExpertWeight::AbsVq4d256 {
                codes,
                scales,
                num_experts: *num_experts,
                out_dim: *out_dim,
                in_dim: *in_dim,
                group_shift: 8,
            }
        };
        lw.ffn.experts_w1 = q4096(&lw.ffn.experts_w1);
        lw.ffn.experts_w3 = q4096(&lw.ffn.experts_w3);
        lw.ffn.experts_w2 = q4d(&lw.ffn.experts_w2);
    }
    let vq_eng = Arc::new(
        Dsv41CudaEngine::new_with_options(
            Arc::new(vq_w),
            0,
            crate::dsv41::Dsv41CudaOptions {
                kv_nvfp4: true,
                int8_lm_head: true,
                host_embed: true,
                ..crate::dsv41::Dsv41CudaOptions::for_config(&cfg)
            },
        )
        .expect("absvq+nvfp4kv+int8head cuda engine"),
    );

    let mut vq_plain = Dsv41CudaSpecSession::new(Arc::clone(&vq_eng), Dsv41SpecMode::None).unwrap();
    vq_plain.prefill(&prompt).unwrap();
    for _ in 0..3 {
        vq_plain.step_round(64).unwrap();
    }
    let t3 = Instant::now();
    for _ in 0..n_plain {
        vq_plain.step_round(64).unwrap();
    }
    let vq_plain_ms = t3.elapsed().as_secs_f64() * 1e3 / (n_plain as f64);

    let mut vq_dspark =
        Dsv41CudaSpecSession::new(Arc::clone(&vq_eng), Dsv41SpecMode::DSpark).unwrap();
    vq_dspark.prefill(&prompt).unwrap();
    for _ in 0..2 {
        vq_dspark.step_round(64).unwrap();
    }
    let t4 = Instant::now();
    for _ in 0..n_spec {
        vq_dspark.step_round(64).unwrap();
    }
    let vq_dspark_ms = t4.elapsed().as_secs_f64() * 1e3 / (n_spec as f64);

    let mut vq_dfly = Dsv41CudaSpecSession::new(vq_eng, Dsv41SpecMode::DFly2)
        .unwrap()
        .with_cuda_dfly2(&dfly_weights)
        .unwrap();
    vq_dfly.prefill(&prompt).unwrap();
    for _ in 0..2 {
        vq_dfly.step_round(64).unwrap();
    }
    let t5 = Instant::now();
    for _ in 0..n_spec {
        vq_dfly.step_round(64).unwrap();
    }
    let vq_dfly_ms = t5.elapsed().as_secs_f64() * 1e3 / (n_spec as f64);

    eprintln!(
        "[dsv41_cuda_latency_microbench] (d=512, 8L, 16E/4, vocab=16384, AbsVQ-2.9bpw+CSR+NVFP4-KV+INT8-head): \
         plain={vq_plain_ms:.2} ms/step, dspark_round={vq_dspark_ms:.2} ms/round, dfly2_round={vq_dfly_ms:.2} ms/round"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end localhost TCP test verifying 2-stage PP bit-exact parity across Plain, DSpark, DFly-2, DSparkWithLookup, rollback_to, and BF16/FP8 wire codecs"
)]
fn remote_tcp_two_stage_pp_parity_across_all_spec_modes() {
    use std::net::TcpListener;
    use std::thread;

    let cfg = Dsv41Config::synthetic_small();
    let full_weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 4242));
    let stage0_weights = Arc::new(full_weights.slice_stage(0, 4).expect("slice 0..4"));
    let stage1_weights = Arc::new(full_weights.slice_stage(4, 6).expect("slice 4..6"));

    let full_engine = Arc::new(Dsv41CpuEngine::new(Arc::clone(&full_weights)).unwrap());
    let s0_engine = Arc::new(Dsv41CpuEngine::new(stage0_weights).unwrap());
    let s1_engine = Arc::new(Dsv41CpuEngine::new(Arc::clone(&stage1_weights)).unwrap());

    // Bind real localhost TCP listener on ephemeral port and launch Stage-0 server thread.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
    let addr = listener.local_addr().expect("local_addr");
    let server_thread = thread::spawn(move || {
        let mut server = Dsv41Stage0Server::from_cpu(s0_engine).expect("stage0 server");
        server.serve_forever(&listener).expect("serve_forever");
    });

    // Reference single-stage greedy generation.
    let prompt = vec![0u32, 5, 11, 17, 23, 29, 31, 37, 41, 43];
    let n_gen = 14usize;
    let mut ref_plain = Dsv41SpecSession::new(full_engine, Dsv41SpecMode::None).unwrap();
    let ref_tokens = ref_plain.generate(&prompt, n_gen).unwrap();

    // Shared DFly-2 weights targeting Stage-1 layers [4, 5].
    let dfly_cfg = Dfly2Config::synthetic_for_target(&cfg, vec![4, 5]);
    let dfly_weights = Dfly2Weights::new_synthetic(&dfly_cfg, 8081);

    // 1. Remote TCP Stage-0 + local Stage-1 across Plain, DSpark, DFly-2, and DSparkWithLookup!
    //    Use F32 wire for 100% bit-exact FP32 CPU parity vs single-stage reference.
    for mode in [
        Dsv41SpecMode::None,
        Dsv41SpecMode::DSpark,
        Dsv41SpecMode::DFly2,
        Dsv41SpecMode::DSparkWithLookup,
    ] {
        let client = Dsv41Stage0Client::connect(addr, Dsv41WireFormat::F32).expect("connect");
        let info = client.remote_info();
        assert_eq!(info.stage_start, 0);
        assert_eq!(info.stage_end, 4);
        assert_eq!(info.num_hidden_layers, 6);
        assert_eq!(info.hc_mult, cfg.hc_mult);
        assert_eq!(info.hidden_size, cfg.hidden_size);

        let mut session = Dsv41SpecSession::new(Arc::clone(&s1_engine), mode)
            .unwrap()
            .with_stage0_client(client)
            .expect("attach stage0 client");
        if matches!(mode, Dsv41SpecMode::DFly2) {
            let dr = Dfly2Drafter::new(Arc::clone(&stage1_weights), dfly_weights.clone()).unwrap();
            session = session.with_dfly2(dr);
        }

        let got = session.generate(&prompt, n_gen).unwrap();
        assert_eq!(
            got, ref_tokens,
            "remote TCP 2-stage PP ({mode:?}) diverged from single-stage reference"
        );
        if mode != Dsv41SpecMode::None {
            assert!(
                session.stats().drafted > 0,
                "expected speculative drafts in mode {mode:?}"
            );
        }
        // Verify Stage 0 and Stage 1 sequence lengths remain 100% synchronized after rollbacks!
        let local_len = session.target_state().seq_len;
        let remote_len = session
            .stage0_client_mut()
            .expect("client attached")
            .ping()
            .expect("ping")
            .seq_len;
        assert_eq!(
            remote_len, local_len,
            "Stage 0 seq_len ({remote_len}) != Stage 1 seq_len ({local_len}) after {mode:?}"
        );
    }

    // 2. Explicit Stage-0 TCP rollback_to bit-exactness check + BF16 & FP8 wire format checks.
    let mut client = Dsv41Stage0Client::connect(addr, Dsv41WireFormat::F32).expect("connect");
    client.reset().expect("reset");
    let b_pre = client
        .forward_tokens(&prompt, 0, false)
        .expect("prefill stage0");
    // Verify BF16 and FP8 boundary wire codecs preserve exact pre_mix and high-fidelity h.
    let bf16_bytes = encode_boundary_payload(&b_pre, Dsv41WireFormat::Bf16).unwrap();
    let fp8_bytes = encode_boundary_payload(&b_pre, Dsv41WireFormat::Fp8E4m3).unwrap();
    assert!(
        fp8_bytes.len() < bf16_bytes.len(),
        "FP8 wire payload ({}) should be smaller than BF16 ({})",
        fp8_bytes.len(),
        bf16_bytes.len()
    );
    let b_bf16 = decode_boundary_payload(&bf16_bytes).unwrap();
    let b_fp8 = decode_boundary_payload(&fp8_bytes).unwrap();
    assert_eq!(b_bf16.pre_mix, b_pre.pre_mix);
    assert_eq!(b_fp8.pre_mix, b_pre.pre_mix);
    let max_bf16_err = b_bf16
        .h
        .iter()
        .zip(&b_pre.h)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_bf16_err < 2e-2, "bf16 wire max err {max_bf16_err}");

    // Speculatively push 4 tokens with rollback snapshot, roll back to prompt.len() + 1,
    // then replay token 2 and verify bit-exact boundary match!
    let spec_toks = [12u32, 19, 25, 33];
    let b_spec = client
        .forward_tokens(&spec_toks, prompt.len(), true)
        .expect("spec forward");
    assert_eq!(client.ping().unwrap().seq_len, prompt.len() + 4);
    client
        .rollback_to(prompt.len() + 1)
        .expect("stage0 rollback");
    assert_eq!(client.ping().unwrap().seq_len, prompt.len() + 1);
    let b_replay = client
        .forward_tokens(&[spec_toks[1]], prompt.len() + 1, false)
        .expect("replay after rollback");
    let stride_h = cfg.hc_mult * cfg.hidden_size;
    let stride_pm = cfg.hc_mult;
    assert_eq!(
        b_replay.h,
        b_spec.h[stride_h..2 * stride_h],
        "Stage-0 TCP rollback did not reproduce exact hidden state"
    );
    assert_eq!(
        b_replay.pre_mix,
        b_spec.pre_mix[stride_pm..2 * stride_pm],
        "Stage-0 TCP rollback did not reproduce exact pre_mix"
    );

    // 3. Test live TCP BF16 & FP8 wire modes end-to-end through `Dsv41Stage0Client`.
    for wire in [Dsv41WireFormat::Bf16, Dsv41WireFormat::Fp8E4m3] {
        client.set_wire_format(wire);
        client.reset().expect("reset");
        let b_wire = client
            .forward_tokens(&prompt, 0, false)
            .expect("wire prefill");
        assert_eq!(b_wire.pre_mix, b_pre.pre_mix);
        assert_eq!(b_wire.h.len(), b_pre.h.len());
    }

    client.shutdown().expect("shutdown stage0 server");
    server_thread.join().expect("server thread exited cleanly");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies zero-copy HostMmap embed vs GPU embed bit-exactness across backbone, DSpark, DFly-2, and vision.* shard skipping"
)]
fn host_mmap_embed_matches_gpu_embed_bit_exact() {
    use std::fs;
    use std::io::Write as _;

    use crate::{
        dsv41::{Dsv41LinearWeight, weights::SafetensorsShardIndex},
        nvfp4_host::bf16_bits_to_f32,
    };

    fn write_safetensors_file(
        path: &std::path::Path,
        tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
    ) {
        let mut hdr = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, data) in tensors {
            let end = offset + data.len();
            hdr.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        let mut f = fs::File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(&hdr_bytes).unwrap();
        for (_, _, _, data) in tensors {
            f.write_all(data).unwrap();
        }
    }

    // Build a synthetic checkpoint with 2 shards:
    // - `model-00001-of-00002.safetensors`: all text + embed + mtp weights (BF16 embed)
    // - `model-00002-of-00002.safetensors`: unused `vision.*` shard (MUST be skipped completely!)
    let mut cfg = Dsv41Config::synthetic_small();
    cfg.engram_layer_ids.clear();
    cfg.engram_num_embeddings.clear();
    cfg.engram_n_heads = 0;
    cfg.engram_head_dim = 0;
    cfg.num_hidden_layers = 2;
    cfg.compress_ratios = vec![0, 1, 0];
    cfg.kv_source_layer_ids = vec![1];
    cfg.index_source_layer_ids = vec![1];
    cfg.candidate_source_layer_id = None;
    cfg.dspark_target_layer_ids = vec![0, 1];
    cfg.num_nextn_predict_layers = 1;

    let weights = Dsv41ModelWeights::new_synthetic(&cfg, 7711);
    let model_dir = tempfile::tempdir().expect("tempdir");
    fs::write(
        model_dir.path().join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let encode_f32 = |v: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    };
    let encode_bf16 = |v: &[u16]| -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 2);
        for &b in v {
            out.extend_from_slice(&b.to_le_bytes());
        }
        out
    };
    let push_lin = |ts: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                    prefix: &str,
                    w: &Dsv41LinearWeight| match w {
        Dsv41LinearWeight::Bf16 {
            data,
            out_dim,
            in_dim,
        } => ts.push((
            format!("{prefix}.weight"),
            "BF16",
            vec![*out_dim, *in_dim],
            encode_bf16(data),
        )),
        Dsv41LinearWeight::Fp32 {
            data,
            out_dim,
            in_dim,
        } => {
            let bf: Vec<u16> = data
                .iter()
                .map(|&v| half::bf16::from_f32(v).to_bits())
                .collect();
            ts.push((
                format!("{prefix}.weight"),
                "BF16",
                vec![*out_dim, *in_dim],
                encode_bf16(&bf),
            ));
        }
        Dsv41LinearWeight::Fp8B32Ue8m0 {
            weight,
            scale,
            out_dim,
            in_dim,
        } => {
            ts.push((
                format!("{prefix}.weight"),
                "F8_E4M3",
                vec![*out_dim, *in_dim],
                weight.clone(),
            ));
            ts.push((
                format!("{prefix}.scale"),
                "U8",
                vec![out_dim.div_ceil(32), in_dim.div_ceil(32)],
                scale.clone(),
            ));
        }
        Dsv41LinearWeight::Nvfp4 {
            weight,
            scale,
            gs2,
            out_dim,
            in_dim,
        } => {
            ts.push((
                format!("{prefix}.weight"),
                "U8",
                vec![*out_dim, *in_dim / 2],
                weight.clone(),
            ));
            ts.push((
                format!("{prefix}.weight_scale"),
                "F8_E4M3",
                vec![*out_dim, *in_dim / 16],
                scale.clone(),
            ));
            ts.push((
                format!("{prefix}.weight_scale_2"),
                "F32",
                vec![1],
                gs2.to_le_bytes().to_vec(),
            ));
        }
    };
    let push_hc = |ts: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                   prefix: &str,
                   hc: &crate::dsv41::weights::Dsv41HcWeights| {
        let rows = (2 + cfg.hc_mult) * cfg.hc_mult;
        ts.push((
            format!("{prefix}_fn"),
            "F32",
            vec![rows, cfg.hc_mult * cfg.hidden_size],
            encode_f32(&hc.fn_w),
        ));
        ts.push((
            format!("{prefix}_base"),
            "F32",
            vec![rows],
            encode_f32(&hc.base),
        ));
        ts.push((
            format!("{prefix}_scale"),
            "F32",
            vec![3],
            encode_f32(&hc.scale),
        ));
    };

    let mut ts: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    push_lin(&mut ts, "embed", weights.embed.as_ref().unwrap());
    ts.push((
        "norm.weight".to_owned(),
        "F32",
        vec![cfg.hidden_size],
        encode_f32(weights.norm.as_ref().unwrap()),
    ));
    push_lin(&mut ts, "head", weights.head.as_ref().unwrap());
    for lw in &weights.layers {
        let p = format!("layers.{}", lw.layer_id);
        ts.push((
            format!("{p}.attn_norm.weight"),
            "F32",
            vec![cfg.hidden_size],
            encode_f32(&lw.attn_norm),
        ));
        ts.push((
            format!("{p}.ffn_norm.weight"),
            "F32",
            vec![cfg.hidden_size],
            encode_f32(&lw.ffn_norm),
        ));
        ts.push((
            format!("{p}.attn.attn_sink"),
            "F32",
            vec![cfg.num_attention_heads],
            encode_f32(&lw.attn.attn_sink),
        ));
        push_lin(&mut ts, &format!("{p}.attn.wq_a"), &lw.attn.wq_a);
        ts.push((
            format!("{p}.attn.q_norm.weight"),
            "F32",
            vec![cfg.q_lora_rank],
            encode_f32(&lw.attn.q_norm),
        ));
        push_lin(&mut ts, &format!("{p}.attn.wq_b"), &lw.attn.wq_b);
        push_lin(&mut ts, &format!("{p}.attn.wkv"), &lw.attn.wkv);
        ts.push((
            format!("{p}.attn.kv_norm.weight"),
            "F32",
            vec![cfg.head_dim],
            encode_f32(&lw.attn.kv_norm),
        ));
        push_lin(&mut ts, &format!("{p}.attn.wo_a"), &lw.attn.wo_a);
        push_lin(&mut ts, &format!("{p}.attn.wo_b"), &lw.attn.wo_b);
        if let Some(ref c) = lw.attn.compressor {
            ts.push((
                format!("{p}.attn.compressor.norm.weight"),
                "F32",
                vec![cfg.hidden_size],
                encode_f32(&c.norm),
            ));
            push_lin(&mut ts, &format!("{p}.attn.compressor.wkv"), &c.wkv);
        }
        if let Some(ref idx) = lw.attn.indexer {
            push_lin(&mut ts, &format!("{p}.attn.indexer.wq_b"), &idx.wq_b);
            push_lin(
                &mut ts,
                &format!("{p}.attn.indexer.weights_proj"),
                &idx.weights_proj,
            );
            if let Some(ref wk) = idx.wk {
                push_lin(&mut ts, &format!("{p}.attn.indexer.wk"), wk);
            }
            if let Some(ref kn) = idx.k_norm {
                ts.push((
                    format!("{p}.attn.indexer.k_norm.weight"),
                    "F32",
                    vec![cfg.index_head_dim],
                    encode_f32(kn),
                ));
            }
        }
        push_lin(&mut ts, &format!("{p}.ffn.gate"), &lw.ffn.gate_weight);
        ts.push((
            format!("{p}.ffn.gate.bias"),
            "F32",
            vec![cfg.n_routed_experts],
            encode_f32(&lw.ffn.gate_bias),
        ));
        for (proj, ew) in [
            ("w1", &lw.ffn.experts_w1),
            ("w2", &lw.ffn.experts_w2),
            ("w3", &lw.ffn.experts_w3),
        ] {
            let Dsv41ExpertWeight::Bf16 {
                data,
                num_experts,
                out_dim,
                in_dim,
            } = ew
            else {
                unreachable!()
            };
            let (wq, ws) = bf16_experts_to_mxfp4(data, *num_experts, *out_dim, *in_dim);
            let q_stride = out_dim * (in_dim / 2);
            let s_stride = out_dim * (in_dim / 32);
            for e in 0..*num_experts {
                ts.push((
                    format!("{p}.ffn.experts.{e}.{proj}.weight"),
                    "U8",
                    vec![*out_dim, *in_dim / 2],
                    wq[e * q_stride..(e + 1) * q_stride].to_vec(),
                ));
                ts.push((
                    format!("{p}.ffn.experts.{e}.{proj}.scale"),
                    "U8",
                    vec![*out_dim, *in_dim / 32],
                    ws[e * s_stride..(e + 1) * s_stride].to_vec(),
                ));
            }
        }
        push_lin(
            &mut ts,
            &format!("{p}.ffn.shared_experts.w1"),
            &lw.ffn.shared_w1,
        );
        push_lin(
            &mut ts,
            &format!("{p}.ffn.shared_experts.w2"),
            &lw.ffn.shared_w2,
        );
        push_lin(
            &mut ts,
            &format!("{p}.ffn.shared_experts.w3"),
            &lw.ffn.shared_w3,
        );
        push_hc(&mut ts, &format!("{p}.hc_attn"), &lw.hc_attn);
        push_hc(&mut ts, &format!("{p}.hc_ffn"), &lw.hc_ffn);
    }

    let mtp0 = &weights.mtp[0];
    let mp = "mtp.0";
    push_lin(
        &mut ts,
        &format!("{mp}.main_proj"),
        mtp0.main_proj.as_ref().unwrap(),
    );
    ts.push((
        format!("{mp}.main_norm.weight"),
        "F32",
        vec![cfg.hidden_size],
        encode_f32(mtp0.main_norm.as_ref().unwrap()),
    ));
    ts.push((
        format!("{mp}.attn_norm.weight"),
        "F32",
        vec![cfg.hidden_size],
        encode_f32(&mtp0.attn_norm),
    ));
    ts.push((
        format!("{mp}.ffn_norm.weight"),
        "F32",
        vec![cfg.hidden_size],
        encode_f32(&mtp0.ffn_norm),
    ));
    ts.push((
        format!("{mp}.attn.attn_sink"),
        "F32",
        vec![cfg.num_attention_heads],
        encode_f32(&mtp0.attn.attn_sink),
    ));
    push_lin(&mut ts, &format!("{mp}.attn.wq_a"), &mtp0.attn.wq_a);
    ts.push((
        format!("{mp}.attn.q_norm.weight"),
        "F32",
        vec![cfg.q_lora_rank],
        encode_f32(&mtp0.attn.q_norm),
    ));
    push_lin(&mut ts, &format!("{mp}.attn.wq_b"), &mtp0.attn.wq_b);
    push_lin(&mut ts, &format!("{mp}.attn.wkv"), &mtp0.attn.wkv);
    ts.push((
        format!("{mp}.attn.kv_norm.weight"),
        "F32",
        vec![cfg.head_dim],
        encode_f32(&mtp0.attn.kv_norm),
    ));
    push_lin(&mut ts, &format!("{mp}.attn.wo_a"), &mtp0.attn.wo_a);
    push_lin(&mut ts, &format!("{mp}.attn.wo_b"), &mtp0.attn.wo_b);
    push_lin(&mut ts, &format!("{mp}.ffn.gate"), &mtp0.ffn.gate_weight);
    ts.push((
        format!("{mp}.ffn.gate.bias"),
        "F32",
        vec![cfg.dspark_n_routed_experts],
        encode_f32(&mtp0.ffn.gate_bias),
    ));
    for (proj, ew) in [
        ("w1", &mtp0.ffn.experts_w1),
        ("w2", &mtp0.ffn.experts_w2),
        ("w3", &mtp0.ffn.experts_w3),
    ] {
        let Dsv41ExpertWeight::Bf16 {
            data,
            num_experts,
            out_dim,
            in_dim,
        } = ew
        else {
            unreachable!()
        };
        let (wq, ws) = bf16_experts_to_mxfp4(data, *num_experts, *out_dim, *in_dim);
        let q_stride = out_dim * (in_dim / 2);
        let s_stride = out_dim * (in_dim / 32);
        for e in 0..*num_experts {
            ts.push((
                format!("{mp}.ffn.experts.{e}.{proj}.weight"),
                "U8",
                vec![*out_dim, *in_dim / 2],
                wq[e * q_stride..(e + 1) * q_stride].to_vec(),
            ));
            ts.push((
                format!("{mp}.ffn.experts.{e}.{proj}.scale"),
                "U8",
                vec![*out_dim, *in_dim / 32],
                ws[e * s_stride..(e + 1) * s_stride].to_vec(),
            ));
        }
    }
    push_lin(
        &mut ts,
        &format!("{mp}.ffn.shared_experts.w1"),
        &mtp0.ffn.shared_w1,
    );
    push_lin(
        &mut ts,
        &format!("{mp}.ffn.shared_experts.w2"),
        &mtp0.ffn.shared_w2,
    );
    push_lin(
        &mut ts,
        &format!("{mp}.ffn.shared_experts.w3"),
        &mtp0.ffn.shared_w3,
    );
    push_hc(&mut ts, &format!("{mp}.hc_attn"), &mtp0.hc_attn);
    push_hc(&mut ts, &format!("{mp}.hc_ffn"), &mtp0.hc_ffn);
    ts.push((
        format!("{mp}.norm.weight"),
        "F32",
        vec![cfg.hidden_size],
        encode_f32(mtp0.final_norm.as_ref().unwrap()),
    ));
    push_lin(
        &mut ts,
        &format!("{mp}.markov_head.embed"),
        &mtp0.markov_head.as_ref().unwrap().embed,
    );
    push_lin(
        &mut ts,
        &format!("{mp}.markov_head.head"),
        &mtp0.markov_head.as_ref().unwrap().head,
    );
    ts.push((
        format!("{mp}.confidence_head.proj.weight"),
        "F32",
        vec![cfg.hidden_size + cfg.dspark_markov_rank],
        encode_f32(&mtp0.confidence_head.as_ref().unwrap().proj),
    ));

    let text_shard = "model-00001-of-00002.safetensors";
    let vision_shard = "model-00002-of-00002.safetensors";
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = ts
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
        .collect();
    write_safetensors_file(&model_dir.path().join(text_shard), &refs);
    // Write a deliberately unreadable/invalid `vision.*` shard file: if the text-only loader ever
    // tries to open or parse it, `open()` will fail!
    fs::write(
        model_dir.path().join(vision_shard),
        b"INVALID_SAFETENSORS_VISION_SHARD_MUST_BE_SKIPPED",
    )
    .unwrap();
    let mut weight_map = serde_json::Map::new();
    for (n, _, _, _) in &ts {
        weight_map.insert(n.clone(), serde_json::Value::String(text_shard.to_owned()));
    }
    weight_map.insert(
        "vision.patch_embed.weight".to_owned(),
        serde_json::Value::String(vision_shard.to_owned()),
    );
    fs::write(
        model_dir.path().join("model.safetensors.index.json"),
        serde_json::json!({ "weight_map": weight_map }).to_string(),
    )
    .unwrap();

    // 1. CPU / cross-platform verification: `vision.*` shard skipped completely AND row-wise BF16
    //    lookup matches `Dsv41LinearWeight::embed_row` bit-for-bit!
    let mut reader = SafetensorsShardIndex::open(model_dir.path()).expect("open text-only index");
    assert!(
        !reader.contains("vision.patch_embed.weight"),
        "vision.* tensors must be skipped in text-only loader"
    );
    let embed_lin = reader.load_linear("embed").expect("load_linear embed");
    let (_, raw_embed_bytes) = reader
        .read_bytes("embed.weight")
        .expect("read embed.weight");
    for &tok in &[0usize, 1, 7, 13, cfg.vocab_size - 1] {
        let mut expected = vec![0.0f32; cfg.hidden_size];
        embed_lin.embed_row(tok, &mut expected).unwrap();
        let off = tok * cfg.hidden_size * 2;
        let got: Vec<f32> = raw_embed_bytes[off..off + cfg.hidden_size * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect();
        assert_eq!(
            got, expected,
            "Host BF16 row {tok} differed from load_linear::embed_row"
        );
    }

    // 2. Live CUDA + HostMmap verification: `host_embed: true` (`HostMmap`, `0 B` GPU embed) vs
    //    `host_embed: false` (`Gpu`) across Backbone, DSpark, and DFly-2 (including hidden_correction)!
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        use crate::dsv41::{Dsv41CudaEngine, Dsv41CudaOptions, Dsv41CudaSpecSession};

        let m = reader
            .open_standalone_mmap_bf16_2d("embed.weight")
            .expect("open mmap embed")
            .expect("embed.weight is BF16");
        assert_eq!(m.rows, cfg.vocab_size);
        assert_eq!(m.cols, cfg.hidden_size);
        for &tok in &[0usize, 1, 7, 13, m.rows - 1] {
            let mut expected = vec![0.0f32; m.cols];
            embed_lin.embed_row(tok, &mut expected).unwrap();
            let off = m.data_offset + tok * m.cols * 2;
            let got: Vec<f32> = m.mmap[off..off + m.cols * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_bits_to_f32(u16::from_le_bytes(*c)))
                .collect();
            assert_eq!(
                got, expected,
                "HostMmap BF16 row {tok} differed from load_linear::embed_row"
            );
        }

        let opts_host = Dsv41CudaOptions {
            kv_nvfp4: false,
            int8_lm_head: false,
            host_embed: true,
            ..Dsv41CudaOptions::for_config(&cfg)
        };
        let opts_gpu = Dsv41CudaOptions {
            kv_nvfp4: false,
            int8_lm_head: false,
            host_embed: false,
            ..Dsv41CudaOptions::for_config(&cfg)
        };
        let eng_host = Arc::new(
            Dsv41CudaEngine::load_dir_streaming_with_options(
                model_dir.path(),
                None,
                0,
                0,
                opts_host,
            )
            .expect("host_embed streaming cuda"),
        );
        let eng_gpu = Arc::new(
            Dsv41CudaEngine::load_dir_streaming_with_options(
                model_dir.path(),
                None,
                0,
                0,
                opts_gpu,
            )
            .expect("gpu_embed streaming cuda"),
        );

        let host_store = eng_host.embed_store().expect("host embed store");
        let gpu_store = eng_gpu.embed_store().expect("gpu embed store");
        assert_eq!(host_store.mode_label(), "host-mmap");
        assert_eq!(host_store.gpu_bytes(), 0);
        assert_eq!(
            host_store.host_bytes(),
            (cfg.vocab_size * cfg.hidden_size * 2) as u64
        );
        assert_eq!(gpu_store.mode_label(), "gpu");
        assert_eq!(gpu_store.gpu_bytes(), host_store.host_bytes());
        assert_eq!(gpu_store.host_bytes(), 0);

        let mem_host = eng_host.mem_stats(None, None, None);
        let mem_gpu = eng_gpu.mem_stats(None, None, None);
        assert_eq!(
            mem_gpu.gpu_backbone_bytes - mem_host.gpu_backbone_bytes,
            host_store.host_bytes(),
            "host_embed must free exact embed.weight VRAM bytes"
        );
        assert!(mem_host.format_summary().contains("[dsv41-mem]"));
        assert!(mem_host.format_summary().contains("host-mmap"));

        let prompt = vec![2u32, 7, 13, 5, 19];
        let cap = Dsv41CaptureOpts::default();
        let mut st_h = eng_host.new_state().unwrap();
        let mut st_g = eng_gpu.new_state().unwrap();
        let l_h = eng_host
            .forward_tokens_cuda(&mut st_h, &prompt, 0, &cap)
            .unwrap()
            .logits
            .unwrap();
        let l_g = eng_gpu
            .forward_tokens_cuda(&mut st_g, &prompt, 0, &cap)
            .unwrap()
            .logits
            .unwrap();
        let md = l_h
            .iter()
            .zip(&l_g)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            md, 0.0,
            "HostMmap embed logits differed from GPU embed logits (max_abs_diff={md})"
        );

        let dfly_cfg = Dfly2Config::synthetic_for_target(&cfg, vec![0, 1]);
        let dfly_weights = Dfly2Weights::new_synthetic(&dfly_cfg, 7712);

        for mode in [
            Dsv41SpecMode::None,
            Dsv41SpecMode::DSpark,
            Dsv41SpecMode::DFly2,
        ] {
            let mut sess_h = Dsv41CudaSpecSession::new(Arc::clone(&eng_host), mode).unwrap();
            let mut sess_g = Dsv41CudaSpecSession::new(Arc::clone(&eng_gpu), mode).unwrap();
            if mode == Dsv41SpecMode::DFly2 {
                sess_h = sess_h.with_cuda_dfly2(&dfly_weights).unwrap();
                sess_g = sess_g.with_cuda_dfly2(&dfly_weights).unwrap();
            }
            let toks_h = sess_h.generate(&prompt, 10).unwrap();
            let toks_g = sess_g.generate(&prompt, 10).unwrap();
            assert_eq!(
                toks_h, toks_g,
                "HostMmap embed diverged from GPU embed in mode {mode:?}"
            );
        }
        eprintln!(
            "[host_mmap_embed_matches_gpu_embed_bit_exact] BIT-EXACT PASS (max_abs_diff={md}, saved={} B GPU VRAM, {})",
            host_store.host_bytes(),
            mem_host.format_summary()
        );
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
fn hot_reload_kernels_preserves_weights_and_exact_logits() {
    use std::time::Instant;

    use crate::dsv41::{Dsv41CudaEngine, Dsv41CudaSpecSession};

    let cfg = Dsv41Config::synthetic_small();
    let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 9191));
    let engine = Arc::new(Dsv41CudaEngine::new(Arc::clone(&weights), 0).expect("cuda engine"));
    let ptr_before = engine.first_layer_weight_ptr();
    assert_ne!(ptr_before, 0);

    let dfly_cfg = Dfly2Config::synthetic_for_target(&cfg, vec![4, 5]);
    let dfly_weights = Dfly2Weights::new_synthetic(&dfly_cfg, 9192);

    let prompt = vec![0u32, 3, 9, 15, 21, 27];
    let cap = Dsv41CaptureOpts::default();
    let mut st_before = engine.new_state().unwrap();
    let logits_before = engine
        .forward_tokens_cuda(&mut st_before, &prompt, 0, &cap)
        .unwrap()
        .logits
        .unwrap();

    let mut session = Dsv41CudaSpecSession::new(Arc::clone(&engine), Dsv41SpecMode::DSpark)
        .unwrap()
        .with_cuda_dfly2(&dfly_weights)
        .unwrap();
    let dspark_before = session.generate(&prompt, 10).unwrap();
    session.set_mode(Dsv41SpecMode::DFly2).unwrap();
    let dfly_before = session.generate(&prompt, 10).unwrap();

    // Prepare an explicit `jit_dir` containing `laminar_dsv41.cubin` copied from the cache.
    let target = engine.gpu().arch_caps().to_engine_target();
    let cache = siphon_kernels::KernelJitCache::default_root();
    let art = cache
        .compile_canonical_cuda_bundle(&target, "laminar_dsv41", engine.bundle_spec())
        .expect("cached cubin");
    let jit_dir = tempfile::tempdir().expect("jit_dir");
    std::fs::copy(
        &art.artifact_path,
        jit_dir.path().join("laminar_dsv41.cubin"),
    )
    .expect("copy cubin");

    // 1. Hot-reload from explicit `jit_dir`!
    let t0 = Instant::now();
    session
        .reload_kernels(Some(jit_dir.path()))
        .expect("hot reload from jit_dir");
    let dir_reload_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert!(
        dir_reload_ms < 200.0,
        "hot reload from jit_dir took {dir_reload_ms:.1} ms (>= 200 ms)"
    );
    assert_eq!(
        engine.first_layer_weight_ptr(),
        ptr_before,
        "hot reload must NOT reallocate GPU weights"
    );

    // 2. Hot-reload from default `KernelJitCache::default_root()` (`None`)!
    let t1 = Instant::now();
    session
        .reload_kernels(None)
        .expect("hot reload from default cache");
    let cache_reload_ms = t1.elapsed().as_secs_f64() * 1e3;
    assert!(
        cache_reload_ms < 200.0,
        "hot reload from default cache took {cache_reload_ms:.1} ms (>= 200 ms)"
    );
    assert_eq!(
        engine.first_layer_weight_ptr(),
        ptr_before,
        "hot reload (None) must NOT reallocate GPU weights"
    );

    // 3. Verify 0.0 logit diff + identical DSpark and DFly-2 generation after reload!
    let mut st_after = engine.new_state().unwrap();
    let logits_after = engine
        .forward_tokens_cuda(&mut st_after, &prompt, 0, &cap)
        .unwrap()
        .logits
        .unwrap();
    let md = logits_before
        .iter()
        .zip(&logits_after)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        md, 0.0,
        "logits differed after hot reload (max_abs_diff={md})"
    );

    let dfly_after = session.generate(&prompt, 10).unwrap();
    assert_eq!(
        dfly_after, dfly_before,
        "DFly-2 tokens differed after reload"
    );
    session.set_mode(Dsv41SpecMode::DSpark).unwrap();
    let dspark_after = session.generate(&prompt, 10).unwrap();
    assert_eq!(
        dspark_after, dspark_before,
        "DSpark tokens differed after reload"
    );

    eprintln!(
        "[hot_reload_kernels_preserves_weights_and_exact_logits] PASS: jit_dir={dir_reload_ms:.2} ms, cache={cache_reload_ms:.2} ms, max_abs_diff={md}, weight_ptr=0x{ptr_before:x} (unchanged)"
    );
}

#[test]
fn remote_tcp_reload_kernels_rpc() {
    use std::net::TcpListener;
    use std::thread;

    let cfg = Dsv41Config::synthetic_small();
    let full_weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 5151));
    let stage0_weights = Arc::new(full_weights.slice_stage(0, 4).expect("slice 0..4"));
    let prompt = vec![0u32, 5, 11, 17, 23];

    // 1. CPU Stage-0 TCP RPC test (runs on all platforms including macOS).
    {
        let s0_engine = Arc::new(Dsv41CpuEngine::new(Arc::clone(&stage0_weights)).unwrap());
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
        let addr = listener.local_addr().expect("local_addr");
        let server_thread = thread::spawn(move || {
            let mut server = Dsv41Stage0Server::from_cpu(s0_engine).expect("stage0 cpu server");
            server.serve_forever(&listener).expect("serve_forever");
        });

        let mut client = Dsv41Stage0Client::connect(addr, Dsv41WireFormat::F32).expect("connect");
        let b_before = client
            .forward_tokens(&prompt, 0, false)
            .expect("fwd before");
        let ms = client.reload_kernels(None).expect("reload_kernels cpu rpc");
        assert!((0.0..200.0).contains(&ms));
        client.reset().expect("reset");
        let b_after = client.forward_tokens(&prompt, 0, false).expect("fwd after");
        assert_eq!(b_after.h, b_before.h);
        assert_eq!(b_after.pre_mix, b_before.pre_mix);
        client.shutdown().expect("shutdown");
        server_thread.join().expect("server thread joined");
    }

    // 2. Live CUDA Stage-0 TCP `ReloadKernels` RPC (Linux/Windows GPU)!
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        use crate::dsv41::Dsv41CudaEngine;

        let s0_cuda = Arc::new(Dsv41CudaEngine::new(stage0_weights, 0).expect("cuda stage0"));
        let ptr_before = s0_cuda.first_layer_weight_ptr();
        let target = s0_cuda.gpu().arch_caps().to_engine_target();
        let cache = siphon_kernels::KernelJitCache::default_root();
        let art = cache
            .compile_canonical_cuda_bundle(&target, "laminar_dsv41", s0_cuda.bundle_spec())
            .expect("cached cubin");
        let jit_dir = tempfile::tempdir().expect("jit_dir");
        std::fs::copy(
            &art.artifact_path,
            jit_dir.path().join("laminar_dsv41.cubin"),
        )
        .expect("copy cubin");

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
        let addr = listener.local_addr().expect("local_addr");
        let s0_clone = Arc::clone(&s0_cuda);
        let server_thread = thread::spawn(move || {
            let mut server = Dsv41Stage0Server::from_cuda(s0_clone).expect("stage0 cuda server");
            server.serve_forever(&listener).expect("serve_forever");
        });

        let mut client = Dsv41Stage0Client::connect(addr, Dsv41WireFormat::Bf16).expect("connect");
        let b_before = client
            .forward_tokens(&prompt, 0, false)
            .expect("fwd before");
        let ms_dir = client
            .reload_kernels(Some(jit_dir.path().to_str().expect("utf8 path")))
            .expect("reload_kernels(jit_dir)");
        assert!(
            ms_dir < 200.0,
            "remote Stage-0 reload from jit_dir took {ms_dir:.1} ms (>= 200 ms)"
        );
        let ms_default = client.reload_kernels(None).expect("reload_kernels(None)");
        assert!(
            ms_default < 200.0,
            "remote Stage-0 reload from default cache took {ms_default:.1} ms (>= 200 ms)"
        );
        assert_eq!(
            s0_cuda.first_layer_weight_ptr(),
            ptr_before,
            "remote Stage-0 reload must keep weights resident"
        );
        client.reset().expect("reset");
        let b_after = client.forward_tokens(&prompt, 0, false).expect("fwd after");
        assert_eq!(b_after.h, b_before.h, "Stage-0 h differed after TCP reload");
        assert_eq!(
            b_after.pre_mix, b_before.pre_mix,
            "Stage-0 pre_mix differed after TCP reload"
        );
        client.shutdown().expect("shutdown");
        server_thread.join().expect("server thread joined");
        eprintln!(
            "[remote_tcp_reload_kernels_rpc] CUDA TCP PASS: jit_dir={ms_dir:.2} ms, default={ms_default:.2} ms, 0.0 boundary diff"
        );
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
fn pinned_stream_uploader_multi_chunk_exact_parity() {
    use std::fs::{self, File};

    use crate::dsv41::cuda::{PinnedStreamUploader, UploadSegment};
    use crate::gpu::Gpu;

    let gpu = Gpu::new(0).expect("cuda device 0");
    let stream = gpu.stream();
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Multi-file misaligned multi-chunk upload across 64 KiB ping-pong pinned buffers.
    let data_a: Vec<u8> = (0..290_003usize)
        .map(|i| ((i.wrapping_mul(131) ^ (i >> 5) ^ 0x5A) & 0xFF) as u8)
        .collect();
    let data_b: Vec<u8> = (0..185_537usize)
        .map(|i| ((i.wrapping_mul(251) ^ (i >> 3) ^ 0xA5) & 0xFF) as u8)
        .collect();
    let path_a = dir.path().join("shard_a.bin");
    let path_b = dir.path().join("shard_b.bin");
    fs::write(&path_a, &data_a).expect("write shard_a");
    fs::write(&path_b, &data_b).expect("write shard_b");

    let fa = Arc::new(File::open(&path_a).expect("open a"));
    let fb = Arc::new(File::open(&path_b).expect("open b"));
    let ranges: [(Arc<File>, &[u8], usize, usize); 5] = [
        (Arc::clone(&fa), &data_a, 17, 90_113),
        (Arc::clone(&fb), &data_b, 4093, 73_219),
        (Arc::clone(&fa), &data_a, 120_001, 140_009),
        (Arc::clone(&fb), &data_b, 80_000, 99_991),
        (Arc::clone(&fa), &data_a, 270_000, 19_997),
    ];
    let mut expected = Vec::new();
    let mut segs = Vec::new();
    for (file, src, off, len) in &ranges {
        expected.extend_from_slice(&src[*off..*off + *len]);
        segs.push(UploadSegment {
            file: Arc::clone(file),
            file_offset: *off as u64,
            byte_len: *len,
        });
    }

    let mut uploader = PinnedStreamUploader::with_config(stream, 64 * 1024, 6, 4096)
        .expect("PinnedStreamUploader 64 KiB");
    let dev = uploader
        .upload_segments_u8(stream, &segs, expected.len())
        .expect("multi-chunk upload");
    uploader.flush().expect("flush");
    stream.synchronize().expect("sync");
    let got = stream.clone_dtoh(&dev).expect("dtoh");
    assert_eq!(
        got, expected,
        "PinnedStreamUploader multi-chunk bytes differed across chunk boundaries"
    );

    // 2. Single >= 1 MiB tensor crossing multiple 256 KiB double-buffered chunks with 8 workers.
    let big: Vec<u8> = (0usize..(1_572_864 + 137))
        .map(|i| ((i.wrapping_mul(37) + (i >> 7)) & 0xFF) as u8)
        .collect();
    let path_big = dir.path().join("big.bin");
    fs::write(&path_big, &big).expect("write big");
    let fbig = Arc::new(File::open(&path_big).expect("open big"));
    let mut big_uploader = PinnedStreamUploader::with_config(stream, 256 * 1024, 8, 1024 * 1024)
        .expect("PinnedStreamUploader 256 KiB");
    let dev_big = big_uploader
        .upload_segments_u8(
            stream,
            &[UploadSegment {
                file: fbig,
                file_offset: 0,
                byte_len: big.len(),
            }],
            big.len(),
        )
        .expect("big upload");
    big_uploader.flush().expect("flush big");
    stream.synchronize().expect("sync big");
    let got_big = stream.clone_dtoh(&dev_big).expect("dtoh big");
    assert_eq!(got_big, big, "PinnedStreamUploader >=1 MiB bytes differed");
    eprintln!(
        "[pinned_stream_uploader_multi_chunk_exact_parity] EXACT PASS ({} B multi-seg + {} B big)",
        expected.len(),
        big.len()
    );
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
fn dsv41_cuda_spec_session_exclusive_drafter_slot() {
    use crate::dsv41::{Dsv41CudaEngine, Dsv41CudaSpecSession};

    let cfg = Dsv41Config::synthetic_small();
    let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 8081));
    let engine = Arc::new(Dsv41CudaEngine::new(weights, 0).expect("cuda engine"));
    let dfly_cfg = Dfly2Config::synthetic_for_target(&cfg, vec![4, 5]);
    let dfly_weights = Dfly2Weights::new_synthetic(&dfly_cfg, 8082);
    let prompt = vec![0u32, 4, 8, 12, 16, 20];

    // Starting in DSpark and attaching DFly-2 keeps DFly-2 unloaded (exclusive slot!).
    let mut session = Dsv41CudaSpecSession::new(Arc::clone(&engine), Dsv41SpecMode::DSpark)
        .expect("dspark session")
        .with_cuda_dfly2(&dfly_weights)
        .expect("attach dfly2");
    assert!(session.is_dspark_loaded());
    assert!(!session.is_dfly2_loaded());
    let toks_dspark = session.generate(&prompt, 8).expect("dspark gen");
    let st_dspark = session.stats();
    assert!(st_dspark.draft_ms > 0.0 && st_dspark.verify_ms > 0.0);
    assert_eq!(st_dspark.stage0_net_ms, 0.0);

    // Switching to DFly-2 unloads DSpark first before loading DFly-2.
    session
        .set_mode(Dsv41SpecMode::DFly2)
        .expect("switch to dfly2");
    assert!(!session.is_dspark_loaded());
    assert!(session.is_dfly2_loaded());
    let toks_dfly = session.generate(&prompt, 8).expect("dfly2 gen");
    assert_eq!(
        toks_dfly, toks_dspark,
        "greedy tokens must match across exclusive drafter switches"
    );
    let st_dfly = session.stats();
    assert!(st_dfly.draft_ms > 0.0 && st_dfly.verify_ms > 0.0);

    // Switching back to DSparkWithLookup unloads DFly-2 first before reloading DSpark.
    session
        .set_mode(Dsv41SpecMode::DSparkWithLookup)
        .expect("switch back to dspark+lookup");
    assert!(session.is_dspark_loaded());
    assert!(!session.is_dfly2_loaded());
    let toks_dspark2 = session.generate(&prompt, 8).expect("dspark2 gen");
    assert_eq!(toks_dspark2, toks_dspark);

    // Switching back to DFly2WithLookup unloads DSpark again.
    session
        .set_mode(Dsv41SpecMode::DFly2WithLookup)
        .expect("switch to dfly2+lookup");
    assert!(!session.is_dspark_loaded());
    assert!(session.is_dfly2_loaded());
    let toks_dfly2 = session.generate(&prompt, 8).expect("dfly2+lookup gen");
    assert_eq!(toks_dfly2, toks_dspark);
    eprintln!(
        "[dsv41_cuda_spec_session_exclusive_drafter_slot] PASS: exclusive slot verified across DSpark <-> DFly2 switches, timing=`{}`",
        session.stats().format_timing()
    );
}

#[test]
fn dsv41_spec_stats_timing_format_and_decode_breakdown() {
    use crate::dsv41::Dsv41SpecStats;

    let local = Dsv41SpecStats {
        draft_ms: 12.34,
        verify_ms: 45.67,
        ..Dsv41SpecStats::default()
    };
    assert_eq!(local.format_timing(), "draft=12.3ms verify=45.7ms");

    let remote = Dsv41SpecStats {
        draft_ms: 8.5,
        verify_ms: 60.0,
        stage0_net_ms: 22.1,
        stage1_ms: 37.9,
        ..Dsv41SpecStats::default()
    };
    assert_eq!(
        remote.format_timing(),
        "draft=8.5ms stage0=22.1ms stage1=37.9ms"
    );

    let cfg = Dsv41Config::synthetic_small();
    let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 7071));
    let engine = Arc::new(Dsv41CpuEngine::new(weights).expect("cpu engine"));
    let mut sess = Dsv41SpecSession::new(engine, Dsv41SpecMode::DSpark).expect("spec session");
    let _ = sess.generate(&[0, 3, 6, 9], 6).expect("generate");
    let st = sess.stats();
    assert!(st.rounds > 0);
    assert!(
        st.draft_ms > 0.0,
        "expected draft_ms > 0, got {}",
        st.draft_ms
    );
    assert!(
        st.verify_ms > 0.0,
        "expected verify_ms > 0, got {}",
        st.verify_ms
    );
    assert_eq!(st.stage0_net_ms, 0.0);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Tests hybrid tile-8 lookup stitching and adaptive DSpark policy end-to-end."
)]
fn dsv41_tile8_hybrid_lookup_stitching_and_adaptive_dspark() {
    use crate::{
        dsv41::{
            DSPARK_ADAPTIVE_EXTEND_PROB, DSPARK_ADAPTIVE_MAX_K, DSPARK_ADAPTIVE_STOP_PROB,
            DSparkDraftOutput,
            spec::{
                apply_dspark_adaptive_tile8, resolve_hybrid_lookup_and_neural,
                should_use_lookup_direct,
            },
        },
        prompt_lookup::{DEFAULT_TILE8_MAX_DRAFT, PromptLookup, PromptLookupDraft},
    };

    // 1. Direct exact-span bypass (`>= 5` tokens on `>= 4`-gram exact span, up to K=7).
    let exact_k7 = PromptLookupDraft {
        tokens: vec![10, 11, 12, 13, 14, 15, 16],
        matched_ngram: 4,
        is_exact_span: true,
    };
    assert!(should_use_lookup_direct(&exact_k7, DEFAULT_TILE8_MAX_DRAFT));
    let short_exact = PromptLookupDraft {
        tokens: vec![10, 11, 12],
        matched_ngram: 4,
        is_exact_span: true,
    };
    assert!(!should_use_lookup_direct(
        &short_exact,
        DEFAULT_TILE8_MAX_DRAFT
    ));
    let non_exact_long = PromptLookupDraft {
        tokens: vec![10, 11, 12, 13, 14, 15],
        matched_ngram: 3,
        is_exact_span: false,
    };
    assert!(!should_use_lookup_direct(
        &non_exact_long,
        DEFAULT_TILE8_MAX_DRAFT
    ));

    // 2. Short lookup hit + neural continuation stitching when neural agrees on prefix.
    let mut pl = PromptLookup::new(true);
    pl.observe_slice(&[1, 2, 3, 4, 10, 11, 12, 99, 2, 3, 4]);
    let lk = pl.draft_observed_with_meta(None, DEFAULT_TILE8_MAX_DRAFT);
    assert_eq!(lk.matched_ngram, 3);
    assert_eq!(lk.tokens, vec![10, 11, 12, 99, 2, 3, 4]);

    let short_hit = PromptLookupDraft {
        tokens: vec![10, 11],
        matched_ngram: 3,
        is_exact_span: false,
    };
    let neural_toks = vec![10, 11, 20, 21, 22];
    let neural_logits: Vec<Vec<f32>> = (0..5).map(|i| vec![i as f32; 4]).collect();
    let (toks, logits, used_lk) = resolve_hybrid_lookup_and_neural(
        &PromptLookup::new(true),
        &short_hit,
        &neural_toks,
        Some(&neural_logits),
        DEFAULT_TILE8_MAX_DRAFT,
        true,
    );
    assert!(
        used_lk,
        "prefix-agreed short hit should count as stitched lookup"
    );
    assert_eq!(toks, vec![10, 11, 20, 21, 22]);
    assert_eq!(logits.as_ref().map(Vec::len), Some(5));

    // 3. Adaptive DSpark `T_TILE=8` confidence-gated stopping (< 0.35) and extension (> 0.85 -> K=6).
    let mut low_conf = DSparkDraftOutput {
        tokens: vec![1, 2, 3, 4, 5],
        logits: vec![vec![0.0]; 5],
        confidence: vec![0.0; 5],
        top1_probs: vec![0.90, 0.72, 0.28, 0.15, 0.10],
        top2_tokens: vec![11, 12, 13, 14, 15],
        top2_probs: vec![0.05, 0.20, 0.25, 0.12, 0.08],
    };
    let next_k_low = apply_dspark_adaptive_tile8(
        &mut low_conf,
        5,
        DEFAULT_TILE8_MAX_DRAFT,
        DSPARK_ADAPTIVE_STOP_PROB,
        DSPARK_ADAPTIVE_EXTEND_PROB,
    );
    assert_eq!(low_conf.tokens, vec![1, 2]);
    assert_eq!(low_conf.logits.len(), 2);
    assert_eq!(next_k_low, 5);

    let mut high_conf = DSparkDraftOutput {
        tokens: vec![1, 2, 3, 4, 5],
        logits: vec![vec![0.0]; 5],
        confidence: vec![2.0; 5],
        top1_probs: vec![0.95, 0.93, 0.91, 0.90, 0.89],
        top2_tokens: vec![21, 22, 23, 24, 25],
        top2_probs: vec![0.02, 0.03, 0.04, 0.04, 0.05],
    };
    let next_k_high = apply_dspark_adaptive_tile8(
        &mut high_conf,
        5,
        DEFAULT_TILE8_MAX_DRAFT,
        DSPARK_ADAPTIVE_STOP_PROB,
        DSPARK_ADAPTIVE_EXTEND_PROB,
    );
    assert_eq!(high_conf.tokens.len(), 5);
    assert_eq!(next_k_high, DSPARK_ADAPTIVE_MAX_K);

    // 3b. Metal cost-benefit adaptive controller trims low-confidence prose tail while keeping
    //     >= 1 draft token, and extends high-confidence runs toward DEFAULT_TILE8_MAX_DRAFT.
    let mut metal_low = crate::dsv41::DSparkDraftOutput {
        tokens: vec![1, 2, 3, 4],
        logits: Vec::new(),
        confidence: vec![0.5; 4],
        top1_probs: vec![0.65, 0.45, 0.20, 0.15],
        top2_tokens: vec![11, 12, 13, 14],
        top2_probs: vec![0.10; 4],
    };
    let m_low_next =
        crate::dsv41::spec::apply_dspark_metal_adaptive(&mut metal_low, 4, DEFAULT_TILE8_MAX_DRAFT);
    assert!((1..=2).contains(&metal_low.tokens.len()));
    assert!((2..=4).contains(&m_low_next));

    let mut metal_high = crate::dsv41::DSparkDraftOutput {
        tokens: vec![1, 2, 3, 4, 5],
        logits: Vec::new(),
        confidence: vec![2.0; 5],
        top1_probs: vec![0.95, 0.93, 0.91, 0.90, 0.89],
        top2_tokens: vec![21, 22, 23, 24, 25],
        top2_probs: vec![0.02; 5],
    };
    let m_high_next = crate::dsv41::spec::apply_dspark_metal_adaptive(
        &mut metal_high,
        5,
        DEFAULT_TILE8_MAX_DRAFT,
    );
    assert_eq!(metal_high.tokens.len(), 5);
    assert_eq!(m_high_next, 6);

    // 3c. Steep S=12 pair-LUT marginal cost (`0.25`) drops to k=0 when slot 0 cannot clear
    //     break-even over sunk draft cost.
    let mut metal_s12_skip = crate::dsv41::DSparkDraftOutput {
        tokens: vec![1, 2, 3, 4],
        logits: Vec::new(),
        confidence: vec![0.1; 4],
        top1_probs: vec![0.12, 0.10, 0.08, 0.05],
        top2_tokens: vec![11, 12, 13, 14],
        top2_probs: vec![0.08; 4],
    };
    let _ = crate::dsv41::spec::apply_dspark_metal_adaptive_with_cost(
        &mut metal_s12_skip,
        4,
        DEFAULT_TILE8_MAX_DRAFT,
        0.25,
    );
    assert_eq!(metal_s12_skip.tokens.len(), 0);

    // 3d. Cascade online utility controller converges to live verify slope & rejects spikes.
    let mut cascade = crate::dsv41::spec::CascadeSpecController::new_with_enabled(true, 0.14, 0.11);
    cascade.observe_verify(23.0, 1);
    for _ in 0..8 {
        cascade.observe_draft(4.6);
        cascade.observe_verify(53.0, 6); // true slope = (53-23)/5 = 6.0 ms/tok -> 0.261x
    }
    cascade.observe_verify(500.0, 6); // cold page-in outlier spike must be ignored
    let (eff_draft, eff_marg) = cascade.effective_costs();
    assert!(
        (0.17..=0.23).contains(&eff_draft),
        "expected draft ratio ~0.20, got {eff_draft}"
    );
    assert!(
        (0.23..=0.30).contains(&eff_marg),
        "expected marginal cost ~0.26, got {eff_marg}"
    );

    // 4. End-to-end CPU exact greedy parity across all T_TILE=8 modes including K=1..7 PromptLookup.
    let cfg = Dsv41Config::synthetic_small();
    let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 9191));
    let engine = Arc::new(Dsv41CpuEngine::new(Arc::clone(&weights)).expect("cpu engine"));
    let dfly_cfg = Dfly2Config::synthetic_for_target(&cfg, vec![4, 5]);
    let dfly_weights = Dfly2Weights::new_synthetic(&dfly_cfg, 9192);
    let prompt = vec![0u32, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4];
    let n_gen = 16usize;

    let mut plain = Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::None).unwrap();
    let ref_toks = plain.generate(&prompt, n_gen).unwrap();

    for mode in [
        Dsv41SpecMode::PromptLookup,
        Dsv41SpecMode::DSpark,
        Dsv41SpecMode::DSparkWithLookup,
        Dsv41SpecMode::DFly2,
        Dsv41SpecMode::DFly2WithLookup,
    ] {
        let mut sess = Dsv41SpecSession::new(Arc::clone(&engine), mode).unwrap();
        if matches!(mode, Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup) {
            let dr = Dfly2Drafter::new(Arc::clone(&weights), dfly_weights.clone()).unwrap();
            sess = sess.with_dfly2(dr);
        }
        let got = sess.generate(&prompt, n_gen).unwrap();
        assert_eq!(got, ref_toks, "CPU mode {mode:?} diverged from Plain!");
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Tests CUDA Graph bit-exact decode, verify, PP, and reload parity end-to-end."
)]
fn dsv41_cuda_graph_bit_exact_decode_verify_pp_and_reload() {
    use crate::dsv41::{Dsv41CudaEngine, Dsv41CudaSpecSession};

    let cfg = Dsv41Config::synthetic_small();
    let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 9291));
    let engine = Arc::new(Dsv41CudaEngine::new(Arc::clone(&weights), 0).expect("cuda engine"));
    let opts_full = Dsv41CaptureOpts {
        full_logits: true,
        capture_dspark_hidden: true,
        dflash_tap_layers: Vec::new(),
        capture_dfly2_target_layers: vec![4, 5],
        record_rollback_snapshot: true,
    };

    // Prefill past `sliding_window` (8) so both per-layer graphs AND steady-state super-segment
    // graphs execute on every subsequent M=1 and M=2..=8 step!
    let prefill_toks: Vec<u32> = (0..12).map(|i| (i * 3) % cfg.vocab_size as u32).collect();
    let mut st_eager = engine.new_state().expect("eager state");
    let mut st_graph = engine.new_state().expect("graph state");
    st_eager.set_cuda_graph_enabled(false);
    st_graph.set_cuda_graph_enabled(true);

    let out_e0 = engine
        .forward_tokens_cuda(&mut st_eager, &prefill_toks, 0, &opts_full)
        .expect("eager prefill");
    let out_g0 = engine
        .forward_tokens_cuda(&mut st_graph, &prefill_toks, 0, &opts_full)
        .expect("graph prefill");
    let prefill_diff = out_e0
        .logits
        .as_ref()
        .unwrap()
        .iter()
        .zip(out_g0.logits.as_ref().unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(prefill_diff, 0.0, "prefill logits diff {prefill_diff}");

    // 1. Multi-step M=1 plain decode (exercises both capture and replay of M=1 graphs).
    let mut max_diff_all = 0.0f32;
    for step in 0..6usize {
        let pos = st_eager.seq_len;
        let tok = [(step as u32 * 5 + 1) % cfg.vocab_size as u32];
        let oe = engine
            .forward_tokens_cuda(&mut st_eager, &tok, pos, &opts_full)
            .expect("eager M=1");
        let og = engine
            .forward_tokens_cuda(&mut st_graph, &tok, pos, &opts_full)
            .expect("graph M=1");
        let md = oe
            .logits
            .as_ref()
            .unwrap()
            .iter()
            .zip(og.logits.as_ref().unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        max_diff_all = max_diff_all.max(md);
        assert_eq!(
            md, 0.0,
            "M=1 step {step} CUDA Graph vs Eager max_abs_diff={md} != 0.0"
        );
    }

    // 2. Multi-step M=2..=8 speculative verify + rollback (exercises ring-wrapped M=2..=8 graphs!).
    for m in 2..=8usize {
        let pos = st_eager.seq_len;
        let toks: Vec<u32> = (0..m)
            .map(|k| ((pos + k * 7) % cfg.vocab_size) as u32)
            .collect();
        // Run twice per M (capture on pass 1, rollback, replay on pass 2) to verify both capture & replay!
        for pass in 0..2 {
            let oe = engine
                .forward_tokens_cuda(&mut st_eager, &toks, pos, &opts_full)
                .expect("eager verify");
            let og = engine
                .forward_tokens_cuda(&mut st_graph, &toks, pos, &opts_full)
                .expect("graph verify");
            let md = oe
                .logits
                .as_ref()
                .unwrap()
                .iter()
                .zip(og.logits.as_ref().unwrap())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            max_diff_all = max_diff_all.max(md);
            assert_eq!(
                md, 0.0,
                "M={m} pass={pass} CUDA Graph vs Eager max_abs_diff={md} != 0.0"
            );
            let keep = if pass == 0 { 0 } else { (m / 2).max(1) };
            st_eager.rollback_to(pos + keep).expect("eager rollback");
            st_graph.rollback_to(pos + keep).expect("graph rollback");
        }
    }

    let gstats_before_reload = st_graph.cuda_graph_stats();
    assert!(
        gstats_before_reload.num_graphs > 0,
        "expected captured CUDA graphs, got {gstats_before_reload:?}"
    );
    assert!(
        gstats_before_reload.super_segment_graphs > 0,
        "expected super-segment CUDA graphs, got {gstats_before_reload:?}"
    );
    assert!(
        gstats_before_reload.graph_launches > gstats_before_reload.graph_captures,
        "expected graph replays > captures, got {gstats_before_reload:?}"
    );

    // 3. `reload_kernels` MUST invalidate cached graphs and cleanly re-capture bit-exact graphs!
    engine.reload_kernels_shared(None).expect("reload_kernels");
    let pos_post = st_eager.seq_len;
    let tok_post = [7u32 % cfg.vocab_size as u32];
    let oe_post = engine
        .forward_tokens_cuda(&mut st_eager, &tok_post, pos_post, &opts_full)
        .expect("eager post-reload");
    let og_post = engine
        .forward_tokens_cuda(&mut st_graph, &tok_post, pos_post, &opts_full)
        .expect("graph post-reload");
    let md_post = oe_post
        .logits
        .as_ref()
        .unwrap()
        .iter()
        .zip(og_post.logits.as_ref().unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(md_post, 0.0, "post-reload max_abs_diff={md_post} != 0.0");
    let gstats_after_reload = st_graph.cuda_graph_stats();
    assert!(
        gstats_after_reload.graph_captures > gstats_before_reload.graph_captures,
        "reload_kernels must invalidate and re-capture CUDA graphs! before={gstats_before_reload:?} after={gstats_after_reload:?}"
    );

    // 4. 2-Stage Pipeline Parallelism (Stage 0 + Stage 1) CUDA Graph OFF vs ON bit-exact parity!
    let w_s0 = Arc::new(weights.slice_stage(0, 4).expect("stage 0 slice"));
    let w_s1 = Arc::new(
        weights
            .slice_stage(4, cfg.num_hidden_layers)
            .expect("stage 1 slice"),
    );
    let eng_s0 = Dsv41CudaEngine::new(w_s0, 0).expect("cuda s0");
    let eng_s1 = Dsv41CudaEngine::new(w_s1, 0).expect("cuda s1");
    let mut s0_e = eng_s0.new_state().unwrap();
    let mut s1_e = eng_s1.new_state().unwrap();
    let mut s0_g = eng_s0.new_state().unwrap();
    let mut s1_g = eng_s1.new_state().unwrap();
    s0_e.set_cuda_graph_enabled(false);
    s1_e.set_cuda_graph_enabled(false);
    s0_g.set_cuda_graph_enabled(true);
    s1_g.set_cuda_graph_enabled(true);
    let pp_opts = Dsv41CaptureOpts {
        full_logits: true,
        record_rollback_snapshot: false,
        ..Dsv41CaptureOpts::default()
    };
    let b_e0 = eng_s0
        .forward_stage_cuda(&mut s0_e, Some(&prefill_toks), None, 0, &pp_opts)
        .unwrap();
    let _ = eng_s1
        .forward_stage_cuda(
            &mut s1_e,
            Some(&prefill_toks),
            Some(&b_e0.boundary),
            0,
            &pp_opts,
        )
        .unwrap();
    let b_g0 = eng_s0
        .forward_stage_cuda(&mut s0_g, Some(&prefill_toks), None, 0, &pp_opts)
        .unwrap();
    let _ = eng_s1
        .forward_stage_cuda(
            &mut s1_g,
            Some(&prefill_toks),
            Some(&b_g0.boundary),
            0,
            &pp_opts,
        )
        .unwrap();
    for chunk in [&[3u32][..], &[4u32, 5, 6, 7, 8, 9][..]] {
        let pos = s0_e.seq_len;
        let be = eng_s0
            .forward_stage_cuda(&mut s0_e, Some(chunk), None, pos, &pp_opts)
            .unwrap();
        let oe = eng_s1
            .forward_stage_cuda(&mut s1_e, Some(chunk), Some(&be.boundary), pos, &pp_opts)
            .unwrap();
        let bg = eng_s0
            .forward_stage_cuda(&mut s0_g, Some(chunk), None, pos, &pp_opts)
            .unwrap();
        let og = eng_s1
            .forward_stage_cuda(&mut s1_g, Some(chunk), Some(&bg.boundary), pos, &pp_opts)
            .unwrap();
        let md = oe
            .logits
            .as_ref()
            .unwrap()
            .iter()
            .zip(og.logits.as_ref().unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            md,
            0.0,
            "2-stage PP M={} max_abs_diff={md} != 0.0",
            chunk.len()
        );
    }
    assert!(s0_g.cuda_graph_stats().num_graphs > 0);
    assert!(s1_g.cuda_graph_stats().num_graphs > 0);

    // 5. End-to-end GPU SpecSession across all T_TILE=8 modes (Graph ON == Graph OFF == Plain!).
    let dfly_cfg = Dfly2Config::synthetic_for_target(&cfg, vec![4, 5]);
    let dfly_weights = Dfly2Weights::new_synthetic(&dfly_cfg, 9292);
    let mut plain_off =
        Dsv41CudaSpecSession::new(Arc::clone(&engine), Dsv41SpecMode::None).unwrap();
    plain_off.set_cuda_graph_enabled(false);
    let ref_toks = plain_off.generate(&prefill_toks, 16).unwrap();

    for mode in [
        Dsv41SpecMode::None,
        Dsv41SpecMode::PromptLookup,
        Dsv41SpecMode::DSpark,
        Dsv41SpecMode::DSparkWithLookup,
        Dsv41SpecMode::DFly2,
        Dsv41SpecMode::DFly2WithLookup,
    ] {
        let mut sess = Dsv41CudaSpecSession::new(Arc::clone(&engine), mode).unwrap();
        if matches!(mode, Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup) {
            sess = sess.with_cuda_dfly2(&dfly_weights).unwrap();
        }
        sess.set_cuda_graph_enabled(true);
        let toks = sess.generate(&prefill_toks, 16).unwrap();
        assert_eq!(
            toks, ref_toks,
            "CUDA Graph ON spec mode {mode:?} diverged from eager Plain!"
        );
        assert!(
            sess.cuda_graph_stats().graph_launches > 0,
            "expected CUDA graph launches in mode {mode:?}"
        );
    }

    eprintln!(
        "[dsv41_cuda_graph_bit_exact_decode_verify_pp_and_reload] PASS: max_abs_diff={max_diff_all:.6}, graphs={} (super_seg={}), nodes={}, launches={}, replayed_nodes={}",
        gstats_before_reload.num_graphs,
        gstats_before_reload.super_segment_graphs,
        gstats_before_reload.total_captured_nodes,
        gstats_before_reload.graph_launches,
        gstats_before_reload.nodes_replayed
    );
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Benchmarks CUDA Graph vs eager A/B latency on RTX 5090 across decode and verify."
)]
fn dsv41_cuda_graph_ab_latency_rtx5090() {
    use crate::dsv41::Dsv41CudaEngine;
    use std::time::Instant;

    // 20-layer Stage-1-shaped DeepSeek-V4.1 topology (5 index sources + 15 follower layers in
    // 5 super-segments of 3 layers each -> ~1,000+ eager kernel launches per verify step!).
    let mut cfg = Dsv41Config::synthetic_small();
    cfg.num_hidden_layers = 20;
    cfg.sliding_window = 16;
    cfg.compress_ratios = vec![1; 20];
    cfg.kv_source_layer_ids = vec![0];
    cfg.index_source_layer_ids = vec![0, 4, 8, 12, 16];
    cfg.candidate_source_layer_id = None;
    cfg.engram_layer_ids.clear();
    cfg.dspark_target_layer_ids = vec![0, 10, 19];

    let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 9393));
    let engine = Dsv41CudaEngine::new(weights, 0).expect("20-layer cuda engine");
    let opts_m1 = Dsv41CaptureOpts {
        full_logits: false,
        record_rollback_snapshot: false,
        ..Dsv41CaptureOpts::default()
    };
    let opts_m6 = Dsv41CaptureOpts {
        full_logits: true,
        record_rollback_snapshot: true,
        ..Dsv41CaptureOpts::default()
    };
    let prompt: Vec<u32> = (0..20).map(|i| (i * 5) % cfg.vocab_size as u32).collect();

    let mut st_off = engine.new_state().unwrap();
    let mut st_on = engine.new_state().unwrap();
    st_off.set_cuda_graph_enabled(false);
    st_on.set_cuda_graph_enabled(true);

    // Prefill + 2 warmup steps so graphs are captured & uploaded before timed window.
    let _ = engine
        .forward_tokens_cuda(&mut st_off, &prompt, 0, &opts_m1)
        .unwrap();
    let _ = engine
        .forward_tokens_cuda(&mut st_on, &prompt, 0, &opts_m1)
        .unwrap();
    for w in 0..2u32 {
        let p = st_off.seq_len;
        let _ = engine
            .forward_tokens_cuda(&mut st_off, &[w], p, &opts_m1)
            .unwrap();
        let _ = engine
            .forward_tokens_cuda(&mut st_on, &[w], p, &opts_m1)
            .unwrap();
    }
    engine.gpu().stream().synchronize().unwrap();

    // Timed M=1 decode (24 steps) — A/B OFF vs ON + bit-exact check.
    let n_m1 = 24usize;
    let base_m1_pos = st_off.seq_len;
    let mut logits_off_m1 = Vec::new();
    let t0 = Instant::now();
    for s in 0..n_m1 {
        let tok = [(s as u32 + 3) % cfg.vocab_size as u32];
        let o = engine
            .forward_tokens_cuda(&mut st_off, &tok, base_m1_pos + s, &opts_m1)
            .unwrap();
        if s + 1 == n_m1 {
            logits_off_m1 = o.logits.unwrap();
        }
    }
    engine.gpu().stream().synchronize().unwrap();
    let eager_m1_ms = (t0.elapsed().as_secs_f64() * 1e3) / (n_m1 as f64);

    let mut logits_on_m1 = Vec::new();
    let t1 = Instant::now();
    for s in 0..n_m1 {
        let tok = [(s as u32 + 3) % cfg.vocab_size as u32];
        let o = engine
            .forward_tokens_cuda(&mut st_on, &tok, base_m1_pos + s, &opts_m1)
            .unwrap();
        if s + 1 == n_m1 {
            logits_on_m1 = o.logits.unwrap();
        }
    }
    engine.gpu().stream().synchronize().unwrap();
    let graph_m1_ms = (t1.elapsed().as_secs_f64() * 1e3) / (n_m1 as f64);
    let diff_m1 = logits_off_m1
        .iter()
        .zip(&logits_on_m1)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(diff_m1, 0.0, "M=1 A/B diff={diff_m1}");

    // Warmup M=6 verify once, then time 12 verify steps (M=6).
    let vtoks = [1u32, 2, 3, 4, 5, 6];
    let p_warm = st_off.seq_len;
    let _ = engine
        .forward_tokens_cuda(&mut st_off, &vtoks, p_warm, &opts_m6)
        .unwrap();
    let _ = engine
        .forward_tokens_cuda(&mut st_on, &vtoks, p_warm, &opts_m6)
        .unwrap();
    st_off.rollback_to(p_warm).unwrap();
    st_on.rollback_to(p_warm).unwrap();
    engine.gpu().stream().synchronize().unwrap();

    let n_m6 = 12usize;
    let mut logits_off_m6 = Vec::new();
    let t2 = Instant::now();
    for s in 0..n_m6 {
        let pos = st_off.seq_len;
        let o = engine
            .forward_tokens_cuda(&mut st_off, &vtoks, pos, &opts_m6)
            .unwrap();
        if s + 1 == n_m6 {
            logits_off_m6 = o.logits.unwrap();
        }
        st_off.rollback_to(pos + 2).unwrap();
    }
    engine.gpu().stream().synchronize().unwrap();
    let eager_m6_ms = (t2.elapsed().as_secs_f64() * 1e3) / (n_m6 as f64);

    let mut logits_on_m6 = Vec::new();
    let t3 = Instant::now();
    for s in 0..n_m6 {
        let pos = st_on.seq_len;
        let o = engine
            .forward_tokens_cuda(&mut st_on, &vtoks, pos, &opts_m6)
            .unwrap();
        if s + 1 == n_m6 {
            logits_on_m6 = o.logits.unwrap();
        }
        st_on.rollback_to(pos + 2).unwrap();
    }
    engine.gpu().stream().synchronize().unwrap();
    let graph_m6_ms = (t3.elapsed().as_secs_f64() * 1e3) / (n_m6 as f64);
    let diff_m6 = logits_off_m6
        .iter()
        .zip(&logits_on_m6)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(diff_m6, 0.0, "M=6 A/B diff={diff_m6}");

    let gs = st_on.cuda_graph_stats();
    eprintln!(
        "[dsv41_cuda_graph_ab_latency_rtx5090] 20-layer A/B PASS:\n  \
         M=1 decode: Eager={eager_m1_ms:.3} ms/step vs Graph={graph_m1_ms:.3} ms/step ({:.2}x) max_abs_diff={diff_m1:.6}\n  \
         M=6 verify: Eager={eager_m6_ms:.3} ms/step vs Graph={graph_m6_ms:.3} ms/step ({:.2}x) max_abs_diff={diff_m6:.6}\n  \
         Graphs: cached={} (super_seg={}), captured_nodes={}, launches={}, nodes_replayed={}",
        eager_m1_ms / graph_m1_ms.max(1e-6),
        eager_m6_ms / graph_m6_ms.max(1e-6),
        gs.num_graphs,
        gs.super_segment_graphs,
        gs.total_captured_nodes,
        gs.graph_launches,
        gs.nodes_replayed
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Tests burst K=16 lookup, tree branch selection, and relaxed verification policy on CPU."
)]
fn dsv41_burst_k16_lookup_tree_select_and_relaxed_policy_cpu() {
    use crate::dsv41::{
        DSparkDraftOutput, DSparkTreeBranch, Dsv41VerifyPolicy, select_dspark_tree_branch,
        verify_relaxed_acceptance,
    };
    use siphon::SamplingParams;

    // 1. Unit test: `select_dspark_tree_branch` picks the single lowest-margin uncertain slot
    //    (`top1_prob < 0.70 && top2_prob >= 0.15`).
    let d_out = DSparkDraftOutput {
        tokens: vec![10, 20, 30, 40, 50],
        logits: Vec::new(),
        confidence: vec![0.0; 5],
        // Slot 0: confident (0.85 -> skip)
        // Slot 1: uncertain margin = 0.60 - 0.25 = 0.35
        // Slot 2: uncertain margin = 0.48 - 0.42 = 0.06  <-- lowest margin!
        // Slot 3: top2 too small (0.10 < 0.15 -> skip)
        // Slot 4: uncertain margin = 0.55 - 0.30 = 0.25
        top1_probs: vec![0.85, 0.60, 0.48, 0.65, 0.55],
        top2_tokens: vec![11, 21, 31, 41, 51],
        top2_probs: vec![0.10, 0.25, 0.42, 0.10, 0.30],
    };
    assert_eq!(
        select_dspark_tree_branch(&d_out, 5),
        Some(DSparkTreeBranch {
            slot: 2,
            alt_token: 31
        })
    );
    let confident = DSparkDraftOutput {
        tokens: vec![10, 20],
        logits: Vec::new(),
        confidence: vec![2.0; 2],
        top1_probs: vec![0.91, 0.75],
        top2_tokens: vec![11, 21],
        top2_probs: vec![0.05, 0.20],
    };
    assert_eq!(select_dspark_tree_branch(&confident, 2), None);

    // 2. Unit test: opt-in `verify_relaxed_acceptance` (`alpha = 0.60, min_prob = 0.05`).
    //    Slot 0: argmax = 0 (logit 2.0), runner-up = 1 (logit 1.8 -> exp(-0.2) = 0.819 >= 0.60, prob ~0.45 >= 0.05) -> ACCEPTED!
    //    Slot 1: argmax = 2 (logit 4.0), draft = 3 (logit 0.0 -> exp(-4.0) = 0.018 < 0.60) -> REJECTED with corr = 2!
    let vocab = 4usize;
    let target_logits = vec![
        2.0, 1.8, -5.0, -5.0, // slot 0
        -5.0, -5.0, 4.0, 0.0, // slot 1
        0.0, 0.0, 0.0, 5.0, // bonus slot 2
    ];
    let mut rng = 77u64;
    let out_rel = verify_relaxed_acceptance(
        &target_logits,
        vocab,
        &[1, 3],
        0.60,
        0.05,
        &SamplingParams::default(),
        &mut rng,
    );
    assert_eq!(out_rel.accepted_drafts, 1);
    assert_eq!(out_rel.emitted, vec![1, 2]);
    assert_eq!(out_rel.committed_tokens, 2);

    // 3. End-to-end CPU tests: `K = 16` PromptLookup burst, `DSparkTree`, `DSparkTreeWithLookup`,
    //    and `Dsv41VerifyPolicy` (`Exact` default == `None`; opt-in `Relaxed`).
    let cfg = Dsv41Config::synthetic_small();
    let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 9494));
    let engine = Arc::new(Dsv41CpuEngine::new(Arc::clone(&weights)).expect("cpu engine"));
    let dfly_cfg = Dfly2Config::synthetic_for_target(&cfg, vec![4, 5]);
    let dfly_weights = Dfly2Weights::new_synthetic(&dfly_cfg, 9495);

    // Construct a prompt where `[span[0..6], first_tok]` appears earlier with 24 continuation
    // tokens so step 1 triggers a guaranteed `>= 6`-gram `K = 16` (`M = 17`) PromptLookup burst!
    let span: Vec<u32> = (10..42).map(|x| x % cfg.vocab_size as u32).collect();
    let mut final_burst_prompt = Vec::new();
    final_burst_prompt.extend_from_slice(&span[..6]);
    final_burst_prompt.push(0); // patched to match exact `first_tok` via fixed-point below
    final_burst_prompt.extend_from_slice(&span[7..31]);
    final_burst_prompt.push(99 % cfg.vocab_size as u32);
    final_burst_prompt.extend_from_slice(&span[..6]);
    let mut p_check = Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::None).unwrap();
    let mut converged = false;
    for _ in 0..8 {
        let ft = p_check.prefill(&final_burst_prompt).unwrap();
        if final_burst_prompt[6] == ft {
            converged = true;
            break;
        }
        final_burst_prompt[6] = ft;
    }
    assert!(
        converged,
        "expected 7-gram burst prompt fixed-point to converge"
    );

    let n_gen = 24usize;
    let mut plain = Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::None).unwrap();
    assert_eq!(plain.verify_policy(), Dsv41VerifyPolicy::Exact);
    let ref_toks = plain.generate(&final_burst_prompt, n_gen).unwrap();

    for mode in [
        Dsv41SpecMode::PromptLookup,
        Dsv41SpecMode::DSpark,
        Dsv41SpecMode::DSparkTree,
        Dsv41SpecMode::DSparkWithLookup,
        Dsv41SpecMode::DSparkTreeWithLookup,
        Dsv41SpecMode::DFly2WithLookup,
    ] {
        let mut sess = Dsv41SpecSession::new(Arc::clone(&engine), mode).unwrap();
        assert_eq!(sess.verify_policy(), Dsv41VerifyPolicy::Exact);
        if matches!(mode, Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup) {
            let dr = Dfly2Drafter::new(Arc::clone(&weights), dfly_weights.clone()).unwrap();
            sess = sess.with_dfly2(dr);
        }
        let got = sess.generate(&final_burst_prompt, n_gen).unwrap();
        assert_eq!(got, ref_toks, "CPU mode {mode:?} diverged from Plain!");
        if mode.uses_lookup() {
            assert!(
                sess.stats().lookup_bursts > 0,
                "expected >= 1 K=16 PromptLookup burst in CPU mode {mode:?}, got {:?}",
                sess.stats()
            );
        }
    }

    // Opt-in Relaxed policy runs cleanly without altering Exact default.
    let mut rel_sess = Dsv41SpecSession::new(Arc::clone(&engine), Dsv41SpecMode::DSpark).unwrap();
    rel_sess.set_verify_policy(Dsv41VerifyPolicy::RELAXED_DEFAULT);
    assert_eq!(
        rel_sess.verify_policy(),
        Dsv41VerifyPolicy::Relaxed {
            alpha: 0.60,
            min_prob: 0.05
        }
    );
    let relaxed_toks = rel_sess.generate(&final_burst_prompt, 12).unwrap();
    assert_eq!(relaxed_toks.len(), 12);
    rel_sess.set_verify_policy(Dsv41VerifyPolicy::Exact);
    assert_eq!(
        rel_sess.generate(&final_burst_prompt, 12).unwrap(),
        ref_toks[..12]
    );
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Tests CUDA 2-branch tree verification, K=16 burst decode, and relaxed acceptance."
)]
fn dsv41_cuda_tree_burst_k16_and_relaxed_verify() {
    use crate::dsv41::{
        Dsv41CudaEngine, Dsv41CudaOptions, Dsv41CudaSpecSession, Dsv41VerifyPolicy,
    };

    let cfg = Dsv41Config::synthetic_small();
    let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 9595));

    // 1. Direct single-pass GPU 2-branch tree verification bit-exact check vs isolated 2-pass
    //    reference across BOTH BF16 KV and NVFP4 KV, AND across `b = 0` (even/odd r=2) & `b = 2`,
    //    including full SWA wrap, r=2 compressor, r=1 compressor, candidate blocks, and Engram!
    let opts_full = Dsv41CaptureOpts {
        full_logits: true,
        capture_dspark_hidden: true,
        dflash_tap_layers: Vec::new(),
        capture_dfly2_target_layers: Vec::new(),
        record_rollback_snapshot: true,
    };
    let prefill: Vec<u32> = (0..13)
        .map(|i| ((i * 5 + 1) % cfg.vocab_size) as u32)
        .collect();
    let primary_chain = [7u32, 11, 13, 17, 19, 23]; // anchor + K=5 drafts
    let alt_tok = 41u32;
    let followup = [29u32, 31, 37];

    for kv_nvfp4 in [false, true] {
        let mut cuda_opts = Dsv41CudaOptions::for_config(&cfg);
        cuda_opts.kv_nvfp4 = kv_nvfp4;
        let engine = Arc::new(
            Dsv41CudaEngine::new_with_options(Arc::clone(&weights), 0, cuda_opts)
                .expect("cuda engine"),
        );

        for branch_slot in [0usize, 2usize] {
            let mut st_tree = engine.new_state().unwrap();
            let mut st_ref = engine.new_state().unwrap();
            let _ = engine
                .forward_tokens_cuda(&mut st_tree, &prefill, 0, &opts_full)
                .unwrap();
            let _ = engine
                .forward_tokens_cuda(&mut st_ref, &prefill, 0, &opts_full)
                .unwrap();

            let start_pos = st_tree.seq_len;
            let mut tree_ids = primary_chain.to_vec();
            tree_ids.push(alt_tok);
            let out_tree = engine
                .forward_tokens_tree_cuda(
                    &mut st_tree,
                    &tree_ids,
                    start_pos,
                    branch_slot,
                    &opts_full,
                )
                .unwrap();

            // Reference pass 1: linear primary chain.
            let out_ref_primary = engine
                .forward_tokens_cuda(&mut st_ref, &primary_chain, start_pos, &opts_full)
                .unwrap();
            let vocab = cfg.vocab_size;
            let tree_logits = out_tree.logits.as_ref().unwrap();
            let ref_primary_logits = out_ref_primary.logits.as_ref().unwrap();
            let primary_diff = tree_logits[..primary_chain.len() * vocab]
                .iter()
                .zip(ref_primary_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(
                primary_diff, 0.0,
                "kv_nvfp4={kv_nvfp4} b={branch_slot}: primary chain logits diff={primary_diff} != 0.0"
            );

            // Reference pass 2: rollback to `start_pos + branch_slot + 1` and run `[alt_tok]` in isolation!
            let alt_pos = start_pos + branch_slot + 1;
            st_ref.rollback_to(alt_pos).unwrap();
            let out_ref_alt = engine
                .forward_tokens_cuda(&mut st_ref, &[alt_tok], alt_pos, &opts_full)
                .unwrap();
            let alt_logits_tree = &tree_logits[primary_chain.len() * vocab..];
            let alt_logits_ref = out_ref_alt.logits.as_ref().unwrap();
            let alt_diff = alt_logits_tree
                .iter()
                .zip(alt_logits_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(
                alt_diff, 0.0,
                "kv_nvfp4={kv_nvfp4} b={branch_slot}: alt branch logits diff={alt_diff} != 0.0 (cross-branch bleed!)"
            );

            // Verify `commit_alt_branch()` patches SWA/Compressor/Indexer/Engram 100% bit-exact!
            st_tree.commit_alt_branch().unwrap();
            assert_eq!(st_tree.seq_len, st_ref.seq_len);
            let next_pos = st_tree.seq_len;
            let out_tree_next = engine
                .forward_tokens_cuda(&mut st_tree, &followup, next_pos, &opts_full)
                .unwrap();
            let out_ref_next = engine
                .forward_tokens_cuda(&mut st_ref, &followup, next_pos, &opts_full)
                .unwrap();
            let next_diff = out_tree_next
                .logits
                .as_ref()
                .unwrap()
                .iter()
                .zip(out_ref_next.logits.as_ref().unwrap().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(
                next_diff, 0.0,
                "kv_nvfp4={kv_nvfp4} b={branch_slot}: post-commit_alt_branch followup diff={next_diff} != 0.0"
            );
        }
    }

    // 2. End-to-end CUDA SpecSession: `DSparkTree`, `DSparkTreeWithLookup`, dynamic `K = 16`
    //    (`M = 17`) `PromptLookup` burst with CUDA Graphs ON, and opt-in `Relaxed` policy!
    let engine = Arc::new(Dsv41CudaEngine::new(Arc::clone(&weights), 0).expect("cuda engine"));
    let mut plain = Dsv41CudaSpecSession::new(Arc::clone(&engine), Dsv41SpecMode::None).unwrap();
    plain.set_cuda_graph_enabled(true);
    let base_prompt: Vec<u32> = (0..28)
        .map(|i| ((i * 3 + 2) % cfg.vocab_size) as u32)
        .collect();
    let ref_base = plain.generate(&base_prompt, 24).unwrap();

    // Build a prompt where `[base[6..12], first_tok]` appears earlier with 18 continuation tokens
    // so step 1 triggers a guaranteed `>= 6`-gram `K = 16` (`M = 17`) PromptLookup burst on GPU!
    let mut m17_prompt = Vec::new();
    m17_prompt.extend_from_slice(&base_prompt[6..12]);
    m17_prompt.push(0);
    for k in 0..18u32 {
        m17_prompt.push((k * 5 + 3) % cfg.vocab_size as u32);
    }
    m17_prompt.push(121 % cfg.vocab_size as u32);
    m17_prompt.extend_from_slice(&base_prompt[6..12]);
    let mut probe = Dsv41CudaSpecSession::new(Arc::clone(&engine), Dsv41SpecMode::None).unwrap();
    let mut m17_converged = false;
    for _ in 0..8 {
        let ft = probe.prefill(&m17_prompt).unwrap();
        if m17_prompt[6] == ft {
            m17_converged = true;
            break;
        }
        m17_prompt[6] = ft;
    }
    assert!(
        m17_converged,
        "expected CUDA 7-gram burst prompt fixed-point to converge"
    );
    let _ = ref_base;
    let ref_m17 = plain.generate(&m17_prompt, 24).unwrap();

    // Test direct M=17 eager verify + rollback with CUDA Graph ON!
    {
        let mut st_g = engine.new_state().unwrap();
        let mut st_e = engine.new_state().unwrap();
        st_g.set_cuda_graph_enabled(true);
        st_e.set_cuda_graph_enabled(false);
        let _ = engine
            .forward_tokens_cuda(&mut st_g, &m17_prompt, 0, &opts_full)
            .unwrap();
        let _ = engine
            .forward_tokens_cuda(&mut st_e, &m17_prompt, 0, &opts_full)
            .unwrap();
        // Run M=1 (captures M=1 graphs), then M=17 burst (eager, zero realloc/OOB), then M=1 again!
        let pos0 = st_g.seq_len;
        let _ = engine
            .forward_tokens_cuda(&mut st_g, &[1], pos0, &opts_full)
            .unwrap();
        let _ = engine
            .forward_tokens_cuda(&mut st_e, &[1], pos0, &opts_full)
            .unwrap();
        let m17_toks: Vec<u32> = (0..17)
            .map(|i| (i * 7 + 1) % cfg.vocab_size as u32)
            .collect();
        let pos1 = st_g.seq_len;
        let og17 = engine
            .forward_tokens_cuda(&mut st_g, &m17_toks, pos1, &opts_full)
            .unwrap();
        let oe17 = engine
            .forward_tokens_cuda(&mut st_e, &m17_toks, pos1, &opts_full)
            .unwrap();
        let diff17 = og17
            .logits
            .as_ref()
            .unwrap()
            .iter()
            .zip(oe17.logits.as_ref().unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(diff17, 0.0, "M=17 burst forward diff={diff17} != 0.0");
        st_g.rollback_to(pos1 + 9).unwrap();
        st_e.rollback_to(pos1 + 9).unwrap();
        let og_after = engine
            .forward_tokens_cuda(&mut st_g, &[5], pos1 + 9, &opts_full)
            .unwrap();
        let oe_after = engine
            .forward_tokens_cuda(&mut st_e, &[5], pos1 + 9, &opts_full)
            .unwrap();
        let diff_after = og_after
            .logits
            .as_ref()
            .unwrap()
            .iter()
            .zip(oe_after.logits.as_ref().unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            diff_after, 0.0,
            "post-M=17 rollback M=1 graph replay diff={diff_after} != 0.0"
        );
    }

    for mode in [
        Dsv41SpecMode::PromptLookup,
        Dsv41SpecMode::DSpark,
        Dsv41SpecMode::DSparkTree,
        Dsv41SpecMode::DSparkWithLookup,
        Dsv41SpecMode::DSparkTreeWithLookup,
    ] {
        let mut sess = Dsv41CudaSpecSession::new(Arc::clone(&engine), mode).unwrap();
        sess.set_cuda_graph_enabled(true);
        assert_eq!(sess.verify_policy(), Dsv41VerifyPolicy::Exact);
        let got = sess.generate(&m17_prompt, 24).unwrap();
        assert_eq!(
            got, ref_m17,
            "CUDA mode {mode:?} diverged from Plain greedy!"
        );
        if mode.uses_lookup() {
            assert!(
                sess.stats().lookup_bursts > 0,
                "expected >= 1 K=16 PromptLookup burst in CUDA mode {mode:?}, got {:?}",
                sess.stats()
            );
        }
    }

    // Opt-in Relaxed policy on CUDA SpecSession.
    let mut rel_cuda =
        Dsv41CudaSpecSession::new(Arc::clone(&engine), Dsv41SpecMode::DSpark).unwrap();
    rel_cuda.set_verify_policy(Dsv41VerifyPolicy::RELAXED_DEFAULT);
    assert_eq!(rel_cuda.verify_policy(), Dsv41VerifyPolicy::RELAXED_DEFAULT);
    let rel_out = rel_cuda.generate(&m17_prompt, 12).unwrap();
    assert_eq!(rel_out.len(), 12);
    rel_cuda.set_verify_policy(Dsv41VerifyPolicy::Exact);
    assert_eq!(rel_cuda.generate(&m17_prompt, 12).unwrap(), ref_m17[..12]);

    eprintln!(
        "[dsv41_cuda_tree_burst_k16_and_relaxed_verify] PASS: 2-branch tree max_abs_diff=0.0 (BF16+NVFP4, b=0&2, commit_alt_branch), M=17 burst diff=0.0, DSparkTree/DSparkTreeWithLookup exact parity, Relaxed policy PASS"
    );
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Tests CUDA DSpark graph capture, INT8 Markov head, and A/B latency end-to-end."
)]
fn dsv41_cuda_dspark_graph_int8_markov_and_ab_latency_rtx5090() {
    use crate::dsv41::{Dsv41CudaDSpark, Dsv41CudaEngine, Dsv41CudaOptions};
    use std::time::Instant;

    // 3 MTP layers (`num_nextn_predict_layers = 3`, `dspark_markov_rank = 256` like real DeepSeek-V4.1!)
    // so odd MTP layer count + full 256-rank Markov head + ~180 eager kernel launches are exercised!
    let mut cfg = Dsv41Config::synthetic_small();
    cfg.num_nextn_predict_layers = 3;
    cfg.compress_ratios = vec![0, 0, 2, 2, 1, 1, 0, 0, 0];
    cfg.dspark_markov_rank = 256;
    cfg.vocab_size = 512;
    cfg.sliding_window = 16;

    let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 9696));
    let engine = Arc::new(Dsv41CudaEngine::new(Arc::clone(&weights), 0).expect("bf16 engine"));
    let opts = Dsv41CaptureOpts {
        full_logits: false,
        capture_dspark_hidden: true,
        ..Dsv41CaptureOpts::default()
    };
    let prompt: Vec<u32> = (0..20)
        .map(|i| ((i * 7 + 1) % cfg.vocab_size) as u32)
        .collect();
    let mut st = engine.new_state().unwrap();
    let _ = engine
        .forward_tokens_cuda(&mut st, &prompt, 0, &opts)
        .unwrap();
    let row_dim = cfg.dspark_target_layer_ids.len() * cfg.hidden_size;
    let last_off = (prompt.len() - 1) * row_dim;
    let tap_row = engine
        .gpu()
        .stream()
        .clone_dtoh(&st.dspark_taps_gpu().slice(last_off..last_off + row_dim))
        .unwrap();
    let anchor_tap_gpu = engine.gpu().stream().clone_htod(&tap_row).unwrap();

    // 1. Bit-exact parity: DSpark Graph OFF vs Graph ON across multiple rounds + `reload_kernels`!
    let mut ds_eager = Dsv41CudaDSpark::new(&engine).expect("dspark eager");
    let mut ds_graph = Dsv41CudaDSpark::new(&engine).expect("dspark graph");
    ds_eager.set_cuda_graph_enabled(false);
    ds_graph.set_cuda_graph_enabled(true);
    ds_eager
        .seed_prefill_gpu(&engine, st.dspark_taps_gpu(), prompt.len())
        .unwrap();
    ds_graph
        .seed_prefill_gpu(&engine, st.dspark_taps_gpu(), prompt.len())
        .unwrap();

    let mut max_abs_diff = 0.0f32;
    let mut rng_e = 1u64;
    let mut rng_g = 1u64;
    for step in 0..8usize {
        let anchor_tok = ((step * 11 + 3) % cfg.vocab_size) as u32;
        let last_pos = prompt.len() - 1 + step;
        let oe = ds_eager
            .draft_block_gpu_with_len(
                &engine,
                anchor_tok,
                &anchor_tap_gpu,
                last_pos,
                5,
                0.0,
                None,
                &mut rng_e,
            )
            .unwrap();
        let og = ds_graph
            .draft_block_gpu_with_len(
                &engine,
                anchor_tok,
                &anchor_tap_gpu,
                last_pos,
                5,
                0.0,
                None,
                &mut rng_g,
            )
            .unwrap();
        assert_eq!(oe.tokens, og.tokens, "step {step} tokens mismatch");
        assert_eq!(
            oe.top2_tokens, og.top2_tokens,
            "step {step} top2_tokens mismatch"
        );
        for (a, b) in oe
            .confidence
            .iter()
            .zip(&og.confidence)
            .chain(oe.top1_probs.iter().zip(&og.top1_probs))
            .chain(oe.top2_probs.iter().zip(&og.top2_probs))
        {
            max_abs_diff = max_abs_diff.max((a - b).abs());
        }
    }
    assert_eq!(
        max_abs_diff, 0.0,
        "Dsv41CudaDSpark Graph vs Eager max_abs_diff={max_abs_diff} != 0.0"
    );
    let gs_before = ds_graph.cuda_graph_stats();
    assert!(
        gs_before.num_graphs >= 1,
        "expected captured DSpark graph: {gs_before:?}"
    );
    assert!(
        gs_before.graph_launches > gs_before.graph_captures,
        "expected DSpark graph replays > captures: {gs_before:?}"
    );

    // Hot-reload kernels must invalidate & re-capture bit-exact DSpark graphs!
    ds_graph.reload_kernels(None).unwrap();
    let oe_post = ds_eager
        .draft_block_gpu_with_len(
            &engine,
            13,
            &anchor_tap_gpu,
            prompt.len() + 7,
            5,
            0.0,
            None,
            &mut rng_e,
        )
        .unwrap();
    let og_post = ds_graph
        .draft_block_gpu_with_len(
            &engine,
            13,
            &anchor_tap_gpu,
            prompt.len() + 7,
            5,
            0.0,
            None,
            &mut rng_g,
        )
        .unwrap();
    assert_eq!(oe_post.tokens, og_post.tokens);
    let gs_after = ds_graph.cuda_graph_stats();
    assert!(
        gs_after.graph_captures > gs_before.graph_captures,
        "reload_kernels must invalidate & re-capture DSpark CUDA graph! before={gs_before:?} after={gs_after:?}"
    );

    // 2. Timed RTX 5090 A/B latency: Eager vs CUDA Graph (`32` rounds, 3 MTP layers + K=5 Markov).
    let n_rounds = 32usize;
    engine.gpu().stream().synchronize().unwrap();
    let t0 = Instant::now();
    for s in 0..n_rounds {
        let _ = ds_eager
            .draft_block_gpu_with_len(
                &engine,
                (s as u32 * 5) % cfg.vocab_size as u32,
                &anchor_tap_gpu,
                prompt.len() + s,
                5,
                0.0,
                None,
                &mut rng_e,
            )
            .unwrap();
    }
    engine.gpu().stream().synchronize().unwrap();
    let eager_ms = (t0.elapsed().as_secs_f64() * 1e3) / (n_rounds as f64);

    let t1 = Instant::now();
    for s in 0..n_rounds {
        let _ = ds_graph
            .draft_block_gpu_with_len(
                &engine,
                (s as u32 * 5) % cfg.vocab_size as u32,
                &anchor_tap_gpu,
                prompt.len() + s,
                5,
                0.0,
                None,
                &mut rng_g,
            )
            .unwrap();
    }
    engine.gpu().stream().synchronize().unwrap();
    let graph_ms = (t1.elapsed().as_secs_f64() * 1e3) / (n_rounds as f64);

    // 3. Optional Row-Wise INT8 `markov_head` (`options.int8_lm_head = true`):
    //    ~2x smaller VRAM + bit-exact Graph ON vs Graph OFF!
    let mut i8_opts = Dsv41CudaOptions::for_config(&cfg);
    i8_opts.int8_lm_head = true;
    let i8_engine =
        Arc::new(Dsv41CudaEngine::new_with_options(Arc::clone(&weights), 0, i8_opts).unwrap());
    let mut ds_i8_eager = Dsv41CudaDSpark::new(&i8_engine).expect("dspark int8 eager");
    let mut ds_i8_graph = Dsv41CudaDSpark::new(&i8_engine).expect("dspark int8 graph");
    assert!(ds_i8_graph.is_markov_head_int8());
    assert!(!ds_graph.is_markov_head_int8());
    assert!(
        ds_i8_graph.markov_head_gpu_bytes() < ds_graph.markov_head_gpu_bytes(),
        "INT8 markov_head ({}) should be smaller than BF16 ({})",
        ds_i8_graph.markov_head_gpu_bytes(),
        ds_graph.markov_head_gpu_bytes()
    );
    ds_i8_eager.set_cuda_graph_enabled(false);
    ds_i8_graph.set_cuda_graph_enabled(true);
    let mut st_i8 = i8_engine.new_state().unwrap();
    let _ = i8_engine
        .forward_tokens_cuda(&mut st_i8, &prompt, 0, &opts)
        .unwrap();
    ds_i8_eager
        .seed_prefill_gpu(&i8_engine, st_i8.dspark_taps_gpu(), prompt.len())
        .unwrap();
    ds_i8_graph
        .seed_prefill_gpu(&i8_engine, st_i8.dspark_taps_gpu(), prompt.len())
        .unwrap();
    let i8_tap_row = i8_engine
        .gpu()
        .stream()
        .clone_dtoh(&st_i8.dspark_taps_gpu().slice(last_off..last_off + row_dim))
        .unwrap();
    let i8_anchor_tap = i8_engine.gpu().stream().clone_htod(&i8_tap_row).unwrap();
    let mut i8_max_diff = 0.0f32;
    for step in 0..4usize {
        let tok = ((step * 13 + 7) % cfg.vocab_size) as u32;
        let oe = ds_i8_eager
            .draft_block_gpu_with_len(
                &i8_engine,
                tok,
                &i8_anchor_tap,
                prompt.len() + step,
                5,
                0.0,
                None,
                &mut rng_e,
            )
            .unwrap();
        let og = ds_i8_graph
            .draft_block_gpu_with_len(
                &i8_engine,
                tok,
                &i8_anchor_tap,
                prompt.len() + step,
                5,
                0.0,
                None,
                &mut rng_g,
            )
            .unwrap();
        assert_eq!(oe.tokens, og.tokens, "INT8 step {step} tokens mismatch");
        assert_eq!(
            oe.top2_tokens, og.top2_tokens,
            "INT8 step {step} top2 mismatch"
        );
        for (a, b) in oe
            .confidence
            .iter()
            .zip(&og.confidence)
            .chain(oe.top1_probs.iter().zip(&og.top1_probs))
            .chain(oe.top2_probs.iter().zip(&og.top2_probs))
        {
            i8_max_diff = i8_max_diff.max((a - b).abs());
        }
    }
    assert_eq!(
        i8_max_diff, 0.0,
        "INT8 DSpark Graph vs Eager diff={i8_max_diff}"
    );

    let gs_final = ds_graph.cuda_graph_stats();
    eprintln!(
        "[dsv41_cuda_dspark_graph_int8_markov_and_ab_latency_rtx5090] 3-MTP DSpark A/B PASS:\n  \
         DSpark K=5 round: Eager={eager_ms:.3} ms/round vs Graph={graph_ms:.3} ms/round ({:.2}x) max_abs_diff={max_abs_diff:.6}\n  \
         INT8 markov_head: {} B vs BF16 {} B ({:.2}x smaller), Graph vs Eager max_abs_diff={i8_max_diff:.6}\n  \
         DSpark Graphs: cached={}, captured_nodes={}, launches={}, nodes_replayed={}",
        eager_ms / graph_ms.max(1e-6),
        ds_i8_graph.markov_head_gpu_bytes(),
        ds_graph.markov_head_gpu_bytes(),
        ds_graph.markov_head_gpu_bytes() as f64 / ds_i8_graph.markov_head_gpu_bytes().max(1) as f64,
        gs_final.num_graphs,
        gs_final.total_captured_nodes,
        gs_final.graph_launches,
        gs_final.nodes_replayed
    );
}

/// Builds a synthetic `vocab_size = 32` model whose target & DSpark argmaxes stay in `{0, 1}`
/// with high softmax confidence (matching `de_bruijn_binary(7, 10)` spans on every round).
/// When `force_high_conf_dspark` is `true`, boosts the shared FFN & output head so BOTH target
/// and DSpark agree with `top1_prob > 0.99` on every slot (exercising pure-DSpark `PipeSpec` hits).
#[expect(
    clippy::too_many_lines,
    reason = "Builds synthetic weights for both standard and high-confidence PipeSpec test modes."
)]
fn build_pipespec_synthetic_weights(
    seed: u64,
    force_high_conf_dspark: bool,
) -> (Dsv41Config, Dsv41ModelWeights) {
    let mut cfg = Dsv41Config::synthetic_small();
    cfg.vocab_size = 32;
    cfg.bos_token_id = 0;
    cfg.eos_token_id = 1;
    cfg.pad_token_id = 0;
    cfg.engram_pad_token_id = 0;
    cfg.image_token_id = 31;
    cfg.dspark_noise_token_id = 30;
    cfg.engram_compressed_vocab_size = 32;
    let mut weights = Dsv41ModelWeights::new_synthetic(&cfg, seed);
    for (li, lw) in weights.layers.iter_mut().enumerate() {
        let ne = lw.ffn.gate_bias.len();
        for (ei, b) in lw.ffn.gate_bias.iter_mut().enumerate() {
            *b += 0.15 * (((li * 3 + ei) % ne) as f32);
        }
    }
    if force_high_conf_dspark {
        let boost_shared_pos_dim0 = |moe: &mut crate::dsv41::Dsv41MoeWeights| {
            // Make shared_w3 == shared_w1 so SwiGLU `silu(z) * z >= 0`, and drive dim 0 positive!
            moe.shared_w3 = moe.shared_w1.clone();
            if let crate::dsv41::Dsv41LinearWeight::Fp32 {
                ref mut data,
                in_dim,
                ..
            } = moe.shared_w2
            {
                for v in data.iter_mut().take(in_dim) {
                    *v = 6.0;
                }
            } else if let crate::dsv41::Dsv41LinearWeight::Bf16 {
                ref mut data,
                in_dim,
                ..
            } = moe.shared_w2
            {
                let b = half::bf16::from_f32(6.0).to_bits();
                for v in data.iter_mut().take(in_dim) {
                    *v = b;
                }
            }
        };
        if let Some(last_layer) = weights.layers.last_mut() {
            boost_shared_pos_dim0(&mut last_layer.ffn);
        }
        if let Some(last_mtp) = weights.mtp.last_mut() {
            boost_shared_pos_dim0(&mut last_mtp.ffn);
            if let Some(ref mut mh) = last_mtp.markov_head {
                match mh.head {
                    crate::dsv41::Dsv41LinearWeight::Fp32 { ref mut data, .. } => data.fill(0.0),
                    crate::dsv41::Dsv41LinearWeight::Bf16 { ref mut data, .. } => data.fill(0),
                    crate::dsv41::Dsv41LinearWeight::Fp8B32Ue8m0 { .. }
                    | crate::dsv41::Dsv41LinearWeight::Nvfp4 { .. } => {}
                }
            }
        }
        if let Some(ref mut norm) = weights.norm {
            norm.fill(0.0);
            norm[0] = 1.0;
        }
        if let Some(last_mtp) = weights.mtp.last_mut()
            && let Some(ref mut fn_w) = last_mtp.final_norm
        {
            fn_w.fill(0.0);
            fn_w[0] = 1.0;
        }
        if let Some(crate::dsv41::Dsv41LinearWeight::Fp32 {
            ref mut data,
            in_dim,
            ..
        }) = weights.head
        {
            data.fill(0.0);
            data[0] = 12.0;
            data[in_dim] = -12.0;
        }
    } else {
        if let Some(crate::dsv41::Dsv41LinearWeight::Fp32 {
            ref mut data,
            out_dim,
            in_dim,
        }) = weights.head
        {
            for c in 0..in_dim {
                let v0 = data[c] * 6.0;
                data[c] = v0;
                data[in_dim + c] = -v0;
                for r in 2..out_dim {
                    data[r * in_dim + c] = 0.0;
                }
            }
        }
        if let Some(last_mtp) = weights.mtp.last_mut()
            && let Some(ref mut mh) = last_mtp.markov_head
            && let crate::dsv41::Dsv41LinearWeight::Fp32 {
                ref mut data,
                out_dim,
                in_dim,
            } = mh.head
        {
            for c in 0..in_dim {
                let v0 = data[c] * 6.0;
                data[c] = v0;
                data[in_dim + c] = -v0;
                for r in 2..out_dim {
                    data[r * in_dim + c] = 0.0;
                }
            }
        }
    }
    (cfg, weights)
}

#[test]
fn dsv41_cpu_remote_pp_pipespec_parity_and_hits() {
    use std::net::TcpListener;
    use std::thread;

    let prompt = de_bruijn_binary(7, 10);

    // 1. PromptLookup + DSparkWithLookup (varying {0, 1} tokens on B(2, 7) spans + misses).
    let (_cfg_lk, w_lk) = build_pipespec_synthetic_weights(9411, false);
    let full_lk = Arc::new(w_lk);
    let s0_lk =
        Arc::new(Dsv41CpuEngine::new(Arc::new(full_lk.slice_stage(0, 4).unwrap())).unwrap());
    let s1_lk =
        Arc::new(Dsv41CpuEngine::new(Arc::new(full_lk.slice_stage(4, 6).unwrap())).unwrap());

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
    let addr = listener.local_addr().expect("local_addr");
    let srv = thread::spawn(move || {
        let mut server = Dsv41Stage0Server::from_cpu(s0_lk).expect("stage0 cpu server");
        server.serve_forever(&listener).expect("serve_forever");
    });

    for mode in [Dsv41SpecMode::PromptLookup, Dsv41SpecMode::DSparkWithLookup] {
        let client = Dsv41Stage0Client::connect(addr, Dsv41WireFormat::F32).expect("connect");
        let mut sess = Dsv41SpecSession::new(Arc::clone(&s1_lk), mode)
            .unwrap()
            .with_stage0_client(client)
            .unwrap()
            .with_pipespec(false);
        let toks_off = sess.generate(&prompt, 18).unwrap();
        assert_eq!(sess.stats().pipespec_submitted, 0);
        assert_eq!(sess.stats().pipespec_hits, 0);

        sess.set_pipespec_enabled(true);
        let toks_on = sess.generate(&prompt, 18).unwrap();
        let st = sess.stats();
        assert_eq!(
            toks_on, toks_off,
            "CPU Remote-PP PipeSpec ON != OFF in {mode:?}"
        );
        assert!(
            st.pipespec_submitted > 0,
            "expected pipespec_submitted > 0 in {mode:?}, got {st:?}"
        );
        assert!(
            st.pipespec_hits > 0,
            "expected pipespec_hits > 0 in {mode:?}, got {st:?}"
        );
        let remote_len = sess.stage0_client_mut().unwrap().ping().unwrap().seq_len;
        assert_eq!(remote_len, sess.target_state().seq_len);
    }
    Dsv41Stage0Client::connect(addr, Dsv41WireFormat::F32)
        .unwrap()
        .shutdown()
        .unwrap();
    srv.join().unwrap();

    // 2. Pure DSpark high-confidence continuation (`n_gen = 15`: rounds 6 + 7 + 1 = 14 decode toks).
    let (_cfg_ds, w_ds) = build_pipespec_synthetic_weights(9412, true);
    let full_ds = Arc::new(w_ds);
    let s0_ds =
        Arc::new(Dsv41CpuEngine::new(Arc::new(full_ds.slice_stage(0, 4).unwrap())).unwrap());
    let s1_ds =
        Arc::new(Dsv41CpuEngine::new(Arc::new(full_ds.slice_stage(4, 6).unwrap())).unwrap());

    let listener2 = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
    let addr2 = listener2.local_addr().expect("local_addr");
    let srv2 = thread::spawn(move || {
        let mut server = Dsv41Stage0Server::from_cpu(s0_ds).expect("stage0 cpu server");
        server.serve_forever(&listener2).expect("serve_forever");
    });

    {
        let client = Dsv41Stage0Client::connect(addr2, Dsv41WireFormat::F32).expect("connect");
        let mut sess = Dsv41SpecSession::new(Arc::clone(&s1_ds), Dsv41SpecMode::DSpark)
            .unwrap()
            .with_stage0_client(client)
            .unwrap()
            .with_pipespec(false);
        let toks_off = sess.generate(&prompt, 15).unwrap();
        assert_eq!(sess.stats().pipespec_submitted, 0);
        assert_eq!(sess.stats().pipespec_hits, 0);

        sess.set_pipespec_enabled(true);
        let toks_on = sess.generate(&prompt, 15).unwrap();
        let st = sess.stats();
        assert_eq!(
            toks_on, toks_off,
            "CPU Remote-PP PipeSpec ON != OFF in DSpark"
        );
        assert!(
            st.pipespec_submitted > 0,
            "expected pipespec_submitted > 0 in DSpark, got {st:?}"
        );
        assert!(
            st.pipespec_hits > 0,
            "expected pipespec_hits > 0 in DSpark, got {st:?}"
        );
    }
    Dsv41Stage0Client::connect(addr2, Dsv41WireFormat::F32)
        .unwrap()
        .shutdown()
        .unwrap();
    srv2.join().unwrap();
}

#[test]
fn dsv41_engram_compressed_vocab_size_mismatch_rejected() {
    use std::fs;

    let tmp = tempfile::tempdir().expect("tempdir");
    // Minimal config.json with Engram on layer 1 and deliberately wrong compressed_vocab_size = 999.
    let cfg_json = r#"{
        "vocab_size": 8,
        "hidden_size": 32,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "head_dim": 32,
        "qk_rope_head_dim": 8,
        "q_lora_rank": 16,
        "o_lora_rank": 16,
        "o_groups": 2,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "compress_ratios": [0, 0],
        "engram_layer_ids": [1],
        "engram_max_ngram_size": 3,
        "engram_vocab_size": 16,
        "engram_n_heads": 2,
        "engram_head_dim": 32,
        "engram_compressed_vocab_size": 999
    }"#;
    fs::write(tmp.path().join("config.json"), cfg_json).unwrap();

    // Minimal valid HuggingFace tokenizer.json with 8 distinct tokens -> builds csize != 999.
    let tok_json = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "vocab": {"a":0,"b":1,"c":2,"d":3,"e":4,"f":5,"g":6,"h":7},
            "merges": []
        }
    }"#;
    fs::write(tmp.path().join("tokenizer.json"), tok_json).unwrap();

    // Minimal safetensors file containing FP8+UE8M0 Engram table for layer 1 so EngramDiskStore opens.
    let n_rows = 64usize;
    let hd = 32usize;
    let w_bytes = vec![0u8; n_rows * hd];
    let s_bytes = vec![127u8; n_rows * (hd / 32)];
    let hdr = format!(
        r#"{{"layers.1.engram.embed.weight":{{"dtype":"F8_E4M3","shape":[{n_rows},{hd}],"data_offsets":[0,{}]}},"layers.1.engram.embed.scale":{{"dtype":"U8","shape":[{n_rows},{}],"data_offsets":[{},{}]}}}}"#,
        w_bytes.len(),
        hd / 32,
        w_bytes.len(),
        w_bytes.len() + s_bytes.len(),
    );
    let mut file_bytes = Vec::with_capacity(8 + hdr.len() + w_bytes.len() + s_bytes.len());
    file_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(hdr.as_bytes());
    file_bytes.extend_from_slice(&w_bytes);
    file_bytes.extend_from_slice(&s_bytes);
    fs::write(tmp.path().join("model.safetensors"), &file_bytes).unwrap();

    let err = Dsv41ModelWeights::load_dir(tmp.path(), Some((0, 2)), 0)
        .err()
        .expect("expected mismatch error from Dsv41ModelWeights::load_dir");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("Engram compressed_vocab_size mismatch"),
        "unexpected error message: {msg}"
    );

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        use crate::dsv41::{Dsv41CudaEngine, Dsv41CudaOptions};
        let cfg = Dsv41Config::from_dir(tmp.path()).unwrap();
        let cuda_err = Dsv41CudaEngine::load_dir_streaming_with_options(
            tmp.path(),
            Some((0, 2)),
            0,
            0,
            Dsv41CudaOptions::for_config(&cfg),
        )
        .err()
        .expect("expected mismatch error from Dsv41CudaEngine::load_dir_streaming_with_options");
        let cuda_msg = format!("{cuda_err:#}");
        assert!(
            cuda_msg.contains("Engram compressed_vocab_size mismatch"),
            "unexpected CUDA error message: {cuda_msg}"
        );
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies CUDA Remote-PP PipeSpec ON == OFF bit-exact parity, hits, and double-rollback hygiene across PromptLookup, DSpark, and DSparkWithLookup"
)]
fn dsv41_cuda_remote_pp_pipespec_parity_and_hits() {
    use crate::dsv41::{Dsv41CudaEngine, Dsv41CudaSpecSession};
    use std::net::TcpListener;
    use std::thread;

    let prompt = de_bruijn_binary(7, 10);

    // 1. CUDA Remote-PP (`Stage 0 CUDA [0..4)` + `Stage 1 CUDA [4..6)` over real TCP):
    //    `PromptLookup` and `DSparkWithLookup` on B(2, 7) spans (exercises both hits AND
    //    CUDA Stage-0 double-rollback misses!).
    let (_cfg_lk, w_lk) = build_pipespec_synthetic_weights(9511, false);
    let full_lk = Arc::new(w_lk);
    let s0_lk = Arc::new(
        Dsv41CudaEngine::new(Arc::new(full_lk.slice_stage(0, 4).unwrap()), 0)
            .expect("cuda stage0 lk"),
    );
    let s1_lk = Arc::new(
        Dsv41CudaEngine::new(Arc::new(full_lk.slice_stage(4, 6).unwrap()), 0)
            .expect("cuda stage1 lk"),
    );

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
    let addr = listener.local_addr().expect("local_addr");
    let srv = thread::spawn(move || {
        let mut server = Dsv41Stage0Server::from_cuda(s0_lk).expect("stage0 cuda server");
        server.serve_forever(&listener).expect("serve_forever");
    });

    for mode in [Dsv41SpecMode::PromptLookup, Dsv41SpecMode::DSparkWithLookup] {
        let client = Dsv41Stage0Client::connect(addr, Dsv41WireFormat::Bf16).expect("connect");
        let mut sess = Dsv41CudaSpecSession::new(Arc::clone(&s1_lk), mode)
            .unwrap()
            .with_stage0_client(client)
            .unwrap()
            .with_pipespec(false);
        let toks_off = sess.generate(&prompt, 18).unwrap();
        assert_eq!(sess.stats().pipespec_submitted, 0);
        assert_eq!(sess.stats().pipespec_hits, 0);

        sess.set_pipespec_enabled(true);
        let toks_on = sess.generate(&prompt, 18).unwrap();
        let st = sess.stats();
        assert_eq!(
            toks_on, toks_off,
            "CUDA Remote-PP PipeSpec ON != OFF in {mode:?}"
        );
        assert!(
            st.pipespec_submitted > 0,
            "expected CUDA pipespec_submitted > 0 in {mode:?}, got {st:?}"
        );
        assert!(
            st.pipespec_hits > 0,
            "expected CUDA pipespec_hits > 0 in {mode:?}, got {st:?}"
        );
        eprintln!(
            "[dsv41_cuda_remote_pp_pipespec_parity_and_hits] {mode:?}: BIT-EXACT PASS ({} toks, pipespec={}/{})",
            toks_on.len(),
            st.pipespec_hits,
            st.pipespec_submitted
        );
    }
    Dsv41Stage0Client::connect(addr, Dsv41WireFormat::Bf16)
        .unwrap()
        .shutdown()
        .unwrap();
    srv.join().unwrap();

    // 2. CUDA Remote-PP `DSpark` mode (high-confidence DSpark lookahead slot `pred_b`):
    //    `n_gen = 15` -> rounds `6 + 7 + 1 = 14` decode toks -> `pipespec_submitted > 0` & `hits > 0`!
    let (_cfg_ds, w_ds) = build_pipespec_synthetic_weights(9512, true);
    let full_ds = Arc::new(w_ds);
    let s0_ds = Arc::new(
        Dsv41CudaEngine::new(Arc::new(full_ds.slice_stage(0, 4).unwrap()), 0)
            .expect("cuda stage0 ds"),
    );
    let s1_ds = Arc::new(
        Dsv41CudaEngine::new(Arc::new(full_ds.slice_stage(4, 6).unwrap()), 0)
            .expect("cuda stage1 ds"),
    );

    let listener2 = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
    let addr2 = listener2.local_addr().expect("local_addr");
    let srv2 = thread::spawn(move || {
        let mut server = Dsv41Stage0Server::from_cuda(s0_ds).expect("stage0 cuda server");
        server.serve_forever(&listener2).expect("serve_forever");
    });

    {
        let client = Dsv41Stage0Client::connect(addr2, Dsv41WireFormat::Bf16).expect("connect");
        let mut sess = Dsv41CudaSpecSession::new(Arc::clone(&s1_ds), Dsv41SpecMode::DSpark)
            .unwrap()
            .with_stage0_client(client)
            .unwrap()
            .with_pipespec(false);
        let toks_off = sess.generate(&prompt, 15).unwrap();
        assert_eq!(sess.stats().pipespec_submitted, 0);
        assert_eq!(sess.stats().pipespec_hits, 0);

        sess.set_pipespec_enabled(true);
        let toks_on = sess.generate(&prompt, 15).unwrap();
        let st = sess.stats();
        assert_eq!(
            toks_on, toks_off,
            "CUDA Remote-PP PipeSpec ON != OFF in DSpark"
        );
        assert!(
            st.pipespec_submitted > 0,
            "expected CUDA pipespec_submitted > 0 in DSpark, got {st:?}"
        );
        assert!(
            st.pipespec_hits > 0,
            "expected CUDA pipespec_hits > 0 in DSpark, got {st:?}"
        );
        eprintln!(
            "[dsv41_cuda_remote_pp_pipespec_parity_and_hits] DSpark: BIT-EXACT PASS ({} toks, pipespec={}/{})",
            toks_on.len(),
            st.pipespec_hits,
            st.pipespec_submitted
        );
    }
    Dsv41Stage0Client::connect(addr2, Dsv41WireFormat::Bf16)
        .unwrap()
        .shutdown()
        .unwrap();
    srv2.join().unwrap();
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end 4-layer synthetic T16 GPU+CPU hybrid vs full-VRAM prefill and decode parity test"
)]
fn dsv41_cuda_hybrid_t16_matches_full_vram_decode_and_prefill() {
    use crate::dsv41::{Dsv41CudaEngine, Dsv41CudaOptions};
    use crate::nvfp4_host::bf16_bits_to_f32;
    use crate::t16::{encode_row_t16, t16_chunk_bytes};
    use half::f16;

    let mut cfg = Dsv41Config::synthetic_small();
    cfg.num_hidden_layers = 4;
    cfg.num_nextn_predict_layers = 0;
    cfg.hidden_size = 256;
    cfg.moe_intermediate_size = 256;
    cfg.head_dim = 64;
    cfg.qk_rope_head_dim = 16;
    cfg.q_lora_rank = 32;
    cfg.o_lora_rank = 32;
    cfg.o_groups = 2;
    cfg.num_attention_heads = 4;
    cfg.compress_ratios = vec![0, 0, 2, 1];
    cfg.kv_source_layer_ids = vec![2, 3];
    cfg.index_source_layer_ids = vec![2, 3];
    cfg.candidate_source_layer_id = None;
    cfg.engram_layer_ids = Vec::new();
    cfg.n_routed_experts = 8;
    cfg.num_experts_per_tok = 2;
    cfg.dspark_block_size = 0;
    cfg.dspark_target_layer_ids = Vec::new();
    cfg.validate().unwrap();

    let mut weights = Dsv41ModelWeights::new_synthetic(&cfg, 0x7160_0001);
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

    // Exercise both symmetric (K3,K3), (K4,K4) and asymmetric (K3,K4) layer schedules.
    let layer_ks = [(3u32, 3u32), (3u32, 4u32), (4u32, 4u32), (3u32, 4u32)];
    for (lw, &(k13, k2)) in weights.layers.iter_mut().zip(&layer_ks) {
        lw.ffn.experts_w1 = encode_expert_bf16_to_t16(&lw.ffn.experts_w1, k13);
        lw.ffn.experts_w3 = encode_expert_bf16_to_t16(&lw.ffn.experts_w3, k13);
        lw.ffn.experts_w2 = encode_expert_bf16_to_t16(&lw.ffn.experts_w2, k2);
    }

    let weights = Arc::new(weights);
    let full_opts = Dsv41CudaOptions {
        kv_nvfp4: false,
        kv_turboquant: None,
        int8_lm_head: false,
        host_embed: true,
        hybrid_moe_vram_bytes: Some(0),
        hybrid_expert_slots: None,
        hybrid_prefetch: false,
        reserve_dspark_vram: false,
        extra_vram_reserve_bytes: 0,
    };
    let hybrid_opts = Dsv41CudaOptions {
        kv_nvfp4: false,
        kv_turboquant: None,
        int8_lm_head: false,
        host_embed: true,
        hybrid_moe_vram_bytes: None,
        hybrid_expert_slots: Some(3),
        hybrid_prefetch: true,
        reserve_dspark_vram: false,
        extra_vram_reserve_bytes: 0,
    };

    let full_eng =
        Dsv41CudaEngine::new_with_options(Arc::clone(&weights), 0, full_opts).expect("full cuda");
    let hybrid_eng = Dsv41CudaEngine::new_with_options(Arc::clone(&weights), 0, hybrid_opts)
        .expect("hybrid cuda");

    assert!(!full_eng.has_hybrid_moe());
    assert!(hybrid_eng.has_hybrid_moe());
    let init_stats = hybrid_eng.hybrid_moe_stats().expect("hybrid stats present");
    assert_eq!(init_stats.num_hybrid_layers, 4);
    assert_eq!(init_stats.slots_per_layer_min, 3);
    assert_eq!(init_stats.slots_per_layer_max, 3);

    let mut st_full = full_eng.new_state().unwrap();
    let mut st_hyb = hybrid_eng.new_state().unwrap();
    assert_eq!(
        st_hyb.cuda_graph_enabled(),
        st_full.cuda_graph_enabled(),
        "hybrid MoE state must inherit default CUDA graph setting like full-VRAM state"
    );

    let cap = Dsv41CaptureOpts::default();
    let prompt = [2u32, 7, 13, 5];
    let full_pre = full_eng
        .forward_tokens_cuda(&mut st_full, &prompt, 0, &cap)
        .unwrap()
        .logits
        .unwrap();
    let hyb_pre = hybrid_eng
        .forward_tokens_cuda(&mut st_hyb, &prompt, 0, &cap)
        .unwrap()
        .logits
        .unwrap();
    let pre_diff = full_pre
        .iter()
        .zip(&hyb_pre)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let pre_cos = cosine_sim(&full_pre, &hyb_pre);
    let mut cur_tok = argmax_f32(&full_pre);
    assert_eq!(
        argmax_f32(&hyb_pre),
        cur_tok,
        "hybrid T16 prefill argmax mismatch (max_diff={pre_diff:.5}, cos={pre_cos:.6})"
    );
    assert!(
        pre_diff < 5e-2,
        "hybrid T16 prefill max_abs_diff {pre_diff:.5} >= 5e-2 (cos={pre_cos:.6})"
    );

    let mut worst_diff = pre_diff;
    for step in 0..6usize {
        let pos = prompt.len() + step;
        let fl = full_eng
            .forward_tokens_cuda(&mut st_full, &[cur_tok], pos, &cap)
            .unwrap()
            .logits
            .unwrap();
        let hl = hybrid_eng
            .forward_tokens_cuda(&mut st_hyb, &[cur_tok], pos, &cap)
            .unwrap()
            .logits
            .unwrap();
        let diff = fl
            .iter()
            .zip(&hl)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cos = cosine_sim(&fl, &hl);
        worst_diff = worst_diff.max(diff);
        let ft = argmax_f32(&fl);
        let ht = argmax_f32(&hl);
        assert_eq!(
            ht, ft,
            "hybrid T16 decode step {step} argmax mismatch (max_diff={diff:.5}, cos={cos:.6})"
        );
        assert!(
            diff < 5e-2,
            "hybrid T16 decode step {step} max_abs_diff {diff:.5} >= 5e-2 (cos={cos:.6})"
        );
        cur_tok = ft;
    }

    let st = hybrid_eng.hybrid_moe_stats().expect("hybrid stats");
    let gstats = st_hyb.cuda_graph_stats();
    eprintln!(
        "[dsv41_cuda_hybrid_t16_matches_full_vram_decode_and_prefill] worst_diff={worst_diff:.5} | graphs={} super={} launches={} nodes_replayed={} | {}",
        gstats.num_graphs,
        gstats.super_segment_graphs,
        gstats.graph_launches,
        gstats.nodes_replayed,
        st.format_summary()
    );
    if st_hyb.cuda_graph_enabled() {
        assert!(
            gstats.graph_launches > 0 && gstats.nodes_replayed > 0,
            "expected hybrid CUDA graph launches & replayed nodes > 0, got {gstats:?}"
        );
        assert!(
            gstats.super_segment_graphs > 0,
            "expected steady-state hybrid follower super-segment graphs > 0, got {gstats:?}"
        );
    } else {
        assert_eq!(
            gstats.graph_launches, 0,
            "expected zero CUDA graph launches when SIPHON_DSV41_CUDA_GRAPH=0"
        );
    }
    assert_eq!(st.total_expert_calls, 4 * (4 + 6) * 2);
    assert_eq!(st.gpu_hits + st.cpu_misses, st.total_expert_calls);
    assert!(st.gpu_hits > 0, "expected gpu_hits > 0, got {st:?}");
    assert!(st.cpu_misses > 0, "expected cpu_misses > 0, got {st:?}");
    assert!(
        st.prefetch_launched > 0,
        "expected prefetch_launched > 0, got {st:?}"
    );

    // Also verify CUDA Graph ON vs OFF (`set_cuda_graph_enabled(false)`) exact parity across
    // prefill, steady-state M=1 decode (`pos >= win`), and M=2 verify on the same hybrid engine.
    let mut st_hyb_eager = hybrid_eng.new_state().unwrap();
    st_hyb_eager.set_cuda_graph_enabled(false);
    let mut st_hyb_graph = hybrid_eng.new_state().unwrap();
    st_hyb_graph.set_cuda_graph_enabled(true);
    let pre_e = hybrid_eng
        .forward_tokens_cuda(&mut st_hyb_eager, &prompt, 0, &cap)
        .unwrap()
        .logits
        .unwrap();
    let pre_g = hybrid_eng
        .forward_tokens_cuda(&mut st_hyb_graph, &prompt, 0, &cap)
        .unwrap()
        .logits
        .unwrap();
    let mut ab_tok = argmax_f32(&pre_e);
    assert_eq!(
        argmax_f32(&pre_g),
        ab_tok,
        "hybrid graph vs eager prefill argmax mismatch"
    );
    for step in 0..6usize {
        let pos = prompt.len() + step;
        let le = hybrid_eng
            .forward_tokens_cuda(&mut st_hyb_eager, &[ab_tok], pos, &cap)
            .unwrap()
            .logits
            .unwrap();
        let lg = hybrid_eng
            .forward_tokens_cuda(&mut st_hyb_graph, &[ab_tok], pos, &cap)
            .unwrap()
            .logits
            .unwrap();
        let diff = le
            .iter()
            .zip(&lg)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            argmax_f32(&lg),
            argmax_f32(&le),
            "hybrid graph vs eager decode step {step} argmax mismatch (diff={diff:.5})"
        );
        assert!(
            diff < 5e-2,
            "hybrid graph vs eager decode step {step} max_abs_diff {diff:.5} >= 5e-2"
        );
        ab_tok = argmax_f32(&le);
    }
    let verify_pair = [ab_tok, (ab_tok + 1) % cfg.vocab_size as u32];
    let ve = hybrid_eng
        .forward_tokens_cuda(&mut st_hyb_eager, &verify_pair, prompt.len() + 6, &cap)
        .unwrap()
        .logits
        .unwrap();
    let vg = hybrid_eng
        .forward_tokens_cuda(&mut st_hyb_graph, &verify_pair, prompt.len() + 6, &cap)
        .unwrap()
        .logits
        .unwrap();
    let vdiff = ve
        .iter()
        .zip(&vg)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        argmax_f32(&vg),
        argmax_f32(&ve),
        "hybrid graph vs eager M=2 verify argmax mismatch (diff={vdiff:.5})"
    );
    assert!(
        vdiff < 5e-2,
        "hybrid graph vs eager M=2 verify max_abs_diff {vdiff:.5} >= 5e-2"
    );
    assert_eq!(st_hyb_eager.cuda_graph_stats().graph_launches, 0);
    assert!(st_hyb_graph.cuda_graph_stats().graph_launches > 0);
    assert!(st_hyb_graph.cuda_graph_stats().super_segment_graphs > 0);
}

#[test]
fn dsv41_hybrid_adaptive_dspark_truncation() {
    use crate::dsv41::dspark::DSparkDraftOutput;
    use crate::dsv41::spec::apply_dspark_hybrid_adaptive;

    let make_out = |probs: &[f32]| DSparkDraftOutput {
        tokens: (10..10 + probs.len() as u32).collect(),
        logits: Vec::new(),
        confidence: vec![0.0; probs.len()],
        top1_probs: probs.to_vec(),
        top2_tokens: vec![0; probs.len()],
        top2_probs: vec![0.0; probs.len()],
    };

    // Uncertain prose: slot 0 below DDR5 break-even (0.08 + 0.38 = 0.46) -> truncates to K=0.
    let mut prose = make_out(&[0.40, 0.35, 0.30, 0.25]);
    let next_k = apply_dspark_hybrid_adaptive(&mut prose, 4, 6);
    assert!(prose.tokens.is_empty(), "expected K=0 on uncertain prose");
    assert_eq!(next_k, 2);

    // 1 confident token followed by branching -> keeps K=1 only.
    let mut one_tok = make_out(&[0.88, 0.45, 0.35, 0.30]);
    let next_k = apply_dspark_hybrid_adaptive(&mut one_tok, 4, 6);
    assert_eq!(one_tok.tokens.len(), 1);
    assert_eq!(next_k, 2);

    // 2 confident tokens followed by branching -> keeps K=2.
    let mut two_tok = make_out(&[0.95, 0.85, 0.40, 0.30]);
    let next_k = apply_dspark_hybrid_adaptive(&mut two_tok, 4, 6);
    assert_eq!(two_tok.tokens.len(), 2);
    assert_eq!(next_k, 3);

    // High-confidence code block -> keeps all 4 and extends next_k to 5.
    let mut code = make_out(&[0.98, 0.96, 0.94, 0.92]);
    let next_k = apply_dspark_hybrid_adaptive(&mut code, 4, 6);
    assert_eq!(code.tokens.len(), 4);
    assert_eq!(next_k, 5);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "self-contained synthetic 1-layer safetensors checkpoint test for missing optional Engram shards"
)]
fn dsv41_optional_missing_engram_shards_loads_cleanly() {
    use std::fs;

    let tmp = tempfile::tempdir().expect("tempdir");
    // Tiny 1-layer checkpoint whose config.json declares `engram_layer_ids: [0]` while
    // intentionally omitting `engram-layer-0.safetensors` (matching lighter HF checkpoints).
    let d = 32usize;
    let inter = 32usize;
    let hc = 2usize;
    let vocab = 16usize;
    let nh = 4usize;
    let hd = 32usize;
    let q_rank = 16usize;
    let o_rank = 16usize;
    let o_groups = 2usize;
    let n_exp = 4usize;
    let cfg_json = format!(
        r#"{{
            "vocab_size": {vocab},
            "hidden_size": {d},
            "moe_intermediate_size": {inter},
            "num_hidden_layers": 1,
            "num_attention_heads": {nh},
            "head_dim": {hd},
            "qk_rope_head_dim": 8,
            "q_lora_rank": {q_rank},
            "o_lora_rank": {o_rank},
            "o_groups": {o_groups},
            "hc_mult": {hc},
            "n_routed_experts": {n_exp},
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "compress_ratios": [0],
            "engram_layer_ids": [0],
            "engram_max_ngram_size": 3,
            "engram_vocab_size": 16,
            "engram_n_heads": 2,
            "engram_head_dim": 16,
            "engram_compressed_vocab_size": 16
        }}"#
    );
    fs::write(tmp.path().join("config.json"), cfg_json).unwrap();

    let mut entries: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let add_bf16 = |entries: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                    name: &str,
                    rows: usize,
                    cols: usize| {
        entries.push((
            name.to_owned(),
            "BF16",
            vec![rows, cols],
            vec![0u8; rows * cols * 2],
        ));
    };
    let add_f32 = |entries: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                   name: &str,
                   shape: Vec<usize>| {
        let elems: usize = shape.iter().product();
        entries.push((name.to_owned(), "F32", shape, vec![0u8; elems * 4]));
    };

    add_bf16(&mut entries, "embed.weight", vocab, d);
    add_f32(&mut entries, "norm.weight", vec![d]);
    add_bf16(&mut entries, "head.weight", vocab, d);

    let p = "layers.0";
    add_f32(&mut entries, &format!("{p}.attn_norm.weight"), vec![d]);
    add_f32(&mut entries, &format!("{p}.ffn_norm.weight"), vec![d]);
    add_f32(&mut entries, &format!("{p}.attn.attn_sink"), vec![nh]);
    add_bf16(&mut entries, &format!("{p}.attn.wq_a.weight"), q_rank, d);
    add_f32(
        &mut entries,
        &format!("{p}.attn.q_norm.weight"),
        vec![q_rank],
    );
    add_bf16(
        &mut entries,
        &format!("{p}.attn.wq_b.weight"),
        nh * hd,
        q_rank,
    );
    add_bf16(&mut entries, &format!("{p}.attn.wkv.weight"), hd, d);
    add_f32(&mut entries, &format!("{p}.attn.kv_norm.weight"), vec![hd]);
    add_bf16(
        &mut entries,
        &format!("{p}.attn.wo_a.weight"),
        o_groups * o_rank,
        nh * hd,
    );
    add_bf16(
        &mut entries,
        &format!("{p}.attn.wo_b.weight"),
        d,
        o_groups * o_rank,
    );
    add_bf16(&mut entries, &format!("{p}.ffn.gate.weight"), n_exp, d);
    add_f32(&mut entries, &format!("{p}.ffn.gate.bias"), vec![n_exp]);
    for e in 0..n_exp {
        for (proj, rows, cols) in [("w1", inter, d), ("w2", d, inter), ("w3", inter, d)] {
            entries.push((
                format!("{p}.ffn.experts.{e}.{proj}.weight"),
                "U8",
                vec![rows, cols / 2],
                vec![0u8; rows * (cols / 2)],
            ));
            entries.push((
                format!("{p}.ffn.experts.{e}.{proj}.scale"),
                "U8",
                vec![rows, cols / 32],
                vec![127u8; rows * (cols / 32)],
            ));
        }
    }
    add_bf16(
        &mut entries,
        &format!("{p}.ffn.shared_experts.w1.weight"),
        inter,
        d,
    );
    add_bf16(
        &mut entries,
        &format!("{p}.ffn.shared_experts.w2.weight"),
        d,
        inter,
    );
    add_bf16(
        &mut entries,
        &format!("{p}.ffn.shared_experts.w3.weight"),
        inter,
        d,
    );
    let hc_rows = (2 + hc) * hc;
    for kind in ["hc_attn", "hc_ffn"] {
        add_f32(
            &mut entries,
            &format!("{p}.{kind}_fn"),
            vec![hc_rows, hc * d],
        );
        add_f32(&mut entries, &format!("{p}.{kind}_base"), vec![hc_rows]);
        add_f32(&mut entries, &format!("{p}.{kind}_scale"), vec![3]);
    }

    let mut hdr_map = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in &entries {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        let end = payload.len();
        hdr_map.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let hdr_str = serde_json::Value::Object(hdr_map).to_string();
    let mut file_bytes = Vec::with_capacity(8 + hdr_str.len() + payload.len());
    file_bytes.extend_from_slice(&(hdr_str.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(hdr_str.as_bytes());
    file_bytes.extend_from_slice(&payload);
    fs::write(tmp.path().join("model.safetensors"), &file_bytes).unwrap();

    let loaded = Dsv41ModelWeights::load_dir(tmp.path(), None, 0)
        .expect("missing optional Engram shards should fall back cleanly");
    assert!(loaded.layers.iter().all(|l| l.engram.is_none()));
    assert!(loaded.engram_token_map.is_none());

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        use crate::dsv41::{Dsv41CudaEngine, Dsv41CudaOptions};
        let cfg = Dsv41Config::from_dir(tmp.path()).unwrap();
        let eng = Dsv41CudaEngine::load_dir_streaming_with_options(
            tmp.path(),
            None,
            0,
            0,
            Dsv41CudaOptions::for_config(&cfg),
        )
        .expect("CUDA streaming load should tolerate missing optional Engram shards");
        assert!(!eng.has_engram());
    }
}

/// Verifies exact CUDA parity when prefilling chunks larger than `sliding_window` (`seq_len = 36 > win`)
/// AND when executing block-32x32 FP8 weights via the `m >= 32` dequant+Tensor-Core GEMM path,
/// including subsequent multi-step decode after the wrapped SWA ring tail write.
#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end CUDA test covering seq_len > sliding_window prefill, block-32x32 FP8 TC GEMM, and post-wrap decode"
)]
fn dsv41_cuda_large_prefill_chunk_over_win_and_fp8_tc_parity() {
    use crate::dsv41::{Dsv41CudaEngine, Dsv41LinearWeight};
    use half::bf16;

    let mut cfg = Dsv41Config::synthetic_small();
    cfg.vocab_size = 32;
    cfg.image_token_id = 31;
    cfg.dspark_noise_token_id = 30;
    cfg.engram_compressed_vocab_size = 32;
    let mut raw = Dsv41ModelWeights::new_synthetic(&cfg, 9123);
    for (li, lw) in raw.layers.iter_mut().enumerate() {
        let ne = lw.ffn.gate_bias.len();
        for (ei, b) in lw.ffn.gate_bias.iter_mut().enumerate() {
            *b += 0.15 * (((li * 3 + ei) % ne) as f32);
        }
        // Convert shared_w1/w3/w2 to block-32x32 FP8 UE8M0 so `m >= 32` exercises
        // `dsv41_dequant_fp8_b32_ue8m0_to_bf16` + Tensor Core GEMM!
        let to_fp8 = |w: &Dsv41LinearWeight| -> Dsv41LinearWeight {
            let Dsv41LinearWeight::Bf16 {
                data,
                out_dim,
                in_dim,
            } = w
            else {
                return w.clone();
            };
            let s_rows = out_dim.div_ceil(32);
            let s_cols = in_dim.div_ceil(32);
            let mut weight = vec![0u8; out_dim * in_dim];
            let mut scale = vec![127u8; s_rows * s_cols];
            for br in 0..s_rows {
                for bc in 0..s_cols {
                    let r_end = ((br + 1) * 32).min(*out_dim);
                    let c_end = ((bc + 1) * 32).min(*in_dim);
                    let mut amax = 0.0f32;
                    for r in br * 32..r_end {
                        for c in bc * 32..c_end {
                            amax = amax.max(bf16::from_bits(data[r * in_dim + c]).to_f32().abs());
                        }
                    }
                    let exp_u = if amax == 0.0 {
                        127u8
                    } else {
                        u8::try_from(((amax / 448.0).log2().ceil() as i32 + 127).clamp(1, 254))
                            .expect("clamped UE8M0 fits u8")
                    };
                    scale[br * s_cols + bc] = exp_u;
                    let inv_sc = 1.0f32 / f32::from_bits(u32::from(exp_u) << 23);
                    for r in br * 32..r_end {
                        for c in bc * 32..c_end {
                            let v = bf16::from_bits(data[r * in_dim + c]).to_f32() * inv_sc;
                            let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
                            let a = v.abs().min(448.0);
                            let mut best_b = 0u8;
                            let mut best_err = f32::INFINITY;
                            for code in 0u8..127 {
                                let e = (code >> 3) & 0xF;
                                let m = code & 0x7;
                                let val = if e == 0 {
                                    f32::from(m) * 0.001_953_125
                                } else {
                                    f32::from_bits(
                                        (u32::from(e) + 120) << 23 | (u32::from(m) << 20),
                                    )
                                };
                                let err = (val - a).abs();
                                if err < best_err {
                                    best_err = err;
                                    best_b = code;
                                }
                            }
                            weight[r * in_dim + c] = sign | best_b;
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
        lw.ffn.shared_w1 = to_fp8(&lw.ffn.shared_w1);
        lw.ffn.shared_w3 = to_fp8(&lw.ffn.shared_w3);
        lw.ffn.shared_w2 = to_fp8(&lw.ffn.shared_w2);
    }

    let weights = Arc::new(raw);
    let cpu = Dsv41CpuEngine::new(Arc::clone(&weights)).expect("cpu engine");
    let cuda = Dsv41CudaEngine::new(weights, 0).expect("cuda engine");

    // Prompt length = 36 (`>= 32` for FP8 TC prefill GEMM AND `> 4 * sliding_window`).
    let prompt: Vec<u32> = (0u32..36).map(|i| (i * 7 + 3) % 28).collect();
    assert!(prompt.len() > cfg.sliding_window && prompt.len() >= 32);

    let mut cpu_st = cpu.new_state().expect("cpu state");
    let mut cuda_st = cuda.new_state().expect("cuda state");
    let mut cuda_chunk_st = cuda.new_state().expect("cuda chunked state");
    let opts = Dsv41CaptureOpts::default();

    let cpu_pre = cpu
        .forward_tokens(&mut cpu_st, &prompt, 0, &opts)
        .expect("cpu prefill")
        .logits
        .expect("cpu logits");
    let cuda_pre = cuda
        .forward_tokens_cuda(&mut cuda_st, &prompt, 0, &opts)
        .expect("cuda large-chunk prefill")
        .logits
        .expect("cuda logits");
    let mut cuda_chunk_pre = Vec::new();
    for (ci, ch) in prompt.chunks(cfg.sliding_window).enumerate() {
        let out = cuda
            .forward_tokens_cuda(&mut cuda_chunk_st, ch, ci * cfg.sliding_window, &opts)
            .expect("cuda chunked prefill");
        if let Some(l) = out.logits {
            cuda_chunk_pre = l;
        }
    }

    let pre_gpu_max = cuda_chunk_pre
        .iter()
        .zip(&cuda_pre)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let pre_gpu_cos = cosine_sim(&cuda_chunk_pre, &cuda_pre);
    assert!(
        pre_gpu_max < 2e-2 && pre_gpu_cos > 0.999,
        "large-chunk vs chunked CUDA prefill parity failed: max_abs={pre_gpu_max} cos={pre_gpu_cos}"
    );
    let pre_max = cpu_pre
        .iter()
        .zip(&cuda_pre)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let pre_cos = cosine_sim(&cpu_pre, &cuda_pre);
    assert!(
        pre_max < 5e-2 && pre_cos > 0.995,
        "large-chunk FP8 TC prefill vs CPU parity failed: max_abs={pre_max} cos={pre_cos}"
    );
    assert_eq!(argmax_f32(&cuda_pre), argmax_f32(&cpu_pre));
    assert_eq!(argmax_f32(&cuda_pre), argmax_f32(&cuda_chunk_pre));

    // Follow with 4 decode steps to verify post-wrap SWA ring state is exact!
    let mut tok = argmax_f32(&cpu_pre);
    for step in 0..4usize {
        let pos = prompt.len() + step;
        let cpu_l = cpu
            .forward_tokens(&mut cpu_st, &[tok], pos, &opts)
            .expect("cpu step")
            .logits
            .expect("cpu step logits");
        let cuda_l = cuda
            .forward_tokens_cuda(&mut cuda_st, &[tok], pos, &opts)
            .expect("cuda step")
            .logits
            .expect("cuda step logits");
        let chunked_logits = cuda
            .forward_tokens_cuda(&mut cuda_chunk_st, &[tok], pos, &opts)
            .expect("cuda chunk step")
            .logits
            .expect("cuda chunk step logits");
        let gpu_md = chunked_logits
            .iter()
            .zip(&cuda_l)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let gpu_cs = cosine_sim(&chunked_logits, &cuda_l);
        assert!(
            gpu_md < 2e-2 && gpu_cs > 0.999,
            "post-large-prefill CUDA-vs-CUDA decode step {step} failed: max_abs={gpu_md} cos={gpu_cs}"
        );
        let md = cpu_l
            .iter()
            .zip(&cuda_l)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cs = cosine_sim(&cpu_l, &cuda_l);
        assert!(
            md < 5e-2 && cs > 0.995,
            "post-large-prefill decode step {step} failed: max_abs={md} cos={cs}"
        );
        assert_eq!(argmax_f32(&cuda_l), argmax_f32(&cpu_l));
        assert_eq!(argmax_f32(&cuda_l), argmax_f32(&chunked_logits));
        tok = argmax_f32(&cpu_l);
    }
}
