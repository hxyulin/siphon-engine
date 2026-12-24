use super::*;
use siphon_runtime::absvq::{
    ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB, AbsVq4dCodebook, AbsVqCodebook,
    dequant_row_absvq4d256, dequant_row_absvq8d16, dequant_row_absvq256, dequant_row_absvq4096,
    encode_row_absvq4d256, encode_row_absvq8d16, encode_row_absvq256,
    encode_row_absvq4096_grid9_cd2,
};

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn rand_normal(state: &mut u64) -> f32 {
    let u1 = ((splitmix64(state) >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
    let u2 = ((splitmix64(state) >> 11) as f64) / ((1u64 << 53) as f64);
    ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
}

fn dequant_absvq_slab_f32(
    fmt: MoeMatrixFormat,
    codes: &[u8],
    scales_bytes: &[u8],
    n_rows: usize,
    in_dim: usize,
) -> Vec<f32> {
    let n_chunks = in_dim / 256;
    let chunk_b = absvq_chunk_bytes(fmt).expect("absvq fmt");
    let row_b = n_chunks * chunk_b;
    let scales_f16: Vec<f16> = scales_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f16::from_le_bytes(*c))
        .collect();
    let mut out = vec![0.0f32; n_rows * in_dim];
    for r in 0..n_rows {
        let c_row = &codes[r * row_b..(r + 1) * row_b];
        let s_row = &scales_f16[r * n_chunks..(r + 1) * n_chunks];
        let deq = match fmt {
            MoeMatrixFormat::AbsVq4d256 => dequant_row_absvq4d256(c_row, s_row, ABSVQ_4D256_CB, 8),
            MoeMatrixFormat::AbsVq4096 => dequant_row_absvq4096(c_row, s_row, ABSVQ_4096_CB, 8),
            MoeMatrixFormat::AbsVq8d256 => {
                let u16_codes: Vec<u16> = c_row
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect();
                dequant_row_absvq256(&u16_codes, s_row, ABSVQ_8D256_CB, 8)
            }
            MoeMatrixFormat::AbsVq8d16 => dequant_row_absvq8d16(c_row, s_row, ABSVQ_8D16_CB, 8),
            MoeMatrixFormat::QtipV2K3 => {
                siphon_runtime::qtip::dequant_qtip_v2_row(c_row, s_row, 3, 8)
            }
            MoeMatrixFormat::QtipV2K4 => {
                siphon_runtime::qtip::dequant_qtip_v2_row(c_row, s_row, 4, 8)
            }
            MoeMatrixFormat::QtipV2K5 => {
                siphon_runtime::qtip::dequant_qtip_v2_row(c_row, s_row, 5, 8)
            }
            MoeMatrixFormat::QtipV2K6 => {
                siphon_runtime::qtip::dequant_qtip_v2_row(c_row, s_row, 6, 8)
            }
            MoeMatrixFormat::QtipV2K7 => {
                siphon_runtime::qtip::dequant_qtip_v2_row(c_row, s_row, 7, 8)
            }
            MoeMatrixFormat::T16K2 => siphon_runtime::t16::dequant_t16_row(c_row, s_row, 2, 8),
            MoeMatrixFormat::T16K3 => siphon_runtime::t16::dequant_t16_row(c_row, s_row, 3, 8),
            MoeMatrixFormat::T16K4 => siphon_runtime::t16::dequant_t16_row(c_row, s_row, 4, 8),
            MoeMatrixFormat::T16K5 => siphon_runtime::t16::dequant_t16_row(c_row, s_row, 5, 8),
            MoeMatrixFormat::T16K6 => siphon_runtime::t16::dequant_t16_row(c_row, s_row, 6, 8),
            MoeMatrixFormat::T16K7 => siphon_runtime::t16::dequant_t16_row(c_row, s_row, 7, 8),
            MoeMatrixFormat::T16K8 => siphon_runtime::t16::dequant_t16_row(c_row, s_row, 8, 8),
            _ => unreachable!(),
        };
        out[r * in_dim..(r + 1) * in_dim].copy_from_slice(&deq);
    }
    out
}

fn encode_unweighted_slab(
    fmt: MoeMatrixFormat,
    weights: &[f32],
    n_rows: usize,
    in_dim: usize,
) -> (Vec<u8>, Vec<u8>) {
    let n_chunks = in_dim / 256;
    let chunk_b = absvq_chunk_bytes(fmt).expect("absvq fmt");
    let row_b = n_chunks * chunk_b;
    let mut codes = vec![0u8; n_rows * row_b];
    let mut scales = vec![f16::ZERO; n_rows * n_chunks];
    match fmt {
        MoeMatrixFormat::AbsVq4d256 => {
            let cb = AbsVq4dCodebook::from_u8_bytes(ABSVQ_4D256_CB);
            for r in 0..n_rows {
                encode_row_absvq4d256(
                    &weights[r * in_dim..(r + 1) * in_dim],
                    &cb,
                    8,
                    &mut codes[r * row_b..(r + 1) * row_b],
                    &mut scales[r * n_chunks..(r + 1) * n_chunks],
                );
            }
        }
        MoeMatrixFormat::AbsVq4096 => {
            let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_4096_CB);
            for r in 0..n_rows {
                encode_row_absvq4096_grid9_cd2(
                    &weights[r * in_dim..(r + 1) * in_dim],
                    &cb,
                    8,
                    &mut codes[r * row_b..(r + 1) * row_b],
                    &mut scales[r * n_chunks..(r + 1) * n_chunks],
                );
            }
        }
        MoeMatrixFormat::AbsVq8d256 => {
            let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_8D256_CB);
            let mut u16_row = vec![0u16; in_dim / 8];
            for r in 0..n_rows {
                encode_row_absvq256(
                    &weights[r * in_dim..(r + 1) * in_dim],
                    &cb,
                    8,
                    &mut u16_row,
                    &mut scales[r * n_chunks..(r + 1) * n_chunks],
                );
                let dst = &mut codes[r * row_b..(r + 1) * row_b];
                for (j, &w) in u16_row.iter().enumerate() {
                    dst[2 * j..2 * j + 2].copy_from_slice(&w.to_le_bytes());
                }
            }
        }
        MoeMatrixFormat::AbsVq8d16 => {
            let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_8D16_CB);
            for r in 0..n_rows {
                encode_row_absvq8d16(
                    &weights[r * in_dim..(r + 1) * in_dim],
                    &cb,
                    8,
                    &mut codes[r * row_b..(r + 1) * row_b],
                    &mut scales[r * n_chunks..(r + 1) * n_chunks],
                );
            }
        }
        MoeMatrixFormat::QtipV2K3
        | MoeMatrixFormat::QtipV2K4
        | MoeMatrixFormat::QtipV2K5
        | MoeMatrixFormat::QtipV2K6
        | MoeMatrixFormat::QtipV2K7 => {
            let k_bits = fmt.qtip_v2_k_bits().expect("qtip k_bits");
            for r in 0..n_rows {
                siphon_runtime::qtip::encode_row_qtip_v2(
                    k_bits,
                    &weights[r * in_dim..(r + 1) * in_dim],
                    8,
                    &mut codes[r * row_b..(r + 1) * row_b],
                    &mut scales[r * n_chunks..(r + 1) * n_chunks],
                );
            }
        }
        MoeMatrixFormat::T16K2
        | MoeMatrixFormat::T16K3
        | MoeMatrixFormat::T16K4
        | MoeMatrixFormat::T16K5
        | MoeMatrixFormat::T16K6
        | MoeMatrixFormat::T16K7
        | MoeMatrixFormat::T16K8 => {
            let k_bits = fmt.t16_k_bits().expect("t16 k_bits");
            for r in 0..n_rows {
                siphon_runtime::t16::encode_row_t16(
                    k_bits,
                    &weights[r * in_dim..(r + 1) * in_dim],
                    8,
                    &mut codes[r * row_b..(r + 1) * row_b],
                    &mut scales[r * n_chunks..(r + 1) * n_chunks],
                );
            }
        }
        _ => unreachable!(),
    }
    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    (codes, s_bytes)
}

fn sqnr_db_slices(a: &[f32], b: &[f32]) -> f64 {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let fx = f64::from(x);
        let d = fx - f64::from(y);
        sig += fx * fx;
        err += d * d;
    }
    10.0 * (sig / err.max(1e-30)).log10()
}

fn output_sqnr_db(
    w_ref: &[f32],
    w_q: &[f32],
    x_eval: &[f32],
    n_rows: usize,
    in_dim: usize,
    n_tok: usize,
) -> f64 {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for t in 0..n_tok {
        let xt = &x_eval[t * in_dim..(t + 1) * in_dim];
        for r in 0..n_rows {
            let wr = &w_ref[r * in_dim..(r + 1) * in_dim];
            let wq = &w_q[r * in_dim..(r + 1) * in_dim];
            let mut y_ref = 0.0f64;
            let mut y_q = 0.0f64;
            for c in 0..in_dim {
                let xc = f64::from(xt[c]);
                y_ref += f64::from(wr[c]) * xc;
                y_q += f64::from(wq[c]) * xc;
            }
            let d = y_ref - y_q;
            sig += y_ref * y_ref;
            err += d * d;
        }
    }
    10.0 * (sig / err.max(1e-30)).log10()
}

#[test]
fn cholesky_ldlq_identity_reproduces_unweighted_absvq() {
    let mut rng = 0x51a0_0001_u64;
    let n_rows = 32usize;
    let in_dim = 512usize;
    let weights: Vec<f32> = (0..n_rows * in_dim)
        .map(|_| rand_normal(&mut rng) * 0.05)
        .collect();

    let full_id = FullDimLdlqFactors::identity(in_dim, DEFAULT_LDLQ_DAMP);
    let blk_id = Block256LdlqFactors::identity(in_dim, DEFAULT_LDLQ_DAMP);

    for fmt in [
        MoeMatrixFormat::AbsVq4d256,
        MoeMatrixFormat::AbsVq4096,
        MoeMatrixFormat::AbsVq8d256,
        MoeMatrixFormat::AbsVq8d16,
        MoeMatrixFormat::QtipV2K3,
        MoeMatrixFormat::QtipV2K4,
        MoeMatrixFormat::QtipV2K5,
        MoeMatrixFormat::QtipV2K6,
        MoeMatrixFormat::QtipV2K7,
        MoeMatrixFormat::T16K2,
        MoeMatrixFormat::T16K3,
        MoeMatrixFormat::T16K4,
        MoeMatrixFormat::T16K5,
        MoeMatrixFormat::T16K6,
        MoeMatrixFormat::T16K7,
        MoeMatrixFormat::T16K8,
    ] {
        let (base_c, base_s) = encode_unweighted_slab(fmt, &weights, n_rows, in_dim);
        let (full_c, full_s) =
            quantize_f32_rows_full_ldlq(fmt, &weights, n_rows, in_dim, 8, &full_id).unwrap();
        let (blk_c, blk_s) =
            quantize_f32_rows_block256_ldlq(fmt, &weights, n_rows, in_dim, 8, &blk_id).unwrap();

        // Exact 0.00 bpw extra and bit-exact parity between Full-Dim(I) and Block-256(I).
        assert_eq!(full_c.len(), base_c.len());
        assert_eq!(full_s.len(), base_s.len());
        assert_eq!(
            full_c, blk_c,
            "{fmt:?}: Full-Dim(H=I) codes must match Block-256(H=I) bit-for-bit"
        );
        assert_eq!(
            full_s, blk_s,
            "{fmt:?}: Full-Dim(H=I) scales must match Block-256(H=I) bit-for-bit"
        );

        let w_base = dequant_absvq_slab_f32(fmt, &base_c, &base_s, n_rows, in_dim);
        let w_ldlq = dequant_absvq_slab_f32(fmt, &full_c, &full_s, n_rows, in_dim);
        let snr_base = sqnr_db_slices(&weights, &w_base);
        let snr_ldlq = sqnr_db_slices(&weights, &w_ldlq);
        let diff_db = (snr_ldlq - snr_base).abs();
        eprintln!(
            "[ldlq identity] {fmt:?}: unweighted={snr_base:.3} dB, LDLQ(I)={snr_ldlq:.3} dB, |diff|={diff_db:.3} dB"
        );
        assert!(
            diff_db < 0.15,
            "{fmt:?}: LDLQ(H=I) ({snr_ldlq:.3} dB) diverged from unweighted AbsVQ ({snr_base:.3} dB)"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "evaluates held-out correlated outlier H-SQNR across all 4 AbsVQ + 3 QTIP V=2 formats"
)]
fn hybrid_ldlq_improves_heldout_sqnr_on_correlated_outliers() {
    let mut rng = 0x51a0_0002_u64;
    let n_rows = 48usize;
    let in_dim = 512usize;
    let rank = 24usize;
    let n_cal = 512usize;
    let n_eval = 128usize;

    // Build correlated low-rank + heavy-outlier channel structure (`max / med >= 20x`).
    let mut basis = vec![0.0f32; rank * in_dim];
    for v in &mut basis {
        *v = rand_normal(&mut rng) / (rank as f32).sqrt();
    }
    let mut col_scale = vec![1.0f32; in_dim];
    for c in (0..in_dim).step_by(32) {
        col_scale[c] = 20.0; // 20x outlier channels across chunks
    }

    let gen_acts = |n_tok: usize, rng: &mut u64| -> Vec<f32> {
        let mut x = vec![0.0f32; n_tok * in_dim];
        for t in 0..n_tok {
            let mut z = vec![0.0f32; rank];
            for zv in &mut z {
                *zv = rand_normal(rng);
            }
            for c in 0..in_dim {
                let mut val = 0.0f32;
                for k in 0..rank {
                    val += z[k] * basis[k * in_dim + c];
                }
                // Add small isotropic floor + 20x channel outliers.
                x[t * in_dim + c] = (val + 0.15 * rand_normal(rng)) * col_scale[c];
            }
        }
        x
    };

    let x_cal = gen_acts(n_cal, &mut rng);
    let x_eval = gen_acts(n_eval, &mut rng);

    // Verify max/med channel RMS ratio >= 20x.
    let mut rms: Vec<f32> = (0..in_dim)
        .map(|c| {
            let ss: f32 = (0..n_cal)
                .map(|t| x_cal[t * in_dim + c] * x_cal[t * in_dim + c])
                .sum();
            (ss / (n_cal as f32)).sqrt()
        })
        .collect();
    rms.sort_by(f32::total_cmp);
    let max_over_med = rms[in_dim - 1] / rms[in_dim / 2];
    assert!(
        max_over_med >= 18.0,
        "expected outlier max/med ~ 20x, got {max_over_med:.2}x"
    );

    let weights: Vec<f32> = (0..n_rows * in_dim)
        .map(|_| rand_normal(&mut rng) * 0.04)
        .collect();

    let h_cal = collect_h_ffn_f64(&x_cal, n_cal, in_dim);
    let full_f = FullDimLdlqFactors::from_hessian_f64(&h_cal, in_dim, DEFAULT_LDLQ_DAMP);
    let blk_f = Block256LdlqFactors::from_full_hessian_f64(&h_cal, in_dim, DEFAULT_LDLQ_DAMP);

    for fmt in [
        MoeMatrixFormat::AbsVq4d256,
        MoeMatrixFormat::AbsVq4096,
        MoeMatrixFormat::AbsVq8d256,
        MoeMatrixFormat::AbsVq8d16,
        MoeMatrixFormat::QtipV2K3,
        MoeMatrixFormat::QtipV2K4,
        MoeMatrixFormat::QtipV2K5,
        MoeMatrixFormat::QtipV2K6,
        MoeMatrixFormat::QtipV2K7,
        MoeMatrixFormat::T16K2,
        MoeMatrixFormat::T16K3,
        MoeMatrixFormat::T16K4,
        MoeMatrixFormat::T16K5,
        MoeMatrixFormat::T16K6,
        MoeMatrixFormat::T16K7,
        MoeMatrixFormat::T16K8,
    ] {
        let (base_c, base_s) = encode_unweighted_slab(fmt, &weights, n_rows, in_dim);
        let (full_c, full_s) =
            quantize_f32_rows_full_ldlq(fmt, &weights, n_rows, in_dim, 8, &full_f).unwrap();
        let (blk_c, blk_s) =
            quantize_f32_rows_block256_ldlq(fmt, &weights, n_rows, in_dim, 8, &blk_f).unwrap();

        // Exact 0.00 bpw extra!
        assert_eq!(full_c.len(), base_c.len());
        assert_eq!(full_s.len(), base_s.len());
        assert_eq!(blk_c.len(), base_c.len());
        assert_eq!(blk_s.len(), base_s.len());

        let w_base = dequant_absvq_slab_f32(fmt, &base_c, &base_s, n_rows, in_dim);
        let w_full = dequant_absvq_slab_f32(fmt, &full_c, &full_s, n_rows, in_dim);
        let w_blk = dequant_absvq_slab_f32(fmt, &blk_c, &blk_s, n_rows, in_dim);

        let snr_base = output_sqnr_db(&weights, &w_base, &x_eval, n_rows, in_dim, n_eval);
        let snr_full = output_sqnr_db(&weights, &w_full, &x_eval, n_rows, in_dim, n_eval);
        let snr_blk = output_sqnr_db(&weights, &w_blk, &x_eval, n_rows, in_dim, n_eval);
        let gain_full = snr_full - snr_base;
        let gain_blk = snr_blk - snr_base;
        eprintln!(
            "[ldlq correlated max/med={max_over_med:.1}x] {fmt:?}: base={snr_base:.2} dB, Blk256={snr_blk:.2} dB ({gain_blk:+.2} dB), FullDim={snr_full:.2} dB ({gain_full:+.2} dB)"
        );
        if matches!(
            fmt,
            MoeMatrixFormat::AbsVq4d256
                | MoeMatrixFormat::AbsVq4096
                | MoeMatrixFormat::AbsVq8d256
                | MoeMatrixFormat::QtipV2K4
                | MoeMatrixFormat::QtipV2K5
                | MoeMatrixFormat::QtipV2K6
                | MoeMatrixFormat::QtipV2K7
        ) {
            assert!(
                gain_full >= 2.0,
                "{fmt:?}: expected Full-Dim LDLQ gain >= +2.0 dB on held-out activations, got {gain_full:+.2} dB"
            );
            assert!(
                gain_blk >= 1.5,
                "{fmt:?}: expected Block-256 LDLQ gain >= +1.5 dB on held-out activations, got {gain_blk:+.2} dB"
            );
        } else if fmt.is_t16() {
            // T16 uses diagonal L_diag^2 intra-chunk Viterbi/scale + exact cross-chunk L_off LDLQ.
            assert!(
                gain_full >= 1.5,
                "{fmt:?}: expected Full-Dim T16 LDLQ gain >= +1.5 dB, got {gain_full:+.2} dB"
            );
            assert!(
                gain_blk >= -0.75,
                "{fmt:?}: expected Block-256 T16 diagonal LDLQ >= -0.75 dB, got {gain_blk:+.2} dB"
            );
        } else {
            assert!(
                gain_full >= 1.5,
                "{fmt:?}: expected Full-Dim LDLQ gain >= +1.5 dB, got {gain_full:+.2} dB"
            );
        }
    }
}

#[test]
fn w2_pooled_fallback_handles_sparse_experts_cleanly() {
    use siphon_runtime::dsv41::{
        Dsv41Config, Dsv41ModelWeights, Dsv41RopeScaling, Dsv41ScoringFunc,
    };

    let cfg = Dsv41Config {
        vocab_size: 32,
        bos_token_id: 0,
        eos_token_id: 1,
        pad_token_id: 2,
        image_token_id: 31,
        hidden_size: 256,
        moe_intermediate_size: 256,
        num_hidden_layers: 1,
        num_nextn_predict_layers: 0,
        num_attention_heads: 4,
        head_dim: 32,
        qk_rope_head_dim: 8,
        q_lora_rank: 32,
        o_lora_rank: 32,
        o_groups: 2,
        rms_norm_eps: 1e-6,
        max_position_embeddings: 1024,
        sliding_window: 8,
        compress_ratios: vec![0],
        kv_source_layer_ids: Vec::new(),
        index_source_layer_ids: Vec::new(),
        rope_theta: 10_000.0,
        compress_rope_theta: 160_000.0,
        rope_scaling: Dsv41RopeScaling::default(),
        index_n_heads: 4,
        index_head_dim: 16,
        index_topk: 4,
        candidate_source_layer_id: None,
        candidate_topk_blocks: 2,
        candidate_block_size: 2,
        hc_mult: 4,
        hc_sinkhorn_iters: 10,
        hc_eps: 1e-6,
        n_routed_experts: 8,
        n_shared_experts: 1,
        num_experts_per_tok: 2,
        scoring_func: Dsv41ScoringFunc::SqrtSoftplus,
        gate_temp: 1.0,
        norm_topk_prob: true,
        routed_scaling_factor: 1.5,
        swiglu_limit: 10.0,
        engram_layer_ids: Vec::new(),
        engram_num_embeddings: Vec::new(),
        engram_max_ngram_size: 3,
        engram_vocab_size: 16,
        engram_n_heads: 2,
        engram_head_dim: 32,
        engram_pad_token_id: 2,
        engram_compressed_vocab_size: 32,
        dspark_block_size: 0,
        dspark_noise_token_id: 30,
        dspark_target_layer_ids: Vec::new(),
        dspark_markov_rank: 0,
        dspark_n_routed_experts: 0,
        dspark_num_experts_per_tok: 0,
    };
    let model = Dsv41ModelWeights::new_synthetic(&cfg, 0x51a0_0003);
    let lw = &model.layers[0];
    let mut rng = 0x51a0_0004_u64;
    // Only 10 tokens with 8 experts & topk=2 => total 20 token-expert assignments (< 8 for most experts!).
    let seq_len = 10usize;
    let x_ffn: Vec<f32> = (0..seq_len * cfg.hidden_size)
        .map(|_| rand_normal(&mut rng))
        .collect();

    let factors = collect_layer_ldlq_factors(
        &cfg,
        lw,
        &x_ffn,
        seq_len,
        DEFAULT_LDLQ_DAMP,
        DEFAULT_MIN_EXPERT_TOKENS,
        None,
    );
    assert_eq!(
        factors.num_dedicated_w2_experts + factors.num_pooled_w2_experts,
        cfg.n_routed_experts
    );
    assert!(
        factors.num_pooled_w2_experts > 0,
        "sparse routing should exercise pooled W2 fallback"
    );
    // Every expert (dedicated or pooled fallback) must quantize cleanly with finite scales.
    let (codes, scales) = encode_expert_weight_hybrid_ldlq(
        &lw.ffn.experts_w2,
        LdlqExpertProj::W2,
        MoeMatrixFormat::AbsVq4d256,
        8,
        &factors,
        None,
    )
    .unwrap();
    assert_eq!(codes.len(), cfg.n_routed_experts * 256 * 96);
    assert_eq!(scales.len(), cfg.n_routed_experts * 256 * 2);
    for chunk in scales.as_chunks::<2>().0 {
        let v = f16::from_le_bytes(*chunk).to_f32();
        assert!(v.is_finite(), "non-finite f16 scale produced by fallback");
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies layer-0 None fast path, exact algebraic recovery of non-symmetric drift, shrinkage safety, and held-out drifted MSE reduction across AbsVQ formats"
)]
fn cross_layer_ridge_drift_compensation_reduces_drifted_output_mse() {
    let mut rng = 0x51a0_0005_u64;
    let n_rows = 32usize;
    let in_dim = 512usize;
    let n_cal = 512usize;
    let n_eval = 128usize;

    // Build non-symmetric linear drift `X_q = X_ref A` (per-channel scale + asymmetric
    // cross-chunk low-rank shear) so both transpose order and cross-chunk FWHT are stressed.
    let mut col_gain = vec![1.0f32; in_dim];
    for (c, g) in col_gain.iter_mut().enumerate() {
        *g = if (c & 1) == 0 { 1.25 } else { 0.78 };
    }
    let drift_rank = 16usize;
    let mut u_dir = vec![0.0f32; drift_rank * in_dim];
    let mut v_dir = vec![0.0f32; drift_rank * in_dim];
    let scale_uv = 0.35 / (in_dim as f32).sqrt();
    for x in &mut u_dir {
        *x = rand_normal(&mut rng) * scale_uv;
    }
    for x in &mut v_dir {
        *x = rand_normal(&mut rng) * scale_uv;
    }
    let apply_drift = |xr: &[f32], xq: &mut [f32], noise_std: f32, rng: &mut u64| {
        let mut proj = [0.0f32; 16];
        for (r, p) in proj.iter_mut().enumerate() {
            let mut dot = 0.0f32;
            for c in 0..in_dim {
                dot += xr[c] * u_dir[r * in_dim + c];
            }
            *p = dot;
        }
        for c in 0..in_dim {
            let mut shear = 0.0f32;
            for (r, &p) in proj.iter().enumerate() {
                shear += p * v_dir[r * in_dim + c];
            }
            let noise = if noise_std > 0.0 {
                noise_std * rand_normal(rng)
            } else {
                0.0
            };
            xq[c] = xr[c] * col_gain[c] + shear + noise;
        }
    };

    let weights: Vec<f32> = (0..n_rows * in_dim)
        .map(|_| rand_normal(&mut rng) * 0.05)
        .collect();

    // 1. Exact algebraic check (over-determined `N = 1024 > d = 512`, noiseless non-symmetric
    //    drift, `alpha = 1.0`, tiny `comp_damp = 1e-6`): verifies sign, transpose, Cholesky
    //    solve, and two-sided FWHT-256 `T_rot` recover `X_q (W*)^T == X_ref W^T` to < 1e-6!
    let n_exact = 1024usize;
    let mut x_ref_ex = vec![0.0f32; n_exact * in_dim];
    let mut x_q_ex = vec![0.0f32; n_exact * in_dim];
    for t in 0..n_exact {
        let xr = &mut x_ref_ex[t * in_dim..(t + 1) * in_dim];
        for v in xr.iter_mut() {
            *v = rand_normal(&mut rng);
        }
        apply_drift(xr, &mut x_q_ex[t * in_dim..(t + 1) * in_dim], 0.0, &mut rng);
    }
    let t_rot_exact = compute_full_dim_comp_rot_f32(&x_q_ex, &x_ref_ex, n_exact, in_dim, 1.0, 1e-6)
        .expect("expected Some(T_rot) for exact linear drift");
    // Rotate W -> W_rot, apply `apply_comp_rot_cpu`, de-rotate back -> W*.
    let mut w_rot_ex = weights.clone();
    for r in 0..n_rows {
        for ch in 0..(in_dim / 256) {
            let mut blk = [0.0f32; 256];
            let off = r * in_dim + ch * 256;
            blk.copy_from_slice(&w_rot_ex[off..off + 256]);
            fwht_256_inplace(&mut blk);
            w_rot_ex[off..off + 256].copy_from_slice(&blk);
        }
    }
    apply_comp_rot_cpu(&mut w_rot_ex, &t_rot_exact, in_dim);
    for r in 0..n_rows {
        for ch in 0..(in_dim / 256) {
            let mut blk = [0.0f32; 256];
            let off = r * in_dim + ch * 256;
            blk.copy_from_slice(&w_rot_ex[off..off + 256]);
            fwht_256_inplace(&mut blk);
            w_rot_ex[off..off + 256].copy_from_slice(&blk);
        }
    }
    let mut exact_err2 = 0.0f64;
    let mut exact_ref2 = 0.0f64;
    for t in 0..64 {
        let xr = &x_ref_ex[t * in_dim..(t + 1) * in_dim];
        let xq = &x_q_ex[t * in_dim..(t + 1) * in_dim];
        for r in 0..n_rows {
            let wr = &weights[r * in_dim..(r + 1) * in_dim];
            let ws = &w_rot_ex[r * in_dim..(r + 1) * in_dim];
            let mut y_ref = 0.0f64;
            let mut y_star = 0.0f64;
            for c in 0..in_dim {
                y_ref += f64::from(wr[c]) * f64::from(xr[c]);
                y_star += f64::from(ws[c]) * f64::from(xq[c]);
            }
            exact_ref2 += y_ref * y_ref;
            exact_err2 += (y_star - y_ref) * (y_star - y_ref);
        }
    }
    let rel_exact_err = exact_err2 / exact_ref2.max(1e-30);
    eprintln!(
        "[ldlq compensated] exact noiseless non-symmetric drift rel MSE = {rel_exact_err:.3e}"
    );
    assert!(
        rel_exact_err < 1e-6,
        "exact algebraic drift recovery failed: rel MSE = {rel_exact_err:.3e}"
    );

    // 2. Realistic low-rank + outlier LLM activations (`rank = 32`, `n_cal = 512`, `n_eval = 128`)
    //    with noisy cross-layer drift, tested with default `comp_alpha` & `comp_damp`.
    let act_rank = 32usize;
    let mut basis = vec![0.0f32; act_rank * in_dim];
    for v in &mut basis {
        *v = rand_normal(&mut rng) / (act_rank as f32).sqrt();
    }
    let make_pair = |n_tok: usize, rng: &mut u64| -> (Vec<f32>, Vec<f32>) {
        let mut x_ref = vec![0.0f32; n_tok * in_dim];
        let mut x_q = vec![0.0f32; n_tok * in_dim];
        for t in 0..n_tok {
            let mut z = [0.0f32; 32];
            for zv in &mut z {
                *zv = rand_normal(rng);
            }
            let xr = &mut x_ref[t * in_dim..(t + 1) * in_dim];
            for c in 0..in_dim {
                let mut val = 0.0f32;
                for (k, &zv) in z.iter().enumerate() {
                    val += zv * basis[k * in_dim + c];
                }
                xr[c] = val + 0.10 * rand_normal(rng);
            }
            apply_drift(xr, &mut x_q[t * in_dim..(t + 1) * in_dim], 0.02, rng);
        }
        (x_ref, x_q)
    };

    let (x_ref_cal, x_q_cal) = make_pair(n_cal, &mut rng);
    let (x_ref_eval, x_q_eval) = make_pair(n_eval, &mut rng);

    // 3. Zero-drift early exit (`X_q == X_ref` -> `None`, zero work at layer 0!).
    assert!(
        compute_full_dim_comp_rot_f32(
            &x_ref_cal,
            &x_ref_cal,
            n_cal,
            in_dim,
            DEFAULT_LDLQ_COMP_ALPHA,
            DEFAULT_LDLQ_COMP_DAMP,
        )
        .is_none(),
        "expected None when X_q == X_ref"
    );
    assert!(
        compute_full_dim_comp_rot_f32(
            &x_q_cal,
            &x_ref_cal,
            n_cal,
            in_dim,
            0.0,
            DEFAULT_LDLQ_COMP_DAMP,
        )
        .is_none(),
        "expected None when alpha == 0.0"
    );

    // 4. Shrinkage safety (`comp_damp -> huge` shrinks `Delta W -> 0`, i.e. `T_rot -> I`,
    //    never shrinking `W -> 0`).
    let t_rot_high_damp =
        compute_full_dim_comp_rot_f32(&x_q_cal, &x_ref_cal, n_cal, in_dim, 1.0, 1e6)
            .expect("expected Some(T_rot) for drifted activations");
    let mut max_id_err = 0.0f32;
    for r in 0..in_dim {
        for c in 0..in_dim {
            let target = if r == c { 1.0f32 } else { 0.0f32 };
            max_id_err = max_id_err.max((t_rot_high_damp[r * in_dim + c] - target).abs());
        }
    }
    assert!(
        max_id_err < 1e-4,
        "shrinkage-safety violated: huge comp_damp should shrink Delta W -> 0 (T_rot -> I), got max |T_rot - I| = {max_id_err}"
    );

    // 5. Quantized held-out drifted output MSE: compensated LDLQ vs uncompensated LDLQ.
    let h_qq = collect_h_ffn_f64(&x_q_cal, n_cal, in_dim);
    let uncomp_factors = FullDimLdlqFactors::from_hessian_f64(&h_qq, in_dim, DEFAULT_LDLQ_DAMP);
    let comp_factors = collect_w13_ldlq_factors_compensated(
        &x_q_cal,
        &x_ref_cal,
        n_cal,
        in_dim,
        DEFAULT_LDLQ_DAMP,
        DEFAULT_LDLQ_COMP_ALPHA,
        DEFAULT_LDLQ_COMP_DAMP,
    );
    assert!(comp_factors.comp_rot().is_some());

    let eval_drifted_mse = |w_q: &[f32]| -> f64 {
        let mut mse = 0.0f64;
        for t in 0..n_eval {
            let xr = &x_ref_eval[t * in_dim..(t + 1) * in_dim];
            let xq = &x_q_eval[t * in_dim..(t + 1) * in_dim];
            for r in 0..n_rows {
                let wr = &weights[r * in_dim..(r + 1) * in_dim];
                let wqr = &w_q[r * in_dim..(r + 1) * in_dim];
                let mut y_ref = 0.0f64;
                let mut y_q = 0.0f64;
                for c in 0..in_dim {
                    y_ref += f64::from(wr[c]) * f64::from(xr[c]);
                    y_q += f64::from(wqr[c]) * f64::from(xq[c]);
                }
                let d = y_q - y_ref;
                mse += d * d;
            }
        }
        mse / ((n_eval * n_rows) as f64)
    };

    for fmt in [
        MoeMatrixFormat::AbsVq4d256,
        MoeMatrixFormat::AbsVq8d256,
        MoeMatrixFormat::QtipV2K4,
    ] {
        let (uc_c, uc_s) =
            quantize_f32_rows_full_ldlq(fmt, &weights, n_rows, in_dim, 8, &uncomp_factors).unwrap();
        let (co_c, co_s) =
            quantize_f32_rows_full_ldlq(fmt, &weights, n_rows, in_dim, 8, &comp_factors).unwrap();
        assert_eq!(uc_c.len(), co_c.len());
        assert_eq!(uc_s.len(), co_s.len());

        let w_uncomp = dequant_absvq_slab_f32(fmt, &uc_c, &uc_s, n_rows, in_dim);
        let w_comp = dequant_absvq_slab_f32(fmt, &co_c, &co_s, n_rows, in_dim);
        let mse_uncomp = eval_drifted_mse(&w_uncomp);
        let mse_comp = eval_drifted_mse(&w_comp);
        let reduction_pct = 100.0 * (1.0 - mse_comp / mse_uncomp.max(1e-30));
        eprintln!(
            "[ldlq compensated] {fmt:?}: held-out drifted MSE {mse_uncomp:.6} -> {mse_comp:.6} (-{reduction_pct:.1}%)"
        );
        assert!(
            mse_comp < mse_uncomp * 0.55,
            "{fmt:?}: expected compensated LDLQ to cut held-out drifted MSE by >45%, got {mse_uncomp:.6} -> {mse_comp:.6} (-{reduction_pct:.1}%)"
        );
    }
}

#[test]
fn full_dim_l_off_linv_matches_r_cross_times_l_inv_exact() {
    let dim = 1024usize;
    let n_chunks = dim / 256;
    let mut rng = 0x51a0_e11f_u64;

    // Build correlated SPD Hessian `H` (`rank = 32` + channel outliers) and extract factors.
    let n_cal = 256usize;
    let mut x = vec![0.0_f32; n_cal * dim];
    for t in 0..n_cal {
        let mut z = [0.0_f32; 32];
        for zv in &mut z {
            *zv = rand_normal(&mut rng);
        }
        for c in 0..dim {
            let s = if c % 32 == 0 { 8.0 } else { 1.0 };
            let v = z[c % 32] * 0.6 + 0.3 * rand_normal(&mut rng);
            x[t * dim + c] = v * s;
        }
    }
    let h_cal = collect_h_ffn_f64(&x, n_cal, dim);
    let factors = FullDimLdlqFactors::from_hessian_f64(&h_cal, dim, 0.20);

    // Simulate realistic right-to-left error feedback for 16 rows and compare:
    // Path A: `r_cross += e @ L_off`, then `corr_A = r_cross_c @ L_inv[c]`
    // Path B: `r_cross_eff += e @ L_off_linv`, then `corr_B = r_cross_eff_c` (ZERO L_inv matvec!)
    let rows = 16usize;
    let mut r_cross = vec![0.0_f32; rows * dim];
    let mut r_cross_eff = vec![0.0_f32; rows * dim];
    let mut w_orig = vec![0.0_f32; rows * dim];
    for v in &mut w_orig {
        *v = rand_normal(&mut rng) * 0.05;
    }
    let mut max_abs_diff = 0.0_f32;
    for ch in (0..n_chunks).rev() {
        let mut wt_a = [0.0_f32; 256];
        let mut e_orig = vec![0.0_f32; rows * 256];
        for r in 0..rows {
            let off = r * dim + ch * 256;
            apply_cross_chunk_correction(
                &w_orig[off..off + 256],
                &r_cross[off..off + 256],
                &factors.l_diag_inv[ch],
                &mut wt_a,
            );
            for k in 0..256 {
                let wt_b = w_orig[off + k] - r_cross_eff[off + k];
                max_abs_diff = max_abs_diff.max((wt_a[k] - wt_b).abs());
            }
            for k in 0..256 {
                e_orig[r * 256 + k] = rand_normal(&mut rng) * 0.01;
            }
        }
        if ch > 0 {
            let b0 = ch * 256;
            accum_cross_chunk_gemm(&mut r_cross, dim, &e_orig, &factors.l_off[ch], rows, b0);
            accum_cross_chunk_gemm(
                &mut r_cross_eff,
                dim,
                &e_orig,
                &factors.l_off_linv[ch],
                rows,
                b0,
            );
        }
    }
    eprintln!(
        "[l_off_linv parity] dim={dim}, rows={rows}: max_abs_diff((E@L_off)@L_inv vs E@L_off_eff) = {max_abs_diff:.3e}"
    );
    // TF32 Tensor Core SGEMM (`10`-bit mantissa) yields ~4e-5 vs CPU FP32 ~2e-7.
    assert!(
        max_abs_diff < 1e-4,
        "L_off_eff equivalence violated: max_abs_diff={max_abs_diff:.3e}"
    );
}

#[test]
fn block256_from_lower_l_blocks_f32_matches_f64_sub_inverses() {
    let mut rng = 0x51a0_c012_u64;
    let dim = 512usize;
    let n_cal = 128usize;
    let mut x = vec![0.0_f32; n_cal * dim];
    for v in &mut x {
        *v = rand_normal(&mut rng);
    }
    let h_cal = collect_h_ffn_f64(&x, n_cal, dim);
    let ref_f = Block256LdlqFactors::from_full_hessian_f64(&h_cal, dim, 0.20);
    let from_f32 = Block256LdlqFactors::from_lower_l_blocks_f32(&ref_f.l_diag, 0.20);
    assert_eq!(ref_f.l_diag, from_f32.l_diag);
    let mut max_inv4 = 0.0_f32;
    let mut max_inv8 = 0.0_f32;
    for ch in 0..ref_f.n_chunks {
        for (&a, &b) in ref_f.inv_diag_4[ch].iter().zip(&from_f32.inv_diag_4[ch]) {
            max_inv4 = max_inv4.max((a - b).abs());
        }
        for (&a, &b) in ref_f.inv_diag_8[ch].iter().zip(&from_f32.inv_diag_8[ch]) {
            max_inv8 = max_inv8.max((a - b).abs());
        }
    }
    assert!(
        max_inv4 < 1e-5 && max_inv8 < 1e-5,
        "from_lower_l_blocks_f32 sub-inverse mismatch: inv4={max_inv4:.3e}, inv8={max_inv8:.3e}"
    );
}
