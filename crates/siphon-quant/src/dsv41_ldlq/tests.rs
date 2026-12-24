use super::*;
use siphon_runtime::absvq::{
    ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB, AbsVq4dCodebook, AbsVqCodebook,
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
    let scales_u16: Vec<u16> = scales_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect();
    let ew = crate::dsv41_pack::build_quant_expert_weight(
        fmt,
        codes.to_vec(),
        scales_u16,
        1,
        n_rows,
        in_dim,
        8,
    );
    let mut out = vec![0.0f32; n_rows * in_dim];
    for r in 0..n_rows {
        dequant_expert_weight_row(&ew, 0, r, &mut out[r * in_dim..(r + 1) * in_dim]);
    }
    out
}

fn encode_unweighted_slab(
    fmt: MoeMatrixFormat,
    weights: &[f32],
    n_rows: usize,
    in_dim: usize,
) -> (Vec<u8>, Vec<u8>) {
    type RowEncoder<'a> = &'a dyn Fn(&[f32], &mut [u8], &mut [f16]);
    let n_chunks = in_dim / 256;
    let row_b = n_chunks * fmt.rotated_chunk_bytes().expect("absvq fmt");
    let mut codes = vec![0u8; n_rows * row_b];
    let mut scales = vec![f16::ZERO; n_rows * n_chunks];
    let mut encode_rows = |f: RowEncoder<'_>| {
        for r in 0..n_rows {
            f(
                &weights[r * in_dim..(r + 1) * in_dim],
                &mut codes[r * row_b..(r + 1) * row_b],
                &mut scales[r * n_chunks..(r + 1) * n_chunks],
            );
        }
    };
    match fmt {
        MoeMatrixFormat::AbsVq4d256 => {
            let cb = AbsVq4dCodebook::from_u8_bytes(ABSVQ_4D256_CB);
            encode_rows(&|w, c, s| encode_row_absvq4d256(w, &cb, 8, c, s));
        }
        MoeMatrixFormat::AbsVq4096 => {
            let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_4096_CB);
            encode_rows(&|w, c, s| encode_row_absvq4096_grid9_cd2(w, &cb, 8, c, s));
        }
        MoeMatrixFormat::AbsVq8d256 => {
            let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_8D256_CB);
            encode_rows(&|w, c, s| {
                let mut u16_row = vec![0u16; in_dim / 8];
                encode_row_absvq256(w, &cb, 8, &mut u16_row, s);
                for (j, &v) in u16_row.iter().enumerate() {
                    c[2 * j..2 * j + 2].copy_from_slice(&v.to_le_bytes());
                }
            });
        }
        MoeMatrixFormat::AbsVq8d16 => {
            let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_8D16_CB);
            encode_rows(&|w, c, s| encode_row_absvq8d16(w, &cb, 8, c, s));
        }
        f if f.is_qtip_v2() => {
            let k = f.qtip_v2_k_bits().expect("qtip k_bits");
            encode_rows(&|w, c, s| siphon_runtime::qtip::encode_row_qtip_v2(k, w, 8, c, s));
        }
        f if f.is_t16() => {
            let k = f.t16_k_bits().expect("t16 k_bits");
            encode_rows(&|w, c, s| siphon_runtime::t16::encode_row_t16(k, w, 8, c, s));
        }
        _ => unreachable!(),
    }
    (codes, scales.iter().flat_map(|v| v.to_le_bytes()).collect())
}

const ALL_ROTATED_FORMATS: [MoeMatrixFormat; 16] = [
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
];

fn sqnr_db_slices(a: &[f32], b: &[f32]) -> f64 {
    let (sig, err) = a.iter().zip(b).fold((0.0f64, 0.0f64), |(s, e), (&x, &y)| {
        let fx = f64::from(x);
        (s + fx * fx, e + (fx - f64::from(y)).powi(2))
    });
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
    let (mut sig, mut err) = (0.0f64, 0.0f64);
    for xt in x_eval[..n_tok * in_dim].chunks_exact(in_dim) {
        for (wr, wq) in w_ref[..n_rows * in_dim]
            .chunks_exact(in_dim)
            .zip(w_q[..n_rows * in_dim].chunks_exact(in_dim))
        {
            let (mut yr, mut yq) = (0.0f64, 0.0f64);
            for ((&xc, &r), &q) in xt.iter().zip(wr).zip(wq) {
                yr += f64::from(r) * f64::from(xc);
                yq += f64::from(q) * f64::from(xc);
            }
            sig += yr * yr;
            err += (yr - yq).powi(2);
        }
    }
    10.0 * (sig / err.max(1e-30)).log10()
}

#[test]
fn cholesky_ldlq_identity_reproduces_unweighted_absvq() {
    let (mut rng, n_rows, in_dim) = (0x51a0_0001_u64, 32usize, 512usize);
    let weights: Vec<f32> = (0..n_rows * in_dim)
        .map(|_| rand_normal(&mut rng) * 0.05)
        .collect();
    let full_id = FullDimLdlqFactors::identity(in_dim, DEFAULT_LDLQ_DAMP);
    let blk_id = Block256LdlqFactors::identity(in_dim, DEFAULT_LDLQ_DAMP);

    for fmt in ALL_ROTATED_FORMATS {
        let (base_c, base_s) = encode_unweighted_slab(fmt, &weights, n_rows, in_dim);
        let (full_c, full_s) =
            quantize_f32_rows_full_ldlq(fmt, &weights, n_rows, in_dim, 8, &full_id).unwrap();
        let (blk_c, blk_s) =
            quantize_f32_rows_block256_ldlq(fmt, &weights, n_rows, in_dim, 8, &blk_id).unwrap();
        assert_eq!((full_c.len(), full_s.len()), (base_c.len(), base_s.len()));
        assert_eq!(
            (&full_c, &full_s),
            (&blk_c, &blk_s),
            "{fmt:?} full vs blk256"
        );

        let snr_base = sqnr_db_slices(
            &weights,
            &dequant_absvq_slab_f32(fmt, &base_c, &base_s, n_rows, in_dim),
        );
        let snr_ldlq = sqnr_db_slices(
            &weights,
            &dequant_absvq_slab_f32(fmt, &full_c, &full_s, n_rows, in_dim),
        );
        assert!(
            (snr_ldlq - snr_base).abs() < 0.15,
            "{fmt:?}: LDLQ(H=I) ({snr_ldlq:.3} dB) diverged from unweighted ({snr_base:.3} dB)"
        );
    }
}

#[test]
fn hybrid_ldlq_improves_heldout_sqnr_on_correlated_outliers() {
    let (mut rng, n_rows, in_dim, rank, n_cal, n_eval) = (0x51a0_0002_u64, 48, 512, 24, 512, 128);
    let basis: Vec<f32> = (0..rank * in_dim)
        .map(|_| rand_normal(&mut rng) / (rank as f32).sqrt())
        .collect();
    let mut col_scale = vec![1.0f32; in_dim];
    (0..in_dim).step_by(32).for_each(|c| col_scale[c] = 20.0);

    let gen_acts = |n_tok: usize, rng: &mut u64| -> Vec<f32> {
        let mut x = vec![0.0f32; n_tok * in_dim];
        for row in x.chunks_exact_mut(in_dim) {
            let z: Vec<f32> = (0..rank).map(|_| rand_normal(rng)).collect();
            for c in 0..in_dim {
                let val: f32 = (0..rank).map(|k| z[k] * basis[k * in_dim + c]).sum();
                row[c] = (val + 0.15 * rand_normal(rng)) * col_scale[c];
            }
        }
        x
    };
    let (x_cal, x_eval) = (gen_acts(n_cal, &mut rng), gen_acts(n_eval, &mut rng));
    let mut rms: Vec<f32> = (0..in_dim)
        .map(|c| {
            ((0..n_cal)
                .map(|t| x_cal[t * in_dim + c].powi(2))
                .sum::<f32>()
                / (n_cal as f32))
                .sqrt()
        })
        .collect();
    rms.sort_by(f32::total_cmp);
    let max_over_med = rms[in_dim - 1] / rms[in_dim / 2];
    assert!(max_over_med >= 18.0);

    let weights: Vec<f32> = (0..n_rows * in_dim)
        .map(|_| rand_normal(&mut rng) * 0.04)
        .collect();
    let h_cal = collect_h_ffn_f64(&x_cal, n_cal, in_dim);
    let full_f = FullDimLdlqFactors::from_hessian_f64(&h_cal, in_dim, DEFAULT_LDLQ_DAMP);
    let blk_f = Block256LdlqFactors::from_full_hessian_f64(&h_cal, in_dim, DEFAULT_LDLQ_DAMP);

    for fmt in ALL_ROTATED_FORMATS {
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
    use siphon_runtime::dsv41::{Dsv41Config, Dsv41ModelWeights};

    let mut cfg = Dsv41Config::synthetic_small();
    cfg.hidden_size = 256;
    cfg.moe_intermediate_size = 256;
    cfg.num_hidden_layers = 1;
    cfg.compress_ratios = vec![0];
    cfg.kv_source_layer_ids.clear();
    cfg.index_source_layer_ids.clear();
    cfg.n_routed_experts = 8;
    cfg.num_experts_per_tok = 2;
    cfg.engram_layer_ids.clear();
    cfg.engram_num_embeddings.clear();
    cfg.num_nextn_predict_layers = 0;
    cfg.dspark_block_size = 0;
    let model = Dsv41ModelWeights::new_synthetic(&cfg, 0x51a0_0003);
    let lw = &model.layers[0];
    let mut rng = 0x51a0_0004_u64;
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
    assert!(factors.num_pooled_w2_experts > 0);
    let (codes, scales) = encode_expert_weight_hybrid_ldlq(
        &lw.ffn.experts_w2,
        LdlqExpertProj::W2,
        MoeMatrixFormat::AbsVq4d256,
        8,
        &factors,
        None,
    )
    .unwrap();
    assert_eq!(
        (codes.len(), scales.len()),
        (
            cfg.n_routed_experts * 256 * 96,
            cfg.n_routed_experts * 256 * 2
        )
    );
    assert!(
        scales
            .as_chunks::<2>()
            .0
            .iter()
            .all(|c| f16::from_le_bytes(*c).to_f32().is_finite())
    );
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
    for blk in w_rot_ex.as_chunks_mut::<256>().0 {
        fwht_256_inplace(blk);
    }
    apply_comp_rot_cpu(&mut w_rot_ex, &t_rot_exact, in_dim);
    for blk in w_rot_ex.as_chunks_mut::<256>().0 {
        fwht_256_inplace(blk);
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
        for (xr, xq) in x_ref_eval
            .chunks_exact(in_dim)
            .zip(x_q_eval.chunks_exact(in_dim))
        {
            for (wr, wqr) in weights.chunks_exact(in_dim).zip(w_q.chunks_exact(in_dim)) {
                let y_ref: f64 = wr
                    .iter()
                    .zip(xr)
                    .map(|(&w, &x)| f64::from(w) * f64::from(x))
                    .sum();
                let y_q: f64 = wqr
                    .iter()
                    .zip(xq)
                    .map(|(&w, &x)| f64::from(w) * f64::from(x))
                    .sum();
                mse += (y_q - y_ref).powi(2);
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
        assert_eq!((uc_c.len(), uc_s.len()), (co_c.len(), co_s.len()));
        let mse_u = eval_drifted_mse(&dequant_absvq_slab_f32(fmt, &uc_c, &uc_s, n_rows, in_dim));
        let mse_c = eval_drifted_mse(&dequant_absvq_slab_f32(fmt, &co_c, &co_s, n_rows, in_dim));
        assert!(mse_c < mse_u * 0.55, "{fmt:?}: {mse_u:.6} -> {mse_c:.6}");
    }
}

#[test]
fn full_dim_l_off_linv_matches_r_cross_times_l_inv_exact() {
    let (dim, n_cal, rows, mut rng) = (1024usize, 256usize, 16usize, 0x51a0_e11f_u64);
    let n_chunks = dim / 256;
    let mut x = vec![0.0_f32; n_cal * dim];
    for row in x.chunks_exact_mut(dim) {
        let z: [f32; 32] = std::array::from_fn(|_| rand_normal(&mut rng));
        for (c, dst) in row.iter_mut().enumerate() {
            *dst = (z[c % 32] * 0.6 + 0.3 * rand_normal(&mut rng))
                * if c % 32 == 0 { 8.0 } else { 1.0 };
        }
    }
    let factors =
        FullDimLdlqFactors::from_hessian_f64(&collect_h_ffn_f64(&x, n_cal, dim), dim, 0.20);
    let (mut r_cross, mut r_cross_eff) = (vec![0.0_f32; rows * dim], vec![0.0_f32; rows * dim]);
    let w_orig: Vec<f32> = (0..rows * dim)
        .map(|_| rand_normal(&mut rng) * 0.05)
        .collect();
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
                max_abs_diff =
                    max_abs_diff.max((wt_a[k] - (w_orig[off + k] - r_cross_eff[off + k])).abs());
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
    assert!(
        max_abs_diff < 1e-4,
        "L_off_eff mismatch: {max_abs_diff:.3e}"
    );
}

#[test]
fn block256_from_lower_l_blocks_f32_matches_f64_sub_inverses() {
    let (mut rng, dim, n_cal) = (0x51a0_c012_u64, 512usize, 128usize);
    let x: Vec<f32> = (0..n_cal * dim).map(|_| rand_normal(&mut rng)).collect();
    let ref_f =
        Block256LdlqFactors::from_full_hessian_f64(&collect_h_ffn_f64(&x, n_cal, dim), dim, 0.20);
    let from_f32 = Block256LdlqFactors::from_lower_l_blocks_f32(&ref_f.l_diag, 0.20);
    assert_eq!(ref_f.l_diag, from_f32.l_diag);
    let max_diff = |a: &[Vec<f32>], b: &[Vec<f32>]| -> f32 {
        a.iter()
            .zip(b)
            .flat_map(|(u, v)| u.iter().zip(v))
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    };
    assert!(
        max_diff(&ref_f.inv_diag_4, &from_f32.inv_diag_4) < 1e-5
            && max_diff(&ref_f.inv_diag_8, &from_f32.inv_diag_8) < 1e-5
    );
}
