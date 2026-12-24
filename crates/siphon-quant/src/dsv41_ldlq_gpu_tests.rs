use half::f16;

use crate::{
    dsv41_ldlq::{
        Block256LdlqFactors, FullDimLdlqFactors, LayerLdlqFactors, LdlqExpertProj,
        quantize_nvfp4_slab_block256_ldlq, quantize_nvfp4_slab_full_ldlq,
    },
    dsv41_pack::AutoAbsVqQuantizer,
};
use siphon_runtime::absvq::{MoeMatrixFormat, dequant_nvfp4_row};

fn make_correlated_hessian(dim: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let mut next_f = || -> f64 {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (((s >> 33) as f64) / (f64::from(u32::MAX) * 0.5) - 1.0) * 0.1
    };
    let n_tok = 32usize;
    let xs: Vec<f64> = (0..n_tok * dim).map(|_| next_f()).collect();
    let mut h = vec![0.0f64; dim * dim];
    for t in 0..n_tok {
        let x = &xs[t * dim..(t + 1) * dim];
        for i in 0..dim {
            for j in 0..=i {
                h[i * dim + j] += x[i] * x[j] / (n_tok as f64);
            }
        }
    }
    for i in 0..dim {
        for j in 0..i {
            h[j * dim + i] = h[i * dim + j];
        }
    }
    h
}

fn h_weighted_sqnr_db(orig: &[f32], q: &[f32], h: &[f64], rows: usize, dim: usize) -> f64 {
    let (mut sig, mut err) = (0.0f64, 0.0f64);
    for r in 0..rows {
        let wo = &orig[r * dim..(r + 1) * dim];
        let wq = &q[r * dim..(r + 1) * dim];
        for i in 0..dim {
            let (di, wi) = (f64::from(wq[i] - wo[i]), f64::from(wo[i]));
            for j in 0..dim {
                let hij = h[i * dim + j];
                err += di * hij * f64::from(wq[j] - wo[j]);
                sig += wi * hij * f64::from(wo[j]);
            }
        }
    }
    10.0 * (sig / err.max(1e-30)).log10()
}

fn dequant_absvq_all(
    fmt: MoeMatrixFormat,
    codes: &[u8],
    scales: &[u8],
    rows: usize,
    dim: usize,
) -> Vec<f32> {
    let scales_u16: Vec<u16> = scales
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| u16::from_le_bytes(b))
        .collect();
    let ew = crate::dsv41_pack::build_quant_expert_weight(
        fmt,
        codes.to_vec(),
        scales_u16,
        1,
        rows,
        dim,
        8,
    );
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        crate::dsv41_ldlq::dequant_expert_weight_row(&ew, 0, r, &mut out[r * dim..(r + 1) * dim]);
    }
    out
}

fn make_synth_nvfp4(
    n_experts: usize,
    out_dim: usize,
    in_dim: usize,
    seed: u64,
) -> (Vec<u8>, Vec<u8>) {
    let mut st = seed;
    let mut nvfp4_q = vec![0u8; n_experts * out_dim * (in_dim / 2)];
    let mut nvfp4_s = vec![0u8; n_experts * out_dim * (in_dim / 16)];
    for b in &mut nvfp4_q {
        st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        *b = (st >> 40) as u8;
    }
    for b in &mut nvfp4_s {
        st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        *b = 0x20 + (((st >> 48) as u8) & 0x1f);
    }
    (nvfp4_q, nvfp4_s)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies all AbsVQ/QTIP/T16 formats across both Full-Dim W1 and Block-256 W2 GPU vs CPU parity"
)]
fn gpu_hybrid_ldlq_matches_cpu_across_all_4_formats_full_dim_and_block256() {
    let quant = AutoAbsVqQuantizer::new(true);
    if !quant.has_gpu() {
        eprintln!("skipping GPU Hybrid LDLQ parity test (no CUDA GPU)");
        return;
    }

    let (n_experts, out_dim, in_dim) = (3usize, 12usize, 512usize);
    let active_list = [0usize, 2usize];
    let total_rows = active_list.len() * out_dim;
    let (nvfp4_q, nvfp4_s) = make_synth_nvfp4(n_experts, out_dim, in_dim, 0x1234_5678_9abc_def0);
    let gs2 = vec![0.08f32, 0.11f32, 0.06f32];

    let damp_h = |h: &[f64], dim: usize| -> Vec<f64> {
        let mut out = h.to_vec();
        let dm = (0..dim).map(|i| h[i * dim + i]).sum::<f64>() / (dim as f64);
        for i in 0..dim {
            out[i * dim + i] += 0.20 * dm;
        }
        out
    };
    let h_w13 = make_correlated_hessian(in_dim, 101);
    let h_w13_damped = damp_h(&h_w13, in_dim);
    let w13_factors = FullDimLdlqFactors::from_hessian_f64(&h_w13, in_dim, 0.20);
    let (h_w2_b0, h_w2_b1) = (
        make_correlated_hessian(256, 202),
        make_correlated_hessian(256, 303),
    );
    let (h_w2_e2_b0, h_w2_e2_b1) = (
        make_correlated_hessian(256, 404),
        make_correlated_hessian(256, 505),
    );
    let (h_w2_b0_d, h_w2_b1_d) = (damp_h(&h_w2_b0, 256), damp_h(&h_w2_b1, 256));
    let (h_w2_e2_b0_d, h_w2_e2_b1_d) = (damp_h(&h_w2_e2_b0, 256), damp_h(&h_w2_e2_b1, 256));
    let w2_pooled = Block256LdlqFactors::from_blocks_f64(&[h_w2_b0, h_w2_b1], 0.20);
    let w2_e2 = Block256LdlqFactors::from_blocks_f64(&[h_w2_e2_b0, h_w2_e2_b1], 0.20);
    let layer_factors = LayerLdlqFactors {
        w13: w13_factors,
        w2_pooled,
        w2_experts: vec![None, None, Some(w2_e2)],
        num_dedicated_w2_experts: 1,
        num_pooled_w2_experts: 2,
    };

    let mut orig_active = vec![0.0f32; total_rows * in_dim];
    for (ci, &src_e) in active_list.iter().enumerate() {
        for r in 0..out_dim {
            let (src_gr, dst_gr) = (src_e * out_dim + r, ci * out_dim + r);
            dequant_nvfp4_row(
                &nvfp4_q[src_gr * (in_dim / 2)..(src_gr + 1) * (in_dim / 2)],
                &nvfp4_s[src_gr * (in_dim / 16)..(src_gr + 1) * (in_dim / 16)],
                gs2[src_e],
                &mut orig_active[dst_gr * in_dim..(dst_gr + 1) * in_dim],
            );
        }
    }

    let eval_w2_h_sqnr = |recon: &[f32]| -> f64 {
        let (mut sig, mut err) = (0.0f64, 0.0f64);
        let blocks: [(&[f64], &[f64]); 2] =
            [(&h_w2_b0_d, &h_w2_b1_d), (&h_w2_e2_b0_d, &h_w2_e2_b1_d)];
        for (ci, &(hb0, hb1)) in blocks.iter().enumerate() {
            for r in 0..out_dim {
                let row = ci * out_dim + r;
                for (ch, hb) in [(0usize, hb0), (1usize, hb1)] {
                    let off = row * in_dim + ch * 256;
                    let (o, q) = (&orig_active[off..off + 256], &recon[off..off + 256]);
                    for i in 0..256 {
                        let (oi, ei) = (f64::from(o[i]), f64::from(q[i]) - f64::from(o[i]));
                        let hrow = &hb[i * 256..(i + 1) * 256];
                        for j in 0..256 {
                            sig += oi * hrow[j] * f64::from(o[j]);
                            err += ei * hrow[j] * (f64::from(q[j]) - f64::from(o[j]));
                        }
                    }
                }
            }
        }
        10.0 * (sig / err.max(1e-30)).log10()
    };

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
        let (hc, hs) = quantize_nvfp4_slab_full_ldlq(
            fmt,
            &nvfp4_q,
            &nvfp4_s,
            &gs2,
            n_experts,
            out_dim,
            in_dim,
            8,
            &layer_factors.w13,
            Some(&active_list),
        )
        .expect("cpu full ldlq");
        let (dc, ds) = quant
            .quantize_nvfp4_slab_hybrid_ldlq(
                fmt,
                LdlqExpertProj::W1,
                &nvfp4_q,
                &nvfp4_s,
                &gs2,
                n_experts,
                out_dim,
                in_dim,
                8,
                &layer_factors,
                Some(&active_list),
            )
            .expect("gpu full ldlq");
        assert_eq!((hc.len(), hs.len()), (dc.len(), ds.len()));
        let host_sqnr = h_weighted_sqnr_db(
            &orig_active,
            &dequant_absvq_all(fmt, &hc, &hs, total_rows, in_dim),
            &h_w13_damped,
            total_rows,
            in_dim,
        );
        let dev_sqnr = h_weighted_sqnr_db(
            &orig_active,
            &dequant_absvq_all(fmt, &dc, &ds, total_rows, in_dim),
            &h_w13_damped,
            total_rows,
            in_dim,
        );
        assert!(
            dev_sqnr >= host_sqnr - 0.25 && (dev_sqnr - host_sqnr).abs() < 0.50,
            "Full-Dim {fmt:?}: host={host_sqnr:.3} dev={dev_sqnr:.3}"
        );

        let (whc, whs) = quantize_nvfp4_slab_block256_ldlq(
            fmt,
            &nvfp4_q,
            &nvfp4_s,
            &gs2,
            n_experts,
            out_dim,
            in_dim,
            8,
            &layer_factors,
            Some(&active_list),
        )
        .expect("cpu block256 ldlq");
        let (wdc, wds) = quant
            .quantize_nvfp4_slab_hybrid_ldlq(
                fmt,
                LdlqExpertProj::W2,
                &nvfp4_q,
                &nvfp4_s,
                &gs2,
                n_experts,
                out_dim,
                in_dim,
                8,
                &layer_factors,
                Some(&active_list),
            )
            .expect("gpu block256 ldlq");
        assert_eq!((whc.len(), whs.len()), (wdc.len(), wds.len()));
        let w2_host_sqnr = eval_w2_h_sqnr(&dequant_absvq_all(fmt, &whc, &whs, total_rows, in_dim));
        let w2_dev_sqnr = eval_w2_h_sqnr(&dequant_absvq_all(fmt, &wdc, &wds, total_rows, in_dim));
        assert!(
            w2_dev_sqnr >= w2_host_sqnr - 0.25 && (w2_dev_sqnr - w2_host_sqnr).abs() < 0.50,
            "Block-256 W2 {fmt:?}: host={w2_host_sqnr:.3} dev={w2_dev_sqnr:.3}"
        );
    }

    let mut t_rot = vec![0.0f32; in_dim * in_dim];
    for r in 0..in_dim {
        t_rot[r * in_dim + r] = 1.0;
        t_rot[r * in_dim + (r + 17) % in_dim] += 0.08 * if (r & 1) == 0 { 1.0 } else { -1.0 };
    }
    let comp_factors = LayerLdlqFactors {
        w13: layer_factors.w13.clone().with_comp_rot(Some(t_rot)),
        ..layer_factors
    };
    for fmt in [
        MoeMatrixFormat::AbsVq4d256,
        MoeMatrixFormat::AbsVq8d256,
        MoeMatrixFormat::QtipV2K4,
        MoeMatrixFormat::T16K4,
    ] {
        let (hc, hs) = quantize_nvfp4_slab_full_ldlq(
            fmt,
            &nvfp4_q,
            &nvfp4_s,
            &gs2,
            n_experts,
            out_dim,
            in_dim,
            8,
            &comp_factors.w13,
            Some(&active_list),
        )
        .expect("cpu compensated full ldlq");
        let (dc, ds) = quant
            .quantize_nvfp4_slab_hybrid_ldlq(
                fmt,
                LdlqExpertProj::W1,
                &nvfp4_q,
                &nvfp4_s,
                &gs2,
                n_experts,
                out_dim,
                in_dim,
                8,
                &comp_factors,
                Some(&active_list),
            )
            .expect("gpu compensated full ldlq");
        let sqnr_diff = h_weighted_sqnr_db(
            &dequant_absvq_all(fmt, &hc, &hs, total_rows, in_dim),
            &dequant_absvq_all(fmt, &dc, &ds, total_rows, in_dim),
            &h_w13_damped,
            total_rows,
            in_dim,
        );
        let min_agree = if fmt == MoeMatrixFormat::AbsVq4d256 {
            30.0
        } else {
            25.0
        };
        assert!(
            sqnr_diff >= min_agree,
            "Compensated GPU vs CPU {fmt:?} diverged: {sqnr_diff:.2} dB"
        );
    }
}

#[test]
fn gpu_t16_gain_stats_matches_cpu_data_free_and_var() {
    let quant = AutoAbsVqQuantizer::new(true);
    if !quant.has_gpu() {
        eprintln!("skipping GPU T16 gain stats test (no CUDA GPU)");
        return;
    }
    let (n_experts, out_dim, in_dim) = (3usize, 12usize, 512usize);
    let (nvfp4_q, nvfp4_s) = make_synth_nvfp4(n_experts, out_dim, in_dim, 0x9876_5432_10fe_dcba);
    let gs2 = vec![0.09f32, 0.07f32, 0.12f32];

    for fmt in [
        MoeMatrixFormat::T16K2,
        MoeMatrixFormat::T16K4,
        MoeMatrixFormat::T16K8,
    ] {
        for mode in [
            crate::dsv41_ldlq_post::OutputGainMode::DataFree,
            crate::dsv41_ldlq_post::OutputGainMode::DataFreeVar,
        ] {
            let (c_base, mut s_cpu) = quant
                .quantize_nvfp4_slab(fmt, &nvfp4_q, &nvfp4_s, &gs2, n_experts, out_dim, in_dim, 8)
                .expect("gpu unweighted base");
            let mut cfg = crate::dsv41_ldlq::Dsv41LdlqConfig::disabled();
            cfg.output_gain = mode;
            crate::dsv41_ldlq_post::postprocess_nvfp4_quantized_slab(
                fmt, &nvfp4_q, &nvfp4_s, &gs2, n_experts, out_dim, in_dim, 8, &c_base, &mut s_cpu,
                None, None, &cfg,
            )
            .expect("cpu postprocess gain");
            let (c_gpu, scales_gpu, applied) = quant
                .quantize_nvfp4_slab_with_gain(
                    fmt, &nvfp4_q, &nvfp4_s, &gs2, n_experts, out_dim, in_dim, 8, mode,
                )
                .expect("gpu unweighted with gain");
            assert!(applied && c_base == c_gpu);
            let max_rel = s_cpu
                .as_chunks::<2>()
                .0
                .iter()
                .zip(scales_gpu.as_chunks::<2>().0)
                .map(|(a, b)| {
                    let (fa, fb) = (
                        f16::from_le_bytes(*a).to_f32(),
                        f16::from_le_bytes(*b).to_f32(),
                    );
                    (fa - fb).abs() / fa.abs().max(1e-6)
                })
                .fold(0.0_f32, f32::max);
            assert!(
                max_rel < 2e-3,
                "GPU vs CPU gain mismatch for {fmt:?} {mode:?}: {max_rel:.3e}"
            );
        }
    }
}

#[test]
fn gpu_batched_chol256_f32_matches_cpu_exact() {
    let quant = AutoAbsVqQuantizer::new(true);
    if !quant.has_gpu() {
        eprintln!("skipping GPU batched chol256 test (no CUDA GPU)");
        return;
    }
    let n_blocks = 32usize;
    let mut h_blocks = Vec::with_capacity(n_blocks);
    let mut gpu_buf = vec![0.0_f32; n_blocks * 256 * 256];
    for b in 0..n_blocks {
        let mut h = make_correlated_hessian(256, 1000 + b as u64);
        let tr: f64 = (0..256).map(|i| h[i * 256 + i]).sum();
        let diag_add = 0.20 * (tr / 256.0).max(1e-8);
        for i in 0..256 {
            h[i * 256 + i] += diag_add;
        }
        for idx in 0..256 * 256 {
            gpu_buf[b * 256 * 256 + idx] = h[idx] as f32;
        }
        h_blocks.push(h);
    }
    super::gpu_batched_chol256_f32(&mut gpu_buf, n_blocks, 1e-12_f32).expect("gpu batched chol256");

    let mut max_abs_diff = 0.0_f64;
    for (b, h) in h_blocks.iter().enumerate() {
        let mut l_cpu = h.clone();
        crate::dsv41_ldlq_linalg::cholesky_panel_lower_f64(&mut l_cpu, 256, 0.0);
        for i in 0..256 {
            l_cpu[i * 256 + i + 1..(i + 1) * 256].fill(0.0);
        }
        let g_blk = &gpu_buf[b * 256 * 256..(b + 1) * 256 * 256];
        for (&gv, &cv) in g_blk.iter().zip(&l_cpu) {
            max_abs_diff = max_abs_diff.max((f64::from(gv) - cv).abs());
        }
    }
    assert!(
        max_abs_diff < 1e-4,
        "gpu_batched_chol256_f32 max_abs_diff={max_abs_diff:.3e}"
    );
}
