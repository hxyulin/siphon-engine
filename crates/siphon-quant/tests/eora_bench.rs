//! Integration tests and `#[ignore]` live checkpoint benchmarks for
//! Neutrino-2 inspired closed-form EoRA residual adapters and frequency-tiered LM-head probing
//! (`siphon_quant::dsv41_eora`).

use std::{fs, path::Path};

use anyhow::{Context as _, Result};
use half::bf16;
use safetensors::{Dtype, SafeTensors};
use siphon_quant::dsv41_eora::{
    EoraConfig, EoraWeighting, FreqTieredHeadConfig, HeadHotFormat, HeadTailQuant,
    compute_eora_factors, evaluate_eora_on_weight_matrix, probe_frequency_tiered_head,
    quantize_dequant_nvfp4_matrix, quantize_dequant_t16_matrix, run_checkpoint_eora_probe,
    write_peft_eora_adapter,
};

/// Deterministic SplitMix64 PRNG for reproducible tests.
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = (self.next_unit() + 1e-12).min(1.0);
        let u2 = self.next_unit();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

fn make_structured_weight(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let r = 16usize.min(rows).min(cols);
    let u: Vec<f64> = (0..rows * r).map(|_| rng.next_normal() * 0.22).collect();
    let v: Vec<f64> = (0..r * cols).map(|_| rng.next_normal() * 0.22).collect();
    let mut out = vec![0.0_f32; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            let mut val = rng.next_normal() * 0.035;
            for k in 0..r {
                val += u[i * r + k] * v[k * cols + j] / (k as f64 + 1.0).sqrt();
            }
            out[i * cols + j] = val as f32;
        }
    }
    out
}

#[test]
fn eora_rank_monotonicity_and_sqnr_gain() {
    let (out_dim, in_dim) = (192, 128);
    let w_ref = make_structured_weight(out_dim, in_dim, 0xA11C_E001);
    let w_quant = quantize_dequant_nvfp4_matrix(&w_ref, out_dim, in_dim).expect("nvfp4");

    let ranks = [4, 8, 16, 32, 64];
    let evals = evaluate_eora_on_weight_matrix(
        &w_ref,
        &w_quant,
        out_dim,
        in_dim,
        &ranks,
        EoraWeighting::Unweighted,
    )
    .expect("eora eval");

    let mut prev_sqnr = evals[0].0.base_sqnr_db;
    let mut prev_frob_red = 0.0_f64;
    for (rep, fac) in &evals {
        assert_eq!(rep.adapter_bytes_bf16, fac.adapter_bytes_bf16());
        assert!(
            rep.eora_sqnr_db > prev_sqnr,
            "expected monotonic SQNR gain at rank {}: {:.3} <= {:.3}",
            rep.rank,
            rep.eora_sqnr_db,
            prev_sqnr
        );
        assert!(
            rep.frobenius_reduction_pct > prev_frob_red,
            "expected monotonic Frobenius reduction at rank {}",
            rep.rank
        );
        prev_sqnr = rep.eora_sqnr_db;
        prev_frob_red = rep.frobenius_reduction_pct;
    }
    assert!(
        evals.last().expect("last").0.sqnr_gain_db > 3.0,
        "expected >3 dB SQNR gain at rank 64"
    );
}

#[test]
fn eora_hessian_weighting_beats_unweighted_svd_full_covariance() {
    let (out_dim, in_dim) = (96, 64);
    let w_ref = make_structured_weight(out_dim, in_dim, 0xBEEF_0042);
    let w_quant = quantize_dequant_nvfp4_matrix(&w_ref, out_dim, in_dim).expect("nvfp4");

    // Build a non-diagonal anisotropic PSD covariance H = X^T X / N where 6 rotated activation
    // directions carry ~200x variance compared to isotropic background noise.
    let mut rng = Rng::new(0xC0DE_5555);
    let n_act = 128usize;
    let n_hot = 6usize;
    let basis: Vec<f64> = (0..n_hot * in_dim).map(|_| rng.next_normal()).collect();
    let mut h_full = vec![0.0_f64; in_dim * in_dim];
    for _ in 0..n_act {
        let mut x = vec![0.0_f64; in_dim];
        for k in 0..n_hot {
            let z = rng.next_normal() * 14.0;
            for j in 0..in_dim {
                x[j] += z * basis[k * in_dim + j];
            }
        }
        for xj in &mut x {
            *xj += rng.next_normal() * 0.2;
        }
        for i in 0..in_dim {
            for j in 0..in_dim {
                h_full[i * in_dim + j] += x[i] * x[j] / n_act as f64;
            }
        }
    }

    let cfg = EoraConfig::new(8);
    let (unw_fac, _) = compute_eora_factors(
        &w_ref,
        &w_quant,
        out_dim,
        in_dim,
        cfg,
        EoraWeighting::Unweighted,
    )
    .expect("unweighted");
    let (_, hess_rep) = compute_eora_factors(
        &w_ref,
        &w_quant,
        out_dim,
        in_dim,
        cfg,
        EoraWeighting::FullCovariance(&h_full),
    )
    .expect("hessian");

    // Measure exact output MSE tr((Delta - B A) H (Delta - B A)^T) for unweighted EoRA.
    let unw_delta = unw_fac.reconstruct_delta_f32();
    let rem_unw: Vec<f64> = w_ref
        .iter()
        .zip(w_quant.iter())
        .zip(unw_delta.iter())
        .map(|((&r, &q), &d)| f64::from(r) - f64::from(q) - f64::from(d))
        .collect();
    let w_ref_f64: Vec<f64> = w_ref.iter().map(|&v| f64::from(v)).collect();

    let quad_form = |m: &[f64]| -> f64 {
        let mut total = 0.0_f64;
        for row in m.chunks_exact(in_dim) {
            for i in 0..in_dim {
                let mut hi = 0.0_f64;
                for j in 0..in_dim {
                    hi += h_full[i * in_dim + j] * row[j];
                }
                total += row[i] * hi;
            }
        }
        total
    };
    let sig_energy = quad_form(&w_ref_f64);
    let unw_err_energy = quad_form(&rem_unw);
    let unw_weighted_sqnr = 10.0 * (sig_energy / unw_err_energy).log10();

    assert!(
        hess_rep.weighted_eora_sqnr_db > unw_weighted_sqnr + 3.0,
        "full-Hessian EoRA ({:.2} dB) must strictly beat unweighted SVD ({:.2} dB)",
        hess_rep.weighted_eora_sqnr_db,
        unw_weighted_sqnr
    );
}

#[test]
fn eora_peft_export_structure_and_tensor_roundtrip() {
    let (out_dim, in_dim, rank) = (64, 48, 8);
    let w_ref = make_structured_weight(out_dim, in_dim, 999);
    let w_quant = quantize_dequant_nvfp4_matrix(&w_ref, out_dim, in_dim).expect("nvfp4");
    let (fac, _) = compute_eora_factors(
        &w_ref,
        &w_quant,
        out_dim,
        in_dim,
        EoraConfig::new(rank),
        EoraWeighting::Unweighted,
    )
    .expect("eora");

    let dir = tempfile::tempdir().expect("tempdir");
    let key = "model.layers.0.self_attn.q_a_proj".to_string();
    write_peft_eora_adapter(dir.path(), "deepseek-v4.1-flash", rank, &[(key, &fac)])
        .expect("write peft");

    // Validate adapter_config.json schema expected by HuggingFace PEFT & Siphon `--lora`.
    let cfg_text = fs::read_to_string(dir.path().join("adapter_config.json")).expect("cfg");
    let cfg_val: serde_json::Value = serde_json::from_str(&cfg_text).expect("json");
    assert_eq!(cfg_val["peft_type"], "LORA");
    assert_eq!(cfg_val["r"], rank);
    assert_eq!(cfg_val["lora_alpha"], rank);
    assert_eq!(cfg_val["lora_dropout"], 0.0);
    assert_eq!(cfg_val["bias"], "none");
    assert_eq!(cfg_val["fan_in_fan_out"], false);
    assert_eq!(cfg_val["inference_mode"], true);
    assert_eq!(cfg_val["base_model_name_or_path"], "deepseek-v4.1-flash");

    // Validate adapter_model.safetensors tensor names, dtypes, shapes, and BF16 values.
    let st_bytes = fs::read(dir.path().join("adapter_model.safetensors")).expect("safetensors");
    let st = SafeTensors::deserialize(&st_bytes).expect("parse safetensors");
    let ta = st
        .tensor("model.layers.0.self_attn.q_a_proj.lora_A.weight")
        .expect("lora_A");
    let tb = st
        .tensor("model.layers.0.self_attn.q_a_proj.lora_B.weight")
        .expect("lora_B");
    assert_eq!(ta.dtype(), Dtype::BF16);
    assert_eq!(tb.dtype(), Dtype::BF16);
    assert_eq!(ta.shape(), &[rank, in_dim]);
    assert_eq!(tb.shape(), &[out_dim, rank]);

    let a_rt: Vec<f32> = ta
        .data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| bf16::from_le_bytes(*c).to_f32())
        .collect();
    let max_a_diff = a_rt
        .iter()
        .zip(fac.lora_a.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_a_diff < 1e-2,
        "BF16 roundtrip diff too large: {max_a_diff}"
    );
}

#[test]
fn freq_tiered_head_zipf_kl_and_memory_savings() {
    let (vocab, hidden, hot_k) = (2_048, 256, 256);
    let w_ref = make_structured_weight(vocab, hidden, 0xFACE_1234);
    let mut rng = Rng::new(0x5555_1111);
    let inv_sqrt_h = (hidden as f64).sqrt().recip();
    let samples: Vec<f32> = (0..24 * hidden)
        .map(|_| (rng.next_normal() * inv_sqrt_h) as f32)
        .collect();

    // Test both NVFP4 tail and T16 K=4 tail.
    for tail_quant in [HeadTailQuant::Nvfp4, HeadTailQuant::T16 { k_bits: 4 }] {
        let rep = probe_frequency_tiered_head(
            &w_ref,
            vocab,
            hidden,
            &samples,
            FreqTieredHeadConfig {
                hot_k,
                zipf_alpha: 1.07,
                zipf_prior_strength: 1.0,
                hot_format: HeadHotFormat::Bf16,
                tail_quant,
            },
        )
        .expect("head probe");

        assert!(rep.zipf_hot_mass_pct > 50.0);
        assert!(
            rep.tiered_weighted_mse < rep.uniform_tail_weighted_mse * 0.45,
            "tiered weighted MSE ({:.6}) should be <45% of uniform tail ({:.6}) for {tail_quant:?}",
            rep.tiered_weighted_mse,
            rep.uniform_tail_weighted_mse
        );
        assert!(
            rep.tiered_kl_nats < rep.uniform_tail_kl_nats * 0.45,
            "tiered KL ({:.6}) should be <45% of uniform tail ({:.6}) for {tail_quant:?}",
            rep.tiered_kl_nats,
            rep.uniform_tail_kl_nats
        );
        assert!(rep.tiered_top1_agree >= rep.uniform_tail_top1_agree);
        assert!(rep.saved_vs_bf16_pct > 55.0);
    }

    // Also smoke-test T16 matrix quantization helper directly.
    let w_t16 = quantize_dequant_t16_matrix(&w_ref[..64 * hidden], 64, hidden, 4).expect("t16");
    assert_eq!(w_t16.len(), 64 * hidden);
}

#[test]
#[ignore = "live checkpoint EoRA + frequency-tiered head probe: set SIPHON_MODEL (optional SIPHON_EORA_REF)"]
fn bench_eora_real_checkpoint() -> Result<()> {
    let model_path = std::env::var("SIPHON_EORA_QUANT")
        .or_else(|_| std::env::var("SIPHON_MODEL"))
        .context("set SIPHON_MODEL=/path/to/checkpoint to run bench_eora_real_checkpoint")?;
    let ref_path = std::env::var("SIPHON_EORA_REF").ok();
    run_checkpoint_eora_probe(
        Path::new(&model_path),
        ref_path.as_deref().map(Path::new),
        &[8, 16, 32, 64],
    )
}
