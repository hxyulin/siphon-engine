use super::*;

fn next_f32(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = ((*state >> 40) as u32) as f32 / (1u32 << 24) as f32;
    bits * 2.0 - 1.0
}

fn make_spd_f64(dim: usize, seed: u64) -> Vec<f64> {
    let mut rng = seed;
    let rank = 32usize.min(dim);
    let x: Vec<f64> = (0..rank * dim)
        .map(|_| f64::from(next_f32(&mut rng)))
        .collect();
    let mut a = vec![0.0_f64; dim * dim];
    for r in 0..rank {
        for i in 0..dim {
            let xi = x[r * dim + i];
            for j in 0..=i {
                a[i * dim + j] += xi * x[r * dim + j];
            }
        }
    }
    for i in 0..dim {
        a[i * dim + i] += 4.0;
        for j in 0..i {
            a[j * dim + i] = a[i * dim + j];
        }
    }
    a
}

#[test]
fn h256_matrix_is_symmetric_orthogonal_and_matches_fwht() {
    let h256 = build_h256_matrix_f64();
    for i in 0..256 {
        for j in 0..256 {
            assert!((h256[i * 256 + j] - h256[j * 256 + i]).abs() < 1e-15);
        }
    }
    let mut rng = 0x1234_5678_u64;
    let v: Vec<f64> = (0..256).map(|_| f64::from(next_f32(&mut rng))).collect();
    let mul = |x: &[f64]| -> Vec<f64> {
        (0..256)
            .map(|i| (0..256).map(|j| h256[i * 256 + j] * x[j]).sum())
            .collect()
    };
    let z = mul(&mul(&v));
    let max_err = v
        .iter()
        .zip(&z)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_err < 1e-13, "H_256^2 != I (max_err={max_err})");
}

#[test]
fn cpu_panel_cholesky_exact_f64_and_f32() {
    let n = 64usize;
    let a64 = make_spd_f64(n, 0x9988_7766);
    let mut l64 = a64.clone();
    cholesky_panel_lower_f64(&mut l64, n, 0.25);
    let mut max_err64 = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let prod: f64 = (0..=i.min(j))
                .map(|k| l64[i * n + k] * l64[j * n + k])
                .sum();
            let expected = a64[i * n + j] + if i == j { 0.25 } else { 0.0 };
            max_err64 = max_err64.max((prod - expected).abs());
        }
    }
    assert!(max_err64 < 1e-12, "f64 panel chol max_err={max_err64}");

    let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
    let mut l32 = a32.clone();
    cholesky_panel_lower_f32(&mut l32, n, 0.25);
    let mut max_err32 = 0.0_f32;
    for i in 0..n {
        for j in 0..n {
            let prod: f32 = (0..=i.min(j))
                .map(|k| l32[i * n + k] * l32[j * n + k])
                .sum();
            let expected = a32[i * n + j] + if i == j { 0.25 } else { 0.0 };
            max_err32 = max_err32.max((prod - expected).abs());
        }
    }
    assert!(max_err32 < 1e-4, "f32 panel chol max_err={max_err32}");
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
#[expect(
    clippy::similar_names,
    reason = "paired host_*/dev_* parity variables compare CPU vs GPU results"
)]
fn gpu_cublas_linalg_matches_cpu_fp64_reference() {
    if !cublas_linalg_available() {
        eprintln!("skipping GPU cuBLAS linalg parity test: cuBLAS unavailable");
        return;
    }
    let (dim, seq) = (512usize, 128usize);
    let mut rng = 0xCAFE_BABE_u64;
    let x_q: Vec<f32> = (0..seq * dim).map(|_| next_f32(&mut rng)).collect();
    let x_ref: Vec<f32> = x_q
        .iter()
        .enumerate()
        .map(|(idx, &v)| {
            v * 0.92 + 0.05 * next_f32(&mut rng) + if idx % 7 == 0 { 0.02 } else { 0.0 }
        })
        .collect();
    let max_diff64 = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    };

    let h_cpu = crate::dsv41_ldlq::collect_h_ffn_f64_cpu(&x_q, seq, dim);
    let h_gpu = gpu_collect_h_ffn_f64(&x_q, seq, dim).expect("gpu H_ffn");
    assert!(max_diff64(&h_cpu, &h_gpu) < 1e-11);

    let c_cpu = crate::dsv41_ldlq::collect_cross_cov_f64_cpu(&x_q, &x_ref, seq, dim);
    let c_gpu = gpu_collect_cross_cov_f64(&x_q, &x_ref, seq, dim).expect("gpu C_qd");
    assert!(max_diff64(&c_cpu, &c_gpu) < 1e-11);

    let fwht_gpu = gpu_fwht_2d_block256_f64(&h_cpu, dim).expect("gpu 2D FWHT");
    let fwht_rt = gpu_fwht_2d_block256_f64(&fwht_gpu, dim).expect("gpu 2D FWHT roundtrip");
    assert!(max_diff64(&h_cpu, &fwht_rt) < 1e-11);

    let blocks: Vec<Vec<f64>> = (0u64..4).map(|i| make_spd_f64(256, 0x100 + i)).collect();
    let rot_blocks = gpu_fwht_2d_blocks_256_f64(&blocks).expect("batched 256 FWHT");
    let rt_blocks = gpu_fwht_2d_blocks_256_f64(&rot_blocks).expect("batched 256 FWHT rt");
    for (a, b) in blocks.iter().zip(&rt_blocks) {
        assert!(max_diff64(a, b) < 1e-11);
    }

    let a_spd = make_spd_f64(dim, 0xABCD_EF01);
    let mut l_cpu = a_spd.clone();
    crate::dsv41_ldlq::cholesky_lower_f64_inplace_cpu(&mut l_cpu, dim);
    for i in 0..dim {
        l_cpu[i * dim + (i + 1)..(i + 1) * dim].fill(0.0);
    }
    let mut l_gpu64 = a_spd.clone();
    gpu_blocked_cholesky_f64(&mut l_gpu64, dim).expect("gpu chol f64");
    assert!(max_diff64(&l_cpu, &l_gpu64) < 1e-10);

    let mut l_gpu32: Vec<f32> = a_spd.iter().map(|&v| v as f32).collect();
    gpu_blocked_cholesky_f32(&mut l_gpu32, dim).expect("gpu chol f32");
    let chol32_err = l_cpu
        .iter()
        .zip(&l_gpu32)
        .map(|(&a, &b)| (a - f64::from(b)).abs())
        .fold(0.0_f64, f64::max);
    assert!(chol32_err < 1e-3, "gpu chol f32 max_err={chol32_err}");

    let x_gpu = gpu_ridge_solve_f64(&l_gpu64, &c_cpu, dim).expect("gpu ridge solve");
    let mut max_res = 0.0_f64;
    for i in (0..dim).step_by(17) {
        for j in (0..dim).step_by(19) {
            let prod: f64 = (0..dim)
                .map(|k| a_spd[i * dim + k] * x_gpu[k * dim + j])
                .sum();
            max_res = max_res.max((prod - c_cpu[i * dim + j]).abs());
        }
    }
    assert!(max_res < 1e-9, "gpu ridge solve residual={max_res}");

    let t_cpu = crate::dsv41_ldlq::compute_full_dim_comp_rot_from_hqq_f32_cpu(
        &h_cpu, &x_q, &x_ref, seq, dim, 0.75, 1.0,
    )
    .expect("cpu comp_rot");
    let t_gpu = gpu_compute_full_dim_comp_rot_f32(Some(&h_cpu), &x_q, &x_ref, seq, dim, 0.75, 1.0)
        .expect("gpu comp_rot")
        .expect("some comp_rot");
    let t_err = t_cpu
        .iter()
        .zip(&t_gpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(t_err < 1e-5, "gpu comp_rot max_err={t_err}");
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
fn gpu_cublas_5120_speedup_benchmark() {
    if !cublas_linalg_available() {
        return;
    }
    let (dim, seq) = (5120usize, 512usize);
    let mut rng = 0x5120_0001_u64;
    let x_q: Vec<f32> = (0..seq * dim).map(|_| next_f32(&mut rng) * 0.1).collect();
    let x_ref: Vec<f32> = x_q
        .iter()
        .map(|&v| v * 0.95 + 0.01 * next_f32(&mut rng))
        .collect();
    let _ = gpu_collect_h_ffn_f64(&x_q[..64 * 256], 64, 256).expect("warmup");
    let h_gpu = gpu_collect_h_ffn_f64(&x_q, seq, dim).expect("gpu h_ffn 5120");
    let l_gpu =
        gpu_build_full_dim_cholesky_from_h_f64(&h_gpu, dim, 0.20).expect("gpu fwht+chol 5120");
    let t_rot_gpu =
        gpu_compute_full_dim_comp_rot_f32(Some(&h_gpu), &x_q, &x_ref, seq, dim, 0.75, 1.0)
            .expect("gpu comp_rot 5120")
            .expect("some comp_rot 5120");
    assert_eq!((l_gpu.len(), t_rot_gpu.len()), (dim * dim, dim * dim));
    assert!(l_gpu[0].is_finite() && l_gpu[0] > 0.0 && t_rot_gpu[0].is_finite());
}

#[test]
fn matmul_auto_nn_matches_fp64_reference() {
    let mut rng = 0x51a0_aa01_u64;
    let (rows, inner, cols) = (24usize, 128usize, 48usize);
    let lhs: Vec<f32> = (0..rows * inner).map(|_| next_f32(&mut rng)).collect();
    let rhs: Vec<f32> = (0..inner * cols).map(|_| next_f32(&mut rng)).collect();
    let prod = matmul_f32_auto(&lhs, &rhs, rows, inner, cols);
    let mut max_err = 0.0_f64;
    for r in 0..rows {
        for c in 0..cols {
            let exact: f64 = (0..inner)
                .map(|k| f64::from(lhs[r * inner + k]) * f64::from(rhs[k * cols + c]))
                .sum();
            max_err = max_err.max((f64::from(prod[r * cols + c]) - exact).abs());
        }
    }
    let tol = if cublas_linalg_available() {
        1e-2
    } else {
        1e-4
    };
    assert!(
        max_err < tol,
        "matmul_f32_auto max_err={max_err} (tol={tol})"
    );
}

#[test]
fn accumulate_w2_diag_blocks_matches_reference_and_gpu_parity() {
    let mut rng = 0x51a0_aa02_u64;
    let (inter, n_slots, n_exp) = (512usize, 64usize, 6usize);
    let hidden: Vec<f32> = (0..n_slots * inter)
        .map(|_| next_f32(&mut rng) * 0.5)
        .collect();
    let mut routed_by_exp: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
    for slot in 0..n_slots {
        routed_by_exp[slot % (n_exp - 1)].push((slot, 0.2 + 0.8 * next_f32(&mut rng).abs()));
    }
    let non_empty: Vec<usize> = (0..n_exp)
        .filter(|&e| !routed_by_exp[e].is_empty())
        .collect();

    let cpu = accumulate_w2_diag_blocks_cpu_f64(&hidden, inter, &routed_by_exp, &non_empty);
    let auto = accumulate_w2_diag_blocks_auto_f64(&hidden, inter, &routed_by_exp, &non_empty);
    assert_eq!(cpu.len(), auto.len());
    let mut max_diff = 0.0_f64;
    for (a, b) in cpu.iter().zip(&auto) {
        assert_eq!((a.0, a.1, a.2.len()), (b.0, b.1, b.2.len()));
        for (ha, hb) in a.2.iter().zip(&b.2) {
            for (&va, &vb) in ha.iter().zip(hb) {
                max_diff = max_diff.max((va - vb).abs());
            }
        }
    }
    assert!(max_diff < 1e-10, "auto vs cpu max_diff={max_diff:e}");

    let (e0, nt0, ref blocks0) = cpu[0];
    assert_eq!((e0, nt0), (0, routed_by_exp[0].len()));
    let mut diag_err = 0.0_f64;
    for ch in 0..2 {
        for i in 0..256 {
            let expect: f64 = routed_by_exp[0]
                .iter()
                .map(|&(slot, rw)| {
                    let v = f64::from(hidden[slot * inter + ch * 256 + i]) * f64::from(rw);
                    v * v
                })
                .sum();
            diag_err = diag_err.max((blocks0[ch][i * 256 + i] - expect).abs());
        }
    }
    assert!(diag_err < 1e-11, "H_w2 diag_err={diag_err:e}");
}
