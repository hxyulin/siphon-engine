//! Neutrino-2 inspired closed-form EoRA (Eigenspace Low-Rank Approximation) residual
//! quantization adapters and frequency-tiered LM-head / embedding quantization probe.
//!
//! 1. **Closed-form EoRA** ([`compute_eora_factors`]): computes optimal rank-`r` LoRA factors
//!    `B [out_dim, r]` and `A [r, in_dim]` minimizing `|| (W_ref - W_quant - B A) C ||_F` via
//!    fast randomized truncated SVD (`q = 2` power iterations, `p = 8` oversampling, 2-pass MGS,
//!    cyclic Jacobi eigen), supporting unweighted (`C = I`), diagonal covariance, and full
//!    Hessian covariance (`H = L L^T`, `C = L`), plus HuggingFace PEFT export
//!    ([`write_peft_eora_adapter`]) loadable by Siphon's `--lora`.
//! 2. **Frequency-Tiered Head Probe** ([`probe_frequency_tiered_head`]): evaluates keeping the
//!    top-`hot_k` vocabulary rows in BF16/FP8 while quantizing tail rows to NVFP4 or T16 under
//!    a Zipf token-frequency distribution.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};
use safetensors::{Dtype, tensor::TensorView};
use serde::Serialize;

use siphon_runtime::{
    absvq::dequant_nvfp4_row,
    nvfp4_host::{
        E2M1_LUT, bf16_bits_to_f32, dequant_fp8_b128_to_bf16, dequant_mxfp8_to_bf16,
        fp8_e4m3_to_f32,
    },
    t16::{dequant_t16_row, encode_row_t16, t16_chunk_bytes},
    weight_loader::ShardIndex,
};

/// Default randomized-SVD power-iteration count (`q = 2`).
pub const DEFAULT_EORA_POWER_ITERS: usize = 2;
/// Default randomized-SVD oversampling width (`p = 8`).
pub const DEFAULT_EORA_OVERSAMPLING: usize = 8;
/// Default Cholesky/covariance diagonal damping for numerical stability.
pub const DEFAULT_EORA_DAMPING: f64 = 1e-6;
/// Default deterministic PRNG seed for randomized subspace sketching.
pub const DEFAULT_EORA_SEED: u64 = 0xE0AA_2026_0001_5EED;

/// Input-covariance weighting `C` for closed-form EoRA minimizing `|| (Delta - B A) C ||_F`.
#[derive(Debug, Clone, Copy)]
pub enum EoraWeighting<'a> {
    /// Unweighted Frobenius norm (`C = I`).
    Unweighted,
    /// Diagonal activation covariance `h[0..in_dim]` (`C = diag(sqrt(h_j + damping))`).
    DiagCovariance(&'a [f64]),
    /// Full symmetric PSD activation covariance `H [in_dim, in_dim]` (`H + damping*I = L L^T`).
    FullCovariance(&'a [f64]),
}

/// Configuration for closed-form EoRA decomposition.
#[derive(Debug, Clone, Copy)]
pub struct EoraConfig {
    /// Target LoRA rank `r`.
    pub rank: usize,
    /// Randomized subspace power iterations `q` (default `2`).
    pub power_iters: usize,
    /// Randomized subspace oversampling `p` (default `8`).
    pub oversampling: usize,
    /// Diagonal regularization added to covariance/Hessian before Cholesky/sqrt.
    pub damping: f64,
    /// Deterministic PRNG seed for the Gaussian test matrix.
    pub seed: u64,
}

impl EoraConfig {
    /// Creates an [`EoraConfig`] with the given `rank` and standard defaults (`q = 2, p = 8`).
    #[must_use]
    pub const fn new(rank: usize) -> Self {
        Self {
            rank,
            power_iters: DEFAULT_EORA_POWER_ITERS,
            oversampling: DEFAULT_EORA_OVERSAMPLING,
            damping: DEFAULT_EORA_DAMPING,
            seed: DEFAULT_EORA_SEED,
        }
    }
}

/// Computed rank-`r` EoRA adapter factors `B [out_dim, rank]` and `A [rank, in_dim]` such that
/// `W_quant + B @ A ≈ W_ref`.
#[derive(Debug, Clone)]
pub struct EoraFactors {
    /// Output dimension (rows of `W`).
    pub out_dim: usize,
    /// Input dimension (columns of `W`).
    pub in_dim: usize,
    /// Adapter rank `r`.
    pub rank: usize,
    /// Row-major `A` factor `[rank, in_dim]`.
    pub lora_a: Vec<f32>,
    /// Row-major `B` factor `[out_dim, rank]`.
    pub lora_b: Vec<f32>,
    /// Leading `rank` singular values of the weighted residual `(W_ref - W_quant) C`.
    pub singular_values: Vec<f64>,
}

impl EoraFactors {
    /// Adapter storage size in bytes when exported in BF16.
    #[must_use]
    pub const fn adapter_bytes_bf16(&self) -> usize {
        (self.out_dim * self.rank + self.rank * self.in_dim) * 2
    }

    /// Adapter storage size in bytes when exported in F32.
    #[must_use]
    pub const fn adapter_bytes_f32(&self) -> usize {
        (self.out_dim * self.rank + self.rank * self.in_dim) * 4
    }

    /// Reconstructs the dense low-rank correction `B @ A` (`[out_dim, in_dim]` row-major `f32`).
    #[must_use]
    pub fn reconstruct_delta_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.out_dim * self.in_dim];
        if self.rank == 0 {
            return out;
        }
        for i in 0..self.out_dim {
            let b_row = &self.lora_b[i * self.rank..(i + 1) * self.rank];
            let o_row = &mut out[i * self.in_dim..(i + 1) * self.in_dim];
            for (k, &b_ik) in b_row.iter().enumerate() {
                if b_ik == 0.0 {
                    continue;
                }
                let a_row = &self.lora_a[k * self.in_dim..(k + 1) * self.in_dim];
                for (dst, &a_kj) in o_row.iter_mut().zip(a_row.iter()) {
                    *dst += b_ik * a_kj;
                }
            }
        }
        out
    }

    /// Returns `W_quant + B @ A` (`[out_dim, in_dim]` row-major `f32`).
    pub fn apply_to_quant_f32(&self, w_quant: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            w_quant.len() == self.out_dim * self.in_dim,
            "w_quant len {} != {}*{}",
            w_quant.len(),
            self.out_dim,
            self.in_dim
        );
        let delta = self.reconstruct_delta_f32();
        Ok(w_quant
            .iter()
            .zip(delta.iter())
            .map(|(&q, &d)| q + d)
            .collect())
    }
}

/// Exact quality and storage report for an EoRA residual adapter on one weight matrix.
#[derive(Debug, Clone)]
pub struct EoraReport {
    /// Output rows of the projection matrix.
    pub out_dim: usize,
    /// Input columns of the projection matrix.
    pub in_dim: usize,
    /// Adapter rank `r`.
    pub rank: usize,
    /// Baseline unweighted Frobenius SQNR (dB).
    pub base_sqnr_db: f64,
    /// Post-EoRA unweighted Frobenius SQNR (dB).
    pub eora_sqnr_db: f64,
    /// Unweighted SQNR improvement (`eora_sqnr_db - base_sqnr_db` in dB).
    pub sqnr_gain_db: f64,
    /// Baseline covariance-weighted SQNR (dB).
    pub weighted_base_sqnr_db: f64,
    /// Post-EoRA covariance-weighted SQNR (dB).
    pub weighted_eora_sqnr_db: f64,
    /// Covariance-weighted SQNR improvement (dB).
    pub weighted_sqnr_gain_db: f64,
    /// Percentage reduction in weighted residual Frobenius norm.
    pub frobenius_reduction_pct: f64,
    /// Adapter size in BF16 bytes (`(out_dim * rank + rank * in_dim) * 2`).
    pub adapter_bytes_bf16: usize,
}

struct SplitMix64(u64);

impl SplitMix64 {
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

    fn next_normal_f64(&mut self) -> f64 {
        let u1 = ((self.next_u64() >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
        let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Lower-triangular Cholesky factorization `A + damping * I = L L^T` in row-major `f64`.
fn cholesky_lower_f64(sym_mat: &[f64], dim: usize, damping: f64) -> Result<Vec<f64>> {
    ensure!(
        sym_mat.len() == dim * dim,
        "covariance matrix len {} != {}*{}",
        sym_mat.len(),
        dim,
        dim
    );
    let mut lower = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        let row_i = i * dim;
        for j in 0..i {
            let row_j = j * dim;
            let mut sum = f64::midpoint(sym_mat[row_i + j], sym_mat[row_j + i]);
            for k in 0..j {
                sum -= lower[row_i + k] * lower[row_j + k];
            }
            let diag = lower[row_j + j];
            lower[row_i + j] = if diag > 1e-18 { sum / diag } else { 0.0 };
        }
        let mut diag = sym_mat[row_i + i] + damping;
        for k in 0..i {
            let val = lower[row_i + k];
            diag -= val * val;
        }
        lower[row_i + i] = diag.max(1e-18).sqrt();
    }
    Ok(lower)
}

/// Solves `X @ L = RHS` (`[rows, cols]`) for lower-triangular `L [cols, cols]` via backward
/// substitution on `L^T`.
fn solve_right_lower_tri_f64(rhs: &[f64], lower: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut sol = vec![0.0_f64; rows * cols];
    for row in 0..rows {
        let rhs_row = &rhs[row * cols..(row + 1) * cols];
        let sol_row = &mut sol[row * cols..(row + 1) * cols];
        for j in (0..cols).rev() {
            let mut acc = rhs_row[j];
            for k in (j + 1)..cols {
                acc -= sol_row[k] * lower[k * cols + j];
            }
            let diag = lower[j * cols + j];
            sol_row[j] = if diag > 1e-18 { acc / diag } else { 0.0 };
        }
    }
    sol
}

/// Computes `LHS @ RHS` (`[rows, cols] = [rows, inner] @ [inner, cols]`) in `f64`.
fn matmul_f64(lhs: &[f64], rhs: &[f64], rows: usize, inner: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols];
    if rows == 0 || inner == 0 || cols == 0 {
        return out;
    }
    let work = rows.saturating_mul(inner).saturating_mul(cols);
    let n_threads = if work >= 2_000_000 {
        std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(rows)
    } else {
        1
    };
    if n_threads <= 1 {
        matmul_rows_f64(lhs, rhs, &mut out, inner, cols);
    } else {
        let chunk_rows = rows.div_ceil(n_threads);
        std::thread::scope(|scope| {
            for (ti, out_chunk) in out.chunks_mut(chunk_rows * cols).enumerate() {
                let r0 = ti * chunk_rows;
                let r1 = (r0 + chunk_rows).min(rows);
                let lhs_slice = &lhs[r0 * inner..r1 * inner];
                scope.spawn(move || matmul_rows_f64(lhs_slice, rhs, out_chunk, inner, cols));
            }
        });
    }
    out
}

fn matmul_rows_f64(lhs: &[f64], rhs: &[f64], out: &mut [f64], inner: usize, cols: usize) {
    let rows = lhs.len() / inner;
    for i in 0..rows {
        let lhs_row = &lhs[i * inner..(i + 1) * inner];
        let out_row = &mut out[i * cols..(i + 1) * cols];
        for (p, &lhs_ip) in lhs_row.iter().enumerate() {
            if lhs_ip == 0.0 {
                continue;
            }
            let rhs_row = &rhs[p * cols..(p + 1) * cols];
            for (dst, &rhs_pj) in out_row.iter_mut().zip(rhs_row.iter()) {
                *dst += lhs_ip * rhs_pj;
            }
        }
    }
}

/// Computes `LHS^T @ RHS` (`[lhs_cols, rhs_cols] = [rows, lhs_cols]^T @ [rows, rhs_cols]`).
fn matmul_at_b_f64(
    lhs: &[f64],
    rhs: &[f64],
    rows: usize,
    lhs_cols: usize,
    rhs_cols: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; lhs_cols * rhs_cols];
    if rows == 0 || lhs_cols == 0 || rhs_cols == 0 {
        return out;
    }
    let work = rows.saturating_mul(lhs_cols).saturating_mul(rhs_cols);
    let n_threads = if work >= 2_000_000 {
        std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(rows)
    } else {
        1
    };
    if n_threads <= 1 {
        accum_at_b_f64(lhs, rhs, &mut out, lhs_cols, rhs_cols);
    } else {
        let chunk_rows = rows.div_ceil(n_threads);
        let partials: Vec<Vec<f64>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            let mut r0 = 0;
            while r0 < rows {
                let r1 = (r0 + chunk_rows).min(rows);
                let lhs_slice = &lhs[r0 * lhs_cols..r1 * lhs_cols];
                let rhs_slice = &rhs[r0 * rhs_cols..r1 * rhs_cols];
                handles.push(scope.spawn(move || {
                    let mut local = vec![0.0_f64; lhs_cols * rhs_cols];
                    accum_at_b_f64(lhs_slice, rhs_slice, &mut local, lhs_cols, rhs_cols);
                    local
                }));
                r0 = r1;
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("matmul_at_b worker panicked"))
                .collect()
        });
        for part in partials {
            for (dst, &src) in out.iter_mut().zip(part.iter()) {
                *dst += src;
            }
        }
    }
    out
}

fn accum_at_b_f64(lhs: &[f64], rhs: &[f64], out: &mut [f64], lhs_cols: usize, rhs_cols: usize) {
    let rows = lhs.len() / lhs_cols;
    for r in 0..rows {
        let lhs_row = &lhs[r * lhs_cols..(r + 1) * lhs_cols];
        let rhs_row = &rhs[r * rhs_cols..(r + 1) * rhs_cols];
        for (i, &lhs_ri) in lhs_row.iter().enumerate() {
            if lhs_ri == 0.0 {
                continue;
            }
            let out_row = &mut out[i * rhs_cols..(i + 1) * rhs_cols];
            for (dst, &rhs_rj) in out_row.iter_mut().zip(rhs_row.iter()) {
                *dst += lhs_ri * rhs_rj;
            }
        }
    }
}

/// Orthonormalizes columns of `mat` (`[rows, cols]` row-major) via 2-pass Modified Gram-Schmidt.
fn orthonormalize_columns_mgs(mat: &[f64], rows: usize, cols: usize) -> (Vec<f64>, usize) {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(cols);
    for col in 0..cols {
        let mut vec = vec![0.0_f64; rows];
        for row in 0..rows {
            vec[row] = mat[row * cols + col];
        }
        for _ in 0..2 {
            for prev in &basis {
                let dot: f64 = vec.iter().zip(prev.iter()).map(|(&x, &y)| x * y).sum();
                for (vi, &pi) in vec.iter_mut().zip(prev.iter()) {
                    *vi -= dot * pi;
                }
            }
        }
        let norm_sq: f64 = vec.iter().map(|&x| x * x).sum();
        if norm_sq > 1e-24 {
            let inv = norm_sq.sqrt().recip();
            for vi in &mut vec {
                *vi *= inv;
            }
            basis.push(vec);
        }
    }
    let eff = basis.len();
    let mut q_mat = vec![0.0_f64; rows * eff];
    for (c, col) in basis.iter().enumerate() {
        for r in 0..rows {
            q_mat[r * eff + c] = col[r];
        }
    }
    (q_mat, eff)
}

/// Exact cyclic Jacobi eigendecomposition of a symmetric `dim x dim` matrix `gram`, sorted
/// descending by eigenvalue.
fn symmetric_jacobi_eigen(gram: &[f64], dim: usize) -> (Vec<f64>, Vec<f64>) {
    if dim == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut mat = gram.to_vec();
    let mut vecs = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        vecs[i * dim + i] = 1.0;
    }

    for _ in 0..64 {
        let mut max_off = 0.0_f64;
        for p in 0..dim {
            for q in (p + 1)..dim {
                max_off = max_off.max(mat[p * dim + q].abs());
            }
        }
        if max_off <= 1e-15 {
            break;
        }
        for p in 0..dim {
            for q in (p + 1)..dim {
                let apq = mat[p * dim + q];
                if apq.abs() <= 1e-16 {
                    continue;
                }
                let app = mat[p * dim + p];
                let aqq = mat[q * dim + q];
                let tau = (aqq - app) / (2.0 * apq);
                let tan_th = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let cos_th = 1.0 / tan_th.hypot(1.0);
                let sin_th = tan_th * cos_th;

                mat[p * dim + p] = app - tan_th * apq;
                mat[q * dim + q] = aqq + tan_th * apq;
                mat[p * dim + q] = 0.0;
                mat[q * dim + p] = 0.0;

                for r in 0..dim {
                    if r != p && r != q {
                        let arp = mat[r * dim + p];
                        let arq = mat[r * dim + q];
                        let nrp = cos_th * arp - sin_th * arq;
                        let nrq = sin_th * arp + cos_th * arq;
                        mat[r * dim + p] = nrp;
                        mat[p * dim + r] = nrp;
                        mat[r * dim + q] = nrq;
                        mat[q * dim + r] = nrq;
                    }
                    let vrp = vecs[r * dim + p];
                    let vrq = vecs[r * dim + q];
                    vecs[r * dim + p] = cos_th * vrp - sin_th * vrq;
                    vecs[r * dim + q] = sin_th * vrp + cos_th * vrq;
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&i, &j| {
        mat[j * dim + j]
            .partial_cmp(&mat[i * dim + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut evals = Vec::with_capacity(dim);
    let mut sorted_vecs = vec![0.0_f64; dim * dim];
    for (new_c, &old_c) in order.iter().enumerate() {
        evals.push(mat[old_c * dim + old_c]);
        for r in 0..dim {
            sorted_vecs[r * dim + new_c] = vecs[r * dim + old_c];
        }
    }
    (evals, sorted_vecs)
}

/// Truncated SVD result `M ≈ U @ diag(S) @ V^T`.
#[derive(Debug, Clone)]
pub struct TruncatedSvd {
    /// Left singular vectors `[rows, rank]` row-major.
    pub u: Vec<f64>,
    /// Descending singular values `[rank]`.
    pub s: Vec<f64>,
    /// Transposed right singular vectors `V^T` `[rank, cols]` row-major.
    pub vt: Vec<f64>,
    /// Effective rank.
    pub rank: usize,
}

fn sketch_orthonormal_basis(
    m_mat: &[f64],
    rows: usize,
    cols: usize,
    sketch_k: usize,
    power_iters: usize,
    seed: u64,
) -> (Vec<f64>, usize) {
    let mut rng = SplitMix64::new(seed);
    let omega: Vec<f64> = (0..cols * sketch_k)
        .map(|_| rng.next_normal_f64())
        .collect();
    let sketch_y = matmul_f64(m_mat, &omega, rows, cols, sketch_k);
    let (mut basis_q, mut k_eff) = orthonormalize_columns_mgs(&sketch_y, rows, sketch_k);
    if k_eff == 0 {
        return (basis_q, 0);
    }
    for _ in 0..power_iters {
        let proj_z = matmul_at_b_f64(m_mat, &basis_q, rows, cols, k_eff);
        let (q_z, kz) = orthonormalize_columns_mgs(&proj_z, cols, k_eff);
        if kz == 0 {
            break;
        }
        let y_next = matmul_f64(m_mat, &q_z, rows, cols, kz);
        let (q_next, k_next) = orthonormalize_columns_mgs(&y_next, rows, kz);
        if k_next == 0 {
            break;
        }
        basis_q = q_next;
        k_eff = k_next;
    }
    (basis_q, k_eff)
}

/// Computes a fast randomized truncated SVD `M ≈ U @ diag(S) @ V^T` (Halko-Martinsson-Tropp
/// Algorithm 4.4 with `power_iters` subspace iterations and `oversampling` guard columns).
pub fn randomized_svd_f64(
    m_mat: &[f64],
    rows: usize,
    cols: usize,
    rank: usize,
    power_iters: usize,
    oversampling: usize,
    seed: u64,
) -> Result<TruncatedSvd> {
    ensure!(
        m_mat.len() == rows * cols,
        "matrix len {} != {}*{}",
        m_mat.len(),
        rows,
        cols
    );
    let max_r = rank.min(rows).min(cols);
    if max_r == 0 {
        return Ok(TruncatedSvd {
            u: Vec::new(),
            s: Vec::new(),
            vt: Vec::new(),
            rank: 0,
        });
    }

    let sketch_k = (max_r + oversampling).min(rows).min(cols);
    let (basis_q, k_eff) = sketch_orthonormal_basis(m_mat, rows, cols, sketch_k, power_iters, seed);
    if k_eff == 0 {
        return Ok(TruncatedSvd {
            u: vec![0.0; rows * max_r],
            s: vec![0.0; max_r],
            vt: vec![0.0; max_r * cols],
            rank: max_r,
        });
    }

    // Project onto basis: B_small = Q^T @ M [k_eff, cols], then eigendecompose B_small B_small^T.
    let b_small = matmul_at_b_f64(&basis_q, m_mat, rows, k_eff, cols);
    let mut gram = vec![0.0_f64; k_eff * k_eff];
    for i in 0..k_eff {
        let bi = &b_small[i * cols..(i + 1) * cols];
        for j in i..k_eff {
            let bj = &b_small[j * cols..(j + 1) * cols];
            let dot: f64 = bi.iter().zip(bj.iter()).map(|(&x, &y)| x * y).sum();
            gram[i * k_eff + j] = dot;
            gram[j * k_eff + i] = dot;
        }
    }

    let (evals, w_evecs) = symmetric_jacobi_eigen(&gram, k_eff);
    let r_eff = max_r.min(k_eff);
    let mut w_top = vec![0.0_f64; k_eff * r_eff];
    for row in 0..k_eff {
        w_top[row * r_eff..(row + 1) * r_eff]
            .copy_from_slice(&w_evecs[row * k_eff..row * k_eff + r_eff]);
    }
    let u_r = matmul_f64(&basis_q, &w_top, rows, k_eff, r_eff);
    let s_vals: Vec<f64> = evals[..r_eff]
        .iter()
        .map(|&ev| ev.max(0.0).sqrt())
        .collect();
    let s_thresh = (s_vals.first().copied().unwrap_or(0.0) * 1e-13).max(1e-18);

    let wt_b = matmul_at_b_f64(&w_top, &b_small, k_eff, r_eff, cols);
    let mut vt_r = vec![0.0_f64; r_eff * cols];
    for i in 0..r_eff {
        if s_vals[i] > s_thresh {
            let inv_s = s_vals[i].recip();
            for (dst, &val) in vt_r[i * cols..(i + 1) * cols]
                .iter_mut()
                .zip(wt_b[i * cols..(i + 1) * cols].iter())
            {
                *dst = val * inv_s;
            }
        }
    }

    if r_eff == max_r {
        return Ok(TruncatedSvd {
            u: u_r,
            s: s_vals,
            vt: vt_r,
            rank: r_eff,
        });
    }

    let mut u_pad = vec![0.0_f64; rows * max_r];
    for row in 0..rows {
        u_pad[row * max_r..row * max_r + r_eff]
            .copy_from_slice(&u_r[row * r_eff..(row + 1) * r_eff]);
    }
    let mut s_pad = vec![0.0_f64; max_r];
    s_pad[..r_eff].copy_from_slice(&s_vals);
    let mut vt_pad = vec![0.0_f64; max_r * cols];
    vt_pad[..r_eff * cols].copy_from_slice(&vt_r);
    Ok(TruncatedSvd {
        u: u_pad,
        s: s_pad,
        vt: vt_pad,
        rank: max_r,
    })
}

enum WeightingFactor {
    Identity,
    Diag(Vec<f64>),
    CholLower(Vec<f64>),
}

impl WeightingFactor {
    fn from_spec(weighting: EoraWeighting<'_>, in_dim: usize, damping: f64) -> Result<Self> {
        match weighting {
            EoraWeighting::Unweighted => Ok(Self::Identity),
            EoraWeighting::DiagCovariance(h) => {
                ensure!(
                    h.len() == in_dim,
                    "DiagCovariance len {} != {in_dim}",
                    h.len()
                );
                Ok(Self::Diag(
                    h.iter().map(|&v| (v.max(0.0) + damping).sqrt()).collect(),
                ))
            }
            EoraWeighting::FullCovariance(h) => {
                Ok(Self::CholLower(cholesky_lower_f64(h, in_dim, damping)?))
            }
        }
    }

    fn apply_right(&self, mat: &[f64], out_dim: usize, in_dim: usize) -> Vec<f64> {
        match self {
            Self::Identity => mat.to_vec(),
            Self::Diag(diag) => {
                let mut out = vec![0.0_f64; mat.len()];
                for (src_row, dst_row) in mat.chunks_exact(in_dim).zip(out.chunks_exact_mut(in_dim))
                {
                    for ((&v, &c), dst) in src_row.iter().zip(diag.iter()).zip(dst_row.iter_mut()) {
                        *dst = v * c;
                    }
                }
                out
            }
            Self::CholLower(lower) => matmul_f64(mat, lower, out_dim, in_dim, in_dim),
        }
    }

    fn solve_right_inv(&self, a_raw: &[f64], rank: usize, in_dim: usize) -> Vec<f64> {
        match self {
            Self::Identity => a_raw.to_vec(),
            Self::Diag(diag) => {
                let mut out = vec![0.0_f64; a_raw.len()];
                for (src_row, dst_row) in
                    a_raw.chunks_exact(in_dim).zip(out.chunks_exact_mut(in_dim))
                {
                    for ((&val, &c), dst) in src_row.iter().zip(diag.iter()).zip(dst_row.iter_mut())
                    {
                        *dst = if c > 1e-18 { val / c } else { 0.0 };
                    }
                }
                out
            }
            Self::CholLower(lower) => solve_right_lower_tri_f64(a_raw, lower, rank, in_dim),
        }
    }

    fn frobenius_sq(&self, mat: &[f64], out_dim: usize, in_dim: usize) -> f64 {
        match self {
            Self::Identity => mat.iter().map(|&v| v * v).sum(),
            Self::Diag(diag) => mat
                .chunks_exact(in_dim)
                .map(|row| {
                    row.iter()
                        .zip(diag.iter())
                        .map(|(&v, &c)| (v * c) * (v * c))
                        .sum::<f64>()
                })
                .sum(),
            Self::CholLower(lower) => {
                let prod = matmul_f64(mat, lower, out_dim, in_dim, in_dim);
                prod.iter().map(|&v| v * v).sum()
            }
        }
    }
}

fn sqnr_db(sig_sq: f64, err_sq: f64) -> f64 {
    if sig_sq <= 0.0 {
        0.0
    } else if err_sq <= 1e-30 * sig_sq {
        120.0
    } else {
        10.0 * (sig_sq / err_sq).log10()
    }
}

fn build_eora_report(
    w_ref_f64: &[f64],
    delta_f64: &[f64],
    factors: &EoraFactors,
    factor_c: &WeightingFactor,
) -> EoraReport {
    let ba_f32 = factors.reconstruct_delta_f32();
    let rem_f64: Vec<f64> = delta_f64
        .iter()
        .zip(ba_f32.iter())
        .map(|(&d, &ba)| d - f64::from(ba))
        .collect();

    let sig_unw: f64 = w_ref_f64.iter().map(|&v| v * v).sum();
    let base_unw: f64 = delta_f64.iter().map(|&v| v * v).sum();
    let eora_unw: f64 = rem_f64.iter().map(|&v| v * v).sum();

    let (sig_w, base_w, eora_w) = if matches!(factor_c, WeightingFactor::Identity) {
        (sig_unw, base_unw, eora_unw)
    } else {
        (
            factor_c.frobenius_sq(w_ref_f64, factors.out_dim, factors.in_dim),
            factor_c.frobenius_sq(delta_f64, factors.out_dim, factors.in_dim),
            factor_c.frobenius_sq(&rem_f64, factors.out_dim, factors.in_dim),
        )
    };

    let base_sqnr_db = sqnr_db(sig_unw, base_unw);
    let eora_sqnr_db = sqnr_db(sig_unw, eora_unw);
    let weighted_base_sqnr_db = sqnr_db(sig_w, base_w);
    let weighted_eora_sqnr_db = sqnr_db(sig_w, eora_w);
    let frobenius_reduction_pct = if base_w > 0.0 {
        (1.0 - (eora_w / base_w).sqrt()) * 100.0
    } else {
        0.0
    };

    EoraReport {
        out_dim: factors.out_dim,
        in_dim: factors.in_dim,
        rank: factors.rank,
        base_sqnr_db,
        eora_sqnr_db,
        sqnr_gain_db: eora_sqnr_db - base_sqnr_db,
        weighted_base_sqnr_db,
        weighted_eora_sqnr_db,
        weighted_sqnr_gain_db: weighted_eora_sqnr_db - weighted_base_sqnr_db,
        frobenius_reduction_pct,
        adapter_bytes_bf16: factors.adapter_bytes_bf16(),
    }
}

/// Computes closed-form EoRA factors `(B, A)` and exact [`EoraReport`] for residual
/// `Delta = W_ref - W_quant` (`[out_dim, in_dim]`) under `weighting`.
///
/// Singular values are balanced symmetrically (`B = U_r sqrt(S_r)`, `A = sqrt(S_r) V_r^T C^{-1}`)
/// to maximize BF16 dynamic range without changing `B @ A`.
pub fn compute_eora_factors(
    w_ref: &[f32],
    w_quant: &[f32],
    out_dim: usize,
    in_dim: usize,
    cfg: EoraConfig,
    weighting: EoraWeighting<'_>,
) -> Result<(EoraFactors, EoraReport)> {
    let n_elem = out_dim.checked_mul(in_dim).context("dimension overflow")?;
    ensure!(
        w_ref.len() == n_elem && w_quant.len() == n_elem,
        "matrix len mismatch: w_ref={} w_quant={} expected={n_elem}",
        w_ref.len(),
        w_quant.len()
    );
    ensure!(out_dim > 0 && in_dim > 0, "matrix dimensions must be > 0");

    let w_ref_f64: Vec<f64> = w_ref.iter().map(|&x| f64::from(x)).collect();
    let delta_f64: Vec<f64> = w_ref
        .iter()
        .zip(w_quant.iter())
        .map(|(&r, &q)| f64::from(r) - f64::from(q))
        .collect();

    let factor_c = WeightingFactor::from_spec(weighting, in_dim, cfg.damping)?;
    let weighted_delta = factor_c.apply_right(&delta_f64, out_dim, in_dim);

    let svd = randomized_svd_f64(
        &weighted_delta,
        out_dim,
        in_dim,
        cfg.rank,
        cfg.power_iters,
        cfg.oversampling,
        cfg.seed,
    )?;
    let rank = svd.rank;

    let mut b_f64 = vec![0.0_f64; out_dim * rank];
    let mut a_scaled = vec![0.0_f64; rank * in_dim];
    for k in 0..rank {
        let root_s = svd.s[k].max(0.0).sqrt();
        for i in 0..out_dim {
            b_f64[i * rank + k] = svd.u[i * rank + k] * root_s;
        }
        let vt_row = &svd.vt[k * in_dim..(k + 1) * in_dim];
        let dst_row = &mut a_scaled[k * in_dim..(k + 1) * in_dim];
        for (dst, &val) in dst_row.iter_mut().zip(vt_row.iter()) {
            *dst = val * root_s;
        }
    }

    let a_f64 = factor_c.solve_right_inv(&a_scaled, rank, in_dim);
    let factors = EoraFactors {
        out_dim,
        in_dim,
        rank,
        lora_a: a_f64.iter().map(|&v| v as f32).collect(),
        lora_b: b_f64.iter().map(|&v| v as f32).collect(),
        singular_values: svd.s,
    };
    let report = build_eora_report(&w_ref_f64, &delta_f64, &factors, &factor_c);
    Ok((factors, report))
}

#[derive(Serialize)]
struct PeftAdapterConfig<'a> {
    base_model_name_or_path: &'a str,
    bias: &'static str,
    fan_in_fan_out: bool,
    inference_mode: bool,
    lora_alpha: usize,
    lora_dropout: f64,
    peft_type: &'static str,
    r: usize,
    target_modules: Vec<String>,
}

/// Exports EoRA factors as a standard HuggingFace PEFT LoRA adapter (`adapter_config.json` +
/// `adapter_model.safetensors` in BF16), directly loadable by Siphon's `--lora`.
pub fn write_peft_eora_adapter(
    out_dir: &Path,
    base_model: &str,
    rank: usize,
    tensors: &[(String, &EoraFactors)],
) -> Result<()> {
    write_peft_eora_adapter_with_dtype(out_dir, base_model, rank, true, tensors)
}

/// Exports EoRA factors as a standard HuggingFace PEFT LoRA adapter in BF16 (`as_bf16 = true`)
/// or F32 (`as_bf16 = false`).
pub fn write_peft_eora_adapter_with_dtype(
    out_dir: &Path,
    base_model: &str,
    rank: usize,
    as_bf16: bool,
    tensors: &[(String, &EoraFactors)],
) -> Result<()> {
    ensure!(!tensors.is_empty(), "cannot export empty EoRA adapter");
    ensure!(rank > 0, "PEFT LoRA rank must be > 0");
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create adapter dir {}", out_dir.display()))?;

    let mut target_modules = BTreeSet::new();
    let mut owned_buffers: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> =
        Vec::with_capacity(tensors.len() * 2);

    let encode_f32s = |vals: &[f32]| -> (Dtype, Vec<u8>) {
        if as_bf16 {
            let mut buf = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                buf.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            (Dtype::BF16, buf)
        } else {
            let mut buf = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            (Dtype::F32, buf)
        }
    };

    for (raw_key, factors) in tensors {
        ensure!(
            factors.rank == rank,
            "tensor `{raw_key}` rank {} != adapter rank {rank}",
            factors.rank
        );
        ensure!(
            factors.lora_a.len() == rank * factors.in_dim
                && factors.lora_b.len() == factors.out_dim * rank,
            "tensor `{raw_key}` factor shape mismatch"
        );
        let base_key = raw_key.strip_suffix(".weight").unwrap_or(raw_key);
        if let Some(leaf) = base_key.rsplit('.').next()
            && !leaf.is_empty()
        {
            target_modules.insert(leaf.to_string());
        }
        let (dtype, a_bytes) = encode_f32s(&factors.lora_a);
        let (_, b_bytes) = encode_f32s(&factors.lora_b);
        owned_buffers.push((
            format!("{base_key}.lora_A.weight"),
            dtype,
            vec![rank, factors.in_dim],
            a_bytes,
        ));
        owned_buffers.push((
            format!("{base_key}.lora_B.weight"),
            dtype,
            vec![factors.out_dim, rank],
            b_bytes,
        ));
    }

    let cfg = PeftAdapterConfig {
        base_model_name_or_path: base_model,
        bias: "none",
        fan_in_fan_out: false,
        inference_mode: true,
        lora_alpha: rank,
        lora_dropout: 0.0,
        peft_type: "LORA",
        r: rank,
        target_modules: target_modules.into_iter().collect(),
    };
    fs::write(
        out_dir.join("adapter_config.json"),
        serde_json::to_string_pretty(&cfg).context("serialize adapter_config.json")?,
    )
    .context("write adapter_config.json")?;

    let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
    for (name, dtype, shape, bytes) in &owned_buffers {
        views.insert(
            name.clone(),
            TensorView::new(*dtype, shape.clone(), bytes)
                .with_context(|| format!("invalid safetensors view `{name}`"))?,
        );
    }
    safetensors::serialize_to_file(&views, None, &out_dir.join("adapter_model.safetensors"))
        .context("write adapter_model.safetensors")?;
    Ok(())
}

#[must_use]
fn f32_to_fp8_e4m3_unsigned(x: f32) -> u8 {
    let val = x.clamp(0.0, 448.0);
    if val == 0.0 {
        return 0;
    }
    let (mut lo, mut hi) = (0u8, 126u8);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if fp8_e4m3_to_f32(mid) < val {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo == 0 {
        return 0;
    }
    let lower = fp8_e4m3_to_f32(lo - 1);
    let upper = fp8_e4m3_to_f32(lo);
    if (val - lower).abs() <= (upper - val).abs() {
        lo - 1
    } else {
        lo
    }
}

#[must_use]
fn f32_to_fp8_e4m3_signed(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    sign | f32_to_fp8_e4m3_unsigned(x.abs())
}

#[must_use]
fn quantize_e2m1_nibble(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 8u8 } else { 0u8 };
    let mag = x.abs();
    let code = if mag < 0.25 {
        0
    } else if mag < 0.75 {
        1
    } else if mag < 1.25 {
        2
    } else if mag < 1.75 {
        3
    } else if mag < 2.5 {
        4
    } else if mag < 3.5 {
        5
    } else if mag < 5.0 {
        6
    } else {
        7
    };
    sign | code
}

/// Quantizes and dequantizes a 2D `[rows, cols]` matrix using ModelOpt NVFP4 (block-16 E4M3
/// scales + per-tensor FP32 global scale + E2M1 nibbles).
pub fn quantize_dequant_nvfp4_matrix(w: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
    ensure!(w.len() == rows * cols, "matrix len mismatch");
    ensure!(
        cols.is_multiple_of(16),
        "NVFP4 requires cols ({cols}) to be a multiple of 16"
    );
    let amax = w.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
    if amax == 0.0 {
        return Ok(vec![0.0_f32; w.len()]);
    }
    let gs2 = amax / (448.0 * 6.0);
    let inv_gs2 = gs2.recip();
    let mut out = vec![0.0_f32; w.len()];

    for r in 0..rows {
        let src_row = &w[r * cols..(r + 1) * cols];
        let dst_row = &mut out[r * cols..(r + 1) * cols];
        for (src_blk, dst_blk) in src_row
            .as_chunks::<16>()
            .0
            .iter()
            .zip(dst_row.as_chunks_mut::<16>().0.iter_mut())
        {
            let bmax = src_blk.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
            if bmax == 0.0 {
                continue;
            }
            let s_byte = f32_to_fp8_e4m3_unsigned((bmax / 6.0) * inv_gs2).max(1);
            let sc = fp8_e4m3_to_f32(s_byte) * gs2;
            let inv_sc = sc.recip();
            for (&v, d) in src_blk.iter().zip(dst_blk.iter_mut()) {
                *d = E2M1_LUT[usize::from(quantize_e2m1_nibble(v * inv_sc))] * sc;
            }
        }
    }
    Ok(out)
}

/// Quantizes and dequantizes a 2D `[rows, cols]` matrix using per-row symmetric FP8 E4M3FN.
pub fn quantize_dequant_fp8_rowwise_matrix(
    w: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    ensure!(w.len() == rows * cols, "matrix len mismatch");
    let mut out = vec![0.0_f32; w.len()];
    for (src_row, dst_row) in w.chunks_exact(cols).zip(out.chunks_exact_mut(cols)) {
        let amax = src_row.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        if amax == 0.0 {
            continue;
        }
        let sc = amax / 448.0;
        let inv_sc = sc.recip();
        for (&v, d) in src_row.iter().zip(dst_row.iter_mut()) {
            *d = fp8_e4m3_to_f32(f32_to_fp8_e4m3_signed(v * inv_sc)) * sc;
        }
    }
    Ok(out)
}

/// Quantizes and dequantizes a 2D `[rows, cols]` matrix using Siphon's canonical `T16` (`g256`,
/// `k_bits in 3..=7`) trellis codec.
pub fn quantize_dequant_t16_matrix(
    w: &[f32],
    rows: usize,
    cols: usize,
    k_bits: u32,
) -> Result<Vec<f32>> {
    ensure!(w.len() == rows * cols, "matrix len mismatch");
    ensure!((3..=7).contains(&k_bits), "T16 k_bits must be in 3..=7");
    ensure!(cols.is_multiple_of(256), "T16 requires cols % 256 == 0");
    let n_chunks = cols / 256;
    let ch_b = t16_chunk_bytes(k_bits);
    let mut out = vec![0.0_f32; w.len()];
    let mut codes = vec![0u8; n_chunks * ch_b];
    let mut scales = vec![f16::ZERO; n_chunks];
    for (src_row, dst_row) in w.chunks_exact(cols).zip(out.chunks_exact_mut(cols)) {
        encode_row_t16(k_bits, src_row, 8, &mut codes, &mut scales);
        dst_row.copy_from_slice(&dequant_t16_row(&codes, &scales, k_bits, 8));
    }
    Ok(out)
}

/// Evaluates EoRA across multiple ranks (e.g. `&[8, 16, 32, 64]`) on one weight matrix pair.
pub fn evaluate_eora_on_weight_matrix(
    w_ref: &[f32],
    w_quant: &[f32],
    out_dim: usize,
    in_dim: usize,
    ranks: &[usize],
    weighting: EoraWeighting<'_>,
) -> Result<Vec<(EoraReport, EoraFactors)>> {
    ranks
        .iter()
        .map(|&rank| {
            let (factors, report) = compute_eora_factors(
                w_ref,
                w_quant,
                out_dim,
                in_dim,
                EoraConfig::new(rank),
                weighting,
            )?;
            Ok((report, factors))
        })
        .collect()
}

fn load_nvfp4_matrix_f32(
    index: &ShardIndex,
    stem: &str,
    bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    let sc_entry = index
        .get(&format!("{stem}.weight_scale"))
        .with_context(|| format!("missing NVFP4 `{stem}.weight_scale`"))?;
    let gs_entry = index
        .get(&format!("{stem}.weight_scale_2"))
        .with_context(|| format!("missing NVFP4 `{stem}.weight_scale_2`"))?;
    let gs_bytes = index.bytes(gs_entry);
    ensure!(gs_bytes.len() == 4, "unexpected weight_scale_2 len");
    let gs2 = f32::from_le_bytes(gs_bytes.try_into().expect("4 bytes"));
    let sc_bytes = index.bytes(sc_entry);
    let mut out = vec![0.0_f32; rows * cols];
    let (q_stride, s_stride) = (cols / 2, cols / 16);
    for r in 0..rows {
        dequant_nvfp4_row(
            &bytes[r * q_stride..(r + 1) * q_stride],
            &sc_bytes[r * s_stride..(r + 1) * s_stride],
            gs2,
            &mut out[r * cols..(r + 1) * cols],
        );
    }
    Ok(out)
}

fn load_fp8_matrix_f32(
    index: &ShardIndex,
    stem: &str,
    bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let scale_entry = index
        .get(&format!("{stem}.weight_scale_inv"))
        .or_else(|| index.get(&format!("{stem}.weight_scale")));
    if let Some(sc) = scale_entry {
        let sc_bytes = index.bytes(sc);
        if sc.dtype == Dtype::U8 {
            return dequant_mxfp8_to_bf16(bytes, sc_bytes, rows, cols)
                .into_iter()
                .map(bf16::to_f32)
                .collect();
        }
        if sc.dtype == Dtype::F32 {
            let sc_f32: Vec<f32> = sc_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            if sc_f32.len() == rows.div_ceil(128) * cols.div_ceil(128) {
                return dequant_fp8_b128_to_bf16(bytes, &sc_f32, rows, cols)
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
            }
            if sc_f32.len() == rows {
                let mut out = vec![0.0_f32; rows * cols];
                for r in 0..rows {
                    let s = sc_f32[r];
                    for c in 0..cols {
                        out[r * cols + c] = fp8_e4m3_to_f32(bytes[r * cols + c]) * s;
                    }
                }
                return out;
            }
            let s0 = sc_f32.first().copied().unwrap_or(1.0);
            return bytes.iter().map(|&b| fp8_e4m3_to_f32(b) * s0).collect();
        }
    }
    bytes.iter().map(|&b| fp8_e4m3_to_f32(b)).collect()
}

/// Loads a 2D weight matrix `[out_dim, in_dim]` from a [`ShardIndex`] into `f32`, automatically
/// dequantizing BF16, F16, F32, ModelOpt NVFP4, MXFP8, or block-128/rowwise FP8.
pub fn load_matrix_f32_from_shard(
    index: &ShardIndex,
    base_name: &str,
) -> Result<(Vec<f32>, usize, usize)> {
    let w_name = if base_name.ends_with(".weight") {
        base_name.to_string()
    } else {
        format!("{base_name}.weight")
    };
    let stem = w_name.strip_suffix(".weight").unwrap_or(&w_name);
    let entry = index
        .get(&w_name)
        .with_context(|| format!("missing tensor `{w_name}`"))?;
    ensure!(
        entry.shape.len() == 2,
        "expected 2D tensor for `{w_name}`, got {:?}",
        entry.shape
    );
    let bytes = index.bytes(entry);
    let (rows, cols) = (entry.shape[0], entry.shape[1]);

    match entry.dtype {
        Dtype::BF16 => Ok((
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_bits_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            rows,
            cols,
        )),
        Dtype::F16 => Ok((
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_le_bytes(*c).to_f32())
                .collect(),
            rows,
            cols,
        )),
        Dtype::F32 => Ok((
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            rows,
            cols,
        )),
        Dtype::U8 => {
            let full_cols = cols * 2;
            Ok((
                load_nvfp4_matrix_f32(index, stem, bytes, rows, full_cols)?,
                rows,
                full_cols,
            ))
        }
        Dtype::F8_E4M3 => Ok((
            load_fp8_matrix_f32(index, stem, bytes, rows, cols),
            rows,
            cols,
        )),
        other => bail!("unsupported weight dtype {other:?} for `{w_name}`"),
    }
}

/// High-precision format used for top-`hot_k` frequent rows in frequency-tiered head probing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadHotFormat {
    /// Standard 16-bit bfloat16 (`2 B/param`).
    Bf16,
    /// Per-row FP8 E4M3FN (`1 B/param + 4 B/row`).
    Fp8,
}

/// Low-precision format used for tail rows (`hot_k..vocab_size`) in frequency-tiered head probing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadTailQuant {
    /// ModelOpt NVFP4 (`0.5625 B/param` at block-16 scales).
    Nvfp4,
    /// Siphon `T16` lookup-free trellis (`g256`, `k_bits in 3..=7`).
    T16 {
        /// Bits per weight pair (`3..=7`).
        k_bits: u32,
    },
    /// Per-row FP8 E4M3FN (`1 B/param + 4 B/row`).
    Fp8,
}

/// Configuration for [`probe_frequency_tiered_head`].
#[derive(Debug, Clone, Copy)]
pub struct FreqTieredHeadConfig {
    /// Number of highest-frequency vocabulary rows kept in `hot_format`.
    pub hot_k: usize,
    /// Zipf power-law exponent `alpha` (`z_i ∝ (i + 1)^(-alpha)`).
    pub zipf_alpha: f64,
    /// Bayesian Zipf log-prior weight (`1.0` for synthetic Gaussian hidden states; `0.0` for real).
    pub zipf_prior_strength: f64,
    /// Storage format for top-`hot_k` rows.
    pub hot_format: HeadHotFormat,
    /// Quantization format for tail rows.
    pub tail_quant: HeadTailQuant,
}

/// Quantitative report comparing uniform vs frequency-tiered LM-head / embedding quantization.
#[derive(Debug, Clone)]
pub struct FreqTieredHeadReport {
    /// Total vocabulary rows evaluated.
    pub vocab_size: usize,
    /// Hidden dimension (columns).
    pub hidden_size: usize,
    /// Number of hot rows kept in `hot_format`.
    pub hot_k: usize,
    /// Zipf exponent used for frequency weighting.
    pub zipf_alpha: f64,
    /// Format used for hot rows.
    pub hot_format: HeadHotFormat,
    /// Quantization used for tail rows.
    pub tail_quant: HeadTailQuant,
    /// Percentage of total Zipf token probability mass covered by `0..hot_k`.
    pub zipf_hot_mass_pct: f64,
    /// Uniform BF16 size in MiB.
    pub uniform_bf16_mib: f64,
    /// Uniform FP8 size in MiB.
    pub uniform_fp8_mib: f64,
    /// Uniform `tail_quant` size in MiB.
    pub uniform_tail_mib: f64,
    /// Frequency-tiered size in MiB.
    pub tiered_mib: f64,
    /// MiB saved compared to uniform BF16.
    pub saved_vs_bf16_mib: f64,
    /// Percentage memory saved compared to uniform BF16.
    pub saved_vs_bf16_pct: f64,
    /// MiB saved compared to uniform FP8.
    pub saved_vs_fp8_mib: f64,
    /// Zipf-weighted logit MSE for uniform tail quantization.
    pub uniform_tail_weighted_mse: f64,
    /// Zipf-weighted logit MSE for frequency-tiered quantization.
    pub tiered_weighted_mse: f64,
    /// Mean KL divergence `KL(p_ref || p_uniform_tail)` in nats.
    pub uniform_tail_kl_nats: f64,
    /// Mean KL divergence `KL(p_ref || p_tiered)` in nats.
    pub tiered_kl_nats: f64,
    /// Top-1 argmax agreement rate (`0.0..=1.0`) for uniform tail quantization.
    pub uniform_tail_top1_agree: f64,
    /// Top-1 argmax agreement rate (`0.0..=1.0`) for frequency-tiered quantization.
    pub tiered_top1_agree: f64,
}

fn row_bytes_hot(fmt: HeadHotFormat, hidden: usize) -> usize {
    match fmt {
        HeadHotFormat::Bf16 => hidden * 2,
        HeadHotFormat::Fp8 => hidden + 4,
    }
}

fn row_bytes_tail(fmt: HeadTailQuant, hidden: usize) -> usize {
    match fmt {
        HeadTailQuant::Nvfp4 => hidden / 2 + hidden / 16,
        HeadTailQuant::T16 { k_bits } => (hidden / 256) * (t16_chunk_bytes(k_bits) + 2),
        HeadTailQuant::Fp8 => hidden + 4,
    }
}

struct HeadEvalAccum {
    unif_wmse: f64,
    tier_wmse: f64,
    unif_kl: f64,
    tier_kl: f64,
    unif_hits: usize,
    tier_hits: usize,
}

#[expect(
    clippy::too_many_arguments,
    reason = "evaluates reference, uniform, and frequency-tiered head reconstructions in one pass"
)]
fn eval_head_samples(
    w_ref: &[f32],
    w_unif: &[f32],
    w_tiered: &[f32],
    hidden_samples: &[f32],
    vocab_size: usize,
    hidden_size: usize,
    zipf: &[f64],
    log_prior: &[f64],
) -> HeadEvalAccum {
    let mut acc = HeadEvalAccum {
        unif_wmse: 0.0,
        tier_wmse: 0.0,
        unif_kl: 0.0,
        tier_kl: 0.0,
        unif_hits: 0,
        tier_hits: 0,
    };
    let mut l_ref = vec![0.0_f64; vocab_size];
    let mut l_unif = vec![0.0_f64; vocab_size];
    let mut l_tier = vec![0.0_f64; vocab_size];

    for h in hidden_samples.chunks_exact(hidden_size) {
        let (mut max_r, mut max_u, mut max_t) =
            (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        let (mut arg_r, mut arg_u, mut arg_t) = (0usize, 0usize, 0usize);

        for v in 0..vocab_size {
            let off = v * hidden_size;
            let (mut dr, mut du, mut dt) = (0.0_f64, 0.0_f64, 0.0_f64);
            for j in 0..hidden_size {
                let hj = f64::from(h[j]);
                dr += f64::from(w_ref[off + j]) * hj;
                du += f64::from(w_unif[off + j]) * hj;
                dt += f64::from(w_tiered[off + j]) * hj;
            }
            acc.unif_wmse += zipf[v] * (du - dr) * (du - dr);
            acc.tier_wmse += zipf[v] * (dt - dr) * (dt - dr);

            let (pr, pu, pt) = (dr + log_prior[v], du + log_prior[v], dt + log_prior[v]);
            l_ref[v] = pr;
            l_unif[v] = pu;
            l_tier[v] = pt;
            if pr > max_r {
                max_r = pr;
                arg_r = v;
            }
            if pu > max_u {
                max_u = pu;
                arg_u = v;
            }
            if pt > max_t {
                max_t = pt;
                arg_t = v;
            }
        }
        if arg_u == arg_r {
            acc.unif_hits += 1;
        }
        if arg_t == arg_r {
            acc.tier_hits += 1;
        }
        let lse = |xs: &[f64], mx: f64| mx + xs.iter().map(|&x| (x - mx).exp()).sum::<f64>().ln();
        let (lse_r, lse_u, lse_t) = (lse(&l_ref, max_r), lse(&l_unif, max_u), lse(&l_tier, max_t));
        let (mut kl_u, mut kl_t) = (0.0_f64, 0.0_f64);
        for v in 0..vocab_size {
            let log_p = l_ref[v] - lse_r;
            let p = log_p.exp();
            if p > 1e-18 {
                kl_u += p * (log_p - (l_unif[v] - lse_u));
                kl_t += p * (log_p - (l_tier[v] - lse_t));
            }
        }
        acc.unif_kl += kl_u.max(0.0);
        acc.tier_kl += kl_t.max(0.0);
    }
    acc
}

/// Evaluates frequency-tiered LM-head / embedding quantization against uniform BF16/FP8/tail
/// quantization on `w_ref` (`[vocab_size, hidden_size]`) using `hidden_samples`.
pub fn probe_frequency_tiered_head(
    w_ref: &[f32],
    vocab_size: usize,
    hidden_size: usize,
    hidden_samples: &[f32],
    cfg: FreqTieredHeadConfig,
) -> Result<FreqTieredHeadReport> {
    ensure!(
        w_ref.len() == vocab_size * hidden_size,
        "w_ref len mismatch"
    );
    ensure!(vocab_size > 0 && hidden_size > 0, "dims must be > 0");
    ensure!(
        !hidden_samples.is_empty() && hidden_samples.len().is_multiple_of(hidden_size),
        "hidden_samples len must be a positive multiple of hidden_size"
    );
    let n_samples = hidden_samples.len() / hidden_size;
    let hot_k = cfg.hot_k.min(vocab_size);

    let mut zipf: Vec<f64> = (0..vocab_size)
        .map(|i| ((i + 1) as f64).powf(-cfg.zipf_alpha))
        .collect();
    let z_sum: f64 = zipf.iter().sum();
    for z in &mut zipf {
        *z /= z_sum;
    }
    let zipf_hot_mass_pct = zipf[..hot_k].iter().sum::<f64>() * 100.0;
    let log_prior: Vec<f64> = zipf
        .iter()
        .map(|&z| cfg.zipf_prior_strength * z.max(1e-30).ln())
        .collect();

    let w_unif = match cfg.tail_quant {
        HeadTailQuant::Nvfp4 => quantize_dequant_nvfp4_matrix(w_ref, vocab_size, hidden_size)?,
        HeadTailQuant::T16 { k_bits } => {
            quantize_dequant_t16_matrix(w_ref, vocab_size, hidden_size, k_bits)?
        }
        HeadTailQuant::Fp8 => quantize_dequant_fp8_rowwise_matrix(w_ref, vocab_size, hidden_size)?,
    };
    let mut w_tiered = w_unif.clone();
    if hot_k > 0 {
        let hot_slice = &w_ref[..hot_k * hidden_size];
        let hot_q = match cfg.hot_format {
            HeadHotFormat::Bf16 => hot_slice
                .iter()
                .map(|&v| bf16::from_f32(v).to_f32())
                .collect(),
            HeadHotFormat::Fp8 => {
                quantize_dequant_fp8_rowwise_matrix(hot_slice, hot_k, hidden_size)?
            }
        };
        w_tiered[..hot_k * hidden_size].copy_from_slice(&hot_q);
    }

    let acc = eval_head_samples(
        w_ref,
        &w_unif,
        &w_tiered,
        hidden_samples,
        vocab_size,
        hidden_size,
        &zipf,
        &log_prior,
    );

    let mib = 1024.0 * 1024.0;
    let tail_b = row_bytes_tail(cfg.tail_quant, hidden_size);
    let hot_b = row_bytes_hot(cfg.hot_format, hidden_size);
    let uniform_bf16_mib =
        (vocab_size * row_bytes_hot(HeadHotFormat::Bf16, hidden_size)) as f64 / mib;
    let uniform_fp8_mib =
        (vocab_size * row_bytes_hot(HeadHotFormat::Fp8, hidden_size)) as f64 / mib;
    let uniform_tail_mib = (vocab_size * tail_b) as f64 / mib;
    let tiered_mib = (hot_k * hot_b + (vocab_size - hot_k) * tail_b) as f64 / mib;
    let saved_vs_bf16_mib = uniform_bf16_mib - tiered_mib;
    let inv_n = (n_samples as f64).recip();

    Ok(FreqTieredHeadReport {
        vocab_size,
        hidden_size,
        hot_k,
        zipf_alpha: cfg.zipf_alpha,
        hot_format: cfg.hot_format,
        tail_quant: cfg.tail_quant,
        zipf_hot_mass_pct,
        uniform_bf16_mib,
        uniform_fp8_mib,
        uniform_tail_mib,
        tiered_mib,
        saved_vs_bf16_mib,
        saved_vs_bf16_pct: if uniform_bf16_mib > 0.0 {
            (saved_vs_bf16_mib / uniform_bf16_mib) * 100.0
        } else {
            0.0
        },
        saved_vs_fp8_mib: uniform_fp8_mib - tiered_mib,
        uniform_tail_weighted_mse: acc.unif_wmse * inv_n,
        tiered_weighted_mse: acc.tier_wmse * inv_n,
        uniform_tail_kl_nats: acc.unif_kl * inv_n,
        tiered_kl_nats: acc.tier_kl * inv_n,
        uniform_tail_top1_agree: acc.unif_hits as f64 * inv_n,
        tiered_top1_agree: acc.tier_hits as f64 * inv_n,
    })
}

/// Discovers candidate dense MLA / attention / shared-expert projection names in a checkpoint.
#[must_use]
pub fn discover_dense_eora_targets(index: &ShardIndex, max_targets: usize) -> Vec<String> {
    const PRIORITY_PATTERNS: &[&str] = &[
        ".attn.wq_b.weight",
        ".attn.wkv_b.weight",
        ".attn.wo_a.weight",
        ".attn.wo_b.weight",
        ".attn.wq_a.weight",
        ".attn.wkv_a.weight",
        ".ffn.shared_experts.w1.weight",
        ".ffn.shared_experts.w2.weight",
        ".ffn.shared_experts.w3.weight",
        ".ffn.w1.weight",
        ".ffn.w2.weight",
        ".self_attn.q_a_proj.weight",
        ".self_attn.q_b_proj.weight",
        ".self_attn.kv_a_proj_with_mqa.weight",
        ".self_attn.kv_b_proj.weight",
        ".self_attn.o_a_proj.weight",
        ".self_attn.o_b_proj.weight",
        ".self_attn.o_proj.weight",
        ".self_attn.q_proj.weight",
        ".mlp.shared_experts.gate_proj.weight",
        ".mlp.shared_experts.up_proj.weight",
        ".mlp.shared_experts.down_proj.weight",
        ".mlp.gate_proj.weight",
        ".mlp.down_proj.weight",
    ];
    let mut found = Vec::new();
    for pat in PRIORITY_PATTERNS {
        for (name, entry) in index.tensors() {
            if found.len() >= max_targets {
                return found;
            }
            if entry.shape.len() == 2
                && (name.contains("layers.2.") || name.contains("layers.0."))
                && name.ends_with(pat)
                && let Some(stem) = name.strip_suffix(".weight")
                && !found.iter().any(|s| s == stem)
            {
                found.push(stem.to_string());
            }
        }
    }
    found
}

fn probe_checkpoint_head(quant_index: &ShardIndex) -> Result<()> {
    let head_candidates = [
        "head",
        "embed",
        "lm_head",
        "model.embed_tokens",
        "model.language_model.embed_tokens",
        "language_model.lm_head",
    ];
    let Some(head_stem) = head_candidates
        .iter()
        .find(|&&name| quant_index.contains(&format!("{name}.weight")))
    else {
        return Ok(());
    };
    let (w_head, full_vocab, hidden) = load_matrix_f32_from_shard(quant_index, head_stem)?;
    let eval_vocab = full_vocab.min(65_536);
    let w_sub = &w_head[..eval_vocab * hidden];
    let mut rng = SplitMix64::new(0xF1EA_71E2);
    let inv_sqrt_h = (hidden as f64).sqrt().recip();
    let samples: Vec<f32> = (0..16 * hidden)
        .map(|_| (rng.next_normal_f64() * inv_sqrt_h) as f32)
        .collect();

    println!("\n=== Frequency-Tiered Head Probe: `{head_stem}` ({eval_vocab}x{hidden}) ===");
    println!(
        "{:>8} {:>8} {:>9} {:>9} {:>10} {:>10} {:>9} {:>9}",
        "hot_k", "Zipf%", "TierMiB", "SaveBF16", "UnifKL", "TierKL", "UnifTop1", "TierTop1"
    );
    for &hot_k in &[8_192usize, 16_384, 32_768] {
        if hot_k >= eval_vocab {
            continue;
        }
        let rep = probe_frequency_tiered_head(
            w_sub,
            eval_vocab,
            hidden,
            &samples,
            FreqTieredHeadConfig {
                hot_k,
                zipf_alpha: 1.07,
                zipf_prior_strength: 1.0,
                hot_format: HeadHotFormat::Bf16,
                tail_quant: HeadTailQuant::Nvfp4,
            },
        )?;
        println!(
            "{:>8} {:>7.2}% {:>9.2} {:>8.1}% {:>10.5} {:>10.5} {:>8.1}% {:>8.1}%",
            rep.hot_k,
            rep.zipf_hot_mass_pct,
            rep.tiered_mib,
            rep.saved_vs_bf16_pct,
            rep.uniform_tail_kl_nats,
            rep.tiered_kl_nats,
            rep.uniform_tail_top1_agree * 100.0,
            rep.tiered_top1_agree * 100.0,
        );
    }
    Ok(())
}

/// Runs an end-to-end EoRA + frequency-tiered head benchmark on a real checkpoint directory.
pub fn run_checkpoint_eora_probe(
    model_dir: &Path,
    ref_dir: Option<&Path>,
    ranks: &[usize],
) -> Result<()> {
    let quant_index = ShardIndex::open(model_dir)
        .with_context(|| format!("failed to open checkpoint {}", model_dir.display()))?;
    let ref_index = match ref_dir {
        Some(p) => Some(
            ShardIndex::open(p)
                .with_context(|| format!("failed to open ref checkpoint {}", p.display()))?,
        ),
        None => None,
    };

    let targets = discover_dense_eora_targets(&quant_index, 8);
    println!(
        "=== EoRA Real-Checkpoint Probe: {} ===",
        model_dir.display()
    );
    println!(
        "{:<48} {:>11} {:>4} {:>9} {:>9} {:>8} {:>8} {:>9}",
        "Tensor", "Shape", "Rank", "Base(dB)", "EoRA(dB)", "Gain(dB)", "FrobRed%", "BF16(MiB)"
    );

    for stem in &targets {
        let (w_ref, w_quant, out_dim, in_dim) = if let Some(ref r_idx) = ref_index {
            let (wr, r0, c0) = load_matrix_f32_from_shard(r_idx, stem)?;
            let (wq, r1, c1) = load_matrix_f32_from_shard(&quant_index, stem)?;
            ensure!(
                r0 == r1 && c0 == c1,
                "ref/quant shape mismatch for `{stem}`"
            );
            (wr, wq, r0, c0)
        } else {
            let (wr, r0, c0) = load_matrix_f32_from_shard(&quant_index, stem)?;
            let wq = if c0.is_multiple_of(16) {
                quantize_dequant_nvfp4_matrix(&wr, r0, c0)?
            } else {
                quantize_dequant_fp8_rowwise_matrix(&wr, r0, c0)?
            };
            (wr, wq, r0, c0)
        };

        let evals = evaluate_eora_on_weight_matrix(
            &w_ref,
            &w_quant,
            out_dim,
            in_dim,
            ranks,
            EoraWeighting::Unweighted,
        )?;
        for (rep, _) in &evals {
            println!(
                "{:<48} {:>5}x{:<5} {:>4} {:>9.2} {:>9.2} {:>+8.2} {:>7.2}% {:>9.3}",
                stem,
                out_dim,
                in_dim,
                rep.rank,
                rep.base_sqnr_db,
                rep.eora_sqnr_db,
                rep.sqnr_gain_db,
                rep.frobenius_reduction_pct,
                rep.adapter_bytes_bf16 as f64 / (1024.0 * 1024.0),
            );
        }
    }
    probe_checkpoint_head(&quant_index)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_matrix(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        let r_sig = 12usize.min(rows).min(cols);
        let u: Vec<f64> = (0..rows * r_sig)
            .map(|_| rng.next_normal_f64() * 0.25)
            .collect();
        let v: Vec<f64> = (0..r_sig * cols)
            .map(|_| rng.next_normal_f64() * 0.25)
            .collect();
        let mut w = vec![0.0_f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                let mut acc = rng.next_normal_f64() * 0.04;
                for k in 0..r_sig {
                    acc += u[i * r_sig + k] * v[k * cols + j] / (k as f64 + 1.0).sqrt();
                }
                w[i * cols + j] = acc as f32;
            }
        }
        w
    }

    #[test]
    fn randomized_svd_recovers_exact_low_rank_matrix() {
        let (rows, cols, rank) = (96, 64, 8);
        let mut rng = SplitMix64::new(42);
        let left: Vec<f64> = (0..rows * rank).map(|_| rng.next_normal_f64()).collect();
        let right: Vec<f64> = (0..rank * cols).map(|_| rng.next_normal_f64()).collect();
        let mat = matmul_f64(&left, &right, rows, rank, cols);

        let svd = randomized_svd_f64(&mat, rows, cols, rank, 2, 8, 7).expect("svd");
        assert_eq!(svd.rank, rank);
        for k in 1..rank {
            assert!(svd.s[k - 1] >= svd.s[k]);
        }

        let mut u_s = vec![0.0_f64; rows * rank];
        for i in 0..rows {
            for k in 0..rank {
                u_s[i * rank + k] = svd.u[i * rank + k] * svd.s[k];
            }
        }
        let rec = matmul_f64(&u_s, &svd.vt, rows, rank, cols);
        let err_sq: f64 = mat
            .iter()
            .zip(rec.iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum();
        let ref_sq: f64 = mat.iter().map(|&a| a * a).sum();
        assert!((err_sq / ref_sq).sqrt() < 1e-10);
    }

    #[test]
    fn eora_sqnr_strictly_improves_with_rank() {
        let (out_dim, in_dim) = (128, 128);
        let w_ref = synthetic_matrix(out_dim, in_dim, 123);
        let w_quant = quantize_dequant_nvfp4_matrix(&w_ref, out_dim, in_dim).expect("nvfp4");
        let evals = evaluate_eora_on_weight_matrix(
            &w_ref,
            &w_quant,
            out_dim,
            in_dim,
            &[4, 8, 16, 32],
            EoraWeighting::Unweighted,
        )
        .expect("evals");

        let mut prev_sqnr = evals[0].0.base_sqnr_db;
        for (rep, _) in &evals {
            assert!(rep.eora_sqnr_db > prev_sqnr);
            assert!(rep.frobenius_reduction_pct > 0.0);
            prev_sqnr = rep.eora_sqnr_db;
        }
    }

    #[test]
    fn hessian_weighted_eora_beats_unweighted_on_anisotropic_covariance() {
        let (out_dim, in_dim) = (96, 64);
        let w_ref = synthetic_matrix(out_dim, in_dim, 777);
        let w_quant = quantize_dequant_nvfp4_matrix(&w_ref, out_dim, in_dim).expect("nvfp4");
        let diag_h: Vec<f64> = (0..in_dim)
            .map(|j| if j < 8 { 100.0 } else { 0.1 })
            .collect();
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
        let (_, weighted_rep) = compute_eora_factors(
            &w_ref,
            &w_quant,
            out_dim,
            in_dim,
            cfg,
            EoraWeighting::DiagCovariance(&diag_h),
        )
        .expect("weighted");

        let diag_c: Vec<f64> = diag_h.iter().map(|&v| (v + cfg.damping).sqrt()).collect();
        let factor = WeightingFactor::Diag(diag_c);
        let w_ref_f64: Vec<f64> = w_ref.iter().map(|&x| f64::from(x)).collect();
        let ba_unw = unw_fac.reconstruct_delta_f32();
        let rem_unw: Vec<f64> = w_ref
            .iter()
            .zip(w_quant.iter())
            .zip(ba_unw.iter())
            .map(|((&r, &q), &d)| f64::from(r) - f64::from(q) - f64::from(d))
            .collect();
        let unw_weighted_sqnr = sqnr_db(
            factor.frobenius_sq(&w_ref_f64, out_dim, in_dim),
            factor.frobenius_sq(&rem_unw, out_dim, in_dim),
        );
        assert!(
            weighted_rep.weighted_eora_sqnr_db > unw_weighted_sqnr + 2.0,
            "weighted EoRA ({:.2} dB) must beat unweighted ({unw_weighted_sqnr:.2} dB)",
            weighted_rep.weighted_eora_sqnr_db
        );
    }

    #[test]
    #[ignore = "requires SIPHON_MODEL (and optional SIPHON_EORA_REF / SIPHON_EORA_QUANT)"]
    fn bench_eora_live_checkpoint() -> Result<()> {
        let model_path = std::env::var("SIPHON_EORA_QUANT")
            .or_else(|_| std::env::var("SIPHON_MODEL"))
            .context("set SIPHON_MODEL (or SIPHON_EORA_QUANT + SIPHON_EORA_REF)")?;
        let ref_path = std::env::var("SIPHON_EORA_REF").ok();
        run_checkpoint_eora_probe(
            Path::new(&model_path),
            ref_path.as_deref().map(Path::new),
            &[8, 16, 32, 64],
        )
    }
}
