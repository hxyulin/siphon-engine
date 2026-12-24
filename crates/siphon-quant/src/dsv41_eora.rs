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
    decoder_engine::transport::f32_to_fp8_e4m3,
    dsv41::weights::Dsv41LinearWeight,
    nvfp4_host::{
        bf16_bits_to_f32, dequant_fp8_b128_to_bf16, dequant_mxfp8_to_bf16, fp8_e4m3_to_f32,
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
    pub rank: usize,
    pub power_iters: usize,
    pub oversampling: usize,
    pub damping: f64,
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

/// Computed rank-`r` EoRA adapter factors `B [out_dim, rank]` and `A [rank, in_dim]`.
#[derive(Debug, Clone)]
pub struct EoraFactors {
    pub out_dim: usize,
    pub in_dim: usize,
    pub rank: usize,
    pub lora_a: Vec<f32>,
    pub lora_b: Vec<f32>,
    pub singular_values: Vec<f64>,
}

impl EoraFactors {
    /// Adapter storage size in bytes when exported in BF16.
    #[must_use]
    pub const fn adapter_bytes_bf16(&self) -> usize {
        (self.out_dim * self.rank + self.rank * self.in_dim) * 2
    }

    /// Reconstructs the dense low-rank correction `B @ A` (`[out_dim, in_dim]` row-major `f32`).
    #[must_use]
    pub fn reconstruct_delta_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.out_dim * self.in_dim];
        if self.rank == 0 {
            return out;
        }
        for (b_row, o_row) in self
            .lora_b
            .chunks_exact(self.rank)
            .zip(out.chunks_exact_mut(self.in_dim))
        {
            for (k, &b_ik) in b_row.iter().enumerate() {
                if b_ik != 0.0 {
                    for (dst, &a_kj) in o_row
                        .iter_mut()
                        .zip(&self.lora_a[k * self.in_dim..(k + 1) * self.in_dim])
                    {
                        *dst += b_ik * a_kj;
                    }
                }
            }
        }
        out
    }
}

/// Exact quality and storage report for an EoRA residual adapter on one weight matrix.
#[derive(Debug, Clone)]
pub struct EoraReport {
    pub out_dim: usize,
    pub in_dim: usize,
    pub rank: usize,
    pub base_sqnr_db: f64,
    pub eora_sqnr_db: f64,
    pub sqnr_gain_db: f64,
    pub weighted_base_sqnr_db: f64,
    pub weighted_eora_sqnr_db: f64,
    pub weighted_sqnr_gain_db: f64,
    pub frobenius_reduction_pct: f64,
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
        for j in 0..=i {
            lower[i * dim + j] = f64::midpoint(sym_mat[i * dim + j], sym_mat[j * dim + i]);
        }
    }
    crate::dsv41_ldlq_linalg::cholesky_panel_lower_f64(&mut lower, dim, damping);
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

fn par_threads(work: usize, rows: usize) -> usize {
    if work >= 2_000_000 {
        std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(rows)
    } else {
        1
    }
}

/// Computes `LHS @ RHS` (`[rows, cols] = [rows, inner] @ [inner, cols]`) in `f64`.
fn matmul_f64(lhs: &[f64], rhs: &[f64], rows: usize, inner: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols];
    if rows == 0 || inner == 0 || cols == 0 {
        return out;
    }
    let run = |l: &[f64], o: &mut [f64]| {
        for (lr, or) in l.chunks_exact(inner).zip(o.chunks_exact_mut(cols)) {
            for (p, &v) in lr.iter().enumerate() {
                if v != 0.0 {
                    for (dst, &rv) in or.iter_mut().zip(&rhs[p * cols..(p + 1) * cols]) {
                        *dst += v * rv;
                    }
                }
            }
        }
    };
    let n_threads = par_threads(rows.saturating_mul(inner).saturating_mul(cols), rows);
    if n_threads <= 1 {
        run(lhs, &mut out);
    } else {
        let cr = rows.div_ceil(n_threads);
        std::thread::scope(|s| {
            for (ti, oc) in out.chunks_mut(cr * cols).enumerate() {
                let (r0, r1) = (ti * cr, ((ti + 1) * cr).min(rows));
                s.spawn(move || run(&lhs[r0 * inner..r1 * inner], oc));
            }
        });
    }
    out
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
    let accum = |l: &[f64], r: &[f64], o: &mut [f64]| {
        for (lr, rr) in l.chunks_exact(lhs_cols).zip(r.chunks_exact(rhs_cols)) {
            for (i, &lv) in lr.iter().enumerate() {
                if lv != 0.0 {
                    for (dst, &rv) in o[i * rhs_cols..(i + 1) * rhs_cols].iter_mut().zip(rr) {
                        *dst += lv * rv;
                    }
                }
            }
        }
    };
    let n_threads = par_threads(rows.saturating_mul(lhs_cols).saturating_mul(rhs_cols), rows);
    if n_threads <= 1 {
        accum(lhs, rhs, &mut out);
    } else {
        let cr = rows.div_ceil(n_threads);
        let parts: Vec<Vec<f64>> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..rows)
                .step_by(cr)
                .map(|r0| {
                    let r1 = (r0 + cr).min(rows);
                    s.spawn(move || {
                        let mut loc = vec![0.0_f64; lhs_cols * rhs_cols];
                        accum(
                            &lhs[r0 * lhs_cols..r1 * lhs_cols],
                            &rhs[r0 * rhs_cols..r1 * rhs_cols],
                            &mut loc,
                        );
                        loc
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().expect("worker")).collect()
        });
        for p in parts {
            for (d, &v) in out.iter_mut().zip(&p) {
                *d += v;
            }
        }
    }
    out
}

/// Orthonormalizes columns of `mat` (`[rows, cols]` row-major) via 2-pass Modified Gram-Schmidt.
fn orthonormalize_columns_mgs(mat: &[f64], rows: usize, cols: usize) -> (Vec<f64>, usize) {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(cols);
    for col in 0..cols {
        let mut vec: Vec<f64> = (0..rows).map(|r| mat[r * cols + col]).collect();
        for _ in 0..2 {
            for prev in &basis {
                let dot: f64 = vec.iter().zip(prev).map(|(&x, &y)| x * y).sum();
                vec.iter_mut()
                    .zip(prev)
                    .for_each(|(vi, &pi)| *vi -= dot * pi);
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
        (0..rows).for_each(|r| q_mat[r * eff + c] = col[r]);
    }
    (q_mat, eff)
}

/// Symmetric Jacobi eigendecomposition of `gram [dim, dim]`, sorted descending by eigenvalue.
fn symmetric_jacobi_eigen(gram: &[f64], dim: usize) -> (Vec<f64>, Vec<f64>) {
    if dim == 0 {
        return (Vec::new(), Vec::new());
    }
    let (mut mat, mut vecs) = (gram.to_vec(), vec![0.0_f64; dim * dim]);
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
                let (app, aqq) = (mat[p * dim + p], mat[q * dim + q]);
                let tau = (aqq - app) / (2.0 * apq);
                let tan_th = tau.signum() / (tau.abs() + tau.hypot(1.0));
                let cos_th = 1.0 / tan_th.hypot(1.0);
                let sin_th = tan_th * cos_th;
                (
                    mat[p * dim + p],
                    mat[q * dim + q],
                    mat[p * dim + q],
                    mat[q * dim + p],
                ) = (app - tan_th * apq, aqq + tan_th * apq, 0.0, 0.0);
                for r in 0..dim {
                    if r != p && r != q {
                        let (arp, arq) = (mat[r * dim + p], mat[r * dim + q]);
                        let (nrp, nrq) = (cos_th * arp - sin_th * arq, sin_th * arp + cos_th * arq);
                        (
                            mat[r * dim + p],
                            mat[p * dim + r],
                            mat[r * dim + q],
                            mat[q * dim + r],
                        ) = (nrp, nrp, nrq, nrq);
                    }
                    let (vrp, vrq) = (vecs[r * dim + p], vecs[r * dim + q]);
                    vecs[r * dim + p] = cos_th * vrp - sin_th * vrq;
                    vecs[r * dim + q] = sin_th * vrp + cos_th * vrq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&i, &j| mat[j * dim + j].total_cmp(&mat[i * dim + i]));
    let evals = order.iter().map(|&c| mat[c * dim + c]).collect();
    let mut sorted_vecs = vec![0.0_f64; dim * dim];
    for (new_c, &old_c) in order.iter().enumerate() {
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
    let (mut basis_q, mut k_eff) = orthonormalize_columns_mgs(
        &matmul_f64(m_mat, &omega, rows, cols, sketch_k),
        rows,
        sketch_k,
    );
    if k_eff == 0 {
        return (basis_q, 0);
    }
    for _ in 0..power_iters {
        let (q_z, kz) = orthonormalize_columns_mgs(
            &matmul_at_b_f64(m_mat, &basis_q, rows, cols, k_eff),
            cols,
            k_eff,
        );
        if kz == 0 {
            break;
        }
        let (q_next, k_next) =
            orthonormalize_columns_mgs(&matmul_f64(m_mat, &q_z, rows, cols, kz), rows, kz);
        if k_next == 0 {
            break;
        }
        (basis_q, k_eff) = (q_next, k_next);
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
    let w_top: Vec<f64> = (0..k_eff)
        .flat_map(|row| w_evecs[row * k_eff..row * k_eff + r_eff].iter().copied())
        .collect();
    let u_r = matmul_f64(&basis_q, &w_top, rows, k_eff, r_eff);
    let s_vals: Vec<f64> = evals[..r_eff]
        .iter()
        .map(|&ev| ev.max(0.0).sqrt())
        .collect();
    let s_thresh = (s_vals.first().copied().unwrap_or(0.0) * 1e-13).max(1e-18);

    let wt_b = matmul_at_b_f64(&w_top, &b_small, k_eff, r_eff, cols);
    let mut vt_r = vec![0.0_f64; r_eff * cols];
    for (i, &sv) in s_vals.iter().enumerate() {
        if sv > s_thresh {
            let inv_s = sv.recip();
            for (dst, &val) in vt_r[i * cols..(i + 1) * cols]
                .iter_mut()
                .zip(&wt_b[i * cols..(i + 1) * cols])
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
    for (dst, src) in u_pad.chunks_exact_mut(max_r).zip(u_r.chunks_exact(r_eff)) {
        dst[..r_eff].copy_from_slice(src);
    }
    let (mut s_pad, mut vt_pad) = (vec![0.0_f64; max_r], vec![0.0_f64; max_r * cols]);
    s_pad[..r_eff].copy_from_slice(&s_vals);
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
            Self::Diag(diag) => mat
                .chunks_exact(in_dim)
                .flat_map(|row| row.iter().zip(diag).map(|(&v, &c)| v * c))
                .collect(),
            Self::CholLower(lower) => matmul_f64(mat, lower, out_dim, in_dim, in_dim),
        }
    }

    fn solve_right_inv(&self, a_raw: &[f64], rank: usize, in_dim: usize) -> Vec<f64> {
        match self {
            Self::Identity => a_raw.to_vec(),
            Self::Diag(diag) => a_raw
                .chunks_exact(in_dim)
                .flat_map(|row| {
                    row.iter()
                        .zip(diag)
                        .map(|(&val, &c)| if c > 1e-18 { val / c } else { 0.0 })
                })
                .collect(),
            Self::CholLower(lower) => solve_right_lower_tri_f64(a_raw, lower, rank, in_dim),
        }
    }

    fn frobenius_sq(&self, mat: &[f64], out_dim: usize, in_dim: usize) -> f64 {
        match self {
            Self::Identity => mat.iter().map(|&v| v * v).sum(),
            Self::Diag(_) | Self::CholLower(_) => self
                .apply_right(mat, out_dim, in_dim)
                .iter()
                .map(|&v| v * v)
                .sum(),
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

    let (sig_unw, base_unw, eora_unw) = (
        w_ref_f64.iter().map(|&v| v * v).sum::<f64>(),
        delta_f64.iter().map(|&v| v * v).sum::<f64>(),
        rem_f64.iter().map(|&v| v * v).sum::<f64>(),
    );
    let (sig_w, base_w, eora_w) = if matches!(factor_c, WeightingFactor::Identity) {
        (sig_unw, base_unw, eora_unw)
    } else {
        (
            factor_c.frobenius_sq(w_ref_f64, factors.out_dim, factors.in_dim),
            factor_c.frobenius_sq(delta_f64, factors.out_dim, factors.in_dim),
            factor_c.frobenius_sq(&rem_f64, factors.out_dim, factors.in_dim),
        )
    };
    let (base_sqnr_db, eora_sqnr_db) = (sqnr_db(sig_unw, base_unw), sqnr_db(sig_unw, eora_unw));
    let (weighted_base_sqnr_db, weighted_eora_sqnr_db) =
        (sqnr_db(sig_w, base_w), sqnr_db(sig_w, eora_w));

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
        frobenius_reduction_pct: if base_w > 0.0 {
            (1.0 - (eora_w / base_w).sqrt()) * 100.0
        } else {
            0.0
        },
        adapter_bytes_bf16: factors.adapter_bytes_bf16(),
    }
}

/// Computes closed-form EoRA factors `(B, A)` and exact [`EoraReport`] for residual
/// `Delta = W_ref - W_quant` (`[out_dim, in_dim]`) under `weighting`.
pub fn compute_eora_factors(
    w_ref: &[f32],
    w_quant: &[f32],
    out_dim: usize,
    in_dim: usize,
    cfg: EoraConfig,
    weighting: EoraWeighting<'_>,
) -> Result<(EoraFactors, EoraReport)> {
    let n_elem = out_dim.checked_mul(in_dim).context("dimension overflow")?;
    ensure!(w_ref.len() == n_elem && w_quant.len() == n_elem && out_dim > 0 && in_dim > 0);
    let w_ref_f64: Vec<f64> = w_ref.iter().map(|&x| f64::from(x)).collect();
    let delta_f64: Vec<f64> = w_ref
        .iter()
        .zip(w_quant)
        .map(|(&r, &q)| f64::from(r) - f64::from(q))
        .collect();
    let factor_c = WeightingFactor::from_spec(weighting, in_dim, cfg.damping)?;
    let svd = randomized_svd_f64(
        &factor_c.apply_right(&delta_f64, out_dim, in_dim),
        out_dim,
        in_dim,
        cfg.rank,
        cfg.power_iters,
        cfg.oversampling,
        cfg.seed,
    )?;
    let rank = svd.rank;
    let (mut b_f64, mut a_scaled) = (vec![0.0_f64; out_dim * rank], vec![0.0_f64; rank * in_dim]);
    for k in 0..rank {
        let root_s = svd.s[k].max(0.0).sqrt();
        for i in 0..out_dim {
            b_f64[i * rank + k] = svd.u[i * rank + k] * root_s;
        }
        for (dst, &val) in a_scaled[k * in_dim..(k + 1) * in_dim]
            .iter_mut()
            .zip(&svd.vt[k * in_dim..(k + 1) * in_dim])
        {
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
    ensure!(!tensors.is_empty(), "cannot export empty EoRA adapter");
    ensure!(rank > 0, "PEFT LoRA rank must be > 0");
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create adapter dir {}", out_dir.display()))?;

    let mut target_modules = BTreeSet::new();
    let mut owned_buffers: Vec<(String, Vec<usize>, Vec<u8>)> =
        Vec::with_capacity(tensors.len() * 2);
    let to_bf16 = |vals: &[f32]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect()
    };

    for (raw_key, factors) in tensors {
        ensure!(
            factors.rank == rank
                && factors.lora_a.len() == rank * factors.in_dim
                && factors.lora_b.len() == factors.out_dim * rank,
            "tensor `{raw_key}` factor shape mismatch"
        );
        let base_key = raw_key.strip_suffix(".weight").unwrap_or(raw_key);
        if let Some(leaf) = base_key.rsplit('.').next().filter(|s| !s.is_empty()) {
            target_modules.insert(leaf.to_string());
        }
        for (name, shape, bytes) in [
            (
                format!("{base_key}.lora_A.weight"),
                vec![rank, factors.in_dim],
                to_bf16(&factors.lora_a),
            ),
            (
                format!("{base_key}.lora_B.weight"),
                vec![factors.out_dim, rank],
                to_bf16(&factors.lora_b),
            ),
        ] {
            owned_buffers.push((name, shape, bytes));
        }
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

    let views: BTreeMap<String, TensorView<'_>> = owned_buffers
        .iter()
        .map(|(n, sh, b)| Ok((n.clone(), TensorView::new(Dtype::BF16, sh.clone(), b)?)))
        .collect::<Result<_>>()?;
    safetensors::serialize_to_file(&views, None, &out_dir.join("adapter_model.safetensors"))
        .context("write adapter_model.safetensors")
}

/// Quantizes and dequantizes a 2D `[rows, cols]` matrix using ModelOpt NVFP4.
pub fn quantize_dequant_nvfp4_matrix(w: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
    ensure!(
        w.len() == rows * cols && cols.is_multiple_of(16),
        "NVFP4 requires len == rows*cols and cols ({cols}) % 16 == 0"
    );
    let lin = Dsv41LinearWeight::Fp32 {
        data: w.to_vec(),
        out_dim: rows,
        in_dim: cols,
    };
    match crate::dsv41_eval::simulate_linear_nvfp4(&lin) {
        Dsv41LinearWeight::Fp32 { data, .. } => Ok(data),
        _ => unreachable!(),
    }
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
            let sign = if v.is_sign_negative() { 0x80u8 } else { 0 };
            *d = fp8_e4m3_to_f32(sign | f32_to_fp8_e4m3((v * inv_sc).abs())) * sc;
        }
    }
    Ok(out)
}

/// Quantizes and dequantizes a 2D `[rows, cols]` matrix using Siphon's canonical `T16` (`g256`).
pub fn quantize_dequant_t16_matrix(
    w: &[f32],
    rows: usize,
    cols: usize,
    k_bits: u32,
) -> Result<Vec<f32>> {
    ensure!(
        w.len() == rows * cols && (3..=7).contains(&k_bits) && cols.is_multiple_of(256),
        "T16 requires len == rows*cols, k_bits in 3..=7, and cols % 256 == 0"
    );
    let n_chunks = cols / 256;
    let mut out = vec![0.0_f32; w.len()];
    let (mut codes, mut scales) = (
        vec![0u8; n_chunks * t16_chunk_bytes(k_bits)],
        vec![f16::ZERO; n_chunks],
    );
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
    let sc_bytes = index.bytes(
        index
            .get(&format!("{stem}.weight_scale"))
            .with_context(|| format!("missing NVFP4 `{stem}.weight_scale`"))?,
    );
    let gs_bytes = index.bytes(
        index
            .get(&format!("{stem}.weight_scale_2"))
            .with_context(|| format!("missing NVFP4 `{stem}.weight_scale_2`"))?,
    );
    ensure!(gs_bytes.len() == 4, "unexpected weight_scale_2 len");
    let gs2 = f32::from_le_bytes(gs_bytes.try_into().expect("4 bytes"));
    let mut out = vec![0.0_f32; rows * cols];
    for ((q_row, s_row), dst) in bytes
        .chunks_exact(cols / 2)
        .zip(sc_bytes.chunks_exact(cols / 16))
        .zip(out.chunks_exact_mut(cols))
    {
        dequant_nvfp4_row(q_row, s_row, gs2, dst);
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
    if let Some(sc) = index
        .get(&format!("{stem}.weight_scale_inv"))
        .or_else(|| index.get(&format!("{stem}.weight_scale")))
    {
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
            return if sc_f32.len() == rows.div_ceil(128) * cols.div_ceil(128) {
                dequant_fp8_b128_to_bf16(bytes, &sc_f32, rows, cols)
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect()
            } else if sc_f32.len() == rows {
                bytes
                    .chunks_exact(cols)
                    .zip(&sc_f32)
                    .flat_map(|(row, &s)| row.iter().map(move |&b| fp8_e4m3_to_f32(b) * s))
                    .collect()
            } else {
                let s0 = sc_f32.first().copied().unwrap_or(1.0);
                bytes.iter().map(|&b| fp8_e4m3_to_f32(b) * s0).collect()
            };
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
        Dtype::U8 => Ok((
            load_nvfp4_matrix_f32(index, stem, bytes, rows, cols * 2)?,
            rows,
            cols * 2,
        )),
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
    Bf16,
    Fp8,
}

/// Low-precision format used for tail rows (`hot_k..vocab_size`) in frequency-tiered head probing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadTailQuant {
    Nvfp4,
    T16 { k_bits: u32 },
    Fp8,
}

/// Configuration for [`probe_frequency_tiered_head`].
#[derive(Debug, Clone, Copy)]
pub struct FreqTieredHeadConfig {
    pub hot_k: usize,
    pub zipf_alpha: f64,
    pub zipf_prior_strength: f64,
    pub hot_format: HeadHotFormat,
    pub tail_quant: HeadTailQuant,
}

/// Quantitative report comparing uniform vs frequency-tiered LM-head / embedding quantization.
#[derive(Debug, Clone)]
pub struct FreqTieredHeadReport {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub hot_k: usize,
    pub zipf_alpha: f64,
    pub hot_format: HeadHotFormat,
    pub tail_quant: HeadTailQuant,
    pub zipf_hot_mass_pct: f64,
    pub uniform_bf16_mib: f64,
    pub uniform_fp8_mib: f64,
    pub uniform_tail_mib: f64,
    pub tiered_mib: f64,
    pub saved_vs_bf16_mib: f64,
    pub saved_vs_bf16_pct: f64,
    pub saved_vs_fp8_mib: f64,
    pub uniform_tail_weighted_mse: f64,
    pub tiered_weighted_mse: f64,
    pub uniform_tail_kl_nats: f64,
    pub tiered_kl_nats: f64,
    pub uniform_tail_top1_agree: f64,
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

#[derive(Default)]
struct HeadEvalAccum {
    unif_wmse: f64,
    tier_wmse: f64,
    unif_kl: f64,
    tier_kl: f64,
    unif_hits: usize,
    tier_hits: usize,
}

/// Evaluates reference, uniform, and frequency-tiered head reconstructions in one pass.
#[expect(
    clippy::too_many_arguments,
    reason = "head eval buffers + Zipf weights"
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
    let (mut acc, mut l_ref, mut l_unif, mut l_tier) = (
        HeadEvalAccum::default(),
        vec![0.0_f64; vocab_size],
        vec![0.0_f64; vocab_size],
        vec![0.0_f64; vocab_size],
    );
    let lse = |xs: &[f64], mx: f64| mx + xs.iter().map(|&x| (x - mx).exp()).sum::<f64>().ln();
    let dot = |w: &[f32], h: &[f32]| -> f64 {
        w.iter()
            .zip(h)
            .map(|(&wv, &hv)| f64::from(wv) * f64::from(hv))
            .sum()
    };
    let argmax = |xs: &[f64]| {
        xs.iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((0, f64::NEG_INFINITY))
    };

    for h in hidden_samples.chunks_exact(hidden_size) {
        for v in 0..vocab_size {
            let s = v * hidden_size..(v + 1) * hidden_size;
            let (dr, du, dt) = (
                dot(&w_ref[s.clone()], h),
                dot(&w_unif[s.clone()], h),
                dot(&w_tiered[s], h),
            );
            acc.unif_wmse += zipf[v] * (du - dr).powi(2);
            acc.tier_wmse += zipf[v] * (dt - dr).powi(2);
            (l_ref[v], l_unif[v], l_tier[v]) =
                (dr + log_prior[v], du + log_prior[v], dt + log_prior[v]);
        }
        let ((ar, mr), (au, mu), (at, mt)) = (argmax(&l_ref), argmax(&l_unif), argmax(&l_tier));
        acc.unif_hits += usize::from(au == ar);
        acc.tier_hits += usize::from(at == ar);
        let (lr, lu, lt) = (lse(&l_ref, mr), lse(&l_unif, mu), lse(&l_tier, mt));
        let (mut kl_u, mut kl_t) = (0.0_f64, 0.0_f64);
        for v in 0..vocab_size {
            let log_p = l_ref[v] - lr;
            let p = log_p.exp();
            if p > 1e-18 {
                kl_u += p * (log_p - (l_unif[v] - lu));
                kl_t += p * (log_p - (l_tier[v] - lt));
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
    let (tail_b, hot_b) = (
        row_bytes_tail(cfg.tail_quant, hidden_size),
        row_bytes_hot(cfg.hot_format, hidden_size),
    );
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
    const PATS: &[&str] = &[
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
    for pat in PATS {
        for (name, entry) in index.tensors() {
            if found.len() >= max_targets {
                return found;
            }
            if entry.shape.len() == 2
                && (name.contains("layers.2.") || name.contains("layers.0."))
                && let Some(stem) = name
                    .ends_with(pat)
                    .then(|| name.strip_suffix(".weight"))
                    .flatten()
                && !found.iter().any(|s| s == stem)
            {
                found.push(stem.to_string());
            }
        }
    }
    found
}

fn probe_checkpoint_head(quant_index: &ShardIndex) -> Result<()> {
    let Some(&head_stem) = [
        "head",
        "embed",
        "lm_head",
        "model.embed_tokens",
        "model.language_model.embed_tokens",
        "language_model.lm_head",
    ]
    .iter()
    .find(|&&name| quant_index.contains(&format!("{name}.weight"))) else {
        return Ok(());
    };
    let (w_head, full_vocab, hidden) = load_matrix_f32_from_shard(quant_index, head_stem)?;
    let eval_vocab = full_vocab.min(65_536);
    let mut rng = SplitMix64::new(0xF1EA_71E2);
    let inv_sqrt_h = (hidden as f64).sqrt().recip();
    let samples: Vec<f32> = (0..16 * hidden)
        .map(|_| (rng.next_normal_f64() * inv_sqrt_h) as f32)
        .collect();
    println!(
        "\n=== Frequency-Tiered Head Probe: `{head_stem}` ({eval_vocab}x{hidden}) ===\n\
         {:>8} {:>8} {:>9} {:>9} {:>10} {:>10} {:>9} {:>9}",
        "hot_k", "Zipf%", "TierMiB", "SaveBF16", "UnifKL", "TierKL", "UnifTop1", "TierTop1"
    );
    for &hot_k in &[8_192usize, 16_384, 32_768] {
        if hot_k < eval_vocab {
            let r = probe_frequency_tiered_head(
                &w_head[..eval_vocab * hidden],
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
                r.hot_k,
                r.zipf_hot_mass_pct,
                r.tiered_mib,
                r.saved_vs_bf16_pct,
                r.uniform_tail_kl_nats,
                r.tiered_kl_nats,
                r.uniform_tail_top1_agree * 100.0,
                r.tiered_top1_agree * 100.0,
            );
        }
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
    let ref_index = ref_dir
        .map(|p| {
            ShardIndex::open(p)
                .with_context(|| format!("failed to open ref checkpoint {}", p.display()))
        })
        .transpose()?;
    println!(
        "=== EoRA Real-Checkpoint Probe: {} ===\n\
         {:<48} {:>11} {:>4} {:>9} {:>9} {:>8} {:>8} {:>9}",
        model_dir.display(),
        "Tensor",
        "Shape",
        "Rank",
        "Base(dB)",
        "EoRA(dB)",
        "Gain(dB)",
        "FrobRed%",
        "BF16(MiB)"
    );
    for stem in &discover_dense_eora_targets(&quant_index, 8) {
        let (w_ref, w_quant, out_dim, in_dim) = if let Some(ref r_idx) = ref_index {
            let ((wr, r0, c0), (wq, r1, c1)) = (
                load_matrix_f32_from_shard(r_idx, stem)?,
                load_matrix_f32_from_shard(&quant_index, stem)?,
            );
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
        for (rep, _) in &evaluate_eora_on_weight_matrix(
            &w_ref,
            &w_quant,
            out_dim,
            in_dim,
            ranks,
            EoraWeighting::Unweighted,
        )? {
            println!(
                "{stem:<48} {out_dim:>5}x{in_dim:<5} {:>4} {:>9.2} {:>9.2} {:>+8.2} {:>7.2}% {:>9.3}",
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

    #[test]
    fn randomized_svd_recovers_exact_low_rank_matrix() {
        let (mut rng, rows, cols, rank) = (SplitMix64::new(42), 96, 64, 8);
        let left: Vec<f64> = (0..rows * rank).map(|_| rng.next_normal_f64()).collect();
        let right: Vec<f64> = (0..rank * cols).map(|_| rng.next_normal_f64()).collect();
        let mat = matmul_f64(&left, &right, rows, rank, cols);
        let svd = randomized_svd_f64(&mat, rows, cols, rank, 2, 8, 7).expect("svd");
        assert!(svd.rank == rank && svd.s.windows(2).all(|w| w[0] >= w[1]));
        let u_s: Vec<f64> = svd
            .u
            .chunks_exact(rank)
            .flat_map(|row| row.iter().zip(&svd.s).map(|(&u, &s)| u * s))
            .collect();
        let rec = matmul_f64(&u_s, &svd.vt, rows, rank, cols);
        let (err_sq, ref_sq): (f64, f64) = (
            mat.iter().zip(&rec).map(|(&a, &b)| (a - b).powi(2)).sum(),
            mat.iter().map(|&a| a * a).sum(),
        );
        assert!((err_sq / ref_sq).sqrt() < 1e-10);
    }
}
