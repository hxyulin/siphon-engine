//! GPU-accelerated linear algebra for Hybrid Hessian LDLQ (`dsv41_ldlq.rs`) backed purely by
//! dynamically loaded `libcublas` (`libcublas.so.13` / `libcublas.so.12` / `libcublas.so` on
//! Linux; `cublas64_13.dll` on Windows) + tiny `NB = 64` CPU diagonal panel Cholesky.
//!
//! **Zero handwritten `.cu` files, zero `libcusolver` dependency, zero `ash`/`keel` bloat.**
//! On non-CUDA hosts (macOS / CPU-only environments) or whenever `libcublas` / CUDA is
//! unavailable, every operation cleanly reports unavailability so callers fall back to exact CPU
//! routines.
//!
//! # Offloaded Operations (`5120x5120` & `2304x2304`)
//! - `H_ffn = (1/N) X^T X` & `C_qd = (1/N) A^T B` via `cublasDgemm_v2`
//! - 2D Block-256 Walsh-Hadamard Transform `H_rot = (I_b ⊗ H_256) H (I_b ⊗ H_256)` via 2 cuBLAS
//!   calls (`cublasDgemm_v2` + `cublasDgemmStridedBatched`), plus batched `N x (256x256)` 2D FWHT
//!   for per-expert `H_w2`
//! - Blocked Cholesky (`potrf`, FP64 & FP32): `NB = 64` CPU diagonal panel (`~0.03 ms`) +
//!   `cublasDtrsm_v2`/`cublasStrsm_v2` + `cublasDsyrk_v2`/`cublasSsyrk_v2` (offloads 99.8% of the
//!   `44.7G` flops to GPU)
//! - Cross-Layer Ridge Solve `(H_q + lam I) M_delta = -C_qd` + `T_rot = I + alpha * H_256 M_delta^T H_256`
//!   via GPU blocked Cholesky + `2x cublasDtrsm_v2` + 2-call GPU 2D FWHT
//! - Batched FP32/TF32 row-major GEMM (`cublasSgemm_v2`) for Joint Cross-Chunk Scale Refit and
//!   Hessian Output-Gain Correction

use anyhow::Result;

/// Panel block size for hybrid CPU-panel / GPU-trailing blocked Cholesky (`64x64` = `87K` flops).
pub const CHOLESKY_PANEL_NB: usize = 64;

/// Builds the normalized symmetric orthogonal `256 x 256` Walsh-Hadamard matrix
/// `H_256[i, j] = (-1)^popcount(i & j) / 16.0` in row-major `f64`.
#[must_use]
pub fn build_h256_matrix_f64() -> Vec<f64> {
    let mut h = vec![0.0_f64; 256 * 256];
    for i in 0..256usize {
        for j in 0..256usize {
            let sign = if (i & j).count_ones().is_multiple_of(2) {
                0.0625_f64
            } else {
                -0.0625_f64
            };
            h[i * 256 + j] = sign;
        }
    }
    h
}

/// Exact CPU lower-triangular Cholesky (`A = L L^T`) on a small `n x n` row-major `f64` diagonal
/// panel, reading only the lower triangle (`i >= j`), adding `diag_add` to each diagonal entry
/// before factorization, and zeroing the strict upper triangle.
#[inline]
pub(crate) fn cholesky_panel_lower_f64(panel: &mut [f64], n: usize, diag_add: f64) {
    debug_assert_eq!(panel.len(), n * n);
    for i in 0..n {
        let row_i = i * n;
        for j in 0..i {
            let row_j = j * n;
            let mut sum = panel[row_i + j];
            for k in 0..j {
                sum -= panel[row_i + k] * panel[row_j + k];
            }
            let d = panel[row_j + j];
            panel[row_i + j] = if d > 1e-18 { sum / d } else { 0.0 };
        }
        let mut diag_sum = panel[row_i + i] + diag_add;
        for k in 0..i {
            let v = panel[row_i + k];
            diag_sum -= v * v;
        }
        panel[row_i + i] = diag_sum.max(1e-18).sqrt();
        for j in (i + 1)..n {
            panel[row_i + j] = 0.0;
        }
    }
}

/// Copies the symmetrized lower triangle of `src` (`[dim, dim]`) into a fresh `[dim, dim]` buffer.
pub(crate) fn symmetrize_lower_f64(src: &[f64], dim: usize) -> Vec<f64> {
    let mut lower = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        for j in 0..=i {
            lower[i * dim + j] = f64::midpoint(src[i * dim + j], src[j * dim + i]);
        }
    }
    lower
}

/// Solves `L L^T x = b` in-place on `rhs` (`len == dim`) for lower-triangular `lower` (`[dim, dim]`).
/// When `abort_on_small_diag` is `true`, returns `false` if any diagonal entry is non-finite or `<= floor`.
pub(crate) fn cholesky_solve_inplace_f64(
    lower: &[f64],
    dim: usize,
    rhs: &mut [f64],
    floor: f64,
    abort_on_small_diag: bool,
) -> bool {
    for i in 0..dim {
        let mut sum = rhs[i];
        for (lv, &yk) in lower[i * dim..i * dim + i].iter().zip(&rhs[..i]) {
            sum -= lv * yk;
        }
        let diag = lower[i * dim + i];
        if !diag.is_finite() || diag <= floor {
            if abort_on_small_diag {
                return false;
            }
            rhs[i] = 0.0;
        } else {
            rhs[i] = sum / diag;
        }
    }
    for i in (0..dim).rev() {
        let diag = lower[i * dim + i];
        if !diag.is_finite() || diag <= floor {
            if abort_on_small_diag {
                return false;
            }
            rhs[i] = 0.0;
            continue;
        }
        let xi = rhs[i] / diag;
        rhs[i] = xi;
        for (yk, &lv) in rhs[..i].iter_mut().zip(&lower[i * dim..i * dim + i]) {
            *yk -= xi * lv;
        }
    }
    rhs.iter().all(|v| v.is_finite())
}

/// Exact CPU lower-triangular Cholesky (`A = L L^T`) on a small `n x n` row-major `f32` diagonal
/// panel (accumulating inner products in `f64` for stability), reading only the lower triangle
/// (`i >= j`), adding `diag_add` to each diagonal entry, and zeroing the strict upper triangle.
#[cfg(any(test, target_os = "linux", target_os = "windows"))]
#[inline]
pub(crate) fn cholesky_panel_lower_f32(panel: &mut [f32], n: usize, diag_add: f32) {
    debug_assert_eq!(panel.len(), n * n);
    for i in 0..n {
        let row_i = i * n;
        for j in 0..i {
            let row_j = j * n;
            let mut sum = f64::from(panel[row_i + j]);
            for k in 0..j {
                sum -= f64::from(panel[row_i + k]) * f64::from(panel[row_j + k]);
            }
            let d = f64::from(panel[row_j + j]);
            panel[row_i + j] = if d > 1e-12 { (sum / d) as f32 } else { 0.0 };
        }
        let mut diag_sum = f64::from(panel[row_i + i]) + f64::from(diag_add);
        for k in 0..i {
            let v = f64::from(panel[row_i + k]);
            diag_sum -= v * v;
        }
        panel[row_i + i] = diag_sum.max(1e-12).sqrt() as f32;
        for j in (i + 1)..n {
            panel[row_i + j] = 0.0;
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[path = "dsv41_ldlq_linalg_cuda.rs"]
mod cuda_impl;

/// Returns `true` when dynamic `libcublas` GPU linear algebra offload is active on this host.
#[must_use]
pub fn cublas_linalg_available() -> bool {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        cuda_impl::get_cublas().is_some()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        false
    }
}

macro_rules! cublas_forward {
    ($(
        $(#[$meta:meta])*
        pub fn $pub_name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> Result<$ret:ty> => $method:ident ;
    )+) => {
        $(
            $(#[$meta])*
            pub fn $pub_name($($arg: $ty),*) -> Result<$ret> {
                #[cfg(any(target_os = "linux", target_os = "windows"))]
                {
                    let mtx = cuda_impl::get_cublas()
                        .ok_or_else(|| anyhow::anyhow!("cuBLAS GPU linear algebra is unavailable"))?;
                    let guard = mtx.lock().expect("cuBLAS linalg mutex poisoned");
                    guard.$method($($arg),*)
                }
                #[cfg(not(any(target_os = "linux", target_os = "windows")))]
                {
                    let _ = ($($arg,)*);
                    anyhow::bail!("cuBLAS GPU linear algebra is only supported on Linux/Windows")
                }
            }
        )+
    };
}

cublas_forward! {
    /// Computes `H = (1 / seq_len) X^T X` (`[dim, dim]` symmetric `f64`) via GPU `cublasDgemm_v2`.
    pub fn gpu_collect_h_ffn_f64(x_ffn: &[f32], seq_len: usize, dim: usize) -> Result<Vec<f64>> => collect_h_ffn_f64;
    /// Computes `C = (1 / seq_len) A^T B` (`[dim, dim]` row-major `f64`) via GPU `cublasDgemm_v2`.
    pub fn gpu_collect_cross_cov_f64(a: &[f32], b: &[f32], seq_len: usize, dim: usize) -> Result<Vec<f64>> => collect_cross_cov_f64;
    /// Applies 2D Block-256 Walsh-Hadamard transform `(I_b ⊗ H_256) H (I_b ⊗ H_256)` on GPU.
    pub fn gpu_fwht_2d_block256_f64(h: &[f64], dim: usize) -> Result<Vec<f64>> => fwht_2d_block256_f64;
    /// Applies batched 2D `256 x 256` Walsh-Hadamard transform `H_256 B_i H_256` to all `blocks`.
    pub fn gpu_fwht_2d_blocks_256_f64(blocks: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> => fwht_2d_blocks_256_f64;
    /// In-place GPU Blocked Cholesky (`A = L L^T`, FP64).
    pub fn gpu_blocked_cholesky_f64(a: &mut [f64], dim: usize) -> Result<()> => blocked_cholesky_f64;
    /// In-place GPU Blocked Cholesky (`A = L L^T`, FP32).
    pub fn gpu_blocked_cholesky_f32(a: &mut [f32], dim: usize) -> Result<()> => blocked_cholesky_f32;
    /// Solves `L L^T X = RHS` (`[dim, dim]` row-major `f64`) on GPU via `2x cublasDtrsm_v2`.
    pub fn gpu_ridge_solve_f64(l_lower: &[f64], rhs: &[f64], dim: usize) -> Result<Vec<f64>> => ridge_solve_f64;
    /// Fused GPU pipeline: `h_orig -> 2D Block-256 FWHT -> +diag_add*I -> Blocked Cholesky -> L` (`f64`).
    pub fn gpu_build_full_dim_cholesky_from_h_f64(h_orig: &[f64], dim: usize, damp: f32) -> Result<Vec<f64>> => build_full_dim_cholesky_from_h_f64;
    /// Fused GPU pipeline: `x_ffn -> (1/N) X^T X -> 2D Block-256 FWHT -> +diag_add*I -> Blocked Cholesky -> L`.
    pub fn gpu_build_full_dim_cholesky_from_x_f32(x_ffn: &[f32], seq_len: usize, dim: usize, damp: f32) -> Result<Vec<f64>> => build_full_dim_cholesky_from_x_f32;
    /// Fused GPU Cross-Layer Ridge Drift Compensation `T_rot = H_256 (I + alpha * M_delta^T) H_256`.
    pub fn gpu_compute_full_dim_comp_rot_f32(h_qq_opt: Option<&[f64]>, x_q: &[f32], x_ref: &[f32], seq_len: usize, dim: usize, alpha: f32, comp_damp: f32) -> Result<Option<Vec<f32>>> => compute_full_dim_comp_rot_f32;
    /// GPU row-major FP32/TF32 matrix multiply `C[rows, cols] = A[rows, inner] @ B[inner, cols]`.
    pub fn gpu_matmul_f32(lhs: &[f32], rhs: &[f32], rows: usize, inner: usize, cols: usize) -> Result<Vec<f32>> => matmul_f32;
}

/// Cross-platform row-major FP32 matrix multiply `C[rows, cols] = lhs[rows, inner] @ rhs[inner, cols]`,
/// dispatching to GPU `cublasSgemm_v2` when available on CUDA and falling back to parallel CPU.
#[must_use]
pub fn matmul_f32_auto(
    lhs: &[f32],
    rhs: &[f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> Vec<f32> {
    assert_eq!(lhs.len(), rows * inner);
    assert_eq!(rhs.len(), inner * cols);
    if rows == 0 || inner == 0 || cols == 0 {
        return vec![0.0_f32; rows * cols];
    }
    if rows.saturating_mul(inner).saturating_mul(cols) >= 65_536
        && cublas_linalg_available()
        && let Ok(out) = gpu_matmul_f32(lhs, rhs, rows, inner, cols)
    {
        return out;
    }
    let mut out = vec![0.0_f32; rows * cols];
    let run_band = |start: usize, part: &mut [f32]| {
        for (lr, orow) in part.chunks_exact_mut(cols).enumerate() {
            let lrow = &lhs[(start + lr) * inner..(start + lr + 1) * inner];
            for (k, &lv) in lrow.iter().enumerate() {
                let rrow = &rhs[k * cols..(k + 1) * cols];
                for (dst, &rv) in orow.iter_mut().zip(rrow) {
                    *dst = lv.mul_add(rv, *dst);
                }
            }
        }
    };
    if rows * inner * cols < 131_072 {
        run_band(0, &mut out);
    } else {
        crate::streaming_io::par_chunks_mut(&mut out, rows, cols, |start, _, part| {
            run_band(start, part);
        });
    }
    out
}

/// Per-expert Block-256 `H_w2` unnormalized outer-product sum `(expert_id, token_count, h_blocks)`.
pub type ExpertW2BlockSums = Vec<(usize, usize, Vec<Vec<f64>>)>;

cublas_forward! {
    /// GPU batched outer-product accumulation for per-expert Block-256 `H_w2` Hessians via
    /// `cublasDgemmStridedBatched` (exact FP64, zero custom CUDA kernels).
    pub fn gpu_accumulate_w2_diag_blocks_f64(
        expert_hidden: &[f32],
        inter: usize,
        routed_by_exp: &[Vec<(usize, f32)>],
        non_empty_experts: &[usize],
    ) -> Result<ExpertW2BlockSums> => accumulate_w2_diag_blocks_f64;
}

/// Exact parallel CPU outer-product accumulation for per-expert Block-256 `H_w2` Hessians.
#[must_use]
pub fn accumulate_w2_diag_blocks_cpu_f64(
    expert_hidden: &[f32],
    inter: usize,
    routed_by_exp: &[Vec<(usize, f32)>],
    non_empty_experts: &[usize],
) -> ExpertW2BlockSums {
    assert!(inter.is_multiple_of(256));
    let n_w2_chunks = inter / 256;
    if non_empty_experts.is_empty() || n_w2_chunks == 0 {
        return Vec::new();
    }
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(non_empty_experts.len());
    let chunk_e = non_empty_experts.len().div_ceil(n_threads);
    let mut thread_outputs: Vec<ExpertW2BlockSums> = vec![Vec::new(); n_threads];

    std::thread::scope(|scope| {
        let mut off = 0usize;
        for out_vec in &mut thread_outputs {
            if off >= non_empty_experts.len() {
                break;
            }
            let take = chunk_e.min(non_empty_experts.len() - off);
            let exp_slice = &non_empty_experts[off..off + take];
            off += take;
            scope.spawn(move || {
                for &e in exp_slice {
                    let slots = &routed_by_exp[e];
                    let nt = slots.len();
                    let mut h_sum: Vec<Vec<f64>> =
                        (0..n_w2_chunks).map(|_| vec![0.0_f64; 256 * 256]).collect();
                    for &(slot, route_w) in slots {
                        let a_row = &expert_hidden[slot * inter..(slot + 1) * inter];
                        let rw2 = f64::from(route_w) * f64::from(route_w);
                        for ch in 0..n_w2_chunks {
                            let ac = &a_row[ch * 256..(ch + 1) * 256];
                            let hb = &mut h_sum[ch];
                            for i in 0..256 {
                                let ai = f64::from(ac[i]) * rw2;
                                let row_h = &mut hb[i * 256..(i + 1) * 256];
                                for j in 0..=i {
                                    row_h[j] += ai * f64::from(ac[j]);
                                }
                            }
                        }
                    }
                    for hb in &mut h_sum {
                        for i in 0..256 {
                            for j in 0..i {
                                hb[j * 256 + i] = hb[i * 256 + j];
                            }
                        }
                    }
                    out_vec.push((e, nt, h_sum));
                }
            });
        }
    });

    let mut out = Vec::with_capacity(non_empty_experts.len());
    for batch in thread_outputs {
        out.extend(batch);
    }
    out
}

/// Cross-platform per-expert Block-256 `H_w2` outer-product accumulation: offloads to GPU
/// `cublasDgemmStridedBatched` on CUDA when `total_slots >= 32`, falling back to parallel CPU.
#[must_use]
pub fn accumulate_w2_diag_blocks_auto_f64(
    expert_hidden: &[f32],
    inter: usize,
    routed_by_exp: &[Vec<(usize, f32)>],
    non_empty_experts: &[usize],
) -> ExpertW2BlockSums {
    let total_slots: usize = non_empty_experts
        .iter()
        .map(|&e| routed_by_exp[e].len())
        .sum();
    if total_slots >= 32
        && cublas_linalg_available()
        && let Ok(res) = gpu_accumulate_w2_diag_blocks_f64(
            expert_hidden,
            inter,
            routed_by_exp,
            non_empty_experts,
        )
    {
        return res;
    }
    accumulate_w2_diag_blocks_cpu_f64(expert_hidden, inter, routed_by_exp, non_empty_experts)
}

#[cfg(test)]
#[path = "dsv41_ldlq_linalg_tests.rs"]
mod tests;
