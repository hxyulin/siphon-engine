//! Near-lossless `0.00 bpw` post-processing passes folded directly into quantized `f16` scales:
//!
//! 1. **Joint Cross-Chunk H-Optimal Scale Refit (`--ldlq-joint-scale-refit`)**:
//!    After quantizing all `n_chunks` (`20` for `W1/W3`, `9` for `W2`) of a row into any AbsVQ or
//!    QTIP V=2 format, solves the tiny `n_chunks x n_chunks` SPD system `A s = b`
//!    (`A_{a,b} = u_a^T H_{a,b} u_b`, `b_a = u_a^T (H w)_a`, ridge `1e-6 * diag`) to jointly refit
//!    all `n_chunks` `f16` scales with a monotonic `f16`-rounded acceptance guarantee.
//! 2. **MSE-Shrinkage Output-Gain Correction (`--output-gain-correction <off|data-free|hessian>`)**:
//!    Computes per-expert scalar gain `g = sum(w^2) / sum(q * w)` (`DataFree`) or
//!    `g = tr(W H W^T) / tr(Q H W^T)` (`Hessian`), clamped safely to `[0.95, 1.15]`, and folds
//!    `scale *= g` directly into the `f16` scales (`0.00 bpw`, `0` decode overhead).

use anyhow::{Result, bail, ensure};
use half::f16;

use crate::{
    dsv41_ldlq::{
        Block256LdlqFactors, Dsv41LdlqConfig, FullDimLdlqFactors, LayerLdlqFactors, LdlqExpertProj,
        apply_comp_rot_cpu,
    },
    dsv41_ldlq_linalg::{cholesky_panel_lower_f64, cublas_linalg_available, gpu_matmul_f32},
};
use siphon_runtime::{
    absvq::{
        ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB, MoeMatrixFormat,
        dequant_nvfp4_row, fwht_256_inplace,
    },
    qtip::dequant_qtip_v2_chunk_rot,
};

/// Minimum allowed MSE-shrinkage output-gain multiplier (`0.95`).
pub const OUTPUT_GAIN_MIN: f64 = 0.95;
/// Maximum allowed MSE-shrinkage output-gain multiplier (`1.15`).
pub const OUTPUT_GAIN_MAX: f64 = 1.15;

/// Mode controlling MSE-shrinkage Output-Gain Correction (`0.00 bpw`, folded into `f16` scales).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputGainMode {
    /// Disabled (default — leaves existing quantized baselines bit-identical).
    #[default]
    Off,
    /// Data-free per-expert unbiased gain `g = sum(w^2) / sum(q * w)`, clamped `[0.95, 1.15]`.
    DataFree,
    /// Data-free per-expert variance-preserving gain `g = sqrt(sum(w^2) / sum(q * w))`
    /// (`Var(y_q) == Var(y_ref)`, avoids high-bitrate PPL over-sharpening).
    DataFreeVar,
    /// Hessian-weighted per-expert unbiased gain `g = tr(W H W^T) / tr(Q H W^T)`.
    Hessian,
    /// Hessian-weighted per-expert variance-preserving gain `g = sqrt(tr(W H W^T) / tr(Q H W^T))`.
    HessianVar,
}

impl OutputGainMode {
    /// Parses CLI string (`"off"`, `"data-free"`, `"data-free-var"`, `"hessian"`, `"hessian-var"`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Ok(Self::Off),
            "data-free" | "data_free" | "datafree" => Ok(Self::DataFree),
            "data-free-var" | "data_free_var" | "datafree-var" => Ok(Self::DataFreeVar),
            "hessian" | "h" => Ok(Self::Hessian),
            "hessian-var" | "hessian_var" | "h-var" => Ok(Self::HessianVar),
            other => bail!(
                "unsupported --output-gain-correction `{other}` (expected `off`, `data-free`, `data-free-var`, `hessian`, or `hessian-var`)"
            ),
        }
    }

    /// Canonical CLI name for this mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::DataFree => "data-free",
            Self::DataFreeVar => "data-free-var",
            Self::Hessian => "hessian",
            Self::HessianVar => "hessian-var",
        }
    }

    /// Whether this mode uses Hessian weighting.
    #[must_use]
    pub const fn uses_hessian(self) -> bool {
        matches!(self, Self::Hessian | Self::HessianVar)
    }

    /// Whether this mode takes `sqrt(num / den)` (variance-preserving) vs `num / den`.
    #[must_use]
    pub const fn is_variance_preserving(self) -> bool {
        matches!(self, Self::DataFreeVar | Self::HessianVar)
    }
}

/// Decodes one 256-weight chunk of any rotated AbsVQ or QTIP V=2 format at **unit scale (`s = 1.0`)**
/// directly in `H_256`-rotated space (zero FWHT needed).
pub fn decode_chunk_unit_rot(
    fmt: MoeMatrixFormat,
    chunk_bytes: &[u8],
    out: &mut [f32; 256],
) -> Result<()> {
    const INV64: f32 = 1.0 / 64.0;
    match fmt {
        MoeMatrixFormat::AbsVq4d256 => {
            ensure!(chunk_bytes.len() == 96);
            for lane in 0..32 {
                let idx0 = usize::from(chunk_bytes[lane * 2]);
                let idx1 = usize::from(chunk_bytes[lane * 2 + 1]);
                let sgn = chunk_bytes[64 + lane];
                for j in 0..4 {
                    let c0 = f32::from(ABSVQ_4D256_CB[idx0 * 4 + j]) * INV64;
                    out[lane * 8 + j] = if (sgn & (1u8 << j)) != 0 { -c0 } else { c0 };
                    let c1 = f32::from(ABSVQ_4D256_CB[idx1 * 4 + j]) * INV64;
                    out[lane * 8 + 4 + j] = if (sgn & (1u8 << (j + 4))) != 0 {
                        -c1
                    } else {
                        c1
                    };
                }
            }
            Ok(())
        }
        MoeMatrixFormat::AbsVq4096 => {
            ensure!(chunk_bytes.len() == 80);
            for lane in 0..32 {
                let p = (lane >> 1) * 3;
                let idx = if (lane & 1) == 0 {
                    usize::from(chunk_bytes[p]) | (usize::from(chunk_bytes[p + 1] & 0x0F) << 8)
                } else {
                    usize::from(chunk_bytes[p + 1] >> 4) | (usize::from(chunk_bytes[p + 2]) << 4)
                };
                let sgn = chunk_bytes[48 + lane];
                for j in 0..8 {
                    let mag = f32::from(ABSVQ_4096_CB[idx * 8 + j]) * INV64;
                    out[lane * 8 + j] = if (sgn & (1u8 << j)) != 0 { -mag } else { mag };
                }
            }
            Ok(())
        }
        MoeMatrixFormat::AbsVq8d256 => {
            ensure!(chunk_bytes.len() == 64);
            for lane in 0..32 {
                let idx = usize::from(chunk_bytes[lane * 2]);
                let sgn = chunk_bytes[lane * 2 + 1];
                for j in 0..8 {
                    let mag = f32::from(ABSVQ_8D256_CB[idx * 8 + j]) * INV64;
                    out[lane * 8 + j] = if (sgn & (1u8 << j)) != 0 { -mag } else { mag };
                }
            }
            Ok(())
        }
        MoeMatrixFormat::AbsVq8d16 => {
            ensure!(chunk_bytes.len() == 48);
            for lane in 0..32 {
                let nib_b = chunk_bytes[lane >> 1];
                let idx = usize::from(if (lane & 1) != 0 {
                    nib_b >> 4
                } else {
                    nib_b & 0x0F
                });
                let sgn = chunk_bytes[16 + lane];
                for j in 0..8 {
                    let mag = f32::from(ABSVQ_8D16_CB[idx * 8 + j]) * INV64;
                    out[lane * 8 + j] = if (sgn & (1u8 << j)) != 0 { -mag } else { mag };
                }
            }
            Ok(())
        }
        f if f.is_qtip_v2() => {
            dequant_qtip_v2_chunk_rot(
                chunk_bytes,
                &[f16::ONE],
                f.qtip_v2_k_bits().unwrap_or(4),
                8,
                out,
            );
            Ok(())
        }
        f if f.is_t16() => {
            siphon_runtime::t16::dequant_t16_chunk_rot(
                chunk_bytes,
                &[f16::ONE],
                f.t16_k_bits().unwrap_or(4),
                8,
                out,
            );
            Ok(())
        }
        other => bail!("decode_chunk_unit_rot does not support {other:?}"),
    }
}

/// Reconstructs the full symmetric damped rotated Hessian `H_rot = L L^T` (`[dim, dim]` row-major
/// `f32`) from a [`FullDimLdlqFactors`] factor set.
#[must_use]
pub fn reconstruct_full_h_rot_f32(factors: &FullDimLdlqFactors) -> Vec<f32> {
    let dim = factors.dim;
    let n_chunks = factors.n_chunks;
    let mut l_full = vec![0.0_f32; dim * dim];
    for ch in 0..n_chunks {
        let b0 = ch * 256;
        let ld = &factors.l_diag_blocks()[ch];
        for r in 0..256 {
            l_full[((b0 + r) * dim + b0)..=((b0 + r) * dim + b0 + r)]
                .copy_from_slice(&ld[(r * 256)..=(r * 256 + r)]);
        }
        if b0 > 0 {
            let lo = &factors.l_off_blocks()[ch];
            for r in 0..256 {
                l_full[(b0 + r) * dim..(b0 + r) * dim + b0]
                    .copy_from_slice(&lo[r * b0..(r + 1) * b0]);
            }
        }
    }

    // Build `L^T` and compute `H_rot = L @ L^T` (GPU when available and dim >= 512, else CPU).
    let mut lt = vec![0.0_f32; dim * dim];
    for r in 0..dim {
        for c in 0..=r {
            lt[c * dim + r] = l_full[r * dim + c];
        }
    }
    if dim >= 512
        && cublas_linalg_available()
        && let Ok(h) = gpu_matmul_f32(&l_full, &lt, dim, dim, dim)
    {
        return h;
    }

    let mut h_rot = vec![0.0_f32; dim * dim];
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(dim.max(1));
    let rows_per_t = dim.div_ceil(n_threads);
    let l_ref = &l_full;
    std::thread::scope(|scope| {
        let mut rem = h_rot.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < dim {
            let take = rows_per_t.min(dim - r0);
            let (part, next) = rem.split_at_mut(take * dim);
            rem = next;
            let start = r0;
            r0 += take;
            scope.spawn(move || {
                for lr in 0..take {
                    let i = start + lr;
                    let row_i = &l_ref[i * dim..=i * dim + i];
                    for j in 0..dim {
                        let k_lim = i.min(j) + 1;
                        let row_j = &l_ref[j * dim..j * dim + k_lim];
                        let mut acc = 0.0_f32;
                        for k in 0..k_lim {
                            acc = row_i[k].mul_add(row_j[k], acc);
                        }
                        part[lr * dim + j] = acc;
                    }
                }
            });
        }
    });
    h_rot
}

/// Solves a tiny `dim x dim` SPD system `A s = rhs` in `f64` with relative diagonal ridge `1e-6`,
/// returning `Some(s)` when well-conditioned.
fn solve_tiny_spd_f64(a_in: &[f64], rhs: &[f64], dim: usize) -> Option<Vec<f64>> {
    debug_assert_eq!(a_in.len(), dim * dim);
    debug_assert_eq!(rhs.len(), dim);
    if dim == 0 {
        return Some(Vec::new());
    }
    let mut trace = 0.0_f64;
    for i in 0..dim {
        trace += a_in[i * dim + i].max(0.0);
    }
    if !trace.is_finite() || trace <= 1e-24 {
        return None;
    }
    let ridge = 1e-6 * (trace / (dim as f64)).max(1e-18);
    let mut lower = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        for j in 0..=i {
            lower[i * dim + j] = f64::midpoint(a_in[i * dim + j], a_in[j * dim + i]);
        }
    }
    cholesky_panel_lower_f64(&mut lower, dim, ridge);

    // Forward substitution: L fwd = rhs
    let mut fwd = vec![0.0_f64; dim];
    for i in 0..dim {
        let mut acc = rhs[i];
        for k in 0..i {
            acc -= lower[i * dim + k] * fwd[k];
        }
        let diag = lower[i * dim + i];
        if !diag.is_finite() || diag <= 1e-15 {
            return None;
        }
        fwd[i] = acc / diag;
    }
    // Back substitution: L^T sol = fwd
    let mut sol = vec![0.0_f64; dim];
    for i in (0..dim).rev() {
        let mut acc = fwd[i];
        for k in (i + 1)..dim {
            acc -= lower[k * dim + i] * sol[k];
        }
        let diag = lower[i * dim + i];
        if !diag.is_finite() || diag <= 1e-15 {
            return None;
        }
        sol[i] = acc / diag;
    }
    if sol.iter().all(|v| v.is_finite()) {
        Some(sol)
    } else {
        None
    }
}

/// Evaluates `s^T A s - 2 b^T s` (equal to `||(q(s) - w) L||_2^2 - ||w L||_2^2`).
#[inline]
fn quad_obj_f64(a_mat: &[f64], rhs: &[f64], scales: &[f64], dim: usize) -> f64 {
    let mut val = 0.0_f64;
    for i in 0..dim {
        let si = scales[i];
        let mut row_dot = 0.0_f64;
        for j in 0..dim {
            row_dot += a_mat[i * dim + j] * scales[j];
        }
        val += si * row_dot - 2.0 * rhs[i] * si;
    }
    val
}

/// Row-major matmul `C[rows, cols] = lhs[rows, inner] @ rhs[inner, cols]` (`f32`), GPU-offloaded
/// via `cublasSgemm_v2` when available and large, else parallel across rows on CPU.
fn matmul_f32_auto(lhs: &[f32], rhs: &[f32], rows: usize, inner: usize, cols: usize) -> Vec<f32> {
    if rows * inner >= 65_536
        && cols >= 256
        && cublas_linalg_available()
        && let Ok(out) = gpu_matmul_f32(lhs, rhs, rows, inner, cols)
    {
        return out;
    }
    let mut out = vec![0.0_f32; rows * cols];
    if rows == 0 || inner == 0 || cols == 0 {
        return out;
    }
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(rows);
    let rows_per_t = rows.div_ceil(n_threads);
    std::thread::scope(|scope| {
        let mut rem = out.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < rows {
            let take = rows_per_t.min(rows - r0);
            let (part, next) = rem.split_at_mut(take * cols);
            rem = next;
            let start = r0;
            r0 += take;
            scope.spawn(move || {
                for lr in 0..take {
                    let a_row = &lhs[(start + lr) * inner..(start + lr + 1) * inner];
                    let c_row = &mut part[lr * cols..(lr + 1) * cols];
                    for p in 0..inner {
                        let av = a_row[p];
                        let b_row = &rhs[p * cols..(p + 1) * cols];
                        for col in 0..cols {
                            c_row[col] = av.mul_add(b_row[col], c_row[col]);
                        }
                    }
                }
            });
        }
    });
    out
}

/// Applies **Joint Cross-Chunk H-Optimal Scale Refit** (`0.00 bpw`) in-place on `scales_bytes`
/// (`[n_rows, n_chunks]` little-endian `f16` bytes) for rows whose rotated FP32 targets are
/// `w_rot` (`[n_rows, dim]`) and packed codes are `codes` (`[n_rows, n_chunks * chunk_bytes]`).
///
/// Works for ALL AbsVQ (`4d256`, `4096`, `8d256`, `8d16`) and QTIP V=2 (`K=3..=7`) formats,
/// runs batched GEMM via `cublasSgemm` on GPU (or parallel CPU), and strictly guarantees
/// monotonic non-increasing H-weighted MSE per row after `f16` rounding!
#[expect(
    clippy::too_many_lines,
    reason = "batched H_w & H_u GEMM construction + parallel per-row C x C SPD Cholesky scale refit"
)]
pub fn refit_joint_scales_rot_rows_full_h(
    fmt: MoeMatrixFormat,
    w_rot: &[f32],
    codes: &[u8],
    scales_bytes: &mut [u8],
    n_rows: usize,
    dim: usize,
    h_rot: &[f32],
) -> Result<()> {
    const BATCH_ROWS: usize = 512;
    let Some(chunk_bytes) = fmt.rotated_chunk_bytes() else {
        bail!("refit_joint_scales_rot_rows_full_h does not handle {fmt:?}");
    };
    ensure!(dim.is_multiple_of(256));
    let n_chunks = dim / 256;
    if n_rows == 0 || n_chunks <= 1 {
        return Ok(());
    }
    let row_code_bytes = n_chunks * chunk_bytes;
    ensure!(w_rot.len() == n_rows * dim);
    ensure!(codes.len() == n_rows * row_code_bytes);
    ensure!(scales_bytes.len() == n_rows * n_chunks * 2);
    ensure!(h_rot.len() == dim * dim);

    // Pre-extract `H_rot[b*256..(b+1)*256, 0..(b+1)*256]` slices (`[256, (b+1)*256]`) so each
    // chunk's batched GEMM only computes the upper-triangle columns `a <= b`.
    let h_blocks: Vec<Vec<f32>> = (0..n_chunks)
        .map(|b| {
            let cols = (b + 1) * 256;
            let mut blk = vec![0.0_f32; 256 * cols];
            let r_base = b * 256;
            for r in 0..256 {
                blk[r * cols..(r + 1) * cols]
                    .copy_from_slice(&h_rot[(r_base + r) * dim..(r_base + r) * dim + cols]);
            }
            blk
        })
        .collect();

    // Process in row batches (B = 512 rows => ~10 MB per buffer) to bound peak memory and saturate cuBLAS.
    let n_threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);

    for r0 in (0..n_rows).step_by(BATCH_ROWS) {
        let r1 = (r0 + BATCH_ROWS).min(n_rows);
        let br = r1 - r0;

        // 1. Decode unit-scale rotated chunks `u_all[br, dim]` in parallel across rows.
        let mut u_all = vec![0.0_f32; br * dim];
        {
            let t_use = n_threads.min(br);
            let rows_per_t = br.div_ceil(t_use);
            let codes_batch = &codes[r0 * row_code_bytes..r1 * row_code_bytes];
            std::thread::scope(|scope| {
                let mut rem = u_all.as_mut_slice();
                let mut lr0 = 0usize;
                while lr0 < br {
                    let take = rows_per_t.min(br - lr0);
                    let (part, next) = rem.split_at_mut(take * dim);
                    rem = next;
                    let start = lr0;
                    lr0 += take;
                    scope.spawn(move || {
                        let mut buf = [0.0_f32; 256];
                        for lr in 0..take {
                            let row_codes = &codes_batch
                                [(start + lr) * row_code_bytes..(start + lr + 1) * row_code_bytes];
                            for ch in 0..n_chunks {
                                let _ = decode_chunk_unit_rot(
                                    fmt,
                                    &row_codes[ch * chunk_bytes..(ch + 1) * chunk_bytes],
                                    &mut buf,
                                );
                                part[lr * dim + ch * 256..lr * dim + (ch + 1) * 256]
                                    .copy_from_slice(&buf);
                            }
                        }
                    });
                }
            });
        }

        // 2. Batched GEMM `hw[br, dim] = w_rot[r0..r1] @ h_rot[dim, dim]`.
        let hw = matmul_f32_auto(&w_rot[r0 * dim..r1 * dim], h_rot, br, dim, dim);

        // 3. Assemble per-row `A[br, C*C]` and `b[br, C]` via `H_u_b = U_b @ H_blocks[b]`.
        let mut a_mats = vec![0.0_f64; br * n_chunks * n_chunks];
        let mut b_vecs = vec![0.0_f64; br * n_chunks];

        // Fill `b_vecs`: `b[r, a] = dot(u[r, a], hw[r, a])`.
        for lr in 0..br {
            let u_r = &u_all[lr * dim..(lr + 1) * dim];
            let hw_r = &hw[lr * dim..(lr + 1) * dim];
            for a in 0..n_chunks {
                let off = a * 256;
                let mut dot = 0.0_f64;
                for i in 0..256 {
                    dot += f64::from(u_r[off + i]) * f64::from(hw_r[off + i]);
                }
                b_vecs[lr * n_chunks + a] = dot;
            }
        }

        // Fill symmetric `A`: for each chunk `b`, compute `hu_b[br, (b+1)*256] = u_b[br, 256] @ H_blocks[b]`
        // and dot with `u_a` for all `a <= b`.
        let mut u_chunk = vec![0.0_f32; br * 256];
        for b in 0..n_chunks {
            let b_off = b * 256;
            for lr in 0..br {
                u_chunk[lr * 256..(lr + 1) * 256]
                    .copy_from_slice(&u_all[lr * dim + b_off..lr * dim + b_off + 256]);
            }
            let cols = (b + 1) * 256;
            let hu_b = matmul_f32_auto(&u_chunk, &h_blocks[b], br, 256, cols);
            for lr in 0..br {
                let u_r = &u_all[lr * dim..(lr + 1) * dim];
                let hu_r = &hu_b[lr * cols..(lr + 1) * cols];
                let a_base = lr * n_chunks * n_chunks;
                for a in 0..=b {
                    let a_off = a * 256;
                    let mut dot = 0.0_f64;
                    for i in 0..256 {
                        dot += f64::from(u_r[a_off + i]) * f64::from(hu_r[a_off + i]);
                    }
                    a_mats[a_base + a * n_chunks + b] = dot;
                    a_mats[a_base + b * n_chunks + a] = dot;
                }
            }
        }

        // 4. Solve `C x C` SPD system per row in parallel with monotonic `f16` acceptance check!
        let scales_batch = &mut scales_bytes[r0 * n_chunks * 2..r1 * n_chunks * 2];
        let t_use = n_threads.min(br);
        let rows_per_t = br.div_ceil(t_use);
        let a_ref = &a_mats;
        let b_ref = &b_vecs;
        std::thread::scope(|scope| {
            let mut rem = scales_batch;
            let mut lr0 = 0usize;
            while lr0 < br {
                let take = rows_per_t.min(br - lr0);
                let (part, next) = rem.split_at_mut(take * n_chunks * 2);
                rem = next;
                let start = lr0;
                lr0 += take;
                scope.spawn(move || {
                    let mut s_old = vec![0.0_f64; n_chunks];
                    let mut s_new_f16 = vec![f16::ZERO; n_chunks];
                    let mut s_new_f64 = vec![0.0_f64; n_chunks];
                    for lr in 0..take {
                        let row_idx = start + lr;
                        let a_mat = &a_ref
                            [row_idx * n_chunks * n_chunks..(row_idx + 1) * n_chunks * n_chunks];
                        let b_vec = &b_ref[row_idx * n_chunks..(row_idx + 1) * n_chunks];
                        let row_s = &mut part[lr * n_chunks * 2..(lr + 1) * n_chunks * 2];
                        for c in 0..n_chunks {
                            let bits = u16::from_le_bytes([row_s[c * 2], row_s[c * 2 + 1]]);
                            s_old[c] = f64::from(f16::from_bits(bits).to_f32());
                        }
                        if let Some(s_sol) = solve_tiny_spd_f64(a_mat, b_vec, n_chunks) {
                            for c in 0..n_chunks {
                                let h_val = f16::from_f32(s_sol[c] as f32);
                                s_new_f16[c] = h_val;
                                s_new_f64[c] = f64::from(h_val.to_f32());
                            }
                            let err_old = quad_obj_f64(a_mat, b_vec, &s_old, n_chunks);
                            let err_new = quad_obj_f64(a_mat, b_vec, &s_new_f64, n_chunks);
                            if err_new.is_finite() && err_new < err_old {
                                for c in 0..n_chunks {
                                    let le = s_new_f16[c].to_le_bytes();
                                    row_s[c * 2] = le[0];
                                    row_s[c * 2 + 1] = le[1];
                                }
                            }
                        }
                    }
                });
            }
        });
    }

    Ok(())
}

/// Applies **MSE-Shrinkage Output-Gain Correction** (`0.00 bpw`) in-place on `scales_bytes`
/// (`[n_rows, n_chunks]` little-endian `f16` bytes) for ONE expert matrix (`n_rows x dim`) whose
/// rotated FP32 targets are `w_rot`.
///
/// Returns the applied clamped gain factor `g in [0.95, 1.15]` (or `1.0` when `mode == Off` or
/// denominator is degenerate).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "computes DataFree or Hessian-weighted per-expert output gain for Full-Dim or Block-256 factors and folds directly into f16 scales"
)]
pub fn apply_output_gain_to_rot_matrix(
    mode: OutputGainMode,
    fmt: MoeMatrixFormat,
    w_rot: &[f32],
    codes: &[u8],
    scales_bytes: &mut [u8],
    n_rows: usize,
    dim: usize,
    full_h_rot: Option<&[f32]>,
    block_w2: Option<&Block256LdlqFactors>,
) -> Result<f64> {
    if mode == OutputGainMode::Off || n_rows == 0 || dim == 0 {
        return Ok(1.0);
    }
    let Some(chunk_bytes) = fmt.rotated_chunk_bytes() else {
        bail!("apply_output_gain_to_rot_matrix does not handle {fmt:?}");
    };
    ensure!(dim.is_multiple_of(256));
    let n_chunks = dim / 256;
    let row_code_bytes = n_chunks * chunk_bytes;
    ensure!(w_rot.len() == n_rows * dim);
    ensure!(codes.len() == n_rows * row_code_bytes);
    ensure!(scales_bytes.len() == n_rows * n_chunks * 2);

    // Decode current quantized matrix `q_rot[n_rows, dim]` in rotated space (parallel).
    let mut q_rot = vec![0.0_f32; n_rows * dim];
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows);
    let rows_per_t = n_rows.div_ceil(n_threads);
    let scales_ro: &[u8] = scales_bytes;
    std::thread::scope(|scope| {
        let mut rem = q_rot.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = rows_per_t.min(n_rows - r0);
            let (part, next) = rem.split_at_mut(take * dim);
            rem = next;
            let start = r0;
            r0 += take;
            scope.spawn(move || {
                let mut buf = [0.0_f32; 256];
                for lr in 0..take {
                    let gr = start + lr;
                    let row_c = &codes[gr * row_code_bytes..(gr + 1) * row_code_bytes];
                    let row_s = &scales_ro[gr * n_chunks * 2..(gr + 1) * n_chunks * 2];
                    for ch in 0..n_chunks {
                        let _ = decode_chunk_unit_rot(
                            fmt,
                            &row_c[ch * chunk_bytes..(ch + 1) * chunk_bytes],
                            &mut buf,
                        );
                        let sc = f16::from_le_bytes([row_s[ch * 2], row_s[ch * 2 + 1]]).to_f32();
                        let dst = &mut part[lr * dim + ch * 256..lr * dim + (ch + 1) * 256];
                        for i in 0..256 {
                            dst[i] = buf[i] * sc;
                        }
                    }
                }
            });
        }
    });

    let (num, den) = match mode {
        OutputGainMode::Off => return Ok(1.0),
        OutputGainMode::DataFree | OutputGainMode::DataFreeVar => {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for (&w, &q) in w_rot.iter().zip(&q_rot) {
                let wf = f64::from(w);
                num += wf * wf;
                den += f64::from(q) * wf;
            }
            (num, den)
        }
        OutputGainMode::Hessian | OutputGainMode::HessianVar => {
            if let Some(h_rot) = full_h_rot {
                // `tr(W H W^T) = sum(W * (W H))`, `tr(Q H W^T) = sum(Q * (W H))`
                let hw = matmul_f32_auto(w_rot, h_rot, n_rows, dim, dim);
                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                for ((&w, &q), &hw_v) in w_rot.iter().zip(&q_rot).zip(&hw) {
                    let hwf = f64::from(hw_v);
                    num += f64::from(w) * hwf;
                    den += f64::from(q) * hwf;
                }
                (num, den)
            } else if let Some(b256) = block_w2 {
                // `tr(W H W^T) = sum_r sum_ch ||w_{r,ch} @ L_{ch}||_2^2`,
                // `tr(Q H W^T) = sum_r sum_ch (q_{r,ch} @ L_{ch}) · (w_{r,ch} @ L_{ch})`.
                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                let mut wl = [0.0_f32; 256];
                let mut ql = [0.0_f32; 256];
                for r in 0..n_rows {
                    for ch in 0..n_chunks {
                        let off = r * dim + ch * 256;
                        let w_ch = &w_rot[off..off + 256];
                        let q_ch = &q_rot[off..off + 256];
                        let l_256 = &b256.l_diag_blocks()[ch];
                        wl.fill(0.0);
                        ql.fill(0.0);
                        for row_l in 0..256 {
                            let wr = w_ch[row_l];
                            let qr = q_ch[row_l];
                            let l_row = &l_256[row_l * 256..=row_l * 256 + row_l];
                            for c in 0..=row_l {
                                let lv = l_row[c];
                                wl[c] = wr.mul_add(lv, wl[c]);
                                ql[c] = qr.mul_add(lv, ql[c]);
                            }
                        }
                        for c in 0..256 {
                            let wv = f64::from(wl[c]);
                            num += wv * wv;
                            den += f64::from(ql[c]) * wv;
                        }
                    }
                }
                (num, den)
            } else {
                // Graceful fallback to DataFree when no Hessian is available.
                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                for (&w, &q) in w_rot.iter().zip(&q_rot) {
                    let wf = f64::from(w);
                    num += wf * wf;
                    den += f64::from(q) * wf;
                }
                (num, den)
            }
        }
    };

    if !num.is_finite() || !den.is_finite() || num <= 1e-24 || den <= 1e-12 * num {
        return Ok(1.0);
    }
    let raw_g = if mode.is_variance_preserving() {
        (num / den).sqrt()
    } else {
        num / den
    };
    let g = raw_g.clamp(OUTPUT_GAIN_MIN, OUTPUT_GAIN_MAX);
    let g_f32 = g as f32;
    for chunk in scales_bytes.as_chunks_mut::<2>().0 {
        let sc = f16::from_le_bytes(*chunk).to_f32();
        *chunk = f16::from_f32(sc * g_f32).to_le_bytes();
    }
    Ok(g)
}

/// Runs enabled post-processing passes (**Joint Cross-Chunk Scale Refit** and/or **MSE-Shrinkage
/// Output-Gain Correction**) on a quantized NVFP4 expert slab (`codes`, `scales_bytes`), folded
/// directly into the `f16` scales (`0.00 bpw`, `0` decode overhead).
///
/// No-op with zero overhead when `!ldlq_cfg.joint_scale_refit && ldlq_cfg.output_gain == Off`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "reconstructs rotated targets per expert batch (including comp_rot) and applies Joint Scale Refit + Output-Gain Correction"
)]
pub fn postprocess_nvfp4_quantized_slab(
    fmt: MoeMatrixFormat,
    nvfp4_q: &[u8],
    nvfp4_s: &[u8],
    gs2: &[f32],
    n_experts: usize,
    out_dim: usize,
    in_dim: usize,
    group_shift: u32,
    codes: &[u8],
    scales_bytes: &mut [u8],
    active_list: Option<&[usize]>,
    ldlq_ctx: Option<(LdlqExpertProj, &LayerLdlqFactors)>,
    ldlq_cfg: &Dsv41LdlqConfig,
) -> Result<()> {
    let want_refit = ldlq_cfg.joint_scale_refit
        && matches!(ldlq_ctx, Some((LdlqExpertProj::W1 | LdlqExpertProj::W3, _)));
    let want_gain = ldlq_cfg.output_gain != OutputGainMode::Off;
    if !want_refit && !want_gain {
        return Ok(());
    }
    if fmt.rotated_chunk_bytes().is_none() || group_shift != 8 {
        return Ok(());
    }
    let ce = active_list.map_or(n_experts, <[usize]>::len);
    if ce == 0 || out_dim == 0 {
        return Ok(());
    }
    let n_chunks = in_dim / 256;
    let chunk_bytes = fmt.rotated_chunk_bytes().expect("checked above");
    let exp_code_bytes = out_dim * n_chunks * chunk_bytes;
    let exp_scale_bytes = out_dim * n_chunks * 2;
    let q_row_stride = in_dim / 2;
    let s_row_stride = in_dim / 16;

    // Precompute full `H_rot = L L^T` ONCE for the entire slab if needed for W1/W3.
    let full_h_rot = if let Some((LdlqExpertProj::W1 | LdlqExpertProj::W3, lf)) = ldlq_ctx {
        if want_refit || ldlq_cfg.output_gain.uses_hessian() {
            Some(reconstruct_full_h_rot_f32(&lf.w13))
        } else {
            None
        }
    } else {
        None
    };
    let comp_rot = match ldlq_ctx {
        Some((LdlqExpertProj::W1 | LdlqExpertProj::W3, lf)) => lf.w13.comp_rot(),
        _ => None,
    };

    let n_threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);

    // Process one expert at a time (keeps peak host RAM ~45 MiB for 2304x5120!).
    let mut w_rot = vec![0.0_f32; out_dim * in_dim];
    for comp_e in 0..ce {
        let src_e = active_list.map_or(comp_e, |al| al[comp_e]);

        // Dequantize NVFP4 + H_256 FWHT for expert `src_e` in parallel across rows.
        let t_use = n_threads.min(out_dim);
        let rows_per_t = out_dim.div_ceil(t_use);
        std::thread::scope(|scope| {
            let mut rem = w_rot.as_mut_slice();
            let mut r0 = 0usize;
            while r0 < out_dim {
                let take = rows_per_t.min(out_dim - r0);
                let (part, next) = rem.split_at_mut(take * in_dim);
                rem = next;
                let start = r0;
                r0 += take;
                scope.spawn(move || {
                    let mut frow = vec![0.0_f32; in_dim];
                    let mut blk = [0.0_f32; 256];
                    for lr in 0..take {
                        let src_gr = src_e * out_dim + start + lr;
                        dequant_nvfp4_row(
                            &nvfp4_q[src_gr * q_row_stride..(src_gr + 1) * q_row_stride],
                            &nvfp4_s[src_gr * s_row_stride..(src_gr + 1) * s_row_stride],
                            gs2[src_e],
                            &mut frow,
                        );
                        let dst = &mut part[lr * in_dim..(lr + 1) * in_dim];
                        for ch in 0..n_chunks {
                            blk.copy_from_slice(&frow[ch * 256..(ch + 1) * 256]);
                            fwht_256_inplace(&mut blk);
                            dst[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
                        }
                    }
                });
            }
        });

        if let Some(t_rot) = comp_rot {
            if in_dim >= 512 && cublas_linalg_available() {
                if let Ok(comp) = gpu_matmul_f32(&w_rot, t_rot, out_dim, in_dim, in_dim) {
                    w_rot.copy_from_slice(&comp);
                } else {
                    apply_comp_rot_cpu(&mut w_rot, t_rot, in_dim);
                }
            } else {
                apply_comp_rot_cpu(&mut w_rot, t_rot, in_dim);
            }
        }

        let exp_codes = &codes[comp_e * exp_code_bytes..(comp_e + 1) * exp_code_bytes];
        let exp_scales =
            &mut scales_bytes[comp_e * exp_scale_bytes..(comp_e + 1) * exp_scale_bytes];

        if want_refit && let Some(ref h_rot) = full_h_rot {
            refit_joint_scales_rot_rows_full_h(
                fmt, &w_rot, exp_codes, exp_scales, out_dim, in_dim, h_rot,
            )?;
        }

        if want_gain {
            let block_w2 = match ldlq_ctx {
                Some((LdlqExpertProj::W2, lf)) => Some(lf.w2_factors_for_expert(src_e)),
                _ => None,
            };
            let _ = apply_output_gain_to_rot_matrix(
                ldlq_cfg.output_gain,
                fmt,
                &w_rot,
                exp_codes,
                exp_scales,
                out_dim,
                in_dim,
                full_h_rot.as_deref(),
                block_w2,
            )?;
        }
    }

    Ok(())
}

/// Runs enabled post-processing passes on a quantized slab originally encoded from FP32 rows
/// (`weights` = `[ce * out_dim, in_dim]`), supporting non-NVFP4 source slabs (`Bf16`, `Mxfp4`, etc.).
#[expect(
    clippy::too_many_arguments,
    reason = "applies Joint Scale Refit and Output-Gain Correction to FP32-sourced expert weights"
)]
pub fn postprocess_f32_quantized_slab(
    fmt: MoeMatrixFormat,
    weights: &[f32],
    ce: usize,
    out_dim: usize,
    in_dim: usize,
    group_shift: u32,
    codes: &[u8],
    scales_bytes: &mut [u8],
    active_list: Option<&[usize]>,
    ldlq_ctx: Option<(LdlqExpertProj, &LayerLdlqFactors)>,
    ldlq_cfg: &Dsv41LdlqConfig,
) -> Result<()> {
    let want_refit = ldlq_cfg.joint_scale_refit
        && matches!(ldlq_ctx, Some((LdlqExpertProj::W1 | LdlqExpertProj::W3, _)));
    let want_gain = ldlq_cfg.output_gain != OutputGainMode::Off;
    if (!want_refit && !want_gain) || fmt.rotated_chunk_bytes().is_none() || group_shift != 8 {
        return Ok(());
    }
    if ce == 0 || out_dim == 0 {
        return Ok(());
    }
    let n_chunks = in_dim / 256;
    let chunk_bytes = fmt.rotated_chunk_bytes().expect("checked above");
    let exp_code_bytes = out_dim * n_chunks * chunk_bytes;
    let exp_scale_bytes = out_dim * n_chunks * 2;
    let full_h_rot = if let Some((LdlqExpertProj::W1 | LdlqExpertProj::W3, lf)) = ldlq_ctx {
        if want_refit || ldlq_cfg.output_gain.uses_hessian() {
            Some(reconstruct_full_h_rot_f32(&lf.w13))
        } else {
            None
        }
    } else {
        None
    };
    let comp_rot = match ldlq_ctx {
        Some((LdlqExpertProj::W1 | LdlqExpertProj::W3, lf)) => lf.w13.comp_rot(),
        _ => None,
    };

    let mut w_rot = vec![0.0_f32; out_dim * in_dim];
    let mut blk = [0.0_f32; 256];
    for comp_e in 0..ce {
        let src_e = active_list.map_or(comp_e, |al| al[comp_e]);
        for r in 0..out_dim {
            let src =
                &weights[(comp_e * out_dim + r) * in_dim..(comp_e * out_dim + r + 1) * in_dim];
            let dst = &mut w_rot[r * in_dim..(r + 1) * in_dim];
            for ch in 0..n_chunks {
                blk.copy_from_slice(&src[ch * 256..(ch + 1) * 256]);
                fwht_256_inplace(&mut blk);
                dst[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
            }
        }
        if let Some(t_rot) = comp_rot {
            apply_comp_rot_cpu(&mut w_rot, t_rot, in_dim);
        }
        let exp_codes = &codes[comp_e * exp_code_bytes..(comp_e + 1) * exp_code_bytes];
        let exp_scales =
            &mut scales_bytes[comp_e * exp_scale_bytes..(comp_e + 1) * exp_scale_bytes];
        if want_refit && let Some(ref h_rot) = full_h_rot {
            refit_joint_scales_rot_rows_full_h(
                fmt, &w_rot, exp_codes, exp_scales, out_dim, in_dim, h_rot,
            )?;
        }
        if want_gain {
            let block_w2 = match ldlq_ctx {
                Some((LdlqExpertProj::W2, lf)) => Some(lf.w2_factors_for_expert(src_e)),
                _ => None,
            };
            let _ = apply_output_gain_to_rot_matrix(
                ldlq_cfg.output_gain,
                fmt,
                &w_rot,
                exp_codes,
                exp_scales,
                out_dim,
                in_dim,
                full_h_rot.as_deref(),
                block_w2,
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsv41_ldlq::{DEFAULT_LDLQ_DAMP, FullDimLdlqFactors, quantize_f32_rows_full_ldlq};
    use siphon_runtime::{
        absvq::{
            dequant_row_absvq4d256, dequant_row_absvq8d16, dequant_row_absvq256,
            dequant_row_absvq4096,
        },
        qtip::dequant_qtip_v2_row,
    };

    fn rand_normal(state: &mut u64) -> f32 {
        let mut next_u = || {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((*state >> 40) as f32 + 0.5) / ((1u32 << 24) as f32)
        };
        let u1 = next_u().max(1e-7);
        let u2 = next_u();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    fn make_correlated_h(dim: usize, seed: u64) -> Vec<f64> {
        let mut rng = seed;
        let n_tok = 96usize;
        let mut x = vec![0.0_f32; n_tok * dim];
        for t in 0..n_tok {
            let common = rand_normal(&mut rng) * 2.5;
            let low_freq = rand_normal(&mut rng) * 1.8;
            for c in 0..dim {
                let phase = ((c as f32) * 0.015).cos();
                x[t * dim + c] = common * 0.65 + low_freq * phase + 0.25 * rand_normal(&mut rng);
            }
        }
        crate::dsv41_ldlq::collect_h_ffn_f64(&x, n_tok, dim)
    }

    fn eval_h_sqnr_db(
        fmt: MoeMatrixFormat,
        w_rot: &[f32],
        codes: &[u8],
        scales_bytes: &[u8],
        n_rows: usize,
        dim: usize,
        h_rot: &[f32],
    ) -> f64 {
        let n_chunks = dim / 256;
        let chunk_bytes = fmt.rotated_chunk_bytes().unwrap();
        let row_code_bytes = n_chunks * chunk_bytes;
        let mut q_rot = vec![0.0_f32; n_rows * dim];
        let mut buf = [0.0_f32; 256];
        for r in 0..n_rows {
            for ch in 0..n_chunks {
                decode_chunk_unit_rot(
                    fmt,
                    &codes[r * row_code_bytes + ch * chunk_bytes
                        ..r * row_code_bytes + (ch + 1) * chunk_bytes],
                    &mut buf,
                )
                .unwrap();
                let s_off = (r * n_chunks + ch) * 2;
                let sc =
                    f16::from_le_bytes([scales_bytes[s_off], scales_bytes[s_off + 1]]).to_f32();
                for i in 0..256 {
                    q_rot[r * dim + ch * 256 + i] = buf[i] * sc;
                }
            }
        }
        let mut err = vec![0.0_f32; n_rows * dim];
        for i in 0..n_rows * dim {
            err[i] = q_rot[i] - w_rot[i];
        }
        let hw = matmul_f32_auto(w_rot, h_rot, n_rows, dim, dim);
        let he = matmul_f32_auto(&err, h_rot, n_rows, dim, dim);
        let sig: f64 = w_rot
            .iter()
            .zip(&hw)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let noise: f64 = err
            .iter()
            .zip(&he)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        10.0 * (sig / noise.max(1e-30)).log10()
    }

    #[test]
    fn decode_chunk_unit_rot_matches_canonical_dequant_all_formats() {
        let mut rng = 0x51a0_7001_u64;
        let dim = 512usize;
        let w: Vec<f32> = (0..dim).map(|_| rand_normal(&mut rng) * 0.05).collect();
        let factors = FullDimLdlqFactors::identity(dim, DEFAULT_LDLQ_DAMP);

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
            let (codes, scales_bytes) =
                quantize_f32_rows_full_ldlq(fmt, &w, 1, dim, 8, &factors).unwrap();
            let scales: Vec<f16> = scales_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16::from_le_bytes(*b))
                .collect();
            let canonical = match fmt {
                MoeMatrixFormat::AbsVq4d256 => {
                    dequant_row_absvq4d256(&codes, &scales, ABSVQ_4D256_CB, 8)
                }
                MoeMatrixFormat::AbsVq4096 => {
                    dequant_row_absvq4096(&codes, &scales, ABSVQ_4096_CB, 8)
                }
                MoeMatrixFormat::AbsVq8d256 => {
                    let u16s: Vec<u16> = codes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| u16::from_le_bytes(*b))
                        .collect();
                    dequant_row_absvq256(&u16s, &scales, ABSVQ_8D256_CB, 8)
                }
                MoeMatrixFormat::AbsVq8d16 => {
                    dequant_row_absvq8d16(&codes, &scales, ABSVQ_8D16_CB, 8)
                }
                MoeMatrixFormat::QtipV2K3 => dequant_qtip_v2_row(&codes, &scales, 3, 8),
                MoeMatrixFormat::QtipV2K4 => dequant_qtip_v2_row(&codes, &scales, 4, 8),
                MoeMatrixFormat::QtipV2K5 => dequant_qtip_v2_row(&codes, &scales, 5, 8),
                MoeMatrixFormat::QtipV2K6 => dequant_qtip_v2_row(&codes, &scales, 6, 8),
                MoeMatrixFormat::QtipV2K7 => dequant_qtip_v2_row(&codes, &scales, 7, 8),
                MoeMatrixFormat::T16K2 => {
                    siphon_runtime::t16::dequant_t16_row(&codes, &scales, 2, 8)
                }
                MoeMatrixFormat::T16K3 => {
                    siphon_runtime::t16::dequant_t16_row(&codes, &scales, 3, 8)
                }
                MoeMatrixFormat::T16K4 => {
                    siphon_runtime::t16::dequant_t16_row(&codes, &scales, 4, 8)
                }
                MoeMatrixFormat::T16K5 => {
                    siphon_runtime::t16::dequant_t16_row(&codes, &scales, 5, 8)
                }
                MoeMatrixFormat::T16K6 => {
                    siphon_runtime::t16::dequant_t16_row(&codes, &scales, 6, 8)
                }
                MoeMatrixFormat::T16K7 => {
                    siphon_runtime::t16::dequant_t16_row(&codes, &scales, 7, 8)
                }
                MoeMatrixFormat::T16K8 => {
                    siphon_runtime::t16::dequant_t16_row(&codes, &scales, 8, 8)
                }
                _ => unreachable!(),
            };

            let ch_b = fmt.rotated_chunk_bytes().unwrap();
            let mut recon = vec![0.0_f32; dim];
            for ch in 0..(dim / 256) {
                let mut buf = [0.0_f32; 256];
                decode_chunk_unit_rot(fmt, &codes[ch * ch_b..(ch + 1) * ch_b], &mut buf).unwrap();
                let sc = scales[ch].to_f32();
                for v in &mut buf {
                    *v *= sc;
                }
                fwht_256_inplace(&mut buf);
                recon[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
            }
            let max_diff = canonical
                .iter()
                .zip(&recon)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-6,
                "{fmt:?} decode_chunk_unit_rot mismatch max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn joint_cross_chunk_scale_refit_improves_h_sqnr_on_correlated_h() {
        let mut rng = 0x51a0_7002_u64;
        let dim = 1024usize;
        let n_rows = 24usize;
        let h_orig = make_correlated_h(dim, 0x51a0_7003);
        let factors = FullDimLdlqFactors::from_hessian_f64(&h_orig, dim, 0.05);
        let h_rot = reconstruct_full_h_rot_f32(&factors);

        let w: Vec<f32> = (0..n_rows * dim)
            .map(|_| rand_normal(&mut rng) * 0.05)
            .collect();
        let mut w_rot = vec![0.0_f32; n_rows * dim];
        for r in 0..n_rows {
            for ch in 0..(dim / 256) {
                let mut blk = [0.0_f32; 256];
                blk.copy_from_slice(&w[r * dim + ch * 256..r * dim + (ch + 1) * 256]);
                fwht_256_inplace(&mut blk);
                w_rot[r * dim + ch * 256..r * dim + (ch + 1) * 256].copy_from_slice(&blk);
            }
        }

        for fmt in [
            MoeMatrixFormat::AbsVq4096,
            MoeMatrixFormat::AbsVq8d256,
            MoeMatrixFormat::QtipV2K4,
            MoeMatrixFormat::T16K4,
        ] {
            let (codes, mut scales) =
                quantize_f32_rows_full_ldlq(fmt, &w, n_rows, dim, 8, &factors).unwrap();
            let sqnr_before = eval_h_sqnr_db(fmt, &w_rot, &codes, &scales, n_rows, dim, &h_rot);
            refit_joint_scales_rot_rows_full_h(
                fmt,
                &w_rot,
                &codes,
                &mut scales,
                n_rows,
                dim,
                &h_rot,
            )
            .unwrap();
            let sqnr_after = eval_h_sqnr_db(fmt, &w_rot, &codes, &scales, n_rows, dim, &h_rot);
            eprintln!(
                "[joint-refit] {fmt:?}: H-SQNR {sqnr_before:.3} dB -> {sqnr_after:.3} dB ({:+.3} dB)",
                sqnr_after - sqnr_before
            );
            assert!(
                sqnr_after > sqnr_before + 0.01,
                "{fmt:?} joint scale refit should strictly improve correlated H-SQNR ({sqnr_before:.3} -> {sqnr_after:.3})"
            );
        }
    }

    #[test]
    fn output_gain_correction_restores_signal_energy_data_free_and_hessian() {
        let mut rng = 0x51a0_7004_u64;
        let dim = 512usize;
        let n_rows = 32usize;
        let h_orig = make_correlated_h(dim, 0x51a0_7005);
        let factors = FullDimLdlqFactors::from_hessian_f64(&h_orig, dim, 0.20);
        let h_rot = reconstruct_full_h_rot_f32(&factors);

        let w: Vec<f32> = (0..n_rows * dim)
            .map(|_| rand_normal(&mut rng) * 0.04)
            .collect();
        let mut w_rot = vec![0.0_f32; n_rows * dim];
        for r in 0..n_rows {
            for ch in 0..(dim / 256) {
                let mut blk = [0.0_f32; 256];
                blk.copy_from_slice(&w[r * dim + ch * 256..r * dim + (ch + 1) * 256]);
                fwht_256_inplace(&mut blk);
                w_rot[r * dim + ch * 256..r * dim + (ch + 1) * 256].copy_from_slice(&blk);
            }
        }

        // Low-bit format (`AbsVq8d16`, ~1.56 bpw) exhibits clear MSE shrinkage (~5-10%) -> g > 1.01
        let fmt = MoeMatrixFormat::AbsVq8d16;
        let (codes, scales_base) =
            quantize_f32_rows_full_ldlq(fmt, &w, n_rows, dim, 8, &factors).unwrap();

        let mut scales_df = scales_base.clone();
        let g_df = apply_output_gain_to_rot_matrix(
            OutputGainMode::DataFree,
            fmt,
            &w_rot,
            &codes,
            &mut scales_df,
            n_rows,
            dim,
            None,
            None,
        )
        .unwrap();
        assert!(
            g_df > 1.01 && g_df <= OUTPUT_GAIN_MAX,
            "expected DataFree gain > 1.01 on 1.56 bpw AbsVq8d16, got {g_df}"
        );

        let mut scales_h = scales_base;
        let g_h = apply_output_gain_to_rot_matrix(
            OutputGainMode::Hessian,
            fmt,
            &w_rot,
            &codes,
            &mut scales_h,
            n_rows,
            dim,
            Some(&h_rot),
            None,
        )
        .unwrap();
        assert!(
            g_h > 1.005 && g_h <= OUTPUT_GAIN_MAX,
            "expected Hessian gain > 1.005 on 1.56 bpw AbsVq8d16, got {g_h}"
        );
    }

    #[test]
    fn smooth_empirical_bayes_hw2_shrinkage_eliminates_hard_cliff() {
        use crate::dsv41_ldlq::{
            GpuMoeSwigluCapture, collect_w2_ldlq_factors_from_gpu_swiglu_with_config,
        };
        use siphon_runtime::dsv41::{Dsv41Config, Dsv41ScoringFunc};

        let mut cfg = Dsv41Config::synthetic_small();
        cfg.num_hidden_layers = 1;
        cfg.hidden_size = 256;
        cfg.moe_intermediate_size = 256;
        cfg.n_routed_experts = 4;
        cfg.num_experts_per_tok = 1;
        cfg.scoring_func = Dsv41ScoringFunc::SqrtSoftplus;

        // Expert 0 gets 0 tokens (reuses pooled), Expert 1 gets 3 tokens (below legacy cliff 8),
        // Expert 2 gets 7 tokens (just below cliff), Expert 3 gets 64 tokens (heavy, distinct scale).
        let mut topk_ids = Vec::new();
        let mut topk_weights = Vec::new();
        let mut expert_hidden = Vec::new();
        let mut rng = 0xEB_0001_u64;
        let mut push_tok = |eid: u32, amp: f32, rng: &mut u64| {
            topk_ids.push(eid);
            topk_weights.push(1.0_f32);
            for _ in 0..256 {
                expert_hidden.push(rand_normal(rng) * amp);
            }
        };
        for _ in 0..3 {
            push_tok(1, 0.25, &mut rng);
        }
        for _ in 0..7 {
            push_tok(2, 0.25, &mut rng);
        }
        for _ in 0..64 {
            push_tok(3, 3.0, &mut rng);
        }

        let capture = GpuMoeSwigluCapture {
            layer_id: 0,
            num_experts: 4,
            inter_dim: 256,
            seq_len: topk_ids.len(),
            x_ffn: vec![0.0_f32; topk_ids.len() * 256],
            topk_ids,
            topk_weights,
            expert_hidden,
        };

        let eb_cfg = Dsv41LdlqConfig::enabled(0.20, 128).with_hw2_shrinkage(16.0);
        let (pooled, experts, n_ded, n_pool) =
            collect_w2_ldlq_factors_from_gpu_swiglu_with_config(&cfg, &capture, &eb_cfg, None);
        // Expert 0 (0 tokens) shares pooled; Experts 1, 2, 3 (count > 0) all get smooth EB factors!
        assert!(experts[0].is_none());
        assert!(experts[1].is_some());
        assert!(experts[2].is_some());
        assert!(experts[3].is_some());
        assert_eq!(n_ded, 3);
        assert_eq!(n_pool, 1);

        // Verify smooth monotonic interpolation of diagonal scale (trace(L L^T)) from
        // pooled (count=0) -> count=3 -> count=7 (lower amp than pooled) while count=64 stays high.
        let diag_energy = |f: &Block256LdlqFactors| -> f64 {
            f.l_diag_blocks()[0]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum()
        };
        let e_pool = diag_energy(&pooled);
        let e_1 = diag_energy(experts[1].as_ref().unwrap());
        let e_2 = diag_energy(experts[2].as_ref().unwrap());
        let e_3 = diag_energy(experts[3].as_ref().unwrap());
        assert!(
            e_3 > e_pool && e_pool > e_1 && e_1 > e_2,
            "expected smooth monotonic shrinkage e_3 ({e_3:.2}) > e_pool ({e_pool:.2}) > e_1[n=3] ({e_1:.2}) > e_2[n=7] ({e_2:.2})"
        );

        // Legacy opt-out (`hw2_shrinkage = 0.0`) restores hard `< min_expert_tokens` (8) cliff.
        let legacy_cfg = Dsv41LdlqConfig::enabled(0.20, 128).with_hw2_shrinkage(0.0);
        let (_, leg_experts, leg_ded, leg_pool) =
            collect_w2_ldlq_factors_from_gpu_swiglu_with_config(&cfg, &capture, &legacy_cfg, None);
        assert!(leg_experts[0].is_none());
        assert!(leg_experts[1].is_none());
        assert!(leg_experts[2].is_none());
        assert!(leg_experts[3].is_some());
        assert_eq!(leg_ded, 1);
        assert_eq!(leg_pool, 3);
    }
}
