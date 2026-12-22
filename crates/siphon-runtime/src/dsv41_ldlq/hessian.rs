//! Double-precision FWHT-256, Hessian covariance/Cholesky builders, cross-layer compensation,
//! and LDLQ factor containers (`FullDimLdlqFactors`, `Block256LdlqFactors`, `LayerLdlqFactors`).

// ---------------------------------------------------------------------------
// Double-Precision FWHT-256 & Hessian / Cholesky Builders
// ---------------------------------------------------------------------------

/// In-place normalized 256-point Fast Walsh-Hadamard Transform in `f64`
/// (`H_256 = H_256^T = H_256^{-1}`).
#[inline]
pub(super) fn fwht_256_inplace_f64(vec: &mut [f64; 256]) {
    let mut stride = 1usize;
    while stride < 256 {
        let mut base = 0usize;
        while base < 256 {
            for idx in base..base + stride {
                let lo = vec[idx];
                let hi = vec[idx + stride];
                vec[idx] = lo + hi;
                vec[idx + stride] = lo - hi;
            }
            base += 2 * stride;
        }
        stride <<= 1;
    }
    for elem in vec.iter_mut() {
        *elem *= 0.0625;
    }
}

/// Computes the symmetric empirical Hessian `H = (X^T X) / seq_len` (`[dim, dim]` in `f64`),
/// offloading to GPU `cublasDgemm_v2` on CUDA hosts when `dim >= 512` and falling back to
/// cache-tiled parallel CPU outer products otherwise. Falls back to the identity matrix when `seq_len == 0`.
#[must_use]
pub fn collect_h_ffn_f64(x_ffn: &[f32], seq_len: usize, dim: usize) -> Vec<f64> {
    assert_eq!(x_ffn.len(), seq_len * dim);
    if seq_len > 0
        && dim >= 512
        && crate::dsv41_ldlq_linalg::cublas_linalg_available()
        && let Ok(h) = crate::dsv41_ldlq_linalg::gpu_collect_h_ffn_f64(x_ffn, seq_len, dim)
    {
        return h;
    }
    collect_h_ffn_f64_cpu(x_ffn, seq_len, dim)
}

/// Pure-CPU reference implementation of `H = (X^T X) / seq_len` (`[dim, dim]` in `f64`).
#[must_use]
pub(crate) fn collect_h_ffn_f64_cpu(x_ffn: &[f32], seq_len: usize, dim: usize) -> Vec<f64> {
    const TILE: usize = 64;
    assert_eq!(x_ffn.len(), seq_len * dim);
    let mut h = vec![0.0f64; dim * dim];
    if seq_len == 0 {
        for i in 0..dim {
            h[i * dim + i] = 1.0;
        }
        return h;
    }

    let n_tiles = dim.div_ceil(TILE);
    let mut tile_pairs: Vec<(usize, usize)> = Vec::with_capacity(n_tiles * (n_tiles + 1) / 2);
    for ti in 0..n_tiles {
        for tj in 0..=ti {
            tile_pairs.push((ti, tj));
        }
    }

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(tile_pairs.len().max(1));
    let pairs_per_thread = tile_pairs.len().div_ceil(n_threads);
    #[expect(clippy::cast_precision_loss, reason = "seq_len fits cleanly in f64")]
    let inv_n = 1.0 / (seq_len as f64);

    let mut tile_results: Vec<Vec<(usize, usize, Vec<f64>)>> = vec![Vec::new(); n_threads];

    std::thread::scope(|scope| {
        let mut pair_offset = 0usize;
        for out_vec in &mut tile_results {
            if pair_offset >= tile_pairs.len() {
                break;
            }
            let take = pairs_per_thread.min(tile_pairs.len() - pair_offset);
            let slice = &tile_pairs[pair_offset..pair_offset + take];
            pair_offset += take;
            scope.spawn(move || {
                for &(ti, tj) in slice {
                    let i0 = ti * TILE;
                    let i1 = (i0 + TILE).min(dim);
                    let j0 = tj * TILE;
                    let j1 = (j0 + TILE).min(dim);
                    let rows = i1 - i0;
                    let cols = j1 - j0;
                    let mut acc = vec![0.0f64; rows * cols];
                    for t in 0..seq_len {
                        let base = t * dim;
                        let xi = &x_ffn[base + i0..base + i1];
                        let xj = &x_ffn[base + j0..base + j1];
                        for li in 0..rows {
                            let vi = f64::from(xi[li]);
                            let acc_row = &mut acc[li * cols..(li + 1) * cols];
                            for lj in 0..cols {
                                acc_row[lj] += vi * f64::from(xj[lj]);
                            }
                        }
                    }
                    for v in &mut acc {
                        *v *= inv_n;
                    }
                    out_vec.push((ti, tj, acc));
                }
            });
        }
    });

    for batch in tile_results {
        for (ti, tj, acc) in batch {
            let i0 = ti * TILE;
            let i1 = (i0 + TILE).min(dim);
            let j0 = tj * TILE;
            let j1 = (j0 + TILE).min(dim);
            let rows = i1 - i0;
            let cols = j1 - j0;
            for li in 0..rows {
                let gi = i0 + li;
                for lj in 0..cols {
                    let gj = j0 + lj;
                    let val = acc[li * cols + lj];
                    h[gi * dim + gj] = val;
                    h[gj * dim + gi] = val;
                }
            }
        }
    }
    h
}

/// Pure-CPU reference cross-covariance `C = (A^T B) / seq_len` (`[dim, dim]` row-major `f64`).
pub(crate) fn collect_cross_cov_f64_cpu(
    a: &[f32],
    b: &[f32],
    seq_len: usize,
    dim: usize,
) -> Vec<f64> {
    const TILE: usize = 64;
    assert_eq!(a.len(), seq_len * dim);
    assert_eq!(b.len(), seq_len * dim);
    let mut c_mat = vec![0.0f64; dim * dim];
    if seq_len == 0 || dim == 0 {
        return c_mat;
    }

    let n_tiles = dim.div_ceil(TILE);
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_tiles.max(1));
    let tiles_per_t = n_tiles.div_ceil(n_threads);
    #[expect(clippy::cast_precision_loss, reason = "seq_len fits cleanly in f64")]
    let inv_n = 1.0 / (seq_len as f64);

    std::thread::scope(|scope| {
        let mut rem = c_mat.as_mut_slice();
        let mut ti0 = 0usize;
        while ti0 < n_tiles {
            let take_tiles = tiles_per_t.min(n_tiles - ti0);
            let i_start = ti0 * TILE;
            let i_end = ((ti0 + take_tiles) * TILE).min(dim);
            let band_rows = i_end - i_start;
            let (band, next) = rem.split_at_mut(band_rows * dim);
            rem = next;
            let start_ti = ti0;
            ti0 += take_tiles;
            scope.spawn(move || {
                let mut acc = vec![0.0f64; TILE * TILE];
                for lti in 0..take_tiles {
                    let gti = start_ti + lti;
                    let i0 = gti * TILE;
                    let i1 = (i0 + TILE).min(dim);
                    let rows = i1 - i0;
                    let local_i0 = i0 - i_start;
                    for tj in 0..n_tiles {
                        let j0 = tj * TILE;
                        let j1 = (j0 + TILE).min(dim);
                        let cols = j1 - j0;
                        acc[..rows * cols].fill(0.0);
                        for t in 0..seq_len {
                            let base = t * dim;
                            let ai = &a[base + i0..base + i1];
                            let bj = &b[base + j0..base + j1];
                            for li in 0..rows {
                                let vi = f64::from(ai[li]);
                                let acc_row = &mut acc[li * cols..(li + 1) * cols];
                                for lj in 0..cols {
                                    acc_row[lj] += vi * f64::from(bj[lj]);
                                }
                            }
                        }
                        for li in 0..rows {
                            let dst_row =
                                &mut band[(local_i0 + li) * dim + j0..(local_i0 + li) * dim + j1];
                            let src_row = &acc[li * cols..(li + 1) * cols];
                            for (dst, &v) in dst_row.iter_mut().zip(src_row) {
                                *dst = v * inv_n;
                            }
                        }
                    }
                }
            });
        }
    });

    c_mat
}

/// Parallel right-looking in-place lower-triangular Cholesky factorization (`A = L L^T`) on
/// `[dim, dim]` row-major `l_mat` whose lower triangle contains the symmetric positive-definite
/// matrix `A`.
pub(crate) fn cholesky_lower_f64_inplace_cpu(l_mat: &mut [f64], dim: usize) {
    assert_eq!(l_mat.len(), dim * dim);
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(dim.max(1));
    let mut col_k = vec![0.0f64; dim];
    for k in 0..dim {
        let diag = l_mat[k * dim + k].max(1e-18).sqrt();
        l_mat[k * dim + k] = diag;
        let inv_diag = 1.0 / diag;
        let rem_rows = dim - (k + 1);
        if rem_rows == 0 {
            break;
        }
        for i_off in 0..rem_rows {
            let v = l_mat[(k + 1 + i_off) * dim + k] * inv_diag;
            l_mat[(k + 1 + i_off) * dim + k] = v;
            col_k[i_off] = v;
        }
        if rem_rows >= 256 && n_threads > 1 {
            let chunk = rem_rows.div_ceil(n_threads);
            let l_rest = &mut l_mat[(k + 1) * dim..];
            let col_slice = &col_k[..rem_rows];
            std::thread::scope(|scope| {
                let mut slice = l_rest;
                let mut r0 = 0usize;
                while r0 < rem_rows {
                    let take = chunk.min(rem_rows - r0);
                    let (part, next) = slice.split_at_mut(take * dim);
                    slice = next;
                    let start = r0;
                    r0 += take;
                    scope.spawn(move || {
                        for lr in 0..take {
                            let i_off = start + lr;
                            let li = col_slice[i_off];
                            let row_slice =
                                &mut part[lr * dim + (k + 1)..=lr * dim + k + 1 + i_off];
                            for (dst, &lj) in row_slice.iter_mut().zip(&col_slice[..=i_off]) {
                                *dst -= li * lj;
                            }
                        }
                    });
                }
            });
        } else {
            let col_slice = &col_k[..rem_rows];
            for i_off in 0..rem_rows {
                let li = col_slice[i_off];
                let row_start = (k + 1 + i_off) * dim + (k + 1);
                let row_slice = &mut l_mat[row_start..=row_start + i_off];
                for (dst, &lj) in row_slice.iter_mut().zip(&col_slice[..=i_off]) {
                    *dst -= li * lj;
                }
            }
        }
    }
}

/// Computes `T_rot = H_256 (I + alpha * M_delta^T) H_256` (`[dim, dim]`, row-major `f32`) given
/// a precomputed `h_qq = (1/N) X_q^T X_q`, offloading to GPU `libcublas` when available.
pub(super) fn compute_full_dim_comp_rot_from_hqq_f32(
    h_qq: &[f64],
    x_q: &[f32],
    x_ref: &[f32],
    seq_len: usize,
    dim: usize,
    alpha: f32,
    comp_damp: f32,
) -> Option<Vec<f32>> {
    if seq_len > 0
        && dim >= 512
        && alpha > 0.0
        && crate::dsv41_ldlq_linalg::cublas_linalg_available()
        && let Ok(res) = crate::dsv41_ldlq_linalg::gpu_compute_full_dim_comp_rot_f32(
            Some(h_qq),
            x_q,
            x_ref,
            seq_len,
            dim,
            alpha,
            comp_damp,
        )
    {
        return res;
    }
    compute_full_dim_comp_rot_from_hqq_f32_cpu(h_qq, x_q, x_ref, seq_len, dim, alpha, comp_damp)
}

#[expect(
    clippy::too_many_lines,
    reason = "computes cross-covariance, parallel damped Cholesky, parallel L L^T solve for M_delta, and two-sided block-256 FWHT into T_rot"
)]
pub(crate) fn compute_full_dim_comp_rot_from_hqq_f32_cpu(
    h_qq: &[f64],
    x_q: &[f32],
    x_ref: &[f32],
    seq_len: usize,
    dim: usize,
    alpha: f32,
    comp_damp: f32,
) -> Option<Vec<f32>> {
    assert_eq!(h_qq.len(), dim * dim);
    assert_eq!(x_q.len(), seq_len * dim);
    assert_eq!(x_ref.len(), seq_len * dim);
    assert!(dim.is_multiple_of(256));
    if seq_len == 0 || dim == 0 || alpha <= 0.0 {
        return None;
    }

    let mut dx = vec![0.0f32; seq_len * dim];
    let mut dx_norm2 = 0.0f64;
    let mut xref_norm2 = 0.0f64;
    for ((dst, &xq), &xr) in dx.iter_mut().zip(x_q).zip(x_ref) {
        let d = xq - xr;
        *dst = d;
        dx_norm2 += f64::from(d) * f64::from(d);
        xref_norm2 += f64::from(xr) * f64::from(xr);
    }
    if xref_norm2 <= 0.0 || dx_norm2 <= 1e-12 * xref_norm2 {
        return None;
    }

    let c_qd = collect_cross_cov_f64_cpu(x_q, &dx, seq_len, dim);
    drop(dx);

    // Build damped lower-triangular Cholesky `H_qq + comp_damp * mean(diag(H_qq)) * I = L L^T`.
    let mut trace = 0.0f64;
    for r in 0..dim {
        trace += h_qq[r * dim + r];
    }
    #[expect(clippy::cast_precision_loss, reason = "dim fits cleanly in f64")]
    let diag_add = f64::from(comp_damp.max(1e-6)) * (trace / (dim as f64)).max(1e-8);
    let mut l_mat = vec![0.0f64; dim * dim];
    for i in 0..dim {
        for j in 0..=i {
            let mut v = f64::midpoint(h_qq[i * dim + j], h_qq[j * dim + i]);
            if i == j {
                v += diag_add;
            }
            l_mat[i * dim + j] = v;
        }
    }
    cholesky_lower_f64_inplace_cpu(&mut l_mat, dim);

    let n_chunks = dim / 256;
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(dim.max(1));
    let alpha_f64 = f64::from(alpha);

    // Solve `L L^T m_j = -C_qd[:, j]` in parallel across columns `j in 0..dim`.
    // Notice `m_j[i] = M_delta[i, j] = M_delta^T[j, i]`, so row `j` of `T = I + alpha * M_delta^T`
    // is formed directly in-place and immediately transformed by row-wise block-256 FWHT (`T H_256`).
    let mut tmp = vec![0.0f64; dim * dim];
    {
        let cols_per_t = dim.div_ceil(n_threads);
        let l_ref = &l_mat;
        let c_ref = &c_qd;
        std::thread::scope(|scope| {
            let mut rem = tmp.as_mut_slice();
            let mut j0 = 0usize;
            while j0 < dim {
                let take = cols_per_t.min(dim - j0);
                let (part, next) = rem.split_at_mut(take * dim);
                rem = next;
                let start_j = j0;
                j0 += take;
                scope.spawn(move || {
                    let mut y = vec![0.0f64; dim];
                    let mut blk = [0.0f64; 256];
                    for lj in 0..take {
                        let gj = start_j + lj;
                        // Forward substitution: `L y = -C_qd[:, gj]` (contiguous row reads of `L`).
                        for i in 0..dim {
                            let l_row = &l_ref[i * dim..i * dim + i];
                            let mut sum = -c_ref[i * dim + gj];
                            for (lv, &yk) in l_row.iter().zip(&y[..i]) {
                                sum -= lv * yk;
                            }
                            let diag = l_ref[i * dim + i];
                            y[i] = if diag > 1e-18 { sum / diag } else { 0.0 };
                        }
                        // Column-oriented back-substitution: `L^T m = y` (contiguous row reads of `L`).
                        for i in (0..dim).rev() {
                            let diag = l_ref[i * dim + i];
                            let mi = if diag > 1e-18 { y[i] / diag } else { 0.0 };
                            y[i] = mi;
                            let l_row = &l_ref[i * dim..i * dim + i];
                            for (yk, &lv) in y[..i].iter_mut().zip(l_row) {
                                *yk -= mi * lv;
                            }
                        }
                        // Form row `gj` of `T = I + alpha * M_delta^T` and apply row-wise block-256 FWHT.
                        for v in &mut y {
                            *v *= alpha_f64;
                        }
                        y[gj] += 1.0;
                        let dst_row = &mut part[lj * dim..(lj + 1) * dim];
                        for ch in 0..n_chunks {
                            let off = ch * 256;
                            blk.copy_from_slice(&y[off..off + 256]);
                            fwht_256_inplace_f64(&mut blk);
                            dst_row[off..off + 256].copy_from_slice(&blk);
                        }
                    }
                });
            }
        });
    }
    drop(l_mat);
    drop(c_qd);

    // Column-wise block-256 FWHT: `T_rot = H_256 (T H_256)` cast to `f32`, parallel across chunk-rows.
    let mut t_rot = vec![0.0f32; dim * dim];
    {
        let ch_per_t = n_chunks.div_ceil(n_threads);
        let tmp_ref = &tmp;
        std::thread::scope(|scope| {
            let mut rem = t_rot.as_mut_slice();
            let mut ch0 = 0usize;
            while ch0 < n_chunks {
                let take_ch = ch_per_t.min(n_chunks - ch0);
                let (part, next) = rem.split_at_mut(take_ch * 256 * dim);
                rem = next;
                let start_ch = ch0;
                ch0 += take_ch;
                scope.spawn(move || {
                    let mut col = [0.0f64; 256];
                    for lch in 0..take_ch {
                        let gch = start_ch + lch;
                        let r_base = gch * 256;
                        for c in 0..dim {
                            for r in 0..256 {
                                col[r] = tmp_ref[(r_base + r) * dim + c];
                            }
                            fwht_256_inplace_f64(&mut col);
                            for r in 0..256 {
                                #[expect(
                                    clippy::cast_possible_truncation,
                                    reason = "rotated compensation matrix fits f32"
                                )]
                                {
                                    part[(lch * 256 + r) * dim + c] = col[r] as f32;
                                }
                            }
                        }
                    }
                });
            }
        });
    }

    Some(t_rot)
}

/// Computes the shrinkage-safe Cross-Layer Ridge Drift Compensation matrix in block-256 FWHT
/// space:
/// `T_rot = H_256 (I + alpha * M_delta^T) H_256` (`[dim, dim]` row-major `f32`),
/// where `M_delta` solves `(H_qq + comp_damp * mean(diag(H_qq)) * I) M_delta = -C_qd` with
/// `H_qq = (1/N) X_q^T X_q`, `Delta_X = X_q - X_ref`, and `C_qd = (1/N) X_q^T Delta_X`.
///
/// Applying `W_rot* = W_rot @ T_rot` shifts `W* = W (I + alpha * M_delta^T)` so `X_q (W*)^T`
/// tracks `X_ref W^T` while `comp_damp -> inf` shrinks `Delta W -> 0` (never shrinking `W -> 0`).
///
/// Returns `None` when `seq_len == 0`, `alpha <= 0.0`, or
/// `||X_q - X_ref||_F^2 <= 1e-12 * ||X_ref||_F^2` (zero overhead at layer 0!).
#[must_use]
pub fn compute_full_dim_comp_rot_f32(
    x_q: &[f32],
    x_ref: &[f32],
    seq_len: usize,
    dim: usize,
    alpha: f32,
    comp_damp: f32,
) -> Option<Vec<f32>> {
    assert_eq!(x_q.len(), seq_len * dim);
    assert_eq!(x_ref.len(), seq_len * dim);
    assert!(dim.is_multiple_of(256));
    if seq_len == 0 || dim == 0 || alpha <= 0.0 {
        return None;
    }

    // Fast layer-0 / zero-drift early exit before allocating or computing `H_qq`.
    let mut dx_norm2 = 0.0f64;
    let mut xref_norm2 = 0.0f64;
    for (&xq, &xr) in x_q.iter().zip(x_ref) {
        let d = f64::from(xq) - f64::from(xr);
        dx_norm2 += d * d;
        xref_norm2 += f64::from(xr) * f64::from(xr);
    }
    if xref_norm2 <= 0.0 || dx_norm2 <= 1e-12 * xref_norm2 {
        return None;
    }

    let h_qq = collect_h_ffn_f64(x_q, seq_len, dim);
    compute_full_dim_comp_rot_from_hqq_f32(&h_qq, x_q, x_ref, seq_len, dim, alpha, comp_damp)
}

/// Applies rotated-space compensation `w_rot <- w_rot @ t_rot` in-place to a contiguous batch of
/// rotated weight rows (`w_rot.len() == n_rows * dim`, `t_rot.len() == dim * dim`, row-major `f32`).
pub fn apply_comp_rot_cpu(w_rot: &mut [f32], t_rot: &[f32], dim: usize) {
    assert!(dim > 0 && w_rot.len().is_multiple_of(dim));
    assert_eq!(t_rot.len(), dim * dim);
    let n_rows = w_rot.len() / dim;
    if n_rows == 0 {
        return;
    }

    let mut out = vec![0.0f32; n_rows * dim];
    let mut r = 0usize;
    while r + 4 <= n_rows {
        let s0 = &w_rot[r * dim..(r + 1) * dim];
        let s1 = &w_rot[(r + 1) * dim..(r + 2) * dim];
        let s2 = &w_rot[(r + 2) * dim..(r + 3) * dim];
        let s3 = &w_rot[(r + 3) * dim..(r + 4) * dim];
        let (d0, rest) = out[r * dim..].split_at_mut(dim);
        let (d1, rest) = rest.split_at_mut(dim);
        let (d2, rest) = rest.split_at_mut(dim);
        let d3 = &mut rest[..dim];
        for k in 0..dim {
            let (v0, v1, v2, v3) = (s0[k], s1[k], s2[k], s3[k]);
            let mat_row = &t_rot[k * dim..(k + 1) * dim];
            for c in 0..dim {
                let tv = mat_row[c];
                d0[c] = v0.mul_add(tv, d0[c]);
                d1[c] = v1.mul_add(tv, d1[c]);
                d2[c] = v2.mul_add(tv, d2[c]);
                d3[c] = v3.mul_add(tv, d3[c]);
            }
        }
        r += 4;
    }
    while r < n_rows {
        let sr = &w_rot[r * dim..(r + 1) * dim];
        let dr = &mut out[r * dim..(r + 1) * dim];
        for k in 0..dim {
            let vk = sr[k];
            let mat_row = &t_rot[k * dim..(k + 1) * dim];
            for c in 0..dim {
                dr[c] = vk.mul_add(mat_row[c], dr[c]);
            }
        }
        r += 1;
    }
    w_rot.copy_from_slice(&out);
}

/// Inverts a lower-triangular `n x n` matrix stored row-major inside `l_src` (stride `l_stride`,
/// starting at `(row0, col0)`), returning the lower-triangular inverse as `f32` (`n * n`).
pub(super) fn invert_lower_tri_block_f64_to_f32(
    l_src: &[f64],
    l_stride: usize,
    row0: usize,
    col0: usize,
    n: usize,
) -> Vec<f32> {
    let mut inv = vec![0.0f64; n * n];
    for i in 0..n {
        let diag = l_src[(row0 + i) * l_stride + (col0 + i)];
        let inv_diag = if diag.abs() > 1e-18 { 1.0 / diag } else { 0.0 };
        inv[i * n + i] = inv_diag;
        for j in 0..i {
            let mut s = 0.0f64;
            for k in j..i {
                s += l_src[(row0 + i) * l_stride + (col0 + k)] * inv[k * n + j];
            }
            inv[i * n + j] = -s * inv_diag;
        }
    }
    #[expect(clippy::cast_possible_truncation, reason = "inverse factor fits f32")]
    inv.into_iter().map(|v| v as f32).collect()
}

/// Extracts `256 / blk_sz` small lower-triangular diagonal block inverses (`blk_sz in {4, 8}`)
/// from a `256 x 256` lower-triangular `f32` matrix (e.g. produced by GPU batched Cholesky),
/// performing the tiny `4x4` / `8x8` inversion in `f64` for full precision.
pub(super) fn extract_sub_inv_diag_256_f32(l_256: &[f32], blk_sz: usize) -> Vec<f32> {
    let n_blks = 256 / blk_sz;
    let blk_elems = blk_sz * blk_sz;
    let mut out = Vec::with_capacity(n_blks * blk_elems);
    let mut sub = vec![0.0_f64; blk_elems];
    for b in 0..n_blks {
        let off = b * blk_sz;
        for i in 0..blk_sz {
            for j in 0..=i {
                sub[i * blk_sz + j] = f64::from(l_256[(off + i) * 256 + (off + j)]);
            }
            for j in (i + 1)..blk_sz {
                sub[i * blk_sz + j] = 0.0;
            }
        }
        let inv = invert_lower_tri_block_f64_to_f32(&sub, blk_sz, 0, 0, blk_sz);
        out.extend_from_slice(&inv);
    }
    out
}

/// Extracts `256 / blk_sz` small lower-triangular diagonal block inverses (`blk_sz in {4, 8}`)
/// from a `256 x 256` lower-triangular matrix in `f64`.
pub(super) fn extract_sub_inv_diag_256(
    l_256: &[f64],
    l_stride: usize,
    base: usize,
    blk_sz: usize,
) -> Vec<f32> {
    let n_blks = 256 / blk_sz;
    let blk_elems = blk_sz * blk_sz;
    let mut out = Vec::with_capacity(n_blks * blk_elems);
    for b in 0..n_blks {
        let off = base + b * blk_sz;
        let inv = invert_lower_tri_block_f64_to_f32(l_256, l_stride, off, off, blk_sz);
        out.extend_from_slice(&inv);
    }
    out
}

/// Precomputed Full-Dim (`dim x dim`, e.g. `5120 x 5120`) Cholesky LDLQ factors in the block-256
/// Walsh-Hadamard domain, shared across all experts (`W1` and `W3`) and all recipes at one layer.
#[derive(Debug, Clone)]
pub struct FullDimLdlqFactors {
    pub dim: usize,
    pub n_chunks: usize,
    pub damp: f32,
    /// Per-chunk `256 x 256` lower-triangular diagonal block `L_{ch, ch}` (`f32`, row-major).
    pub(super) l_diag: Vec<Vec<f32>>,
    /// Per-chunk `256 x 256` lower-triangular inverse `L_{ch, ch}^{-1}` (`f32`, row-major).
    pub(super) l_diag_inv: Vec<Vec<f32>>,
    /// Per-chunk `64 x (4 x 4)` lower-triangular sub-block inverses for `AbsVq4d256`.
    pub(super) inv_diag_4: Vec<Vec<f32>>,
    /// Per-chunk `32 x (8 x 8)` lower-triangular sub-block inverses for `AbsVq4096/8d256/8d16`.
    pub(super) inv_diag_8: Vec<Vec<f32>>,
    /// Per-chunk off-diagonal block `L[ch*256..(ch+1)*256, 0..ch*256]` (`[256, ch*256]` row-major).
    pub(super) l_off: Vec<Vec<f32>>,
    /// Per-chunk pre-multiplied off-diagonal block `L_off_eff[ch][:, c*256..(c+1)*256] =
    /// L_off[ch][:, c*256..(c+1)*256] @ L_inv[c]` (`[256, ch*256]` row-major), so
    /// `E_later @ L_off_eff == (E_later @ L_off) @ L_inv` with ZERO extra GEMMs and allows
    /// `T16` CUDA kernels to skip `t16_ltri_vec256_elem` (`l_inv = nullptr`).
    pub(super) l_off_linv: Vec<Vec<f32>>,
    /// Optional rotated-space Cross-Layer Ridge Drift Compensation matrix
    /// `T_rot = H_256 (I + alpha * M_delta^T) H_256` (`[dim, dim]`, row-major `f32`).
    /// When `Some`, both CPU and GPU Full-Dim LDLQ apply `W_rot* = W_rot @ T_rot` prior to
    /// right-to-left quantization.
    pub comp_rot: Option<Vec<f32>>,
}

impl FullDimLdlqFactors {
    /// Attaches an optional rotated-space drift compensation matrix `T_rot` (`[dim, dim]`,
    /// row-major `f32`) to this Full-Dim factor set.
    #[must_use]
    pub fn with_comp_rot(mut self, comp_rot: Option<Vec<f32>>) -> Self {
        if let Some(ref t) = comp_rot {
            assert_eq!(
                t.len(),
                self.dim * self.dim,
                "comp_rot length ({}) must equal dim * dim ({})",
                t.len(),
                self.dim * self.dim
            );
        }
        self.comp_rot = comp_rot;
        self
    }

    /// Returns the optional rotated-space drift compensation matrix `T_rot` (`[dim, dim]`).
    #[inline]
    #[must_use]
    pub fn comp_rot(&self) -> Option<&[f32]> {
        self.comp_rot.as_deref()
    }

    /// Per-chunk `256 x 256` lower-triangular diagonal blocks `L_{ch, ch}` (cross-platform).
    #[inline]
    #[must_use]
    pub(crate) fn l_diag_blocks(&self) -> &[Vec<f32>] {
        &self.l_diag
    }

    /// Per-chunk off-diagonal blocks `L[ch*256..(ch+1)*256, 0..ch*256]` (cross-platform).
    #[inline]
    #[must_use]
    pub(crate) fn l_off_blocks(&self) -> &[Vec<f32>] {
        &self.l_off
    }

    /// Per-chunk pre-multiplied off-diagonal blocks `L_off[ch][:, c*256..] @ L_inv[c]` (cross-platform).
    #[inline]
    #[must_use]
    pub fn l_off_linv_blocks(&self) -> &[Vec<f32>] {
        &self.l_off_linv
    }

    /// Per-chunk `256 x 256` lower-triangular diagonal blocks `L_{ch, ch}`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[inline]
    #[must_use]
    pub(crate) fn l_diag(&self) -> &[Vec<f32>] {
        &self.l_diag
    }

    /// Per-chunk `256 x 256` lower-triangular inverses `L_{ch, ch}^{-1}`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[inline]
    #[must_use]
    pub(crate) fn l_diag_inv(&self) -> &[Vec<f32>] {
        &self.l_diag_inv
    }

    /// Per-chunk `64 x (4 x 4)` sub-block inverses for `AbsVq4d256`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[inline]
    #[must_use]
    pub(crate) fn inv_diag_4(&self) -> &[Vec<f32>] {
        &self.inv_diag_4
    }

    /// Per-chunk `32 x (8 x 8)` sub-block inverses for `AbsVq4096/8d256/8d16`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[inline]
    #[must_use]
    pub(crate) fn inv_diag_8(&self) -> &[Vec<f32>] {
        &self.inv_diag_8
    }

    /// Per-chunk off-diagonal blocks `L[ch*256..(ch+1)*256, 0..ch*256]`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[inline]
    #[must_use]
    pub(crate) fn l_off(&self) -> &[Vec<f32>] {
        &self.l_off
    }

    /// Per-chunk pre-multiplied off-diagonal blocks `L_off[ch][:, c*256..] @ L_inv[c]`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[inline]
    #[must_use]
    pub(crate) fn l_off_linv(&self) -> &[Vec<f32>] {
        &self.l_off_linv
    }

    /// Builds full `[dim, dim]` Hadamard-domain Cholesky factors from symmetric `h_orig` (`f64`)
    /// with relative diagonal damping `damp * mean(diag(h_orig))`.
    /// Offloads 2D Block-256 FWHT + Blocked Cholesky to GPU `libcublas` when `dim >= 512` on CUDA hosts.
    #[must_use]
    pub fn from_hessian_f64(h_orig: &[f64], dim: usize, damp: f32) -> Self {
        assert_eq!(h_orig.len(), dim * dim);
        assert_eq!(dim % 256, 0);
        if dim >= 512
            && crate::dsv41_ldlq_linalg::cublas_linalg_available()
            && let Ok(l_mat) =
                crate::dsv41_ldlq_linalg::gpu_build_full_dim_cholesky_from_h_f64(h_orig, dim, damp)
        {
            return Self::extract_from_lower_l_f64(&l_mat, dim, damp);
        }
        Self::from_hessian_f64_cpu(h_orig, dim, damp)
    }

    /// Builds full `[dim, dim]` Hadamard-domain Cholesky factors directly from activations
    /// `x_ffn` (`[seq_len, dim]`), keeping `H_ffn -> 2D FWHT -> damped Blocked Cholesky` 100%
    /// resident on GPU when `libcublas` is available and `dim >= 512`.
    #[must_use]
    pub fn from_activations_f32(x_ffn: &[f32], seq_len: usize, dim: usize, damp: f32) -> Self {
        assert_eq!(x_ffn.len(), seq_len * dim);
        assert_eq!(dim % 256, 0);
        if seq_len > 0
            && dim >= 512
            && crate::dsv41_ldlq_linalg::cublas_linalg_available()
            && let Ok(l_mat) = crate::dsv41_ldlq_linalg::gpu_build_full_dim_cholesky_from_x_f32(
                x_ffn, seq_len, dim, damp,
            )
        {
            return Self::extract_from_lower_l_f64(&l_mat, dim, damp);
        }
        let h_ffn = collect_h_ffn_f64(x_ffn, seq_len, dim);
        Self::from_hessian_f64(&h_ffn, dim, damp)
    }

    fn from_hessian_f64_cpu(h_orig: &[f64], dim: usize, damp: f32) -> Self {
        let n_chunks = dim / 256;
        let n_threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(dim.max(1));

        // 1. Row-wise block-256 FWHT (parallel across rows).
        let mut tmp = vec![0.0f64; dim * dim];
        {
            let rows_per_t = dim.div_ceil(n_threads);
            std::thread::scope(|scope| {
                let mut rem = tmp.as_mut_slice();
                let mut r0 = 0usize;
                while r0 < dim {
                    let take = rows_per_t.min(dim - r0);
                    let (part, next) = rem.split_at_mut(take * dim);
                    rem = next;
                    let start = r0;
                    r0 += take;
                    scope.spawn(move || {
                        let mut blk = [0.0f64; 256];
                        for lr in 0..take {
                            let gr = start + lr;
                            for ch in 0..n_chunks {
                                let off = ch * 256;
                                blk.copy_from_slice(&h_orig[gr * dim + off..gr * dim + off + 256]);
                                fwht_256_inplace_f64(&mut blk);
                                part[lr * dim + off..lr * dim + off + 256].copy_from_slice(&blk);
                            }
                        }
                    });
                }
            });
        }

        // 2. Column-wise block-256 FWHT (parallel across chunk-rows).
        let mut h_rot = vec![0.0f64; dim * dim];
        {
            let ch_per_t = n_chunks.div_ceil(n_threads);
            let tmp_ref = &tmp;
            std::thread::scope(|scope| {
                let mut rem = h_rot.as_mut_slice();
                let mut ch0 = 0usize;
                while ch0 < n_chunks {
                    let take_ch = ch_per_t.min(n_chunks - ch0);
                    let (part, next) = rem.split_at_mut(take_ch * 256 * dim);
                    rem = next;
                    let start_ch = ch0;
                    ch0 += take_ch;
                    scope.spawn(move || {
                        let mut col = [0.0f64; 256];
                        for lch in 0..take_ch {
                            let gch = start_ch + lch;
                            let r_base = gch * 256;
                            for c in 0..dim {
                                for r in 0..256 {
                                    col[r] = tmp_ref[(r_base + r) * dim + c];
                                }
                                fwht_256_inplace_f64(&mut col);
                                for r in 0..256 {
                                    part[(lch * 256 + r) * dim + c] = col[r];
                                }
                            }
                        }
                    });
                }
            });
        }
        drop(tmp);

        let mut trace = 0.0f64;
        for r in 0..dim {
            trace += h_orig[r * dim + r];
        }
        #[expect(clippy::cast_precision_loss, reason = "dim fits f64")]
        let diag_add = f64::from(damp.max(1e-6)) * (trace / (dim as f64)).max(1e-8);

        // 3. Symmetrize lower triangle + add relative diagonal damping, then parallel right-looking Cholesky.
        let mut l_mat = vec![0.0f64; dim * dim];
        for i in 0..dim {
            for j in 0..=i {
                let mut v = f64::midpoint(h_rot[i * dim + j], h_rot[j * dim + i]);
                if i == j {
                    v += diag_add;
                }
                l_mat[i * dim + j] = v;
            }
        }
        drop(h_rot);

        cholesky_lower_f64_inplace_cpu(&mut l_mat, dim);
        Self::extract_from_lower_l_f64(&l_mat, dim, damp)
    }

    fn extract_from_lower_l_f64(l_mat: &[f64], dim: usize, damp: f32) -> Self {
        let n_chunks = dim / 256;
        // 4. Extract compact per-chunk diagonal blocks, their 256x256 inverses, 4x4/8x8 sub-inverses,
        //    and off-diagonal L blocks.
        let mut l_diag = Vec::with_capacity(n_chunks);
        let mut l_diag_inv = Vec::with_capacity(n_chunks);
        let mut inv_diag_4 = Vec::with_capacity(n_chunks);
        let mut inv_diag_8 = Vec::with_capacity(n_chunks);
        let mut l_off = Vec::with_capacity(n_chunks);

        for ch in 0..n_chunks {
            let b0 = ch * 256;
            let mut diag_blk = vec![0.0f32; 256 * 256];
            for r in 0..256 {
                for c in 0..=r {
                    #[expect(clippy::cast_possible_truncation, reason = "Cholesky factor fits f32")]
                    {
                        diag_blk[r * 256 + c] = l_mat[(b0 + r) * dim + (b0 + c)] as f32;
                    }
                }
            }
            let diag_inv = invert_lower_tri_block_f64_to_f32(l_mat, dim, b0, b0, 256);
            let inv4 = extract_sub_inv_diag_256(l_mat, dim, b0, 4);
            let inv8 = extract_sub_inv_diag_256(l_mat, dim, b0, 8);
            let off_blk = if b0 > 0 {
                let mut off = vec![0.0f32; 256 * b0];
                for r in 0..256 {
                    let src_row = &l_mat[(b0 + r) * dim..(b0 + r) * dim + b0];
                    let dst_row = &mut off[r * b0..(r + 1) * b0];
                    for (dst, &src) in dst_row.iter_mut().zip(src_row) {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "Cholesky factor fits f32"
                        )]
                        {
                            *dst = src as f32;
                        }
                    }
                }
                off
            } else {
                Vec::new()
            };

            l_diag.push(diag_blk);
            l_diag_inv.push(diag_inv);
            inv_diag_4.push(inv4);
            inv_diag_8.push(inv8);
            l_off.push(off_blk);
        }

        // Pre-multiply each column-block `c` of `l_off[ch]` (`ch > c`) on the right by
        // `l_diag_inv[c]` so `r_cross_eff = E_later @ L_off_eff == (E_later @ L_off) @ L_inv`
        // with ZERO extra GEMMs (uses GPU cuBLAS / parallel CPU per column-strip `c`).
        let mut l_off_linv: Vec<Vec<f32>> = (0..n_chunks)
            .map(|ch| vec![0.0_f32; 256 * ch * 256])
            .collect();
        for (c, inv_c) in l_diag_inv
            .iter()
            .enumerate()
            .take(n_chunks.saturating_sub(1))
        {
            let n_below = n_chunks - 1 - c;
            let rows_below = n_below * 256;
            let mut strip = vec![0.0_f32; rows_below * 256];
            for (bi, ch) in ((c + 1)..n_chunks).enumerate() {
                let b0 = ch * 256;
                let src = &l_off[ch];
                for r in 0..256 {
                    let s_off = r * b0 + c * 256;
                    let d_off = (bi * 256 + r) * 256;
                    strip[d_off..d_off + 256].copy_from_slice(&src[s_off..s_off + 256]);
                }
            }
            let prod =
                crate::dsv41_ldlq_linalg::matmul_f32_auto(&strip, inv_c, rows_below, 256, 256);
            for (bi, ch) in ((c + 1)..n_chunks).enumerate() {
                let b0 = ch * 256;
                let dst = &mut l_off_linv[ch];
                for r in 0..256 {
                    let s_off = (bi * 256 + r) * 256;
                    let d_off = r * b0 + c * 256;
                    dst[d_off..d_off + 256].copy_from_slice(&prod[s_off..s_off + 256]);
                }
            }
        }

        Self {
            dim,
            n_chunks,
            damp,
            l_diag,
            l_diag_inv,
            inv_diag_4,
            inv_diag_8,
            l_off,
            l_off_linv,
            comp_rot: None,
        }
    }

    /// Builds an identity-Hessian factor (`H = I_dim`, useful for testing equivalence to unweighted
    /// `AbsVQ`).
    #[must_use]
    pub fn identity(dim: usize, damp: f32) -> Self {
        let mut h = vec![0.0f64; dim * dim];
        for i in 0..dim {
            h[i * dim + i] = 1.0;
        }
        Self::from_hessian_f64(&h, dim, damp)
    }
}

/// Precomputed Block-256 (`n_chunks` independent `256 x 256` blocks) Cholesky LDLQ factors in the
/// Walsh-Hadamard domain (used for per-expert `W2` and pooled fallback `W2`).
#[derive(Debug, Clone)]
pub struct Block256LdlqFactors {
    pub dim: usize,
    pub n_chunks: usize,
    pub damp: f32,
    pub(super) l_diag: Vec<Vec<f32>>,
    pub(super) inv_diag_4: Vec<Vec<f32>>,
    pub(super) inv_diag_8: Vec<Vec<f32>>,
}

impl Block256LdlqFactors {
    /// Per-chunk `256 x 256` lower-triangular diagonal blocks `L_{ch, ch}` (cross-platform).
    #[inline]
    #[must_use]
    pub(crate) fn l_diag_blocks(&self) -> &[Vec<f32>] {
        &self.l_diag
    }

    /// Per-chunk `256 x 256` lower-triangular diagonal blocks `L_{ch, ch}`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[inline]
    #[must_use]
    pub(crate) fn l_diag(&self) -> &[Vec<f32>] {
        &self.l_diag
    }

    /// Per-chunk `64 x (4 x 4)` sub-block inverses for `AbsVq4d256`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[inline]
    #[must_use]
    pub(crate) fn inv_diag_4(&self) -> &[Vec<f32>] {
        &self.inv_diag_4
    }

    /// Per-chunk `32 x (8 x 8)` sub-block inverses for `AbsVq4096/8d256/8d16`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[inline]
    #[must_use]
    pub(crate) fn inv_diag_8(&self) -> &[Vec<f32>] {
        &self.inv_diag_8
    }

    /// Builds `n_chunks` independent `256 x 256` Hadamard-domain Cholesky factors from already
    /// rotated `h_rot_blocks` (`n_chunks` slices of `[256 * 256]` `f64` matrices in `H_256` space)
    /// and their corresponding diagonal damping offsets `diag_adds`.
    pub(super) fn from_rotated_blocks_f64(
        h_rot_blocks: &[Vec<f64>],
        diag_adds: &[f64],
        damp: f32,
    ) -> Self {
        let n_chunks = h_rot_blocks.len();
        let dim = n_chunks * 256;
        let mut l_diag = Vec::with_capacity(n_chunks);
        let mut inv_diag_4 = Vec::with_capacity(n_chunks);
        let mut inv_diag_8 = Vec::with_capacity(n_chunks);
        let mut l_mat = vec![0.0f64; 256 * 256];

        for (h_rot, &diag_add) in h_rot_blocks.iter().zip(diag_adds) {
            assert_eq!(h_rot.len(), 256 * 256);
            l_mat.fill(0.0);
            for i in 0..256 {
                let row_i = i * 256;
                for j in 0..=i {
                    let mut sum = f64::midpoint(h_rot[row_i + j], h_rot[j * 256 + i]);
                    if i == j {
                        sum += diag_add;
                    }
                    let row_j = j * 256;
                    for k in 0..j {
                        sum -= l_mat[row_i + k] * l_mat[row_j + k];
                    }
                    if i == j {
                        l_mat[row_i + j] = sum.max(1e-18).sqrt();
                    } else {
                        l_mat[row_i + j] = sum / l_mat[row_j + j];
                    }
                }
            }
            #[expect(clippy::cast_possible_truncation, reason = "Cholesky factor fits f32")]
            let l_f32: Vec<f32> = l_mat.iter().map(|&v| v as f32).collect();
            let inv4 = extract_sub_inv_diag_256(&l_mat, 256, 0, 4);
            let inv8 = extract_sub_inv_diag_256(&l_mat, 256, 0, 8);
            l_diag.push(l_f32);
            inv_diag_4.push(inv4);
            inv_diag_8.push(inv8);
        }

        Self {
            dim,
            n_chunks,
            damp,
            l_diag,
            inv_diag_4,
            inv_diag_8,
        }
    }

    /// Builds `Block256LdlqFactors` directly from pre-factorized `256 x 256` lower-triangular
    /// `f32` Cholesky blocks (e.g. computed in parallel on CUDA via
    /// `laminar_ldlq_batched_chol256_f32`).
    #[must_use]
    pub fn from_lower_l_blocks_f32(l_blocks: &[Vec<f32>], damp: f32) -> Self {
        let n_chunks = l_blocks.len();
        let dim = n_chunks * 256;
        let mut l_diag = Vec::with_capacity(n_chunks);
        let mut inv_diag_4 = Vec::with_capacity(n_chunks);
        let mut inv_diag_8 = Vec::with_capacity(n_chunks);
        for l_blk in l_blocks {
            assert_eq!(l_blk.len(), 256 * 256);
            inv_diag_4.push(extract_sub_inv_diag_256_f32(l_blk, 4));
            inv_diag_8.push(extract_sub_inv_diag_256_f32(l_blk, 8));
            l_diag.push(l_blk.clone());
        }
        Self {
            dim,
            n_chunks,
            damp,
            l_diag,
            inv_diag_4,
            inv_diag_8,
        }
    }

    /// Builds `n_chunks` independent `256 x 256` Hadamard-domain Cholesky factors from
    /// `h_blocks` (`n_chunks` slices of `[256 * 256]` symmetric `f64` Hessians).
    #[must_use]
    pub fn from_blocks_f64(h_blocks: &[Vec<f64>], damp: f32) -> Self {
        let diag_adds: Vec<f64> = h_blocks
            .iter()
            .map(|h_blk| {
                assert_eq!(h_blk.len(), 256 * 256);
                let mut trace = 0.0f64;
                for r in 0..256 {
                    trace += h_blk[r * 256 + r];
                }
                f64::from(damp.max(1e-6)) * (trace / 256.0).max(1e-8)
            })
            .collect();

        if h_blocks.len() >= 16
            && crate::dsv41_ldlq_linalg::cublas_linalg_available()
            && let Ok(rot) = crate::dsv41_ldlq_linalg::gpu_fwht_2d_blocks_256_f64(h_blocks)
        {
            return Self::from_rotated_blocks_f64(&rot, &diag_adds, damp);
        }

        let mut tmp = vec![0.0f64; 256 * 256];
        let mut h_rot_blocks = Vec::with_capacity(h_blocks.len());
        let mut row = [0.0f64; 256];
        let mut col = [0.0f64; 256];
        for h_blk in h_blocks {
            for r in 0..256 {
                row.copy_from_slice(&h_blk[r * 256..(r + 1) * 256]);
                fwht_256_inplace_f64(&mut row);
                tmp[r * 256..(r + 1) * 256].copy_from_slice(&row);
            }
            let mut h_rot = vec![0.0f64; 256 * 256];
            for c in 0..256 {
                for r in 0..256 {
                    col[r] = tmp[r * 256 + c];
                }
                fwht_256_inplace_f64(&mut col);
                for r in 0..256 {
                    h_rot[r * 256 + c] = col[r];
                }
            }
            h_rot_blocks.push(h_rot);
        }

        Self::from_rotated_blocks_f64(&h_rot_blocks, &diag_adds, damp)
    }

    /// Builds Block-256 factors from the diagonal `256 x 256` blocks of a full `[dim, dim]` Hessian.
    #[must_use]
    pub fn from_full_hessian_f64(h_full: &[f64], dim: usize, damp: f32) -> Self {
        assert_eq!(h_full.len(), dim * dim);
        assert_eq!(dim % 256, 0);
        let n_chunks = dim / 256;
        let mut blocks = Vec::with_capacity(n_chunks);
        for ch in 0..n_chunks {
            let b0 = ch * 256;
            let mut blk = vec![0.0f64; 256 * 256];
            for r in 0..256 {
                blk[r * 256..(r + 1) * 256]
                    .copy_from_slice(&h_full[(b0 + r) * dim + b0..(b0 + r) * dim + b0 + 256]);
            }
            blocks.push(blk);
        }
        Self::from_blocks_f64(&blocks, damp)
    }

    /// Builds identity Block-256 factors (`n_chunks` copies of `I_256`).
    #[must_use]
    pub fn identity(dim: usize, damp: f32) -> Self {
        assert_eq!(dim % 256, 0);
        let n_chunks = dim / 256;
        let mut id = vec![0.0f64; 256 * 256];
        for i in 0..256 {
            id[i * 256 + i] = 1.0;
        }
        let blocks = vec![id; n_chunks];
        Self::from_blocks_f64(&blocks, damp)
    }
}

/// Complete Hybrid Hessian LDLQ factors for one DeepSeek-V4.1 decoder layer:
/// - `w13`: ONE shared Full-Dim `[hidden, hidden]` Cholesky factor for `W1` & `W3`,
/// - `w2_pooled`: ONE pooled Block-256 factor for fallback (`< min_expert_tokens` experts),
/// - `w2_experts`: per-expert Block-256 factors (`None` => cleanly fall back to `w2_pooled`).
#[derive(Debug, Clone)]
pub struct LayerLdlqFactors {
    pub w13: FullDimLdlqFactors,
    pub w2_pooled: Block256LdlqFactors,
    pub w2_experts: Vec<Option<Block256LdlqFactors>>,
    /// Diagnostic count of experts with `>= min_expert_tokens` calibration tokens.
    pub num_dedicated_w2_experts: usize,
    /// Diagnostic count of experts falling back to pooled `H_w2`.
    pub num_pooled_w2_experts: usize,
}

impl LayerLdlqFactors {
    /// Returns the Block-256 factor for expert `e` (falling back to `&self.w2_pooled`).
    #[inline]
    #[must_use]
    pub fn w2_factors_for_expert(&self, e: usize) -> &Block256LdlqFactors {
        self.w2_experts
            .get(e)
            .and_then(Option::as_ref)
            .unwrap_or(&self.w2_pooled)
    }

    /// Returns the optional `W1`/`W3` rotated-space drift compensation matrix `T_rot`.
    #[inline]
    #[must_use]
    pub fn w13_comp_rot(&self) -> Option<&[f32]> {
        self.w13.comp_rot()
    }
}
