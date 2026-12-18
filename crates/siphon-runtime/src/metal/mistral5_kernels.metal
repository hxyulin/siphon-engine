#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

constant float E2M1_LUT[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float fp8_e4m3_to_float(uchar b) {
    uint sign = (uint(b) & 0x80u) << 24;
    uint exp4 = (uint(b) >> 3) & 0xFu;
    uint mant = uint(b) & 0x7u;
    if (exp4 == 0u) {
        float mag = float(mant) * 0.001953125f; // 2^-9
        return (sign != 0u) ? -mag : mag;
    }
    uint f_bits = sign | ((exp4 + 120u) << 23) | (mant << 20);
    return as_type<float>(f_bits);
}

inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float fast_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float safe_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline float e8m0_to_float(uchar e) {
    return as_type<float>(uint(e) << 23);
}

inline bfloat apply_clamped_relu2(float x, float clamp_scale, float inv_clamp_scale) {
    float scaled = clamp(x * inv_clamp_scale, -10.0f, 10.0f);
    float c = float(bfloat(clamp_scale * tanh(scaled)));
    float r = max(0.0f, c);
    return bfloat(r * r);
}

// ============================================================================
// 1. Embedding -> Wide Residual Streams Init
// ============================================================================

struct EmbedInitParams {
    uint num_tokens;
    uint dim;
    uint num_streams;
};

kernel void ml5_embed_wide_init(
    device const bfloat* embed_table [[buffer(0)]],
    device const uint* token_ids     [[buffer(1)]],
    device float* streams            [[buffer(2)]],
    constant EmbedInitParams& p      [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.dim || row >= p.num_tokens) {
        return;
    }
    uint tok = token_ids[row];
    float val = float(embed_table[ulong(tok) * ulong(p.dim) + ulong(col)]);
    ulong base = ulong(row) * ulong(p.num_streams) * ulong(p.dim) + ulong(col);
    for (uint s = 0; s < p.num_streams; ++s) {
        streams[base + ulong(s) * ulong(p.dim)] = val;
    }
}

// ============================================================================
// 2. Wide Residual Streams: Optional Write + 1 or 2 Read+RMSNorms
// ============================================================================

struct WideOpsParams {
    uint num_tokens;
    uint dim;
    uint num_streams;
    uint flags;        // bit 0: do_write, bit 1: has_extra_update, bit 2: do_read1, bit 3: do_read2
    float eps;
    float max_forget;
    float write_logit[4];
    float retention_logit[4];
    float read1_logit[4];
    float read2_logit[4];
};

// 1 threadgroup (256 threads = 8 SIMD groups) per token row.
kernel void ml5_wide_residual_op(
    device float* streams            [[buffer(0)]],
    device const bfloat* update1     [[buffer(1)]],
    device const bfloat* update2     [[buffer(2)]],
    device const bfloat* norm1_w     [[buffer(3)]],
    device bfloat* out1              [[buffer(4)]],
    device const bfloat* norm2_w     [[buffer(5)]],
    device bfloat* out2              [[buffer(6)]],
    constant WideOpsParams& p        [[buffer(7)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    if (row >= p.num_tokens) {
        return;
    }
    const bool do_write  = (p.flags & 1u) != 0u;
    const bool has_extra = (p.flags & 2u) != 0u;
    const bool do_read1  = (p.flags & 4u) != 0u;
    const bool do_read2  = (p.flags & 8u) != 0u;

    float wf[4], rf[4], r1[4], r2[4];
    for (uint s = 0; s < p.num_streams; ++s) {
        wf[s] = 2.0f * fast_sigmoid(p.write_logit[s]);
        rf[s] = 1.0f - p.max_forget * fast_sigmoid(-p.retention_logit[s]);
        r1[s] = fast_sigmoid(p.read1_logit[s]);
        r2[s] = fast_sigmoid(p.read2_logit[s]);
    }

    ulong s_row_base = ulong(row) * ulong(p.num_streams) * ulong(p.dim);
    ulong d_row_base = ulong(row) * ulong(p.dim);

    float sum_sq1 = 0.0f;
    float sum_sq2 = 0.0f;

    // Pass 1: optional in-place stream update + accumulate RMS sums for read1/read2.
    for (uint col = tid; col < p.dim; col += 256u) {
        float upd = 0.0f;
        if (do_write) {
            upd = float(update1[d_row_base + col]);
            if (has_extra) {
                upd += float(update2[d_row_base + col]);
            }
        }
        float mix1 = 0.0f;
        float mix2 = 0.0f;
        for (uint s = 0; s < p.num_streams; ++s) {
            ulong idx = s_row_base + ulong(s) * ulong(p.dim) + ulong(col);
            float x = streams[idx];
            if (do_write) {
                x = fma(upd, wf[s], x * rf[s]);
                streams[idx] = x;
            }
            if (do_read1) {
                mix1 = fma(r1[s], x, mix1);
            }
            if (do_read2) {
                mix2 = fma(r2[s], x, mix2);
            }
        }
        if (do_read1) {
            float m1 = float(bfloat(mix1));
            sum_sq1 = fma(m1, m1, sum_sq1);
        }
        if (do_read2) {
            float m2 = float(bfloat(mix2));
            sum_sq2 = fma(m2, m2, sum_sq2);
        }
    }

    if (!do_read1 && !do_read2) {
        return;
    }

    threadgroup float tg_sq1[8];
    threadgroup float tg_sq2[8];
    sum_sq1 = simd_sum(sum_sq1);
    sum_sq2 = simd_sum(sum_sq2);
    if (lane == 0u) {
        tg_sq1[sg_id] = sum_sq1;
        tg_sq2[sg_id] = sum_sq2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms1 = 0.0f;
    float inv_rms2 = 0.0f;
    if (do_read1) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; ++i) tot += tg_sq1[i];
        inv_rms1 = rsqrt(tot / float(p.dim) + p.eps);
    }
    if (do_read2) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; ++i) tot += tg_sq2[i];
        inv_rms2 = rsqrt(tot / float(p.dim) + p.eps);
    }

    // Pass 2: normalize and store read1 / read2.
    for (uint col = tid; col < p.dim; col += 256u) {
        float mix1 = 0.0f;
        float mix2 = 0.0f;
        for (uint s = 0; s < p.num_streams; ++s) {
            float x = streams[s_row_base + ulong(s) * ulong(p.dim) + ulong(col)];
            if (do_read1) mix1 = fma(r1[s], x, mix1);
            if (do_read2) mix2 = fma(r2[s], x, mix2);
        }
        if (do_read1) {
            float m1 = float(bfloat(mix1));
            out1[d_row_base + col] = bfloat(m1 * inv_rms1 * float(norm1_w[col]));
        }
        if (do_read2) {
            float m2 = float(bfloat(mix2));
            out2[d_row_base + col] = bfloat(m2 * inv_rms2 * float(norm2_w[col]));
        }
    }
}

// ============================================================================
// 3. Standalone RMSNorm (BF16 -> BF16) and LayerNorm (BF16 -> BF16)
// ============================================================================

struct NormParams {
    uint num_tokens;
    uint dim;
    float eps;
};

kernel void ml5_rmsnorm_bf16(
    device const bfloat* x   [[buffer(0)]],
    device const bfloat* w   [[buffer(1)]],
    device bfloat* y         [[buffer(2)]],
    constant NormParams& p   [[buffer(3)]],
    uint row                 [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint sg_id               [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    if (row >= p.num_tokens) return;
    ulong base = ulong(row) * ulong(p.dim);
    float sq = 0.0f;
    for (uint c = tid; c < p.dim; c += 256u) {
        float v = float(x[base + c]);
        sq = fma(v, v, sq);
    }
    threadgroup float tg[8];
    sq = simd_sum(sq);
    if (lane == 0u) tg[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < 8u; ++i) tot += tg[i];
    float inv_rms = rsqrt(tot / float(p.dim) + p.eps);
    for (uint c = tid; c < p.dim; c += 256u) {
        y[base + c] = bfloat(float(x[base + c]) * inv_rms * float(w[c]));
    }
}

kernel void ml5_layernorm_bf16(
    device const bfloat* x   [[buffer(0)]],
    device const bfloat* w   [[buffer(1)]],
    device const bfloat* b   [[buffer(2)]],
    device bfloat* y         [[buffer(3)]],
    constant NormParams& p   [[buffer(4)]],
    uint row                 [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint sg_id               [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    if (row >= p.num_tokens) return;
    ulong base = ulong(row) * ulong(p.dim);
    float sum = 0.0f;
    for (uint c = tid; c < p.dim; c += 256u) {
        sum += float(x[base + c]);
    }
    threadgroup float tg_sum[8];
    threadgroup float tg_var[8];
    sum = simd_sum(sum);
    if (lane == 0u) tg_sum[sg_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sum = 0.0f;
    for (uint i = 0; i < 8u; ++i) tot_sum += tg_sum[i];
    float mean = tot_sum / float(p.dim);

    float var = 0.0f;
    for (uint c = tid; c < p.dim; c += 256u) {
        float d = float(x[base + c]) - mean;
        var = fma(d, d, var);
    }
    var = simd_sum(var);
    if (lane == 0u) tg_var[sg_id] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_var = 0.0f;
    for (uint i = 0; i < 8u; ++i) tot_var += tg_var[i];
    float inv_std = rsqrt(tot_var / float(p.dim) + p.eps);

    for (uint c = tid; c < p.dim; c += 256u) {
        float val = (float(x[base + c]) - mean) * inv_std * float(w[c]) + float(b[c]);
        y[base + c] = bfloat(val);
    }
}

// ============================================================================
// 4. Dense BF16 GEMV (M = 1..7) and Tiled SIMD-Matrix GEMM (M >= 8)
// ============================================================================

struct LinearParams {
    uint m;
    uint n;
    uint k;
    uint x_stride; // elements per row in x
    uint y_stride; // elements per row in y
    uint x_col_offset;
    uint y_col_offset;
};

// High-bandwidth BF16 GEMV: 4 SIMD groups (128 threads) per threadgroup, 4 output rows/TG.
// Grid: (ceil(N / 4), M, 1), TG: (128, 1, 1).
kernel void ml5_gemv_bf16(
    device const bfloat* x   [[buffer(0)]],
    device const bfloat* w   [[buffer(1)]],
    device bfloat* y         [[buffer(2)]],
    constant LinearParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg_id               [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint row_m = tgid.y;
    uint out_n = tgid.x * 4u + sg_id;
    if (row_m >= p.m || out_n >= p.n) return;

    device const bfloat* xr = x + ulong(row_m) * ulong(p.x_stride) + p.x_col_offset;
    device const bfloat* wr = w + ulong(out_n) * ulong(p.k);

    float acc = 0.0f;
    uint k_vec = p.k & ~255u;
    uint idx = lane * 8u;
    for (; idx < k_vec; idx += 256u) {
        bfloat4 x0 = *(device const bfloat4*)(xr + idx);
        bfloat4 x1 = *(device const bfloat4*)(xr + idx + 4u);
        bfloat4 w0 = *(device const bfloat4*)(wr + idx);
        bfloat4 w1 = *(device const bfloat4*)(wr + idx + 4u);
        acc = fma(float(x0.x), float(w0.x), acc);
        acc = fma(float(x0.y), float(w0.y), acc);
        acc = fma(float(x0.z), float(w0.z), acc);
        acc = fma(float(x0.w), float(w0.w), acc);
        acc = fma(float(x1.x), float(w1.x), acc);
        acc = fma(float(x1.y), float(w1.y), acc);
        acc = fma(float(x1.z), float(w1.z), acc);
        acc = fma(float(x1.w), float(w1.w), acc);
    }
    for (uint c = k_vec + lane; c < p.k; c += 32u) {
        acc = fma(float(xr[c]), float(wr[c]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[ulong(row_m) * ulong(p.y_stride) + p.y_col_offset + out_n] = bfloat(acc);
    }
}

// BF16 GEMV -> F32 output (for router logits and LM head logits).
kernel void ml5_gemv_bf16_f32(
    device const bfloat* x   [[buffer(0)]],
    device const bfloat* w   [[buffer(1)]],
    device float* y          [[buffer(2)]],
    constant LinearParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg_id               [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint row_m = tgid.y;
    uint out_n = tgid.x * 4u + sg_id;
    if (row_m >= p.m || out_n >= p.n) return;

    device const bfloat* xr = x + ulong(row_m) * ulong(p.x_stride) + p.x_col_offset;
    device const bfloat* wr = w + ulong(out_n) * ulong(p.k);

    float acc = 0.0f;
    uint k_vec = p.k & ~255u;
    uint idx = lane * 8u;
    for (; idx < k_vec; idx += 256u) {
        bfloat4 x0 = *(device const bfloat4*)(xr + idx);
        bfloat4 x1 = *(device const bfloat4*)(xr + idx + 4u);
        bfloat4 w0 = *(device const bfloat4*)(wr + idx);
        bfloat4 w1 = *(device const bfloat4*)(wr + idx + 4u);
        acc = fma(float(x0.x), float(w0.x), acc);
        acc = fma(float(x0.y), float(w0.y), acc);
        acc = fma(float(x0.z), float(w0.z), acc);
        acc = fma(float(x0.w), float(w0.w), acc);
        acc = fma(float(x1.x), float(w1.x), acc);
        acc = fma(float(x1.y), float(w1.y), acc);
        acc = fma(float(x1.z), float(w1.z), acc);
        acc = fma(float(x1.w), float(w1.w), acc);
    }
    for (uint c = k_vec + lane; c < p.k; c += 32u) {
        acc = fma(float(xr[c]), float(wr[c]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[ulong(row_m) * ulong(p.y_stride) + p.y_col_offset + out_n] = acc;
    }
}

// Tiled SIMD-group hardware matrix GEMM for prefill: Y[M, N] = X[M, K] @ W[N, K]^T.
// Tile: BM=32, BN=32, BK=32; 4 SIMD groups (128 threads), 2x2 grid of 16x16 per SG.
// Grid: (ceil(N/32), ceil(M/32), 1), TG: (128, 1, 1).
kernel void ml5_gemm_bf16(
    device const bfloat* x   [[buffer(0)]],
    device const bfloat* w   [[buffer(1)]],
    device bfloat* y         [[buffer(2)]],
    constant LinearParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint sg_id               [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 32u;

    // Pad stride by 4 floats to avoid bank conflicts in threadgroup memory.
    threadgroup float As[32][36];
    threadgroup float Bs[32][36]; // stored transposed: Bs[k][n]

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2u; ++i) {
        for (uint j = 0; j < 2u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint sg_m = (sg_id / 2u) * 16u;
    uint sg_n = (sg_id % 2u) * 16u;

    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
        // 128 threads load 32x32 = 1024 elements -> 8 elements per thread.
        for (uint t = tid; t < 1024u; t += 128u) {
            uint lm = t >> 5;
            uint lk = t & 31u;
            uint gm = m0 + lm;
            uint gk = k0 + lk;
            As[lm][lk] = (gm < p.m && gk < p.k)
                ? float(x[ulong(gm) * ulong(p.x_stride) + p.x_col_offset + gk])
                : 0.0f;

            uint ln = t >> 5;
            uint gn = n0 + ln;
            Bs[lk][ln] = (gn < p.n && gk < p.k)
                ? float(w[ulong(gn) * ulong(p.k) + gk])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[sg_m + 0u][kk], 36);
            simdgroup_load(a1, &As[sg_m + 8u][kk], 36);
            simdgroup_load(b0, &Bs[kk][sg_n + 0u], 36);
            simdgroup_load(b1, &Bs[kk][sg_n + 8u], 36);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage through As (reused as 32x36 output tile) to safely handle arbitrary M/N bounds.
    simdgroup_store(acc[0][0], &As[sg_m + 0u][sg_n + 0u], 36);
    simdgroup_store(acc[0][1], &As[sg_m + 0u][sg_n + 8u], 36);
    simdgroup_store(acc[1][0], &As[sg_m + 8u][sg_n + 0u], 36);
    simdgroup_store(acc[1][1], &As[sg_m + 8u][sg_n + 8u], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = tid; t < 1024u; t += 128u) {
        uint lm = t >> 5;
        uint ln = t & 31u;
        uint gm = m0 + lm;
        uint gn = n0 + ln;
        if (gm < p.m && gn < p.n) {
            y[ulong(gm) * ulong(p.y_stride) + p.y_col_offset + gn] = bfloat(As[lm][ln]);
        }
    }
}

// ============================================================================
// 4b. Dense OCP MXFP8 (FP8 E4M3FN + UE8M0 per-32) GEMV and Tiled SIMD GEMM
// ============================================================================

// High-bandwidth MXFP8 GEMV: 4 SIMD groups (128 threads) per threadgroup, 4 output rows/TG.
// Grid: (ceil(N / 4), M, 1), TG: (128, 1, 1). Requires K multiple of 32.
kernel void ml5_gemv_mxfp8(
    device const bfloat* x   [[buffer(0)]],
    device const uchar* w_q  [[buffer(1)]],
    device const uchar* w_s  [[buffer(2)]],
    device bfloat* y         [[buffer(3)]],
    constant LinearParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg_id               [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint row_m = tgid.y;
    uint out_n = tgid.x * 4u + sg_id;
    if (row_m >= p.m || out_n >= p.n) return;

    uint n_blocks = p.k >> 5;
    device const bfloat* xr = x + ulong(row_m) * ulong(p.x_stride) + p.x_col_offset;
    device const uchar* qr = w_q + ulong(out_n) * ulong(p.k);
    device const uchar* sr = w_s + ulong(out_n) * ulong(n_blocks);

    uint lane_blk = lane >> 3;           // 0..3
    uint lane_off = (lane & 7u) * 4u;    // 0, 4, ..., 28

    float acc = 0.0f;
    uint b0 = 0u;
    for (; b0 + 4u <= n_blocks; b0 += 4u) {
        uint b = b0 + lane_blk;
        float sc = e8m0_to_float(sr[b]);
        uint elem = b * 32u + lane_off;
        uchar4 qv = *(device const uchar4*)(qr + elem);
        bfloat4 xv = *(device const bfloat4*)(xr + elem);
        float sub = fma(fp8_e4m3_to_float(qv.x), float(xv.x),
                    fma(fp8_e4m3_to_float(qv.y), float(xv.y),
                    fma(fp8_e4m3_to_float(qv.z), float(xv.z),
                        fp8_e4m3_to_float(qv.w) * float(xv.w))));
        acc = fma(sub, sc, acc);
    }
    for (uint b = b0; b < n_blocks; ++b) {
        float sc = e8m0_to_float(sr[b]);
        uint elem = b * 32u + lane;
        acc = fma(fp8_e4m3_to_float(qr[elem]) * float(xr[elem]), sc, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[ulong(row_m) * ulong(p.y_stride) + p.y_col_offset + out_n] = bfloat(acc);
    }
}

// MXFP8 GEMV -> F32 output (for LM head and router when MXFP8 dense is active).
kernel void ml5_gemv_mxfp8_f32(
    device const bfloat* x   [[buffer(0)]],
    device const uchar* w_q  [[buffer(1)]],
    device const uchar* w_s  [[buffer(2)]],
    device float* y          [[buffer(3)]],
    constant LinearParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg_id               [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint row_m = tgid.y;
    uint out_n = tgid.x * 4u + sg_id;
    if (row_m >= p.m || out_n >= p.n) return;

    uint n_blocks = p.k >> 5;
    device const bfloat* xr = x + ulong(row_m) * ulong(p.x_stride) + p.x_col_offset;
    device const uchar* qr = w_q + ulong(out_n) * ulong(p.k);
    device const uchar* sr = w_s + ulong(out_n) * ulong(n_blocks);

    uint lane_blk = lane >> 3;
    uint lane_off = (lane & 7u) * 4u;

    float acc = 0.0f;
    uint b0 = 0u;
    for (; b0 + 4u <= n_blocks; b0 += 4u) {
        uint b = b0 + lane_blk;
        float sc = e8m0_to_float(sr[b]);
        uint elem = b * 32u + lane_off;
        uchar4 qv = *(device const uchar4*)(qr + elem);
        bfloat4 xv = *(device const bfloat4*)(xr + elem);
        float sub = fma(fp8_e4m3_to_float(qv.x), float(xv.x),
                    fma(fp8_e4m3_to_float(qv.y), float(xv.y),
                    fma(fp8_e4m3_to_float(qv.z), float(xv.z),
                        fp8_e4m3_to_float(qv.w) * float(xv.w))));
        acc = fma(sub, sc, acc);
    }
    for (uint b = b0; b < n_blocks; ++b) {
        float sc = e8m0_to_float(sr[b]);
        uint elem = b * 32u + lane;
        acc = fma(fp8_e4m3_to_float(qr[elem]) * float(xr[elem]), sc, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[ulong(row_m) * ulong(p.y_stride) + p.y_col_offset + out_n] = acc;
    }
}

// Tiled SIMD-group hardware matrix GEMM for MXFP8 prefill: Y[M, N] = X[M, K] @ dequant(W_q, W_s)^T.
// Grid: (ceil(N/32), ceil(M/32), 1), TG: (128, 1, 1).
kernel void ml5_gemm_mxfp8(
    device const bfloat* x   [[buffer(0)]],
    device const uchar* w_q  [[buffer(1)]],
    device const uchar* w_s  [[buffer(2)]],
    device bfloat* y         [[buffer(3)]],
    constant LinearParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint sg_id               [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 32u;
    uint n_blocks = p.k >> 5;

    threadgroup float As[32][36];
    threadgroup float Bs[32][36];

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2u; ++i) {
        for (uint j = 0; j < 2u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint sg_m = (sg_id / 2u) * 16u;
    uint sg_n = (sg_id % 2u) * 16u;

    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
        uint blk = k0 >> 5;
        for (uint t = tid; t < 1024u; t += 128u) {
            uint lm = t >> 5;
            uint lk = t & 31u;
            uint gm = m0 + lm;
            uint gk = k0 + lk;
            As[lm][lk] = (gm < p.m && gk < p.k)
                ? float(x[ulong(gm) * ulong(p.x_stride) + p.x_col_offset + gk])
                : 0.0f;

            uint ln = t >> 5;
            uint gn = n0 + ln;
            if (gn < p.n && gk < p.k) {
                float sc = e8m0_to_float(w_s[ulong(gn) * ulong(n_blocks) + blk]);
                Bs[lk][ln] = fp8_e4m3_to_float(w_q[ulong(gn) * ulong(p.k) + gk]) * sc;
            } else {
                Bs[lk][ln] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[sg_m + 0u][kk], 36);
            simdgroup_load(a1, &As[sg_m + 8u][kk], 36);
            simdgroup_load(b0, &Bs[kk][sg_n + 0u], 36);
            simdgroup_load(b1, &Bs[kk][sg_n + 8u], 36);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &As[sg_m + 0u][sg_n + 0u], 36);
    simdgroup_store(acc[0][1], &As[sg_m + 0u][sg_n + 8u], 36);
    simdgroup_store(acc[1][0], &As[sg_m + 8u][sg_n + 0u], 36);
    simdgroup_store(acc[1][1], &As[sg_m + 8u][sg_n + 8u], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = tid; t < 1024u; t += 128u) {
        uint lm = t >> 5;
        uint ln = t & 31u;
        uint gm = m0 + lm;
        uint gn = n0 + ln;
        if (gm < p.m && gn < p.n) {
            y[ulong(gm) * ulong(p.y_stride) + p.y_col_offset + gn] = bfloat(As[lm][ln]);
        }
    }
}

// ============================================================================
// 5. GDP Linear Attention: Causal Conv1d + SiLU, 3-Householder Recurrence, Mamba2 Norm
// ============================================================================

struct GdpConvParams {
    uint num_tokens;
    uint conv_dim;     // 16896 = 3072 + 9216 + 4608
    uint qkv_stride;   // 18432 = conv_dim + 1536 (includes wo_gate)
};

// Causal depthwise conv1d (kernel_size=4, no bias) + SiLU over `num_tokens` sequentially
// per channel. Updates `conv_state[conv_dim, 3]` in place.
// Grid: (ceil(conv_dim / 256), 1, 1), TG: (256, 1, 1).
kernel void ml5_gdp_conv1d_silu(
    device bfloat* qkv_gate          [[buffer(0)]],
    device float* conv_state         [[buffer(1)]],
    device const bfloat* conv_weight [[buffer(2)]],
    constant GdpConvParams& p        [[buffer(3)]],
    uint c                           [[thread_position_in_grid]]
) {
    if (c >= p.conv_dim) return;
    ulong w_base = ulong(c) * 4ul;
    float w0 = float(conv_weight[w_base + 0ul]);
    float w1 = float(conv_weight[w_base + 1ul]);
    float w2 = float(conv_weight[w_base + 2ul]);
    float w3 = float(conv_weight[w_base + 3ul]);

    ulong s_base = ulong(c) * 3ul;
    float s0 = conv_state[s_base + 0ul];
    float s1 = conv_state[s_base + 1ul];
    float s2 = conv_state[s_base + 2ul];

    for (uint t = 0; t < p.num_tokens; ++t) {
        ulong idx = ulong(t) * ulong(p.qkv_stride) + ulong(c);
        float x = float(qkv_gate[idx]);
        float y = fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3)));
        s0 = s1;
        s1 = s2;
        s2 = x;
        qkv_gate[idx] = bfloat(fast_silu(y));
    }

    conv_state[s_base + 0ul] = s0;
    conv_state[s_base + 1ul] = s1;
    conv_state[s_base + 2ul] = s2;
}

struct GdpRecurrenceParams {
    uint num_tokens;
    uint n_heads;          // 24
    uint qk_head_dim;      // 128
    uint v_head_dim;       // 64
    uint num_householder;  // 3
    uint qkv_stride;       // 18432
    uint decay_beta_stride;// 96
    float q_scale;         // 1 / sqrt(128)
};

// Register-resident FP32 state recurrence for Gated DeltaProduct (head_k=128, head_v=64, H=3).
// Grid: (n_heads=24, 1, 1), TG: (128, 1, 1) = 4 SIMD groups x 32 lanes.
kernel void ml5_gdp_delta_householder3(
    device const bfloat* qkv_gate    [[buffer(0)]],
    device const bfloat* decay_beta  [[buffer(1)]],
    device const float* a_log        [[buffer(2)]],
    device const float* dt_bias      [[buffer(3)]],
    device float* ssm_state          [[buffer(4)]], // [24, 64, 128]
    device bfloat* out               [[buffer(5)]], // [T, 24 * 64]
    constant GdpRecurrenceParams& p  [[buffer(6)]],
    uint head                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    if (head >= p.n_heads) return;

    const uint q_dim = p.n_heads * p.qk_head_dim;
    const uint k_dim = p.n_heads * p.num_householder * p.qk_head_dim;
    const uint out_dim = p.n_heads * p.v_head_dim;

    // Load 16 V-rows x 4 K-cols per thread into registers (64 floats/thread).
    device float4* state_head = (device float4*)(ssm_state + ulong(head) * 64ul * 128ul);
    float4 s_reg[16];
    for (uint r = 0; r < 16u; ++r) {
        uint v_row = sg_id + r * 4u;
        s_reg[r] = state_head[v_row * 32u + lane];
    }

    float a_val = exp(a_log[head]);
    float dt_b = dt_bias[head];

    threadgroup float tg_q[128];
    threadgroup float tg_k[3][128];
    threadgroup float tg_v[3][64];
    threadgroup float tg_q_sq[4];
    threadgroup float tg_k_sq[3][4];

    for (uint t = 0; t < p.num_tokens; ++t) {
        device const bfloat* row_qkv = qkv_gate + ulong(t) * ulong(p.qkv_stride);
        device const bfloat* row_db  = decay_beta + ulong(t) * ulong(p.decay_beta_stride);

        // Cooperatively compute squared norms for q and all 3 k vectors before a single barrier.
        float q_elem = float(row_qkv[head * 128u + tid]);
        float q_sq = simd_sum(q_elem * q_elem);
        if (lane == 0u) tg_q_sq[sg_id] = q_sq;

        float k_elem[3];
        for (uint j = 0; j < 3u; ++j) {
            k_elem[j] = float(row_qkv[q_dim + (head * 3u + j) * 128u + tid]);
            float k_sq = simd_sum(k_elem[j] * k_elem[j]);
            if (lane == 0u) tg_k_sq[j][sg_id] = k_sq;
            if (tid < 64u) {
                tg_v[j][tid] = float(row_qkv[q_dim + k_dim + (head * 3u + j) * 64u + tid]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q_tot = tg_q_sq[0] + tg_q_sq[1] + tg_q_sq[2] + tg_q_sq[3];
        tg_q[tid] = q_elem * rsqrt(q_tot + 1e-6f) * p.q_scale;
        for (uint j = 0; j < 3u; ++j) {
            float k_tot = tg_k_sq[j][0] + tg_k_sq[j][1] + tg_k_sq[j][2] + tg_k_sq[j][3];
            tg_k[j][tid] = k_elem[j] * rsqrt(k_tot + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float decay_logit = float(row_db[head]);
        float g = exp(-a_val * safe_softplus(decay_logit + dt_b));

        float beta0 = fast_sigmoid(float(row_db[p.n_heads + head * 3u + 0u]));
        float beta1 = fast_sigmoid(float(row_db[p.n_heads + head * 3u + 1u]));
        float beta2 = fast_sigmoid(float(row_db[p.n_heads + head * 3u + 2u]));

        float4 k0 = *(threadgroup float4*)(&tg_k[0][lane * 4u]);
        float4 k1 = *(threadgroup float4*)(&tg_k[1][lane * 4u]);
        float4 k2 = *(threadgroup float4*)(&tg_k[2][lane * 4u]);
        float4 qv = *(threadgroup float4*)(&tg_q[lane * 4u]);

        for (uint r = 0; r < 16u; ++r) {
            uint v_row = sg_id + r * 4u;
            float4 s = s_reg[r] * g;

            // Householder update 0
            float d0 = simd_sum(s.x * k0.x + s.y * k0.y + s.z * k0.z + s.w * k0.w);
            s += (beta0 * (tg_v[0][v_row] - d0)) * k0;

            // Householder update 1
            float d1 = simd_sum(s.x * k1.x + s.y * k1.y + s.z * k1.z + s.w * k1.w);
            s += (beta1 * (tg_v[1][v_row] - d1)) * k1;

            // Householder update 2
            float d2 = simd_sum(s.x * k2.x + s.y * k2.y + s.z * k2.z + s.w * k2.w);
            s += (beta2 * (tg_v[2][v_row] - d2)) * k2;

            s_reg[r] = s;

            float y_val = simd_sum(s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w);
            if (lane == 0u) {
                out[ulong(t) * ulong(out_dim) + head * 64u + v_row] = bfloat(y_val);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write final state back to global memory once.
    for (uint r = 0; r < 16u; ++r) {
        uint v_row = sg_id + r * 4u;
        state_head[v_row * 32u + lane] = s_reg[r];
    }
}

struct GdpGatedNormParams {
    uint num_tokens;
    uint n_heads;     // 24
    uint head_v_dim;  // 64
    uint gate_stride; // 18432
    uint gate_offset; // 16896
    float eps;
};

// Mamba-2 gated RMSNorm (`norm_before_gate = false`, group_size = 64):
// y = RMSNorm_64(out * silu(gate), eps) * weight.
// Grid: (n_heads, num_tokens, 1), TG: (32, 1, 1).
kernel void ml5_gdp_mamba2_gated_rmsnorm(
    device bfloat* out               [[buffer(0)]], // in-place [T, 1536]
    device const bfloat* qkv_gate    [[buffer(1)]],
    device const bfloat* norm_w      [[buffer(2)]], // [1536]
    constant GdpGatedNormParams& p   [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint row = tgid.y;
    if (head >= p.n_heads || row >= p.num_tokens) return;

    uint dim = p.n_heads * p.head_v_dim;
    ulong o_base = ulong(row) * ulong(dim) + ulong(head) * ulong(p.head_v_dim);
    ulong g_base = ulong(row) * ulong(p.gate_stride) + ulong(p.gate_offset) + ulong(head) * ulong(p.head_v_dim);
    ulong w_base = ulong(head) * ulong(p.head_v_dim);

    uint i0 = lane * 2u;
    uint i1 = i0 + 1u;
    float x0 = float(out[o_base + i0]) * fast_silu(float(qkv_gate[g_base + i0]));
    float x1 = float(out[o_base + i1]) * fast_silu(float(qkv_gate[g_base + i1]));

    float sq = simd_sum(x0 * x0 + x1 * x1);
    float inv_rms = rsqrt(sq / float(p.head_v_dim) + p.eps);

    out[o_base + i0] = bfloat(x0 * inv_rms * float(norm_w[w_base + i0]));
    out[o_base + i1] = bfloat(x1 * inv_rms * float(norm_w[w_base + i1]));
}

// ============================================================================
// 6. DSA Sparse MQA Attention + Lightning Indexer
// ============================================================================

struct DsaCacheAppendParams {
    uint num_tokens;
    uint start_pos;
    uint head_dim;      // 256
    uint qkv_stride;    // 4608 = 4096 + 256 + 256
    uint k_offset;      // 4096
    uint v_offset;      // 4352
};

// Copies newly projected K and V rows into the layer's contiguous KV cache.
// Grid: (ceil(256 / 256), num_tokens, 1), TG: (256, 1, 1).
kernel void ml5_dsa_kv_append(
    device const bfloat* qkv         [[buffer(0)]],
    device bfloat* k_cache           [[buffer(1)]],
    device bfloat* v_cache           [[buffer(2)]],
    constant DsaCacheAppendParams& p [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.head_dim || t >= p.num_tokens) return;
    ulong src = ulong(t) * ulong(p.qkv_stride);
    ulong dst = ulong(p.start_pos + t) * ulong(p.head_dim) + ulong(d);
    k_cache[dst] = qkv[src + p.k_offset + d];
    v_cache[dst] = qkv[src + p.v_offset + d];
}

struct DsaIdxAppendParams {
    uint num_tokens;
    uint start_pos;
    uint idx_dim;       // 128
    uint kw_stride;     // 132 = 128 + 4
    float eps;
};

// LayerNorms indexer K [T, 128] and writes it into `idx_k_cache[start_pos + t, 128]`.
// Grid: (num_tokens, 1, 1), TG: (128, 1, 1).
kernel void ml5_dsa_idx_k_norm_append(
    device const bfloat* kw          [[buffer(0)]],
    device const bfloat* k_norm_w    [[buffer(1)]],
    device const bfloat* k_norm_b    [[buffer(2)]],
    device bfloat* idx_k_cache       [[buffer(3)]],
    constant DsaIdxAppendParams& p   [[buffer(4)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    if (row >= p.num_tokens) return;
    float x = float(kw[ulong(row) * ulong(p.kw_stride) + tid]);
    threadgroup float tg_s[4];
    threadgroup float tg_v[4];
    float s = simd_sum(x);
    if (lane == 0u) tg_s[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (tg_s[0] + tg_s[1] + tg_s[2] + tg_s[3]) / float(p.idx_dim);
    float d = x - mean;
    float v = simd_sum(d * d);
    if (lane == 0u) tg_v[sg_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = rsqrt((tg_v[0] + tg_v[1] + tg_v[2] + tg_v[3]) / float(p.idx_dim) + p.eps);
    float y = d * inv_std * float(k_norm_w[tid]) + float(k_norm_b[tid]);
    idx_k_cache[ulong(p.start_pos + row) * ulong(p.idx_dim) + tid] = bfloat(y);
}

struct DsaIndexerScoreParams {
    uint num_tokens;
    uint start_pos;
    uint idx_heads;     // 4
    uint idx_dim;       // 128
    uint kw_stride;     // 132
    uint score_stride;  // max_kv_len (aligned)
    float weights_scale;// rsqrt(128) * rsqrt(4)
};

// Computes lightning indexer scores for every query row `t` against every causal key `k_pos <= start_pos + t`.
// Grid: (ceil(max_pos / 32), num_tokens, 1), TG: (128, 1, 1) (4 SIMD groups, each handles 1 k_pos per step).
kernel void ml5_dsa_indexer_scores(
    device const bfloat* q_idx       [[buffer(0)]], // [T, 4 * 128]
    device const bfloat* kw          [[buffer(1)]], // [T, 132], weights at +128
    device const bfloat* idx_k_cache [[buffer(2)]], // [cap, 128]
    device float* scores             [[buffer(3)]], // [T, score_stride]
    constant DsaIndexerScoreParams& p [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint row = tgid.y;
    uint k_pos = tgid.x * 4u + sg_id;
    if (row >= p.num_tokens) return;
    uint q_pos = p.start_pos + row;
    if (k_pos > q_pos) return;

    if (k_pos == q_pos) {
        if (lane == 0u) {
            scores[ulong(row) * ulong(p.score_stride) + k_pos] = 3.402823e38f;
        }
        return;
    }

    device const bfloat* kc = idx_k_cache + ulong(k_pos) * 128ul;
    bfloat4 kv = *(device const bfloat4*)(kc + lane * 4u);
    float4 kf = float4(float(kv.x), float(kv.y), float(kv.z), float(kv.w));

    device const bfloat* qr = q_idx + ulong(row) * 512ul;
    device const bfloat* wr = kw + ulong(row) * ulong(p.kw_stride) + 128ul;

    float total = 0.0f;
    for (uint h = 0; h < 4u; ++h) {
        bfloat4 qv = *(device const bfloat4*)(qr + h * 128u + lane * 4u);
        float dot = simd_sum(
            float(qv.x) * kf.x + float(qv.y) * kf.y + float(qv.z) * kf.z + float(qv.w) * kf.w
        );
        float w = float(wr[h]) * p.weights_scale;
        total += w * max(0.0f, dot);
    }
    if (lane == 0u) {
        scores[ulong(row) * ulong(p.score_stride) + k_pos] = total;
    }
}

struct DsaTopkParams {
    uint num_tokens;
    uint start_pos;
    uint topk;          // 2048
    uint score_stride;
};

inline uint float_to_ordered_u32(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Exact GPU top-k selection via 32-bit monotonic float bit binary search + parallel compaction.
// Only needed when `start_pos + row >= topk`.
// Grid: (num_tokens, 1, 1), TG: (256, 1, 1).
kernel void ml5_dsa_indexer_topk(
    device const float* scores       [[buffer(0)]],
    device uint* topk_indices        [[buffer(1)]], // [T, topk]
    constant DsaTopkParams& p        [[buffer(2)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    if (row >= p.num_tokens) return;
    uint n_keys = p.start_pos + row + 1u;
    if (n_keys <= p.topk) return;

    device const float* row_scores = scores + ulong(row) * ulong(p.score_stride);
    device uint* out_ids = topk_indices + ulong(row) * ulong(p.topk);

    threadgroup uint tg_cnt[8];
    threadgroup atomic_uint out_cursor;

    // Binary search for the largest 32-bit ordered threshold `lo` with count(score >= lo) >= topk.
    uint lo = 0u;
    uint hi = 0xFFFFFFFFu;
    while (lo < hi) {
        uint mid = lo + ((hi - lo) >> 1) + 1u;
        uint local_c = 0u;
        for (uint k = tid; k < n_keys; k += 256u) {
            if (float_to_ordered_u32(row_scores[k]) >= mid) {
                local_c += 1u;
            }
        }
        uint s = simd_sum(local_c);
        if (lane == 0u) tg_cnt[sg_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint total = 0u;
        for (uint i = 0; i < 8u; ++i) total += tg_cnt[i];
        if (total >= p.topk) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        atomic_store_explicit(&out_cursor, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Emit strictly greater than threshold first.
    for (uint k = tid; k < n_keys; k += 256u) {
        if (float_to_ordered_u32(row_scores[k]) > lo) {
            uint pos = atomic_fetch_add_explicit(&out_cursor, 1u, memory_order_relaxed);
            if (pos < p.topk) {
                out_ids[pos] = k;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fill remaining slots with ties equal to threshold.
    for (uint k = tid; k < n_keys; k += 256u) {
        if (float_to_ordered_u32(row_scores[k]) == lo) {
            uint pos = atomic_fetch_add_explicit(&out_cursor, 1u, memory_order_relaxed);
            if (pos < p.topk) {
                out_ids[pos] = k;
            }
        }
    }
}

struct DsaAttnParams {
    uint num_tokens;
    uint start_pos;
    uint n_heads;       // 16
    uint head_dim;      // 256
    uint qkv_stride;    // 4608
    uint topk;          // 2048
    float scale;        // 1 / sqrt(256) = 0.0625
};

// Online FlashAttention-style MQA (16 Q heads, 1 KV head, head_dim = 256).
// Uses exact dense causal range [0..=q_pos] when q_pos < topk, and sparse `topk_indices` otherwise.
// Grid: (n_heads=16, num_tokens, 1), TG: (128, 1, 1) = 4 SIMD groups splitting keys.
kernel void ml5_dsa_mqa_attention(
    device const bfloat* qkv         [[buffer(0)]],
    device const bfloat* k_cache     [[buffer(1)]],
    device const bfloat* v_cache     [[buffer(2)]],
    device const uint* topk_indices  [[buffer(3)]],
    device bfloat* out               [[buffer(4)]], // [T, 16 * 256]
    constant DsaAttnParams& p        [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint row = tgid.y;
    if (head >= p.n_heads || row >= p.num_tokens) return;

    uint q_pos = p.start_pos + row;
    bool use_sparse = (q_pos >= p.topk);
    uint n_attend = use_sparse ? p.topk : (q_pos + 1u);
    device const uint* row_topk = topk_indices + ulong(row) * ulong(p.topk);

    // Load Q[row, head, 0..256]: each lane owns 8 contiguous elements (2 x bfloat4).
    device const bfloat* qp = qkv + ulong(row) * ulong(p.qkv_stride) + ulong(head) * 256ul;
    bfloat4 q0_b = *(device const bfloat4*)(qp + lane * 8u);
    bfloat4 q1_b = *(device const bfloat4*)(qp + lane * 8u + 4u);
    float4 q0 = float4(float(q0_b.x), float(q0_b.y), float(q0_b.z), float(q0_b.w)) * p.scale;
    float4 q1 = float4(float(q1_b.x), float(q1_b.y), float(q1_b.z), float(q1_b.w)) * p.scale;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    for (uint idx = sg_id; idx < n_attend; idx += 4u) {
        uint k_pos = use_sparse ? row_topk[idx] : idx;
        device const bfloat* kp = k_cache + ulong(k_pos) * 256ul;
        bfloat4 k0_b = *(device const bfloat4*)(kp + lane * 8u);
        bfloat4 k1_b = *(device const bfloat4*)(kp + lane * 8u + 4u);

        float dot = q0.x * float(k0_b.x) + q0.y * float(k0_b.y) + q0.z * float(k0_b.z) + q0.w * float(k0_b.w)
                  + q1.x * float(k1_b.x) + q1.y * float(k1_b.y) + q1.z * float(k1_b.z) + q1.w * float(k1_b.w);
        float score = simd_sum(dot);

        float new_m = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_m);
        float beta = exp(score - new_m);

        device const bfloat* vp = v_cache + ulong(k_pos) * 256ul;
        bfloat4 v0_b = *(device const bfloat4*)(vp + lane * 8u);
        bfloat4 v1_b = *(device const bfloat4*)(vp + lane * 8u + 4u);
        float4 v0 = float4(float(v0_b.x), float(v0_b.y), float(v0_b.z), float(v0_b.w));
        float4 v1 = float4(float(v1_b.x), float(v1_b.y), float(v1_b.z), float(v1_b.w));

        acc0 = acc0 * alpha + v0 * beta;
        acc1 = acc1 * alpha + v1 * beta;
        l_sum = l_sum * alpha + beta;
        m_max = new_m;
    }

    // Merge the 4 SIMD groups' partial (m_max, l_sum, acc) in threadgroup memory.
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4][256];

    if (lane == 0u) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    *(threadgroup float4*)(&tg_o[sg_id][lane * 8u]) = acc0;
    *(threadgroup float4*)(&tg_o[sg_id][lane * 8u + 4u]) = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float g_m = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float g_l = 0.0f;
        float4 g_o0 = float4(0.0f);
        float4 g_o1 = float4(0.0f);
        for (uint s = 0; s < 4u; ++s) {
            if (tg_l[s] > 0.0f) {
                float w = exp(tg_m[s] - g_m);
                g_l += tg_l[s] * w;
                g_o0 += (*(threadgroup float4*)(&tg_o[s][lane * 8u])) * w;
                g_o1 += (*(threadgroup float4*)(&tg_o[s][lane * 8u + 4u])) * w;
            }
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        g_o0 *= inv_l;
        g_o1 *= inv_l;

        device bfloat* op = out + ulong(row) * ulong(p.n_heads) * 256ul + ulong(head) * 256ul;
        *(device bfloat4*)(op + lane * 8u) = bfloat4(bfloat(g_o0.x), bfloat(g_o0.y), bfloat(g_o0.z), bfloat(g_o0.w));
        *(device bfloat4*)(op + lane * 8u + 4u) = bfloat4(bfloat(g_o1.x), bfloat(g_o1.y), bfloat(g_o1.z), bfloat(g_o1.w));
    }
}

// ============================================================================
// 7. Clamped Squared-ReLU & Shortcut Latent MXFP4 MoE
// ============================================================================

struct ClampedRelu2Params {
    uint num_elements;
    float clamp_scale;
    float inv_clamp_scale;
};

kernel void ml5_clamped_relu2_inplace(
    device bfloat* x                [[buffer(0)]],
    constant ClampedRelu2Params& p  [[buffer(1)]],
    uint idx                        [[thread_position_in_grid]]
) {
    if (idx >= p.num_elements) return;
    x[idx] = apply_clamped_relu2(float(x[idx]), p.clamp_scale, p.inv_clamp_scale);
}

struct RouterTopkParams {
    uint num_tokens;
    uint num_experts;   // 512
    uint topk;          // 10
    uint bias_on_logits;// 0 = score space (default for Nano), 1 = logit space
    float routed_scale; // 3.16
};

// Sigmoid + load-balancing bias top-k routing (1 threadgroup of 128 threads per token).
// Grid: (num_tokens, 1, 1), TG: (128, 1, 1).
kernel void ml5_moe_sigmoid_bias_topk(
    device const float* logits      [[buffer(0)]], // [T, 512]
    device const float* biases      [[buffer(1)]], // [512]
    device uint* topk_ids           [[buffer(2)]], // [T, 10]
    device float* topk_weights      [[buffer(3)]], // [T, 10]
    constant RouterTopkParams& p    [[buffer(4)]],
    uint row                        [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    if (row >= p.num_tokens) return;
    threadgroup float tg_keys[512];
    threadgroup float tg_scores[512];

    device const float* rl = logits + ulong(row) * ulong(p.num_experts);
    for (uint e = tid; e < p.num_experts; e += 128u) {
        float l = rl[e];
        float sc = fast_sigmoid(l);
        float b = biases[e];
        tg_scores[e] = sc;
        tg_keys[e] = (p.bias_on_logits != 0u) ? (l + b) : (sc + b);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 512 experts, top-10: serial selection on lane 0 takes < 1 us and guarantees exact tie-breaking
    // (lower expert ID wins on ties, matching `moe.py:78`).
    if (tid == 0u) {
        uint chosen[16];
        float w_sum = 0.0f;
        for (uint k = 0; k < p.topk; ++k) {
            float best_key = -INFINITY;
            uint best_e = 0u;
            for (uint e = 0; e < p.num_experts; ++e) {
                float v = tg_keys[e];
                if (v > best_key) {
                    best_key = v;
                    best_e = e;
                }
            }
            chosen[k] = best_e;
            tg_keys[best_e] = -INFINITY;
            w_sum += tg_scores[best_e];
        }
        float inv_sum = (w_sum > 0.0f) ? (p.routed_scale / w_sum) : 0.0f;
        device uint* out_i = topk_ids + ulong(row) * ulong(p.topk);
        device float* out_w = topk_weights + ulong(row) * ulong(p.topk);
        for (uint k = 0; k < p.topk; ++k) {
            uint e = chosen[k];
            out_i[k] = e;
            out_w[k] = tg_scores[e] * inv_sum;
        }
    }
}

struct MoeMxfp4W1Params {
    uint num_tokens;
    uint topk;             // 10
    uint latent_dim;       // 768 (multiple of 64)
    uint hidden_dim;       // 4096
    float clamp_scale;     // 16.0
    float inv_clamp_scale; // 1 / 16.0
};

// Fused OCP MXFP4 routed expert W1 + clamped squared-ReLU:
// w1_q: [512, 4096, 384] U8, w1_s: [512, 4096, 24] U8 E8M0 (32 elements per block).
// Grid: (ceil(4096 / 4), topk=10, num_tokens), TG: (128, 1, 1) = 4 SIMD groups (1 row/SG).
kernel void ml5_moe_mxfp4_w1_act(
    device const bfloat* latent_in  [[buffer(0)]], // [T, 768]
    device const uint* topk_ids     [[buffer(1)]], // [T, 10]
    device const uchar* w1_q        [[buffer(2)]], // [512, hidden, latent/2]
    device const uchar* w1_s        [[buffer(3)]], // [512, hidden, latent/32]
    device bfloat* expert_hidden    [[buffer(4)]], // [T, 10, 4096]
    constant MoeMxfp4W1Params& p    [[buffer(5)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint out_n = tgid.x * 4u + sg_id;
    uint slot = tgid.y;
    uint row = tgid.z;
    if (out_n >= p.hidden_dim || slot >= p.topk || row >= p.num_tokens) return;

    uint expert_id = topk_ids[ulong(row) * ulong(p.topk) + ulong(slot)];
    uint n_blocks = p.latent_dim >> 5;   // 24
    uint row_q_bytes = p.latent_dim >> 1; // 384

    ulong expert_row = ulong(expert_id) * ulong(p.hidden_dim) + ulong(out_n);
    device const uchar* q_ptr = w1_q + expert_row * ulong(row_q_bytes);
    device const uchar* s_ptr = w1_s + expert_row * ulong(n_blocks);
    device const bfloat* x_ptr = latent_in + ulong(row) * ulong(p.latent_dim);

    // Each iteration processes 4 blocks = 128 elements (64 bytes of q):
    // 32 lanes, each lane reads 2 bytes (4 nibbles) from block `(lane >> 3)`.
    uint lane_blk = lane >> 3;           // 0..3
    uint lane_in_blk = (lane & 7u) * 2u; // 0, 2, ..., 14 bytes inside 16-byte block
    uint lane_x_off = (lane & 7u) * 4u;  // 0, 4, ..., 28 elements inside 32-elem block

    float acc = 0.0f;
    for (uint b0 = 0; b0 < n_blocks; b0 += 4u) {
        uint b = b0 + lane_blk;
        float sc = e8m0_to_float(s_ptr[b]);
        uint q_off = b * 16u + lane_in_blk;
        uchar byte0 = q_ptr[q_off];
        uchar byte1 = q_ptr[q_off + 1u];

        bfloat4 xv = *(device const bfloat4*)(x_ptr + b * 32u + lane_x_off);
        float sub = fma(E2M1_LUT[byte0 & 0xFu], float(xv.x),
                    fma(E2M1_LUT[byte0 >> 4],   float(xv.y),
                    fma(E2M1_LUT[byte1 & 0xFu], float(xv.z),
                        E2M1_LUT[byte1 >> 4]  * float(xv.w))));
        acc = fma(sub, sc, acc);
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        ulong dst = (ulong(row) * ulong(p.topk) + ulong(slot)) * ulong(p.hidden_dim) + ulong(out_n);
        expert_hidden[dst] = apply_clamped_relu2(acc, p.clamp_scale, p.inv_clamp_scale);
    }
}

struct MoeMxfp4W2Params {
    uint num_tokens;
    uint topk;        // 10
    uint latent_dim;  // 768
    uint hidden_dim;  // 4096 (multiple of 128)
};

// Fused OCP MXFP4 routed expert W2 + weighted sum across all top-k slots:
// w2_q: [512, 768, 2048] U8, w2_s: [512, 768, 128] U8 E8M0.
// Grid: (ceil(768 / 4), num_tokens, 1), TG: (128, 1, 1) = 4 SIMD groups (1 latent dim/SG).
kernel void ml5_moe_mxfp4_w2_combine(
    device const bfloat* expert_hidden [[buffer(0)]], // [T, 10, 4096]
    device const uint* topk_ids        [[buffer(1)]], // [T, 10]
    device const float* topk_weights   [[buffer(2)]], // [T, 10]
    device const uchar* w2_q           [[buffer(3)]], // [512, latent, hidden/2]
    device const uchar* w2_s           [[buffer(4)]], // [512, latent, hidden/32]
    device bfloat* latent_out          [[buffer(5)]], // [T, 768]
    constant MoeMxfp4W2Params& p       [[buffer(6)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint out_d = tgid.x * 4u + sg_id;
    uint row = tgid.y;
    if (out_d >= p.latent_dim || row >= p.num_tokens) return;

    uint n_blocks = p.hidden_dim >> 5;    // 128
    uint row_q_bytes = p.hidden_dim >> 1; // 2048

    uint lane_blk = lane >> 3;            // 0..3
    uint lane_in_blk = (lane & 7u) * 2u;  // 0, 2, ..., 14
    uint lane_x_off = (lane & 7u) * 4u;   // 0, 4, ..., 28

    float total = 0.0f;
    for (uint slot = 0; slot < p.topk; ++slot) {
        uint expert_id = topk_ids[ulong(row) * ulong(p.topk) + ulong(slot)];
        float weight = topk_weights[ulong(row) * ulong(p.topk) + ulong(slot)];

        ulong expert_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d);
        device const uchar* q_ptr = w2_q + expert_row * ulong(row_q_bytes);
        device const uchar* s_ptr = w2_s + expert_row * ulong(n_blocks);
        device const bfloat* h_ptr = expert_hidden
            + (ulong(row) * ulong(p.topk) + ulong(slot)) * ulong(p.hidden_dim);

        float acc = 0.0f;
        for (uint b0 = 0; b0 < n_blocks; b0 += 4u) {
            uint b = b0 + lane_blk;
            float sc = e8m0_to_float(s_ptr[b]);
            uint q_off = b * 16u + lane_in_blk;
            uchar byte0 = q_ptr[q_off];
            uchar byte1 = q_ptr[q_off + 1u];

            bfloat4 hv = *(device const bfloat4*)(h_ptr + b * 32u + lane_x_off);
            float sub = fma(E2M1_LUT[byte0 & 0xFu], float(hv.x),
                        fma(E2M1_LUT[byte0 >> 4],   float(hv.y),
                        fma(E2M1_LUT[byte1 & 0xFu], float(hv.z),
                            E2M1_LUT[byte1 >> 4]  * float(hv.w))));
            acc = fma(sub, sc, acc);
        }
        total = fma(acc, weight, total);
    }

    total = simd_sum(total);
    if (lane == 0u) {
        latent_out[ulong(row) * ulong(p.latent_dim) + ulong(out_d)] = bfloat(total);
    }
}
