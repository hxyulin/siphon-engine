//! Minimal NVRTC elementwise and gather glue kernels for zero-sync GPU execution.

use anyhow::{Context as _, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaModule};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// 1. Minimal NVRTC Elementwise / Gather Glue Kernels (Zero External Headers)
// ---------------------------------------------------------------------------

const DSV41_GLUE_CUDA_SRC: &str = r#"
__device__ __forceinline__ float dsv41_bf16_to_f32(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16u);
}

__device__ __forceinline__ unsigned short dsv41_f32_to_bf16(float v) {
    unsigned int u = __float_as_uint(v);
    unsigned int exp_bits = u & 0x7f800000u;
    if (exp_bits == 0x7f800000u) {
        return (unsigned short)((u >> 16u) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    }
    unsigned int lsb = (u >> 16u) & 1u;
    unsigned int rounding_bias = 0x7fffu + lsb;
    return (unsigned short)((u + rounding_bias) >> 16u);
}

extern "C" __global__ void dsv41_bf16_to_f32_scale(
    const unsigned short* __restrict__ src,
    float* __restrict__ dst,
    unsigned int n,
    float scale
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = dsv41_bf16_to_f32(src[i]) * scale;
    }
}

extern "C" __global__ void dsv41_add_f32_bf16_to_f32(
    const float* __restrict__ a,
    const unsigned short* __restrict__ b,
    float* __restrict__ dst,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = a[i] + dsv41_bf16_to_f32(b[i]);
    }
}

extern "C" __global__ void dsv41_add_f32_f32_to_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ dst,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = a[i] + b[i];
    }
}

extern "C" __global__ void dsv41_fill_i32(
    int* __restrict__ dst,
    unsigned int n,
    int val
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = val;
    }
}

extern "C" __global__ void dsv41_indexer_causal_mask_f32(
    float* __restrict__ scores,
    unsigned int seq_len,
    unsigned int comp_len_max,
    unsigned int start_pos,
    unsigned int ratio
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= comp_len_max || t >= seq_len) return;
    unsigned int comp_len_t = (start_pos + t + 1u) / ratio;
    if (j >= comp_len_t) {
        scores[(unsigned long long)t * comp_len_max + j] = __int_as_float(0xff800000);
    }
}

extern "C" __global__ void dsv41_block_max_scores_f32(
    const float* __restrict__ scores,
    float* __restrict__ block_scores,
    unsigned int seq_len,
    unsigned int comp_len_max,
    unsigned int num_blocks,
    unsigned int block_size,
    unsigned int start_pos,
    unsigned int ratio
) {
    unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (b >= num_blocks || t >= seq_len) return;
    unsigned int comp_len_t = (start_pos + t + 1u) / ratio;
    float neg_inf = __int_as_float(0xff800000);
    if (comp_len_t == 0u || b * block_size >= comp_len_t) {
        block_scores[(unsigned long long)t * num_blocks + b] = neg_inf;
        return;
    }
    unsigned int last_block = (comp_len_t - 1u) / block_size;
    if (b == last_block) {
        block_scores[(unsigned long long)t * num_blocks + b] = 3.4028234e38f;
        return;
    }
    unsigned int j0 = b * block_size;
    unsigned int j1 = j0 + block_size;
    if (j1 > comp_len_t) j1 = comp_len_t;
    const float* row = scores + (unsigned long long)t * comp_len_max;
    float mx = neg_inf;
    for (unsigned int j = j0; j < j1; ++j) {
        float v = row[j];
        if (v > mx) mx = v;
    }
    block_scores[(unsigned long long)t * num_blocks + b] = mx;
}

extern "C" __global__ void dsv41_mark_selected_blocks_u8(
    const int* __restrict__ topk_blocks,
    unsigned char* __restrict__ block_mask,
    unsigned int seq_len,
    unsigned int topk_n,
    unsigned int num_blocks
) {
    unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (k >= topk_n || t >= seq_len) return;
    int b = topk_blocks[(unsigned long long)t * topk_n + k];
    if (b >= 0 && (unsigned int)b < num_blocks) {
        block_mask[(unsigned long long)t * num_blocks + (unsigned int)b] = 1u;
    }
}

extern "C" __global__ void dsv41_apply_block_mask_f32(
    float* __restrict__ scores,
    const unsigned char* __restrict__ block_mask,
    unsigned int seq_len,
    unsigned int comp_len_max,
    unsigned int block_size,
    unsigned int num_blocks
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= comp_len_max || t >= seq_len) return;
    unsigned int b = j / block_size;
    if (b >= num_blocks || block_mask[(unsigned long long)t * num_blocks + b] == 0u) {
        scores[(unsigned long long)t * comp_len_max + j] = __int_as_float(0xff800000);
    }
}

extern "C" __global__ void dsv41_gather_rows_i32_bf16(
    const unsigned short* __restrict__ src,
    const int* __restrict__ indices,
    unsigned short* __restrict__ dst,
    unsigned int n_idx,
    unsigned int row_dim,
    unsigned int dst_row_offset,
    unsigned int max_src_rows
) {
    unsigned int j = blockIdx.y * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.x;
    if (j >= row_dim || t >= n_idx) return;
    int src_row = indices[t];
    if (src_row >= 0 && (unsigned int)src_row < max_src_rows) {
        dst[(unsigned long long)(dst_row_offset + t) * row_dim + j] =
            src[(unsigned long long)(unsigned int)src_row * row_dim + j];
    }
}

extern "C" __global__ void dsv41_gather_rows_i32_nvfp4(
    const unsigned char* __restrict__ src_q,
    const unsigned char* __restrict__ src_s,
    const int* __restrict__ indices,
    unsigned char* __restrict__ dst_q,
    unsigned char* __restrict__ dst_s,
    unsigned int n_idx,
    unsigned int head_dim,
    unsigned int dst_row_offset,
    unsigned int max_src_rows
) {
    unsigned int j = blockIdx.y * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.x;
    unsigned int half_d = head_dim >> 1u;
    unsigned int n_blk = head_dim >> 4u;
    if (j >= half_d || t >= n_idx) return;
    int src_row = indices[t];
    if (src_row >= 0 && (unsigned int)src_row < max_src_rows) {
        unsigned long long s_off = (unsigned long long)(unsigned int)src_row;
        unsigned long long d_off = (unsigned long long)(dst_row_offset + t);
        dst_q[d_off * half_d + j] = src_q[s_off * half_d + j];
        if (j < n_blk) {
            dst_s[d_off * n_blk + j] = src_s[s_off * n_blk + j];
        }
    }
}

__device__ __forceinline__ float dsv41_fp8_e4m3_to_f32(unsigned char b) {
    unsigned int sign = (b >> 7u) & 1u;
    unsigned int exp = (b >> 3u) & 0xFu;
    unsigned int mant = b & 7u;
    float val;
    if (exp == 0u) {
        val = ldexpf((float)mant, -9);
    } else if (exp == 15u && mant == 7u) {
        val = 0.0f;
    } else {
        val = ldexpf(1.0f + (float)mant * 0.125f, (int)exp - 7);
    }
    return sign ? -val : val;
}

__device__ __forceinline__ float dsv41_e2m1_to_f32(unsigned int nib) {
    const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return lut[nib & 0xFu];
}

extern "C" __global__ void dsv41_gather_dequant_nvfp4_i32_bf16(
    const unsigned char* __restrict__ src_q,
    const unsigned char* __restrict__ src_s,
    const int* __restrict__ indices,
    unsigned short* __restrict__ dst_bf16,
    unsigned int n_idx,
    unsigned int head_dim,
    unsigned int dst_row_offset,
    unsigned int max_src_rows
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= head_dim || t >= n_idx) return;
    int src_row = indices[t];
    if (src_row < 0 || (unsigned int)src_row >= max_src_rows) return;
    unsigned long long s_off = (unsigned long long)(unsigned int)src_row;
    unsigned int half_d = head_dim >> 1u;
    unsigned int n_blk = head_dim >> 4u;
    unsigned char qb = src_q[s_off * half_d + (j >> 1u)];
    unsigned int nib = (j & 1u) ? ((qb >> 4u) & 0xFu) : (qb & 0xFu);
    float sc = dsv41_fp8_e4m3_to_f32(src_s[s_off * n_blk + (j >> 4u)]);
    dst_bf16[(unsigned long long)(dst_row_offset + t) * head_dim + j] =
        dsv41_f32_to_bf16(dsv41_e2m1_to_f32(nib) * sc);
}

extern "C" __global__ void dsv41_build_swa_plus_topk_idxs_i32(
    const int* __restrict__ topk_i32,
    int* __restrict__ out_idxs,
    unsigned int seq_len,
    unsigned int start_pos,
    unsigned int win,
    unsigned int win_valid_max,
    unsigned int n_comp_slots,
    unsigned int comp_len
) {
    unsigned int max_k = win_valid_max + n_comp_slots;
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= max_k || t >= seq_len) return;
    unsigned int valid_t = start_pos + t + 1u;
    if (valid_t > win) valid_t = win;
    int val = -1;
    if (j < win_valid_max) {
        if (j < valid_t) val = (int)j;
    } else {
        unsigned int k = j - win_valid_max;
        int idx = topk_i32[(unsigned long long)t * n_comp_slots + k];
        if (idx >= 0 && (unsigned int)idx < comp_len) {
            val = (int)(win_valid_max + t * n_comp_slots + k);
        }
    }
    out_idxs[(unsigned long long)t * max_k + j] = val;
}

extern "C" __global__ void dsv41_build_dfly2_kv_idxs_i32(
    const int* __restrict__ topk_i32,
    int* __restrict__ out_idxs,
    unsigned int n_rows,
    unsigned int win_len,
    unsigned int n_comp_slots,
    unsigned int comp_len,
    unsigned int extra_base_valid,
    unsigned int extra_total,
    unsigned int causal_extra
) {
    unsigned int max_k = win_len + n_comp_slots + extra_total;
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int r = blockIdx.y;
    if (j >= max_k || r >= n_rows) return;
    int val = -1;
    if (j < win_len) {
        val = (int)j;
    } else if (j < win_len + n_comp_slots) {
        unsigned int k = j - win_len;
        int idx = topk_i32[k];
        if (idx >= 0 && (unsigned int)idx < comp_len) {
            val = (int)j;
        }
    } else {
        unsigned int e = j - (win_len + n_comp_slots);
        unsigned int valid_e = extra_base_valid + (causal_extra ? r : 0u);
        if (e < valid_e) {
            val = (int)j;
        }
    }
    out_idxs[(unsigned long long)r * max_k + j] = val;
}

extern "C" __global__ void dsv41_init_pre_mix_f32(
    float* __restrict__ dst,
    unsigned int seq_len,
    unsigned int hc_mult
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = seq_len * hc_mult;
    if (i < total) {
        dst[i] = ((i % hc_mult) == 0u) ? 1.0f : 0.0f;
    }
}

extern "C" __global__ void dsv41_embed_gather_expand_bf16(
    const unsigned short* __restrict__ table,
    const unsigned int* __restrict__ tok_ids,
    unsigned short* __restrict__ out,
    unsigned int n_toks,
    unsigned int hc_mult,
    unsigned int dim
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= dim || t >= n_toks) return;
    unsigned int tok = tok_ids[t];
    unsigned short v = table[(unsigned long long)tok * dim + j];
    for (unsigned int c = 0u; c < hc_mult; ++c) {
        out[((unsigned long long)t * hc_mult + c) * dim + j] = v;
    }
}

extern "C" __global__ void dsv41_expand_hc_bf16(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ dst,
    unsigned int n_toks,
    unsigned int hc_mult,
    unsigned int dim
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= dim || t >= n_toks) return;
    unsigned short v = src[(unsigned long long)t * dim + j];
    for (unsigned int c = 0u; c < hc_mult; ++c) {
        dst[((unsigned long long)t * hc_mult + c) * dim + j] = v;
    }
}

extern "C" __global__ void dsv41_stream_mean_scatter_bf16(
    const unsigned short* __restrict__ h,
    unsigned short* __restrict__ dst,
    unsigned int n_toks,
    unsigned int hc_mult,
    unsigned int dim,
    unsigned int n_targets,
    unsigned int target_idx
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= dim || t >= n_toks) return;
    float acc = 0.0f;
    for (unsigned int c = 0u; c < hc_mult; ++c) {
        acc += dsv41_bf16_to_f32(h[((unsigned long long)t * hc_mult + c) * dim + j]);
    }
    dst[((unsigned long long)t * n_targets + target_idx) * dim + j] =
        dsv41_f32_to_bf16(acc / (float)hc_mult);
}

extern "C" __global__ void dsv41_pack_grouped_bf16(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ dst,
    unsigned int seq_len,
    unsigned int total_stride,
    unsigned int group_offset,
    unsigned int group_len
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= group_len || t >= seq_len) return;
    dst[(unsigned long long)t * group_len + j] =
        src[(unsigned long long)t * total_stride + group_offset + j];
}

extern "C" __global__ void dsv41_unpack_grouped_bf16(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ dst,
    unsigned int seq_len,
    unsigned int total_stride,
    unsigned int group_offset,
    unsigned int group_len
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= group_len || t >= seq_len) return;
    dst[(unsigned long long)t * total_stride + group_offset + j] =
        src[(unsigned long long)t * group_len + j];
}

extern "C" __global__ void dsv41_write_swa_ring_bf16(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ ring,
    unsigned int start_pos,
    unsigned int n_rows,
    unsigned int win_size,
    unsigned int head_dim
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= head_dim || t >= n_rows) return;
    unsigned int slot = (start_pos + t) % win_size;
    ring[(unsigned long long)slot * head_dim + j] =
        src[(unsigned long long)t * head_dim + j];
}

extern "C" __global__ void dsv41_copy_swa_ring_ordered_bf16(
    const unsigned short* __restrict__ ring,
    unsigned short* __restrict__ dst,
    unsigned int seq_len,
    unsigned int win_size,
    unsigned int head_dim
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int win_len = (seq_len < win_size) ? seq_len : win_size;
    if (j >= head_dim || t >= win_len) return;
    unsigned int slot = (seq_len <= win_size) ? t : (((seq_len % win_size) + t) % win_size);
    dst[(unsigned long long)t * head_dim + j] =
        ring[(unsigned long long)slot * head_dim + j];
}

extern "C" __global__ void dsv41_fill_dense_kv_idxs(
    int* __restrict__ idxs,
    unsigned int rows,
    unsigned int max_k,
    unsigned int base_valid,
    unsigned int causal_step
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= max_k || t >= rows) return;
    unsigned int valid_t = base_valid + (causal_step ? t : 0u);
    if (valid_t > max_k) valid_t = max_k;
    idxs[(unsigned long long)t * max_k + j] = (j < valid_t) ? (int)j : -1;
}

extern "C" __global__ void dsv41_dspark_confidence_dot(
    const unsigned short* __restrict__ x_slot,
    const unsigned short* __restrict__ m_emb,
    const float* __restrict__ proj,
    float* __restrict__ out_conf,
    unsigned int d,
    unsigned int mrank,
    unsigned int out_idx
) {
    __shared__ float s_red[256];
    unsigned int tid = threadIdx.x;
    float acc = 0.0f;
    for (unsigned int i = tid; i < d; i += 256u) {
        acc = fmaf(dsv41_bf16_to_f32(x_slot[i]), proj[i], acc);
    }
    for (unsigned int i = tid; i < mrank; i += 256u) {
        acc = fmaf(dsv41_bf16_to_f32(m_emb[i]), proj[d + i], acc);
    }
    s_red[tid] = acc;
    __syncthreads();
    for (unsigned int off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            s_red[tid] += s_red[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out_conf[out_idx] = s_red[0];
    }
}

extern "C" __global__ void dsv41_dfly2_mtp_fusion_bf16(
    unsigned short* __restrict__ draft_hidden,
    const unsigned short* __restrict__ fused,
    const float* __restrict__ gate,
    const float* __restrict__ mask_gate,
    unsigned int bsz,
    unsigned int d,
    unsigned int mode
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= d) return;
    float fv = dsv41_bf16_to_f32(fused[j]);
    if (mode == 0u) {
        float v = dsv41_bf16_to_f32(draft_hidden[j]) + gate[j] * fv;
        draft_hidden[j] = dsv41_f32_to_bf16(v);
    } else if (mode == 1u && bsz > 1u) {
        float v = dsv41_bf16_to_f32(draft_hidden[(unsigned long long)d + j]) + gate[j] * fv;
        draft_hidden[(unsigned long long)d + j] = dsv41_f32_to_bf16(v);
    } else if (mode == 2u) {
        float v0 = dsv41_bf16_to_f32(draft_hidden[j]) + gate[j] * fv;
        draft_hidden[j] = dsv41_f32_to_bf16(v0);
        if (mask_gate != 0) {
            float mg = mask_gate[j] * fv;
            for (unsigned int s = 1u; s < bsz; ++s) {
                unsigned long long idx = (unsigned long long)s * d + j;
                draft_hidden[idx] = dsv41_f32_to_bf16(dsv41_bf16_to_f32(draft_hidden[idx]) + mg);
            }
        }
    }
}

extern "C" __global__ void dsv41_dfly2_gated_block_attn_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ block_keys,
    const float* __restrict__ block_sink,
    const float* __restrict__ rel_bias,
    const unsigned short* __restrict__ gate_lin,
    const float* __restrict__ gate_bias,
    unsigned short* __restrict__ read_inout,
    unsigned int nh,
    unsigned int hd,
    unsigned int n_bk,
    unsigned int slot_s,
    unsigned int max_slots,
    float scale
) {
    unsigned int h = blockIdx.x;
    if (h >= nh) return;
    unsigned int tid = threadIdx.x;
    __shared__ float s_red[256];
    __shared__ float s_weights[32];
    __shared__ float s_inv;
    __shared__ float s_gval;

    const unsigned short* qh = q + (unsigned long long)h * hd;
    unsigned int nb = (n_bk <= 32u) ? n_bk : 32u;
    for (unsigned int k = 0u; k < nb; ++k) {
        const unsigned short* bk = block_keys + (unsigned long long)k * hd;
        float dot = 0.0f;
        for (unsigned int j = tid; j < hd; j += 256u) {
            dot = fmaf(dsv41_bf16_to_f32(qh[j]), dsv41_bf16_to_f32(bk[j]), dot);
        }
        s_red[tid] = dot;
        __syncthreads();
        for (unsigned int off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) {
                s_red[tid] += s_red[tid + off];
            }
            __syncthreads();
        }
        if (tid == 0u) {
            unsigned int back = slot_s - k;
            s_weights[k] = s_red[0] * scale + rel_bias[(unsigned long long)h * max_slots + back];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float sink = block_sink[h];
        float max_sc = sink;
        for (unsigned int k = 0u; k < nb; ++k) {
            if (s_weights[k] > max_sc) max_sc = s_weights[k];
        }
        float sum_exp = expf(sink - max_sc);
        for (unsigned int k = 0u; k < nb; ++k) {
            float wt = expf(s_weights[k] - max_sc);
            s_weights[k] = wt;
            sum_exp += wt;
        }
        s_inv = 1.0f / sum_exp;
        float gl = dsv41_bf16_to_f32(gate_lin[h]);
        s_gval = tanhf(gl + gate_bias[(unsigned long long)h * max_slots + slot_s]);
    }
    __syncthreads();

    unsigned short* dst = read_inout + (unsigned long long)h * hd;
    float factor = s_inv * s_gval;
    for (unsigned int j = tid; j < hd; j += 256u) {
        float bread = 0.0f;
        for (unsigned int k = 0u; k < nb; ++k) {
            bread = fmaf(s_weights[k], dsv41_bf16_to_f32(block_keys[(unsigned long long)k * hd + j]), bread);
        }
        float cur = dsv41_bf16_to_f32(dst[j]);
        dst[j] = dsv41_f32_to_bf16(cur + bread * factor);
    }
}

extern "C" __global__ void dsv41_write_swa_ring_pos_bf16(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ ring,
    unsigned short* __restrict__ undo_dst,
    const unsigned int* __restrict__ pos_ids,
    unsigned int seq_len,
    unsigned int win_size,
    unsigned int head_dim
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= head_dim) return;
    for (unsigned int t = 0u; t < seq_len; ++t) {
        unsigned int slot = pos_ids[t] % win_size;
        unsigned long long r_idx = (unsigned long long)slot * head_dim + j;
        if (undo_dst != 0) {
            undo_dst[(unsigned long long)t * head_dim + j] = ring[r_idx];
        }
        ring[r_idx] = src[(unsigned long long)t * head_dim + j];
    }
}

extern "C" __global__ void dsv41_write_swa_ring_one_pos_bf16(
    const unsigned short* __restrict__ src_row,
    unsigned short* __restrict__ ring,
    const unsigned int* __restrict__ pos_id_ptr,
    unsigned int win_size,
    unsigned int head_dim
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= head_dim) return;
    unsigned int slot = (*pos_id_ptr) % win_size;
    ring[(unsigned long long)slot * head_dim + j] = src_row[j];
}

extern "C" __global__ void dsv41_build_swa_plus_topk_idxs_i32_devlen(
    const int* __restrict__ topk_i32,
    int* __restrict__ out_idxs,
    unsigned int seq_len,
    unsigned int win_valid_max,
    unsigned int n_comp_slots,
    const unsigned int* __restrict__ comp_len_ptr
) {
    unsigned int max_k = win_valid_max + n_comp_slots;
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= max_k || t >= seq_len) return;
    unsigned int comp_len = *comp_len_ptr;
    int val = -1;
    if (j < win_valid_max) {
        val = (int)j;
    } else {
        unsigned int k = j - win_valid_max;
        int idx = topk_i32[(unsigned long long)t * n_comp_slots + k];
        if (idx >= 0 && (unsigned int)idx < comp_len) {
            val = (int)(win_valid_max + t * n_comp_slots + k);
        }
    }
    out_idxs[(unsigned long long)t * max_k + j] = val;
}

extern "C" __global__ void dsv41_gather_rows_i32_bf16_devlen(
    const unsigned short* __restrict__ src,
    const int* __restrict__ indices,
    unsigned short* __restrict__ dst,
    unsigned int n_idx,
    unsigned int row_dim,
    unsigned int dst_row_offset,
    const unsigned int* __restrict__ max_src_rows_ptr
) {
    unsigned int j = blockIdx.y * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.x;
    if (j >= row_dim || t >= n_idx) return;
    unsigned int max_src_rows = *max_src_rows_ptr;
    int src_row = indices[t];
    if (src_row >= 0 && (unsigned int)src_row < max_src_rows) {
        dst[(unsigned long long)(dst_row_offset + t) * row_dim + j] =
            src[(unsigned long long)(unsigned int)src_row * row_dim + j];
    }
}

extern "C" __global__ void dsv41_gather_rows_i32_nvfp4_devlen(
    const unsigned char* __restrict__ src_q,
    const unsigned char* __restrict__ src_s,
    const int* __restrict__ indices,
    unsigned char* __restrict__ dst_q,
    unsigned char* __restrict__ dst_s,
    unsigned int n_idx,
    unsigned int head_dim,
    unsigned int dst_row_offset,
    const unsigned int* __restrict__ max_src_rows_ptr
) {
    unsigned int j = blockIdx.y * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.x;
    unsigned int half_d = head_dim >> 1u;
    unsigned int n_blk = head_dim >> 4u;
    if (j >= half_d || t >= n_idx) return;
    unsigned int max_src_rows = *max_src_rows_ptr;
    int src_row = indices[t];
    if (src_row >= 0 && (unsigned int)src_row < max_src_rows) {
        unsigned long long s_off = (unsigned long long)(unsigned int)src_row;
        unsigned long long d_off = (unsigned long long)(dst_row_offset + t);
        dst_q[d_off * half_d + j] = src_q[s_off * half_d + j];
        if (j < n_blk) {
            dst_s[d_off * n_blk + j] = src_s[s_off * n_blk + j];
        }
    }
}

extern "C" __global__ void dsv41_fill_pos_ids_u32(
    unsigned int* __restrict__ dst,
    unsigned int start_pos,
    unsigned int seq_len
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < seq_len) {
        dst[i] = start_pos + i;
    }
}

extern "C" __global__ void dsv41_set_u32(
    unsigned int* __restrict__ dst,
    unsigned int val
) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        *dst = val;
    }
}

extern "C" __global__ void dsv41_top1_softmax_prob_f32(
    const float* __restrict__ logits,
    float* __restrict__ out_prob,
    unsigned int vocab,
    unsigned int out_idx
) {
    __shared__ float s_red[256];
    unsigned int tid = threadIdx.x;
    float mx = -3.402823466e38f;
    for (unsigned int i = tid; i < vocab; i += 256u) {
        float v = logits[i];
        if (v > mx) mx = v;
    }
    s_red[tid] = mx;
    __syncthreads();
    for (unsigned int off = 128u; off > 0u; off >>= 1u) {
        if (tid < off && s_red[tid + off] > s_red[tid]) {
            s_red[tid] = s_red[tid + off];
        }
        __syncthreads();
    }
    float row_max = s_red[0];
    __syncthreads();
    float sum_e = 0.0f;
    for (unsigned int i = tid; i < vocab; i += 256u) {
        sum_e += expf(logits[i] - row_max);
    }
    s_red[tid] = sum_e;
    __syncthreads();
    for (unsigned int off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            s_red[tid] += s_red[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out_prob[out_idx] = (s_red[0] > 0.0f) ? (1.0f / s_red[0]) : 0.0f;
    }
}

extern "C" __global__ void dsv41_top2_softmax_probs_f32(
    const float* __restrict__ logits,
    float* __restrict__ out_top1_prob,
    unsigned int* __restrict__ out_top2_tok,
    float* __restrict__ out_top2_prob,
    unsigned int vocab,
    unsigned int out_idx
) {
    __shared__ float s_v1[256];
    __shared__ unsigned int s_i1[256];
    __shared__ float s_v2[256];
    __shared__ unsigned int s_i2[256];
    __shared__ float s_sum[256];

    unsigned int tid = threadIdx.x;
    float v1 = -3.402823466e38f;
    unsigned int i1 = 0u;
    float v2 = -3.402823466e38f;
    unsigned int i2 = 0u;
    for (unsigned int i = tid; i < vocab; i += 256u) {
        float v = logits[i];
        if (v > v1 || (v == v1 && i < i1)) {
            v2 = v1;
            i2 = i1;
            v1 = v;
            i1 = i;
        } else if (v > v2 || (v == v2 && i < i2)) {
            v2 = v;
            i2 = i;
        }
    }
    s_v1[tid] = v1;
    s_i1[tid] = i1;
    s_v2[tid] = v2;
    s_i2[tid] = i2;
    __syncthreads();

    for (unsigned int off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            float av1 = s_v1[tid];
            unsigned int ai1 = s_i1[tid];
            float av2 = s_v2[tid];
            unsigned int ai2 = s_i2[tid];
            float bv1 = s_v1[tid + off];
            unsigned int bi1 = s_i1[tid + off];
            float bv2 = s_v2[tid + off];
            unsigned int bi2 = s_i2[tid + off];
            float nv1, nv2;
            unsigned int ni1, ni2;
            if (bv1 > av1 || (bv1 == av1 && bi1 < ai1)) {
                nv1 = bv1;
                ni1 = bi1;
                if (av1 > bv2 || (av1 == bv2 && ai1 < bi2)) {
                    nv2 = av1;
                    ni2 = ai1;
                } else {
                    nv2 = bv2;
                    ni2 = bi2;
                }
            } else {
                nv1 = av1;
                ni1 = ai1;
                if (bv1 > av2 || (bv1 == av2 && bi1 < ai2)) {
                    nv2 = bv1;
                    ni2 = bi1;
                } else {
                    nv2 = av2;
                    ni2 = ai2;
                }
            }
            s_v1[tid] = nv1;
            s_i1[tid] = ni1;
            s_v2[tid] = nv2;
            s_i2[tid] = ni2;
        }
        __syncthreads();
    }

    float row_max = s_v1[0];
    float row_second = s_v2[0];
    unsigned int second_id = s_i2[0];
    __syncthreads();

    float sum_e = 0.0f;
    for (unsigned int i = tid; i < vocab; i += 256u) {
        sum_e += expf(logits[i] - row_max);
    }
    s_sum[tid] = sum_e;
    __syncthreads();
    for (unsigned int off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            s_sum[tid] += s_sum[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        float inv = (s_sum[0] > 0.0f) ? (1.0f / s_sum[0]) : 0.0f;
        out_top1_prob[out_idx] = inv;
        out_top2_tok[out_idx] = second_id;
        out_top2_prob[out_idx] = (vocab > 1u) ? (expf(row_second - row_max) * inv) : 0.0f;
    }
}

__device__ __forceinline__ float dsv41_f16_to_f32(unsigned short h) {
    unsigned int s = ((unsigned int)(h & 0x8000u)) << 16u;
    unsigned int e = (h >> 10u) & 0x1Fu;
    unsigned int m = h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) return __uint_as_float(s);
        float v = ldexpf((float)m, -24);
        return s ? -v : v;
    }
    if (e == 31u) {
        return __uint_as_float(s | 0x7F800000u | (m << 13u));
    }
    return __uint_as_float(s | ((e + 112u) << 23u) | (m << 13u));
}

extern "C" __global__ void dsv41_dequant_absvq8d_to_bf16(
    const unsigned char* __restrict__ codes,
    const unsigned short* __restrict__ scales,
    const unsigned char* __restrict__ cb_u8,
    const unsigned int* __restrict__ expert_map,
    unsigned short* __restrict__ dst_bf16,
    unsigned int ce,
    unsigned int out_dim,
    unsigned int in_dim,
    unsigned int group_shift,
    unsigned int is_16
) {
    unsigned int tid = threadIdx.x;
    unsigned int warp_id = tid >> 5u;
    unsigned int lane = tid & 31u;
    unsigned int n_chunks_row = in_dim >> 8u;
    unsigned long long total_chunks = (unsigned long long)ce * out_dim * n_chunks_row;
    unsigned long long chunk_id = (unsigned long long)blockIdx.x * 4ull + warp_id;
    if (chunk_id >= total_chunks || n_chunks_row == 0u) return;

    unsigned int sub_row = (unsigned int)(chunk_id / n_chunks_row);
    unsigned int ch = (unsigned int)(chunk_id % n_chunks_row);
    unsigned int sub_e = sub_row / out_dim;
    unsigned int r = sub_row % out_dim;
    unsigned int dst_e = (expert_map != 0) ? expert_map[sub_e] : sub_e;
    unsigned int c0 = (ch << 8u) + (lane << 3u);

    unsigned int idx, sgn;
    if (is_16) {
        const unsigned char* ch_q = codes + chunk_id * 48ull;
        unsigned char nb = ch_q[lane >> 1u];
        idx = (lane & 1u) ? ((nb >> 4u) & 0xFu) : (nb & 0xFu);
        sgn = ch_q[16u + lane];
    } else {
        const unsigned char* ch_q = codes + chunk_id * 64ull;
        idx = ch_q[lane * 2u];
        sgn = ch_q[lane * 2u + 1u];
    }

    unsigned int s_stride = in_dim >> group_shift;
    float sc64 = dsv41_f16_to_f32(scales[(unsigned long long)sub_row * s_stride + (c0 >> group_shift)]) * 0.015625f;
    const unsigned char* cp = cb_u8 + idx * 8u;
    float v0 = ((sgn & 1u) ? -1.0f : 1.0f) * (float)cp[0] * sc64;
    float v1 = ((sgn & 2u) ? -1.0f : 1.0f) * (float)cp[1] * sc64;
    float v2 = ((sgn & 4u) ? -1.0f : 1.0f) * (float)cp[2] * sc64;
    float v3 = ((sgn & 8u) ? -1.0f : 1.0f) * (float)cp[3] * sc64;
    float v4 = ((sgn & 16u) ? -1.0f : 1.0f) * (float)cp[4] * sc64;
    float v5 = ((sgn & 32u) ? -1.0f : 1.0f) * (float)cp[5] * sc64;
    float v6 = ((sgn & 64u) ? -1.0f : 1.0f) * (float)cp[6] * sc64;
    float v7 = ((sgn & 128u) ? -1.0f : 1.0f) * (float)cp[7] * sc64;

    { float t; t = v0 - v1; v0 = v0 + v1; v1 = t; t = v2 - v3; v2 = v2 + v3; v3 = t; t = v4 - v5; v4 = v4 + v5; v5 = t; t = v6 - v7; v6 = v6 + v7; v7 = t; }
    { float a0 = v0, a1 = v1, b0 = v2, b1 = v3; v0 = a0 + b0; v1 = a1 + b1; v2 = a0 - b0; v3 = a1 - b1; }
    { float a0 = v4, a1 = v5, b0 = v6, b1 = v7; v4 = a0 + b0; v5 = a1 + b1; v6 = a0 - b0; v7 = a1 - b1; }
    { float t; t = v0 - v4; v0 = v0 + v4; v4 = t; t = v1 - v5; v1 = v1 + v5; v5 = t; t = v2 - v6; v2 = v2 + v6; v6 = t; t = v3 - v7; v3 = v3 + v7; v7 = t; }
    #pragma unroll
    for (unsigned int bit = 1u; bit <= 16u; bit <<= 1u) {
        bool lower = ((lane & bit) == 0u);
        float o0 = __shfl_xor_sync(0xffffffffu, v0, (int)bit); v0 = lower ? (v0 + o0) : (o0 - v0);
        float o1 = __shfl_xor_sync(0xffffffffu, v1, (int)bit); v1 = lower ? (v1 + o1) : (o1 - v1);
        float o2 = __shfl_xor_sync(0xffffffffu, v2, (int)bit); v2 = lower ? (v2 + o2) : (o2 - v2);
        float o3 = __shfl_xor_sync(0xffffffffu, v3, (int)bit); v3 = lower ? (v3 + o3) : (o3 - v3);
        float o4 = __shfl_xor_sync(0xffffffffu, v4, (int)bit); v4 = lower ? (v4 + o4) : (o4 - v4);
        float o5 = __shfl_xor_sync(0xffffffffu, v5, (int)bit); v5 = lower ? (v5 + o5) : (o5 - v5);
        float o6 = __shfl_xor_sync(0xffffffffu, v6, (int)bit); v6 = lower ? (v6 + o6) : (o6 - v6);
        float o7 = __shfl_xor_sync(0xffffffffu, v7, (int)bit); v7 = lower ? (v7 + o7) : (o7 - v7);
    }

    unsigned long long dst_off = ((unsigned long long)dst_e * out_dim + r) * in_dim + c0;
    dst_bf16[dst_off + 0u] = dsv41_f32_to_bf16(v0 * 0.0625f);
    dst_bf16[dst_off + 1u] = dsv41_f32_to_bf16(v1 * 0.0625f);
    dst_bf16[dst_off + 2u] = dsv41_f32_to_bf16(v2 * 0.0625f);
    dst_bf16[dst_off + 3u] = dsv41_f32_to_bf16(v3 * 0.0625f);
    dst_bf16[dst_off + 4u] = dsv41_f32_to_bf16(v4 * 0.0625f);
    dst_bf16[dst_off + 5u] = dsv41_f32_to_bf16(v5 * 0.0625f);
    dst_bf16[dst_off + 6u] = dsv41_f32_to_bf16(v6 * 0.0625f);
    dst_bf16[dst_off + 7u] = dsv41_f32_to_bf16(v7 * 0.0625f);
}
"#;

pub(super) struct Dsv41CudaGlueKernels {
    pub(super) bf16_to_f32_scale: CudaFunction,
    pub(super) add_f32_bf16_to_f32: CudaFunction,
    pub(super) add_f32_f32_to_f32: CudaFunction,
    pub(super) fill_i32: CudaFunction,
    pub(super) indexer_causal_mask_f32: CudaFunction,
    pub(super) block_max_scores_f32: CudaFunction,
    pub(super) mark_selected_blocks_u8: CudaFunction,
    pub(super) apply_block_mask_f32: CudaFunction,
    pub(super) gather_rows_i32_bf16: CudaFunction,
    pub(super) gather_rows_i32_nvfp4: CudaFunction,
    pub(super) gather_dequant_nvfp4_i32_bf16: CudaFunction,
    pub(super) build_swa_plus_topk_idxs_i32: CudaFunction,
    pub(super) build_dfly2_kv_idxs_i32: CudaFunction,
    pub(super) init_pre_mix_f32: CudaFunction,
    pub(super) embed_gather_expand_bf16: CudaFunction,
    pub(super) expand_hc_bf16: CudaFunction,
    pub(super) stream_mean_scatter_bf16: CudaFunction,
    pub(super) pack_grouped_bf16: CudaFunction,
    pub(super) unpack_grouped_bf16: CudaFunction,
    pub(super) write_swa_ring_bf16: CudaFunction,
    pub(super) write_swa_ring_pos_bf16: CudaFunction,
    pub(super) write_swa_ring_one_pos_bf16: CudaFunction,
    pub(super) copy_swa_ring_ordered_bf16: CudaFunction,
    pub(super) fill_dense_kv_idxs: CudaFunction,
    pub(super) dspark_confidence_dot: CudaFunction,
    pub(super) top2_softmax_probs_f32: CudaFunction,
    pub(super) dfly2_mtp_fusion_bf16: CudaFunction,
    pub(super) dfly2_gated_block_attn_bf16: CudaFunction,
    pub(super) build_swa_plus_topk_idxs_i32_devlen: CudaFunction,
    pub(super) gather_rows_i32_bf16_devlen: CudaFunction,
    pub(super) gather_rows_i32_nvfp4_devlen: CudaFunction,
    pub(super) fill_pos_ids_u32: CudaFunction,
    pub(super) set_u32: CudaFunction,
    pub(super) dequant_absvq8d_to_bf16: CudaFunction,
    pub(super) _module: Arc<CudaModule>,
}

impl Dsv41CudaGlueKernels {
    pub(super) fn compile_and_load_on(ctx: &Arc<CudaContext>) -> Result<Self> {
        let ptx = cudarc::nvrtc::compile_ptx(DSV41_GLUE_CUDA_SRC)
            .context("compiling DeepSeek-V4.1 NVRTC elementwise/gather glue PTX")?;
        let module = ctx
            .load_module(ptx)
            .context("loading DeepSeek-V4.1 glue CUDA module")?;
        Self::from_module(module)
    }

    pub(super) fn from_module(module: Arc<CudaModule>) -> Result<Self> {
        let req = |name: &str| {
            module
                .load_function(name)
                .with_context(|| format!("loading DeepSeek-V4.1 glue kernel `{name}`"))
        };
        Ok(Self {
            bf16_to_f32_scale: req("dsv41_bf16_to_f32_scale")?,
            add_f32_bf16_to_f32: req("dsv41_add_f32_bf16_to_f32")?,
            add_f32_f32_to_f32: req("dsv41_add_f32_f32_to_f32")?,
            fill_i32: req("dsv41_fill_i32")?,
            indexer_causal_mask_f32: req("dsv41_indexer_causal_mask_f32")?,
            block_max_scores_f32: req("dsv41_block_max_scores_f32")?,
            mark_selected_blocks_u8: req("dsv41_mark_selected_blocks_u8")?,
            apply_block_mask_f32: req("dsv41_apply_block_mask_f32")?,
            gather_rows_i32_bf16: req("dsv41_gather_rows_i32_bf16")?,
            gather_rows_i32_nvfp4: req("dsv41_gather_rows_i32_nvfp4")?,
            gather_dequant_nvfp4_i32_bf16: req("dsv41_gather_dequant_nvfp4_i32_bf16")?,
            build_swa_plus_topk_idxs_i32: req("dsv41_build_swa_plus_topk_idxs_i32")?,
            build_dfly2_kv_idxs_i32: req("dsv41_build_dfly2_kv_idxs_i32")?,
            init_pre_mix_f32: req("dsv41_init_pre_mix_f32")?,
            embed_gather_expand_bf16: req("dsv41_embed_gather_expand_bf16")?,
            expand_hc_bf16: req("dsv41_expand_hc_bf16")?,
            stream_mean_scatter_bf16: req("dsv41_stream_mean_scatter_bf16")?,
            pack_grouped_bf16: req("dsv41_pack_grouped_bf16")?,
            unpack_grouped_bf16: req("dsv41_unpack_grouped_bf16")?,
            write_swa_ring_bf16: req("dsv41_write_swa_ring_bf16")?,
            write_swa_ring_pos_bf16: req("dsv41_write_swa_ring_pos_bf16")?,
            write_swa_ring_one_pos_bf16: req("dsv41_write_swa_ring_one_pos_bf16")?,
            copy_swa_ring_ordered_bf16: req("dsv41_copy_swa_ring_ordered_bf16")?,
            fill_dense_kv_idxs: req("dsv41_fill_dense_kv_idxs")?,
            dspark_confidence_dot: req("dsv41_dspark_confidence_dot")?,
            top2_softmax_probs_f32: req("dsv41_top2_softmax_probs_f32")?,
            dfly2_mtp_fusion_bf16: req("dsv41_dfly2_mtp_fusion_bf16")?,
            dfly2_gated_block_attn_bf16: req("dsv41_dfly2_gated_block_attn_bf16")?,
            build_swa_plus_topk_idxs_i32_devlen: req("dsv41_build_swa_plus_topk_idxs_i32_devlen")?,
            gather_rows_i32_bf16_devlen: req("dsv41_gather_rows_i32_bf16_devlen")?,
            gather_rows_i32_nvfp4_devlen: req("dsv41_gather_rows_i32_nvfp4_devlen")?,
            fill_pos_ids_u32: req("dsv41_fill_pos_ids_u32")?,
            set_u32: req("dsv41_set_u32")?,
            dequant_absvq8d_to_bf16: req("dsv41_dequant_absvq8d_to_bf16")?,
            _module: module,
        })
    }
}
