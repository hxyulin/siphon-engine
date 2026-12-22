//! Minimal inline MSL 3.1 elementwise/gather glue shaders for zero-sync DeepSeek-V4.1 Metal
//! execution (mirrors `dsv41/cuda/glue.rs`).

use anyhow::{Context as _, Result};

use crate::metal::device::{
    MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
};

const DSV41_GLUE_METAL_SRC: &str = r"
#include <metal_stdlib>
using namespace metal;

inline float dsv41_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

inline ushort dsv41_f32_to_bf16(float v) {
    uint u = as_type<uint>(v);
    uint exp_bits = u & 0x7f800000u;
    if (exp_bits == 0x7f800000u) {
        return ushort((u >> 16u) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    }
    uint lsb = (u >> 16u) & 1u;
    uint rounding_bias = 0x7fffu + lsb;
    return ushort((u + rounding_bias) >> 16u);
}

inline float dsv41_fp8_e4m3_to_f32(uchar b) {
    uint sign = (uint(b) >> 7u) & 1u;
    uint exp = (uint(b) >> 3u) & 0xfu;
    uint mant = uint(b) & 7u;
    float val;
    if (exp == 0u) {
        val = ldexp(float(mant), -9);
    } else if (exp == 15u && mant == 7u) {
        val = 0.0f;
    } else {
        val = ldexp(1.0f + float(mant) * 0.125f, int(exp) - 7);
    }
    return sign ? -val : val;
}

constant float kDsv41E2m1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float dsv41_e2m1_to_f32(uint nib) {
    return kDsv41E2m1Lut[nib & 0xfu];
}

struct Bf16ToF32ScaleParams {
    uint n;
    float scale;
};

kernel void dsv41_bf16_to_f32_scale(
    device const ushort* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant Bf16ToF32ScaleParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.n) {
        dst[gid] = dsv41_bf16_to_f32(src[gid]) * p.scale;
    }
}

struct ElemNParams {
    uint n;
};

kernel void dsv41_add_f32_bf16_to_f32(
    device const float* a [[buffer(0)]],
    device const ushort* b [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant ElemNParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.n) {
        dst[gid] = a[gid] + dsv41_bf16_to_f32(b[gid]);
    }
}

kernel void dsv41_add_f32_f32_to_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant ElemNParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.n) {
        dst[gid] = a[gid] + b[gid];
    }
}

kernel void dsv41_zero_u8(
    device uchar* dst [[buffer(0)]],
    constant ElemNParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.n) {
        dst[gid] = 0u;
    }
}

struct FillI32Params {
    uint n;
    int val;
};

kernel void dsv41_fill_i32(
    device int* dst [[buffer(0)]],
    constant FillI32Params& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.n) {
        dst[gid] = p.val;
    }
}

struct IndexerCausalMaskParams {
    uint seq_len;
    uint comp_len_max;
    uint start_pos;
    uint ratio;
};

kernel void dsv41_indexer_causal_mask_f32(
    device float* scores [[buffer(0)]],
    constant IndexerCausalMaskParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint t = gid.y;
    if (j >= p.comp_len_max || t >= p.seq_len) return;
    uint comp_len_t = (p.start_pos + t + 1u) / p.ratio;
    if (j >= comp_len_t) {
        scores[ulong(t) * ulong(p.comp_len_max) + ulong(j)] = as_type<float>(0xff800000u);
    }
}

struct BlockMaxScoresParams {
    uint seq_len;
    uint comp_len_max;
    uint num_blocks;
    uint block_size;
    uint start_pos;
    uint ratio;
};

kernel void dsv41_block_max_scores_f32(
    device const float* scores [[buffer(0)]],
    device float* block_scores [[buffer(1)]],
    constant BlockMaxScoresParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint b = gid.x;
    uint t = gid.y;
    if (b >= p.num_blocks || t >= p.seq_len) return;
    uint comp_len_t = (p.start_pos + t + 1u) / p.ratio;
    float neg_inf = as_type<float>(0xff800000u);
    if (comp_len_t == 0u || b * p.block_size >= comp_len_t) {
        block_scores[ulong(t) * ulong(p.num_blocks) + ulong(b)] = neg_inf;
        return;
    }
    uint last_block = (comp_len_t - 1u) / p.block_size;
    if (b == last_block) {
        block_scores[ulong(t) * ulong(p.num_blocks) + ulong(b)] = 3.4028234e38f;
        return;
    }
    uint j0 = b * p.block_size;
    uint j1 = min(j0 + p.block_size, comp_len_t);
    device const float* row = scores + ulong(t) * ulong(p.comp_len_max);
    float mx = neg_inf;
    for (uint j = j0; j < j1; ++j) {
        mx = max(mx, row[j]);
    }
    block_scores[ulong(t) * ulong(p.num_blocks) + ulong(b)] = mx;
}

struct MarkSelectedBlocksParams {
    uint seq_len;
    uint topk_n;
    uint num_blocks;
};

kernel void dsv41_mark_selected_blocks_u8(
    device const int* topk_blocks [[buffer(0)]],
    device uchar* block_mask [[buffer(1)]],
    constant MarkSelectedBlocksParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint k = gid.x;
    uint t = gid.y;
    if (k >= p.topk_n || t >= p.seq_len) return;
    int b = topk_blocks[ulong(t) * ulong(p.topk_n) + ulong(k)];
    if (b >= 0 && uint(b) < p.num_blocks) {
        block_mask[ulong(t) * ulong(p.num_blocks) + ulong(uint(b))] = 1u;
    }
}

struct ApplyBlockMaskParams {
    uint seq_len;
    uint comp_len_max;
    uint block_size;
    uint num_blocks;
};

kernel void dsv41_apply_block_mask_f32(
    device float* scores [[buffer(0)]],
    device const uchar* block_mask [[buffer(1)]],
    constant ApplyBlockMaskParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint t = gid.y;
    if (j >= p.comp_len_max || t >= p.seq_len) return;
    uint b = j / p.block_size;
    if (b >= p.num_blocks || block_mask[ulong(t) * ulong(p.num_blocks) + ulong(b)] == 0u) {
        scores[ulong(t) * ulong(p.comp_len_max) + ulong(j)] = as_type<float>(0xff800000u);
    }
}

struct GatherRowsParams {
    uint n_idx;
    uint row_dim;
    uint dst_row_offset;
    uint max_src_rows;
};

kernel void dsv41_gather_rows_i32_bf16(
    device const ushort* src [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device ushort* dst [[buffer(2)]],
    constant GatherRowsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint j = tgid.y * 256u + tid;
    uint t = tgid.x;
    if (j >= p.row_dim || t >= p.n_idx) return;
    int src_row = indices[t];
    if (src_row >= 0 && uint(src_row) < p.max_src_rows) {
        dst[ulong(p.dst_row_offset + t) * ulong(p.row_dim) + ulong(j)] =
            src[ulong(uint(src_row)) * ulong(p.row_dim) + ulong(j)];
    }
}

kernel void dsv41_gather_rows_i32_nvfp4(
    device const uchar* src_q [[buffer(0)]],
    device const uchar* src_s [[buffer(1)]],
    device const int* indices [[buffer(2)]],
    device uchar* dst_q [[buffer(3)]],
    device uchar* dst_s [[buffer(4)]],
    constant GatherRowsParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint j = tgid.y * 256u + tid;
    uint t = tgid.x;
    uint half_d = p.row_dim >> 1u;
    uint n_blk = p.row_dim >> 4u;
    if (j >= half_d || t >= p.n_idx) return;
    int src_row = indices[t];
    if (src_row >= 0 && uint(src_row) < p.max_src_rows) {
        ulong s_off = ulong(uint(src_row));
        ulong d_off = ulong(p.dst_row_offset + t);
        dst_q[d_off * ulong(half_d) + ulong(j)] = src_q[s_off * ulong(half_d) + ulong(j)];
        if (j < n_blk) {
            dst_s[d_off * ulong(n_blk) + ulong(j)] = src_s[s_off * ulong(n_blk) + ulong(j)];
        }
    }
}

kernel void dsv41_gather_dequant_nvfp4_i32_bf16(
    device const uchar* src_q [[buffer(0)]],
    device const uchar* src_s [[buffer(1)]],
    device const int* indices [[buffer(2)]],
    device ushort* dst_bf16 [[buffer(3)]],
    constant GatherRowsParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint t = gid.y;
    if (j >= p.row_dim || t >= p.n_idx) return;
    int src_row = indices[t];
    if (src_row < 0 || uint(src_row) >= p.max_src_rows) return;
    ulong s_off = ulong(uint(src_row));
    uint half_d = p.row_dim >> 1u;
    uint n_blk = p.row_dim >> 4u;
    uchar qb = src_q[s_off * ulong(half_d) + ulong(j >> 1u)];
    uint nib = (j & 1u) ? ((uint(qb) >> 4u) & 0xfu) : (uint(qb) & 0xfu);
    float sc = dsv41_fp8_e4m3_to_f32(src_s[s_off * ulong(n_blk) + ulong(j >> 4u)]);
    dst_bf16[ulong(p.dst_row_offset + t) * ulong(p.row_dim) + ulong(j)] =
        dsv41_f32_to_bf16(dsv41_e2m1_to_f32(nib) * sc);
}

struct BuildSwaPlusTopkParams {
    uint seq_len;
    uint start_pos;
    uint win;
    uint win_valid_max;
    uint n_comp_slots;
    uint comp_len;
};

kernel void dsv41_build_swa_plus_topk_idxs_i32(
    device const int* topk_i32 [[buffer(0)]],
    device int* out_idxs [[buffer(1)]],
    constant BuildSwaPlusTopkParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint max_k = p.win_valid_max + p.n_comp_slots;
    uint j = gid.x;
    uint t = gid.y;
    if (j >= max_k || t >= p.seq_len) return;
    uint valid_t = min(p.start_pos + t + 1u, p.win);
    int val = -1;
    if (j < p.win_valid_max) {
        if (j < valid_t) val = int(j);
    } else {
        uint k = j - p.win_valid_max;
        int idx = topk_i32[ulong(t) * ulong(p.n_comp_slots) + ulong(k)];
        if (idx >= 0 && uint(idx) < p.comp_len) {
            val = int(p.win_valid_max + t * p.n_comp_slots + k);
        }
    }
    out_idxs[ulong(t) * ulong(max_k) + ulong(j)] = val;
}

struct InitPreMixParams {
    uint seq_len;
    uint hc_mult;
};

kernel void dsv41_init_pre_mix_f32(
    device float* dst [[buffer(0)]],
    constant InitPreMixParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.seq_len * p.hc_mult;
    if (gid < total) {
        dst[gid] = ((gid % p.hc_mult) == 0u) ? 1.0f : 0.0f;
    }
}

struct EmbedExpandParams {
    uint n_toks;
    uint hc_mult;
    uint dim;
};

kernel void dsv41_embed_gather_expand_bf16(
    device const ushort* table [[buffer(0)]],
    device const uint* tok_ids [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant EmbedExpandParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint t = gid.y;
    if (j >= p.dim || t >= p.n_toks) return;
    uint tok = tok_ids[t];
    ushort v = table[ulong(tok) * ulong(p.dim) + ulong(j)];
    for (uint c = 0u; c < p.hc_mult; ++c) {
        out[(ulong(t) * ulong(p.hc_mult) + ulong(c)) * ulong(p.dim) + ulong(j)] = v;
    }
}

kernel void dsv41_expand_hc_bf16(
    device const ushort* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant EmbedExpandParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint t = gid.y;
    if (j >= p.dim || t >= p.n_toks) return;
    ushort v = src[ulong(t) * ulong(p.dim) + ulong(j)];
    for (uint c = 0u; c < p.hc_mult; ++c) {
        dst[(ulong(t) * ulong(p.hc_mult) + ulong(c)) * ulong(p.dim) + ulong(j)] = v;
    }
}

struct StreamMeanScatterParams {
    uint n_toks;
    uint hc_mult;
    uint dim;
    uint n_targets;
    uint target_idx;
};

kernel void dsv41_stream_mean_scatter_bf16(
    device const ushort* h [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant StreamMeanScatterParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint t = gid.y;
    if (j >= p.dim || t >= p.n_toks) return;
    float acc = 0.0f;
    for (uint c = 0u; c < p.hc_mult; ++c) {
        acc += dsv41_bf16_to_f32(h[(ulong(t) * ulong(p.hc_mult) + ulong(c)) * ulong(p.dim) + ulong(j)]);
    }
    dst[(ulong(t) * ulong(p.n_targets) + ulong(p.target_idx)) * ulong(p.dim) + ulong(j)] =
        dsv41_f32_to_bf16(acc / float(p.hc_mult));
}

struct PackGroupedParams {
    uint seq_len;
    uint total_stride;
    uint group_offset;
    uint group_len;
};

kernel void dsv41_pack_grouped_bf16(
    device const ushort* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant PackGroupedParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint t = gid.y;
    if (j >= p.group_len || t >= p.seq_len) return;
    dst[ulong(t) * ulong(p.group_len) + ulong(j)] =
        src[ulong(t) * ulong(p.total_stride) + ulong(p.group_offset + j)];
}

kernel void dsv41_unpack_grouped_bf16(
    device const ushort* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant PackGroupedParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint t = gid.y;
    if (j >= p.group_len || t >= p.seq_len) return;
    dst[ulong(t) * ulong(p.total_stride) + ulong(p.group_offset + j)] =
        src[ulong(t) * ulong(p.group_len) + ulong(j)];
}

struct WriteSwaRingParams {
    uint start_pos;
    uint n_rows;
    uint win_size;
    uint head_dim;
};

kernel void dsv41_write_swa_ring_bf16(
    device const ushort* src [[buffer(0)]],
    device ushort* ring [[buffer(1)]],
    constant WriteSwaRingParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint t = gid.y;
    if (j >= p.head_dim || t >= p.n_rows) return;
    uint slot = (p.start_pos + t) % p.win_size;
    ring[ulong(slot) * ulong(p.head_dim) + ulong(j)] =
        src[ulong(t) * ulong(p.head_dim) + ulong(j)];
}

struct CopySwaRingOrderedParams {
    uint seq_len;
    uint win_size;
    uint head_dim;
};

kernel void dsv41_copy_swa_ring_ordered_bf16(
    device const ushort* ring [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant CopySwaRingOrderedParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint t = gid.y;
    uint win_len = min(p.seq_len, p.win_size);
    if (j >= p.head_dim || t >= win_len) return;
    uint slot = (p.seq_len <= p.win_size) ? t : (((p.seq_len % p.win_size) + t) % p.win_size);
    dst[ulong(t) * ulong(p.head_dim) + ulong(j)] =
        ring[ulong(slot) * ulong(p.head_dim) + ulong(j)];
}

struct FillDenseKvIdxsParams {
    uint rows;
    uint max_k;
    uint base_valid;
    uint causal_step;
};

kernel void dsv41_fill_dense_kv_idxs(
    device int* idxs [[buffer(0)]],
    constant FillDenseKvIdxsParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint t = gid.y;
    if (j >= p.max_k || t >= p.rows) return;
    uint valid_t = min(p.base_valid + (p.causal_step ? t : 0u), p.max_k);
    idxs[ulong(t) * ulong(p.max_k) + ulong(j)] = (j < valid_t) ? int(j) : -1;
}

struct DsparkConfidenceDotParams {
    uint d;
    uint mrank;
    uint out_idx;
};

kernel void dsv41_dspark_confidence_dot(
    device const ushort* x_slot [[buffer(0)]],
    device const ushort* m_emb [[buffer(1)]],
    device const float* proj [[buffer(2)]],
    device float* out_conf [[buffer(3)]],
    constant DsparkConfidenceDotParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_red[256];
    float acc = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        acc = fma(dsv41_bf16_to_f32(x_slot[i]), proj[i], acc);
    }
    for (uint i = tid; i < p.mrank; i += 256u) {
        acc = fma(dsv41_bf16_to_f32(m_emb[i]), proj[p.d + i], acc);
    }
    s_red[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            s_red[tid] += s_red[tid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out_conf[p.out_idx] = s_red[0];
    }
}

struct FillPosIdsParams {
    uint start_pos;
    uint seq_len;
};

kernel void dsv41_fill_pos_ids_u32(
    device uint* dst [[buffer(0)]],
    constant FillPosIdsParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.seq_len) {
        dst[gid] = p.start_pos + gid;
    }
}

struct TopSoftmaxProbParams {
    uint vocab;
    uint out_idx;
};

kernel void dsv41_top1_softmax_prob_f32(
    device const float* logits [[buffer(0)]],
    device float* out_prob [[buffer(1)]],
    constant TopSoftmaxProbParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_red[256];
    float mx = -3.402823466e38f;
    for (uint i = tid; i < p.vocab; i += 256u) {
        mx = max(mx, logits[i]);
    }
    s_red[tid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            s_red[tid] = max(s_red[tid], s_red[tid + off]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = s_red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum_e = 0.0f;
    for (uint i = tid; i < p.vocab; i += 256u) {
        sum_e += exp(logits[i] - row_max);
    }
    s_red[tid] = sum_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            s_red[tid] += s_red[tid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out_prob[p.out_idx] = (s_red[0] > 0.0f) ? (1.0f / s_red[0]) : 0.0f;
    }
}

kernel void dsv41_top2_softmax_probs_f32(
    device const float* logits [[buffer(0)]],
    device uint* out_top1_tok [[buffer(1)]],
    device float* out_top1_prob [[buffer(2)]],
    device uint* out_top2_tok [[buffer(3)]],
    device float* out_top2_prob [[buffer(4)]],
    constant TopSoftmaxProbParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_v1[32];
    threadgroup uint s_i1[32];
    threadgroup float s_v2[32];
    threadgroup uint s_i2[32];
    threadgroup float s_sum[32];

    float v1 = -3.402823466e38f;
    uint i1 = 0u;
    float v2 = -3.402823466e38f;
    uint i2 = 0u;
    uint vocab4 = p.vocab & ~3u;
    for (uint i = tid * 4u; i < vocab4; i += 4096u) {
        float4 vv = *(device const float4*)(logits + i);
        float vals[4] = { vv.x, vv.y, vv.z, vv.w };
        for (uint k = 0u; k < 4u; ++k) {
            float v = vals[k];
            uint idx = i + k;
            if (v > v1 || (v == v1 && idx < i1)) {
                v2 = v1; i2 = i1;
                v1 = v; i1 = idx;
            } else if (v > v2 || (v == v2 && idx < i2)) {
                v2 = v; i2 = idx;
            }
        }
    }
    for (uint i = vocab4 + tid; i < p.vocab; i += 1024u) {
        float v = logits[i];
        if (v > v1 || (v == v1 && i < i1)) {
            v2 = v1; i2 = i1;
            v1 = v; i1 = i;
        } else if (v > v2 || (v == v2 && i < i2)) {
            v2 = v; i2 = i;
        }
    }

    // Simdgroup top-2 reduction (32 -> 1 per warp).
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float b1 = simd_shuffle_down(v1, off);
        uint bi1 = simd_shuffle_down(i1, off);
        float b2 = simd_shuffle_down(v2, off);
        uint bi2 = simd_shuffle_down(i2, off);
        if (b1 > v1 || (b1 == v1 && bi1 < i1)) {
            float prev1 = v1; uint previ1 = i1;
            v1 = b1; i1 = bi1;
            if (prev1 > b2 || (prev1 == b2 && previ1 < bi2)) {
                v2 = prev1; i2 = previ1;
            } else {
                v2 = b2; i2 = bi2;
            }
        } else if (b1 > v2 || (b1 == v2 && bi1 < i2)) {
            v2 = b1; i2 = bi1;
        }
    }
    if (lane == 0u) {
        s_v1[sg] = v1; s_i1[sg] = i1;
        s_v2[sg] = v2; s_i2[sg] = i2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float wv1 = s_v1[lane], wv2 = s_v2[lane];
        uint wi1 = s_i1[lane], wi2 = s_i2[lane];
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            float b1 = simd_shuffle_down(wv1, off);
            uint bi1 = simd_shuffle_down(wi1, off);
            float b2 = simd_shuffle_down(wv2, off);
            uint bi2 = simd_shuffle_down(wi2, off);
            if (b1 > wv1 || (b1 == wv1 && bi1 < wi1)) {
                float prev1 = wv1; uint previ1 = wi1;
                wv1 = b1; wi1 = bi1;
                if (prev1 > b2 || (prev1 == b2 && previ1 < bi2)) {
                    wv2 = prev1; wi2 = previ1;
                } else {
                    wv2 = b2; wi2 = bi2;
                }
            } else if (b1 > wv2 || (b1 == wv2 && bi1 < wi2)) {
                wv2 = b1; wi2 = bi1;
            }
        }
        if (lane == 0u) {
            s_v1[0] = wv1; s_i1[0] = wi1;
            s_v2[0] = wv2; s_i2[0] = wi2;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float max1 = s_v1[0];
    uint best1 = s_i1[0];
    float max2 = s_v2[0];
    uint best2 = s_i2[0];

    float sum_e = 0.0f;
    for (uint i = tid * 4u; i < vocab4; i += 4096u) {
        float4 vv = *(device const float4*)(logits + i);
        sum_e += exp(vv.x - max1) + exp(vv.y - max1) + exp(vv.z - max1) + exp(vv.w - max1);
    }
    for (uint i = vocab4 + tid; i < p.vocab; i += 1024u) {
        sum_e += exp(logits[i] - max1);
    }
    float wsum = simd_sum(sum_e);
    if (lane == 0u) s_sum[sg] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(s_sum[lane]);
        if (lane == 0u) {
            float inv = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
            out_top1_tok[0] = best1;
            out_top1_prob[p.out_idx] = inv;
            out_top2_tok[p.out_idx] = best2;
            out_top2_prob[p.out_idx] = (p.vocab > 1u) ? (exp(max2 - max1) * inv) : 0.0f;
        }
    }
}

struct MhcPostAdd2Params {
    uint n_tokens;
    uint num_streams;
    uint dim;
};

kernel void dsv41_mhc_post_add2_bf16(
    device const bfloat* residual [[buffer(0)]],
    device const bfloat* branch_a [[buffer(1)]],
    device const bfloat* branch_b [[buffer(2)]],
    device const float* post [[buffer(3)]],
    device const float* comb [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant MhcPostAdd2Params& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint t = gid.z;
    uint k = gid.y;
    if (t >= p.n_tokens || k >= p.num_streams) return;
    ulong dim_u64 = ulong(p.dim);
    ulong hc_u64 = ulong(p.num_streams);
    float pk = post[ulong(t) * hc_u64 + ulong(k)];
    ulong comb_base = ulong(t) * hc_u64 * hc_u64 + ulong(k);
    ulong res_t_base = ulong(t) * hc_u64 * dim_u64;
    ulong br_t_base = ulong(t) * dim_u64;
    ulong out_base = res_t_base + ulong(k) * dim_u64;

    if ((p.dim & 3u) == 0u) {
        uint d4 = gid.x * 4u;
        if (d4 >= p.dim) return;
        float4 ba = float4(*(device const bfloat4*)(branch_a + br_t_base + ulong(d4)));
        float4 bb = float4(*(device const bfloat4*)(branch_b + br_t_base + ulong(d4)));
        float4 acc = (ba + bb) * pk;
        for (uint j = 0u; j < p.num_streams; ++j) {
            float cjk = comb[comb_base + ulong(j) * hc_u64];
            float4 rj = float4(*(device const bfloat4*)(residual + res_t_base + ulong(j) * dim_u64 + ulong(d4)));
            acc = fma(rj, float4(cjk), acc);
        }
        *(device bfloat4*)(out + out_base + ulong(d4)) = bfloat4(acc);
    } else {
        uint d = gid.x;
        if (d >= p.dim) return;
        float acc = (float(branch_a[br_t_base + ulong(d)]) + float(branch_b[br_t_base + ulong(d)])) * pk;
        for (uint j = 0u; j < p.num_streams; ++j) {
            float cjk = comb[comb_base + ulong(j) * hc_u64];
            acc = fma(float(residual[res_t_base + ulong(j) * dim_u64 + ulong(d)]), cjk, acc);
        }
        out[out_base + ulong(d)] = bfloat(acc);
    }
}

struct CompPoolRmsNormParams {
    uint seq_len;
    uint hd;
    uint start_pos;
    uint ratio;
    float eps;
    uint record_undo;
};

kernel void dsv41_comp_pool_rmsnorm(
    device const ushort* comp_raw [[buffer(0)]],
    device const ushort* comp_sc_all [[buffer(1)]],
    device float* comp_kv_state [[buffer(2)]],
    device float* comp_score_state [[buffer(3)]],
    device const float* norm_w [[buffer(4)]],
    device ushort* comp_normed [[buffer(5)]],
    device uint* cpos [[buffer(6)]],
    device float* undo_kv [[buffer(7)]],
    device float* undo_sc [[buffer(8)]],
    constant CompPoolRmsNormParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_warps [[simdgroups_per_threadgroup]]
) {
    threadgroup float s_warp[8];
    uint out_idx = 0u;
    for (uint t = 0u; t < p.seq_len; ++t) {
        uint pos = p.start_pos + t;
        uint c_slot = pos % p.ratio;
        ulong slot_base = ulong(c_slot) * ulong(p.hd);
        ulong tok_base = ulong(t) * ulong(p.hd);
        for (uint j = tid; j < p.hd; j += 128u) {
            if (p.record_undo != 0u) {
                undo_kv[tok_base + ulong(j)] = comp_kv_state[slot_base + ulong(j)];
                undo_sc[tok_base + ulong(j)] = comp_score_state[slot_base + ulong(j)];
            }
            comp_kv_state[slot_base + ulong(j)] = dsv41_bf16_to_f32(comp_raw[tok_base + ulong(j)]);
            comp_score_state[slot_base + ulong(j)] =
                dsv41_bf16_to_f32(comp_sc_all[tok_base + ulong(j)]);
        }
        if ((pos + 1u) % p.ratio == 0u) {
            float pooled_reg[8];
            float local_ss = 0.0f;
            uint n_elem = 0u;
            for (uint j = tid; j < p.hd; j += 128u) {
                float m = comp_score_state[ulong(j)];
                for (uint s = 1u; s < p.ratio; ++s) {
                    m = max(m, comp_score_state[ulong(s) * ulong(p.hd) + ulong(j)]);
                }
                float sum_e = 0.0f;
                float val = 0.0f;
                for (uint s = 0u; s < p.ratio; ++s) {
                    ulong idx = ulong(s) * ulong(p.hd) + ulong(j);
                    float e = exp(comp_score_state[idx] - m);
                    sum_e += e;
                    val = fma(e, comp_kv_state[idx], val);
                }
                float pv = val / sum_e;
                pooled_reg[n_elem++] = pv;
                local_ss = fma(pv, pv, local_ss);
            }
            float warp_ss = simd_sum(local_ss);
            if (simd_lane == 0u) {
                s_warp[simd_id] = warp_ss;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u) {
                float v = (simd_lane < n_warps) ? s_warp[simd_lane] : 0.0f;
                float total_ss = simd_sum(v);
                if (simd_lane == 0u) {
                    s_warp[0] = 1.0f / sqrt(total_ss / float(p.hd) + p.eps);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv_rms = s_warp[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ulong out_base = ulong(out_idx) * ulong(p.hd);
            uint k = 0u;
            for (uint j = tid; j < p.hd; j += 128u) {
                float y = pooled_reg[k++] * inv_rms * norm_w[j];
                comp_normed[out_base + ulong(j)] = dsv41_f32_to_bf16(y);
            }
            if (tid == 0u) {
                cpos[out_idx] = pos + 1u - p.ratio;
            }
            out_idx += 1u;
        }
    }
}
";

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf16ToF32ScaleParams {
    n: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ElemNParams {
    n: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FillI32Params {
    n: u32,
    val: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IndexerCausalMaskParams {
    seq_len: u32,
    comp_len_max: u32,
    start_pos: u32,
    ratio: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BlockMaxScoresParams {
    seq_len: u32,
    comp_len_max: u32,
    num_blocks: u32,
    block_size: u32,
    start_pos: u32,
    ratio: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MarkSelectedBlocksParams {
    seq_len: u32,
    topk_n: u32,
    num_blocks: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ApplyBlockMaskParams {
    seq_len: u32,
    comp_len_max: u32,
    block_size: u32,
    num_blocks: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
#[expect(dead_code, reason = "kept for legacy gather_rows_i32_* parity kernels")]
struct GatherRowsParams {
    n_idx: u32,
    row_dim: u32,
    dst_row_offset: u32,
    max_src_rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BuildSwaPlusTopkParams {
    seq_len: u32,
    start_pos: u32,
    win: u32,
    win_valid_max: u32,
    n_comp_slots: u32,
    comp_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct InitPreMixParams {
    seq_len: u32,
    hc_mult: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedExpandParams {
    n_toks: u32,
    hc_mult: u32,
    dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct StreamMeanScatterParams {
    n_toks: u32,
    hc_mult: u32,
    dim: u32,
    n_targets: u32,
    target_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PackGroupedParams {
    seq_len: u32,
    total_stride: u32,
    group_offset: u32,
    group_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WriteSwaRingParams {
    start_pos: u32,
    n_rows: u32,
    win_size: u32,
    head_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CopySwaRingOrderedParams {
    seq_len: u32,
    win_size: u32,
    head_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FillDenseKvIdxsParams {
    rows: u32,
    max_k: u32,
    base_valid: u32,
    causal_step: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsparkConfidenceDotParams {
    d: u32,
    mrank: u32,
    out_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FillPosIdsParams {
    start_pos: u32,
    seq_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TopSoftmaxProbParams {
    vocab: u32,
    out_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MhcPostAdd2Params {
    n_tokens: u32,
    num_streams: u32,
    dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CompPoolRmsNormParams {
    seq_len: u32,
    hd: u32,
    start_pos: u32,
    ratio: u32,
    eps: f32,
    record_undo: u32,
}

pub(super) struct Dsv41MetalGlueKernels {
    _lib: MetalLibrary,
    bf16_to_f32_scale: MetalPipeline,
    add_f32_bf16_to_f32: MetalPipeline,
    add_f32_f32_to_f32: MetalPipeline,
    zero_u8: MetalPipeline,
    fill_i32: MetalPipeline,
    indexer_causal_mask_f32: MetalPipeline,
    block_max_scores_f32: MetalPipeline,
    mark_selected_blocks_u8: MetalPipeline,
    apply_block_mask_f32: MetalPipeline,
    #[expect(dead_code, reason = "replaced by fused stage_swa_and_gather_bf16")]
    gather_rows_i32_bf16: MetalPipeline,
    #[expect(dead_code, reason = "replaced by fused stage_swa_and_gather_nvfp4")]
    gather_rows_i32_nvfp4: MetalPipeline,
    #[expect(dead_code, reason = "compiled for NVFP4 KV dequant gather parity")]
    gather_dequant_nvfp4_i32_bf16: MetalPipeline,
    build_swa_plus_topk_idxs_i32: MetalPipeline,
    init_pre_mix_f32: MetalPipeline,
    embed_gather_expand_bf16: MetalPipeline,
    expand_hc_bf16: MetalPipeline,
    stream_mean_scatter_bf16: MetalPipeline,
    pack_grouped_bf16: MetalPipeline,
    unpack_grouped_bf16: MetalPipeline,
    write_swa_ring_bf16: MetalPipeline,
    #[expect(dead_code, reason = "compiled for ordered SWA ring copy parity")]
    copy_swa_ring_ordered_bf16: MetalPipeline,
    fill_dense_kv_idxs: MetalPipeline,
    dspark_confidence_dot: MetalPipeline,
    fill_pos_ids_u32: MetalPipeline,
    #[expect(dead_code, reason = "compiled for top-1 softmax probability parity")]
    top1_softmax_prob_f32: MetalPipeline,
    top2_softmax_probs_f32: MetalPipeline,
    mhc_post_add2_bf16: MetalPipeline,
    comp_pool_rmsnorm: MetalPipeline,
}

impl Dsv41MetalGlueKernels {
    pub(super) fn compile(dev: &MetalDevice) -> Result<Self> {
        let lib = dev
            .compile_source(DSV41_GLUE_METAL_SRC)
            .context("compiling DeepSeek-V4.1 Metal glue shaders")?;
        let p = |name: &str| dev.create_pipeline(&lib, name);
        Ok(Self {
            bf16_to_f32_scale: p("dsv41_bf16_to_f32_scale")?,
            add_f32_bf16_to_f32: p("dsv41_add_f32_bf16_to_f32")?,
            add_f32_f32_to_f32: p("dsv41_add_f32_f32_to_f32")?,
            zero_u8: p("dsv41_zero_u8")?,
            fill_i32: p("dsv41_fill_i32")?,
            indexer_causal_mask_f32: p("dsv41_indexer_causal_mask_f32")?,
            block_max_scores_f32: p("dsv41_block_max_scores_f32")?,
            mark_selected_blocks_u8: p("dsv41_mark_selected_blocks_u8")?,
            apply_block_mask_f32: p("dsv41_apply_block_mask_f32")?,
            gather_rows_i32_bf16: p("dsv41_gather_rows_i32_bf16")?,
            gather_rows_i32_nvfp4: p("dsv41_gather_rows_i32_nvfp4")?,
            gather_dequant_nvfp4_i32_bf16: p("dsv41_gather_dequant_nvfp4_i32_bf16")?,
            build_swa_plus_topk_idxs_i32: p("dsv41_build_swa_plus_topk_idxs_i32")?,
            init_pre_mix_f32: p("dsv41_init_pre_mix_f32")?,
            embed_gather_expand_bf16: p("dsv41_embed_gather_expand_bf16")?,
            expand_hc_bf16: p("dsv41_expand_hc_bf16")?,
            stream_mean_scatter_bf16: p("dsv41_stream_mean_scatter_bf16")?,
            pack_grouped_bf16: p("dsv41_pack_grouped_bf16")?,
            unpack_grouped_bf16: p("dsv41_unpack_grouped_bf16")?,
            write_swa_ring_bf16: p("dsv41_write_swa_ring_bf16")?,
            copy_swa_ring_ordered_bf16: p("dsv41_copy_swa_ring_ordered_bf16")?,
            fill_dense_kv_idxs: p("dsv41_fill_dense_kv_idxs")?,
            dspark_confidence_dot: p("dsv41_dspark_confidence_dot")?,
            fill_pos_ids_u32: p("dsv41_fill_pos_ids_u32")?,
            top1_softmax_prob_f32: p("dsv41_top1_softmax_prob_f32")?,
            top2_softmax_probs_f32: p("dsv41_top2_softmax_probs_f32")?,
            mhc_post_add2_bf16: p("dsv41_mhc_post_add2_bf16")?,
            comp_pool_rmsnorm: p("dsv41_comp_pool_rmsnorm")?,
            _lib: lib,
        })
    }

    pub(super) fn bf16_to_f32_scale(
        &self,
        cmd: &mut MetalCmdEncoder,
        src: (&MetalBuffer, u64),
        dst: (&MetalBuffer, u64),
        n: usize,
        scale: f32,
    ) {
        if n == 0 {
            return;
        }
        cmd.dispatch(
            &self.bf16_to_f32_scale,
            ((n as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            &[src, dst],
            Some(&Bf16ToF32ScaleParams { n: n as u32, scale }),
        );
    }

    pub(super) fn add_f32_bf16_to_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        a: (&MetalBuffer, u64),
        b: (&MetalBuffer, u64),
        dst: (&MetalBuffer, u64),
        n: usize,
    ) {
        if n == 0 {
            return;
        }
        cmd.dispatch(
            &self.add_f32_bf16_to_f32,
            ((n as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            &[a, b, dst],
            Some(&ElemNParams { n: n as u32 }),
        );
    }

    pub(super) fn add_f32_f32_to_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        a: (&MetalBuffer, u64),
        b: (&MetalBuffer, u64),
        dst: (&MetalBuffer, u64),
        n: usize,
    ) {
        if n == 0 {
            return;
        }
        cmd.dispatch(
            &self.add_f32_f32_to_f32,
            ((n as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            &[a, b, dst],
            Some(&ElemNParams { n: n as u32 }),
        );
    }

    pub(super) fn zero_u8(&self, cmd: &mut MetalCmdEncoder, dst: (&MetalBuffer, u64), n: usize) {
        if n == 0 {
            return;
        }
        cmd.dispatch(
            &self.zero_u8,
            ((n as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            &[dst],
            Some(&ElemNParams { n: n as u32 }),
        );
    }

    pub(super) fn fill_i32(
        &self,
        cmd: &mut MetalCmdEncoder,
        dst: (&MetalBuffer, u64),
        n: usize,
        val: i32,
    ) {
        if n == 0 {
            return;
        }
        cmd.dispatch(
            &self.fill_i32,
            ((n as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            &[dst],
            Some(&FillI32Params { n: n as u32, val }),
        );
    }

    pub(super) fn indexer_causal_mask_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        scores: (&MetalBuffer, u64),
        seq_len: usize,
        comp_len_max: usize,
        start_pos: usize,
        ratio: usize,
    ) {
        if seq_len == 0 || comp_len_max == 0 {
            return;
        }
        cmd.dispatch(
            &self.indexer_causal_mask_f32,
            ((comp_len_max as u32).div_ceil(256), seq_len as u32, 1),
            (256, 1, 1),
            &[scores],
            Some(&IndexerCausalMaskParams {
                seq_len: seq_len as u32,
                comp_len_max: comp_len_max as u32,
                start_pos: start_pos as u32,
                ratio: ratio as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn block_max_scores_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        scores: (&MetalBuffer, u64),
        block_scores: (&MetalBuffer, u64),
        seq_len: usize,
        comp_len_max: usize,
        num_blocks: usize,
        block_size: usize,
        start_pos: usize,
        ratio: usize,
    ) {
        if seq_len == 0 || num_blocks == 0 {
            return;
        }
        cmd.dispatch(
            &self.block_max_scores_f32,
            ((num_blocks as u32).div_ceil(256), seq_len as u32, 1),
            (256, 1, 1),
            &[scores, block_scores],
            Some(&BlockMaxScoresParams {
                seq_len: seq_len as u32,
                comp_len_max: comp_len_max as u32,
                num_blocks: num_blocks as u32,
                block_size: block_size as u32,
                start_pos: start_pos as u32,
                ratio: ratio as u32,
            }),
        );
    }

    pub(super) fn mark_selected_blocks_u8(
        &self,
        cmd: &mut MetalCmdEncoder,
        topk_blocks: (&MetalBuffer, u64),
        block_mask: (&MetalBuffer, u64),
        seq_len: usize,
        topk_n: usize,
        num_blocks: usize,
    ) {
        if seq_len == 0 || topk_n == 0 || num_blocks == 0 {
            return;
        }
        cmd.dispatch(
            &self.mark_selected_blocks_u8,
            ((topk_n as u32).div_ceil(256), seq_len as u32, 1),
            (256, 1, 1),
            &[topk_blocks, block_mask],
            Some(&MarkSelectedBlocksParams {
                seq_len: seq_len as u32,
                topk_n: topk_n as u32,
                num_blocks: num_blocks as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn apply_block_mask_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        scores: (&MetalBuffer, u64),
        block_mask: (&MetalBuffer, u64),
        seq_len: usize,
        comp_len_max: usize,
        block_size: usize,
        num_blocks: usize,
    ) {
        if seq_len == 0 || comp_len_max == 0 {
            return;
        }
        cmd.dispatch(
            &self.apply_block_mask_f32,
            ((comp_len_max as u32).div_ceil(256), seq_len as u32, 1),
            (256, 1, 1),
            &[scores, block_mask],
            Some(&ApplyBlockMaskParams {
                seq_len: seq_len as u32,
                comp_len_max: comp_len_max as u32,
                block_size: block_size as u32,
                num_blocks: num_blocks as u32,
            }),
        );
    }

    #[expect(dead_code, reason = "replaced by fused stage_swa_and_gather_bf16")]
    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn gather_rows_i32_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        src: (&MetalBuffer, u64),
        indices: (&MetalBuffer, u64),
        dst: (&MetalBuffer, u64),
        n_idx: usize,
        row_dim: usize,
        dst_row_offset: usize,
        max_src_rows: usize,
    ) {
        if n_idx == 0 {
            return;
        }
        cmd.dispatch(
            &self.gather_rows_i32_bf16,
            (n_idx as u32, (row_dim as u32).div_ceil(256), 1),
            (256, 1, 1),
            &[src, indices, dst],
            Some(&GatherRowsParams {
                n_idx: n_idx as u32,
                row_dim: row_dim as u32,
                dst_row_offset: dst_row_offset as u32,
                max_src_rows: max_src_rows as u32,
            }),
        );
    }

    #[expect(dead_code, reason = "replaced by fused stage_swa_and_gather_nvfp4")]
    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn gather_rows_i32_nvfp4(
        &self,
        cmd: &mut MetalCmdEncoder,
        src_q: (&MetalBuffer, u64),
        src_s: (&MetalBuffer, u64),
        indices: (&MetalBuffer, u64),
        dst_q: (&MetalBuffer, u64),
        dst_s: (&MetalBuffer, u64),
        n_idx: usize,
        head_dim: usize,
        dst_row_offset: usize,
        max_src_rows: usize,
    ) {
        if n_idx == 0 {
            return;
        }
        let half_d = head_dim / 2;
        cmd.dispatch(
            &self.gather_rows_i32_nvfp4,
            (n_idx as u32, (half_d as u32).div_ceil(256), 1),
            (256, 1, 1),
            &[src_q, src_s, indices, dst_q, dst_s],
            Some(&GatherRowsParams {
                n_idx: n_idx as u32,
                row_dim: head_dim as u32,
                dst_row_offset: dst_row_offset as u32,
                max_src_rows: max_src_rows as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn build_swa_plus_topk_idxs_i32(
        &self,
        cmd: &mut MetalCmdEncoder,
        topk_i32: (&MetalBuffer, u64),
        out_idxs: (&MetalBuffer, u64),
        seq_len: usize,
        start_pos: usize,
        win: usize,
        win_valid_max: usize,
        n_comp_slots: usize,
        comp_len: usize,
    ) {
        let max_k = win_valid_max + n_comp_slots;
        if seq_len == 0 || max_k == 0 {
            return;
        }
        cmd.dispatch(
            &self.build_swa_plus_topk_idxs_i32,
            ((max_k as u32).div_ceil(256), seq_len as u32, 1),
            (256, 1, 1),
            &[topk_i32, out_idxs],
            Some(&BuildSwaPlusTopkParams {
                seq_len: seq_len as u32,
                start_pos: start_pos as u32,
                win: win as u32,
                win_valid_max: win_valid_max as u32,
                n_comp_slots: n_comp_slots as u32,
                comp_len: comp_len as u32,
            }),
        );
    }

    pub(super) fn init_pre_mix_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        dst: (&MetalBuffer, u64),
        seq_len: usize,
        hc_mult: usize,
    ) {
        let total = seq_len * hc_mult;
        if total == 0 {
            return;
        }
        cmd.dispatch(
            &self.init_pre_mix_f32,
            ((total as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            &[dst],
            Some(&InitPreMixParams {
                seq_len: seq_len as u32,
                hc_mult: hc_mult as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn embed_gather_expand_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        table: (&MetalBuffer, u64),
        tok_ids: (&MetalBuffer, u64),
        out: (&MetalBuffer, u64),
        n_toks: usize,
        hc_mult: usize,
        dim: usize,
    ) {
        if n_toks == 0 {
            return;
        }
        cmd.dispatch(
            &self.embed_gather_expand_bf16,
            ((dim as u32).div_ceil(256), n_toks as u32, 1),
            (256, 1, 1),
            &[table, tok_ids, out],
            Some(&EmbedExpandParams {
                n_toks: n_toks as u32,
                hc_mult: hc_mult as u32,
                dim: dim as u32,
            }),
        );
    }

    pub(super) fn expand_hc_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        src: (&MetalBuffer, u64),
        dst: (&MetalBuffer, u64),
        n_toks: usize,
        hc_mult: usize,
        dim: usize,
    ) {
        if n_toks == 0 {
            return;
        }
        cmd.dispatch(
            &self.expand_hc_bf16,
            ((dim as u32).div_ceil(256), n_toks as u32, 1),
            (256, 1, 1),
            &[src, dst],
            Some(&EmbedExpandParams {
                n_toks: n_toks as u32,
                hc_mult: hc_mult as u32,
                dim: dim as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn stream_mean_scatter_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        h: (&MetalBuffer, u64),
        dst: (&MetalBuffer, u64),
        n_toks: usize,
        hc_mult: usize,
        dim: usize,
        n_targets: usize,
        target_idx: usize,
    ) {
        if n_toks == 0 {
            return;
        }
        cmd.dispatch(
            &self.stream_mean_scatter_bf16,
            ((dim as u32).div_ceil(256), n_toks as u32, 1),
            (256, 1, 1),
            &[h, dst],
            Some(&StreamMeanScatterParams {
                n_toks: n_toks as u32,
                hc_mult: hc_mult as u32,
                dim: dim as u32,
                n_targets: n_targets as u32,
                target_idx: target_idx as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn pack_grouped_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        src: (&MetalBuffer, u64),
        dst: (&MetalBuffer, u64),
        seq_len: usize,
        total_stride: usize,
        group_offset: usize,
        group_len: usize,
    ) {
        if seq_len == 0 || group_len == 0 {
            return;
        }
        cmd.dispatch(
            &self.pack_grouped_bf16,
            ((group_len as u32).div_ceil(256), seq_len as u32, 1),
            (256, 1, 1),
            &[src, dst],
            Some(&PackGroupedParams {
                seq_len: seq_len as u32,
                total_stride: total_stride as u32,
                group_offset: group_offset as u32,
                group_len: group_len as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn unpack_grouped_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        src: (&MetalBuffer, u64),
        dst: (&MetalBuffer, u64),
        seq_len: usize,
        total_stride: usize,
        group_offset: usize,
        group_len: usize,
    ) {
        if seq_len == 0 || group_len == 0 {
            return;
        }
        cmd.dispatch(
            &self.unpack_grouped_bf16,
            ((group_len as u32).div_ceil(256), seq_len as u32, 1),
            (256, 1, 1),
            &[src, dst],
            Some(&PackGroupedParams {
                seq_len: seq_len as u32,
                total_stride: total_stride as u32,
                group_offset: group_offset as u32,
                group_len: group_len as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn write_swa_ring_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        src: (&MetalBuffer, u64),
        ring: (&MetalBuffer, u64),
        start_pos: usize,
        n_rows: usize,
        win_size: usize,
        head_dim: usize,
    ) {
        if n_rows == 0 {
            return;
        }
        let skip = n_rows.saturating_sub(win_size);
        let eff_rows = n_rows - skip;
        let eff_src = (src.0, src.1 + (skip * head_dim * size_of::<u16>()) as u64);
        let eff_pos = start_pos + skip;
        cmd.dispatch(
            &self.write_swa_ring_bf16,
            ((head_dim as u32).div_ceil(256), eff_rows as u32, 1),
            (256, 1, 1),
            &[eff_src, ring],
            Some(&WriteSwaRingParams {
                start_pos: eff_pos as u32,
                n_rows: eff_rows as u32,
                win_size: win_size as u32,
                head_dim: head_dim as u32,
            }),
        );
    }

    #[expect(dead_code, reason = "kept for ordered SWA ring extraction")]
    pub(super) fn copy_swa_ring_ordered_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        ring: (&MetalBuffer, u64),
        dst: (&MetalBuffer, u64),
        seq_len: usize,
        win_size: usize,
        head_dim: usize,
    ) {
        let win_len = seq_len.min(win_size);
        if win_len == 0 {
            return;
        }
        cmd.dispatch(
            &self.copy_swa_ring_ordered_bf16,
            ((head_dim as u32).div_ceil(256), win_len as u32, 1),
            (256, 1, 1),
            &[ring, dst],
            Some(&CopySwaRingOrderedParams {
                seq_len: seq_len as u32,
                win_size: win_size as u32,
                head_dim: head_dim as u32,
            }),
        );
    }

    pub(super) fn fill_dense_kv_idxs(
        &self,
        cmd: &mut MetalCmdEncoder,
        idxs: (&MetalBuffer, u64),
        rows: usize,
        max_k: usize,
        base_valid: usize,
        causal_step: bool,
    ) {
        if rows == 0 || max_k == 0 {
            return;
        }
        cmd.dispatch(
            &self.fill_dense_kv_idxs,
            ((max_k as u32).div_ceil(256), rows as u32, 1),
            (256, 1, 1),
            &[idxs],
            Some(&FillDenseKvIdxsParams {
                rows: rows as u32,
                max_k: max_k as u32,
                base_valid: base_valid as u32,
                causal_step: u32::from(causal_step),
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn dspark_confidence_dot(
        &self,
        cmd: &mut MetalCmdEncoder,
        x_slot: (&MetalBuffer, u64),
        m_emb: (&MetalBuffer, u64),
        proj: (&MetalBuffer, u64),
        out_conf: (&MetalBuffer, u64),
        d: usize,
        mrank: usize,
        out_idx: usize,
    ) {
        cmd.dispatch(
            &self.dspark_confidence_dot,
            (1, 1, 1),
            (256, 1, 1),
            &[x_slot, m_emb, proj, out_conf],
            Some(&DsparkConfidenceDotParams {
                d: d as u32,
                mrank: mrank as u32,
                out_idx: out_idx as u32,
            }),
        );
    }

    pub(super) fn fill_pos_ids_u32(
        &self,
        cmd: &mut MetalCmdEncoder,
        dst: (&MetalBuffer, u64),
        start_pos: usize,
        seq_len: usize,
    ) {
        if seq_len == 0 {
            return;
        }
        cmd.dispatch(
            &self.fill_pos_ids_u32,
            ((seq_len as u32).div_ceil(64), 1, 1),
            (64, 1, 1),
            &[dst],
            Some(&FillPosIdsParams {
                start_pos: start_pos as u32,
                seq_len: seq_len as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn top2_softmax_probs_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        logits: (&MetalBuffer, u64),
        out_top1_tok: (&MetalBuffer, u64),
        out_top1_prob: (&MetalBuffer, u64),
        out_top2_tok: (&MetalBuffer, u64),
        out_top2_prob: (&MetalBuffer, u64),
        vocab: usize,
        out_idx: usize,
    ) {
        cmd.dispatch(
            &self.top2_softmax_probs_f32,
            (1, 1, 1),
            (1024, 1, 1),
            &[
                logits,
                out_top1_tok,
                out_top1_prob,
                out_top2_tok,
                out_top2_prob,
            ],
            Some(&TopSoftmaxProbParams {
                vocab: vocab as u32,
                out_idx: out_idx as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "fused mhc_post_add2 ABI")]
    pub(super) fn mhc_post_add2_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        residual: (&MetalBuffer, u64),
        branch_a: (&MetalBuffer, u64),
        branch_b: (&MetalBuffer, u64),
        post: (&MetalBuffer, u64),
        comb: (&MetalBuffer, u64),
        out: (&MetalBuffer, u64),
        n_tokens: usize,
        num_streams: usize,
        dim: usize,
    ) {
        if n_tokens == 0 || num_streams == 0 || dim == 0 {
            return;
        }
        let work_x = if dim.is_multiple_of(4) { dim / 4 } else { dim };
        cmd.dispatch(
            &self.mhc_post_add2_bf16,
            (
                (work_x as u32).div_ceil(256),
                num_streams as u32,
                n_tokens as u32,
            ),
            (256, 1, 1),
            &[residual, branch_a, branch_b, post, comb, out],
            Some(&MhcPostAdd2Params {
                n_tokens: n_tokens as u32,
                num_streams: num_streams as u32,
                dim: dim as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    pub(super) fn comp_pool_rmsnorm(
        &self,
        cmd: &mut MetalCmdEncoder,
        comp_raw: (&MetalBuffer, u64),
        comp_sc_all: (&MetalBuffer, u64),
        comp_kv_state: (&MetalBuffer, u64),
        comp_score_state: (&MetalBuffer, u64),
        norm_w: (&MetalBuffer, u64),
        comp_normed: (&MetalBuffer, u64),
        cpos: (&MetalBuffer, u64),
        undo_kv: (&MetalBuffer, u64),
        undo_sc: (&MetalBuffer, u64),
        seq_len: usize,
        hd: usize,
        start_pos: usize,
        ratio: usize,
        eps: f32,
        record_undo: bool,
    ) {
        if seq_len == 0 {
            return;
        }
        cmd.dispatch(
            &self.comp_pool_rmsnorm,
            (1, 1, 1),
            (128, 1, 1),
            &[
                comp_raw,
                comp_sc_all,
                comp_kv_state,
                comp_score_state,
                norm_w,
                comp_normed,
                cpos,
                undo_kv,
                undo_sc,
            ],
            Some(&CompPoolRmsNormParams {
                seq_len: seq_len as u32,
                hd: hd as u32,
                start_pos: start_pos as u32,
                ratio: ratio as u32,
                eps,
                record_undo: u32::from(record_undo),
            }),
        );
    }
}
