//! High-throughput fused Metal compute shaders for DeepSeek-V4.1:
//! - Zero-blit compute buffer copy (`dsv41_copy_u32`)
//! - Fused SWA ring write + rollback undo + optional stage (`BF16` and block-16 `NVFP4`)
//! - Fused SWA ring stage + compressed top-K gather (`BF16` and `NVFP4`)
//! - Zero-barrier, zero-TG-memory direct SWA + compressed NVFP4 attention (`head_dim == 512`)
//! - Single-shot wrapped-ring + compressed top-K index builder (`seq_len <= win`)
//! - Single-dispatch grouped `wo_a` (`FP8 B32 UE8M0` and `BF16`, `grid.z = o_groups`, scalar regs)
//! - Fused mHC RMSNorm+projection + scaled Sinkhorn (`4 -> 2` dispatches, 1x `fn_w` read at `T<=8`)
//! - Multi-token BF16 GEMM with fused F32 scaling (`router` / `indexer.weights_proj`)
//! - Fused FP8 `shared_w1+w3+clipped_swiglu` and `shared_w2+residual_add`

use anyhow::{Context as _, Result};

use crate::metal::device::{
    MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
};

const DSV41_FUSED_METAL_SRC: &str = r"
#include <metal_stdlib>
using namespace metal;

static inline float fused_e4m3_to_f32(uchar bits) {
    uint b = uint(bits);
    uint sign = (b & 0x80u) << 24u;
    uint em = b & 0x7fu;
    float norm = as_type<float>(sign | ((em + 960u) << 20u));
    float sub = as_type<float>(sign | as_type<uint>(float(em) * 0.001953125f));
    return select(select(norm, sub, em < 8u), 0.0f, em == 127u);
}

static inline float fused_ue8m0_to_f32(uchar bits) {
    uint b = uint(bits);
    return as_type<float>((b == 0u) ? 0x00400000u : (b << 23u));
}

static inline uchar fused_f32_to_fp8_e4m3_bits(float v) {
    uint sign = (v < 0.0f) ? 0x80u : 0u;
    float a = clamp(abs(v), 0.0f, 448.0f);
    if (a < 0.015625f) {
        int sm = int(rint(a * 512.0f));
        if (sm <= 0) return uchar(sign);
        if (sm >= 8) return uchar(sign | (1u << 3u));
        return uchar(sign | uint(sm));
    }
    int e;
    float m = frexp(a, e);
    int exp_biased = e + 6;
    int mant = int(rint((m * 2.0f - 1.0f) * 8.0f));
    if (mant >= 8) { mant = 0; exp_biased += 1; }
    if (exp_biased >= 15) { exp_biased = 15; if (mant > 6) mant = 6; }
    return uchar(sign | (uint(exp_biased) << 3u) | uint(mant));
}

static inline uchar fused_f32_to_e2m1_nibble(float v) {
    uchar sign = (v < 0.0f) ? 8u : 0u;
    float a = min(abs(v), 6.0f);
    uchar code = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :
                 (a < 1.75f) ? 3u : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u :
                 (a < 5.00f) ? 6u : 7u;
    return uchar(sign | code);
}

static inline float4 fused_e2m1_u16_to_f4(uint w16) {
    ushort4 n = ushort4(
        ushort(w16 & 0x000fu),
        ushort((w16 >> 4u) & 0x000fu),
        ushort((w16 >> 8u) & 0x000fu),
        ushort((w16 >> 12u) & 0x000fu)
    );
    ushort4 mag = n & ushort4(7u);
    ushort4 sgn = (n & ushort4(8u)) << 12u;
    ushort4 norm = ushort4(0x3800u) + (mag << 9u);
    ushort4 sub = select(ushort4(0x0000u), ushort4(0x3800u), mag == ushort4(1u));
    return float4(as_type<half4>(sgn | select(norm, sub, mag < ushort4(2u))));
}

static inline float fused_sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// Helper macro to accumulate 4 elements into one scalar accumulator (100% register resident).
#define FMA4(acc, xv, w0, w1, w2, w3) \
    acc = fma(float((xv).x), (w0), acc); \
    acc = fma(float((xv).y), (w1), acc); \
    acc = fma(float((xv).z), (w2), acc); \
    acc = fma(float((xv).w), (w3), acc)

#define FMA4_DUAL(gacc, uacc, xv, gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3) \
    { \
        float _x0 = float((xv).x), _x1 = float((xv).y), _x2 = float((xv).z), _x3 = float((xv).w); \
        gacc = fma(_x0, (gw0), gacc); gacc = fma(_x1, (gw1), gacc); \
        gacc = fma(_x2, (gw2), gacc); gacc = fma(_x3, (gw3), gacc); \
        uacc = fma(_x0, (uw0), uacc); uacc = fma(_x1, (uw1), uacc); \
        uacc = fma(_x2, (uw2), uacc); uacc = fma(_x3, (uw3), uacc); \
    }

// ---------------------------------------------------------------------------
// 1. Zero-blit compute buffer copy (4-byte aligned, 4 words/thread)
// ---------------------------------------------------------------------------
struct CopyU32Params {
    uint n_u32;
};

kernel void dsv41_copy_u32(
    device const uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    constant CopyU32Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint base = gid * 4u;
    if (base + 4u <= p.n_u32) {
        dst[base] = src[base];
        dst[base + 1u] = src[base + 1u];
        dst[base + 2u] = src[base + 2u];
        dst[base + 3u] = src[base + 3u];
    } else {
        for (uint i = base; i < p.n_u32; ++i) {
            dst[i] = src[i];
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Fused SWA ring write + undo + optional stage (BF16 & NVFP4)
// ---------------------------------------------------------------------------
struct SwaWriteUndoParams {
    uint start_pos;
    uint n_rows;
    uint win_size;
    uint head_dim;
    uint record_undo;
    uint stage_row_offset;
    uint do_stage;
};

kernel void dsv41_swa_ring_write_undo_bf16(
    device const ushort* src [[buffer(0)]],
    device ushort* ring [[buffer(1)]],
    device ushort* undo [[buffer(2)]],
    device ushort* stage [[buffer(3)]],
    constant SwaWriteUndoParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint t = gid.y;
    if (j >= p.head_dim || t >= p.n_rows) return;
    uint slot = (p.start_pos + t) % p.win_size;
    ulong hd = ulong(p.head_dim);
    ulong src_idx = ulong(t) * hd + ulong(j);
    ulong ring_idx = ulong(slot) * hd + ulong(j);
    ushort v = src[src_idx];
    if (p.record_undo != 0u) {
        undo[src_idx] = ring[ring_idx];
    }
    ring[ring_idx] = v;
    if (p.do_stage != 0u) {
        stage[ulong(p.stage_row_offset + t) * hd + ulong(j)] = v;
    }
}

kernel void dsv41_swa_quant_write_undo_nvfp4(
    device const bfloat* src [[buffer(0)]],
    device uchar* ring_q [[buffer(1)]],
    device uchar* ring_s [[buffer(2)]],
    device uchar* undo_q [[buffer(3)]],
    device uchar* undo_s [[buffer(4)]],
    device uchar* stage_q [[buffer(5)]],
    device uchar* stage_s [[buffer(6)]],
    constant SwaWriteUndoParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint t = tgid;
    if (t >= p.n_rows) return;
    uint n_blk = p.head_dim >> 4u;
    uint half_d = p.head_dim >> 1u;
    uint slot = (p.start_pos + t) % p.win_size;
    ulong src_base = ulong(t) * ulong(p.head_dim);
    ulong rq_base = ulong(slot) * ulong(half_d);
    ulong rs_base = ulong(slot) * ulong(n_blk);
    ulong uq_base = ulong(t) * ulong(half_d);
    ulong us_base = ulong(t) * ulong(n_blk);
    ulong sq_base = ulong(p.stage_row_offset + t) * ulong(half_d);
    ulong ss_base = ulong(p.stage_row_offset + t) * ulong(n_blk);

    for (uint b = tid; b < n_blk; b += 64u) {
        float blk[16];
        float bmax = 0.01171875f;
        ulong blk_src = src_base + ulong(b << 4u);
        for (uint j = 0u; j < 16u; ++j) {
            float v = float(src[blk_src + ulong(j)]);
            blk[j] = v;
            bmax = max(bmax, fabs(v));
        }
        uchar sc_u8 = fused_f32_to_fp8_e4m3_bits(min(bmax / 6.0f, 448.0f));
        float sc = fused_e4m3_to_f32(sc_u8);
        float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

        uchar qbytes[8];
        for (uint j = 0u; j < 8u; ++j) {
            uchar q0 = fused_f32_to_e2m1_nibble(blk[j << 1u] * inv_sc);
            uchar q1 = fused_f32_to_e2m1_nibble(blk[(j << 1u) + 1u] * inv_sc);
            qbytes[j] = uchar(uint(q0) | (uint(q1) << 4u));
        }

        ulong q_off = ulong(b << 3u);
        if (p.record_undo != 0u) {
            undo_s[us_base + ulong(b)] = ring_s[rs_base + ulong(b)];
            for (uint j = 0u; j < 8u; ++j) {
                undo_q[uq_base + q_off + ulong(j)] = ring_q[rq_base + q_off + ulong(j)];
            }
        }
        ring_s[rs_base + ulong(b)] = sc_u8;
        for (uint j = 0u; j < 8u; ++j) {
            ring_q[rq_base + q_off + ulong(j)] = qbytes[j];
        }
        if (p.do_stage != 0u) {
            stage_s[ss_base + ulong(b)] = sc_u8;
            for (uint j = 0u; j < 8u; ++j) {
                stage_q[sq_base + q_off + ulong(j)] = qbytes[j];
            }
        }
    }
}

kernel void dsv41_swa_copy_write_undo_nvfp4(
    device const uchar* src_q [[buffer(0)]],
    device const uchar* src_s [[buffer(1)]],
    device uchar* ring_q [[buffer(2)]],
    device uchar* ring_s [[buffer(3)]],
    device uchar* undo_q [[buffer(4)]],
    device uchar* undo_s [[buffer(5)]],
    constant SwaWriteUndoParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint t = tgid.x;
    uint half_d = p.head_dim >> 1u;
    uint n_blk = p.head_dim >> 4u;
    uint j = tgid.y * 256u + tid;
    if (t >= p.n_rows || j >= half_d) return;
    uint slot = (p.start_pos + t) % p.win_size;
    ulong rq_idx = ulong(slot) * ulong(half_d) + ulong(j);
    ulong sq_idx = ulong(t) * ulong(half_d) + ulong(j);
    uchar qv = src_q[sq_idx];
    if (p.record_undo != 0u) {
        undo_q[sq_idx] = ring_q[rq_idx];
    }
    ring_q[rq_idx] = qv;
    if (j < n_blk) {
        ulong rs_idx = ulong(slot) * ulong(n_blk) + ulong(j);
        ulong ss_idx = ulong(t) * ulong(n_blk) + ulong(j);
        uchar sv = src_s[ss_idx];
        if (p.record_undo != 0u) {
            undo_s[ss_idx] = ring_s[rs_idx];
        }
        ring_s[rs_idx] = sv;
    }
}

// ---------------------------------------------------------------------------
// 3. 4-SG Split-K, Pure-ALU E2M1 Direct SWA + Compressed NVFP4 Attention (hd == 512)
// 4 simdgroups (128 threads) per (head, token): 0 barriers in K-loop, 1 merge barrier at end!
// ---------------------------------------------------------------------------
struct DirectAttnNvfp4Params {
    uint n_tokens;
    uint n_heads;
    uint start_pos;
    uint win;
    uint n_comp_slots;
    uint comp_len;
    uint wrapped;
    float softmax_scale;
};

static inline void attn_nvfp4_step_hd512(
    device const uchar* kv_q,
    device const uchar* kv_s,
    ulong kv_row,
    uint lane,
    float4 q0, float4 q1, float4 q2, float4 q3,
    thread float4& a0, thread float4& a1, thread float4& a2, thread float4& a3,
    thread float& max_score, thread float& sum_exp
) {
    float sc = fused_e4m3_to_f32(kv_s[kv_row * 32ul + ulong(lane)]);
    uint2 wq = *(device const uint2*)(kv_q + kv_row * 256ul + ulong(lane) * 8ul);
    float4 v0 = fused_e2m1_u16_to_f4(wq.x);
    float4 v1 = fused_e2m1_u16_to_f4(wq.x >> 16u);
    float4 v2 = fused_e2m1_u16_to_f4(wq.y);
    float4 v3 = fused_e2m1_u16_to_f4(wq.y >> 16u);
    float pdot = ((dot(q0, v0) + dot(q1, v1)) + (dot(q2, v2) + dot(q3, v3))) * sc;
    float score = simd_sum(pdot);
    float new_max = max(max_score, score);
    float alpha = exp2(max_score - new_max);
    float prob = exp2(score - new_max);
    sum_exp = fma(sum_exp, alpha, prob);
    max_score = new_max;
    float ps = prob * sc;
    a0 = fma(v0, float4(ps), a0 * alpha);
    a1 = fma(v1, float4(ps), a1 * alpha);
    a2 = fma(v2, float4(ps), a2 * alpha);
    a3 = fma(v3, float4(ps), a3 * alpha);
}

kernel void dsv41_sparse_kv_attn_direct_nvfp4_hd512(
    device const bfloat* q [[buffer(0)]],
    device const uchar* swa_q [[buffer(1)]],
    device const uchar* swa_s [[buffer(2)]],
    device const uchar* new_q [[buffer(3)]],
    device const uchar* new_s [[buffer(4)]],
    device const uchar* comp_q [[buffer(5)]],
    device const uchar* comp_s [[buffer(6)]],
    device const int* active_topk [[buffer(7)]],
    device const float* attn_sink [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    constant DirectAttnNvfp4Params& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float4 s_o[4][128];

    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.n_tokens) return;
    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.softmax_scale * LOG2E;
    ulong q_off = (ulong(t) * ulong(p.n_heads) + ulong(h)) * 512ul + ulong(lane) * 16ul;
    float4 q0 = float4(*(device const bfloat4*)(q + q_off)) * scale_log2;
    float4 q1 = float4(*(device const bfloat4*)(q + q_off + 4ul)) * scale_log2;
    float4 q2 = float4(*(device const bfloat4*)(q + q_off + 8ul)) * scale_log2;
    float4 q3 = float4(*(device const bfloat4*)(q + q_off + 12ul)) * scale_log2;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float max_score = -1.0000000150474662e30f;
    float sum_exp = 0.0f;

    uint valid_t = min(p.start_pos + t + 1u, p.win);
    if (p.wrapped == 0u) {
        for (uint j = sg; j < valid_t; j += 4u) {
            attn_nvfp4_step_hd512(swa_q, swa_s, ulong(j), lane, q0, q1, q2, q3,
                                  a0, a1, a2, a3, max_score, sum_exp);
        }
    } else {
        uint start_mod = p.start_pos % p.win;
        for (uint j = sg; j < valid_t; j += 4u) {
            uint d_slot = (j + p.win - start_mod) % p.win;
            if (d_slot <= t) {
                attn_nvfp4_step_hd512(new_q, new_s, ulong(d_slot), lane, q0, q1, q2, q3,
                                      a0, a1, a2, a3, max_score, sum_exp);
            } else {
                attn_nvfp4_step_hd512(swa_q, swa_s, ulong(j), lane, q0, q1, q2, q3,
                                      a0, a1, a2, a3, max_score, sum_exp);
            }
        }
    }

    if (p.n_comp_slots > 0u) {
        ulong tk_base = ulong(t) * ulong(p.n_comp_slots);
        for (uint k = sg; k < p.n_comp_slots; k += 4u) {
            int idx = active_topk[tk_base + ulong(k)];
            if (idx >= 0 && uint(idx) < p.comp_len) {
                attn_nvfp4_step_hd512(comp_q, comp_s, ulong(uint(idx)), lane, q0, q1, q2, q3,
                                      a0, a1, a2, a3, max_score, sum_exp);
            }
        }
    }

    if (lane == 0u) {
        s_m[sg] = max_score;
        s_l[sg] = sum_exp;
    }
    uint o_base = lane * 4u;
    s_o[sg][o_base]      = a0;
    s_o[sg][o_base + 1u] = a1;
    s_o[sg][o_base + 2u] = a2;
    s_o[sg][o_base + 3u] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float sink_log2 = attn_sink[ulong(h)] * LOG2E;
        float m0 = s_m[0], m1 = s_m[1], m2 = s_m[2], m3 = s_m[3];
        float l0 = s_l[0], l1 = s_l[1], l2 = s_l[2], l3 = s_l[3];
        float m_final = max(sink_log2, max(max(m0, m1), max(m2, m3)));
        float w0 = (l0 > 0.0f) ? exp2(m0 - m_final) : 0.0f;
        float w1 = (l1 > 0.0f) ? exp2(m1 - m_final) : 0.0f;
        float w2 = (l2 > 0.0f) ? exp2(m2 - m_final) : 0.0f;
        float w3 = (l3 > 0.0f) ? exp2(m3 - m_final) : 0.0f;
        float l_tot = l0 * w0 + l1 * w1 + l2 * w2 + l3 * w3;
        float denom = l_tot + exp2(sink_log2 - m_final);
        float inv_denom = (l_tot > 0.0f) ? (1.0f / denom) : 0.0f;
        float4 r0 = (s_o[0][o_base]      * w0 + s_o[1][o_base]      * w1 +
                     s_o[2][o_base]      * w2 + s_o[3][o_base]      * w3) * inv_denom;
        float4 r1 = (s_o[0][o_base + 1u] * w0 + s_o[1][o_base + 1u] * w1 +
                     s_o[2][o_base + 1u] * w2 + s_o[3][o_base + 1u] * w3) * inv_denom;
        float4 r2 = (s_o[0][o_base + 2u] * w0 + s_o[1][o_base + 2u] * w1 +
                     s_o[2][o_base + 2u] * w2 + s_o[3][o_base + 2u] * w3) * inv_denom;
        float4 r3 = (s_o[0][o_base + 3u] * w0 + s_o[1][o_base + 3u] * w1 +
                     s_o[2][o_base + 3u] * w2 + s_o[3][o_base + 3u] * w3) * inv_denom;
        *(device bfloat4*)(out + q_off)        = bfloat4(r0);
        *(device bfloat4*)(out + q_off + 4ul)  = bfloat4(r1);
        *(device bfloat4*)(out + q_off + 8ul)  = bfloat4(r2);
        *(device bfloat4*)(out + q_off + 12ul) = bfloat4(r3);
    }
}

// ---------------------------------------------------------------------------
// 4. Fused SWA ring stage + compressed top-K gather (NVFP4 & BF16 fallback)
// ---------------------------------------------------------------------------
struct StageAndGatherParams {
    uint n_swa;
    uint n_comp;
    uint comp_dst_offset;
    uint row_dim;
    uint max_comp_rows;
};

kernel void dsv41_stage_swa_and_gather_nvfp4(
    device const uchar* ring_q [[buffer(0)]],
    device const uchar* ring_s [[buffer(1)]],
    device const uchar* comp_q [[buffer(2)]],
    device const uchar* comp_s [[buffer(3)]],
    device const int* indices [[buffer(4)]],
    device uchar* dst_q [[buffer(5)]],
    device uchar* dst_s [[buffer(6)]],
    constant StageAndGatherParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid.x;
    uint half_d = p.row_dim >> 1u;
    uint n_blk = p.row_dim >> 4u;
    uint j = tgid.y * 256u + tid;
    if (j >= half_d) return;

    if (row < p.n_swa) {
        ulong r = ulong(row);
        dst_q[r * ulong(half_d) + ulong(j)] = ring_q[r * ulong(half_d) + ulong(j)];
        if (j < n_blk) {
            dst_s[r * ulong(n_blk) + ulong(j)] = ring_s[r * ulong(n_blk) + ulong(j)];
        }
    } else {
        uint t = row - p.n_swa;
        if (t >= p.n_comp) return;
        int src_row = indices[t];
        if (src_row >= 0 && uint(src_row) < p.max_comp_rows) {
            ulong s_off = ulong(uint(src_row));
            ulong d_off = ulong(p.comp_dst_offset + t);
            dst_q[d_off * ulong(half_d) + ulong(j)] = comp_q[s_off * ulong(half_d) + ulong(j)];
            if (j < n_blk) {
                dst_s[d_off * ulong(n_blk) + ulong(j)] = comp_s[s_off * ulong(n_blk) + ulong(j)];
            }
        }
    }
}

kernel void dsv41_stage_swa_and_gather_bf16(
    device const ushort* ring [[buffer(0)]],
    device const ushort* comp [[buffer(1)]],
    device const int* indices [[buffer(2)]],
    device ushort* dst [[buffer(3)]],
    constant StageAndGatherParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid.x;
    uint j = tgid.y * 256u + tid;
    if (j >= p.row_dim) return;
    ulong rd = ulong(p.row_dim);

    if (row < p.n_swa) {
        ulong r = ulong(row);
        dst[r * rd + ulong(j)] = ring[r * rd + ulong(j)];
    } else {
        uint t = row - p.n_swa;
        if (t >= p.n_comp) return;
        int src_row = indices[t];
        if (src_row >= 0 && uint(src_row) < p.max_comp_rows) {
            dst[ulong(p.comp_dst_offset + t) * rd + ulong(j)] =
                comp[ulong(uint(src_row)) * rd + ulong(j)];
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Single-shot wrapped-ring + compressed top-K index builder (seq_len <= win)
// ---------------------------------------------------------------------------
struct BuildWrappedIdxsParams {
    uint seq_len;
    uint start_pos;
    uint win;
    uint old_valid;
    uint n_comp_slots;
    uint comp_len;
};

kernel void dsv41_build_swa_wrapped_plus_topk_idxs_i32(
    device const int* topk_i32 [[buffer(0)]],
    device int* out_idxs [[buffer(1)]],
    constant BuildWrappedIdxsParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint max_k = p.win + p.n_comp_slots;
    uint j = gid.x;
    uint t = gid.y;
    if (j >= max_k || t >= p.seq_len) return;
    int val = -1;
    if (j < p.win) {
        uint valid_t = min(p.start_pos + t + 1u, p.win);
        if (j < valid_t) {
            uint start_mod = p.start_pos % p.win;
            uint d_slot = (j + p.win - start_mod) % p.win;
            val = (d_slot <= t) ? int(p.old_valid + d_slot) : int(j);
        }
    } else {
        uint k = j - p.win;
        int idx = topk_i32[ulong(t) * ulong(p.n_comp_slots) + ulong(k)];
        if (idx >= 0 && uint(idx) < p.comp_len) {
            val = int(p.old_valid + p.seq_len + t * p.n_comp_slots + k);
        }
    }
    out_idxs[ulong(t) * ulong(max_k) + ulong(j)] = val;
}

// ---------------------------------------------------------------------------
// 6. Single-dispatch grouped `wo_a` (FP8 B32 UE8M0 & BF16, 100% scalar regs!)
// ---------------------------------------------------------------------------
struct GroupedFp8Params {
    uint m;
    uint o_groups;
    uint o_rank;
    uint group_in;
    uint s_stride;
};

kernel void dsv41_grouped_fp8_b32_ue8m0_bf16(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant GroupedFp8Params& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint g = tgid.z;
    if (g >= p.o_groups) return;
    uint t_base = tgid.y * 8u;
    if (t_base >= p.m) return;
    uint n_tok = min(p.m - t_base, 8u);
    uint local_n = tgid.x * 4u + sg;
    bool n_ok = (local_n < p.o_rank);
    uint out_n = g * p.o_rank + local_n;

    ulong k_u64 = ulong(p.group_in);
    ulong x_stride = ulong(p.o_groups) * k_u64;
    ulong y_stride = ulong(p.o_groups) * ulong(p.o_rank);
    ulong x_base0 = ulong(t_base) * x_stride + ulong(g) * k_u64;
    ulong y_off = ulong(t_base) * y_stride + ulong(out_n);

    uint n_blk_k = (p.group_in + 31u) >> 5u;
    uint blk4_end = n_blk_k & ~3u;
    uint blk_off = lane >> 3u;
    uint elem_off = lane << 2u;

    if (n_tok == 1u) {
        float acc0 = 0.0f;
        if (n_ok) {
            ulong w_base = ulong(out_n) * k_u64;
            ulong s_row_base = ulong(out_n >> 5u) * ulong(p.s_stride);
            if ((p.group_in & 31u) == 0u) {
                for (uint bk4 = 0u; bk4 < blk4_end; bk4 += 4u) {
                    float sc = fused_ue8m0_to_f32(scale[s_row_base + ulong(bk4 + blk_off)]);
                    ulong col64 = ulong((bk4 << 5u) + elem_off);
                    uchar4 w4 = *(device const uchar4*)(&w[w_base + col64]);
                    bfloat4 x4 = *(device const bfloat4*)(&x[x_base0 + col64]);
                    float sub = fma(float(x4.x), fused_e4m3_to_f32(w4.x), 0.0f);
                    sub = fma(float(x4.y), fused_e4m3_to_f32(w4.y), sub);
                    sub = fma(float(x4.z), fused_e4m3_to_f32(w4.z), sub);
                    sub = fma(float(x4.w), fused_e4m3_to_f32(w4.w), sub);
                    acc0 = fma(sub, sc, acc0);
                }
                for (uint bk = blk4_end; bk < n_blk_k; ++bk) {
                    float sc = fused_ue8m0_to_f32(scale[s_row_base + ulong(bk)]);
                    ulong col64 = ulong((bk << 5u) + lane);
                    acc0 = fma(float(x[x_base0 + col64]) * fused_e4m3_to_f32(w[w_base + col64]), sc, acc0);
                }
            } else {
                for (uint bk = 0u; bk < n_blk_k; ++bk) {
                    uint col = (bk << 5u) + lane;
                    if (col < p.group_in) {
                        float sc = fused_ue8m0_to_f32(scale[s_row_base + ulong(bk)]);
                        acc0 = fma(float(x[x_base0 + ulong(col)]) * fused_e4m3_to_f32(w[w_base + ulong(col)]), sc, acc0);
                    }
                }
            }
        }
        float sum0 = simd_sum(acc0);
        if (n_ok && lane == 0u) y[y_off] = bfloat(sum0);
    } else if (n_tok == 5u && (p.group_in & 31u) == 0u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f, acc4 = 0.0f;
        if (n_ok) {
            ulong w_base = ulong(out_n) * k_u64;
            ulong s_row_base = ulong(out_n >> 5u) * ulong(p.s_stride);
            for (uint bk4 = 0u; bk4 < blk4_end; bk4 += 4u) {
                float sc = fused_ue8m0_to_f32(scale[s_row_base + ulong(bk4 + blk_off)]);
                ulong col64 = ulong((bk4 << 5u) + elem_off);
                uchar4 w4 = *(device const uchar4*)(&w[w_base + col64]);
                float w0 = fused_e4m3_to_f32(w4.x) * sc;
                float w1 = fused_e4m3_to_f32(w4.y) * sc;
                float w2 = fused_e4m3_to_f32(w4.z) * sc;
                float w3 = fused_e4m3_to_f32(w4.w) * sc;
                ulong xo = x_base0 + col64;
                bfloat4 x0 = *(device const bfloat4*)(&x[xo]); FMA4(acc0, x0, w0, w1, w2, w3);
                bfloat4 x1 = *(device const bfloat4*)(&x[xo + x_stride]); FMA4(acc1, x1, w0, w1, w2, w3);
                bfloat4 x2 = *(device const bfloat4*)(&x[xo + x_stride * 2ul]); FMA4(acc2, x2, w0, w1, w2, w3);
                bfloat4 x3 = *(device const bfloat4*)(&x[xo + x_stride * 3ul]); FMA4(acc3, x3, w0, w1, w2, w3);
                bfloat4 x4 = *(device const bfloat4*)(&x[xo + x_stride * 4ul]); FMA4(acc4, x4, w0, w1, w2, w3);
            }
            for (uint bk = blk4_end; bk < n_blk_k; ++bk) {
                float sc = fused_ue8m0_to_f32(scale[s_row_base + ulong(bk)]);
                ulong col64 = ulong((bk << 5u) + lane);
                float ws = fused_e4m3_to_f32(w[w_base + col64]) * sc;
                ulong xo = x_base0 + col64;
                acc0 = fma(float(x[xo]), ws, acc0);
                acc1 = fma(float(x[xo + x_stride]), ws, acc1);
                acc2 = fma(float(x[xo + x_stride * 2ul]), ws, acc2);
                acc3 = fma(float(x[xo + x_stride * 3ul]), ws, acc3);
                acc4 = fma(float(x[xo + x_stride * 4ul]), ws, acc4);
            }
        }
        float s0 = simd_sum(acc0), s1 = simd_sum(acc1), s2 = simd_sum(acc2);
        float s3 = simd_sum(acc3), s4 = simd_sum(acc4);
        if (n_ok && lane == 0u) {
            y[y_off] = bfloat(s0);
            y[y_off + y_stride] = bfloat(s1);
            y[y_off + y_stride * 2ul] = bfloat(s2);
            y[y_off + y_stride * 3ul] = bfloat(s3);
            y[y_off + y_stride * 4ul] = bfloat(s4);
        }
    } else {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
        if (n_ok) {
            ulong w_base = ulong(out_n) * k_u64;
            ulong s_row_base = ulong(out_n >> 5u) * ulong(p.s_stride);
            if ((p.group_in & 31u) == 0u) {
                for (uint bk4 = 0u; bk4 < blk4_end; bk4 += 4u) {
                    float sc = fused_ue8m0_to_f32(scale[s_row_base + ulong(bk4 + blk_off)]);
                    ulong col64 = ulong((bk4 << 5u) + elem_off);
                    uchar4 w4 = *(device const uchar4*)(&w[w_base + col64]);
                    float w0 = fused_e4m3_to_f32(w4.x) * sc;
                    float w1 = fused_e4m3_to_f32(w4.y) * sc;
                    float w2 = fused_e4m3_to_f32(w4.z) * sc;
                    float w3 = fused_e4m3_to_f32(w4.w) * sc;
                    ulong xo = x_base0 + col64;
                    bfloat4 x0 = *(device const bfloat4*)(&x[xo]); FMA4(acc0, x0, w0, w1, w2, w3);
                    bfloat4 x1 = *(device const bfloat4*)(&x[xo + x_stride]); FMA4(acc1, x1, w0, w1, w2, w3);
                    if (n_tok >= 3u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + x_stride * 2ul]); FMA4(acc2, xv, w0, w1, w2, w3); }
                    if (n_tok >= 4u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + x_stride * 3ul]); FMA4(acc3, xv, w0, w1, w2, w3); }
                    if (n_tok >= 5u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + x_stride * 4ul]); FMA4(acc4, xv, w0, w1, w2, w3); }
                    if (n_tok >= 6u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + x_stride * 5ul]); FMA4(acc5, xv, w0, w1, w2, w3); }
                    if (n_tok >= 7u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + x_stride * 6ul]); FMA4(acc6, xv, w0, w1, w2, w3); }
                    if (n_tok >= 8u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + x_stride * 7ul]); FMA4(acc7, xv, w0, w1, w2, w3); }
                }
                for (uint bk = blk4_end; bk < n_blk_k; ++bk) {
                    float sc = fused_ue8m0_to_f32(scale[s_row_base + ulong(bk)]);
                    ulong col64 = ulong((bk << 5u) + lane);
                    float ws = fused_e4m3_to_f32(w[w_base + col64]) * sc;
                    ulong xo = x_base0 + col64;
                    acc0 = fma(float(x[xo]), ws, acc0);
                    acc1 = fma(float(x[xo + x_stride]), ws, acc1);
                    if (n_tok >= 3u) acc2 = fma(float(x[xo + x_stride * 2ul]), ws, acc2);
                    if (n_tok >= 4u) acc3 = fma(float(x[xo + x_stride * 3ul]), ws, acc3);
                    if (n_tok >= 5u) acc4 = fma(float(x[xo + x_stride * 4ul]), ws, acc4);
                    if (n_tok >= 6u) acc5 = fma(float(x[xo + x_stride * 5ul]), ws, acc5);
                    if (n_tok >= 7u) acc6 = fma(float(x[xo + x_stride * 6ul]), ws, acc6);
                    if (n_tok >= 8u) acc7 = fma(float(x[xo + x_stride * 7ul]), ws, acc7);
                }
            } else {
                for (uint bk = 0u; bk < n_blk_k; ++bk) {
                    uint col = (bk << 5u) + lane;
                    if (col < p.group_in) {
                        float sc = fused_ue8m0_to_f32(scale[s_row_base + ulong(bk)]);
                        float ws = fused_e4m3_to_f32(w[w_base + ulong(col)]) * sc;
                        ulong xo = x_base0 + ulong(col);
                        acc0 = fma(float(x[xo]), ws, acc0);
                        acc1 = fma(float(x[xo + x_stride]), ws, acc1);
                        if (n_tok >= 3u) acc2 = fma(float(x[xo + x_stride * 2ul]), ws, acc2);
                        if (n_tok >= 4u) acc3 = fma(float(x[xo + x_stride * 3ul]), ws, acc3);
                        if (n_tok >= 5u) acc4 = fma(float(x[xo + x_stride * 4ul]), ws, acc4);
                        if (n_tok >= 6u) acc5 = fma(float(x[xo + x_stride * 5ul]), ws, acc5);
                        if (n_tok >= 7u) acc6 = fma(float(x[xo + x_stride * 6ul]), ws, acc6);
                        if (n_tok >= 8u) acc7 = fma(float(x[xo + x_stride * 7ul]), ws, acc7);
                    }
                }
            }
        }
        float s0 = simd_sum(acc0), s1 = simd_sum(acc1);
        if (n_ok && lane == 0u) { y[y_off] = bfloat(s0); y[y_off + y_stride] = bfloat(s1); }
        if (n_tok >= 3u) { float s = simd_sum(acc2); if (n_ok && lane == 0u) y[y_off + y_stride * 2ul] = bfloat(s); }
        if (n_tok >= 4u) { float s = simd_sum(acc3); if (n_ok && lane == 0u) y[y_off + y_stride * 3ul] = bfloat(s); }
        if (n_tok >= 5u) { float s = simd_sum(acc4); if (n_ok && lane == 0u) y[y_off + y_stride * 4ul] = bfloat(s); }
        if (n_tok >= 6u) { float s = simd_sum(acc5); if (n_ok && lane == 0u) y[y_off + y_stride * 5ul] = bfloat(s); }
        if (n_tok >= 7u) { float s = simd_sum(acc6); if (n_ok && lane == 0u) y[y_off + y_stride * 6ul] = bfloat(s); }
        if (n_tok >= 8u) { float s = simd_sum(acc7); if (n_ok && lane == 0u) y[y_off + y_stride * 7ul] = bfloat(s); }
    }
}

struct GroupedBf16Params {
    uint m;
    uint o_groups;
    uint o_rank;
    uint group_in;
};

kernel void dsv41_grouped_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant GroupedBf16Params& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint g = tgid.z;
    if (g >= p.o_groups) return;
    uint t_base = tgid.y * 8u;
    if (t_base >= p.m) return;
    uint n_tok = min(p.m - t_base, 8u);
    uint local_n = tgid.x * 4u + sg;
    bool n_ok = (local_n < p.o_rank);
    uint out_n = g * p.o_rank + local_n;

    ulong k_u64 = ulong(p.group_in);
    ulong x_stride = ulong(p.o_groups) * k_u64;
    ulong y_stride = ulong(p.o_groups) * ulong(p.o_rank);
    ulong x_base0 = ulong(t_base) * x_stride + ulong(g) * k_u64;
    ulong y_off = ulong(t_base) * y_stride + ulong(out_n);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    if (n_ok) {
        ulong w_base = ulong(out_n) * k_u64;
        if ((p.group_in & 3u) == 0u) {
            uint k4_end = p.group_in & ~127u;
            uint elem_off = lane << 2u;
            for (uint c = 0u; c < k4_end; c += 128u) {
                ulong col = ulong(c + elem_off);
                bfloat4 w4 = *(device const bfloat4*)(&w[w_base + col]);
                float w0 = float(w4.x), w1 = float(w4.y), w2 = float(w4.z), w3 = float(w4.w);
                ulong xo = x_base0 + col;
                bfloat4 x0 = *(device const bfloat4*)(&x[xo]); FMA4(acc0, x0, w0, w1, w2, w3);
                if (n_tok >= 2u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + x_stride]); FMA4(acc1, xv, w0, w1, w2, w3); }
                if (n_tok >= 3u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + x_stride * 2ul]); FMA4(acc2, xv, w0, w1, w2, w3); }
                if (n_tok >= 4u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + x_stride * 3ul]); FMA4(acc3, xv, w0, w1, w2, w3); }
                if (n_tok >= 5u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + x_stride * 4ul]); FMA4(acc4, xv, w0, w1, w2, w3); }
                if (n_tok >= 6u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + x_stride * 5ul]); FMA4(acc5, xv, w0, w1, w2, w3); }
                if (n_tok >= 7u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + x_stride * 6ul]); FMA4(acc6, xv, w0, w1, w2, w3); }
                if (n_tok >= 8u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + x_stride * 7ul]); FMA4(acc7, xv, w0, w1, w2, w3); }
            }
            for (uint c = k4_end + lane; c < p.group_in; c += 32u) {
                float wv = float(w[w_base + ulong(c)]);
                ulong xo = x_base0 + ulong(c);
                acc0 = fma(float(x[xo]), wv, acc0);
                if (n_tok >= 2u) acc1 = fma(float(x[xo + x_stride]), wv, acc1);
                if (n_tok >= 3u) acc2 = fma(float(x[xo + x_stride * 2ul]), wv, acc2);
                if (n_tok >= 4u) acc3 = fma(float(x[xo + x_stride * 3ul]), wv, acc3);
                if (n_tok >= 5u) acc4 = fma(float(x[xo + x_stride * 4ul]), wv, acc4);
                if (n_tok >= 6u) acc5 = fma(float(x[xo + x_stride * 5ul]), wv, acc5);
                if (n_tok >= 7u) acc6 = fma(float(x[xo + x_stride * 6ul]), wv, acc6);
                if (n_tok >= 8u) acc7 = fma(float(x[xo + x_stride * 7ul]), wv, acc7);
            }
        } else {
            for (uint c = lane; c < p.group_in; c += 32u) {
                float wv = float(w[w_base + ulong(c)]);
                ulong xo = x_base0 + ulong(c);
                acc0 = fma(float(x[xo]), wv, acc0);
                if (n_tok >= 2u) acc1 = fma(float(x[xo + x_stride]), wv, acc1);
                if (n_tok >= 3u) acc2 = fma(float(x[xo + x_stride * 2ul]), wv, acc2);
                if (n_tok >= 4u) acc3 = fma(float(x[xo + x_stride * 3ul]), wv, acc3);
                if (n_tok >= 5u) acc4 = fma(float(x[xo + x_stride * 4ul]), wv, acc4);
                if (n_tok >= 6u) acc5 = fma(float(x[xo + x_stride * 5ul]), wv, acc5);
                if (n_tok >= 7u) acc6 = fma(float(x[xo + x_stride * 6ul]), wv, acc6);
                if (n_tok >= 8u) acc7 = fma(float(x[xo + x_stride * 7ul]), wv, acc7);
            }
        }
    }
    { float s = simd_sum(acc0); if (n_ok && lane == 0u) y[y_off] = bfloat(s); }
    if (n_tok >= 2u) { float s = simd_sum(acc1); if (n_ok && lane == 0u) y[y_off + y_stride] = bfloat(s); }
    if (n_tok >= 3u) { float s = simd_sum(acc2); if (n_ok && lane == 0u) y[y_off + y_stride * 2ul] = bfloat(s); }
    if (n_tok >= 4u) { float s = simd_sum(acc3); if (n_ok && lane == 0u) y[y_off + y_stride * 3ul] = bfloat(s); }
    if (n_tok >= 5u) { float s = simd_sum(acc4); if (n_ok && lane == 0u) y[y_off + y_stride * 4ul] = bfloat(s); }
    if (n_tok >= 6u) { float s = simd_sum(acc5); if (n_ok && lane == 0u) y[y_off + y_stride * 5ul] = bfloat(s); }
    if (n_tok >= 7u) { float s = simd_sum(acc6); if (n_ok && lane == 0u) y[y_off + y_stride * 6ul] = bfloat(s); }
    if (n_tok >= 8u) { float s = simd_sum(acc7); if (n_ok && lane == 0u) y[y_off + y_stride * 7ul] = bfloat(s); }
}

// ---------------------------------------------------------------------------
// 7. Fused mHC RMSNorm+Projection & Scaled Sinkhorn (100% scalar regs!)
// ---------------------------------------------------------------------------
struct MhcProjRmsParams {
    uint m;
    uint mix_hc;
    uint hc_dim;
    float rms_norm_eps;
};

#define SS_REDUCE_WRITE(acc_v, t_off) \
    { \
        float _ws = simd_sum(acc_v); \
        if (lane == 0u) s_red[sg] = _ws; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (tid == 0u) { \
            float _tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + \
                         s_red[4] + s_red[5] + s_red[6] + s_red[7]; \
            mixes_out[ulong(t_base + (t_off)) * out_stride + ulong(p.mix_hc)] = \
                rsqrt(_tot / float(p.hc_dim) + p.rms_norm_eps); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    }

#define DOT_REDUCE_WRITE(acc_v, t_off) \
    { \
        float _ws = simd_sum(acc_v); \
        if (lane == 0u) s_red[sg] = _ws; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (tid == 0u) { \
            float _tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + \
                         s_red[4] + s_red[5] + s_red[6] + s_red[7]; \
            mixes_out[ulong(t_base + (t_off)) * out_stride + ulong(row)] = _tot; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    }

#define SS4(acc, xv) \
    { \
        float _x0 = float((xv).x), _x1 = float((xv).y), _x2 = float((xv).z), _x3 = float((xv).w); \
        acc = fma(_x0, _x0, acc); acc = fma(_x1, _x1, acc); \
        acc = fma(_x2, _x2, acc); acc = fma(_x3, _x3, acc); \
    }

kernel void dsv41_mhc_proj_rms_bf16(
    device const bfloat* h [[buffer(0)]],
    device const bfloat* fn_w [[buffer(1)]],
    device float* mixes_out [[buffer(2)]],
    constant MhcProjRmsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_red[8];
    uint row = tgid.x;
    uint t_base = tgid.y * 8u;
    if (t_base >= p.m || row > p.mix_hc) return;
    uint n_tok = min(p.m - t_base, 8u);
    ulong k_u64 = ulong(p.hc_dim);
    ulong out_stride = ulong(p.mix_hc + 1u);
    ulong x_base0 = ulong(t_base) * k_u64;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    if (row == p.mix_hc) {
        if ((p.hc_dim & 3u) == 0u) {
            uint k4_end = p.hc_dim & ~1023u;
            uint elem_off = tid << 2u;
            for (uint c = 0u; c < k4_end; c += 1024u) {
                ulong xo = x_base0 + ulong(c + elem_off);
                bfloat4 x0 = *(device const bfloat4*)(&h[xo]); SS4(acc0, x0);
                if (n_tok >= 2u) { bfloat4 xv = *(device const bfloat4*)(&h[xo + k_u64]); SS4(acc1, xv); }
                if (n_tok >= 3u) { bfloat4 xv = *(device const bfloat4*)(&h[xo + k_u64 * 2ul]); SS4(acc2, xv); }
                if (n_tok >= 4u) { bfloat4 xv = *(device const bfloat4*)(&h[xo + k_u64 * 3ul]); SS4(acc3, xv); }
                if (n_tok >= 5u) { bfloat4 xv = *(device const bfloat4*)(&h[xo + k_u64 * 4ul]); SS4(acc4, xv); }
                if (n_tok >= 6u) { bfloat4 xv = *(device const bfloat4*)(&h[xo + k_u64 * 5ul]); SS4(acc5, xv); }
                if (n_tok >= 7u) { bfloat4 xv = *(device const bfloat4*)(&h[xo + k_u64 * 6ul]); SS4(acc6, xv); }
                if (n_tok >= 8u) { bfloat4 xv = *(device const bfloat4*)(&h[xo + k_u64 * 7ul]); SS4(acc7, xv); }
            }
            for (uint c = k4_end + tid; c < p.hc_dim; c += 256u) {
                ulong xo = x_base0 + ulong(c);
                float v0 = float(h[xo]); acc0 = fma(v0, v0, acc0);
                if (n_tok >= 2u) { float v = float(h[xo + k_u64]); acc1 = fma(v, v, acc1); }
                if (n_tok >= 3u) { float v = float(h[xo + k_u64 * 2ul]); acc2 = fma(v, v, acc2); }
                if (n_tok >= 4u) { float v = float(h[xo + k_u64 * 3ul]); acc3 = fma(v, v, acc3); }
                if (n_tok >= 5u) { float v = float(h[xo + k_u64 * 4ul]); acc4 = fma(v, v, acc4); }
                if (n_tok >= 6u) { float v = float(h[xo + k_u64 * 5ul]); acc5 = fma(v, v, acc5); }
                if (n_tok >= 7u) { float v = float(h[xo + k_u64 * 6ul]); acc6 = fma(v, v, acc6); }
                if (n_tok >= 8u) { float v = float(h[xo + k_u64 * 7ul]); acc7 = fma(v, v, acc7); }
            }
        } else {
            for (uint c = tid; c < p.hc_dim; c += 256u) {
                ulong xo = x_base0 + ulong(c);
                float v0 = float(h[xo]); acc0 = fma(v0, v0, acc0);
                if (n_tok >= 2u) { float v = float(h[xo + k_u64]); acc1 = fma(v, v, acc1); }
                if (n_tok >= 3u) { float v = float(h[xo + k_u64 * 2ul]); acc2 = fma(v, v, acc2); }
                if (n_tok >= 4u) { float v = float(h[xo + k_u64 * 3ul]); acc3 = fma(v, v, acc3); }
                if (n_tok >= 5u) { float v = float(h[xo + k_u64 * 4ul]); acc4 = fma(v, v, acc4); }
                if (n_tok >= 6u) { float v = float(h[xo + k_u64 * 5ul]); acc5 = fma(v, v, acc5); }
                if (n_tok >= 7u) { float v = float(h[xo + k_u64 * 6ul]); acc6 = fma(v, v, acc6); }
                if (n_tok >= 8u) { float v = float(h[xo + k_u64 * 7ul]); acc7 = fma(v, v, acc7); }
            }
        }
        SS_REDUCE_WRITE(acc0, 0u);
        if (n_tok >= 2u) SS_REDUCE_WRITE(acc1, 1u);
        if (n_tok >= 3u) SS_REDUCE_WRITE(acc2, 2u);
        if (n_tok >= 4u) SS_REDUCE_WRITE(acc3, 3u);
        if (n_tok >= 5u) SS_REDUCE_WRITE(acc4, 4u);
        if (n_tok >= 6u) SS_REDUCE_WRITE(acc5, 5u);
        if (n_tok >= 7u) SS_REDUCE_WRITE(acc6, 6u);
        if (n_tok >= 8u) SS_REDUCE_WRITE(acc7, 7u);
    } else {
        ulong w_base = ulong(row) * k_u64;
        if ((p.hc_dim & 3u) == 0u) {
            uint k4_end = p.hc_dim & ~1023u;
            uint elem_off = tid << 2u;
            if (n_tok == 1u) {
                for (uint c = 0u; c < k4_end; c += 1024u) {
                    ulong col = ulong(c + elem_off);
                    bfloat4 w4 = *(device const bfloat4*)(&fn_w[w_base + col]);
                    bfloat4 x0 = *(device const bfloat4*)(&h[x_base0 + col]);
                    FMA4(acc0, x0, float(w4.x), float(w4.y), float(w4.z), float(w4.w));
                }
                for (uint c = k4_end + tid; c < p.hc_dim; c += 256u) {
                    acc0 = fma(float(h[x_base0 + ulong(c)]), float(fn_w[w_base + ulong(c)]), acc0);
                }
                DOT_REDUCE_WRITE(acc0, 0u);
                return;
            }
            if (n_tok == 5u) {
                for (uint c = 0u; c < k4_end; c += 1024u) {
                    ulong col = ulong(c + elem_off);
                    bfloat4 w4 = *(device const bfloat4*)(&fn_w[w_base + col]);
                    float w0 = float(w4.x), w1 = float(w4.y), w2 = float(w4.z), w3 = float(w4.w);
                    ulong xo = x_base0 + col;
                    bfloat4 x0 = *(device const bfloat4*)(&h[xo]); FMA4(acc0, x0, w0, w1, w2, w3);
                    bfloat4 x1 = *(device const bfloat4*)(&h[xo + k_u64]); FMA4(acc1, x1, w0, w1, w2, w3);
                    bfloat4 x2 = *(device const bfloat4*)(&h[xo + k_u64 * 2ul]); FMA4(acc2, x2, w0, w1, w2, w3);
                    bfloat4 x3 = *(device const bfloat4*)(&h[xo + k_u64 * 3ul]); FMA4(acc3, x3, w0, w1, w2, w3);
                    bfloat4 x4 = *(device const bfloat4*)(&h[xo + k_u64 * 4ul]); FMA4(acc4, x4, w0, w1, w2, w3);
                }
                for (uint c = k4_end + tid; c < p.hc_dim; c += 256u) {
                    float wv = float(fn_w[w_base + ulong(c)]);
                    ulong xo = x_base0 + ulong(c);
                    acc0 = fma(float(h[xo]), wv, acc0);
                    acc1 = fma(float(h[xo + k_u64]), wv, acc1);
                    acc2 = fma(float(h[xo + k_u64 * 2ul]), wv, acc2);
                    acc3 = fma(float(h[xo + k_u64 * 3ul]), wv, acc3);
                    acc4 = fma(float(h[xo + k_u64 * 4ul]), wv, acc4);
                }
                DOT_REDUCE_WRITE(acc0, 0u);
                DOT_REDUCE_WRITE(acc1, 1u);
                DOT_REDUCE_WRITE(acc2, 2u);
                DOT_REDUCE_WRITE(acc3, 3u);
                DOT_REDUCE_WRITE(acc4, 4u);
                return;
            }
            for (uint c = 0u; c < k4_end; c += 1024u) {
                ulong col = ulong(c + elem_off);
                bfloat4 w4 = *(device const bfloat4*)(&fn_w[w_base + col]);
                float w0 = float(w4.x), w1 = float(w4.y), w2 = float(w4.z), w3 = float(w4.w);
                ulong xo = x_base0 + col;
                bfloat4 x0 = *(device const bfloat4*)(&h[xo]); FMA4(acc0, x0, w0, w1, w2, w3);
                if (n_tok >= 2u) { bfloat4 xv = *(device const bfloat4*)(&h[xo + k_u64]); FMA4(acc1, xv, w0, w1, w2, w3); }
                if (n_tok >= 3u) { bfloat4 xv = *(device const bfloat4*)(&h[xo + k_u64 * 2ul]); FMA4(acc2, xv, w0, w1, w2, w3); }
                if (n_tok >= 4u) { bfloat4 xv = *(device const bfloat4*)(&h[xo + k_u64 * 3ul]); FMA4(acc3, xv, w0, w1, w2, w3); }
                if (n_tok >= 5u) { bfloat4 xv = *(device const bfloat4*)(&h[xo + k_u64 * 4ul]); FMA4(acc4, xv, w0, w1, w2, w3); }
                if (n_tok >= 6u) { bfloat4 xv = *(device const bfloat4*)(&h[xo + k_u64 * 5ul]); FMA4(acc5, xv, w0, w1, w2, w3); }
                if (n_tok >= 7u) { bfloat4 xv = *(device const bfloat4*)(&h[xo + k_u64 * 6ul]); FMA4(acc6, xv, w0, w1, w2, w3); }
                if (n_tok >= 8u) { bfloat4 xv = *(device const bfloat4*)(&h[xo + k_u64 * 7ul]); FMA4(acc7, xv, w0, w1, w2, w3); }
            }
            for (uint c = k4_end + tid; c < p.hc_dim; c += 256u) {
                float wv = float(fn_w[w_base + ulong(c)]);
                ulong xo = x_base0 + ulong(c);
                acc0 = fma(float(h[xo]), wv, acc0);
                if (n_tok >= 2u) acc1 = fma(float(h[xo + k_u64]), wv, acc1);
                if (n_tok >= 3u) acc2 = fma(float(h[xo + k_u64 * 2ul]), wv, acc2);
                if (n_tok >= 4u) acc3 = fma(float(h[xo + k_u64 * 3ul]), wv, acc3);
                if (n_tok >= 5u) acc4 = fma(float(h[xo + k_u64 * 4ul]), wv, acc4);
                if (n_tok >= 6u) acc5 = fma(float(h[xo + k_u64 * 5ul]), wv, acc5);
                if (n_tok >= 7u) acc6 = fma(float(h[xo + k_u64 * 6ul]), wv, acc6);
                if (n_tok >= 8u) acc7 = fma(float(h[xo + k_u64 * 7ul]), wv, acc7);
            }
        } else {
            for (uint c = tid; c < p.hc_dim; c += 256u) {
                float wv = float(fn_w[w_base + ulong(c)]);
                ulong xo = x_base0 + ulong(c);
                acc0 = fma(float(h[xo]), wv, acc0);
                if (n_tok >= 2u) acc1 = fma(float(h[xo + k_u64]), wv, acc1);
                if (n_tok >= 3u) acc2 = fma(float(h[xo + k_u64 * 2ul]), wv, acc2);
                if (n_tok >= 4u) acc3 = fma(float(h[xo + k_u64 * 3ul]), wv, acc3);
                if (n_tok >= 5u) acc4 = fma(float(h[xo + k_u64 * 4ul]), wv, acc4);
                if (n_tok >= 6u) acc5 = fma(float(h[xo + k_u64 * 5ul]), wv, acc5);
                if (n_tok >= 7u) acc6 = fma(float(h[xo + k_u64 * 6ul]), wv, acc6);
                if (n_tok >= 8u) acc7 = fma(float(h[xo + k_u64 * 7ul]), wv, acc7);
            }
        }
        DOT_REDUCE_WRITE(acc0, 0u);
        if (n_tok >= 2u) DOT_REDUCE_WRITE(acc1, 1u);
        if (n_tok >= 3u) DOT_REDUCE_WRITE(acc2, 2u);
        if (n_tok >= 4u) DOT_REDUCE_WRITE(acc3, 3u);
        if (n_tok >= 5u) DOT_REDUCE_WRITE(acc4, 4u);
        if (n_tok >= 6u) DOT_REDUCE_WRITE(acc5, 5u);
        if (n_tok >= 7u) DOT_REDUCE_WRITE(acc6, 6u);
        if (n_tok >= 8u) DOT_REDUCE_WRITE(acc7, 7u);
    }
}

struct MhcSinkhornScaledParams {
    uint n_tokens;
    uint num_streams;
    uint sinkhorn_iters;
    float eps;
};

kernel void dsv41_mhc_sinkhorn_scaled_f32(
    device const float* mixes_and_rms [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device const float* base [[buffer(2)]],
    device float* pre [[buffer(3)]],
    device float* post [[buffer(4)]],
    device float* comb [[buffer(5)]],
    constant MhcSinkhornScaledParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_mat[64];
    uint tok = tgid;
    if (tok >= p.n_tokens) return;
    uint ss = p.num_streams * p.num_streams;
    uint two_s = p.num_streams << 1u;
    uint mix_hc = two_s + ss;
    ulong mix_base = ulong(tok) * ulong(mix_hc + 1u);
    float inv_rms = mixes_and_rms[mix_base + ulong(mix_hc)];
    float sc0 = scale[0ul] * inv_rms;
    float sc1 = scale[1ul] * inv_rms;
    float sc2 = scale[2ul] * inv_rms;

    if (tid < p.num_streams) {
        ulong p_idx = ulong(tok) * ulong(p.num_streams) + ulong(tid);
        float pre_in = fma(mixes_and_rms[mix_base + ulong(tid)], sc0, base[ulong(tid)]);
        pre[p_idx] = fused_sigmoid_f32(pre_in) + p.eps;
        ulong s_tid = ulong(p.num_streams + tid);
        float post_in = fma(mixes_and_rms[mix_base + s_tid], sc1, base[s_tid]);
        post[p_idx] = 2.0f * fused_sigmoid_f32(post_in);
    }
    if (tid < ss) {
        ulong c_off = ulong(two_s + tid);
        s_mat[tid] = fma(mixes_and_rms[mix_base + c_off], sc2, base[c_off]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.sinkhorn_iters > 0u) {
        if (tid < p.num_streams) {
            uint row_off = tid * p.num_streams;
            float rmax = s_mat[row_off];
            for (uint k = 1u; k < p.num_streams; ++k) rmax = max(rmax, s_mat[row_off + k]);
            float rsum = 0.0f;
            for (uint k = 0u; k < p.num_streams; ++k) {
                float ev = exp(s_mat[row_off + k] - rmax);
                s_mat[row_off + k] = ev;
                rsum += ev;
            }
            float inv_r = 1.0f / rsum;
            for (uint k = 0u; k < p.num_streams; ++k) {
                s_mat[row_off + k] = fma(s_mat[row_off + k], inv_r, p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.num_streams) {
            float csum = 0.0f;
            for (uint j = 0u; j < p.num_streams; ++j) csum += s_mat[j * p.num_streams + tid];
            float inv_c = 1.0f / (csum + p.eps);
            for (uint j = 0u; j < p.num_streams; ++j) s_mat[j * p.num_streams + tid] *= inv_c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint it = 1u; it < p.sinkhorn_iters; ++it) {
            if (tid < p.num_streams) {
                uint row_off = tid * p.num_streams;
                float rsum = 0.0f;
                for (uint k = 0u; k < p.num_streams; ++k) rsum += s_mat[row_off + k];
                float inv_r = 1.0f / (rsum + p.eps);
                for (uint k = 0u; k < p.num_streams; ++k) s_mat[row_off + k] *= inv_r;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < p.num_streams) {
                float csum = 0.0f;
                for (uint j = 0u; j < p.num_streams; ++j) csum += s_mat[j * p.num_streams + tid];
                float inv_c = 1.0f / (csum + p.eps);
                for (uint j = 0u; j < p.num_streams; ++j) s_mat[j * p.num_streams + tid] *= inv_c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid < ss) {
        comb[ulong(tok) * ulong(ss) + ulong(tid)] = s_mat[tid];
    }
}

// ---------------------------------------------------------------------------
// 8. Multi-token BF16 GEMM writing scaled F32 directly (100% scalar regs!)
// ---------------------------------------------------------------------------
struct Bf16GemmF32ScaleParams {
    uint m;
    uint n;
    uint k;
    float scale;
};

kernel void dsv41_bf16_gemm_f32_scale(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* y_f32 [[buffer(2)]],
    constant Bf16GemmF32ScaleParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t_base = tgid.y * 8u;
    if (t_base >= p.m) return;
    uint n_tok = min(p.m - t_base, 8u);
    uint out_n = tgid.x * 4u + sg;
    bool n_ok = (out_n < p.n);
    ulong k_u64 = ulong(p.k);
    ulong n_u64 = ulong(p.n);
    ulong x_base0 = ulong(t_base) * k_u64;
    ulong y_off = ulong(t_base) * n_u64 + ulong(out_n);

    if (n_tok == 1u) {
        float acc0 = 0.0f;
        if (n_ok) {
            ulong w_base = ulong(out_n) * k_u64;
            if ((p.k & 3u) == 0u) {
                uint k4_end = p.k & ~127u;
                uint elem_off = lane << 2u;
                for (uint c = 0u; c < k4_end; c += 128u) {
                    ulong col = ulong(c + elem_off);
                    bfloat4 w4 = *(device const bfloat4*)(&w[w_base + col]);
                    bfloat4 x0 = *(device const bfloat4*)(&x[x_base0 + col]);
                    FMA4(acc0, x0, float(w4.x), float(w4.y), float(w4.z), float(w4.w));
                }
                for (uint c = k4_end + lane; c < p.k; c += 32u) {
                    acc0 = fma(float(x[x_base0 + ulong(c)]), float(w[w_base + ulong(c)]), acc0);
                }
            } else {
                for (uint c = lane; c < p.k; c += 32u) {
                    acc0 = fma(float(x[x_base0 + ulong(c)]), float(w[w_base + ulong(c)]), acc0);
                }
            }
        }
        float s0 = simd_sum(acc0);
        if (n_ok && lane == 0u) y_f32[y_off] = s0 * p.scale;
    } else if (n_tok == 5u && (p.k & 3u) == 0u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f, acc4 = 0.0f;
        if (n_ok) {
            ulong w_base = ulong(out_n) * k_u64;
            uint k4_end = p.k & ~127u;
            uint elem_off = lane << 2u;
            for (uint c = 0u; c < k4_end; c += 128u) {
                ulong col = ulong(c + elem_off);
                bfloat4 w4 = *(device const bfloat4*)(&w[w_base + col]);
                float w0 = float(w4.x), w1 = float(w4.y), w2 = float(w4.z), w3 = float(w4.w);
                ulong xo = x_base0 + col;
                bfloat4 x0 = *(device const bfloat4*)(&x[xo]); FMA4(acc0, x0, w0, w1, w2, w3);
                bfloat4 x1 = *(device const bfloat4*)(&x[xo + k_u64]); FMA4(acc1, x1, w0, w1, w2, w3);
                bfloat4 x2 = *(device const bfloat4*)(&x[xo + k_u64 * 2ul]); FMA4(acc2, x2, w0, w1, w2, w3);
                bfloat4 x3 = *(device const bfloat4*)(&x[xo + k_u64 * 3ul]); FMA4(acc3, x3, w0, w1, w2, w3);
                bfloat4 x4 = *(device const bfloat4*)(&x[xo + k_u64 * 4ul]); FMA4(acc4, x4, w0, w1, w2, w3);
            }
            for (uint c = k4_end + lane; c < p.k; c += 32u) {
                float wv = float(w[w_base + ulong(c)]);
                ulong xo = x_base0 + ulong(c);
                acc0 = fma(float(x[xo]), wv, acc0);
                acc1 = fma(float(x[xo + k_u64]), wv, acc1);
                acc2 = fma(float(x[xo + k_u64 * 2ul]), wv, acc2);
                acc3 = fma(float(x[xo + k_u64 * 3ul]), wv, acc3);
                acc4 = fma(float(x[xo + k_u64 * 4ul]), wv, acc4);
            }
        }
        float s0 = simd_sum(acc0), s1 = simd_sum(acc1), s2 = simd_sum(acc2);
        float s3 = simd_sum(acc3), s4 = simd_sum(acc4);
        if (n_ok && lane == 0u) {
            y_f32[y_off] = s0 * p.scale;
            y_f32[y_off + n_u64] = s1 * p.scale;
            y_f32[y_off + n_u64 * 2ul] = s2 * p.scale;
            y_f32[y_off + n_u64 * 3ul] = s3 * p.scale;
            y_f32[y_off + n_u64 * 4ul] = s4 * p.scale;
        }
    } else {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
        if (n_ok) {
            ulong w_base = ulong(out_n) * k_u64;
            if ((p.k & 3u) == 0u) {
                uint k4_end = p.k & ~127u;
                uint elem_off = lane << 2u;
                for (uint c = 0u; c < k4_end; c += 128u) {
                    ulong col = ulong(c + elem_off);
                    bfloat4 w4 = *(device const bfloat4*)(&w[w_base + col]);
                    float w0 = float(w4.x), w1 = float(w4.y), w2 = float(w4.z), w3 = float(w4.w);
                    ulong xo = x_base0 + col;
                    bfloat4 x0 = *(device const bfloat4*)(&x[xo]); FMA4(acc0, x0, w0, w1, w2, w3);
                    bfloat4 x1 = *(device const bfloat4*)(&x[xo + k_u64]); FMA4(acc1, x1, w0, w1, w2, w3);
                    if (n_tok >= 3u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + k_u64 * 2ul]); FMA4(acc2, xv, w0, w1, w2, w3); }
                    if (n_tok >= 4u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + k_u64 * 3ul]); FMA4(acc3, xv, w0, w1, w2, w3); }
                    if (n_tok >= 5u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + k_u64 * 4ul]); FMA4(acc4, xv, w0, w1, w2, w3); }
                    if (n_tok >= 6u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + k_u64 * 5ul]); FMA4(acc5, xv, w0, w1, w2, w3); }
                    if (n_tok >= 7u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + k_u64 * 6ul]); FMA4(acc6, xv, w0, w1, w2, w3); }
                    if (n_tok >= 8u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + k_u64 * 7ul]); FMA4(acc7, xv, w0, w1, w2, w3); }
                }
                for (uint c = k4_end + lane; c < p.k; c += 32u) {
                    float wv = float(w[w_base + ulong(c)]);
                    ulong xo = x_base0 + ulong(c);
                    acc0 = fma(float(x[xo]), wv, acc0);
                    acc1 = fma(float(x[xo + k_u64]), wv, acc1);
                    if (n_tok >= 3u) acc2 = fma(float(x[xo + k_u64 * 2ul]), wv, acc2);
                    if (n_tok >= 4u) acc3 = fma(float(x[xo + k_u64 * 3ul]), wv, acc3);
                    if (n_tok >= 5u) acc4 = fma(float(x[xo + k_u64 * 4ul]), wv, acc4);
                    if (n_tok >= 6u) acc5 = fma(float(x[xo + k_u64 * 5ul]), wv, acc5);
                    if (n_tok >= 7u) acc6 = fma(float(x[xo + k_u64 * 6ul]), wv, acc6);
                    if (n_tok >= 8u) acc7 = fma(float(x[xo + k_u64 * 7ul]), wv, acc7);
                }
            } else {
                for (uint c = lane; c < p.k; c += 32u) {
                    float wv = float(w[w_base + ulong(c)]);
                    ulong xo = x_base0 + ulong(c);
                    acc0 = fma(float(x[xo]), wv, acc0);
                    acc1 = fma(float(x[xo + k_u64]), wv, acc1);
                    if (n_tok >= 3u) acc2 = fma(float(x[xo + k_u64 * 2ul]), wv, acc2);
                    if (n_tok >= 4u) acc3 = fma(float(x[xo + k_u64 * 3ul]), wv, acc3);
                    if (n_tok >= 5u) acc4 = fma(float(x[xo + k_u64 * 4ul]), wv, acc4);
                    if (n_tok >= 6u) acc5 = fma(float(x[xo + k_u64 * 5ul]), wv, acc5);
                    if (n_tok >= 7u) acc6 = fma(float(x[xo + k_u64 * 6ul]), wv, acc6);
                    if (n_tok >= 8u) acc7 = fma(float(x[xo + k_u64 * 7ul]), wv, acc7);
                }
            }
        }
        float s0 = simd_sum(acc0), s1 = simd_sum(acc1);
        if (n_ok && lane == 0u) { y_f32[y_off] = s0 * p.scale; y_f32[y_off + n_u64] = s1 * p.scale; }
        if (n_tok >= 3u) { float s = simd_sum(acc2); if (n_ok && lane == 0u) y_f32[y_off + n_u64 * 2ul] = s * p.scale; }
        if (n_tok >= 4u) { float s = simd_sum(acc3); if (n_ok && lane == 0u) y_f32[y_off + n_u64 * 3ul] = s * p.scale; }
        if (n_tok >= 5u) { float s = simd_sum(acc4); if (n_ok && lane == 0u) y_f32[y_off + n_u64 * 4ul] = s * p.scale; }
        if (n_tok >= 6u) { float s = simd_sum(acc5); if (n_ok && lane == 0u) y_f32[y_off + n_u64 * 5ul] = s * p.scale; }
        if (n_tok >= 7u) { float s = simd_sum(acc6); if (n_ok && lane == 0u) y_f32[y_off + n_u64 * 6ul] = s * p.scale; }
        if (n_tok >= 8u) { float s = simd_sum(acc7); if (n_ok && lane == 0u) y_f32[y_off + n_u64 * 7ul] = s * p.scale; }
    }
}

// ---------------------------------------------------------------------------
// 9. Fused FP8 B32 UE8M0 Shared Expert Gate+Up+ClippedSwiGLU & Down+Add
//    (100% scalar regs!)
// ---------------------------------------------------------------------------
struct Fp8GateUpSwiGluParams {
    uint m;
    uint n;
    uint k;
    uint s_stride;
    float limit;
};

#define WRITE_SWIGLU(gacc, uacc, y_idx) \
    { \
        float _gs = simd_sum(gacc); \
        float _us = simd_sum(uacc); \
        if (n_ok && lane == 0u) { \
            float _gc = clamp(_gs, -p.limit, p.limit); \
            float _uc = clamp(_us, -p.limit, p.limit); \
            y[(y_idx)] = bfloat((_gc * fused_sigmoid_f32(_gc)) * _uc); \
        } \
    }

kernel void dsv41_fp8_b32_gate_up_swiglu_bf16(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w1 [[buffer(1)]],
    device const uchar* s1 [[buffer(2)]],
    device const uchar* w3 [[buffer(3)]],
    device const uchar* s3 [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant Fp8GateUpSwiGluParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t_base = tgid.y * 8u;
    if (t_base >= p.m) return;
    uint n_tok = min(p.m - t_base, 8u);
    uint out_n = tgid.x * 4u + sg;
    bool n_ok = (out_n < p.n);
    ulong k_u64 = ulong(p.k);
    ulong n_u64 = ulong(p.n);
    ulong x_base0 = ulong(t_base) * k_u64;
    ulong y_off = ulong(t_base) * n_u64 + ulong(out_n);

    uint n_blk_k = (p.k + 31u) >> 5u;
    uint blk4_end = n_blk_k & ~3u;
    uint blk_off = lane >> 3u;
    uint elem_off = lane << 2u;

    if (n_tok == 1u) {
        float g0 = 0.0f, u0 = 0.0f;
        if (n_ok) {
            ulong w_base = ulong(out_n) * k_u64;
            ulong s_row_base = ulong(out_n >> 5u) * ulong(p.s_stride);
            if ((p.k & 31u) == 0u) {
                for (uint bk4 = 0u; bk4 < blk4_end; bk4 += 4u) {
                    float sc1 = fused_ue8m0_to_f32(s1[s_row_base + ulong(bk4 + blk_off)]);
                    float sc3 = fused_ue8m0_to_f32(s3[s_row_base + ulong(bk4 + blk_off)]);
                    ulong col64 = ulong((bk4 << 5u) + elem_off);
                    uchar4 g4 = *(device const uchar4*)(&w1[w_base + col64]);
                    uchar4 u4 = *(device const uchar4*)(&w3[w_base + col64]);
                    bfloat4 xv = *(device const bfloat4*)(&x[x_base0 + col64]);
                    float x0 = float(xv.x), x1 = float(xv.y), x2 = float(xv.z), x3 = float(xv.w);
                    float gs = fma(x0, fused_e4m3_to_f32(g4.x), fma(x1, fused_e4m3_to_f32(g4.y),
                               fma(x2, fused_e4m3_to_f32(g4.z), x3 * fused_e4m3_to_f32(g4.w))));
                    float us = fma(x0, fused_e4m3_to_f32(u4.x), fma(x1, fused_e4m3_to_f32(u4.y),
                               fma(x2, fused_e4m3_to_f32(u4.z), x3 * fused_e4m3_to_f32(u4.w))));
                    g0 = fma(gs, sc1, g0);
                    u0 = fma(us, sc3, u0);
                }
                for (uint bk = blk4_end; bk < n_blk_k; ++bk) {
                    float sc1 = fused_ue8m0_to_f32(s1[s_row_base + ulong(bk)]);
                    float sc3 = fused_ue8m0_to_f32(s3[s_row_base + ulong(bk)]);
                    ulong col64 = ulong((bk << 5u) + lane);
                    float xv = float(x[x_base0 + col64]);
                    g0 = fma(xv * fused_e4m3_to_f32(w1[w_base + col64]), sc1, g0);
                    u0 = fma(xv * fused_e4m3_to_f32(w3[w_base + col64]), sc3, u0);
                }
            } else {
                for (uint bk = 0u; bk < n_blk_k; ++bk) {
                    uint col = (bk << 5u) + lane;
                    if (col < p.k) {
                        float sc1 = fused_ue8m0_to_f32(s1[s_row_base + ulong(bk)]);
                        float sc3 = fused_ue8m0_to_f32(s3[s_row_base + ulong(bk)]);
                        float xv = float(x[x_base0 + ulong(col)]);
                        g0 = fma(xv * fused_e4m3_to_f32(w1[w_base + ulong(col)]), sc1, g0);
                        u0 = fma(xv * fused_e4m3_to_f32(w3[w_base + ulong(col)]), sc3, u0);
                    }
                }
            }
        }
        WRITE_SWIGLU(g0, u0, y_off);
    } else if (n_tok == 5u && (p.k & 31u) == 0u) {
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f;
        if (n_ok) {
            ulong w_base = ulong(out_n) * k_u64;
            ulong s_row_base = ulong(out_n >> 5u) * ulong(p.s_stride);
            for (uint bk4 = 0u; bk4 < blk4_end; bk4 += 4u) {
                float sc1 = fused_ue8m0_to_f32(s1[s_row_base + ulong(bk4 + blk_off)]);
                float sc3 = fused_ue8m0_to_f32(s3[s_row_base + ulong(bk4 + blk_off)]);
                ulong col64 = ulong((bk4 << 5u) + elem_off);
                uchar4 gw = *(device const uchar4*)(&w1[w_base + col64]);
                uchar4 uw = *(device const uchar4*)(&w3[w_base + col64]);
                float gw0 = fused_e4m3_to_f32(gw.x) * sc1, gw1 = fused_e4m3_to_f32(gw.y) * sc1;
                float gw2 = fused_e4m3_to_f32(gw.z) * sc1, gw3 = fused_e4m3_to_f32(gw.w) * sc1;
                float uw0 = fused_e4m3_to_f32(uw.x) * sc3, uw1 = fused_e4m3_to_f32(uw.y) * sc3;
                float uw2 = fused_e4m3_to_f32(uw.z) * sc3, uw3 = fused_e4m3_to_f32(uw.w) * sc3;
                ulong xo = x_base0 + col64;
                bfloat4 x0 = *(device const bfloat4*)(&x[xo]); FMA4_DUAL(g0, u0, x0, gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3);
                bfloat4 x1 = *(device const bfloat4*)(&x[xo + k_u64]); FMA4_DUAL(g1, u1, x1, gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3);
                bfloat4 x2 = *(device const bfloat4*)(&x[xo + k_u64 * 2ul]); FMA4_DUAL(g2, u2, x2, gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3);
                bfloat4 x3 = *(device const bfloat4*)(&x[xo + k_u64 * 3ul]); FMA4_DUAL(g3, u3, x3, gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3);
                bfloat4 x4 = *(device const bfloat4*)(&x[xo + k_u64 * 4ul]); FMA4_DUAL(g4, u4, x4, gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3);
            }
            for (uint bk = blk4_end; bk < n_blk_k; ++bk) {
                float sc1 = fused_ue8m0_to_f32(s1[s_row_base + ulong(bk)]);
                float sc3 = fused_ue8m0_to_f32(s3[s_row_base + ulong(bk)]);
                ulong col64 = ulong((bk << 5u) + lane);
                float gw = fused_e4m3_to_f32(w1[w_base + col64]) * sc1;
                float uw = fused_e4m3_to_f32(w3[w_base + col64]) * sc3;
                ulong xo = x_base0 + col64;
                float v0 = float(x[xo]); g0 = fma(v0, gw, g0); u0 = fma(v0, uw, u0);
                float v1 = float(x[xo + k_u64]); g1 = fma(v1, gw, g1); u1 = fma(v1, uw, u1);
                float v2 = float(x[xo + k_u64 * 2ul]); g2 = fma(v2, gw, g2); u2 = fma(v2, uw, u2);
                float v3 = float(x[xo + k_u64 * 3ul]); g3 = fma(v3, gw, g3); u3 = fma(v3, uw, u3);
                float v4 = float(x[xo + k_u64 * 4ul]); g4 = fma(v4, gw, g4); u4 = fma(v4, uw, u4);
            }
        }
        WRITE_SWIGLU(g0, u0, y_off);
        WRITE_SWIGLU(g1, u1, y_off + n_u64);
        WRITE_SWIGLU(g2, u2, y_off + n_u64 * 2ul);
        WRITE_SWIGLU(g3, u3, y_off + n_u64 * 3ul);
        WRITE_SWIGLU(g4, u4, y_off + n_u64 * 4ul);
    } else {
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
        if (n_ok) {
            ulong w_base = ulong(out_n) * k_u64;
            ulong s_row_base = ulong(out_n >> 5u) * ulong(p.s_stride);
            if ((p.k & 31u) == 0u) {
                for (uint bk4 = 0u; bk4 < blk4_end; bk4 += 4u) {
                    float sc1 = fused_ue8m0_to_f32(s1[s_row_base + ulong(bk4 + blk_off)]);
                    float sc3 = fused_ue8m0_to_f32(s3[s_row_base + ulong(bk4 + blk_off)]);
                    ulong col64 = ulong((bk4 << 5u) + elem_off);
                    uchar4 gw = *(device const uchar4*)(&w1[w_base + col64]);
                    uchar4 uw = *(device const uchar4*)(&w3[w_base + col64]);
                    float gw0 = fused_e4m3_to_f32(gw.x) * sc1, gw1 = fused_e4m3_to_f32(gw.y) * sc1;
                    float gw2 = fused_e4m3_to_f32(gw.z) * sc1, gw3 = fused_e4m3_to_f32(gw.w) * sc1;
                    float uw0 = fused_e4m3_to_f32(uw.x) * sc3, uw1 = fused_e4m3_to_f32(uw.y) * sc3;
                    float uw2 = fused_e4m3_to_f32(uw.z) * sc3, uw3 = fused_e4m3_to_f32(uw.w) * sc3;
                    ulong xo = x_base0 + col64;
                    bfloat4 x0 = *(device const bfloat4*)(&x[xo]); FMA4_DUAL(g0, u0, x0, gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3);
                    bfloat4 x1 = *(device const bfloat4*)(&x[xo + k_u64]); FMA4_DUAL(g1, u1, x1, gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3);
                    if (n_tok >= 3u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + k_u64 * 2ul]); FMA4_DUAL(g2, u2, xv, gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3); }
                    if (n_tok >= 4u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + k_u64 * 3ul]); FMA4_DUAL(g3, u3, xv, gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3); }
                    if (n_tok >= 5u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + k_u64 * 4ul]); FMA4_DUAL(g4, u4, xv, gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3); }
                    if (n_tok >= 6u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + k_u64 * 5ul]); FMA4_DUAL(g5, u5, xv, gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3); }
                    if (n_tok >= 7u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + k_u64 * 6ul]); FMA4_DUAL(g6, u6, xv, gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3); }
                    if (n_tok >= 8u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + k_u64 * 7ul]); FMA4_DUAL(g7, u7, xv, gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3); }
                }
                for (uint bk = blk4_end; bk < n_blk_k; ++bk) {
                    float sc1 = fused_ue8m0_to_f32(s1[s_row_base + ulong(bk)]);
                    float sc3 = fused_ue8m0_to_f32(s3[s_row_base + ulong(bk)]);
                    ulong col64 = ulong((bk << 5u) + lane);
                    float gw = fused_e4m3_to_f32(w1[w_base + col64]) * sc1;
                    float uw = fused_e4m3_to_f32(w3[w_base + col64]) * sc3;
                    ulong xo = x_base0 + col64;
                    { float v = float(x[xo]); g0 = fma(v, gw, g0); u0 = fma(v, uw, u0); }
                    { float v = float(x[xo + k_u64]); g1 = fma(v, gw, g1); u1 = fma(v, uw, u1); }
                    if (n_tok >= 3u) { float v = float(x[xo + k_u64 * 2ul]); g2 = fma(v, gw, g2); u2 = fma(v, uw, u2); }
                    if (n_tok >= 4u) { float v = float(x[xo + k_u64 * 3ul]); g3 = fma(v, gw, g3); u3 = fma(v, uw, u3); }
                    if (n_tok >= 5u) { float v = float(x[xo + k_u64 * 4ul]); g4 = fma(v, gw, g4); u4 = fma(v, uw, u4); }
                    if (n_tok >= 6u) { float v = float(x[xo + k_u64 * 5ul]); g5 = fma(v, gw, g5); u5 = fma(v, uw, u5); }
                    if (n_tok >= 7u) { float v = float(x[xo + k_u64 * 6ul]); g6 = fma(v, gw, g6); u6 = fma(v, uw, u6); }
                    if (n_tok >= 8u) { float v = float(x[xo + k_u64 * 7ul]); g7 = fma(v, gw, g7); u7 = fma(v, uw, u7); }
                }
            } else {
                for (uint bk = 0u; bk < n_blk_k; ++bk) {
                    uint col = (bk << 5u) + lane;
                    if (col < p.k) {
                        float sc1 = fused_ue8m0_to_f32(s1[s_row_base + ulong(bk)]);
                        float sc3 = fused_ue8m0_to_f32(s3[s_row_base + ulong(bk)]);
                        float gw = fused_e4m3_to_f32(w1[w_base + ulong(col)]) * sc1;
                        float uw = fused_e4m3_to_f32(w3[w_base + ulong(col)]) * sc3;
                        ulong xo = x_base0 + ulong(col);
                        { float v = float(x[xo]); g0 = fma(v, gw, g0); u0 = fma(v, uw, u0); }
                        { float v = float(x[xo + k_u64]); g1 = fma(v, gw, g1); u1 = fma(v, uw, u1); }
                        if (n_tok >= 3u) { float v = float(x[xo + k_u64 * 2ul]); g2 = fma(v, gw, g2); u2 = fma(v, uw, u2); }
                        if (n_tok >= 4u) { float v = float(x[xo + k_u64 * 3ul]); g3 = fma(v, gw, g3); u3 = fma(v, uw, u3); }
                        if (n_tok >= 5u) { float v = float(x[xo + k_u64 * 4ul]); g4 = fma(v, gw, g4); u4 = fma(v, uw, u4); }
                        if (n_tok >= 6u) { float v = float(x[xo + k_u64 * 5ul]); g5 = fma(v, gw, g5); u5 = fma(v, uw, u5); }
                        if (n_tok >= 7u) { float v = float(x[xo + k_u64 * 6ul]); g6 = fma(v, gw, g6); u6 = fma(v, uw, u6); }
                        if (n_tok >= 8u) { float v = float(x[xo + k_u64 * 7ul]); g7 = fma(v, gw, g7); u7 = fma(v, uw, u7); }
                    }
                }
            }
        }
        WRITE_SWIGLU(g0, u0, y_off);
        WRITE_SWIGLU(g1, u1, y_off + n_u64);
        if (n_tok >= 3u) WRITE_SWIGLU(g2, u2, y_off + n_u64 * 2ul);
        if (n_tok >= 4u) WRITE_SWIGLU(g3, u3, y_off + n_u64 * 3ul);
        if (n_tok >= 5u) WRITE_SWIGLU(g4, u4, y_off + n_u64 * 4ul);
        if (n_tok >= 6u) WRITE_SWIGLU(g5, u5, y_off + n_u64 * 5ul);
        if (n_tok >= 7u) WRITE_SWIGLU(g6, u6, y_off + n_u64 * 6ul);
        if (n_tok >= 8u) WRITE_SWIGLU(g7, u7, y_off + n_u64 * 7ul);
    }
}

struct Fp8GemmAddParams {
    uint m;
    uint n;
    uint k;
    uint s_stride;
};

#define WRITE_ADD(acc_v, y_idx) \
    { \
        float _s = simd_sum(acc_v); \
        if (n_ok && lane == 0u) { \
            ulong _di = (y_idx); \
            inout_y[_di] = bfloat(float(inout_y[_di]) + _s); \
        } \
    }

kernel void dsv41_fp8_b32_gemm_add_bf16(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* inout_y [[buffer(3)]],
    constant Fp8GemmAddParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t_base = tgid.y * 8u;
    if (t_base >= p.m) return;
    uint n_tok = min(p.m - t_base, 8u);
    uint out_n = tgid.x * 4u + sg;
    bool n_ok = (out_n < p.n);
    ulong k_u64 = ulong(p.k);
    ulong n_u64 = ulong(p.n);
    ulong x_base0 = ulong(t_base) * k_u64;
    ulong y_off = ulong(t_base) * n_u64 + ulong(out_n);

    uint n_blk_k = (p.k + 31u) >> 5u;
    uint blk4_end = n_blk_k & ~3u;
    uint blk_off = lane >> 3u;
    uint elem_off = lane << 2u;

    if (n_tok == 1u) {
        float acc0 = 0.0f;
        if (n_ok) {
            ulong w_base = ulong(out_n) * k_u64;
            ulong s_row_base = ulong(out_n >> 5u) * ulong(p.s_stride);
            if ((p.k & 31u) == 0u) {
                for (uint bk4 = 0u; bk4 < blk4_end; bk4 += 4u) {
                    float sc = fused_ue8m0_to_f32(scale[s_row_base + ulong(bk4 + blk_off)]);
                    ulong col64 = ulong((bk4 << 5u) + elem_off);
                    uchar4 w4 = *(device const uchar4*)(&w[w_base + col64]);
                    bfloat4 x4 = *(device const bfloat4*)(&x[x_base0 + col64]);
                    float sub = fma(float(x4.x), fused_e4m3_to_f32(w4.x), 0.0f);
                    sub = fma(float(x4.y), fused_e4m3_to_f32(w4.y), sub);
                    sub = fma(float(x4.z), fused_e4m3_to_f32(w4.z), sub);
                    sub = fma(float(x4.w), fused_e4m3_to_f32(w4.w), sub);
                    acc0 = fma(sub, sc, acc0);
                }
                for (uint bk = blk4_end; bk < n_blk_k; ++bk) {
                    float sc = fused_ue8m0_to_f32(scale[s_row_base + ulong(bk)]);
                    ulong col64 = ulong((bk << 5u) + lane);
                    acc0 = fma(float(x[x_base0 + col64]) * fused_e4m3_to_f32(w[w_base + col64]), sc, acc0);
                }
            } else {
                for (uint bk = 0u; bk < n_blk_k; ++bk) {
                    uint col = (bk << 5u) + lane;
                    if (col < p.k) {
                        float sc = fused_ue8m0_to_f32(scale[s_row_base + ulong(bk)]);
                        acc0 = fma(float(x[x_base0 + ulong(col)]) * fused_e4m3_to_f32(w[w_base + ulong(col)]), sc, acc0);
                    }
                }
            }
        }
        WRITE_ADD(acc0, y_off);
    } else if (n_tok == 5u && (p.k & 31u) == 0u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f, acc4 = 0.0f;
        if (n_ok) {
            ulong w_base = ulong(out_n) * k_u64;
            ulong s_row_base = ulong(out_n >> 5u) * ulong(p.s_stride);
            for (uint bk4 = 0u; bk4 < blk4_end; bk4 += 4u) {
                float sc = fused_ue8m0_to_f32(scale[s_row_base + ulong(bk4 + blk_off)]);
                ulong col64 = ulong((bk4 << 5u) + elem_off);
                uchar4 w4 = *(device const uchar4*)(&w[w_base + col64]);
                float w0 = fused_e4m3_to_f32(w4.x) * sc;
                float w1 = fused_e4m3_to_f32(w4.y) * sc;
                float w2 = fused_e4m3_to_f32(w4.z) * sc;
                float w3 = fused_e4m3_to_f32(w4.w) * sc;
                ulong xo = x_base0 + col64;
                bfloat4 x0 = *(device const bfloat4*)(&x[xo]); FMA4(acc0, x0, w0, w1, w2, w3);
                bfloat4 x1 = *(device const bfloat4*)(&x[xo + k_u64]); FMA4(acc1, x1, w0, w1, w2, w3);
                bfloat4 x2 = *(device const bfloat4*)(&x[xo + k_u64 * 2ul]); FMA4(acc2, x2, w0, w1, w2, w3);
                bfloat4 x3 = *(device const bfloat4*)(&x[xo + k_u64 * 3ul]); FMA4(acc3, x3, w0, w1, w2, w3);
                bfloat4 x4 = *(device const bfloat4*)(&x[xo + k_u64 * 4ul]); FMA4(acc4, x4, w0, w1, w2, w3);
            }
            for (uint bk = blk4_end; bk < n_blk_k; ++bk) {
                float sc = fused_ue8m0_to_f32(scale[s_row_base + ulong(bk)]);
                ulong col64 = ulong((bk << 5u) + lane);
                float ws = fused_e4m3_to_f32(w[w_base + col64]) * sc;
                ulong xo = x_base0 + col64;
                acc0 = fma(float(x[xo]), ws, acc0);
                acc1 = fma(float(x[xo + k_u64]), ws, acc1);
                acc2 = fma(float(x[xo + k_u64 * 2ul]), ws, acc2);
                acc3 = fma(float(x[xo + k_u64 * 3ul]), ws, acc3);
                acc4 = fma(float(x[xo + k_u64 * 4ul]), ws, acc4);
            }
        }
        WRITE_ADD(acc0, y_off);
        WRITE_ADD(acc1, y_off + n_u64);
        WRITE_ADD(acc2, y_off + n_u64 * 2ul);
        WRITE_ADD(acc3, y_off + n_u64 * 3ul);
        WRITE_ADD(acc4, y_off + n_u64 * 4ul);
    } else {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
        if (n_ok) {
            ulong w_base = ulong(out_n) * k_u64;
            ulong s_row_base = ulong(out_n >> 5u) * ulong(p.s_stride);
            if ((p.k & 31u) == 0u) {
                for (uint bk4 = 0u; bk4 < blk4_end; bk4 += 4u) {
                    float sc = fused_ue8m0_to_f32(scale[s_row_base + ulong(bk4 + blk_off)]);
                    ulong col64 = ulong((bk4 << 5u) + elem_off);
                    uchar4 w4 = *(device const uchar4*)(&w[w_base + col64]);
                    float w0 = fused_e4m3_to_f32(w4.x) * sc;
                    float w1 = fused_e4m3_to_f32(w4.y) * sc;
                    float w2 = fused_e4m3_to_f32(w4.z) * sc;
                    float w3 = fused_e4m3_to_f32(w4.w) * sc;
                    ulong xo = x_base0 + col64;
                    bfloat4 x0 = *(device const bfloat4*)(&x[xo]); FMA4(acc0, x0, w0, w1, w2, w3);
                    bfloat4 x1 = *(device const bfloat4*)(&x[xo + k_u64]); FMA4(acc1, x1, w0, w1, w2, w3);
                    if (n_tok >= 3u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + k_u64 * 2ul]); FMA4(acc2, xv, w0, w1, w2, w3); }
                    if (n_tok >= 4u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + k_u64 * 3ul]); FMA4(acc3, xv, w0, w1, w2, w3); }
                    if (n_tok >= 5u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + k_u64 * 4ul]); FMA4(acc4, xv, w0, w1, w2, w3); }
                    if (n_tok >= 6u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + k_u64 * 5ul]); FMA4(acc5, xv, w0, w1, w2, w3); }
                    if (n_tok >= 7u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + k_u64 * 6ul]); FMA4(acc6, xv, w0, w1, w2, w3); }
                    if (n_tok >= 8u) { bfloat4 xv = *(device const bfloat4*)(&x[xo + k_u64 * 7ul]); FMA4(acc7, xv, w0, w1, w2, w3); }
                }
                for (uint bk = blk4_end; bk < n_blk_k; ++bk) {
                    float sc = fused_ue8m0_to_f32(scale[s_row_base + ulong(bk)]);
                    ulong col64 = ulong((bk << 5u) + lane);
                    float ws = fused_e4m3_to_f32(w[w_base + col64]) * sc;
                    ulong xo = x_base0 + col64;
                    acc0 = fma(float(x[xo]), ws, acc0);
                    acc1 = fma(float(x[xo + k_u64]), ws, acc1);
                    if (n_tok >= 3u) acc2 = fma(float(x[xo + k_u64 * 2ul]), ws, acc2);
                    if (n_tok >= 4u) acc3 = fma(float(x[xo + k_u64 * 3ul]), ws, acc3);
                    if (n_tok >= 5u) acc4 = fma(float(x[xo + k_u64 * 4ul]), ws, acc4);
                    if (n_tok >= 6u) acc5 = fma(float(x[xo + k_u64 * 5ul]), ws, acc5);
                    if (n_tok >= 7u) acc6 = fma(float(x[xo + k_u64 * 6ul]), ws, acc6);
                    if (n_tok >= 8u) acc7 = fma(float(x[xo + k_u64 * 7ul]), ws, acc7);
                }
            } else {
                for (uint bk = 0u; bk < n_blk_k; ++bk) {
                    uint col = (bk << 5u) + lane;
                    if (col < p.k) {
                        float sc = fused_ue8m0_to_f32(scale[s_row_base + ulong(bk)]);
                        float ws = fused_e4m3_to_f32(w[w_base + ulong(col)]) * sc;
                        ulong xo = x_base0 + ulong(col);
                        acc0 = fma(float(x[xo]), ws, acc0);
                        acc1 = fma(float(x[xo + k_u64]), ws, acc1);
                        if (n_tok >= 3u) acc2 = fma(float(x[xo + k_u64 * 2ul]), ws, acc2);
                        if (n_tok >= 4u) acc3 = fma(float(x[xo + k_u64 * 3ul]), ws, acc3);
                        if (n_tok >= 5u) acc4 = fma(float(x[xo + k_u64 * 4ul]), ws, acc4);
                        if (n_tok >= 6u) acc5 = fma(float(x[xo + k_u64 * 5ul]), ws, acc5);
                        if (n_tok >= 7u) acc6 = fma(float(x[xo + k_u64 * 6ul]), ws, acc6);
                        if (n_tok >= 8u) acc7 = fma(float(x[xo + k_u64 * 7ul]), ws, acc7);
                    }
                }
            }
        }
        WRITE_ADD(acc0, y_off);
        WRITE_ADD(acc1, y_off + n_u64);
        if (n_tok >= 3u) WRITE_ADD(acc2, y_off + n_u64 * 2ul);
        if (n_tok >= 4u) WRITE_ADD(acc3, y_off + n_u64 * 3ul);
        if (n_tok >= 5u) WRITE_ADD(acc4, y_off + n_u64 * 4ul);
        if (n_tok >= 6u) WRITE_ADD(acc5, y_off + n_u64 * 5ul);
        if (n_tok >= 7u) WRITE_ADD(acc6, y_off + n_u64 * 6ul);
        if (n_tok >= 8u) WRITE_ADD(acc7, y_off + n_u64 * 7ul);
    }
}
";

#[repr(C)]
#[derive(Clone, Copy)]
struct CopyU32Params {
    n_u32: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SwaWriteUndoParams {
    start_pos: u32,
    n_rows: u32,
    win_size: u32,
    head_dim: u32,
    record_undo: u32,
    stage_row_offset: u32,
    do_stage: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DirectAttnNvfp4Params {
    n_tokens: u32,
    n_heads: u32,
    start_pos: u32,
    win: u32,
    n_comp_slots: u32,
    comp_len: u32,
    wrapped: u32,
    softmax_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct StageAndGatherParams {
    n_swa: u32,
    n_comp: u32,
    comp_dst_offset: u32,
    row_dim: u32,
    max_comp_rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BuildWrappedIdxsParams {
    seq_len: u32,
    start_pos: u32,
    win: u32,
    old_valid: u32,
    n_comp_slots: u32,
    comp_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GroupedFp8Params {
    m: u32,
    o_groups: u32,
    o_rank: u32,
    group_in: u32,
    s_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GroupedBf16Params {
    m: u32,
    o_groups: u32,
    o_rank: u32,
    group_in: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MhcProjRmsParams {
    m: u32,
    mix_hc: u32,
    hc_dim: u32,
    rms_norm_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MhcSinkhornScaledParams {
    n_tokens: u32,
    num_streams: u32,
    sinkhorn_iters: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf16GemmF32ScaleParams {
    m: u32,
    n: u32,
    k: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Fp8GateUpSwiGluParams {
    m: u32,
    n: u32,
    k: u32,
    s_stride: u32,
    limit: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Fp8GemmAddParams {
    m: u32,
    n: u32,
    k: u32,
    s_stride: u32,
}

pub(super) struct Dsv41MetalFusedOps {
    _lib: MetalLibrary,
    copy_u32: MetalPipeline,
    swa_ring_write_undo_bf16: MetalPipeline,
    swa_quant_write_undo_nvfp4: MetalPipeline,
    swa_copy_write_undo_nvfp4: MetalPipeline,
    sparse_kv_attn_direct_nvfp4_hd512: MetalPipeline,
    stage_swa_and_gather_nvfp4: MetalPipeline,
    stage_swa_and_gather_bf16: MetalPipeline,
    build_swa_wrapped_plus_topk_idxs_i32: MetalPipeline,
    grouped_fp8_b32_ue8m0_bf16: MetalPipeline,
    grouped_bf16: MetalPipeline,
    mhc_proj_rms_bf16: MetalPipeline,
    mhc_sinkhorn_scaled_f32: MetalPipeline,
    bf16_gemm_f32_scale: MetalPipeline,
    fp8_b32_gate_up_swiglu_bf16: MetalPipeline,
    fp8_b32_gemm_add_bf16: MetalPipeline,
}

impl Dsv41MetalFusedOps {
    pub(super) fn compile(dev: &MetalDevice) -> Result<Self> {
        let lib = dev
            .compile_source(DSV41_FUSED_METAL_SRC)
            .context("compiling DeepSeek-V4.1 fused Metal compute shaders")?;
        let p = |name: &str| dev.create_pipeline(&lib, name);
        Ok(Self {
            copy_u32: p("dsv41_copy_u32")?,
            swa_ring_write_undo_bf16: p("dsv41_swa_ring_write_undo_bf16")?,
            swa_quant_write_undo_nvfp4: p("dsv41_swa_quant_write_undo_nvfp4")?,
            swa_copy_write_undo_nvfp4: p("dsv41_swa_copy_write_undo_nvfp4")?,
            sparse_kv_attn_direct_nvfp4_hd512: p("dsv41_sparse_kv_attn_direct_nvfp4_hd512")?,
            stage_swa_and_gather_nvfp4: p("dsv41_stage_swa_and_gather_nvfp4")?,
            stage_swa_and_gather_bf16: p("dsv41_stage_swa_and_gather_bf16")?,
            build_swa_wrapped_plus_topk_idxs_i32: p("dsv41_build_swa_wrapped_plus_topk_idxs_i32")?,
            grouped_fp8_b32_ue8m0_bf16: p("dsv41_grouped_fp8_b32_ue8m0_bf16")?,
            grouped_bf16: p("dsv41_grouped_bf16")?,
            mhc_proj_rms_bf16: p("dsv41_mhc_proj_rms_bf16")?,
            mhc_sinkhorn_scaled_f32: p("dsv41_mhc_sinkhorn_scaled_f32")?,
            bf16_gemm_f32_scale: p("dsv41_bf16_gemm_f32_scale")?,
            fp8_b32_gate_up_swiglu_bf16: p("dsv41_fp8_b32_gate_up_swiglu_bf16")?,
            fp8_b32_gemm_add_bf16: p("dsv41_fp8_b32_gemm_add_bf16")?,
            _lib: lib,
        })
    }

    pub(super) fn copy_bytes_u32(
        &self,
        cmd: &mut MetalCmdEncoder,
        src: (&MetalBuffer, u64),
        dst: (&MetalBuffer, u64),
        bytes: usize,
    ) {
        if bytes == 0 {
            return;
        }
        debug_assert!(
            bytes.is_multiple_of(4),
            "copy_bytes_u32 requires 4B multiple"
        );
        let n_u32 = (bytes / 4) as u32;
        let n_quads = n_u32.div_ceil(4);
        cmd.dispatch(
            &self.copy_u32,
            (n_quads.div_ceil(256), 1, 1),
            (256, 1, 1),
            &[src, dst],
            Some(&CopyU32Params { n_u32 }),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "fused SWA ring write/undo/stage params"
    )]
    pub(super) fn swa_ring_write_undo_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        src: (&MetalBuffer, u64),
        ring: (&MetalBuffer, u64),
        undo: (&MetalBuffer, u64),
        stage: (&MetalBuffer, u64),
        start_pos: usize,
        n_rows: usize,
        win_size: usize,
        head_dim: usize,
        record_undo: bool,
        stage_row_offset: usize,
        do_stage: bool,
    ) {
        if n_rows == 0 {
            return;
        }
        let row_bytes = (head_dim * size_of::<u16>()) as u64;
        let mut done = 0usize;
        while done < n_rows {
            let chunk = (n_rows - done).min(win_size);
            let off = done as u64 * row_bytes;
            cmd.dispatch(
                &self.swa_ring_write_undo_bf16,
                ((head_dim as u32).div_ceil(256), chunk as u32, 1),
                (256, 1, 1),
                &[(src.0, src.1 + off), ring, (undo.0, undo.1 + off), stage],
                Some(&SwaWriteUndoParams {
                    start_pos: (start_pos + done) as u32,
                    n_rows: chunk as u32,
                    win_size: win_size as u32,
                    head_dim: head_dim as u32,
                    record_undo: u32::from(record_undo),
                    stage_row_offset: (stage_row_offset + done) as u32,
                    do_stage: u32::from(do_stage),
                }),
            );
            done += chunk;
            if done < n_rows {
                cmd.memory_barrier();
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "fused NVFP4 quant + SWA ring write/undo/stage params"
    )]
    pub(super) fn swa_quant_write_undo_nvfp4(
        &self,
        cmd: &mut MetalCmdEncoder,
        src_bf16: (&MetalBuffer, u64),
        ring_q: (&MetalBuffer, u64),
        ring_s: (&MetalBuffer, u64),
        undo_q: (&MetalBuffer, u64),
        undo_s: (&MetalBuffer, u64),
        stage_q: (&MetalBuffer, u64),
        stage_s: (&MetalBuffer, u64),
        start_pos: usize,
        n_rows: usize,
        win_size: usize,
        head_dim: usize,
        record_undo: bool,
        stage_row_offset: usize,
        do_stage: bool,
    ) {
        if n_rows == 0 {
            return;
        }
        let src_row_bytes = (head_dim * size_of::<u16>()) as u64;
        let q_row_bytes = (head_dim / 2) as u64;
        let s_row_bytes = (head_dim / 16) as u64;
        let mut done = 0usize;
        while done < n_rows {
            let chunk = (n_rows - done).min(win_size);
            cmd.dispatch(
                &self.swa_quant_write_undo_nvfp4,
                (chunk as u32, 1, 1),
                (64, 1, 1),
                &[
                    (src_bf16.0, src_bf16.1 + done as u64 * src_row_bytes),
                    ring_q,
                    ring_s,
                    (undo_q.0, undo_q.1 + done as u64 * q_row_bytes),
                    (undo_s.0, undo_s.1 + done as u64 * s_row_bytes),
                    stage_q,
                    stage_s,
                ],
                Some(&SwaWriteUndoParams {
                    start_pos: (start_pos + done) as u32,
                    n_rows: chunk as u32,
                    win_size: win_size as u32,
                    head_dim: head_dim as u32,
                    record_undo: u32::from(record_undo),
                    stage_row_offset: (stage_row_offset + done) as u32,
                    do_stage: u32::from(do_stage),
                }),
            );
            done += chunk;
            if done < n_rows {
                cmd.memory_barrier();
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "pre-quantized NVFP4 ring write + undo"
    )]
    pub(super) fn swa_copy_write_undo_nvfp4(
        &self,
        cmd: &mut MetalCmdEncoder,
        src_q: (&MetalBuffer, u64),
        src_s: (&MetalBuffer, u64),
        ring_q: (&MetalBuffer, u64),
        ring_s: (&MetalBuffer, u64),
        undo_q: (&MetalBuffer, u64),
        undo_s: (&MetalBuffer, u64),
        start_pos: usize,
        n_rows: usize,
        win_size: usize,
        head_dim: usize,
        record_undo: bool,
    ) {
        if n_rows == 0 {
            return;
        }
        let half_d = head_dim / 2;
        cmd.dispatch(
            &self.swa_copy_write_undo_nvfp4,
            (n_rows as u32, (half_d as u32).div_ceil(256), 1),
            (256, 1, 1),
            &[src_q, src_s, ring_q, ring_s, undo_q, undo_s],
            Some(&SwaWriteUndoParams {
                start_pos: start_pos as u32,
                n_rows: n_rows as u32,
                win_size: win_size as u32,
                head_dim: head_dim as u32,
                record_undo: u32::from(record_undo),
                stage_row_offset: 0,
                do_stage: 0,
            }),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "direct zero-barrier NVFP4 hd=512 attention"
    )]
    pub(super) fn sparse_kv_attn_direct_nvfp4_hd512(
        &self,
        cmd: &mut MetalCmdEncoder,
        q: (&MetalBuffer, u64),
        swa_q: (&MetalBuffer, u64),
        swa_s: (&MetalBuffer, u64),
        new_q: (&MetalBuffer, u64),
        new_s: (&MetalBuffer, u64),
        comp_q: (&MetalBuffer, u64),
        comp_s: (&MetalBuffer, u64),
        active_topk: (&MetalBuffer, u64),
        attn_sink: (&MetalBuffer, u64),
        out: (&MetalBuffer, u64),
        n_tokens: usize,
        n_heads: usize,
        start_pos: usize,
        win: usize,
        n_comp_slots: usize,
        comp_len: usize,
        wrapped: bool,
        softmax_scale: f32,
    ) {
        if n_tokens == 0 || n_heads == 0 {
            return;
        }
        cmd.dispatch(
            &self.sparse_kv_attn_direct_nvfp4_hd512,
            (n_heads as u32, n_tokens as u32, 1),
            (128, 1, 1),
            &[
                q,
                swa_q,
                swa_s,
                new_q,
                new_s,
                comp_q,
                comp_s,
                active_topk,
                attn_sink,
                out,
            ],
            Some(&DirectAttnNvfp4Params {
                n_tokens: n_tokens as u32,
                n_heads: n_heads as u32,
                start_pos: start_pos as u32,
                win: win as u32,
                n_comp_slots: n_comp_slots as u32,
                comp_len: comp_len as u32,
                wrapped: u32::from(wrapped),
                softmax_scale,
            }),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "fused SWA stage + compressed gather params"
    )]
    pub(super) fn stage_swa_and_gather_nvfp4(
        &self,
        cmd: &mut MetalCmdEncoder,
        ring_q: (&MetalBuffer, u64),
        ring_s: (&MetalBuffer, u64),
        comp_q: (&MetalBuffer, u64),
        comp_s: (&MetalBuffer, u64),
        indices: (&MetalBuffer, u64),
        dst_q: (&MetalBuffer, u64),
        dst_s: (&MetalBuffer, u64),
        n_swa: usize,
        n_comp: usize,
        comp_dst_offset: usize,
        row_dim: usize,
        max_comp_rows: usize,
    ) {
        let total = n_swa + n_comp;
        if total == 0 {
            return;
        }
        let half_d = row_dim / 2;
        cmd.dispatch(
            &self.stage_swa_and_gather_nvfp4,
            (total as u32, (half_d as u32).div_ceil(256), 1),
            (256, 1, 1),
            &[ring_q, ring_s, comp_q, comp_s, indices, dst_q, dst_s],
            Some(&StageAndGatherParams {
                n_swa: n_swa as u32,
                n_comp: n_comp as u32,
                comp_dst_offset: comp_dst_offset as u32,
                row_dim: row_dim as u32,
                max_comp_rows: max_comp_rows as u32,
            }),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "fused SWA stage + compressed gather params"
    )]
    pub(super) fn stage_swa_and_gather_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        ring: (&MetalBuffer, u64),
        comp: (&MetalBuffer, u64),
        indices: (&MetalBuffer, u64),
        dst: (&MetalBuffer, u64),
        n_swa: usize,
        n_comp: usize,
        comp_dst_offset: usize,
        row_dim: usize,
        max_comp_rows: usize,
    ) {
        let total = n_swa + n_comp;
        if total == 0 {
            return;
        }
        cmd.dispatch(
            &self.stage_swa_and_gather_bf16,
            (total as u32, (row_dim as u32).div_ceil(256), 1),
            (256, 1, 1),
            &[ring, comp, indices, dst],
            Some(&StageAndGatherParams {
                n_swa: n_swa as u32,
                n_comp: n_comp as u32,
                comp_dst_offset: comp_dst_offset as u32,
                row_dim: row_dim as u32,
                max_comp_rows: max_comp_rows as u32,
            }),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "wrapped SWA+top-K index builder params"
    )]
    pub(super) fn build_swa_wrapped_plus_topk_idxs_i32(
        &self,
        cmd: &mut MetalCmdEncoder,
        topk_i32: (&MetalBuffer, u64),
        out_idxs: (&MetalBuffer, u64),
        seq_len: usize,
        start_pos: usize,
        win: usize,
        old_valid: usize,
        n_comp_slots: usize,
        comp_len: usize,
    ) {
        let max_k = win + n_comp_slots;
        if seq_len == 0 || max_k == 0 {
            return;
        }
        cmd.dispatch(
            &self.build_swa_wrapped_plus_topk_idxs_i32,
            ((max_k as u32).div_ceil(256), seq_len as u32, 1),
            (256, 1, 1),
            &[topk_i32, out_idxs],
            Some(&BuildWrappedIdxsParams {
                seq_len: seq_len as u32,
                start_pos: start_pos as u32,
                win: win as u32,
                old_valid: old_valid as u32,
                n_comp_slots: n_comp_slots as u32,
                comp_len: comp_len as u32,
            }),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "single-dispatch grouped FP8 GEMM params"
    )]
    pub(super) fn grouped_fp8_b32_ue8m0_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        scale: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        m: usize,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        s_stride: usize,
    ) {
        if m == 0 || o_groups == 0 || o_rank == 0 {
            return;
        }
        cmd.dispatch(
            &self.grouped_fp8_b32_ue8m0_bf16,
            (
                (o_rank as u32).div_ceil(4),
                (m as u32).div_ceil(8),
                o_groups as u32,
            ),
            (128, 1, 1),
            &[x, w, scale, y],
            Some(&GroupedFp8Params {
                m: m as u32,
                o_groups: o_groups as u32,
                o_rank: o_rank as u32,
                group_in: group_in as u32,
                s_stride: s_stride as u32,
            }),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "single-dispatch grouped BF16 GEMM params"
    )]
    pub(super) fn grouped_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        m: usize,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
    ) {
        if m == 0 || o_groups == 0 || o_rank == 0 {
            return;
        }
        cmd.dispatch(
            &self.grouped_bf16,
            (
                (o_rank as u32).div_ceil(4),
                (m as u32).div_ceil(8),
                o_groups as u32,
            ),
            (128, 1, 1),
            &[x, w, y],
            Some(&GroupedBf16Params {
                m: m as u32,
                o_groups: o_groups as u32,
                o_rank: o_rank as u32,
                group_in: group_in as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "fused mHC proj+rms params")]
    pub(super) fn mhc_proj_rms_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        h: (&MetalBuffer, u64),
        fn_w: (&MetalBuffer, u64),
        mixes_and_rms_out: (&MetalBuffer, u64),
        m: usize,
        mix_hc: usize,
        hc_dim: usize,
        rms_norm_eps: f32,
    ) {
        if m == 0 {
            return;
        }
        cmd.dispatch(
            &self.mhc_proj_rms_bf16,
            ((mix_hc + 1) as u32, (m as u32).div_ceil(8), 1),
            (256, 1, 1),
            &[h, fn_w, mixes_and_rms_out],
            Some(&MhcProjRmsParams {
                m: m as u32,
                mix_hc: mix_hc as u32,
                hc_dim: hc_dim as u32,
                rms_norm_eps,
            }),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "fused scaled mHC sinkhorn params"
    )]
    pub(super) fn mhc_sinkhorn_scaled_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        mixes_and_rms: (&MetalBuffer, u64),
        scale: (&MetalBuffer, u64),
        base: (&MetalBuffer, u64),
        pre: (&MetalBuffer, u64),
        post: (&MetalBuffer, u64),
        comb: (&MetalBuffer, u64),
        n_tokens: usize,
        num_streams: usize,
        sinkhorn_iters: usize,
        eps: f32,
    ) {
        if n_tokens == 0 {
            return;
        }
        cmd.dispatch(
            &self.mhc_sinkhorn_scaled_f32,
            (n_tokens as u32, 1, 1),
            (64, 1, 1),
            &[mixes_and_rms, scale, base, pre, post, comb],
            Some(&MhcSinkhornScaledParams {
                n_tokens: n_tokens as u32,
                num_streams: num_streams as u32,
                sinkhorn_iters: sinkhorn_iters as u32,
                eps,
            }),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "BF16 GEMM to scaled F32 params"
    )]
    pub(super) fn bf16_gemm_f32_scale(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        y_f32: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
        scale: f32,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        cmd.dispatch(
            &self.bf16_gemm_f32_scale,
            ((n as u32).div_ceil(4), (m as u32).div_ceil(8), 1),
            (128, 1, 1),
            &[x, w, y_f32],
            Some(&Bf16GemmF32ScaleParams {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                scale,
            }),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "fused FP8 shared gate+up+swiglu params"
    )]
    pub(super) fn fp8_b32_gate_up_swiglu_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w1: (&MetalBuffer, u64),
        s1: (&MetalBuffer, u64),
        w3: (&MetalBuffer, u64),
        s3: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
        s_stride: usize,
        limit: f32,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        let eff_limit = if limit > 0.0 { limit } else { 1.0e30 };
        cmd.dispatch(
            &self.fp8_b32_gate_up_swiglu_bf16,
            ((n as u32).div_ceil(4), (m as u32).div_ceil(8), 1),
            (128, 1, 1),
            &[x, w1, s1, w3, s3, y],
            Some(&Fp8GateUpSwiGluParams {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                s_stride: s_stride as u32,
                limit: eff_limit,
            }),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "fused FP8 GEMM + residual add params"
    )]
    pub(super) fn fp8_b32_gemm_add_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        w: (&MetalBuffer, u64),
        scale: (&MetalBuffer, u64),
        inout_y: (&MetalBuffer, u64),
        m: usize,
        n: usize,
        k: usize,
        s_stride: usize,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        cmd.dispatch(
            &self.fp8_b32_gemm_add_bf16,
            ((n as u32).div_ceil(4), (m as u32).div_ceil(8), 1),
            (128, 1, 1),
            &[x, w, scale, inout_y],
            Some(&Fp8GemmAddParams {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                s_stride: s_stride as u32,
            }),
        );
    }
}
