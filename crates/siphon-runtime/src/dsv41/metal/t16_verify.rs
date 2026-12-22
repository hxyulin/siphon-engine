//! Dedicated Apple Silicon Metal verify & low-batch (`T = 1..11`) fast-path kernels for
//! `T16` (`K = 2, 3`, `S = 10`, `"T16Q"` `half4` Quad-LUT, `pre_rotated != 0`) routed MoE.
//!
//! Eliminates two major bottlenecks in the generic `laminar_moe_t16_k*_csr` decode kernels
//! across speculative verify (`T = 2..8`):
//! 1. **`R = 2` Gate+Up+SwiGLU** (`8 rows/TG`, direct `x_rot` reads via `sorted_tok_slot` with
//!    zero extra gather dispatch/barrier, compile-time unrolled `BC = 1..4` with zero spills):
//!    cuts `x` loads by 2x and lifts `K=3` GU throughput by ~10-15% (`-1.3 to -2.1 ms/step`).
//! 2. **Expert-parallel `R = 4` W2** (`grid.y = max_unique`, `16 rows/TG`, `"T16Q"` Quad-LUT,
//!    compile-time unrolled `BC = 1..4`, followed by vectorized `bfloat4` slot combine):
//!    eliminates the serial `for (u = sg; u < n_uniq; u += 4)` bottleneck at `T = 2..11`
//!    (`-0.4 to -1.2 ms/step`).

use anyhow::{Context as _, Result};

use super::t16_prefill::Dsv41MetalT16Prefill;
use crate::metal::device::{
    MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
};

const T16_VERIFY_MSL: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

constant float kT16VerifyInvRms = 0.0192275058f;

static inline float t16v_silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

static inline bfloat t16v_swiglu_bf16(float gv, float uv, float limit) {
    if (limit > 0.0f) {
        gv = min(gv, limit);
        uv = clamp(uv, -limit, limit);
    }
    return bfloat(t16v_silu_f32(gv) * uv);
}

static inline uint t16v_fast_div_topk(uint tsv, uint topk, float inv_topk) {
    if (tsv < 0x00800000u) {
        uint q = uint(float(tsv) * inv_topk);
        return ((q + 1u) * topk <= tsv) ? (q + 1u) : ((q * topk > tsv) ? (q - 1u) : q);
    }
    return tsv / topk;
}

template <uint K_TOTAL>
static inline void t16v_extract_pair(
    device const uint* w32,
    uint lane,
    thread uint& win0,
    thread uint& win1
) {
    constexpr uint kWords = 4u * K_TOTAL;
    uint bit_off = lane * (4u * K_TOTAL);
    uint w0 = bit_off >> 5u;
    uint w1 = (w0 + 1u == kWords) ? 0u : (w0 + 1u);
    uint sh = bit_off & 31u;
    ulong pair = (ulong(w32[w1]) << 32ul) | ulong(w32[w0]);
    uint w = uint(pair >> sh);
    win0 = w;
    win1 = w >> (2u * K_TOTAL);
}

template <uint K_TOTAL>
static inline void t16v_decode8_qlut(
    uint win0,
    uint win1,
    device const uchar* cb_u8,
    thread half4& v0,
    thread half4& v1
) {
    constexpr uint kQuadMask = (1u << (10u + K_TOTAL + (K_TOTAL / 2u))) - 1u;
    device const half4* qlut = (device const half4*)(cb_u8 + 16u);
    v0 = qlut[win0 & kQuadMask];
    v1 = qlut[win1 & kQuadMask];
}

// ---------------------------------------------------------------------------
// 0. Fast BF16 -> FP16 H_256 FWHT (eliminates bfloat4 -> half4 converts inside T16!)
// ---------------------------------------------------------------------------
struct Fwht256F16Params {
    uint n_rows;
    uint dim;
};

kernel void dsv41_fwht256_bf16_to_f16(
    device const bfloat* x_in [[buffer(0)]],
    device half* x_out [[buffer(1)]],
    constant Fwht256F16Params& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid.y;
    uint blk = tgid.x;
    uint n_blks = p.dim >> 8u;
    if (row >= p.n_rows || blk >= n_blks) return;
    ulong base = ulong(row) * ulong(p.dim) + ulong(blk << 8u) + ulong(lane * 8u);
    bfloat4 a0 = *(device const bfloat4*)(x_in + base);
    bfloat4 a1 = *(device const bfloat4*)(x_in + base + 4u);
    float v[8] = {
        float(a0.x), float(a0.y), float(a0.z), float(a0.w),
        float(a1.x), float(a1.y), float(a1.z), float(a1.w)
    };
    // Local 8-point FWHT (3 stages)
    #pragma unroll
    for (uint i = 0u; i < 8u; i += 2u) { float a = v[i], b = v[i + 1u]; v[i] = a + b; v[i + 1u] = a - b; }
    #pragma unroll
    for (uint i = 0u; i < 8u; i += 4u) {
        float a0v = v[i], b0v = v[i + 2u]; v[i] = a0v + b0v; v[i + 2u] = a0v - b0v;
        float a1v = v[i + 1u], b1v = v[i + 3u]; v[i + 1u] = a1v + b1v; v[i + 3u] = a1v - b1v;
    }
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) { float a = v[i], b = v[i + 4u]; v[i] = a + b; v[i + 4u] = a - b; }
    // Cross-lane 32-point FWHT (5 stages)
    #pragma unroll
    for (uint stride = 1u; stride < 32u; stride <<= 1u) {
        bool upper = (lane & stride) != 0u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float o = simd_shuffle_xor(v[i], ushort(stride));
            v[i] = upper ? (o - v[i]) : (v[i] + o);
        }
    }
    constexpr float kInv16 = 0.0625f;
    half4 h0 = half4(
        clamp(v[0] * kInv16, -65504.0f, 65504.0f),
        clamp(v[1] * kInv16, -65504.0f, 65504.0f),
        clamp(v[2] * kInv16, -65504.0f, 65504.0f),
        clamp(v[3] * kInv16, -65504.0f, 65504.0f)
    );
    half4 h1 = half4(
        clamp(v[4] * kInv16, -65504.0f, 65504.0f),
        clamp(v[5] * kInv16, -65504.0f, 65504.0f),
        clamp(v[6] * kInv16, -65504.0f, 65504.0f),
        clamp(v[7] * kInv16, -65504.0f, 65504.0f)
    );
    *(device half4*)(x_out + base) = h0;
    *(device half4*)(x_out + base + 4u) = h1;
}

// ---------------------------------------------------------------------------
// 1. Direct-Read R=2 Quad-LUT Gate+Up+SwiGLU (T = 1..11, FP16 pre-rotated x)
// ---------------------------------------------------------------------------
struct T16VerifyGuParams {
    uint num_tokens;
    uint topk;
    uint hidden_dim;
    uint inter_dim;
    uint group_shift;
    float swiglu_limit;
};

template <uint K_TOTAL, uint BC>
static inline void t16v_gu_run_bc(
    device const half* x,
    device const uint* sorted_tok_slot,
    device const uchar* gq0,
    device const half* gs0,
    device const uchar* uq0,
    device const half* us0,
    device const uchar* cb_u8,
    device bfloat* expert_hidden,
    uint pos,
    uint topk,
    float inv_topk,
    uint hidden_dim,
    uint inter_dim,
    uint out_n0,
    uint row1_ok,
    ulong rb,
    ulong rs,
    uint n_chunks,
    uint group_shift,
    float swiglu_limit,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    uint ts[BC];
    device const half* xp[BC];
    float ag0[BC], ag1[BC], au0[BC], au1[BC];
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        ts[t] = sorted_tok_slot[pos + t];
        uint tok = t16v_fast_div_topk(ts[t], topk, inv_topk);
        xp[t] = x + ulong(tok) * ulong(hidden_dim) + lane * 8u;
        ag0[t] = 0.0f; ag1[t] = 0.0f; au0[t] = 0.0f; au1[t] = 0.0f;
    }
    ulong r1b = ulong(row1_ok) * rb;
    ulong r1s = ulong(row1_ok) * rs;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        uint s_idx = (c0 + lane * 8u) >> group_shift;
        ulong ch_off = ulong(ch) * kChBytes;
        half4 x0[BC], x1[BC];
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) {
            x0[t] = *(device const half4*)(xp[t] + c0);
            x1[t] = *(device const half4*)(xp[t] + c0 + 4u);
        }
        uint w0, w1;
        half4 wg0, wg1, wu0, wu1;

        // Row 0
        t16v_extract_pair<K_TOTAL>((device const uint*)(gq0 + ch_off), lane, w0, w1);
        t16v_decode8_qlut<K_TOTAL>(w0, w1, cb_u8, wg0, wg1);
        float sg0 = float(gs0[s_idx]);
        t16v_extract_pair<K_TOTAL>((device const uint*)(uq0 + ch_off), lane, w0, w1);
        t16v_decode8_qlut<K_TOTAL>(w0, w1, cb_u8, wu0, wu1);
        float su0 = float(us0[s_idx]);
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) {
            ag0[t] = fma(float(dot(wg0, x0[t]) + dot(wg1, x1[t])), sg0, ag0[t]);
            au0[t] = fma(float(dot(wu0, x0[t]) + dot(wu1, x1[t])), su0, au0[t]);
        }

        // Row 1
        t16v_extract_pair<K_TOTAL>((device const uint*)(gq0 + r1b + ch_off), lane, w0, w1);
        t16v_decode8_qlut<K_TOTAL>(w0, w1, cb_u8, wg0, wg1);
        float sg1 = float(gs0[r1s + s_idx]);
        t16v_extract_pair<K_TOTAL>((device const uint*)(uq0 + r1b + ch_off), lane, w0, w1);
        t16v_decode8_qlut<K_TOTAL>(w0, w1, cb_u8, wu0, wu1);
        float su1 = float(us0[r1s + s_idx]);
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) {
            ag1[t] = fma(float(dot(wg0, x0[t]) + dot(wg1, x1[t])), sg1, ag1[t]);
            au1[t] = fma(float(dot(wu0, x0[t]) + dot(wu1, x1[t])), su1, au1[t]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        float gv0 = simd_sum(ag0[t]) * kT16VerifyInvRms;
        float uv0 = simd_sum(au0[t]) * kT16VerifyInvRms;
        float gv1 = simd_sum(ag1[t]) * kT16VerifyInvRms;
        float uv1 = simd_sum(au1[t]) * kT16VerifyInvRms;
        if (lane == 0u) {
            ulong base = ulong(ts[t]) * ulong(inter_dim) + ulong(out_n0);
            expert_hidden[base] = t16v_swiglu_bf16(gv0, uv0, swiglu_limit);
            if (row1_ok != 0u) {
                expert_hidden[base + 1ul] = t16v_swiglu_bf16(gv1, uv1, swiglu_limit);
            }
        }
    }
}

// Single-row-at-a-time 1x-weight-read path for hot experts (`BC in 5..=8`): keeps `<= 16`
// float accumulators per pass (zero spills) while reading each expert weight matrix ONCE
// instead of looping twice over `BC=4` + remainder!
template <uint K_TOTAL, uint BC>
static inline void t16v_gu_run_bc_1r(
    device const half* x,
    device const uint* sorted_tok_slot,
    device const uchar* gq_row,
    device const half* gs_row,
    device const uchar* uq_row,
    device const half* us_row,
    device const uchar* cb_u8,
    device bfloat* expert_hidden,
    uint pos,
    uint topk,
    float inv_topk,
    uint hidden_dim,
    uint inter_dim,
    uint out_n,
    uint n_chunks,
    uint group_shift,
    float swiglu_limit,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    uint ts[BC];
    device const half* xp[BC];
    float ag[BC], au[BC];
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        ts[t] = sorted_tok_slot[pos + t];
        uint tok = t16v_fast_div_topk(ts[t], topk, inv_topk);
        xp[t] = x + ulong(tok) * ulong(hidden_dim) + lane * 8u;
        ag[t] = 0.0f; au[t] = 0.0f;
    }
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        uint s_idx = (c0 + lane * 8u) >> group_shift;
        ulong ch_off = ulong(ch) * kChBytes;
        uint w0, w1;
        half4 wg0, wg1, wu0, wu1;
        t16v_extract_pair<K_TOTAL>((device const uint*)(gq_row + ch_off), lane, w0, w1);
        t16v_decode8_qlut<K_TOTAL>(w0, w1, cb_u8, wg0, wg1);
        float sg = float(gs_row[s_idx]);
        t16v_extract_pair<K_TOTAL>((device const uint*)(uq_row + ch_off), lane, w0, w1);
        t16v_decode8_qlut<K_TOTAL>(w0, w1, cb_u8, wu0, wu1);
        float su = float(us_row[s_idx]);
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) {
            half4 x0 = *(device const half4*)(xp[t] + c0);
            half4 x1 = *(device const half4*)(xp[t] + c0 + 4u);
            ag[t] = fma(float(dot(wg0, x0) + dot(wg1, x1)), sg, ag[t]);
            au[t] = fma(float(dot(wu0, x0) + dot(wu1, x1)), su, au[t]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        float gv = simd_sum(ag[t]) * kT16VerifyInvRms;
        float uv = simd_sum(au[t]) * kT16VerifyInvRms;
        if (lane == 0u) {
            expert_hidden[ulong(ts[t]) * ulong(inter_dim) + ulong(out_n)] =
                t16v_swiglu_bf16(gv, uv, swiglu_limit);
        }
    }
}

template <uint K_TOTAL, uint BC>
static inline void t16v_gu_run_bc_hot(
    device const half* x,
    device const uint* sorted_tok_slot,
    device const uchar* gq0,
    device const half* gs0,
    device const uchar* uq0,
    device const half* us0,
    device const uchar* cb_u8,
    device bfloat* expert_hidden,
    uint pos,
    uint topk,
    float inv_topk,
    uint hidden_dim,
    uint inter_dim,
    uint out_n0,
    uint row1_ok,
    ulong rb,
    ulong rs,
    uint n_chunks,
    uint group_shift,
    float swiglu_limit,
    uint lane
) {
    t16v_gu_run_bc_1r<K_TOTAL, BC>(
        x, sorted_tok_slot, gq0, gs0, uq0, us0, cb_u8, expert_hidden,
        pos, topk, inv_topk, hidden_dim, inter_dim, out_n0, n_chunks, group_shift, swiglu_limit, lane
    );
    if (row1_ok != 0u) {
        t16v_gu_run_bc_1r<K_TOTAL, BC>(
            x, sorted_tok_slot, gq0 + rb, gs0 + rs, uq0 + rb, us0 + rs, cb_u8, expert_hidden,
            pos, topk, inv_topk, hidden_dim, inter_dim, out_n0 + 1u, n_chunks, group_shift, swiglu_limit, lane
        );
    }
}

template <uint K_TOTAL>
kernel void dsv41_t16_gu_verify_quad_r2_impl(
    device const half* x [[buffer(0)]],
    device const uint* unique_expert_ids [[buffer(1)]],
    device const uint* csr_offsets [[buffer(2)]],
    device const uint* sorted_tok_slot [[buffer(3)]],
    device const uint* num_unique_out [[buffer(4)]],
    device const uchar* w_gate_q [[buffer(5)]],
    device const half* w_gate_s [[buffer(6)]],
    device const uchar* w_up_q [[buffer(7)]],
    device const half* w_up_s [[buffer(8)]],
    device const uchar* cb_u8 [[buffer(9)]],
    device bfloat* expert_hidden [[buffer(10)]],
    constant T16VerifyGuParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint u = tgid.y;
    if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;
    uint start = csr_offsets[u];
    uint end = csr_offsets[u + 1u];
    if (start >= end) return;
    uint out_n0 = (tgid.x * 4u + sg) * 2u;
    if (out_n0 >= p.inter_dim) return;
    uint row1_ok = ((out_n0 + 1u) < p.inter_dim) ? 1u : 0u;

    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    uint expert_id = unique_expert_ids[u];
    uint n_chunks = p.hidden_dim >> 8u;
    ulong rb = ulong(n_chunks) * kChBytes;
    ulong rs = ulong(p.hidden_dim >> p.group_shift);
    ulong erow = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n0);
    device const uchar* gq0 = w_gate_q + erow * rb;
    device const half* gs0 = w_gate_s + erow * rs;
    device const uchar* uq0 = w_up_q + erow * rb;
    device const half* us0 = w_up_s + erow * rs;
    float inv_topk = 1.0f / float(p.topk);

    uint pos = start;
    while (pos + 8u <= end) {
        t16v_gu_run_bc_hot<K_TOTAL, 8u>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, cb_u8, expert_hidden,
            pos, p.topk, inv_topk, p.hidden_dim, p.inter_dim, out_n0, row1_ok,
            rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
        pos += 8u;
    }
    uint rem = end - pos;
    if (rem == 7u) {
        t16v_gu_run_bc_hot<K_TOTAL, 7u>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, cb_u8, expert_hidden,
            pos, p.topk, inv_topk, p.hidden_dim, p.inter_dim, out_n0, row1_ok,
            rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    } else if (rem == 6u) {
        t16v_gu_run_bc_hot<K_TOTAL, 6u>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, cb_u8, expert_hidden,
            pos, p.topk, inv_topk, p.hidden_dim, p.inter_dim, out_n0, row1_ok,
            rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    } else if (rem == 5u) {
        t16v_gu_run_bc_hot<K_TOTAL, 5u>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, cb_u8, expert_hidden,
            pos, p.topk, inv_topk, p.hidden_dim, p.inter_dim, out_n0, row1_ok,
            rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    } else if (rem == 4u) {
        t16v_gu_run_bc<K_TOTAL, 4u>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, cb_u8, expert_hidden,
            pos, p.topk, inv_topk, p.hidden_dim, p.inter_dim, out_n0, row1_ok,
            rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    } else if (rem == 3u) {
        t16v_gu_run_bc<K_TOTAL, 3u>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, cb_u8, expert_hidden,
            pos, p.topk, inv_topk, p.hidden_dim, p.inter_dim, out_n0, row1_ok,
            rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    } else if (rem == 2u) {
        t16v_gu_run_bc<K_TOTAL, 2u>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, cb_u8, expert_hidden,
            pos, p.topk, inv_topk, p.hidden_dim, p.inter_dim, out_n0, row1_ok,
            rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    } else if (rem == 1u) {
        t16v_gu_run_bc<K_TOTAL, 1u>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, cb_u8, expert_hidden,
            pos, p.topk, inv_topk, p.hidden_dim, p.inter_dim, out_n0, row1_ok,
            rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    }
}

template [[host_name("dsv41_t16_k2_gu_verify_quad_r2")]]
kernel void dsv41_t16_gu_verify_quad_r2_impl<2u>(
    device const half*, device const uint*, device const uint*, device const uint*,
    device const uint*, device const uchar*, device const half*, device const uchar*,
    device const half*, device const uchar*, device bfloat*, constant T16VerifyGuParams&,
    uint2, uint, uint);
template [[host_name("dsv41_t16_k3_gu_verify_quad_r2")]]
kernel void dsv41_t16_gu_verify_quad_r2_impl<3u>(
    device const half*, device const uint*, device const uint*, device const uint*,
    device const uint*, device const uchar*, device const half*, device const uchar*,
    device const half*, device const uchar*, device bfloat*, constant T16VerifyGuParams&,
    uint2, uint, uint);

// ---------------------------------------------------------------------------
// 2. Expert-Parallel R=4 Quad-LUT W2 (T = 2..11, zero serial u loop)
// ---------------------------------------------------------------------------
struct T16VerifyW2Params {
    uint num_tokens;
    uint topk;
    uint latent_dim;
    uint hidden_dim;
    uint group_shift;
};

template <uint K_TOTAL, uint BC>
static inline void t16v_w2_run_bc(
    device const half* eh_rot,
    device const float* topk_weights,
    device const uint* sorted_tok_slot,
    device const uchar* q0,
    device const half* s0,
    device const uchar* cb_u8,
    device bfloat* slot_out,
    uint pos,
    uint latent_dim,
    uint hidden_dim,
    uint out_d0,
    ulong rb,
    ulong rs,
    uint n_chunks,
    uint group_shift,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    uint ts[BC];
    float tw[BC];
    device const half* hp[BC];
    float a0[BC], a1[BC], a2[BC], a3[BC];
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        ts[t] = sorted_tok_slot[pos + t];
        tw[t] = topk_weights[ts[t]] * kT16VerifyInvRms;
        hp[t] = eh_rot + ulong(ts[t]) * ulong(hidden_dim) + lane * 8u;
        a0[t] = 0.0f; a1[t] = 0.0f; a2[t] = 0.0f; a3[t] = 0.0f;
    }
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        uint s_idx = (c0 + lane * 8u) >> group_shift;
        ulong ch_off = ulong(ch) * kChBytes;
        half4 x0[BC], x1[BC];
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) {
            x0[t] = *(device const half4*)(hp[t] + c0);
            x1[t] = *(device const half4*)(hp[t] + c0 + 4u);
        }
        uint w0, w1;
        half4 d0, d1;

        t16v_extract_pair<K_TOTAL>((device const uint*)(q0 + ch_off), lane, w0, w1);
        t16v_decode8_qlut<K_TOTAL>(w0, w1, cb_u8, d0, d1);
        float sc0 = float(s0[s_idx]);
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) a0[t] = fma(float(dot(d0, x0[t]) + dot(d1, x1[t])), sc0, a0[t]);

        t16v_extract_pair<K_TOTAL>((device const uint*)(q0 + rb + ch_off), lane, w0, w1);
        t16v_decode8_qlut<K_TOTAL>(w0, w1, cb_u8, d0, d1);
        float sc1 = float(s0[rs + s_idx]);
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) a1[t] = fma(float(dot(d0, x0[t]) + dot(d1, x1[t])), sc1, a1[t]);

        t16v_extract_pair<K_TOTAL>((device const uint*)(q0 + 2ul * rb + ch_off), lane, w0, w1);
        t16v_decode8_qlut<K_TOTAL>(w0, w1, cb_u8, d0, d1);
        float sc2 = float(s0[2ul * rs + s_idx]);
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) a2[t] = fma(float(dot(d0, x0[t]) + dot(d1, x1[t])), sc2, a2[t]);

        t16v_extract_pair<K_TOTAL>((device const uint*)(q0 + 3ul * rb + ch_off), lane, w0, w1);
        t16v_decode8_qlut<K_TOTAL>(w0, w1, cb_u8, d0, d1);
        float sc3 = float(s0[3ul * rs + s_idx]);
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) a3[t] = fma(float(dot(d0, x0[t]) + dot(d1, x1[t])), sc3, a3[t]);
    }
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        float v0 = simd_sum(a0[t]) * tw[t];
        float v1 = simd_sum(a1[t]) * tw[t];
        float v2 = simd_sum(a2[t]) * tw[t];
        float v3 = simd_sum(a3[t]) * tw[t];
        if (lane == 0u) {
            *(device bfloat4*)(slot_out + ulong(ts[t]) * ulong(latent_dim) + ulong(out_d0)) =
                bfloat4(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
        }
    }
}

// 2-row-at-a-time 1x-weight-read W2 path for hot experts (`BC in 5..=8`): <= 16 float accs
// per pass (zero spills) while reading each W2 row ONCE instead of twice!
template <uint K_TOTAL, uint BC>
static inline void t16v_w2_run_bc_2r(
    device const half* eh_rot,
    device const float* topk_weights,
    device const uint* sorted_tok_slot,
    device const uchar* q0,
    device const half* s0,
    device const uchar* cb_u8,
    device bfloat* slot_out,
    uint pos,
    uint latent_dim,
    uint hidden_dim,
    uint out_d0,
    ulong rb,
    ulong rs,
    uint n_chunks,
    uint group_shift,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    uint ts[BC];
    float tw[BC];
    device const half* hp[BC];
    float a0[BC], a1[BC];
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        ts[t] = sorted_tok_slot[pos + t];
        tw[t] = topk_weights[ts[t]] * kT16VerifyInvRms;
        hp[t] = eh_rot + ulong(ts[t]) * ulong(hidden_dim) + lane * 8u;
        a0[t] = 0.0f; a1[t] = 0.0f;
    }
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        uint s_idx = (c0 + lane * 8u) >> group_shift;
        ulong ch_off = ulong(ch) * kChBytes;
        uint w0, w1;
        half4 d0, d1, d2, d3;
        t16v_extract_pair<K_TOTAL>((device const uint*)(q0 + ch_off), lane, w0, w1);
        t16v_decode8_qlut<K_TOTAL>(w0, w1, cb_u8, d0, d1);
        float sc0 = float(s0[s_idx]);
        t16v_extract_pair<K_TOTAL>((device const uint*)(q0 + rb + ch_off), lane, w0, w1);
        t16v_decode8_qlut<K_TOTAL>(w0, w1, cb_u8, d2, d3);
        float sc1 = float(s0[rs + s_idx]);
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) {
            half4 x0 = *(device const half4*)(hp[t] + c0);
            half4 x1 = *(device const half4*)(hp[t] + c0 + 4u);
            a0[t] = fma(float(dot(d0, x0) + dot(d1, x1)), sc0, a0[t]);
            a1[t] = fma(float(dot(d2, x0) + dot(d3, x1)), sc1, a1[t]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        float v0 = simd_sum(a0[t]) * tw[t];
        float v1 = simd_sum(a1[t]) * tw[t];
        if (lane == 0u) {
            *(device bfloat2*)(slot_out + ulong(ts[t]) * ulong(latent_dim) + ulong(out_d0)) =
                bfloat2(bfloat(v0), bfloat(v1));
        }
    }
}

template <uint K_TOTAL, uint BC>
static inline void t16v_w2_run_bc_hot(
    device const half* eh_rot,
    device const float* topk_weights,
    device const uint* sorted_tok_slot,
    device const uchar* q0,
    device const half* s0,
    device const uchar* cb_u8,
    device bfloat* slot_out,
    uint pos,
    uint latent_dim,
    uint hidden_dim,
    uint out_d0,
    ulong rb,
    ulong rs,
    uint n_chunks,
    uint group_shift,
    uint lane
) {
    t16v_w2_run_bc_2r<K_TOTAL, BC>(
        eh_rot, topk_weights, sorted_tok_slot, q0, s0, cb_u8, slot_out,
        pos, latent_dim, hidden_dim, out_d0, rb, rs, n_chunks, group_shift, lane
    );
    t16v_w2_run_bc_2r<K_TOTAL, BC>(
        eh_rot, topk_weights, sorted_tok_slot, q0 + 2ul * rb, s0 + 2ul * rs, cb_u8, slot_out,
        pos, latent_dim, hidden_dim, out_d0 + 2u, rb, rs, n_chunks, group_shift, lane
    );
}

template <uint K_TOTAL>
kernel void dsv41_t16_w2_ep_verify_quad_r4_impl(
    device const half* eh_rot [[buffer(0)]],
    device const float* topk_weights [[buffer(1)]],
    device const uint* unique_expert_ids [[buffer(2)]],
    device const uint* csr_offsets [[buffer(3)]],
    device const uint* sorted_tok_slot [[buffer(4)]],
    device const uint* num_unique_out [[buffer(5)]],
    device const uchar* w2_q [[buffer(6)]],
    device const half* w2_s [[buffer(7)]],
    device const uchar* cb_u8 [[buffer(8)]],
    device bfloat* slot_out [[buffer(9)]],
    constant T16VerifyW2Params& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint u = tgid.y;
    if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;
    uint start = csr_offsets[u];
    uint end = csr_offsets[u + 1u];
    if (start >= end) return;
    uint out_d0 = (tgid.x * 4u + sg) * 4u;
    if (out_d0 >= p.latent_dim) return;

    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    uint expert_id = unique_expert_ids[u];
    uint n_chunks = p.hidden_dim >> 8u;
    ulong rb = ulong(n_chunks) * kChBytes;
    ulong rs = ulong(p.hidden_dim >> p.group_shift);
    ulong erow = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d0);
    device const uchar* q0 = w2_q + erow * rb;
    device const half* s0 = w2_s + erow * rs;

    uint pos = start;
    while (pos + 8u <= end) {
        t16v_w2_run_bc_hot<K_TOTAL, 8u>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, cb_u8, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rb, rs, n_chunks, p.group_shift, lane
        );
        pos += 8u;
    }
    uint rem = end - pos;
    if (rem == 7u) {
        t16v_w2_run_bc_hot<K_TOTAL, 7u>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, cb_u8, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rb, rs, n_chunks, p.group_shift, lane
        );
    } else if (rem == 6u) {
        t16v_w2_run_bc_hot<K_TOTAL, 6u>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, cb_u8, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rb, rs, n_chunks, p.group_shift, lane
        );
    } else if (rem == 5u) {
        t16v_w2_run_bc_hot<K_TOTAL, 5u>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, cb_u8, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rb, rs, n_chunks, p.group_shift, lane
        );
    } else if (rem == 4u) {
        t16v_w2_run_bc<K_TOTAL, 4u>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, cb_u8, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rb, rs, n_chunks, p.group_shift, lane
        );
    } else if (rem == 3u) {
        t16v_w2_run_bc<K_TOTAL, 3u>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, cb_u8, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rb, rs, n_chunks, p.group_shift, lane
        );
    } else if (rem == 2u) {
        t16v_w2_run_bc<K_TOTAL, 2u>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, cb_u8, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rb, rs, n_chunks, p.group_shift, lane
        );
    } else if (rem == 1u) {
        t16v_w2_run_bc<K_TOTAL, 1u>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, cb_u8, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rb, rs, n_chunks, p.group_shift, lane
        );
    }
}

template [[host_name("dsv41_t16_k2_w2_ep_verify_quad_r4")]]
kernel void dsv41_t16_w2_ep_verify_quad_r4_impl<2u>(
    device const half*, device const float*, device const uint*, device const uint*,
    device const uint*, device const uint*, device const uchar*, device const half*,
    device const uchar*, device bfloat*, constant T16VerifyW2Params&, uint2, uint, uint);
template [[host_name("dsv41_t16_k3_w2_ep_verify_quad_r4")]]
kernel void dsv41_t16_w2_ep_verify_quad_r4_impl<3u>(
    device const half*, device const float*, device const uint*, device const uint*,
    device const uint*, device const uint*, device const uchar*, device const half*,
    device const uchar*, device bfloat*, constant T16VerifyW2Params&, uint2, uint, uint);
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct Fwht256F16Params {
    n_rows: u32,
    dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct T16VerifyGuParams {
    num_tokens: u32,
    topk: u32,
    hidden_dim: u32,
    inter_dim: u32,
    group_shift: u32,
    swiglu_limit: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct T16VerifyW2Params {
    num_tokens: u32,
    topk: u32,
    latent_dim: u32,
    hidden_dim: u32,
    group_shift: u32,
}

pub(super) struct Dsv41MetalT16Verify {
    _lib: MetalLibrary,
    fwht256_f16: MetalPipeline,
    gu_r2: [MetalPipeline; 2], // K=2, K=3
    w2_ep: [MetalPipeline; 2], // K=2, K=3
}

impl Dsv41MetalT16Verify {
    pub(super) fn compile(dev: &MetalDevice) -> Result<Self> {
        let lib = dev
            .compile_source(T16_VERIFY_MSL)
            .context("compiling DeepSeek-V4.1 T16 verify Metal kernels")?;
        Ok(Self {
            fwht256_f16: dev.create_pipeline(&lib, "dsv41_fwht256_bf16_to_f16")?,
            gu_r2: [
                dev.create_pipeline(&lib, "dsv41_t16_k2_gu_verify_quad_r2")?,
                dev.create_pipeline(&lib, "dsv41_t16_k3_gu_verify_quad_r2")?,
            ],
            w2_ep: [
                dev.create_pipeline(&lib, "dsv41_t16_k2_w2_ep_verify_quad_r4")?,
                dev.create_pipeline(&lib, "dsv41_t16_k3_w2_ep_verify_quad_r4")?,
            ],
            _lib: lib,
        })
    }

    pub(super) fn fwht256_bf16_to_f16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x_in: (&MetalBuffer, u64),
        x_out_f16: (&MetalBuffer, u64),
        n_rows: usize,
        dim: usize,
    ) {
        if n_rows == 0 || dim == 0 {
            return;
        }
        cmd.dispatch(
            &self.fwht256_f16,
            ((dim / 256) as u32, n_rows as u32, 1),
            (32, 1, 1),
            &[x_in, x_out_f16],
            Some(&Fwht256F16Params {
                n_rows: n_rows as u32,
                dim: dim as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "T16 verify R=2 Gate+Up ABI")]
    pub(super) fn gate_up_swiglu(
        &self,
        cmd: &mut MetalCmdEncoder,
        k_bits: u32,
        x_rot: (&MetalBuffer, u64),
        unique_expert_ids: (&MetalBuffer, u64),
        csr_offsets: (&MetalBuffer, u64),
        sorted_tok_slot: (&MetalBuffer, u64),
        num_unique_out: (&MetalBuffer, u64),
        w1_q: (&MetalBuffer, u64),
        w1_s: (&MetalBuffer, u64),
        w3_q: (&MetalBuffer, u64),
        w3_s: (&MetalBuffer, u64),
        qlut: (&MetalBuffer, u64),
        expert_hidden: (&MetalBuffer, u64),
        num_tokens: usize,
        topk: usize,
        hidden_dim: usize,
        inter_dim: usize,
        group_shift: u32,
        swiglu_limit: f32,
        max_unique: u32,
    ) {
        let k_idx = (k_bits - 2) as usize;
        cmd.dispatch(
            &self.gu_r2[k_idx],
            ((inter_dim as u32).div_ceil(8), max_unique, 1),
            (128, 1, 1),
            &[
                x_rot,
                unique_expert_ids,
                csr_offsets,
                sorted_tok_slot,
                num_unique_out,
                w1_q,
                w1_s,
                w3_q,
                w3_s,
                qlut,
                expert_hidden,
            ],
            Some(&T16VerifyGuParams {
                num_tokens: num_tokens as u32,
                topk: topk as u32,
                hidden_dim: hidden_dim as u32,
                inter_dim: inter_dim as u32,
                group_shift,
                swiglu_limit,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "T16 verify EP R=4 W2 ABI")]
    pub(super) fn w2_combine(
        &self,
        cmd: &mut MetalCmdEncoder,
        t16_prefill: &Dsv41MetalT16Prefill,
        k_bits: u32,
        eh_rot: (&MetalBuffer, u64),
        topk_weights: (&MetalBuffer, u64),
        unique_expert_ids: (&MetalBuffer, u64),
        csr_offsets: (&MetalBuffer, u64),
        sorted_tok_slot: (&MetalBuffer, u64),
        num_unique_out: (&MetalBuffer, u64),
        w2_q: (&MetalBuffer, u64),
        w2_s: (&MetalBuffer, u64),
        qlut: (&MetalBuffer, u64),
        slot_out: (&MetalBuffer, u64),
        out: (&MetalBuffer, u64),
        num_tokens: usize,
        topk: usize,
        latent_dim: usize,
        hidden_dim: usize,
        group_shift: u32,
        max_unique: u32,
    ) {
        let k_idx = (k_bits - 2) as usize;
        cmd.dispatch(
            &self.w2_ep[k_idx],
            ((latent_dim as u32).div_ceil(16), max_unique, 1),
            (128, 1, 1),
            &[
                eh_rot,
                topk_weights,
                unique_expert_ids,
                csr_offsets,
                sorted_tok_slot,
                num_unique_out,
                w2_q,
                w2_s,
                qlut,
                slot_out,
            ],
            Some(&T16VerifyW2Params {
                num_tokens: num_tokens as u32,
                topk: topk as u32,
                latent_dim: latent_dim as u32,
                hidden_dim: hidden_dim as u32,
                group_shift,
            }),
        );
        cmd.memory_barrier();
        t16_prefill.slot_combine(cmd, slot_out, out, num_tokens, topk, latent_dim);
    }
}
