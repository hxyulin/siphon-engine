//! High-throughput Apple Silicon Metal prefill & batched-decode kernels for `T16` (`K=2, 3`,
//! `S=10`, `8 KiB` L1-resident Pair-LUT) routed MoE layers (`seq_len >= 12`, `pre_rotated != 0`).
//!
//! Eliminates two major prefill/batch bottlenecks on Apple M5 Max:
//! 1. **1x-read expert-parallel `W2`** (`grid.y = max_unique`, zero atomics): writes weighted
//!    per-slot outputs `[T * topk, D]` and reduces `topk` slots in a tiny vectorized `bfloat4`
//!    combine pass (`~35 us/layer`), removing the `2x-32x` redundant expert weight reads of the
//!    `grid.y = ceil(T/8)` decode-oriented `W2` kernel at `T = 12..512`.
//! 2. **Three-bucket concurrent dispatch (`bc = 1..4` zero-TG scalar `R=2/4`, `bc = 5..16`
//!    Direct-Device-A Metal 4 `16x32x64` with `gz=1`, and `bc >= 17` Metal 4 `32x32x64`)**:
//!    keeps cold experts at maximum occupancy (`0 B` TG memory, zero barriers), halves `T16`
//!    weight decodes & barriers on hot Zipfian experts (`bc >= 17`), and fits the entire
//!    `2048 * half2 = 8 KiB` Pair-LUT inside Apple GPU L1D cache.

use anyhow::{Context as _, Result};
use half::f16;

use crate::metal::device::{
    MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
};

const T16_PREFILL_MSL: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

constant float kT16PrefillInvRms = 0.0192275058f;

static inline float t16p_silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

static inline bfloat t16p_swiglu_bf16(float gv, float uv, float limit) {
    if (limit > 0.0f) {
        gv = min(gv, limit);
        uv = clamp(uv, -limit, limit);
    }
    return bfloat(t16p_silu_f32(gv) * uv);
}

template <uint K_TOTAL>
static inline void t16p_extract_pair(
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

// L1-resident 8 KiB Pair-LUT (`2048 * half2 = 8 KiB`, 8x-16x smaller than the 64/128 KiB
// Quad-LUT): bit-exact for BOTH K=2 and K=3 because adjacent states `(st0, st1)` depend only
// on the low 11 bits `(win & 0x7FFu)`, eliminating Apple GPU L1D cache thrashing on random weights!
template <uint K_TOTAL>
static inline void t16p_decode8_qlut(
    uint win0,
    uint win1,
    device const uchar* plut_u8,
    thread half4& v0,
    thread half4& v1
) {
    device const half2* plut = (device const half2*)plut_u8;
    v0 = half4(plut[win0 & 0x7FFu], plut[(win0 >> K_TOTAL) & 0x7FFu]);
    v1 = half4(plut[win1 & 0x7FFu], plut[(win1 >> K_TOTAL) & 0x7FFu]);
}

// ---------------------------------------------------------------------------
// 0. Vectorized Gather into CSR-Sorted Contiguous Activation Order
// ---------------------------------------------------------------------------
struct T16GatherSortedParams {
    uint total_slots;
    uint topk;
    uint hidden_dim;
};

kernel void dsv41_t16_gather_x_sorted_bf16(
    device const bfloat* x [[buffer(0)]],
    device const uint* sorted_tok_slot [[buffer(1)]],
    device bfloat* x_sorted [[buffer(2)]],
    constant T16GatherSortedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d4 = gid.x * 4u;
    uint s = gid.y;
    if (d4 >= p.hidden_dim || s >= p.total_slots) return;
    uint tok = sorted_tok_slot[s] / p.topk;
    *(device bfloat4*)(x_sorted + ulong(s) * ulong(p.hidden_dim) + ulong(d4)) =
        *(device const bfloat4*)(x + ulong(tok) * ulong(p.hidden_dim) + ulong(d4));
}

// ---------------------------------------------------------------------------
// 1. Gate + Up + Clamped SwiGLU Prefill (Zero-TG Scalar R=2, bc in [min, max))
//    Reads contiguous `x_sorted[pos + t]` and writes contiguous `eh_sorted[pos + t]`.
// ---------------------------------------------------------------------------
struct T16PrefillGuParams {
    uint num_tokens;
    uint topk;
    uint hidden_dim;
    uint inter_dim;
    uint group_shift;
    float swiglu_limit;
    uint min_bc;
    uint max_bc_excl;
    uint grid_z;
};

template <uint K_TOTAL, uint R, uint BC>
static inline void t16p_gu_run_bc(
    device const bfloat* x_sorted,
    device const uchar* gq0,
    device const half* gs0,
    device const uchar* uq0,
    device const half* us0,
    device const uchar* cb_u8,
    device bfloat* eh_sorted,
    uint pos,
    uint hidden_dim,
    uint inter_dim,
    uint out_n0,
    ulong rb,
    ulong rs,
    uint n_chunks,
    uint group_shift,
    float swiglu_limit,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    device const bfloat* xp[BC];
    float ag[R][BC];
    float au[R][BC];
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        xp[t] = x_sorted + ulong(pos + t) * ulong(hidden_dim) + lane * 8u;
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            ag[r][t] = 0.0f;
            au[r][t] = 0.0f;
        }
    }
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        uint s_idx = (c0 + lane * 8u) >> group_shift;
        ulong ch_off = ulong(ch) * kChBytes;
        half4 x0[BC], x1[BC];
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) {
            x0[t] = half4(*(device const bfloat4*)(xp[t] + c0));
            x1[t] = half4(*(device const bfloat4*)(xp[t] + c0 + 4u));
        }
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            uint row_ok = (out_n0 + r < inter_dim) ? r : 0u;
            uint w0, w1;
            half4 wg0, wg1, wu0, wu1;
            t16p_extract_pair<K_TOTAL>((device const uint*)(gq0 + ulong(row_ok) * rb + ch_off), lane, w0, w1);
            t16p_decode8_qlut<K_TOTAL>(w0, w1, cb_u8, wg0, wg1);
            float sgv = float(gs0[ulong(row_ok) * rs + s_idx]);
            t16p_extract_pair<K_TOTAL>((device const uint*)(uq0 + ulong(row_ok) * rb + ch_off), lane, w0, w1);
            t16p_decode8_qlut<K_TOTAL>(w0, w1, cb_u8, wu0, wu1);
            float suv = float(us0[ulong(row_ok) * rs + s_idx]);
            #pragma unroll
            for (uint t = 0u; t < BC; ++t) {
                ag[r][t] = fma(float(dot(wg0, x0[t]) + dot(wg1, x1[t])), sgv, ag[r][t]);
                au[r][t] = fma(float(dot(wu0, x0[t]) + dot(wu1, x1[t])), suv, au[r][t]);
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            float gv = simd_sum(ag[r][t]) * kT16PrefillInvRms;
            float uv = simd_sum(au[r][t]) * kT16PrefillInvRms;
            if (lane == 0u && (out_n0 + r) < inter_dim) {
                eh_sorted[ulong(pos + t) * ulong(inter_dim) + ulong(out_n0 + r)] =
                    t16p_swiglu_bf16(gv, uv, swiglu_limit);
            }
        }
    }
}

template <uint K_TOTAL>
kernel void dsv41_t16_gu_prefill_sc_r2_impl(
    device const bfloat* x_sorted [[buffer(0)]],
    device const uint* unique_expert_ids [[buffer(1)]],
    device const uint* csr_offsets [[buffer(2)]],
    device const uint* sorted_tok_slot [[buffer(3)]],
    device const uint* num_unique_out [[buffer(4)]],
    device const uchar* w_gate_q [[buffer(5)]],
    device const half* w_gate_s [[buffer(6)]],
    device const uchar* w_up_q [[buffer(7)]],
    device const half* w_up_s [[buffer(8)]],
    device const uchar* cb_u8 [[buffer(9)]],
    device bfloat* eh_sorted [[buffer(10)]],
    constant T16PrefillGuParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    (void)sorted_tok_slot;
    uint u = tgid.y;
    if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;
    uint start = csr_offsets[u];
    uint end = csr_offsets[u + 1u];
    uint total_bc = end - start;
    if (total_bc < p.min_bc || total_bc >= p.max_bc_excl) return;
    uint out_n0 = (tgid.x * 4u + sg) * 2u;
    if (out_n0 >= p.inter_dim) return;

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

    uint pos = start;
    while (pos + 4u <= end) {
        t16p_gu_run_bc<K_TOTAL, 2u, 4u>(
            x_sorted, gq0, gs0, uq0, us0, cb_u8, eh_sorted,
            pos, p.hidden_dim, p.inter_dim, out_n0, rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
        pos += 4u;
    }
    uint rem = end - pos;
    if (rem == 3u) {
        t16p_gu_run_bc<K_TOTAL, 2u, 3u>(
            x_sorted, gq0, gs0, uq0, us0, cb_u8, eh_sorted,
            pos, p.hidden_dim, p.inter_dim, out_n0, rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    } else if (rem == 2u) {
        t16p_gu_run_bc<K_TOTAL, 2u, 2u>(
            x_sorted, gq0, gs0, uq0, us0, cb_u8, eh_sorted,
            pos, p.hidden_dim, p.inter_dim, out_n0, rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    } else if (rem == 1u) {
        t16p_gu_run_bc<K_TOTAL, 2u, 1u>(
            x_sorted, gq0, gs0, uq0, us0, cb_u8, eh_sorted,
            pos, p.hidden_dim, p.inter_dim, out_n0, rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    }
}

template [[host_name("dsv41_t16_k2_gu_prefill_sc_r2")]]
kernel void dsv41_t16_gu_prefill_sc_r2_impl<2u>(
    device const bfloat*, device const uint*, device const uint*, device const uint*, device const uint*,
    device const uchar*, device const half*, device const uchar*, device const half*, device const uchar*,
    device bfloat*, constant T16PrefillGuParams&, uint2, uint, uint);
template [[host_name("dsv41_t16_k3_gu_prefill_sc_r2")]]
kernel void dsv41_t16_gu_prefill_sc_r2_impl<3u>(
    device const bfloat*, device const uint*, device const uint*, device const uint*, device const uint*,
    device const uchar*, device const half*, device const uchar*, device const half*, device const uchar*,
    device bfloat*, constant T16PrefillGuParams&, uint2, uint, uint);

// ---------------------------------------------------------------------------
// 2. Expert-Parallel 1x-Read W2 Prefill (Zero-TG Scalar R=4, bc in [min, max))
// ---------------------------------------------------------------------------
struct T16PrefillW2Params {
    uint num_tokens;
    uint topk;
    uint latent_dim;
    uint hidden_dim;
    uint group_shift;
    uint min_bc;
    uint max_bc_excl;
    uint grid_z;
};

template <uint K_TOTAL, uint R, uint BC>
static inline void t16p_w2_run_bc(
    device const bfloat* eh,
    device const float* tw_buf,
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
    uint tsv[BC];
    device const bfloat* hp[BC];
    float acc[R][BC];
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        tsv[t] = sorted_tok_slot[pos + t];
        hp[t] = eh + ulong(pos + t) * ulong(hidden_dim) + lane * 8u;
        #pragma unroll
        for (uint r = 0u; r < R; ++r) acc[r][t] = 0.0f;
    }
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        uint s_idx = (c0 + lane * 8u) >> group_shift;
        ulong ch_off = ulong(ch) * kChBytes;
        half4 x0[BC], x1[BC];
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) {
            x0[t] = half4(*(device const bfloat4*)(hp[t] + c0));
            x1[t] = half4(*(device const bfloat4*)(hp[t] + c0 + 4u));
        }
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            uint row_ok = (out_d0 + r < latent_dim) ? r : 0u;
            uint w0, w1;
            half4 wv0, wv1;
            t16p_extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(row_ok) * rb + ch_off), lane, w0, w1);
            t16p_decode8_qlut<K_TOTAL>(w0, w1, cb_u8, wv0, wv1);
            float sc = float(s0[ulong(row_ok) * rs + s_idx]);
            #pragma unroll
            for (uint t = 0u; t < BC; ++t) {
                acc[r][t] = fma(float(dot(wv0, x0[t]) + dot(wv1, x1[t])), sc, acc[r][t]);
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        float tw = tw_buf[tsv[t]] * kT16PrefillInvRms;
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            float v = simd_sum(acc[r][t]) * tw;
            if (lane == 0u && (out_d0 + r) < latent_dim) {
                slot_out[ulong(tsv[t]) * ulong(latent_dim) + ulong(out_d0 + r)] = bfloat(v);
            }
        }
    }
}

template <uint K_TOTAL>
kernel void dsv41_t16_w2_prefill_ep_r4_impl(
    device const bfloat* eh [[buffer(0)]],
    device const float* tw_buf [[buffer(1)]],
    device const uint* unique_expert_ids [[buffer(2)]],
    device const uint* csr_offsets [[buffer(3)]],
    device const uint* sorted_tok_slot [[buffer(4)]],
    device const uint* num_unique_out [[buffer(5)]],
    device const uchar* w2_q [[buffer(6)]],
    device const half* w2_s [[buffer(7)]],
    device const uchar* cb_u8 [[buffer(8)]],
    device bfloat* slot_out [[buffer(9)]],
    constant T16PrefillW2Params& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint u = tgid.y;
    if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;
    uint start = csr_offsets[u];
    uint end = csr_offsets[u + 1u];
    uint total_bc = end - start;
    if (total_bc < p.min_bc || total_bc >= p.max_bc_excl) return;
    uint out_d0 = (tgid.x * 4u + sg) * 4u;
    if (out_d0 >= p.latent_dim) return;

    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    uint expert_id = unique_expert_ids[u];
    uint n_chunks = p.hidden_dim >> 8u;
    ulong rb = ulong(n_chunks) * kChBytes;
    ulong rs = ulong(p.hidden_dim >> p.group_shift);
    ulong base_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d0);
    device const uchar* q0 = w2_q + base_row * rb;
    device const half* s0 = w2_s + base_row * rs;

    uint pos = start;
    while (pos + 4u <= end) {
        t16p_w2_run_bc<K_TOTAL, 4u, 4u>(
            eh, tw_buf, sorted_tok_slot, q0, s0, cb_u8, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rb, rs, n_chunks, p.group_shift, lane
        );
        pos += 4u;
    }
    uint rem = end - pos;
    if (rem == 3u) {
        t16p_w2_run_bc<K_TOTAL, 4u, 3u>(
            eh, tw_buf, sorted_tok_slot, q0, s0, cb_u8, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rb, rs, n_chunks, p.group_shift, lane
        );
    } else if (rem == 2u) {
        t16p_w2_run_bc<K_TOTAL, 4u, 2u>(
            eh, tw_buf, sorted_tok_slot, q0, s0, cb_u8, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rb, rs, n_chunks, p.group_shift, lane
        );
    } else if (rem == 1u) {
        t16p_w2_run_bc<K_TOTAL, 4u, 1u>(
            eh, tw_buf, sorted_tok_slot, q0, s0, cb_u8, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rb, rs, n_chunks, p.group_shift, lane
        );
    }
}

template [[host_name("dsv41_t16_k2_w2_prefill_ep_r4")]]
kernel void dsv41_t16_w2_prefill_ep_r4_impl<2u>(
    device const bfloat*, device const float*, device const uint*, device const uint*,
    device const uint*, device const uint*, device const uchar*, device const half*,
    device const uchar*, device bfloat*, constant T16PrefillW2Params&, uint2, uint, uint);
template [[host_name("dsv41_t16_k3_w2_prefill_ep_r4")]]
kernel void dsv41_t16_w2_prefill_ep_r4_impl<3u>(
    device const bfloat*, device const float*, device const uint*, device const uint*,
    device const uint*, device const uint*, device const uchar*, device const half*,
    device const uchar*, device bfloat*, constant T16PrefillW2Params&, uint2, uint, uint);

// ---------------------------------------------------------------------------
// 3. Vectorized Top-K Slot Combine: out[t, d] = sum_{k=0..topk-1} slot_out[(t*topk+k)*D + d]
// ---------------------------------------------------------------------------
struct T16SlotCombineParams {
    uint num_tokens;
    uint topk;
    uint latent_dim;
};

kernel void dsv41_t16_slot_combine_bf16(
    device const bfloat* slot_out [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant T16SlotCombineParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d4 = gid.x * 4u;
    uint t = gid.y;
    if (d4 >= p.latent_dim || t >= p.num_tokens) return;
    ulong d_u64 = ulong(p.latent_dim);
    ulong base = ulong(t * p.topk) * d_u64 + ulong(d4);
    if (d4 + 4u <= p.latent_dim) {
        float4 sum = float4(0.0f);
        for (uint k = 0u; k < p.topk; ++k) {
            sum += float4(*(device const bfloat4*)(slot_out + base + ulong(k) * d_u64));
        }
        *(device bfloat4*)(out + ulong(t) * d_u64 + ulong(d4)) = bfloat4(sum);
    } else {
        for (uint i = 0u; d4 + i < p.latent_dim; ++i) {
            float sum = 0.0f;
            for (uint k = 0u; k < p.topk; ++k) {
                sum += float(slot_out[base + ulong(k) * d_u64 + ulong(i)]);
            }
            out[ulong(t) * d_u64 + ulong(d4 + i)] = bfloat(sum);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Direct-Device-A Metal 4 Neural Accelerator Hot-Expert T16 Kernels
//    (BM=16, BN=32, BK=64, ZERO s_x TG memory, double-buffered s_w_all[2*32*64],
//    only 2 barriers/K-step for W13 and 1 barrier/K-step for W2!).
//    Runs concurrently with Bucket A on disjoint experts with bc >= min_bc (8).
// ---------------------------------------------------------------------------
#if __METAL_VERSION__ >= 400
template <uint K_TOTAL, uint BM>
kernel void dsv41_t16_gu_prefill_m4_impl(
    device const bfloat* x_sorted [[buffer(0)]],
    device const uint* unique_expert_ids [[buffer(1)]],
    device const uint* csr_offsets [[buffer(2)]],
    device const uint* sorted_tok_slot [[buffer(3)]],
    device const uint* num_unique_out [[buffer(4)]],
    device const uchar* w_gate_q [[buffer(5)]],
    device const half* w_gate_s [[buffer(6)]],
    device const uchar* w_up_q [[buffer(7)]],
    device const half* w_up_s [[buffer(8)]],
    device const uchar* cb_u8 [[buffer(9)]],
    device bfloat* eh_sorted [[buffer(10)]],
    constant T16PrefillGuParams& p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)sorted_tok_slot;
    uint u = tgid.y;
    if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;
    uint start = csr_offsets[u];
    uint end = csr_offsets[u + 1u];
    uint total_bc = end - start;
    if (total_bc < p.min_bc || total_bc >= p.max_bc_excl) return;
    uint pos0 = start + tgid.z * BM;
    if (pos0 >= end) return;
    uint n0 = tgid.x * 32u;
    if (n0 >= p.inter_dim) return;

    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    uint expert_id = unique_expert_ids[u];
    uint n_chunks = p.hidden_dim >> 8u;
    ulong rb = ulong(n_chunks) * kChBytes;
    ulong rs = ulong(p.hidden_dim >> p.group_shift);
    ulong erow_base = ulong(expert_id) * ulong(p.inter_dim);

    // Double-buffered 8 KiB TG memory (4 TGs/core): buf0=GATE, buf1=UP, ZERO s_x!
    threadgroup half s_w_all[2 * 32 * 64];
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 32, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tW0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_w_all, dextents<int, 2>(64, 32));
    auto tW1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_w_all + 32 * 64, dextents<int, 2>(64, 32));

    uint row_in_iter = tid >> 3u;
    uint col_lane = tid & 7u;
    uint pos_stride = BM * max(1u, p.grid_z);

    for (uint pos = pos0; pos < end; pos += pos_stride) {
        uint bc = min(BM, end - pos);
        auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            const_cast<device bfloat*>(x_sorted) + ulong(pos) * ulong(p.hidden_dim),
            dextents<int, 2>(int(p.hidden_dim), int(bc))
        );
        auto cg = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tW0), float>();
        auto cu = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tW1), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cg.get_capacity(); ++i) {
            if (cg.is_valid_element(i)) { cg[i] = 0.0f; cu[i] = 0.0f; }
        }

        for (uint k0 = 0u; k0 < p.hidden_dim; k0 += 64u) {
            uint ch = k0 >> 8u;
            uint t16_lane = ((k0 & 255u) >> 3u) + col_lane;
            uint s_idx = (k0 + col_lane * 8u) >> p.group_shift;
            ulong ch_off = ulong(ch) * kChBytes;
            auto tA = tA0.slice(int(k0), 0);

            // Decode GATE -> buf0
            #pragma unroll
            for (uint r0 = 0u; r0 < 32u; r0 += 16u) {
                uint r = r0 + row_in_iter;
                uint gn = n0 + r;
                threadgroup half4* dw = (threadgroup half4*)(&s_w_all[r * 64u + col_lane * 8u]);
                if (gn < p.inter_dim) {
                    ulong erow = erow_base + ulong(gn);
                    uint w0, w1;
                    half4 v0, v1;
                    t16p_extract_pair<K_TOTAL>((device const uint*)(w_gate_q + erow * rb + ch_off), t16_lane, w0, w1);
                    t16p_decode8_qlut<K_TOTAL>(w0, w1, cb_u8, v0, v1);
                    half sgv = w_gate_s[erow * rs + s_idx];
                    dw[0] = v0 * sgv;
                    dw[1] = v1 * sgv;
                } else {
                    dw[0] = half4(0.0h); dw[1] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW0, cg);

            // Decode UP -> buf1 (no barrier needed before writing buf1)
            #pragma unroll
            for (uint r0 = 0u; r0 < 32u; r0 += 16u) {
                uint r = r0 + row_in_iter;
                uint gn = n0 + r;
                threadgroup half4* dw = (threadgroup half4*)(&s_w_all[32u * 64u + r * 64u + col_lane * 8u]);
                if (gn < p.inter_dim) {
                    ulong erow = erow_base + ulong(gn);
                    uint w0, w1;
                    half4 v0, v1;
                    t16p_extract_pair<K_TOTAL>((device const uint*)(w_up_q + erow * rb + ch_off), t16_lane, w0, w1);
                    t16p_decode8_qlut<K_TOTAL>(w0, w1, cb_u8, v0, v1);
                    half suv = w_up_s[erow * rs + s_idx];
                    dw[0] = v0 * suv;
                    dw[1] = v1 * suv;
                } else {
                    dw[0] = half4(0.0h); dw[1] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW1, cu);
        }

        #pragma clang loop unroll(full)
        for (int i = 0; i < cg.get_capacity(); ++i) {
            if (cg.is_valid_element(i)) {
                auto idx = cg.get_multidimensional_index(i);
                uint lm = uint(idx[1]);
                uint gn = n0 + uint(idx[0]);
                if (lm < bc && gn < p.inter_dim) {
                    float gv = cg[i] * kT16PrefillInvRms;
                    float uv = cu[i] * kT16PrefillInvRms;
                    eh_sorted[ulong(pos + lm) * ulong(p.inter_dim) + ulong(gn)] =
                        t16p_swiglu_bf16(gv, uv, p.swiglu_limit);
                }
            }
        }
    }
}

template <uint K_TOTAL, uint BM>
kernel void dsv41_t16_w2_prefill_m4_impl(
    device const bfloat* eh_sorted [[buffer(0)]],
    device const float* tw_buf [[buffer(1)]],
    device const uint* unique_expert_ids [[buffer(2)]],
    device const uint* csr_offsets [[buffer(3)]],
    device const uint* sorted_tok_slot [[buffer(4)]],
    device const uint* num_unique_out [[buffer(5)]],
    device const uchar* w2_q [[buffer(6)]],
    device const half* w2_s [[buffer(7)]],
    device const uchar* cb_u8 [[buffer(8)]],
    device bfloat* slot_out [[buffer(9)]],
    constant T16PrefillW2Params& p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint u = tgid.y;
    if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;
    uint start = csr_offsets[u];
    uint end = csr_offsets[u + 1u];
    uint total_bc = end - start;
    if (total_bc < p.min_bc || total_bc >= p.max_bc_excl) return;
    uint pos0 = start + tgid.z * BM;
    if (pos0 >= end) return;
    uint d0 = tgid.x * 32u;
    if (d0 >= p.latent_dim) return;

    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    uint expert_id = unique_expert_ids[u];
    uint n_chunks = p.hidden_dim >> 8u;
    ulong rb = ulong(n_chunks) * kChBytes;
    ulong rs = ulong(p.hidden_dim >> p.group_shift);
    ulong base_row = ulong(expert_id) * ulong(p.latent_dim);

    // Double-buffered 8 KiB TG memory (4 TGs/core): ZERO s_x, ONLY 1 barrier/K-step!
    threadgroup half s_w_all[2 * 32 * 64];
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 32, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tW0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_w_all, dextents<int, 2>(64, 32));
    auto tW1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_w_all + 32 * 64, dextents<int, 2>(64, 32));

    uint row_in_iter = tid >> 3u;
    uint col_lane = tid & 7u;
    uint pos_stride = BM * max(1u, p.grid_z);
    uint buf = 0u;

    for (uint pos = pos0; pos < end; pos += pos_stride) {
        uint bc = min(BM, end - pos);
        auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            const_cast<device bfloat*>(eh_sorted) + ulong(pos) * ulong(p.hidden_dim),
            dextents<int, 2>(int(p.hidden_dim), int(bc))
        );
        auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tW0), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;

        for (uint k0 = 0u; k0 < p.hidden_dim; k0 += 64u) {
            threadgroup half* sw = s_w_all + buf * (32u * 64u);
            uint ch = k0 >> 8u;
            uint t16_lane = ((k0 & 255u) >> 3u) + col_lane;
            uint s_idx = (k0 + col_lane * 8u) >> p.group_shift;
            ulong ch_off = ulong(ch) * kChBytes;

            #pragma unroll
            for (uint r0 = 0u; r0 < 32u; r0 += 16u) {
                uint r = r0 + row_in_iter;
                uint gd = d0 + r;
                threadgroup half4* dw = (threadgroup half4*)(&sw[r * 64u + col_lane * 8u]);
                if (gd < p.latent_dim) {
                    ulong row = base_row + ulong(gd);
                    uint w0, w1;
                    half4 v0, v1;
                    t16p_extract_pair<K_TOTAL>((device const uint*)(w2_q + row * rb + ch_off), t16_lane, w0, w1);
                    t16p_decode8_qlut<K_TOTAL>(w0, w1, cb_u8, v0, v1);
                    half sc = w2_s[row * rs + s_idx];
                    dw[0] = v0 * sc;
                    dw[1] = v1 * sc;
                } else {
                    dw[0] = half4(0.0h); dw[1] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = tA0.slice(int(k0), 0);
            if (buf == 0u) op.run(tA, tW0, cc);
            else           op.run(tA, tW1, cc);
            buf ^= 1u;
        }

        #pragma clang loop unroll(full)
        for (int i = 0; i < cc.get_capacity(); ++i) {
            if (cc.is_valid_element(i)) {
                auto idx = cc.get_multidimensional_index(i);
                uint lm = uint(idx[1]);
                uint gd = d0 + uint(idx[0]);
                if (lm < bc && gd < p.latent_dim) {
                    uint ts = sorted_tok_slot[pos + lm];
                    float tw = tw_buf[ts] * kT16PrefillInvRms;
                    slot_out[ulong(ts) * ulong(p.latent_dim) + ulong(gd)] = bfloat(cc[i] * tw);
                }
            }
        }
    }
}

template [[host_name("dsv41_t16_k2_gu_prefill_m4")]]
kernel void dsv41_t16_gu_prefill_m4_impl<2u, 16u>(
    device const bfloat*, device const uint*, device const uint*, device const uint*, device const uint*,
    device const uchar*, device const half*, device const uchar*, device const half*, device const uchar*,
    device bfloat*, constant T16PrefillGuParams&, uint3, uint);
template [[host_name("dsv41_t16_k3_gu_prefill_m4")]]
kernel void dsv41_t16_gu_prefill_m4_impl<3u, 16u>(
    device const bfloat*, device const uint*, device const uint*, device const uint*, device const uint*,
    device const uchar*, device const half*, device const uchar*, device const half*, device const uchar*,
    device bfloat*, constant T16PrefillGuParams&, uint3, uint);
template [[host_name("dsv41_t16_k2_gu_prefill_m4_32")]]
kernel void dsv41_t16_gu_prefill_m4_impl<2u, 32u>(
    device const bfloat*, device const uint*, device const uint*, device const uint*, device const uint*,
    device const uchar*, device const half*, device const uchar*, device const half*, device const uchar*,
    device bfloat*, constant T16PrefillGuParams&, uint3, uint);
template [[host_name("dsv41_t16_k3_gu_prefill_m4_32")]]
kernel void dsv41_t16_gu_prefill_m4_impl<3u, 32u>(
    device const bfloat*, device const uint*, device const uint*, device const uint*, device const uint*,
    device const uchar*, device const half*, device const uchar*, device const half*, device const uchar*,
    device bfloat*, constant T16PrefillGuParams&, uint3, uint);

template [[host_name("dsv41_t16_k2_w2_prefill_m4")]]
kernel void dsv41_t16_w2_prefill_m4_impl<2u, 16u>(
    device const bfloat*, device const float*, device const uint*, device const uint*,
    device const uint*, device const uint*, device const uchar*, device const half*,
    device const uchar*, device bfloat*, constant T16PrefillW2Params&, uint3, uint);
template [[host_name("dsv41_t16_k3_w2_prefill_m4")]]
kernel void dsv41_t16_w2_prefill_m4_impl<3u, 16u>(
    device const bfloat*, device const float*, device const uint*, device const uint*,
    device const uint*, device const uint*, device const uchar*, device const half*,
    device const uchar*, device bfloat*, constant T16PrefillW2Params&, uint3, uint);
template [[host_name("dsv41_t16_k2_w2_prefill_m4_32")]]
kernel void dsv41_t16_w2_prefill_m4_impl<2u, 32u>(
    device const bfloat*, device const float*, device const uint*, device const uint*,
    device const uint*, device const uint*, device const uchar*, device const half*,
    device const uchar*, device bfloat*, constant T16PrefillW2Params&, uint3, uint);
template [[host_name("dsv41_t16_k3_w2_prefill_m4_32")]]
kernel void dsv41_t16_w2_prefill_m4_impl<3u, 32u>(
    device const bfloat*, device const float*, device const uint*, device const uint*,
    device const uint*, device const uint*, device const uchar*, device const half*,
    device const uchar*, device bfloat*, constant T16PrefillW2Params&, uint3, uint);

template [[host_name("dsv41_t16_k2_gu_prefill_m4_64")]]
kernel void dsv41_t16_gu_prefill_m4_impl<2u, 64u>(
    device const bfloat*, device const uint*, device const uint*, device const uint*,
    device const uint*, device const uchar*, device const half*, device const uchar*,
    device const half*, device const uchar*, device bfloat*, constant T16PrefillGuParams&,
    uint3, uint);
template [[host_name("dsv41_t16_k3_gu_prefill_m4_64")]]
kernel void dsv41_t16_gu_prefill_m4_impl<3u, 64u>(
    device const bfloat*, device const uint*, device const uint*, device const uint*,
    device const uint*, device const uchar*, device const half*, device const uchar*,
    device const half*, device const uchar*, device bfloat*, constant T16PrefillGuParams&,
    uint3, uint);
template [[host_name("dsv41_t16_k2_w2_prefill_m4_64")]]
kernel void dsv41_t16_w2_prefill_m4_impl<2u, 64u>(
    device const bfloat*, device const float*, device const uint*, device const uint*,
    device const uint*, device const uint*, device const uchar*, device const half*,
    device const uchar*, device bfloat*, constant T16PrefillW2Params&, uint3, uint);
template [[host_name("dsv41_t16_k3_w2_prefill_m4_64")]]
kernel void dsv41_t16_w2_prefill_m4_impl<3u, 64u>(
    device const bfloat*, device const float*, device const uint*, device const uint*,
    device const uint*, device const uint*, device const uchar*, device const half*,
    device const uchar*, device bfloat*, constant T16PrefillW2Params&, uint3, uint);
#endif
"#;

/// Hot-expert token-count threshold at which Direct-Device-A Metal 4 (`8 KiB` Pair-LUT) beats
/// scalar `T16` (`bc = 1..4` stays single-pass `1.0x`-read zero-TG scalar; `bc >= 5` uses M4).
const T16_M4_MIN_BC: u32 = 5;

#[inline]
fn t16_state_to_f16_bits(st: u32) -> u16 {
    let p = st.wrapping_mul(0x9597) & 0xffff;
    let u8_v = ((p & 0xff) + (p >> 8) + 1) >> 1;
    let i8_v = (u8_v as u8 ^ 0x80).cast_signed();
    f16::from_f32(f32::from(i8_v)).to_bits()
}

/// Builds the L1-resident `8 KiB` Pair-LUT (`2048 * [f16; 2]`) shared by both `K=2` and `K=3`.
fn build_t16_pair_lut_8k(dev: &MetalDevice) -> Result<MetalBuffer> {
    let mut bytes = Vec::with_capacity(2048 * 4);
    for i in 0..2048u32 {
        let st0 = i & 0x3ff;
        let st1 = (i >> 1) & 0x3ff;
        bytes.extend_from_slice(&t16_state_to_f16_bits(st0).to_le_bytes());
        bytes.extend_from_slice(&t16_state_to_f16_bits(st1).to_le_bytes());
    }
    dev.buffer_from_bytes(&bytes)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct T16GatherSortedParams {
    total_slots: u32,
    topk: u32,
    hidden_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct T16PrefillGuParams {
    num_tokens: u32,
    topk: u32,
    hidden_dim: u32,
    inter_dim: u32,
    group_shift: u32,
    swiglu_limit: f32,
    min_bc: u32,
    max_bc_excl: u32,
    grid_z: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct T16PrefillW2Params {
    num_tokens: u32,
    topk: u32,
    latent_dim: u32,
    hidden_dim: u32,
    group_shift: u32,
    min_bc: u32,
    max_bc_excl: u32,
    grid_z: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct T16SlotCombineParams {
    num_tokens: u32,
    topk: u32,
    latent_dim: u32,
}

pub(super) struct Dsv41MetalT16Prefill {
    _lib: MetalLibrary,
    pair_lut_8k: MetalBuffer,
    gather_x_sorted_bf16: MetalPipeline,
    gu_sc_r2: [MetalPipeline; 2],         // K=2, K=3 (bc = 1..4)
    w2_ep_r4: [MetalPipeline; 2],         // K=2, K=3 (bc = 1..4)
    gu_m4: [Option<MetalPipeline>; 2],    // K=2, K=3 (BM=16, bc = 5..16)
    gu_m4_32: [Option<MetalPipeline>; 2], // K=2, K=3 (BM=32, bc = 17..32)
    gu_m4_64: [Option<MetalPipeline>; 2], // K=2, K=3 (BM=64, bc >= 33)
    w2_m4: [Option<MetalPipeline>; 2],    // K=2, K=3 (BM=16, bc = 5..16)
    w2_m4_32: [Option<MetalPipeline>; 2], // K=2, K=3 (BM=32, bc = 17..32)
    w2_m4_64: [Option<MetalPipeline>; 2], // K=2, K=3 (BM=64, bc >= 33)
    slot_combine_bf16: MetalPipeline,
}

impl Dsv41MetalT16Prefill {
    pub(super) fn compile(dev: &MetalDevice) -> Result<Self> {
        let lib = dev
            .compile_source(T16_PREFILL_MSL)
            .context("compiling DeepSeek-V4.1 T16 prefill Metal kernels")?;
        let is_m4 = lib.is_metal4();
        let pair_lut_8k = build_t16_pair_lut_8k(dev)?;
        let gather_x_sorted_bf16 = dev.create_pipeline(&lib, "dsv41_t16_gather_x_sorted_bf16")?;
        let gu_sc_r2 = [
            dev.create_pipeline(&lib, "dsv41_t16_k2_gu_prefill_sc_r2")?,
            dev.create_pipeline(&lib, "dsv41_t16_k3_gu_prefill_sc_r2")?,
        ];
        let w2_ep_r4 = [
            dev.create_pipeline(&lib, "dsv41_t16_k2_w2_prefill_ep_r4")?,
            dev.create_pipeline(&lib, "dsv41_t16_k3_w2_prefill_ep_r4")?,
        ];
        let (gu_m4, gu_m4_32, gu_m4_64, w2_m4, w2_m4_32, w2_m4_64) = if is_m4 {
            (
                [
                    Some(dev.create_pipeline(&lib, "dsv41_t16_k2_gu_prefill_m4")?),
                    Some(dev.create_pipeline(&lib, "dsv41_t16_k3_gu_prefill_m4")?),
                ],
                [
                    Some(dev.create_pipeline(&lib, "dsv41_t16_k2_gu_prefill_m4_32")?),
                    Some(dev.create_pipeline(&lib, "dsv41_t16_k3_gu_prefill_m4_32")?),
                ],
                [
                    Some(dev.create_pipeline(&lib, "dsv41_t16_k2_gu_prefill_m4_64")?),
                    Some(dev.create_pipeline(&lib, "dsv41_t16_k3_gu_prefill_m4_64")?),
                ],
                [
                    Some(dev.create_pipeline(&lib, "dsv41_t16_k2_w2_prefill_m4")?),
                    Some(dev.create_pipeline(&lib, "dsv41_t16_k3_w2_prefill_m4")?),
                ],
                [
                    Some(dev.create_pipeline(&lib, "dsv41_t16_k2_w2_prefill_m4_32")?),
                    Some(dev.create_pipeline(&lib, "dsv41_t16_k3_w2_prefill_m4_32")?),
                ],
                [
                    Some(dev.create_pipeline(&lib, "dsv41_t16_k2_w2_prefill_m4_64")?),
                    Some(dev.create_pipeline(&lib, "dsv41_t16_k3_w2_prefill_m4_64")?),
                ],
            )
        } else {
            (
                [None, None],
                [None, None],
                [None, None],
                [None, None],
                [None, None],
                [None, None],
            )
        };
        let slot_combine_bf16 = dev.create_pipeline(&lib, "dsv41_t16_slot_combine_bf16")?;
        Ok(Self {
            pair_lut_8k,
            gather_x_sorted_bf16,
            gu_sc_r2,
            w2_ep_r4,
            gu_m4,
            gu_m4_32,
            gu_m4_64,
            w2_m4,
            w2_m4_32,
            w2_m4_64,
            slot_combine_bf16,
            _lib: lib,
        })
    }

    #[expect(clippy::too_many_arguments, reason = "T16 gather_x_sorted ABI")]
    pub(super) fn gather_x_sorted(
        &self,
        cmd: &mut MetalCmdEncoder,
        x_rot: (&MetalBuffer, u64),
        sorted_tok_slot: (&MetalBuffer, u64),
        x_sorted: (&MetalBuffer, u64),
        num_tokens: usize,
        topk: usize,
        hidden_dim: usize,
    ) {
        let total_slots = (num_tokens * topk) as u32;
        let n_vec4 = (hidden_dim as u32).div_ceil(4);
        cmd.dispatch(
            &self.gather_x_sorted_bf16,
            (n_vec4.div_ceil(128), total_slots, 1),
            (128, 1, 1),
            &[x_rot, sorted_tok_slot, x_sorted],
            Some(&T16GatherSortedParams {
                total_slots,
                topk: topk as u32,
                hidden_dim: hidden_dim as u32,
            }),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "T16 prefill 4-bucket Gate+Up ABI"
    )]
    pub(super) fn gate_up_swiglu(
        &self,
        cmd: &mut MetalCmdEncoder,
        k_bits: u32,
        x_rot: (&MetalBuffer, u64),
        unique_expert_ids: (&MetalBuffer, u64),
        csr_offsets: (&MetalBuffer, u64),
        sorted_tok_slot: (&MetalBuffer, u64),
        num_unique_out: (&MetalBuffer, u64),
        w_gate_q: (&MetalBuffer, u64),
        w_gate_s: (&MetalBuffer, u64),
        w_up_q: (&MetalBuffer, u64),
        w_up_s: (&MetalBuffer, u64),
        lut: (&MetalBuffer, u64),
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
        let use_m4 = self.gu_m4[k_idx].is_some() && num_tokens >= T16_M4_MIN_BC as usize;
        let _ = lut;
        let bufs = [
            x_rot,
            unique_expert_ids,
            csr_offsets,
            sorted_tok_slot,
            num_unique_out,
            w_gate_q,
            w_gate_s,
            w_up_q,
            w_up_s,
            (&self.pair_lut_8k, 0),
            expert_hidden,
        ];
        // Bucket A: zero-TG scalar R=2 (8 rows/TG) for cold/medium experts (bc < 8, or all if !M4).
        cmd.dispatch(
            &self.gu_sc_r2[k_idx],
            ((inter_dim as u32).div_ceil(8), max_unique, 1),
            (128, 1, 1),
            &bufs,
            Some(&T16PrefillGuParams {
                num_tokens: num_tokens as u32,
                topk: topk as u32,
                hidden_dim: hidden_dim as u32,
                inter_dim: inter_dim as u32,
                group_shift,
                swiglu_limit,
                min_bc: 1,
                max_bc_excl: if use_m4 { T16_M4_MIN_BC } else { u32::MAX },
                grid_z: 1,
            }),
        );
        // Bucket B: Direct-Device-A Metal 4 (BM=16, BN=32, BK=64, gz=1) for bc in [5, 17).
        // Bucket C: Direct-Device-A Metal 4 (BM=32, BN=32, BK=64, gz=1) for bc in [17, 33).
        // Bucket D: Direct-Device-A Metal 4 (BM=64, BN=32, BK=64) for super-hot experts bc >= 33
        // (1.55x faster than BM=32 on M=64 by halving T16 LUT weight decodes again!).
        let use_m4_32 = use_m4 && self.gu_m4_32[k_idx].is_some() && num_tokens >= 17;
        let use_m4_64 = use_m4_32 && self.gu_m4_64[k_idx].is_some() && num_tokens >= 33;
        if use_m4 && let Some(ref pso) = self.gu_m4[k_idx] {
            let gz = if use_m4_32 {
                1
            } else {
                ((num_tokens as u32).div_ceil(16)).clamp(1, 8)
            };
            cmd.dispatch(
                pso,
                ((inter_dim as u32).div_ceil(32), max_unique, gz),
                (128, 1, 1),
                &bufs,
                Some(&T16PrefillGuParams {
                    num_tokens: num_tokens as u32,
                    topk: topk as u32,
                    hidden_dim: hidden_dim as u32,
                    inter_dim: inter_dim as u32,
                    group_shift,
                    swiglu_limit,
                    min_bc: T16_M4_MIN_BC,
                    max_bc_excl: if use_m4_32 { 17 } else { u32::MAX },
                    grid_z: gz,
                }),
            );
        }
        if use_m4_32 && let Some(ref pso) = self.gu_m4_32[k_idx] {
            let gz = if use_m4_64 {
                1
            } else {
                ((num_tokens as u32).div_ceil(32)).clamp(1, 4)
            };
            cmd.dispatch(
                pso,
                ((inter_dim as u32).div_ceil(32), max_unique, gz),
                (128, 1, 1),
                &bufs,
                Some(&T16PrefillGuParams {
                    num_tokens: num_tokens as u32,
                    topk: topk as u32,
                    hidden_dim: hidden_dim as u32,
                    inter_dim: inter_dim as u32,
                    group_shift,
                    swiglu_limit,
                    min_bc: 17,
                    max_bc_excl: if use_m4_64 { 33 } else { u32::MAX },
                    grid_z: gz,
                }),
            );
        }
        if use_m4_64 && let Some(ref pso) = self.gu_m4_64[k_idx] {
            let gz = ((num_tokens as u32).div_ceil(64)).clamp(1, 4);
            cmd.dispatch(
                pso,
                ((inter_dim as u32).div_ceil(32), max_unique, gz),
                (128, 1, 1),
                &bufs,
                Some(&T16PrefillGuParams {
                    num_tokens: num_tokens as u32,
                    topk: topk as u32,
                    hidden_dim: hidden_dim as u32,
                    inter_dim: inter_dim as u32,
                    group_shift,
                    swiglu_limit,
                    min_bc: 33,
                    max_bc_excl: u32::MAX,
                    grid_z: gz,
                }),
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "T16 prefill 4-bucket 1x-read W2 ABI"
    )]
    pub(super) fn w2_combine(
        &self,
        cmd: &mut MetalCmdEncoder,
        k_bits: u32,
        eh_rot: (&MetalBuffer, u64),
        topk_weights: (&MetalBuffer, u64),
        unique_expert_ids: (&MetalBuffer, u64),
        csr_offsets: (&MetalBuffer, u64),
        sorted_tok_slot: (&MetalBuffer, u64),
        num_unique_out: (&MetalBuffer, u64),
        w2_q: (&MetalBuffer, u64),
        w2_s: (&MetalBuffer, u64),
        lut: (&MetalBuffer, u64),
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
        let use_m4 = self.w2_m4[k_idx].is_some() && num_tokens >= T16_M4_MIN_BC as usize;
        let _ = lut;
        let bufs = [
            eh_rot,
            topk_weights,
            unique_expert_ids,
            csr_offsets,
            sorted_tok_slot,
            num_unique_out,
            w2_q,
            w2_s,
            (&self.pair_lut_8k, 0),
            slot_out,
        ];
        // Bucket A: 1x-read expert-parallel zero-TG scalar R=4 (16 rows/TG) for bc < 8.
        cmd.dispatch(
            &self.w2_ep_r4[k_idx],
            ((latent_dim as u32).div_ceil(16), max_unique, 1),
            (128, 1, 1),
            &bufs,
            Some(&T16PrefillW2Params {
                num_tokens: num_tokens as u32,
                topk: topk as u32,
                latent_dim: latent_dim as u32,
                hidden_dim: hidden_dim as u32,
                group_shift,
                min_bc: 1,
                max_bc_excl: if use_m4 { T16_M4_MIN_BC } else { u32::MAX },
                grid_z: 1,
            }),
        );
        // Bucket B: Direct-Device-A Metal 4 (BM=16, gz=1) for bc in [5, 17).
        // Bucket C: Direct-Device-A Metal 4 (BM=32, gz=1) for bc in [17, 33).
        // Bucket D: Direct-Device-A Metal 4 (BM=64) for super-hot experts bc >= 33.
        let use_m4_32 = use_m4 && self.w2_m4_32[k_idx].is_some() && num_tokens >= 17;
        let use_m4_64 = use_m4_32 && self.w2_m4_64[k_idx].is_some() && num_tokens >= 33;
        if use_m4 && let Some(ref pso) = self.w2_m4[k_idx] {
            let gz = if use_m4_32 {
                1
            } else {
                ((num_tokens as u32).div_ceil(16)).clamp(1, 8)
            };
            cmd.dispatch(
                pso,
                ((latent_dim as u32).div_ceil(32), max_unique, gz),
                (128, 1, 1),
                &bufs,
                Some(&T16PrefillW2Params {
                    num_tokens: num_tokens as u32,
                    topk: topk as u32,
                    latent_dim: latent_dim as u32,
                    hidden_dim: hidden_dim as u32,
                    group_shift,
                    min_bc: T16_M4_MIN_BC,
                    max_bc_excl: if use_m4_32 { 17 } else { u32::MAX },
                    grid_z: gz,
                }),
            );
        }
        if use_m4_32 && let Some(ref pso) = self.w2_m4_32[k_idx] {
            let gz = if use_m4_64 {
                1
            } else {
                ((num_tokens as u32).div_ceil(32)).clamp(1, 4)
            };
            cmd.dispatch(
                pso,
                ((latent_dim as u32).div_ceil(32), max_unique, gz),
                (128, 1, 1),
                &bufs,
                Some(&T16PrefillW2Params {
                    num_tokens: num_tokens as u32,
                    topk: topk as u32,
                    latent_dim: latent_dim as u32,
                    hidden_dim: hidden_dim as u32,
                    group_shift,
                    min_bc: 17,
                    max_bc_excl: if use_m4_64 { 33 } else { u32::MAX },
                    grid_z: gz,
                }),
            );
        }
        if use_m4_64 && let Some(ref pso) = self.w2_m4_64[k_idx] {
            let gz = ((num_tokens as u32).div_ceil(64)).clamp(1, 4);
            cmd.dispatch(
                pso,
                ((latent_dim as u32).div_ceil(32), max_unique, gz),
                (128, 1, 1),
                &bufs,
                Some(&T16PrefillW2Params {
                    num_tokens: num_tokens as u32,
                    topk: topk as u32,
                    latent_dim: latent_dim as u32,
                    hidden_dim: hidden_dim as u32,
                    group_shift,
                    min_bc: 33,
                    max_bc_excl: u32::MAX,
                    grid_z: gz,
                }),
            );
        }
        cmd.memory_barrier();
        self.slot_combine(cmd, slot_out, out, num_tokens, topk, latent_dim);
    }

    /// Vectorized `bfloat4` reduction of `topk` per-slot `W2` outputs `[T * topk, D]` -> `[T, D]`.
    pub(super) fn slot_combine(
        &self,
        cmd: &mut MetalCmdEncoder,
        slot_out: (&MetalBuffer, u64),
        out: (&MetalBuffer, u64),
        num_tokens: usize,
        topk: usize,
        latent_dim: usize,
    ) {
        let n_vec4 = (latent_dim as u32).div_ceil(4);
        cmd.dispatch(
            &self.slot_combine_bf16,
            (n_vec4.div_ceil(128), num_tokens as u32, 1),
            (128, 1, 1),
            &[slot_out, out],
            Some(&T16SlotCombineParams {
                num_tokens: num_tokens as u32,
                topk: topk as u32,
                latent_dim: latent_dim as u32,
            }),
        );
    }
}
