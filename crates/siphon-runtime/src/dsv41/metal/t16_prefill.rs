//! High-throughput Apple Silicon Metal prefill kernels for `T16` (`K=2, 3`, `S=10`, Quad-LUT)
//! routed MoE layers (`seq_len >= 16`, `pre_rotated != 0`).
//!
//! Eliminates two major prefill bottlenecks on Apple M5 Max:
//! 1. **1x-read expert-parallel `W2`** (`grid.y = max_unique`, zero atomics): writes weighted
//!    per-slot outputs `[T * topk, D]` and reduces `topk` slots in a tiny vectorized `bfloat4`
//!    combine pass (`~35 us/layer`), removing the `8x-32x` redundant expert weight reads of the
//!    `grid.y = ceil(T/8)` decode-oriented `W2` kernel at `T = 64..512`.
//! 2. **Two-bucket concurrent dispatch (`bc < 8` zero-TG scalar `R=2/4` + `bc >= 8` Metal 4
//!    Neural Accelerator `16x32x64`)**: keeps cold/medium experts (`bc = 1..7`) at maximum
//!    occupancy (`0 B` TG memory, zero barriers) while accelerating hot Zipfian experts
//!    (`bc = 8..48`) by `2.2x-3x` on M5 Max Neural Accelerators without tail stragglers.

use anyhow::{Context as _, Result};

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

template <uint K_TOTAL>
static inline void t16p_decode8_qlut(
    uint win0,
    uint win1,
    device const uchar* cb_u8,
    thread half4& v0,
    thread half4& v1
) {
    constexpr uint kLo = K_TOTAL / 2u;
    constexpr uint kMask = (1u << (10u + K_TOTAL + kLo)) - 1u;
    device const half4* qlut = (device const half4*)(cb_u8 + 16ul);
    v0 = qlut[win0 & kMask];
    v1 = qlut[win1 & kMask];
}

// ---------------------------------------------------------------------------
// 1. Gate + Up + Clamped SwiGLU Prefill (Zero-TG Scalar R=2, bc in [min, max))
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
    device const bfloat* x,
    device const uint* sorted_tok_slot,
    device const uchar* gq0,
    device const half* gs0,
    device const uchar* uq0,
    device const half* us0,
    device const uchar* cb_u8,
    device bfloat* expert_hidden,
    uint pos,
    uint topk,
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
    uint tsv[BC];
    device const bfloat* xp[BC];
    float ag[R][BC];
    float au[R][BC];
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        tsv[t] = sorted_tok_slot[pos + t];
        xp[t] = x + ulong(tsv[t] / topk) * ulong(hidden_dim) + lane * 8u;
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
                expert_hidden[ulong(tsv[t]) * ulong(inter_dim) + ulong(out_n0 + r)] =
                    t16p_swiglu_bf16(gv, uv, swiglu_limit);
            }
        }
    }
}

template <uint K_TOTAL>
kernel void dsv41_t16_gu_prefill_sc_r2_impl(
    device const bfloat* x [[buffer(0)]],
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
    constant T16PrefillGuParams& p [[buffer(11)]],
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
            x, sorted_tok_slot, gq0, gs0, uq0, us0, cb_u8, expert_hidden,
            pos, p.topk, p.hidden_dim, p.inter_dim, out_n0, rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
        pos += 4u;
    }
    uint rem = end - pos;
    if (rem == 3u) {
        t16p_gu_run_bc<K_TOTAL, 2u, 3u>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, cb_u8, expert_hidden,
            pos, p.topk, p.hidden_dim, p.inter_dim, out_n0, rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    } else if (rem == 2u) {
        t16p_gu_run_bc<K_TOTAL, 2u, 2u>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, cb_u8, expert_hidden,
            pos, p.topk, p.hidden_dim, p.inter_dim, out_n0, rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    } else if (rem == 1u) {
        t16p_gu_run_bc<K_TOTAL, 2u, 1u>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, cb_u8, expert_hidden,
            pos, p.topk, p.hidden_dim, p.inter_dim, out_n0, rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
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
        hp[t] = eh + ulong(tsv[t]) * ulong(hidden_dim) + lane * 8u;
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
// 4. Metal 4 Neural Accelerator Hot-Expert T16 Kernels (BM=16, BN=32, BK=64)
//    Runs concurrently with Bucket A on disjoint experts with bc >= min_bc (8).
// ---------------------------------------------------------------------------
#if __METAL_VERSION__ >= 400
template <uint K_TOTAL>
kernel void dsv41_t16_gu_prefill_m4_impl(
    device const bfloat* x [[buffer(0)]],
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
    constant T16PrefillGuParams& p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint u = tgid.y;
    if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;
    uint start = csr_offsets[u];
    uint end = csr_offsets[u + 1u];
    uint total_bc = end - start;
    if (total_bc < p.min_bc || total_bc >= p.max_bc_excl) return;
    uint pos0 = start + tgid.z * 16u;
    if (pos0 >= end) return;
    uint n0 = tgid.x * 32u;
    if (n0 >= p.inter_dim) return;

    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    uint expert_id = unique_expert_ids[u];
    uint n_chunks = p.hidden_dim >> 8u;
    ulong rb = ulong(n_chunks) * kChBytes;
    ulong rs = ulong(p.hidden_dim >> p.group_shift);
    ulong erow_base = ulong(expert_id) * ulong(p.inter_dim);

    // 6 KiB TG memory (5 TGs/core): s_x[16*64] + reused s_w[32*64]
    threadgroup half s_x[16 * 64];
    threadgroup half s_w[32 * 64];
    threadgroup uint s_ts[16];
    threadgroup uint s_tok[16];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tX = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_x, dextents<int, 2>(64, 16));
    auto tW = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_w, dextents<int, 2>(64, 32));

    uint row_in_iter = tid >> 3u;
    uint col_lane = tid & 7u;
    uint pos_stride = 16u * max(1u, p.grid_z);

    for (uint pos = pos0; pos < end; pos += pos_stride) {
        uint bc = min(16u, end - pos);
        if (tid < bc) {
            uint ts = sorted_tok_slot[pos + tid];
            s_ts[tid] = ts;
            s_tok[tid] = ts / p.topk;
        }
        auto cg = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
        auto cu = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cg.get_capacity(); ++i) {
            if (cg.is_valid_element(i)) { cg[i] = 0.0f; cu[i] = 0.0f; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < p.hidden_dim; k0 += 64u) {
            uint ch = k0 >> 8u;
            uint t16_lane = ((k0 & 255u) >> 3u) + col_lane;
            uint s_idx = (k0 + col_lane * 8u) >> p.group_shift;
            ulong ch_off = ulong(ch) * kChBytes;

            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint v = pass * 128u + tid;
                uint m = v >> 4u;
                uint c4 = (v & 15u) * 4u;
                threadgroup half4* dx = (threadgroup half4*)(&s_x[m * 64u + c4]);
                *dx = (m < bc)
                    ? half4(*(device const bfloat4*)(x + ulong(s_tok[m]) * ulong(p.hidden_dim) + ulong(k0 + c4)))
                    : half4(0.0h);
            }

            // Decode GATE -> s_w
            #pragma unroll
            for (uint r0 = 0u; r0 < 32u; r0 += 16u) {
                uint r = r0 + row_in_iter;
                uint gn = n0 + r;
                threadgroup half4* dw = (threadgroup half4*)(&s_w[r * 64u + col_lane * 8u]);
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
            op.run(tX, tW, cg);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Decode UP -> reuse s_w
            #pragma unroll
            for (uint r0 = 0u; r0 < 32u; r0 += 16u) {
                uint r = r0 + row_in_iter;
                uint gn = n0 + r;
                threadgroup half4* dw = (threadgroup half4*)(&s_w[r * 64u + col_lane * 8u]);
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
            op.run(tX, tW, cu);
            threadgroup_barrier(mem_flags::mem_threadgroup);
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
                    expert_hidden[ulong(s_ts[lm]) * ulong(p.inter_dim) + ulong(gn)] =
                        t16p_swiglu_bf16(gv, uv, p.swiglu_limit);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint K_TOTAL>
kernel void dsv41_t16_w2_prefill_m4_impl(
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
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint u = tgid.y;
    if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;
    uint start = csr_offsets[u];
    uint end = csr_offsets[u + 1u];
    uint total_bc = end - start;
    if (total_bc < p.min_bc || total_bc >= p.max_bc_excl) return;
    uint pos0 = start + tgid.z * 16u;
    if (pos0 >= end) return;
    uint d0 = tgid.x * 32u;
    if (d0 >= p.latent_dim) return;

    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    uint expert_id = unique_expert_ids[u];
    uint n_chunks = p.hidden_dim >> 8u;
    ulong rb = ulong(n_chunks) * kChBytes;
    ulong rs = ulong(p.hidden_dim >> p.group_shift);
    ulong base_row = ulong(expert_id) * ulong(p.latent_dim);

    // 6 KiB TG memory (5 TGs/core): s_x[16*64] + s_w[32*64]
    threadgroup half s_x[16 * 64];
    threadgroup half s_w[32 * 64];
    threadgroup uint s_ts[16];
    threadgroup float s_tw[16];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tX = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_x, dextents<int, 2>(64, 16));
    auto tW = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_w, dextents<int, 2>(64, 32));

    uint row_in_iter = tid >> 3u;
    uint col_lane = tid & 7u;
    uint pos_stride = 16u * max(1u, p.grid_z);

    for (uint pos = pos0; pos < end; pos += pos_stride) {
        uint bc = min(16u, end - pos);
        if (tid < bc) {
            uint ts = sorted_tok_slot[pos + tid];
            s_ts[tid] = ts;
            s_tw[tid] = tw_buf[ts] * kT16PrefillInvRms;
        }
        auto cc = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < p.hidden_dim; k0 += 64u) {
            uint ch = k0 >> 8u;
            uint t16_lane = ((k0 & 255u) >> 3u) + col_lane;
            uint s_idx = (k0 + col_lane * 8u) >> p.group_shift;
            ulong ch_off = ulong(ch) * kChBytes;

            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint v = pass * 128u + tid;
                uint m = v >> 4u;
                uint c4 = (v & 15u) * 4u;
                threadgroup half4* dx = (threadgroup half4*)(&s_x[m * 64u + c4]);
                *dx = (m < bc)
                    ? half4(*(device const bfloat4*)(eh + ulong(s_ts[m]) * ulong(p.hidden_dim) + ulong(k0 + c4)))
                    : half4(0.0h);
            }
            #pragma unroll
            for (uint r0 = 0u; r0 < 32u; r0 += 16u) {
                uint r = r0 + row_in_iter;
                uint gd = d0 + r;
                threadgroup half4* dw = (threadgroup half4*)(&s_w[r * 64u + col_lane * 8u]);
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
            op.run(tX, tW, cc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (int i = 0; i < cc.get_capacity(); ++i) {
            if (cc.is_valid_element(i)) {
                auto idx = cc.get_multidimensional_index(i);
                uint lm = uint(idx[1]);
                uint gd = d0 + uint(idx[0]);
                if (lm < bc && gd < p.latent_dim) {
                    slot_out[ulong(s_ts[lm]) * ulong(p.latent_dim) + ulong(gd)] = bfloat(cc[i] * s_tw[lm]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("dsv41_t16_k2_gu_prefill_m4")]]
kernel void dsv41_t16_gu_prefill_m4_impl<2u>(
    device const bfloat*, device const uint*, device const uint*, device const uint*, device const uint*,
    device const uchar*, device const half*, device const uchar*, device const half*, device const uchar*,
    device bfloat*, constant T16PrefillGuParams&, uint3, uint);
template [[host_name("dsv41_t16_k3_gu_prefill_m4")]]
kernel void dsv41_t16_gu_prefill_m4_impl<3u>(
    device const bfloat*, device const uint*, device const uint*, device const uint*, device const uint*,
    device const uchar*, device const half*, device const uchar*, device const half*, device const uchar*,
    device bfloat*, constant T16PrefillGuParams&, uint3, uint);

template [[host_name("dsv41_t16_k2_w2_prefill_m4")]]
kernel void dsv41_t16_w2_prefill_m4_impl<2u>(
    device const bfloat*, device const float*, device const uint*, device const uint*,
    device const uint*, device const uint*, device const uchar*, device const half*,
    device const uchar*, device bfloat*, constant T16PrefillW2Params&, uint3, uint);
template [[host_name("dsv41_t16_k3_w2_prefill_m4")]]
kernel void dsv41_t16_w2_prefill_m4_impl<3u>(
    device const bfloat*, device const float*, device const uint*, device const uint*,
    device const uint*, device const uint*, device const uchar*, device const half*,
    device const uchar*, device bfloat*, constant T16PrefillW2Params&, uint3, uint);
#endif
"#;

/// Hot-expert token-count threshold at which Metal 4 Neural Accelerators beat scalar `T16`
/// (measured breakeven on Apple M5 Max: `bc = 8` -> `2.67 ms` vs `3.07 ms`, `bc = 16` -> `2.18x`).
const T16_M4_MIN_BC: u32 = 8;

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
    gu_sc_r2: [MetalPipeline; 2],      // K=2, K=3
    w2_ep_r4: [MetalPipeline; 2],      // K=2, K=3
    gu_m4: [Option<MetalPipeline>; 2], // K=2, K=3 (Metal 4 only)
    w2_m4: [Option<MetalPipeline>; 2], // K=2, K=3 (Metal 4 only)
    slot_combine_bf16: MetalPipeline,
}

impl Dsv41MetalT16Prefill {
    pub(super) fn compile(dev: &MetalDevice) -> Result<Self> {
        let lib = dev
            .compile_source(T16_PREFILL_MSL)
            .context("compiling DeepSeek-V4.1 T16 prefill Metal kernels")?;
        let is_m4 = lib.is_metal4();
        let gu_sc_r2 = [
            dev.create_pipeline(&lib, "dsv41_t16_k2_gu_prefill_sc_r2")?,
            dev.create_pipeline(&lib, "dsv41_t16_k3_gu_prefill_sc_r2")?,
        ];
        let w2_ep_r4 = [
            dev.create_pipeline(&lib, "dsv41_t16_k2_w2_prefill_ep_r4")?,
            dev.create_pipeline(&lib, "dsv41_t16_k3_w2_prefill_ep_r4")?,
        ];
        let gu_m4 = if is_m4 {
            [
                Some(dev.create_pipeline(&lib, "dsv41_t16_k2_gu_prefill_m4")?),
                Some(dev.create_pipeline(&lib, "dsv41_t16_k3_gu_prefill_m4")?),
            ]
        } else {
            [None, None]
        };
        let w2_m4 = if is_m4 {
            [
                Some(dev.create_pipeline(&lib, "dsv41_t16_k2_w2_prefill_m4")?),
                Some(dev.create_pipeline(&lib, "dsv41_t16_k3_w2_prefill_m4")?),
            ]
        } else {
            [None, None]
        };
        let slot_combine_bf16 = dev.create_pipeline(&lib, "dsv41_t16_slot_combine_bf16")?;
        Ok(Self {
            gu_sc_r2,
            w2_ep_r4,
            gu_m4,
            w2_m4,
            slot_combine_bf16,
            _lib: lib,
        })
    }

    #[expect(clippy::too_many_arguments, reason = "T16 prefill Gate+Up ABI")]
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
            lut,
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
        // Bucket B: Metal 4 Neural Accelerator (BM=16, BN=32, BK=64, 6 KiB TG) with strided
        // `grid.z` M-tile splitting for hot experts (bc >= 8) to eliminate tail stragglers.
        if use_m4 && let Some(ref pso) = self.gu_m4[k_idx] {
            let gz = ((num_tokens as u32).div_ceil(16)).clamp(1, 8);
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
                    max_bc_excl: u32::MAX,
                    grid_z: gz,
                }),
            );
        }
    }

    #[expect(clippy::too_many_arguments, reason = "T16 prefill 1x-read W2 ABI")]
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
        let bufs = [
            eh_rot,
            topk_weights,
            unique_expert_ids,
            csr_offsets,
            sorted_tok_slot,
            num_unique_out,
            w2_q,
            w2_s,
            lut,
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
        // Bucket B: Metal 4 Neural Accelerator (BM=16, BN=32, BK=64, 6 KiB TG) with strided
        // `grid.z` M-tile splitting for hot experts (bc >= 8).
        if use_m4 && let Some(ref pso) = self.w2_m4[k_idx] {
            let gz = ((num_tokens as u32).div_ceil(16)).clamp(1, 8);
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
                    max_bc_excl: u32::MAX,
                    grid_z: gz,
                }),
            );
        }
        cmd.memory_barrier();
        // Vectorized bfloat4 reduction of topk slots -> out[t, d].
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
