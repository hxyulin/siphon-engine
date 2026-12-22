//! High-throughput Apple Silicon Metal compute kernels for DeepSeek-V4.1 hot paths:
//!
//! 1. `dsv41_moe_router_topk_csr_f32`: 256-thread parallel SIMD router scoring + top-K selection
//!    with fused `T == 1` bit-exact CSR emission (eliminates serial `tid==0` 384x6 scan and
//!    skips the separate CSR dispatch + barrier at `T == 1`).
//! 2. `dsv41_moe_csr_group_u32`: 256-thread parallel prefix-sum CSR grouping (`T > 1`, `E <= 512`).
//! 3. `dsv41_mhc_pre_rmsnorm_bf16`: 1024-thread single-pass register-cached vectorized `bfloat4`
//!    mHC pre-collapse + RMSNorm (`hc == 4`, `dim <= 8192`).
//! 4. `dsv41_indexer_score_hd128_bf16`: zero-barrier 4-SG vectorized `bfloat4` indexer scorer
//!    (`head_dim == 128`, 1 KV row per SG with `k` cached in registers across all 32 Q heads).
//! 5. `dsv41_topk_f32_i32_fast`: zero-bitonic-sort fast path when `len <= top_k` + parallel
//!    descending prefix-sum 3-pass radix top-K when `len > top_k`.
//! 6. `dsv41_sparse_kv_attn_4q_nvfp4_hd512`: 4-Q-head TG-shared NVFP4 direct attention (`hd == 512`,
//!    4x KV load & dequant reuse via `threadgroup half s_kv[4][512]` + `E2M1_PAIR_H2` LUT).

use anyhow::Result;

use crate::metal::device::{
    MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
};

const FAST_OPS_MSL: &str = r"
#include <metal_stdlib>
#include <metal_simdgroup>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

static inline float fast_sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline uint fast_float_to_ordered_u32(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

constant float FAST_E4M3_POS_F[128] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
};

constant half2 FAST_E2M1_PAIR_H2[256] = {
    half2(0.0h, 0.0h), half2(0.5h, 0.0h), half2(1.0h, 0.0h), half2(1.5h, 0.0h),
    half2(2.0h, 0.0h), half2(3.0h, 0.0h), half2(4.0h, 0.0h), half2(6.0h, 0.0h),
    half2(-0.0h, 0.0h), half2(-0.5h, 0.0h), half2(-1.0h, 0.0h), half2(-1.5h, 0.0h),
    half2(-2.0h, 0.0h), half2(-3.0h, 0.0h), half2(-4.0h, 0.0h), half2(-6.0h, 0.0h),
    half2(0.0h, 0.5h), half2(0.5h, 0.5h), half2(1.0h, 0.5h), half2(1.5h, 0.5h),
    half2(2.0h, 0.5h), half2(3.0h, 0.5h), half2(4.0h, 0.5h), half2(6.0h, 0.5h),
    half2(-0.0h, 0.5h), half2(-0.5h, 0.5h), half2(-1.0h, 0.5h), half2(-1.5h, 0.5h),
    half2(-2.0h, 0.5h), half2(-3.0h, 0.5h), half2(-4.0h, 0.5h), half2(-6.0h, 0.5h),
    half2(0.0h, 1.0h), half2(0.5h, 1.0h), half2(1.0h, 1.0h), half2(1.5h, 1.0h),
    half2(2.0h, 1.0h), half2(3.0h, 1.0h), half2(4.0h, 1.0h), half2(6.0h, 1.0h),
    half2(-0.0h, 1.0h), half2(-0.5h, 1.0h), half2(-1.0h, 1.0h), half2(-1.5h, 1.0h),
    half2(-2.0h, 1.0h), half2(-3.0h, 1.0h), half2(-4.0h, 1.0h), half2(-6.0h, 1.0h),
    half2(0.0h, 1.5h), half2(0.5h, 1.5h), half2(1.0h, 1.5h), half2(1.5h, 1.5h),
    half2(2.0h, 1.5h), half2(3.0h, 1.5h), half2(4.0h, 1.5h), half2(6.0h, 1.5h),
    half2(-0.0h, 1.5h), half2(-0.5h, 1.5h), half2(-1.0h, 1.5h), half2(-1.5h, 1.5h),
    half2(-2.0h, 1.5h), half2(-3.0h, 1.5h), half2(-4.0h, 1.5h), half2(-6.0h, 1.5h),
    half2(0.0h, 2.0h), half2(0.5h, 2.0h), half2(1.0h, 2.0h), half2(1.5h, 2.0h),
    half2(2.0h, 2.0h), half2(3.0h, 2.0h), half2(4.0h, 2.0h), half2(6.0h, 2.0h),
    half2(-0.0h, 2.0h), half2(-0.5h, 2.0h), half2(-1.0h, 2.0h), half2(-1.5h, 2.0h),
    half2(-2.0h, 2.0h), half2(-3.0h, 2.0h), half2(-4.0h, 2.0h), half2(-6.0h, 2.0h),
    half2(0.0h, 3.0h), half2(0.5h, 3.0h), half2(1.0h, 3.0h), half2(1.5h, 3.0h),
    half2(2.0h, 3.0h), half2(3.0h, 3.0h), half2(4.0h, 3.0h), half2(6.0h, 3.0h),
    half2(-0.0h, 3.0h), half2(-0.5h, 3.0h), half2(-1.0h, 3.0h), half2(-1.5h, 3.0h),
    half2(-2.0h, 3.0h), half2(-3.0h, 3.0h), half2(-4.0h, 3.0h), half2(-6.0h, 3.0h),
    half2(0.0h, 4.0h), half2(0.5h, 4.0h), half2(1.0h, 4.0h), half2(1.5h, 4.0h),
    half2(2.0h, 4.0h), half2(3.0h, 4.0h), half2(4.0h, 4.0h), half2(6.0h, 4.0h),
    half2(-0.0h, 4.0h), half2(-0.5h, 4.0h), half2(-1.0h, 4.0h), half2(-1.5h, 4.0h),
    half2(-2.0h, 4.0h), half2(-3.0h, 4.0h), half2(-4.0h, 4.0h), half2(-6.0h, 4.0h),
    half2(0.0h, 6.0h), half2(0.5h, 6.0h), half2(1.0h, 6.0h), half2(1.5h, 6.0h),
    half2(2.0h, 6.0h), half2(3.0h, 6.0h), half2(4.0h, 6.0h), half2(6.0h, 6.0h),
    half2(-0.0h, 6.0h), half2(-0.5h, 6.0h), half2(-1.0h, 6.0h), half2(-1.5h, 6.0h),
    half2(-2.0h, 6.0h), half2(-3.0h, 6.0h), half2(-4.0h, 6.0h), half2(-6.0h, 6.0h),
    half2(0.0h, -0.0h), half2(0.5h, -0.0h), half2(1.0h, -0.0h), half2(1.5h, -0.0h),
    half2(2.0h, -0.0h), half2(3.0h, -0.0h), half2(4.0h, -0.0h), half2(6.0h, -0.0h),
    half2(-0.0h, -0.0h), half2(-0.5h, -0.0h), half2(-1.0h, -0.0h), half2(-1.5h, -0.0h),
    half2(-2.0h, -0.0h), half2(-3.0h, -0.0h), half2(-4.0h, -0.0h), half2(-6.0h, -0.0h),
    half2(0.0h, -0.5h), half2(0.5h, -0.5h), half2(1.0h, -0.5h), half2(1.5h, -0.5h),
    half2(2.0h, -0.5h), half2(3.0h, -0.5h), half2(4.0h, -0.5h), half2(6.0h, -0.5h),
    half2(-0.0h, -0.5h), half2(-0.5h, -0.5h), half2(-1.0h, -0.5h), half2(-1.5h, -0.5h),
    half2(-2.0h, -0.5h), half2(-3.0h, -0.5h), half2(-4.0h, -0.5h), half2(-6.0h, -0.5h),
    half2(0.0h, -1.0h), half2(0.5h, -1.0h), half2(1.0h, -1.0h), half2(1.5h, -1.0h),
    half2(2.0h, -1.0h), half2(3.0h, -1.0h), half2(4.0h, -1.0h), half2(6.0h, -1.0h),
    half2(-0.0h, -1.0h), half2(-0.5h, -1.0h), half2(-1.0h, -1.0h), half2(-1.5h, -1.0h),
    half2(-2.0h, -1.0h), half2(-3.0h, -1.0h), half2(-4.0h, -1.0h), half2(-6.0h, -1.0h),
    half2(0.0h, -1.5h), half2(0.5h, -1.5h), half2(1.0h, -1.5h), half2(1.5h, -1.5h),
    half2(2.0h, -1.5h), half2(3.0h, -1.5h), half2(4.0h, -1.5h), half2(6.0h, -1.5h),
    half2(-0.0h, -1.5h), half2(-0.5h, -1.5h), half2(-1.0h, -1.5h), half2(-1.5h, -1.5h),
    half2(-2.0h, -1.5h), half2(-3.0h, -1.5h), half2(-4.0h, -1.5h), half2(-6.0h, -1.5h),
    half2(0.0h, -2.0h), half2(0.5h, -2.0h), half2(1.0h, -2.0h), half2(1.5h, -2.0h),
    half2(2.0h, -2.0h), half2(3.0h, -2.0h), half2(4.0h, -2.0h), half2(6.0h, -2.0h),
    half2(-0.0h, -2.0h), half2(-0.5h, -2.0h), half2(-1.0h, -2.0h), half2(-1.5h, -2.0h),
    half2(-2.0h, -2.0h), half2(-3.0h, -2.0h), half2(-4.0h, -2.0h), half2(-6.0h, -2.0h),
    half2(0.0h, -3.0h), half2(0.5h, -3.0h), half2(1.0h, -3.0h), half2(1.5h, -3.0h),
    half2(2.0h, -3.0h), half2(3.0h, -3.0h), half2(4.0h, -3.0h), half2(6.0h, -3.0h),
    half2(-0.0h, -3.0h), half2(-0.5h, -3.0h), half2(-1.0h, -3.0h), half2(-1.5h, -3.0h),
    half2(-2.0h, -3.0h), half2(-3.0h, -3.0h), half2(-4.0h, -3.0h), half2(-6.0h, -3.0h),
    half2(0.0h, -4.0h), half2(0.5h, -4.0h), half2(1.0h, -4.0h), half2(1.5h, -4.0h),
    half2(2.0h, -4.0h), half2(3.0h, -4.0h), half2(4.0h, -4.0h), half2(6.0h, -4.0h),
    half2(-0.0h, -4.0h), half2(-0.5h, -4.0h), half2(-1.0h, -4.0h), half2(-1.5h, -4.0h),
    half2(-2.0h, -4.0h), half2(-3.0h, -4.0h), half2(-4.0h, -4.0h), half2(-6.0h, -4.0h),
    half2(0.0h, -6.0h), half2(0.5h, -6.0h), half2(1.0h, -6.0h), half2(1.5h, -6.0h),
    half2(2.0h, -6.0h), half2(3.0h, -6.0h), half2(4.0h, -6.0h), half2(6.0h, -6.0h),
    half2(-0.0h, -6.0h), half2(-0.5h, -6.0h), half2(-1.0h, -6.0h), half2(-1.5h, -6.0h),
    half2(-2.0h, -6.0h), half2(-3.0h, -6.0h), half2(-4.0h, -6.0h), half2(-6.0h, -6.0h),
};

// ---------------------------------------------------------------------------
// 1. Parallel SIMD MoE Router Top-K (+ fused bit-exact T==1 CSR emission)
// ---------------------------------------------------------------------------
struct FastRouterTopkCsrParams {
    uint n_tokens;
    uint num_experts;
    uint top_k;
    uint scoring_mode;
    uint has_bias;
    uint renorm;
    float routed_scaling_factor;
    uint emit_csr_t1;
};

kernel void dsv41_moe_router_topk_csr_f32(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* topk_ids [[buffer(2)]],
    device float* topk_weights [[buffer(3)]],
    device uint* unique_expert_ids [[buffer(4)]],
    device uint* csr_offsets [[buffer(5)]],
    device uint* sorted_tok_slot [[buffer(6)]],
    device uint* num_unique_out [[buffer(7)]],
    constant FastRouterTopkCsrParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tok = tgid;
    if (tok >= p.n_tokens) return;
    constexpr float NEG_INF = -3.4028234663852886e38f;
    threadgroup float s_sg_v[8];
    threadgroup uint s_sg_e[8];
    threadgroup uint s_best_e;
    threadgroup float s_best_w;
    threadgroup uint s_picked_e[32];
    threadgroup float s_picked_w[32];

    ulong row_base = ulong(tok) * ulong(p.num_experts);
    uint e0 = tid;
    uint e1 = tid + 256u;
    bool ok0 = (e0 < p.num_experts);
    bool ok1 = (e1 < p.num_experts);

    float l0 = ok0 ? logits[row_base + ulong(e0)] : NEG_INF;
    float l1 = ok1 ? logits[row_base + ulong(e1)] : NEG_INF;
    float sc0 = 0.0f;
    float sc1 = 0.0f;

    if (p.scoring_mode == 0u) {
        float lmax = max(l0, l1);
        float sg_m = simd_max(lmax);
        if (lane == 0u) s_sg_v[sg] = sg_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float m = (lane < 8u) ? s_sg_v[lane] : NEG_INF;
            m = simd_max(m);
            if (lane == 0u) s_sg_v[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float row_max = s_sg_v[0];
        sc0 = ok0 ? exp(l0 - row_max) : 0.0f;
        sc1 = ok1 ? exp(l1 - row_max) : 0.0f;
        float sg_s = simd_sum(sc0 + sc1);
        if (lane == 0u) s_sg_v[sg] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float s = (lane < 8u) ? s_sg_v[lane] : 0.0f;
            s = simd_sum(s);
            if (lane == 0u) s_sg_v[0] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_s = 1.0f / (s_sg_v[0] + 9.999999682655225e-21f);
        sc0 *= inv_s;
        sc1 *= inv_s;
    } else if (p.scoring_mode == 1u) {
        sc0 = ok0 ? fast_sigmoid_f32(l0) : 0.0f;
        sc1 = ok1 ? fast_sigmoid_f32(l1) : 0.0f;
    } else {
        float sp0 = (l0 > 20.0f) ? l0 : log(1.0f + exp(l0));
        float sp1 = (l1 > 20.0f) ? l1 : log(1.0f + exp(l1));
        sc0 = ok0 ? sqrt(max(sp0, 0.0f)) : 0.0f;
        sc1 = ok1 ? sqrt(max(sp1, 0.0f)) : 0.0f;
    }

    float sel0 = ok0 ? (sc0 + ((p.has_bias != 0u) ? bias[ulong(e0)] : 0.0f)) : NEG_INF;
    float sel1 = ok1 ? (sc1 + ((p.has_bias != 0u) ? bias[ulong(e1)] : 0.0f)) : NEG_INF;

    for (uint k = 0u; k < p.top_k; ++k) {
        bool pick0 = (sel0 >= sel1);
        float lv = pick0 ? sel0 : sel1;
        uint le = pick0 ? e0 : e1;
        float sg_max = simd_max(lv);
        uint sg_e = simd_min((lv == sg_max) ? le : 0xffffffffu);
        if (lane == 0u) {
            s_sg_v[sg] = sg_max;
            s_sg_e[sg] = sg_e;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gv = (lane < 8u) ? s_sg_v[lane] : NEG_INF;
            uint ge = (lane < 8u) ? s_sg_e[lane] : 0xffffffffu;
            float best_v = simd_max(gv);
            uint best_e = simd_min((gv == best_v) ? ge : 0xffffffffu);
            if (lane == 0u) {
                s_best_e = best_e;
                s_picked_e[k] = best_e;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint be = s_best_e;
        if (ok0 && e0 == be) {
            s_best_w = sc0;
            sel0 = NEG_INF;
        } else if (ok1 && e1 == be) {
            s_best_w = sc1;
            sel1 = NEG_INF;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            s_picked_w[k] = s_best_w;
        }
    }

    // Normalize and store topk_ids / topk_weights (+ bit-exact sorted CSR when T == 1).
    if (sg == 0u) {
        float w = (lane < p.top_k) ? s_picked_w[lane] : 0.0f;
        float w_sum = simd_sum(w);
        float scale = (p.renorm != 0u)
            ? (p.routed_scaling_factor / (w_sum + 9.999999682655225e-21f))
            : p.routed_scaling_factor;
        ulong out_base = ulong(tok) * ulong(p.top_k);
        if (lane < p.top_k) {
            topk_ids[out_base + ulong(lane)] = s_picked_e[lane];
            topk_weights[out_base + ulong(lane)] = w * scale;
        }
        if (p.emit_csr_t1 != 0u && tok == 0u) {
            // Sort (expert_id, slot) ascending by expert_id so CSR is 100% bit-exact with csr_group!
            if (lane == 0u) {
                uint se[32];
                uint ss[32];
                for (uint i = 0u; i < p.top_k; ++i) {
                    uint ke = s_picked_e[i];
                    uint ks = i;
                    uint j = i;
                    while (j > 0u && se[j - 1u] > ke) {
                        se[j] = se[j - 1u];
                        ss[j] = ss[j - 1u];
                        j -= 1u;
                    }
                    se[j] = ke;
                    ss[j] = ks;
                }
                for (uint i = 0u; i < p.top_k; ++i) {
                    unique_expert_ids[i] = se[i];
                    csr_offsets[i] = i;
                    sorted_tok_slot[i] = ss[i];
                }
                csr_offsets[p.top_k] = p.top_k;
                num_unique_out[0] = p.top_k;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Parallel Prefix-Sum CSR Grouping (T > 1, num_experts <= 512)
// ---------------------------------------------------------------------------
struct FastCsrGroupParams {
    uint total_slots;
    uint num_experts;
};

kernel void dsv41_moe_csr_group_u32(
    device const uint* topk_ids [[buffer(0)]],
    device uint* unique_expert_ids [[buffer(1)]],
    device uint* csr_offsets [[buffer(2)]],
    device uint* sorted_tok_slot [[buffer(3)]],
    device uint* num_unique_out [[buffer(4)]],
    constant FastCsrGroupParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint s_counts[512];
    threadgroup atomic_uint s_offsets[512];
    threadgroup uint s_sg_u[8];
    threadgroup uint s_sg_o[8];
    threadgroup uint s_num_u;

    uint n_exp = min(p.num_experts, 512u);
    atomic_store_explicit(&s_counts[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&s_counts[tid + 256u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.total_slots; i += 256u) {
        uint e = topk_ids[i];
        if (e < n_exp) {
            atomic_fetch_add_explicit(&s_counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel exclusive prefix sum over experts 0..512 (2 consecutive experts per thread).
    uint e0 = tid * 2u;
    uint e1 = e0 + 1u;
    uint c0 = (e0 < n_exp) ? atomic_load_explicit(&s_counts[e0], memory_order_relaxed) : 0u;
    uint c1 = (e1 < n_exp) ? atomic_load_explicit(&s_counts[e1], memory_order_relaxed) : 0u;
    uint u0 = (c0 > 0u) ? 1u : 0u;
    uint u1 = (c1 > 0u) ? 1u : 0u;
    uint u_sum = u0 + u1;
    uint o_sum = c0 + c1;

    uint u_pref = simd_prefix_exclusive_sum(u_sum);
    uint o_pref = simd_prefix_exclusive_sum(o_sum);
    if (lane == 31u) {
        s_sg_u[sg] = u_pref + u_sum;
        s_sg_o[sg] = o_pref + o_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint su = (lane < 8u) ? s_sg_u[lane] : 0u;
        uint so = (lane < 8u) ? s_sg_o[lane] : 0u;
        uint su_p = simd_prefix_exclusive_sum(su);
        uint so_p = simd_prefix_exclusive_sum(so);
        if (lane < 8u) {
            s_sg_u[lane] = su_p;
            s_sg_o[lane] = so_p;
        }
        if (lane == 7u) {
            uint tot_u = su_p + su;
            uint tot_o = so_p + so;
            csr_offsets[tot_u] = tot_o;
            num_unique_out[0] = tot_u;
            s_num_u = tot_u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint u_base = s_sg_u[sg] + u_pref;
    uint o_base = s_sg_o[sg] + o_pref;
    if (c0 > 0u) {
        unique_expert_ids[u_base] = e0;
        csr_offsets[u_base] = o_base;
        atomic_store_explicit(&s_offsets[e0], o_base, memory_order_relaxed);
    }
    if (c1 > 0u) {
        unique_expert_ids[u_base + u0] = e1;
        csr_offsets[u_base + u0] = o_base + c0;
        atomic_store_explicit(&s_offsets[e1], o_base + c0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel scatter + per-expert sort for 100% determinism across any total_slots!
    for (uint i = tid; i < p.total_slots; i += 256u) {
        uint e = topk_ids[i];
        if (e < n_exp) {
            uint pos = atomic_fetch_add_explicit(&s_offsets[e], 1u, memory_order_relaxed);
            sorted_tok_slot[pos] = i;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    uint nu = s_num_u;
    for (uint u = tid; u < nu; u += 256u) {
        uint lo = csr_offsets[u];
        uint hi = csr_offsets[u + 1u];
        for (uint a = lo + 1u; a < hi; ++a) {
            uint key = sorted_tok_slot[a];
            uint b = a;
            while (b > lo && sorted_tok_slot[b - 1u] > key) {
                sorted_tok_slot[b] = sorted_tok_slot[b - 1u];
                b -= 1u;
            }
            sorted_tok_slot[b] = key;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Single-Pass Vectorized bfloat4 1024-Thread mHC Pre-Collapse + RMSNorm
//    Requires hc == 4, (dim & 3) == 0, dim <= 8192.
// ---------------------------------------------------------------------------
struct FastMhcPreRmsParams {
    uint rows;
    uint hc;
    uint dim;
    float eps;
};

kernel void dsv41_mhc_pre_rmsnorm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const float* pre [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant FastMhcPreRmsParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_red[32];
    uint r = tgid;
    if (r >= p.rows) return;
    ulong dim64 = ulong(p.dim);
    ulong pre_base = ulong(r) * 4ul;
    float p0 = pre[pre_base + 0ul];
    float p1 = pre[pre_base + 1ul];
    float p2 = pre[pre_base + 2ul];
    float p3 = pre[pre_base + 3ul];

    ulong x0 = (pre_base + 0ul) * dim64;
    ulong x1 = (pre_base + 1ul) * dim64;
    ulong x2 = (pre_base + 2ul) * dim64;
    ulong x3 = (pre_base + 3ul) * dim64;

    uint c0 = tid * 4u;
    uint c1 = (tid + 1024u) * 4u;
    float4 v0 = float4(0.0f);
    float4 v1 = float4(0.0f);
    float ss = 0.0f;

    if (c0 < p.dim) {
        float4 a0 = float4(*(device const bfloat4*)(x + x0 + ulong(c0)));
        float4 a1 = float4(*(device const bfloat4*)(x + x1 + ulong(c0)));
        float4 a2 = float4(*(device const bfloat4*)(x + x2 + ulong(c0)));
        float4 a3 = float4(*(device const bfloat4*)(x + x3 + ulong(c0)));
        float4 acc = fma(float4(p3), a3, fma(float4(p2), a2, fma(float4(p1), a1, float4(p0) * a0)));
        v0 = float4(bfloat4(acc));
        ss += dot(v0, v0);
    }
    if (c1 < p.dim) {
        float4 a0 = float4(*(device const bfloat4*)(x + x0 + ulong(c1)));
        float4 a1 = float4(*(device const bfloat4*)(x + x1 + ulong(c1)));
        float4 a2 = float4(*(device const bfloat4*)(x + x2 + ulong(c1)));
        float4 a3 = float4(*(device const bfloat4*)(x + x3 + ulong(c1)));
        float4 acc = fma(float4(p3), a3, fma(float4(p2), a2, fma(float4(p1), a1, float4(p0) * a0)));
        v1 = float4(bfloat4(acc));
        ss += dot(v1, v1);
    }

    float sg_s = simd_sum(ss);
    if (lane == 0u) s_red[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(s_red[lane]);
        if (lane == 0u) s_red[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_red[0];

    ulong y_base = ulong(r) * dim64;
    if (c0 < p.dim) {
        float4 w0 = float4(*(device const bfloat4*)(w + ulong(c0)));
        *(device bfloat4*)(y + y_base + ulong(c0)) = bfloat4((v0 * inv) * w0);
    }
    if (c1 < p.dim) {
        float4 w1 = float4(*(device const bfloat4*)(w + ulong(c1)));
        *(device bfloat4*)(y + y_base + ulong(c1)) = bfloat4((v1 * inv) * w1);
    }
}

// ---------------------------------------------------------------------------
// 4. Zero-Barrier 4-SG Vectorized Indexer Scorer (head_dim == 128)
//    Each SG owns 1 KV row, caches k in registers across all n_heads!
// ---------------------------------------------------------------------------
struct FastIndexerScoreParams {
    uint n_tokens;
    uint n_heads;
    uint head_dim;
    uint kv_len;
};

kernel void dsv41_indexer_score_hd128_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device float* scores_out [[buffer(3)]],
    constant FastIndexerScoreParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint s = tgid.x * 4u + sg;
    uint t = tgid.y;
    if (s >= p.kv_len || t >= p.n_tokens) return;

    float4 kv = float4(*(device const bfloat4*)(k + ulong(s) * 128ul + ulong(lane) * 4ul));
    ulong w_base = ulong(t) * ulong(p.n_heads);
    ulong q_tok = w_base * 128ul + ulong(lane) * 4ul;

    float total = 0.0f;
    for (uint h = 0u; h < p.n_heads; ++h) {
        float4 qv = float4(*(device const bfloat4*)(q + q_tok + ulong(h) * 128ul));
        float d = simd_sum(dot(qv, kv));
        if (lane == 0u) {
            total = fma(max(d, 0.0f), weights[w_base + ulong(h)], total);
        }
    }
    if (lane == 0u) {
        scores_out[ulong(t) * ulong(p.kv_len) + ulong(s)] = total;
    }
}

// ---------------------------------------------------------------------------
// 5. Fast Top-K (f32 -> sorted ascending i32, top_k <= 512)
//    - Fast path when len <= top_k: 0 radix passes, 0 bitonic sort!
//    - General path (len > top_k): parallel descending prefix-sum on 11/11/10
//      radix histograms (0 serial 2048-iter tid==0 loops!)
// ---------------------------------------------------------------------------
struct FastTopkParams {
    uint n_rows;
    uint len;
    uint score_stride;
    uint top_k;
    int index_offset;
};

static inline uint fast_desc_bucket_select_2048(
    threadgroup atomic_uint* s_hist,
    threadgroup uint* s_sg_tot,
    threadgroup uint* s_res,
    uint tid,
    uint sg,
    uint lane,
    uint n_buckets,
    uint base_cum,
    uint k_cap
) {
    // Process buckets from high (n_buckets-1) down to 0: thread `t` handles 8 consecutive buckets
    // in descending order (n_buckets <= 2048, 256 threads => 8 buckets/thread).
    uint stride = n_buckets >> 8u; // 8 for 2048, 4 for 1024
    uint b_hi = n_buckets - 1u - tid * stride;
    uint local_sum = 0u;
    for (uint i = 0u; i < stride; ++i) {
        local_sum += atomic_load_explicit(&s_hist[b_hi - i], memory_order_relaxed);
    }
    uint sg_pref = simd_prefix_exclusive_sum(local_sum);
    if (lane == 31u) s_sg_tot[sg] = sg_pref + local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint v = (lane < 8u) ? s_sg_tot[lane] : 0u;
        uint vp = simd_prefix_exclusive_sum(v);
        if (lane < 8u) s_sg_tot[lane] = vp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cum_before = base_cum + s_sg_tot[sg] + sg_pref;
    uint cum_after = cum_before + local_sum;
    if (cum_before < k_cap && cum_after >= k_cap) {
        uint c = cum_before;
        for (uint i = 0u; i < stride; ++i) {
            uint b = b_hi - i;
            uint cnt = atomic_load_explicit(&s_hist[b], memory_order_relaxed);
            if (c + cnt >= k_cap) {
                s_res[0] = b;
                s_res[1] = c;
                break;
            }
            c += cnt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s_res[0];
}

kernel void dsv41_topk_f32_i32_fast(
    device const float* scores [[buffer(0)]],
    device int* out_ids [[buffer(1)]],
    constant FastTopkParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid;
    if (row >= p.n_rows || p.top_k == 0u) return;
    device const float* row_scores = scores + ulong(row) * ulong(p.score_stride);
    device int* row_out = out_ids + ulong(row) * ulong(p.top_k);
    uint k_cap = min(p.top_k, 512u);

    threadgroup uint s_sg_tot[8];
    threadgroup uint s_total_valid;

    // Fast path: len <= k_cap (<= 512)! Every finite index is selected in ascending order!
    if (p.len <= k_cap) {
        uint i0 = tid * 2u;
        uint i1 = i0 + 1u;
        uint v0 = (i0 < p.len && isfinite(row_scores[i0])) ? 1u : 0u;
        uint v1 = (i1 < p.len && isfinite(row_scores[i1])) ? 1u : 0u;
        uint s = v0 + v1;
        uint pref = simd_prefix_exclusive_sum(s);
        if (lane == 31u) s_sg_tot[sg] = pref + s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v = (lane < 8u) ? s_sg_tot[lane] : 0u;
            uint vp = simd_prefix_exclusive_sum(v);
            if (lane < 8u) s_sg_tot[lane] = vp;
            if (lane == 7u) s_total_valid = vp + v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint base = s_sg_tot[sg] + pref;
        if (v0 != 0u) row_out[base] = int(i0) + p.index_offset;
        if (v1 != 0u) row_out[base + v0] = int(i1) + p.index_offset;
        uint tot = s_total_valid;
        for (uint j = tid; j < p.top_k; j += 256u) {
            if (j >= tot) row_out[j] = -1;
        }
        return;
    }

    // General path (len > k_cap): parallel 3-pass radix selection + ascending compact!
    threadgroup atomic_uint s_hist[2048];
    threadgroup uint s_cand_id[512];
    threadgroup uint s_tie_cnt[256];
    threadgroup uint s_res[2];
    threadgroup atomic_uint s_pos;

    for (uint i = tid; i < 2048u; i += 256u) {
        atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
    }
    if (tid == 0u) atomic_store_explicit(&s_pos, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint local_valid = 0u;
    for (uint i = tid; i < p.len; i += 256u) {
        float v = row_scores[i];
        if (isfinite(v)) {
            if (v == 0.0f) v = 0.0f;
            local_valid += 1u;
            uint key = fast_float_to_ordered_u32(v);
            atomic_fetch_add_explicit(&s_hist[key >> 21u], 1u, memory_order_relaxed);
        }
    }
    uint lv_sg = simd_sum(local_valid);
    if (lane == 0u) s_sg_tot[sg] = lv_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint tv = simd_sum((lane < 8u) ? s_sg_tot[lane] : 0u);
        if (lane == 0u) s_res[0] = tv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint valid_count = s_res[0];
    if (valid_count == 0u) {
        for (uint j = tid; j < p.top_k; j += 256u) row_out[j] = -1;
        return;
    }
    if (valid_count <= k_cap) {
        // Every finite element fits: parallel chunked ascending compact!
        uint chunk = (p.len + 255u) >> 8u;
        uint lo = tid * chunk;
        uint hi = min(p.len, lo + chunk);
        uint lc = 0u;
        for (uint i = lo; i < hi; ++i) {
            if (isfinite(row_scores[i])) lc += 1u;
        }
        uint lp = simd_prefix_exclusive_sum(lc);
        if (lane == 31u) s_sg_tot[sg] = lp + lc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v = (lane < 8u) ? s_sg_tot[lane] : 0u;
            uint vp = simd_prefix_exclusive_sum(v);
            if (lane < 8u) s_sg_tot[lane] = vp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint out_p = s_sg_tot[sg] + lp;
        for (uint i = lo; i < hi; ++i) {
            if (isfinite(row_scores[i])) {
                row_out[out_p++] = int(i) + p.index_offset;
            }
        }
        for (uint j = tid; j < p.top_k; j += 256u) {
            if (j >= valid_count) row_out[j] = -1;
        }
        return;
    }

    // Pass 1 (bits 31..21)
    uint b1 = fast_desc_bucket_select_2048(s_hist, s_sg_tot, s_res, tid, sg, lane, 2048u, 0u, k_cap);
    uint cum1 = s_res[1];
    for (uint i = tid; i < 2048u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2 (bits 20..10)
    for (uint i = tid; i < p.len; i += 256u) {
        float v = row_scores[i];
        if (isfinite(v)) {
            if (v == 0.0f) v = 0.0f;
            uint key = fast_float_to_ordered_u32(v);
            if ((key >> 21u) == b1) {
                atomic_fetch_add_explicit(&s_hist[(key >> 10u) & 2047u], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint b2 = fast_desc_bucket_select_2048(s_hist, s_sg_tot, s_res, tid, sg, lane, 2048u, cum1, k_cap);
    uint p2 = (b1 << 11u) | b2;
    uint cum2 = s_res[1];
    for (uint i = tid; i < 1024u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3 (bits 9..0)
    for (uint i = tid; i < p.len; i += 256u) {
        float v = row_scores[i];
        if (isfinite(v)) {
            if (v == 0.0f) v = 0.0f;
            uint key = fast_float_to_ordered_u32(v);
            if ((key >> 10u) == p2) {
                atomic_fetch_add_explicit(&s_hist[key & 1023u], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint b3 = fast_desc_bucket_select_2048(s_hist, s_sg_tot, s_res, tid, sg, lane, 1024u, cum2, k_cap);
    uint kth_key = (p2 << 10u) | b3;
    uint strict_above = s_res[1];
    uint tie_need = k_cap - strict_above;

    // Chunked ascending gather: strict_above AND ties are BOTH emitted in ascending index order!
    // Wait: if we count strict_above + ties per chunk in parallel prefix-sum, we still need
    // ascending index order across the union => compact directly in ascending order in 1 pass!
    uint chunk = (p.len + 255u) >> 8u;
    uint lo = tid * chunk;
    uint hi = min(p.len, lo + chunk);
    uint l_above = 0u;
    uint l_ties = 0u;
    for (uint i = lo; i < hi; ++i) {
        float v = row_scores[i];
        if (isfinite(v)) {
            if (v == 0.0f) v = 0.0f;
            uint key = fast_float_to_ordered_u32(v);
            if (key > kth_key) l_above += 1u;
            else if (key == kth_key) l_ties += 1u;
        }
    }
    uint p_ties = simd_prefix_exclusive_sum(l_ties);
    if (lane == 31u) s_sg_tot[sg] = p_ties + l_ties;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint v = (lane < 8u) ? s_sg_tot[lane] : 0u;
        uint vp = simd_prefix_exclusive_sum(v);
        if (lane < 8u) s_sg_tot[lane] = vp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tie_before = s_sg_tot[sg] + p_ties;
    uint take_ties = (tie_before < tie_need) ? min(l_ties, tie_need - tie_before) : 0u;
    uint l_keep = l_above + take_ties;

    uint p_keep = simd_prefix_exclusive_sum(l_keep);
    if (lane == 31u) s_sg_tot[sg] = p_keep + l_keep;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint v = (lane < 8u) ? s_sg_tot[lane] : 0u;
        uint vp = simd_prefix_exclusive_sum(v);
        if (lane < 8u) s_sg_tot[lane] = vp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out_p = s_sg_tot[sg] + p_keep;
    uint ties_left = take_ties;
    for (uint i = lo; i < hi; ++i) {
        float v = row_scores[i];
        if (isfinite(v)) {
            if (v == 0.0f) v = 0.0f;
            uint key = fast_float_to_ordered_u32(v);
            if (key > kth_key) {
                row_out[out_p++] = int(i) + p.index_offset;
            } else if (key == kth_key && ties_left > 0u) {
                row_out[out_p++] = int(i) + p.index_offset;
                ties_left -= 1u;
            }
        }
    }
    for (uint j = tid; j < p.top_k; j += 256u) {
        if (j >= k_cap) row_out[j] = -1;
    }
    (void)s_cand_id;
    (void)s_tie_cnt;
    (void)s_pos;
}

// ---------------------------------------------------------------------------
// 6. Zero-Barrier 2-Q-Head-Per-SG & 1-Q-Head LUT NVFP4 Direct Attention (hd == 512)
//    - 2q_lut (n_tokens >= 2): 2 Q heads/SG x 4 SGs Split-K = 0 barriers in K-loop + 2x KV reuse!
//    - 1q_lut (n_tokens == 1): 1 Q head/SG x 4 SGs Split-K = 64 TGs saturating 40 M5 Max cores!
// ---------------------------------------------------------------------------
struct FastDirectAttnNvfp4Params {
    uint n_tokens;
    uint n_heads;
    uint start_pos;
    uint win;
    uint n_comp_slots;
    uint comp_len;
    uint wrapped;
    float softmax_scale;
    uint inv_rope_dim;
};

static inline float4 fast_inv_rope_f4(
    float4 v,
    uint d0,
    uint rope_start,
    device const float* cos_row,
    device const float* sin_row
) {
    if (d0 + 4u <= rope_start) return v;
    float x0 = v.x, y0 = v.y;
    if (d0 >= rope_start) {
        uint p0 = (d0 - rope_start) >> 1u;
        float c0 = cos_row[p0], s0 = sin_row[p0];
        x0 = fma(v.x, c0, v.y * s0);
        y0 = fma(-v.x, s0, v.y * c0);
    }
    float x1 = v.z, y1 = v.w;
    if (d0 + 2u >= rope_start) {
        uint p1 = (d0 + 2u - rope_start) >> 1u;
        float c1 = cos_row[p1], s1 = sin_row[p1];
        x1 = fma(v.z, c1, v.w * s1);
        y1 = fma(-v.z, s1, v.w * c1);
    }
    return float4(x0, y0, x1, y1);
}

static inline void fast_attn_nvfp4_step_2q_hd512(
    device const uchar* kv_q,
    device const uchar* kv_s,
    ulong kv_row,
    uint lane,
    half4 qa0, half4 qa1, half4 qa2, half4 qa3,
    half4 qb0, half4 qb1, half4 qb2, half4 qb3,
    thread float4& aa0, thread float4& aa1, thread float4& aa2, thread float4& aa3,
    thread float& max_a, thread float& sum_a,
    thread float4& ab0, thread float4& ab1, thread float4& ab2, thread float4& ab3,
    thread float& max_b, thread float& sum_b
) {
    float sc = FAST_E4M3_POS_F[kv_s[kv_row * 32ul + ulong(lane)] & 0x7Fu];
    uint2 wq = *(device const uint2*)(kv_q + kv_row * 256ul + ulong(lane) * 8ul);
    half4 v0 = half4(FAST_E2M1_PAIR_H2[wq.x & 255u], FAST_E2M1_PAIR_H2[(wq.x >> 8u) & 255u]);
    half4 v1 = half4(FAST_E2M1_PAIR_H2[(wq.x >> 16u) & 255u], FAST_E2M1_PAIR_H2[wq.x >> 24u]);
    half4 v2 = half4(FAST_E2M1_PAIR_H2[wq.y & 255u], FAST_E2M1_PAIR_H2[(wq.y >> 8u) & 255u]);
    half4 v3 = half4(FAST_E2M1_PAIR_H2[(wq.y >> 16u) & 255u], FAST_E2M1_PAIR_H2[wq.y >> 24u]);
    float4 fv0 = float4(v0), fv1 = float4(v1), fv2 = float4(v2), fv3 = float4(v3);

    float pd_a = (float(dot(qa0, v0) + dot(qa1, v1)) + float(dot(qa2, v2) + dot(qa3, v3))) * sc;
    float sc_a = simd_sum(pd_a);
    float nm_a = max(max_a, sc_a);
    float al_a = exp2(max_a - nm_a);
    float pr_a = exp2(sc_a - nm_a);
    sum_a = fma(sum_a, al_a, pr_a);
    max_a = nm_a;
    float ps_a = pr_a * sc;
    aa0 = fma(fv0, float4(ps_a), aa0 * al_a);
    aa1 = fma(fv1, float4(ps_a), aa1 * al_a);
    aa2 = fma(fv2, float4(ps_a), aa2 * al_a);
    aa3 = fma(fv3, float4(ps_a), aa3 * al_a);

    float pd_b = (float(dot(qb0, v0) + dot(qb1, v1)) + float(dot(qb2, v2) + dot(qb3, v3))) * sc;
    float sc_b = simd_sum(pd_b);
    float nm_b = max(max_b, sc_b);
    float al_b = exp2(max_b - nm_b);
    float pr_b = exp2(sc_b - nm_b);
    sum_b = fma(sum_b, al_b, pr_b);
    max_b = nm_b;
    float ps_b = pr_b * sc;
    ab0 = fma(fv0, float4(ps_b), ab0 * al_b);
    ab1 = fma(fv1, float4(ps_b), ab1 * al_b);
    ab2 = fma(fv2, float4(ps_b), ab2 * al_b);
    ab3 = fma(fv3, float4(ps_b), ab3 * al_b);
}

// 2-row KV unrolled 2-Q-head step: halves `a * alpha` FP32 vector muls (32 -> 16) and `exp2(max)`!
static inline void fast_attn_nvfp4_step2_2q_hd512(
    device const uchar* kv_q0, device const uchar* kv_s0, ulong row0,
    device const uchar* kv_q1, device const uchar* kv_s1, ulong row1,
    uint lane,
    half4 qa0, half4 qa1, half4 qa2, half4 qa3,
    half4 qb0, half4 qb1, half4 qb2, half4 qb3,
    thread float4& aa0, thread float4& aa1, thread float4& aa2, thread float4& aa3,
    thread float& max_a, thread float& sum_a,
    thread float4& ab0, thread float4& ab1, thread float4& ab2, thread float4& ab3,
    thread float& max_b, thread float& sum_b
) {
    float sc0 = FAST_E4M3_POS_F[kv_s0[row0 * 32ul + ulong(lane)] & 0x7Fu];
    float sc1 = FAST_E4M3_POS_F[kv_s1[row1 * 32ul + ulong(lane)] & 0x7Fu];
    uint2 wq0 = *(device const uint2*)(kv_q0 + row0 * 256ul + ulong(lane) * 8ul);
    uint2 wq1 = *(device const uint2*)(kv_q1 + row1 * 256ul + ulong(lane) * 8ul);

    half4 u0 = half4(FAST_E2M1_PAIR_H2[wq0.x & 255u], FAST_E2M1_PAIR_H2[(wq0.x >> 8u) & 255u]);
    half4 u1 = half4(FAST_E2M1_PAIR_H2[(wq0.x >> 16u) & 255u], FAST_E2M1_PAIR_H2[wq0.x >> 24u]);
    half4 u2 = half4(FAST_E2M1_PAIR_H2[wq0.y & 255u], FAST_E2M1_PAIR_H2[(wq0.y >> 8u) & 255u]);
    half4 u3 = half4(FAST_E2M1_PAIR_H2[(wq0.y >> 16u) & 255u], FAST_E2M1_PAIR_H2[wq0.y >> 24u]);

    half4 v0 = half4(FAST_E2M1_PAIR_H2[wq1.x & 255u], FAST_E2M1_PAIR_H2[(wq1.x >> 8u) & 255u]);
    half4 v1 = half4(FAST_E2M1_PAIR_H2[(wq1.x >> 16u) & 255u], FAST_E2M1_PAIR_H2[wq1.x >> 24u]);
    half4 v2 = half4(FAST_E2M1_PAIR_H2[wq1.y & 255u], FAST_E2M1_PAIR_H2[(wq1.y >> 8u) & 255u]);
    half4 v3 = half4(FAST_E2M1_PAIR_H2[(wq1.y >> 16u) & 255u], FAST_E2M1_PAIR_H2[wq1.y >> 24u]);

    float sc_a0 = simd_sum((float(dot(qa0, u0) + dot(qa1, u1)) + float(dot(qa2, u2) + dot(qa3, u3))) * sc0);
    float sc_a1 = simd_sum((float(dot(qa0, v0) + dot(qa1, v1)) + float(dot(qa2, v2) + dot(qa3, v3))) * sc1);
    float sc_b0 = simd_sum((float(dot(qb0, u0) + dot(qb1, u1)) + float(dot(qb2, u2) + dot(qb3, u3))) * sc0);
    float sc_b1 = simd_sum((float(dot(qb0, v0) + dot(qb1, v1)) + float(dot(qb2, v2) + dot(qb3, v3))) * sc1);

    float nm_a = max(max_a, max(sc_a0, sc_a1));
    float al_a = exp2(max_a - nm_a);
    float p_a0 = exp2(sc_a0 - nm_a);
    float p_a1 = exp2(sc_a1 - nm_a);
    sum_a = fma(sum_a, al_a, p_a0 + p_a1);
    max_a = nm_a;
    float psa0 = p_a0 * sc0, psa1 = p_a1 * sc1;

    float nm_b = max(max_b, max(sc_b0, sc_b1));
    float al_b = exp2(max_b - nm_b);
    float p_b0 = exp2(sc_b0 - nm_b);
    float p_b1 = exp2(sc_b1 - nm_b);
    sum_b = fma(sum_b, al_b, p_b0 + p_b1);
    max_b = nm_b;
    float psb0 = p_b0 * sc0, psb1 = p_b1 * sc1;

    float4 fu0 = float4(u0), fv0 = float4(v0);
    aa0 = fma(fv0, float4(psa1), fma(fu0, float4(psa0), aa0 * al_a));
    ab0 = fma(fv0, float4(psb1), fma(fu0, float4(psb0), ab0 * al_b));
    float4 fu1 = float4(u1), fv1 = float4(v1);
    aa1 = fma(fv1, float4(psa1), fma(fu1, float4(psa0), aa1 * al_a));
    ab1 = fma(fv1, float4(psb1), fma(fu1, float4(psb0), ab1 * al_b));
    float4 fu2 = float4(u2), fv2 = float4(v2);
    aa2 = fma(fv2, float4(psa1), fma(fu2, float4(psa0), aa2 * al_a));
    ab2 = fma(fv2, float4(psb1), fma(fu2, float4(psb0), ab2 * al_b));
    float4 fu3 = float4(u3), fv3 = float4(v3);
    aa3 = fma(fv3, float4(psa1), fma(fu3, float4(psa0), aa3 * al_a));
    ab3 = fma(fv3, float4(psb1), fma(fu3, float4(psb0), ab3 * al_b));
}

kernel void dsv41_sparse_kv_attn_2q_lut_nvfp4_hd512(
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
    device const float* cos_tbl [[buffer(10)]],
    device const float* sin_tbl [[buffer(11)]],
    device const uint* pos_ids [[buffer(12)]],
    constant FastDirectAttnNvfp4Params& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_m[2][4];
    threadgroup float s_l[2][4];
    threadgroup float4 s_o[2][4][128];

    uint h0 = tgid.x * 2u;
    uint h1 = h0 + 1u;
    uint t = tgid.y;
    if (h0 >= p.n_heads || t >= p.n_tokens) return;
    bool h1_ok = (h1 < p.n_heads);

    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.softmax_scale * LOG2E;
    ulong qa_off = (ulong(t) * ulong(p.n_heads) + ulong(h0)) * 512ul + ulong(lane) * 16ul;
    ulong qb_off = (ulong(t) * ulong(p.n_heads) + ulong(h1_ok ? h1 : h0)) * 512ul + ulong(lane) * 16ul;

    half4 qa0 = half4(float4(*(device const bfloat4*)(q + qa_off + 0ul)) * scale_log2);
    half4 qa1 = half4(float4(*(device const bfloat4*)(q + qa_off + 4ul)) * scale_log2);
    half4 qa2 = half4(float4(*(device const bfloat4*)(q + qa_off + 8ul)) * scale_log2);
    half4 qa3 = half4(float4(*(device const bfloat4*)(q + qa_off + 12ul)) * scale_log2);
    half4 qb0 = half4(float4(*(device const bfloat4*)(q + qb_off + 0ul)) * scale_log2);
    half4 qb1 = half4(float4(*(device const bfloat4*)(q + qb_off + 4ul)) * scale_log2);
    half4 qb2 = half4(float4(*(device const bfloat4*)(q + qb_off + 8ul)) * scale_log2);
    half4 qb3 = half4(float4(*(device const bfloat4*)(q + qb_off + 12ul)) * scale_log2);

    float4 aa0 = float4(0.0f), aa1 = float4(0.0f), aa2 = float4(0.0f), aa3 = float4(0.0f);
    float4 ab0 = float4(0.0f), ab1 = float4(0.0f), ab2 = float4(0.0f), ab3 = float4(0.0f);
    float max_a = -1.0000000150474662e30f, sum_a = 0.0f;
    float max_b = -1.0000000150474662e30f, sum_b = 0.0f;

    uint valid_t = min(p.start_pos + t + 1u, p.win);
    if (p.wrapped == 0u) {
        uint j = sg;
        for (; j + 4u < valid_t; j += 8u) {
            fast_attn_nvfp4_step2_2q_hd512(
                swa_q, swa_s, ulong(j), swa_q, swa_s, ulong(j + 4u), lane,
                qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3,
                aa0, aa1, aa2, aa3, max_a, sum_a,
                ab0, ab1, ab2, ab3, max_b, sum_b
            );
        }
        if (j < valid_t) {
            fast_attn_nvfp4_step_2q_hd512(
                swa_q, swa_s, ulong(j), lane,
                qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3,
                aa0, aa1, aa2, aa3, max_a, sum_a,
                ab0, ab1, ab2, ab3, max_b, sum_b
            );
        }
    } else {
        uint pos = p.start_pos + t;
        uint win_lo = (pos + 1u > p.win) ? (pos + 1u - p.win) : 0u;
        uint j = sg;
        for (; j + 4u < valid_t; j += 8u) {
            uint p0 = win_lo + j;
            uint p1 = p0 + 4u;
            bool n0 = (p0 >= p.start_pos), n1 = (p1 >= p.start_pos);
            ulong r0 = ulong(n0 ? (p0 - p.start_pos) : (p0 % p.win));
            ulong r1 = ulong(n1 ? (p1 - p.start_pos) : (p1 % p.win));
            fast_attn_nvfp4_step2_2q_hd512(
                n0 ? new_q : swa_q, n0 ? new_s : swa_s, r0,
                n1 ? new_q : swa_q, n1 ? new_s : swa_s, r1, lane,
                qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3,
                aa0, aa1, aa2, aa3, max_a, sum_a,
                ab0, ab1, ab2, ab3, max_b, sum_b
            );
        }
        if (j < valid_t) {
            uint p0 = win_lo + j;
            bool is_n = (p0 >= p.start_pos);
            ulong r0 = ulong(is_n ? (p0 - p.start_pos) : (p0 % p.win));
            fast_attn_nvfp4_step_2q_hd512(
                is_n ? new_q : swa_q, is_n ? new_s : swa_s, r0, lane,
                qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3,
                aa0, aa1, aa2, aa3, max_a, sum_a,
                ab0, ab1, ab2, ab3, max_b, sum_b
            );
        }
    }

    uint comp_limit = min(p.n_comp_slots, p.comp_len);
    if (comp_limit > 0u) {
        ulong tk_base = ulong(t) * ulong(p.n_comp_slots);
        uint k = sg;
        bool stopped = false;
        for (; k + 4u < comp_limit; k += 8u) {
            int i0 = active_topk[tk_base + ulong(k)];
            if (i0 < 0) { stopped = true; break; }
            int i1 = active_topk[tk_base + ulong(k + 4u)];
            if (i1 >= 0 && uint(i0) < p.comp_len && uint(i1) < p.comp_len) {
                fast_attn_nvfp4_step2_2q_hd512(
                    comp_q, comp_s, ulong(uint(i0)), comp_q, comp_s, ulong(uint(i1)), lane,
                    qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3,
                    aa0, aa1, aa2, aa3, max_a, sum_a,
                    ab0, ab1, ab2, ab3, max_b, sum_b
                );
            } else {
                if (uint(i0) < p.comp_len) {
                    fast_attn_nvfp4_step_2q_hd512(
                        comp_q, comp_s, ulong(uint(i0)), lane,
                        qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3,
                        aa0, aa1, aa2, aa3, max_a, sum_a,
                        ab0, ab1, ab2, ab3, max_b, sum_b
                    );
                }
                if (i1 < 0) { stopped = true; break; }
                if (uint(i1) < p.comp_len) {
                    fast_attn_nvfp4_step_2q_hd512(
                        comp_q, comp_s, ulong(uint(i1)), lane,
                        qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3,
                        aa0, aa1, aa2, aa3, max_a, sum_a,
                        ab0, ab1, ab2, ab3, max_b, sum_b
                    );
                }
            }
        }
        if (!stopped && k < comp_limit) {
            int idx = active_topk[tk_base + ulong(k)];
            if (idx >= 0 && uint(idx) < p.comp_len) {
                fast_attn_nvfp4_step_2q_hd512(
                    comp_q, comp_s, ulong(uint(idx)), lane,
                    qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3,
                    aa0, aa1, aa2, aa3, max_a, sum_a,
                    ab0, ab1, ab2, ab3, max_b, sum_b
                );
            }
        }
    }

    if (lane == 0u) {
        s_m[0][sg] = max_a; s_l[0][sg] = sum_a;
        s_m[1][sg] = max_b; s_l[1][sg] = sum_b;
    }
    uint o_base = lane * 4u;
    s_o[0][sg][o_base + 0u] = aa0; s_o[0][sg][o_base + 1u] = aa1;
    s_o[0][sg][o_base + 2u] = aa2; s_o[0][sg][o_base + 3u] = aa3;
    s_o[1][sg][o_base + 0u] = ab0; s_o[1][sg][o_base + 1u] = ab1;
    s_o[1][sg][o_base + 2u] = ab2; s_o[1][sg][o_base + 3u] = ab3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2u && (sg == 0u || h1_ok)) {
        uint hh = (sg == 0u) ? h0 : h1;
        ulong o_off = (sg == 0u) ? qa_off : qb_off;
        float sink_log2 = attn_sink[ulong(hh)] * LOG2E;
        float m0 = s_m[sg][0], m1 = s_m[sg][1], m2 = s_m[sg][2], m3 = s_m[sg][3];
        float l0 = s_l[sg][0], l1 = s_l[sg][1], l2 = s_l[sg][2], l3 = s_l[sg][3];
        float m_final = max(sink_log2, max(max(m0, m1), max(m2, m3)));
        float w0 = (l0 > 0.0f) ? exp2(m0 - m_final) : 0.0f;
        float w1 = (l1 > 0.0f) ? exp2(m1 - m_final) : 0.0f;
        float w2 = (l2 > 0.0f) ? exp2(m2 - m_final) : 0.0f;
        float w3 = (l3 > 0.0f) ? exp2(m3 - m_final) : 0.0f;
        float l_tot = l0 * w0 + l1 * w1 + l2 * w2 + l3 * w3;
        float denom = l_tot + exp2(sink_log2 - m_final);
        float inv_denom = (l_tot > 0.0f) ? (1.0f / denom) : 0.0f;
        float4 r0 = (s_o[sg][0][o_base + 0u] * w0 + s_o[sg][1][o_base + 0u] * w1 +
                     s_o[sg][2][o_base + 0u] * w2 + s_o[sg][3][o_base + 0u] * w3) * inv_denom;
        float4 r1 = (s_o[sg][0][o_base + 1u] * w0 + s_o[sg][1][o_base + 1u] * w1 +
                     s_o[sg][2][o_base + 1u] * w2 + s_o[sg][3][o_base + 1u] * w3) * inv_denom;
        float4 r2 = (s_o[sg][0][o_base + 2u] * w0 + s_o[sg][1][o_base + 2u] * w1 +
                     s_o[sg][2][o_base + 2u] * w2 + s_o[sg][3][o_base + 2u] * w3) * inv_denom;
        float4 r3 = (s_o[sg][0][o_base + 3u] * w0 + s_o[sg][1][o_base + 3u] * w1 +
                     s_o[sg][2][o_base + 3u] * w2 + s_o[sg][3][o_base + 3u] * w3) * inv_denom;
        if (p.inv_rope_dim > 0u) {
            uint rope_start = 512u - p.inv_rope_dim;
            uint d0 = lane * 16u;
            if (d0 + 16u > rope_start) {
                uint half_rope = p.inv_rope_dim >> 1u;
                ulong cs_off = ulong(pos_ids[t]) * ulong(half_rope);
                device const float* cr = cos_tbl + cs_off;
                device const float* sr = sin_tbl + cs_off;
                r0 = fast_inv_rope_f4(r0, d0 + 0u,  rope_start, cr, sr);
                r1 = fast_inv_rope_f4(r1, d0 + 4u,  rope_start, cr, sr);
                r2 = fast_inv_rope_f4(r2, d0 + 8u,  rope_start, cr, sr);
                r3 = fast_inv_rope_f4(r3, d0 + 12u, rope_start, cr, sr);
            }
        }
        *(device bfloat4*)(out + o_off + 0ul)  = bfloat4(r0);
        *(device bfloat4*)(out + o_off + 4ul)  = bfloat4(r1);
        *(device bfloat4*)(out + o_off + 8ul)  = bfloat4(r2);
        *(device bfloat4*)(out + o_off + 12ul) = bfloat4(r3);
    }
}

// Fast 1-Q-head 4-SG LUT-accelerated NVFP4 Direct Attention (for T == 1, 64 TGs!)
static inline void fast_attn_nvfp4_step_hd512(
    device const uchar* kv_q,
    device const uchar* kv_s,
    ulong kv_row,
    uint lane,
    half4 q0, half4 q1, half4 q2, half4 q3,
    thread float4& a0, thread float4& a1, thread float4& a2, thread float4& a3,
    thread float& max_score, thread float& sum_exp
) {
    float sc = FAST_E4M3_POS_F[kv_s[kv_row * 32ul + ulong(lane)] & 0x7Fu];
    uint2 wq = *(device const uint2*)(kv_q + kv_row * 256ul + ulong(lane) * 8ul);
    half4 v0 = half4(FAST_E2M1_PAIR_H2[wq.x & 255u], FAST_E2M1_PAIR_H2[(wq.x >> 8u) & 255u]);
    half4 v1 = half4(FAST_E2M1_PAIR_H2[(wq.x >> 16u) & 255u], FAST_E2M1_PAIR_H2[wq.x >> 24u]);
    half4 v2 = half4(FAST_E2M1_PAIR_H2[wq.y & 255u], FAST_E2M1_PAIR_H2[(wq.y >> 8u) & 255u]);
    half4 v3 = half4(FAST_E2M1_PAIR_H2[(wq.y >> 16u) & 255u], FAST_E2M1_PAIR_H2[wq.y >> 24u]);
    float pdot = (float(dot(q0, v0) + dot(q1, v1)) + float(dot(q2, v2) + dot(q3, v3))) * sc;
    float score = simd_sum(pdot);
    float new_max = max(max_score, score);
    float alpha = exp2(max_score - new_max);
    float prob = exp2(score - new_max);
    sum_exp = fma(sum_exp, alpha, prob);
    max_score = new_max;
    float ps = prob * sc;
    a0 = fma(float4(v0), float4(ps), a0 * alpha);
    a1 = fma(float4(v1), float4(ps), a1 * alpha);
    a2 = fma(float4(v2), float4(ps), a2 * alpha);
    a3 = fma(float4(v3), float4(ps), a3 * alpha);
}

static inline void fast_attn_nvfp4_step2_hd512(
    device const uchar* kv_q0, device const uchar* kv_s0, ulong row0,
    device const uchar* kv_q1, device const uchar* kv_s1, ulong row1,
    uint lane,
    half4 q0, half4 q1, half4 q2, half4 q3,
    thread float4& a0, thread float4& a1, thread float4& a2, thread float4& a3,
    thread float& max_score, thread float& sum_exp
) {
    float sc0 = FAST_E4M3_POS_F[kv_s0[row0 * 32ul + ulong(lane)] & 0x7Fu];
    float sc1 = FAST_E4M3_POS_F[kv_s1[row1 * 32ul + ulong(lane)] & 0x7Fu];
    uint2 wq0 = *(device const uint2*)(kv_q0 + row0 * 256ul + ulong(lane) * 8ul);
    uint2 wq1 = *(device const uint2*)(kv_q1 + row1 * 256ul + ulong(lane) * 8ul);

    half4 u0 = half4(FAST_E2M1_PAIR_H2[wq0.x & 255u], FAST_E2M1_PAIR_H2[(wq0.x >> 8u) & 255u]);
    half4 u1 = half4(FAST_E2M1_PAIR_H2[(wq0.x >> 16u) & 255u], FAST_E2M1_PAIR_H2[wq0.x >> 24u]);
    half4 u2 = half4(FAST_E2M1_PAIR_H2[wq0.y & 255u], FAST_E2M1_PAIR_H2[(wq0.y >> 8u) & 255u]);
    half4 u3 = half4(FAST_E2M1_PAIR_H2[(wq0.y >> 16u) & 255u], FAST_E2M1_PAIR_H2[wq0.y >> 24u]);

    half4 v0 = half4(FAST_E2M1_PAIR_H2[wq1.x & 255u], FAST_E2M1_PAIR_H2[(wq1.x >> 8u) & 255u]);
    half4 v1 = half4(FAST_E2M1_PAIR_H2[(wq1.x >> 16u) & 255u], FAST_E2M1_PAIR_H2[wq1.x >> 24u]);
    half4 v2 = half4(FAST_E2M1_PAIR_H2[wq1.y & 255u], FAST_E2M1_PAIR_H2[(wq1.y >> 8u) & 255u]);
    half4 v3 = half4(FAST_E2M1_PAIR_H2[(wq1.y >> 16u) & 255u], FAST_E2M1_PAIR_H2[wq1.y >> 24u]);

    float score0 = simd_sum((float(dot(q0, u0) + dot(q1, u1)) + float(dot(q2, u2) + dot(q3, u3))) * sc0);
    float score1 = simd_sum((float(dot(q0, v0) + dot(q1, v1)) + float(dot(q2, v2) + dot(q3, v3))) * sc1);
    float new_max = max(max_score, max(score0, score1));
    float alpha = exp2(max_score - new_max);
    float p0 = exp2(score0 - new_max);
    float p1 = exp2(score1 - new_max);
    sum_exp = fma(sum_exp, alpha, p0 + p1);
    max_score = new_max;
    float ps0 = p0 * sc0, ps1 = p1 * sc1;
    a0 = fma(float4(v0), float4(ps1), fma(float4(u0), float4(ps0), a0 * alpha));
    a1 = fma(float4(v1), float4(ps1), fma(float4(u1), float4(ps0), a1 * alpha));
    a2 = fma(float4(v2), float4(ps1), fma(float4(u2), float4(ps0), a2 * alpha));
    a3 = fma(float4(v3), float4(ps1), fma(float4(u3), float4(ps0), a3 * alpha));
}

kernel void dsv41_sparse_kv_attn_1q_lut_nvfp4_hd512(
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
    device const float* cos_tbl [[buffer(10)]],
    device const float* sin_tbl [[buffer(11)]],
    device const uint* pos_ids [[buffer(12)]],
    constant FastDirectAttnNvfp4Params& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float4 s_o[8][128];

    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.n_tokens) return;
    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.softmax_scale * LOG2E;
    ulong q_off = (ulong(t) * ulong(p.n_heads) + ulong(h)) * 512ul + ulong(lane) * 16ul;
    half4 q0 = half4(float4(*(device const bfloat4*)(q + q_off)) * scale_log2);
    half4 q1 = half4(float4(*(device const bfloat4*)(q + q_off + 4ul)) * scale_log2);
    half4 q2 = half4(float4(*(device const bfloat4*)(q + q_off + 8ul)) * scale_log2);
    half4 q3 = half4(float4(*(device const bfloat4*)(q + q_off + 12ul)) * scale_log2);

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float max_score = -1.0000000150474662e30f;
    float sum_exp = 0.0f;

    uint valid_t = min(p.start_pos + t + 1u, p.win);
    uint stride2 = n_sg << 1u;
    if (p.wrapped == 0u) {
        uint j = sg;
        for (; j + n_sg < valid_t; j += stride2) {
            fast_attn_nvfp4_step2_hd512(
                swa_q, swa_s, ulong(j), swa_q, swa_s, ulong(j + n_sg), lane,
                q0, q1, q2, q3, a0, a1, a2, a3, max_score, sum_exp
            );
        }
        if (j < valid_t) {
            fast_attn_nvfp4_step_hd512(swa_q, swa_s, ulong(j), lane, q0, q1, q2, q3,
                                       a0, a1, a2, a3, max_score, sum_exp);
        }
    } else {
        uint pos = p.start_pos + t;
        uint win_lo = (pos + 1u > p.win) ? (pos + 1u - p.win) : 0u;
        uint j = sg;
        for (; j + n_sg < valid_t; j += stride2) {
            uint p0 = win_lo + j;
            uint p1 = p0 + n_sg;
            bool n0 = (p0 >= p.start_pos), n1 = (p1 >= p.start_pos);
            ulong r0 = ulong(n0 ? (p0 - p.start_pos) : (p0 % p.win));
            ulong r1 = ulong(n1 ? (p1 - p.start_pos) : (p1 % p.win));
            fast_attn_nvfp4_step2_hd512(
                n0 ? new_q : swa_q, n0 ? new_s : swa_s, r0,
                n1 ? new_q : swa_q, n1 ? new_s : swa_s, r1, lane,
                q0, q1, q2, q3, a0, a1, a2, a3, max_score, sum_exp
            );
        }
        if (j < valid_t) {
            uint p0 = win_lo + j;
            bool is_n = (p0 >= p.start_pos);
            ulong r0 = ulong(is_n ? (p0 - p.start_pos) : (p0 % p.win));
            fast_attn_nvfp4_step_hd512(
                is_n ? new_q : swa_q, is_n ? new_s : swa_s, r0, lane,
                q0, q1, q2, q3, a0, a1, a2, a3, max_score, sum_exp
            );
        }
    }

    uint comp_limit = min(p.n_comp_slots, p.comp_len);
    if (comp_limit > 0u) {
        ulong tk_base = ulong(t) * ulong(p.n_comp_slots);
        uint k = sg;
        bool stopped = false;
        for (; k + n_sg < comp_limit; k += stride2) {
            int i0 = active_topk[tk_base + ulong(k)];
            if (i0 < 0) { stopped = true; break; }
            int i1 = active_topk[tk_base + ulong(k + n_sg)];
            if (i1 >= 0 && uint(i0) < p.comp_len && uint(i1) < p.comp_len) {
                fast_attn_nvfp4_step2_hd512(
                    comp_q, comp_s, ulong(uint(i0)), comp_q, comp_s, ulong(uint(i1)), lane,
                    q0, q1, q2, q3, a0, a1, a2, a3, max_score, sum_exp
                );
            } else {
                if (uint(i0) < p.comp_len) {
                    fast_attn_nvfp4_step_hd512(
                        comp_q, comp_s, ulong(uint(i0)), lane,
                        q0, q1, q2, q3, a0, a1, a2, a3, max_score, sum_exp
                    );
                }
                if (i1 < 0) { stopped = true; break; }
                if (uint(i1) < p.comp_len) {
                    fast_attn_nvfp4_step_hd512(
                        comp_q, comp_s, ulong(uint(i1)), lane,
                        q0, q1, q2, q3, a0, a1, a2, a3, max_score, sum_exp
                    );
                }
            }
        }
        if (!stopped && k < comp_limit) {
            int idx = active_topk[tk_base + ulong(k)];
            if (idx >= 0 && uint(idx) < p.comp_len) {
                fast_attn_nvfp4_step_hd512(comp_q, comp_s, ulong(uint(idx)), lane, q0, q1, q2, q3,
                                           a0, a1, a2, a3, max_score, sum_exp);
            }
        }
    }

    if (lane == 0u) {
        s_m[sg] = max_score;
        s_l[sg] = sum_exp;
    }
    uint o_base = lane * 4u;
    s_o[sg][o_base + 0u] = a0;
    s_o[sg][o_base + 1u] = a1;
    s_o[sg][o_base + 2u] = a2;
    s_o[sg][o_base + 3u] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float sink_log2 = attn_sink[ulong(h)] * LOG2E;
        float m_final = sink_log2;
        for (uint s = 0u; s < n_sg; ++s) {
            m_final = max(m_final, s_m[s]);
        }
        float l_tot = 0.0f;
        float4 r0 = float4(0.0f), r1 = float4(0.0f), r2 = float4(0.0f), r3 = float4(0.0f);
        for (uint s = 0u; s < n_sg; ++s) {
            float ls = s_l[s];
            if (ls > 0.0f) {
                float ws = exp2(s_m[s] - m_final);
                l_tot = fma(ls, ws, l_tot);
                r0 = fma(s_o[s][o_base + 0u], float4(ws), r0);
                r1 = fma(s_o[s][o_base + 1u], float4(ws), r1);
                r2 = fma(s_o[s][o_base + 2u], float4(ws), r2);
                r3 = fma(s_o[s][o_base + 3u], float4(ws), r3);
            }
        }
        float denom = l_tot + exp2(sink_log2 - m_final);
        float inv_denom = (l_tot > 0.0f) ? (1.0f / denom) : 0.0f;
        r0 *= inv_denom;
        r1 *= inv_denom;
        r2 *= inv_denom;
        r3 *= inv_denom;
        if (p.inv_rope_dim > 0u) {
            uint rope_start = 512u - p.inv_rope_dim;
            uint d0 = lane * 16u;
            if (d0 + 16u > rope_start) {
                uint half_rope = p.inv_rope_dim >> 1u;
                ulong cs_off = ulong(pos_ids[t]) * ulong(half_rope);
                device const float* cr = cos_tbl + cs_off;
                device const float* sr = sin_tbl + cs_off;
                r0 = fast_inv_rope_f4(r0, d0 + 0u,  rope_start, cr, sr);
                r1 = fast_inv_rope_f4(r1, d0 + 4u,  rope_start, cr, sr);
                r2 = fast_inv_rope_f4(r2, d0 + 8u,  rope_start, cr, sr);
                r3 = fast_inv_rope_f4(r3, d0 + 12u, rope_start, cr, sr);
            }
        }
        *(device bfloat4*)(out + q_off + 0ul)  = bfloat4(r0);
        *(device bfloat4*)(out + q_off + 4ul)  = bfloat4(r1);
        *(device bfloat4*)(out + q_off + 8ul)  = bfloat4(r2);
        *(device bfloat4*)(out + q_off + 12ul) = bfloat4(r3);
    }
}

#if __METAL_VERSION__ >= 400
// Metal 4 Neural Accelerator 32Q MQA Shared-KV NVFP4 FlashAttention (hd == 512, T >= 16).
// Dequants each BKV=16 KV block ONCE into 16 KiB `s_kv` and shares it across 32 Q heads
// for BOTH Q@K^T (BK=128) and P@V via 8-SG (256-thread) MPP matmul2d (16x fewer KV reads!).
kernel void dsv41_sparse_kv_attn_32q_m4_nvfp4_hd512(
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
    device const float* cos_tbl [[buffer(10)]],
    device const float* sin_tbl [[buffer(11)]],
    device const uint* pos_ids [[buffer(12)]],
    constant FastDirectAttnNvfp4Params& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BQ = 32u;
    constexpr uint BKV = 16u;
    uint h0 = tgid.x * BQ;
    uint t = tgid.y;
    if (h0 >= p.n_heads || t >= p.n_tokens) return;

    threadgroup half s_kv[BKV * 512];
    threadgroup float s_s[BQ * BKV];
    threadgroup half s_p[BQ * BKV];
    threadgroup float s_m[BQ];
    threadgroup float s_l[BQ];
    threadgroup float s_alpha[BQ];
    threadgroup int s_row[BKV];
    threadgroup uint s_any_valid;

    if (tid < BQ) {
        s_m[tid] = -1.0000000150474662e30f;
        s_l[tid] = 0.0f;
    }

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BQ, BKV, 128, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BQ, 64, BKV, false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto tQ0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(q) + (ulong(t) * ulong(p.n_heads) + ulong(h0)) * 512ul,
        dextents<int, 2>(512, int(min(BQ, p.n_heads - h0)))
    );
    auto tK_full = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        s_kv, dextents<int, 2>(512, int(BKV))
    );
    auto tP = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        s_p, dextents<int, 2>(int(BKV), int(BQ))
    );

    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tK_full.slice(0, 0)), float>();
    auto o1 = o0; auto o2 = o0; auto o3 = o0;
    auto o4 = o0; auto o5 = o0; auto o6 = o0; auto o7 = o0;
    #pragma clang loop unroll(full)
    for (int i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
            o4[i] = 0.0f; o5[i] = 0.0f; o6[i] = 0.0f; o7[i] = 0.0f;
        }
    }

    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.softmax_scale * LOG2E;

    // Phase 1: SWA window [0..valid_t)
    uint valid_t = min(p.start_pos + t + 1u, p.win);
    uint pos = p.start_pos + t;
    uint win_lo = (pos + 1u > p.win) ? (pos + 1u - p.win) : 0u;
    for (uint k0 = 0u; k0 < valid_t; k0 += BKV) {
        uint kb = min(BKV, valid_t - k0);
        for (uint blk = tid; blk < BKV * 32u; blk += 256u) {
            uint r = blk >> 5u;
            uint b = blk & 31u;
            threadgroup half4* dst = (threadgroup half4*)(&s_kv[r * 512u + b * 16u]);
            if (r < kb) {
                device const uchar* kq_ptr = swa_q;
                device const uchar* ks_ptr = swa_s;
                ulong kv_row;
                if (p.wrapped == 0u) {
                    kv_row = ulong(k0 + r);
                } else {
                    uint pr = win_lo + k0 + r;
                    bool is_n = (pr >= p.start_pos);
                    kq_ptr = is_n ? new_q : swa_q;
                    ks_ptr = is_n ? new_s : swa_s;
                    kv_row = ulong(is_n ? (pr - p.start_pos) : (pr % p.win));
                }
                half sc = half(FAST_E4M3_POS_F[ks_ptr[kv_row * 32ul + ulong(b)] & 0x7Fu]);
                uint2 wq = *(device const uint2*)(kq_ptr + kv_row * 256ul + ulong(b) * 8ul);
                dst[0] = half4(FAST_E2M1_PAIR_H2[wq.x & 255u], FAST_E2M1_PAIR_H2[(wq.x >> 8u) & 255u]) * sc;
                dst[1] = half4(FAST_E2M1_PAIR_H2[(wq.x >> 16u) & 255u], FAST_E2M1_PAIR_H2[wq.x >> 24u]) * sc;
                dst[2] = half4(FAST_E2M1_PAIR_H2[wq.y & 255u], FAST_E2M1_PAIR_H2[(wq.y >> 8u) & 255u]) * sc;
                dst[3] = half4(FAST_E2M1_PAIR_H2[(wq.y >> 16u) & 255u], FAST_E2M1_PAIR_H2[wq.y >> 24u]) * sc;
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cs = op_qk.template get_destination_cooperative_tensor<decltype(tQ0.slice(0, 0)), decltype(tK_full.slice(0, 0)), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cs.get_capacity(); ++i) if (cs.is_valid_element(i)) cs[i] = 0.0f;
        #pragma unroll
        for (int d0 = 0; d0 < 512; d0 += 128) {
            auto tQ = tQ0.slice(d0, 0);
            auto tK = tK_full.slice(d0, 0);
            op_qk.run(tQ, tK, cs);
        }
        auto tS = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(s_s, dextents<int, 2>(int(BKV), int(BQ)));
        cs.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < BQ) {
            float m_old = s_m[tid];
            float l_old = s_l[tid];
            float m_blk = m_old;
            for (uint j = 0u; j < kb; ++j) {
                m_blk = max(m_blk, s_s[tid * BKV + j] * scale_log2);
            }
            float alpha = (l_old > 0.0f) ? exp2(m_old - m_blk) : 0.0f;
            float l_new = l_old * alpha;
            for (uint j = 0u; j < BKV; ++j) {
                float w = (j < kb) ? exp2(s_s[tid * BKV + j] * scale_log2 - m_blk) : 0.0f;
                s_p[tid * BKV + j] = half(w);
                l_new += w;
            }
            s_m[tid] = m_blk;
            s_l[tid] = l_new;
            s_alpha[tid] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                auto idx = o0.get_multidimensional_index(i);
                float a = s_alpha[uint(idx[1])];
                o0[i] *= a; o1[i] *= a; o2[i] *= a; o3[i] *= a;
                o4[i] *= a; o5[i] *= a; o6[i] *= a; o7[i] *= a;
            }
        }
        { auto tV = tK_full.slice(0,   0); op_pv.run(tP, tV, o0); }
        { auto tV = tK_full.slice(64,  0); op_pv.run(tP, tV, o1); }
        { auto tV = tK_full.slice(128, 0); op_pv.run(tP, tV, o2); }
        { auto tV = tK_full.slice(192, 0); op_pv.run(tP, tV, o3); }
        { auto tV = tK_full.slice(256, 0); op_pv.run(tP, tV, o4); }
        { auto tV = tK_full.slice(320, 0); op_pv.run(tP, tV, o5); }
        { auto tV = tK_full.slice(384, 0); op_pv.run(tP, tV, o6); }
        { auto tV = tK_full.slice(448, 0); op_pv.run(tP, tV, o7); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 2: Compressed KV `active_topk` [0..comp_limit)
    uint comp_limit = min(p.n_comp_slots, p.comp_len);
    if (comp_limit > 0u) {
        ulong tk_base = ulong(t) * ulong(p.n_comp_slots);
        for (uint k0 = 0u; k0 < comp_limit; k0 += BKV) {
            if (tid < 32u) {
                uint ki = k0 + tid;
                int idx = (tid < BKV && ki < comp_limit) ? active_topk[tk_base + ulong(ki)] : -1;
                int v_row = (idx >= 0 && uint(idx) < p.comp_len) ? idx : -1;
                if (tid < BKV) s_row[tid] = v_row;
                uint any = simd_or(v_row >= 0 ? 1u : 0u);
                if (tid == 0u) s_any_valid = any;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s_any_valid == 0u) break;

            for (uint blk = tid; blk < BKV * 32u; blk += 256u) {
                uint r = blk >> 5u;
                uint b = blk & 31u;
                threadgroup half4* dst = (threadgroup half4*)(&s_kv[r * 512u + b * 16u]);
                int row_i = s_row[r];
                if (row_i >= 0) {
                    ulong kv_row = ulong(uint(row_i));
                    half sc = half(FAST_E4M3_POS_F[comp_s[kv_row * 32ul + ulong(b)] & 0x7Fu]);
                    uint2 wq = *(device const uint2*)(comp_q + kv_row * 256ul + ulong(b) * 8ul);
                    dst[0] = half4(FAST_E2M1_PAIR_H2[wq.x & 255u], FAST_E2M1_PAIR_H2[(wq.x >> 8u) & 255u]) * sc;
                    dst[1] = half4(FAST_E2M1_PAIR_H2[(wq.x >> 16u) & 255u], FAST_E2M1_PAIR_H2[wq.x >> 24u]) * sc;
                    dst[2] = half4(FAST_E2M1_PAIR_H2[wq.y & 255u], FAST_E2M1_PAIR_H2[(wq.y >> 8u) & 255u]) * sc;
                    dst[3] = half4(FAST_E2M1_PAIR_H2[(wq.y >> 16u) & 255u], FAST_E2M1_PAIR_H2[wq.y >> 24u]) * sc;
                } else {
                    dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                    dst[2] = half4(0.0h); dst[3] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto cs = op_qk.template get_destination_cooperative_tensor<decltype(tQ0.slice(0, 0)), decltype(tK_full.slice(0, 0)), float>();
            #pragma clang loop unroll(full)
            for (int i = 0; i < cs.get_capacity(); ++i) if (cs.is_valid_element(i)) cs[i] = 0.0f;
            #pragma unroll
            for (int d0 = 0; d0 < 512; d0 += 128) {
                auto tQ = tQ0.slice(d0, 0);
                auto tK = tK_full.slice(d0, 0);
                op_qk.run(tQ, tK, cs);
            }
            auto tS = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(s_s, dextents<int, 2>(int(BKV), int(BQ)));
            cs.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < BQ) {
                float m_old = s_m[tid];
                float l_old = s_l[tid];
                float m_blk = m_old;
                for (uint j = 0u; j < BKV; ++j) {
                    if (s_row[j] >= 0) {
                        m_blk = max(m_blk, s_s[tid * BKV + j] * scale_log2);
                    }
                }
                float alpha = (l_old > 0.0f) ? exp2(m_old - m_blk) : 0.0f;
                float l_new = l_old * alpha;
                for (uint j = 0u; j < BKV; ++j) {
                    float w = (s_row[j] >= 0) ? exp2(s_s[tid * BKV + j] * scale_log2 - m_blk) : 0.0f;
                    s_p[tid * BKV + j] = half(w);
                    l_new += w;
                }
                s_m[tid] = m_blk;
                s_l[tid] = l_new;
                s_alpha[tid] = alpha;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (int i = 0; i < o0.get_capacity(); ++i) {
                if (o0.is_valid_element(i)) {
                    auto idx = o0.get_multidimensional_index(i);
                    float a = s_alpha[uint(idx[1])];
                    o0[i] *= a; o1[i] *= a; o2[i] *= a; o3[i] *= a;
                    o4[i] *= a; o5[i] *= a; o6[i] *= a; o7[i] *= a;
                }
            }
            { auto tV = tK_full.slice(0,   0); op_pv.run(tP, tV, o0); }
            { auto tV = tK_full.slice(64,  0); op_pv.run(tP, tV, o1); }
            { auto tV = tK_full.slice(128, 0); op_pv.run(tP, tV, o2); }
            { auto tV = tK_full.slice(192, 0); op_pv.run(tP, tV, o3); }
            { auto tV = tK_full.slice(256, 0); op_pv.run(tP, tV, o4); }
            { auto tV = tK_full.slice(320, 0); op_pv.run(tP, tV, o5); }
            { auto tV = tK_full.slice(384, 0); op_pv.run(tP, tV, o6); }
            { auto tV = tK_full.slice(448, 0); op_pv.run(tP, tV, o7); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < BQ && (h0 + tid) < p.n_heads) {
        float sk = attn_sink[ulong(h0 + tid)] * LOG2E;
        float m = s_m[tid];
        float l = s_l[tid];
        float m_fin = max(m, sk);
        float wm = (l > 0.0f) ? exp2(m - m_fin) : 0.0f;
        float denom = l * wm + exp2(sk - m_fin);
        s_alpha[tid] = (l > 0.0f) ? (wm / denom) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong out_base = (ulong(t) * ulong(p.n_heads) + ulong(h0)) * 512ul;
    #define FAST_M4_STORE_TILE(ot, d_off) \
        do { \
            for (int i = 0; i < (ot).get_capacity(); ++i) { \
                if ((ot).is_valid_element(i)) { \
                    auto idx = (ot).get_multidimensional_index(i); \
                    uint lh = uint(idx[1]); \
                    uint ld = (d_off) + uint(idx[0]); \
                    if (h0 + lh < p.n_heads) { \
                        out[out_base + ulong(lh) * 512ul + ulong(ld)] = bfloat((ot)[i] * s_alpha[lh]); \
                    } \
                } \
            } \
        } while (0)
    FAST_M4_STORE_TILE(o0, 0u);
    FAST_M4_STORE_TILE(o1, 64u);
    FAST_M4_STORE_TILE(o2, 128u); FAST_M4_STORE_TILE(o3, 192u);
    FAST_M4_STORE_TILE(o4, 256u); FAST_M4_STORE_TILE(o5, 320u);
    FAST_M4_STORE_TILE(o6, 384u);
    if (p.inv_rope_dim > 0u && p.inv_rope_dim <= 64u) {
        threadgroup float* s_o7 = (threadgroup float*)s_kv;
        auto tO7 = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(s_o7, dextents<int, 2>(64, int(BQ)));
        o7.store(tO7);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint rope_start = 512u - p.inv_rope_dim;
        uint half_rope = p.inv_rope_dim >> 1u;
        ulong cs_off = ulong(pos_ids[t]) * ulong(half_rope);
        device const float* cr = cos_tbl + cs_off;
        device const float* sr = sin_tbl + cs_off;
        // Tail tile d = 448..512 (32 heads x 32 pairs = 1024 pairs across 256 threads).
        for (uint pidx = tid; pidx < BQ * 32u; pidx += 256u) {
            uint lh = pidx >> 5u;
            uint pair = pidx & 31u;
            if (h0 + lh < p.n_heads) {
                float al = s_alpha[lh];
                float a = s_o7[lh * 64u + pair * 2u] * al;
                float b = s_o7[lh * 64u + pair * 2u + 1u] * al;
                uint d_abs = 448u + pair * 2u;
                if (d_abs >= rope_start) {
                    uint rp = (d_abs - rope_start) >> 1u;
                    float c = cr[rp], s = sr[rp];
                    float ra = fma(a, c, b * s);
                    float rb = fma(-a, s, b * c);
                    a = ra; b = rb;
                }
                ulong dst_off = out_base + ulong(lh) * 512ul + ulong(d_abs);
                out[dst_off]      = bfloat(a);
                out[dst_off + 1u] = bfloat(b);
            }
        }
    } else {
        FAST_M4_STORE_TILE(o7, 448u);
    }
    #undef FAST_M4_STORE_TILE
}
#endif
";

#[repr(C)]
#[derive(Clone, Copy)]
struct FastRouterTopkCsrParams {
    n_tokens: u32,
    num_experts: u32,
    top_k: u32,
    scoring_mode: u32,
    has_bias: u32,
    renorm: u32,
    routed_scaling_factor: f32,
    emit_csr_t1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FastCsrGroupParams {
    total_slots: u32,
    num_experts: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FastMhcPreRmsParams {
    rows: u32,
    hc: u32,
    dim: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FastIndexerScoreParams {
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    kv_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FastTopkParams {
    n_rows: u32,
    len: u32,
    score_stride: u32,
    top_k: u32,
    index_offset: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FastDirectAttnNvfp4Params {
    n_tokens: u32,
    n_heads: u32,
    start_pos: u32,
    win: u32,
    n_comp_slots: u32,
    comp_len: u32,
    wrapped: u32,
    softmax_scale: f32,
    inv_rope_dim: u32,
}

pub(super) struct Dsv41MetalFastOps {
    _lib: MetalLibrary,
    moe_router_topk_csr_f32: MetalPipeline,
    moe_csr_group_u32: MetalPipeline,
    mhc_pre_rmsnorm_bf16: MetalPipeline,
    indexer_score_hd128_bf16: MetalPipeline,
    topk_f32_i32_fast: MetalPipeline,
    sparse_kv_attn_2q_lut_nvfp4_hd512: MetalPipeline,
    sparse_kv_attn_1q_lut_nvfp4_hd512: MetalPipeline,
    sparse_kv_attn_32q_m4_nvfp4_hd512: Option<MetalPipeline>,
}

impl Dsv41MetalFastOps {
    pub(super) fn compile(dev: &MetalDevice) -> Result<Self> {
        let lib = dev.compile_source(FAST_OPS_MSL)?;
        let sparse_kv_attn_32q_m4_nvfp4_hd512 = if lib.is_metal4() {
            Some(dev.create_pipeline(&lib, "dsv41_sparse_kv_attn_32q_m4_nvfp4_hd512")?)
        } else {
            None
        };
        Ok(Self {
            moe_router_topk_csr_f32: dev.create_pipeline(&lib, "dsv41_moe_router_topk_csr_f32")?,
            moe_csr_group_u32: dev.create_pipeline(&lib, "dsv41_moe_csr_group_u32")?,
            mhc_pre_rmsnorm_bf16: dev.create_pipeline(&lib, "dsv41_mhc_pre_rmsnorm_bf16")?,
            indexer_score_hd128_bf16: dev
                .create_pipeline(&lib, "dsv41_indexer_score_hd128_bf16")?,
            topk_f32_i32_fast: dev.create_pipeline(&lib, "dsv41_topk_f32_i32_fast")?,
            sparse_kv_attn_2q_lut_nvfp4_hd512: dev
                .create_pipeline(&lib, "dsv41_sparse_kv_attn_2q_lut_nvfp4_hd512")?,
            sparse_kv_attn_1q_lut_nvfp4_hd512: dev
                .create_pipeline(&lib, "dsv41_sparse_kv_attn_1q_lut_nvfp4_hd512")?,
            sparse_kv_attn_32q_m4_nvfp4_hd512,
            _lib: lib,
        })
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn moe_router_topk_csr_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        logits: (&MetalBuffer, u64),
        bias: (&MetalBuffer, u64),
        topk_ids: (&MetalBuffer, u64),
        topk_weights: (&MetalBuffer, u64),
        unique_expert_ids: (&MetalBuffer, u64),
        csr_offsets: (&MetalBuffer, u64),
        sorted_tok_slot: (&MetalBuffer, u64),
        num_unique_out: (&MetalBuffer, u64),
        n_tokens: usize,
        num_experts: usize,
        top_k: usize,
        scoring_mode: u32,
        renorm: bool,
        routed_scaling_factor: f32,
        emit_csr_t1: bool,
    ) {
        if n_tokens == 0 || top_k == 0 {
            return;
        }
        cmd.dispatch(
            &self.moe_router_topk_csr_f32,
            (n_tokens as u32, 1, 1),
            (256, 1, 1),
            &[
                logits,
                bias,
                topk_ids,
                topk_weights,
                unique_expert_ids,
                csr_offsets,
                sorted_tok_slot,
                num_unique_out,
            ],
            Some(&FastRouterTopkCsrParams {
                n_tokens: n_tokens as u32,
                num_experts: num_experts as u32,
                top_k: top_k as u32,
                scoring_mode,
                has_bias: 1,
                renorm: u32::from(renorm),
                routed_scaling_factor,
                emit_csr_t1: u32::from(emit_csr_t1),
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn moe_csr_group_u32(
        &self,
        cmd: &mut MetalCmdEncoder,
        topk_ids: (&MetalBuffer, u64),
        unique_expert_ids: (&MetalBuffer, u64),
        csr_offsets: (&MetalBuffer, u64),
        sorted_tok_slot: (&MetalBuffer, u64),
        num_unique_out: (&MetalBuffer, u64),
        total_slots: usize,
        num_experts: usize,
    ) {
        cmd.dispatch(
            &self.moe_csr_group_u32,
            (1, 1, 1),
            (256, 1, 1),
            &[
                topk_ids,
                unique_expert_ids,
                csr_offsets,
                sorted_tok_slot,
                num_unique_out,
            ],
            Some(&FastCsrGroupParams {
                total_slots: total_slots as u32,
                num_experts: num_experts as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn mhc_pre_rmsnorm_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: (&MetalBuffer, u64),
        pre: (&MetalBuffer, u64),
        norm_w: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        n_tokens: usize,
        num_streams: usize,
        dim: usize,
        eps: f32,
    ) {
        if n_tokens == 0 {
            return;
        }
        cmd.dispatch(
            &self.mhc_pre_rmsnorm_bf16,
            (n_tokens as u32, 1, 1),
            (1024, 1, 1),
            &[x, pre, norm_w, y],
            Some(&FastMhcPreRmsParams {
                rows: n_tokens as u32,
                hc: num_streams as u32,
                dim: dim as u32,
                eps,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn indexer_score_hd128_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        q: (&MetalBuffer, u64),
        k: (&MetalBuffer, u64),
        weights: (&MetalBuffer, u64),
        scores_out: (&MetalBuffer, u64),
        n_tokens: usize,
        n_heads: usize,
        kv_len: usize,
    ) {
        if n_tokens == 0 || kv_len == 0 {
            return;
        }
        cmd.dispatch(
            &self.indexer_score_hd128_bf16,
            ((kv_len as u32).div_ceil(4), n_tokens as u32, 1),
            (128, 1, 1),
            &[q, k, weights, scores_out],
            Some(&FastIndexerScoreParams {
                n_tokens: n_tokens as u32,
                n_heads: n_heads as u32,
                head_dim: 128,
                kv_len: kv_len as u32,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn topk_f32_i32_fast(
        &self,
        cmd: &mut MetalCmdEncoder,
        scores: (&MetalBuffer, u64),
        topk_out: (&MetalBuffer, u64),
        n_rows: usize,
        len: usize,
        score_stride: usize,
        top_k: usize,
        index_offset: i32,
    ) {
        if n_rows == 0 || top_k == 0 {
            return;
        }
        cmd.dispatch(
            &self.topk_f32_i32_fast,
            (n_rows as u32, 1, 1),
            (256, 1, 1),
            &[scores, topk_out],
            Some(&FastTopkParams {
                n_rows: n_rows as u32,
                len: len as u32,
                score_stride: score_stride as u32,
                top_k: top_k as u32,
                index_offset,
            }),
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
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
        batch_hint: usize,
    ) {
        self.sparse_kv_attn_direct_nvfp4_hd512_rope(
            cmd,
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
            q,
            q,
            q,
            n_tokens,
            n_heads,
            start_pos,
            win,
            n_comp_slots,
            comp_len,
            wrapped,
            softmax_scale,
            0,
            batch_hint,
        );
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn sparse_kv_attn_direct_nvfp4_hd512_rope(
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
        cos_tbl: (&MetalBuffer, u64),
        sin_tbl: (&MetalBuffer, u64),
        pos_ids: (&MetalBuffer, u64),
        n_tokens: usize,
        n_heads: usize,
        start_pos: usize,
        win: usize,
        n_comp_slots: usize,
        comp_len: usize,
        wrapped: bool,
        softmax_scale: f32,
        inv_rope_dim: usize,
        batch_hint: usize,
    ) {
        if n_tokens == 0 || n_heads == 0 {
            return;
        }
        let params = FastDirectAttnNvfp4Params {
            n_tokens: n_tokens as u32,
            n_heads: n_heads as u32,
            start_pos: start_pos as u32,
            win: win as u32,
            n_comp_slots: n_comp_slots as u32,
            comp_len: comp_len as u32,
            wrapped: u32::from(wrapped),
            softmax_scale,
            inv_rope_dim: inv_rope_dim as u32,
        };
        let bufs = [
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
            cos_tbl,
            sin_tbl,
            pos_ids,
        ];
        // Metal 4 Neural Accelerator 32Q shared-KV FlashAttention (16x KV reuse) for prefill/batch
        // (`eff_tokens >= 16`); 2-Q-head scalar (`eff_tokens >= 2`); 1-Q-head scalar (`T == 1`).
        let eff_tokens = n_tokens.max(batch_hint);
        if (n_tokens >= 16 || batch_hint >= 32)
            && n_heads >= 32
            && n_heads.is_multiple_of(32)
            && let Some(ref pso) = self.sparse_kv_attn_32q_m4_nvfp4_hd512
        {
            cmd.dispatch(
                pso,
                ((n_heads as u32) / 32, n_tokens as u32, 1),
                (256, 1, 1),
                &bufs,
                Some(&params),
            );
        } else if eff_tokens >= 2 && n_heads.is_multiple_of(2) {
            cmd.dispatch(
                &self.sparse_kv_attn_2q_lut_nvfp4_hd512,
                ((n_heads as u32) / 2, n_tokens as u32, 1),
                (128, 1, 1),
                &bufs,
                Some(&params),
            );
        } else {
            let tg_x: u32 = if start_pos + n_tokens >= 128 {
                256
            } else {
                128
            };
            cmd.dispatch(
                &self.sparse_kv_attn_1q_lut_nvfp4_hd512,
                (n_heads as u32, n_tokens as u32, 1),
                (tg_x, 1, 1),
                &bufs,
                Some(&params),
            );
        }
    }
}
