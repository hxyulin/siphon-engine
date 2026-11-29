// PDL-native fused & low-latency B=1 decode kernels for Inkling 2 Mini on Blackwell (sm_120a)
// and Ada (sm_89).
//
// Preserves full Blackwell Programmatic Dependent Launch (PDL) overlap and concurrent
// side-stream `prefetch_l2_paced` while slashing per-visit latency across all 48 visits:
//   1. `depth_gate_mlp_zerogather_fp8_2304` & `depth_gate_pre_zerogather_fp8_2304` (16-CTA
//      cluster on GB202, global mailbox fallback on non-GB202 / sm_89; 288 threads/CTA, 0 spills):
//      Eliminates the 512-store `gather` DSMEM hop + `gather_barrier` + explicit `conv_state`
//      cluster barrier, swizzles `x_down` SMEM bank-conflict-free via warp-pair shuffles, and
//      pre-converts FP8 gate weights to F16x2 before `pdl_wait()`.
//   2. `depth_attn_c4_{pre,conv}_2304` (4-CTA cluster, 160 threads/CTA on sm_120a) and
//      `depth_attn_c1_{pre,conv}_2304` (1-CTA, 576 threads/CTA, zero mailboxes on sm_89):
//      Replaces the 1-CTA 288-thread `depth_attention_step_2304` bottleneck across all 48
//      single-row visits (23 pre-attn + 24 post-attn conv+residual+DA + 1 final) with high
//      parallel L2 bandwidth, low register pressure, and Blackwell-tuned PDL ordering (`wait`
//      before `trigger` on pre-attn so side-stream `prefetch_l2_paced` is never starved;
//      `trigger` before `wait` on post-attn conv for full `moe_router_step_2304` preload).
//   3. `decode_step_wg3_split_{bf16,fp8,fp4,fp4_g32}` (3 warp-groups x 4 warps = 384 threads,
//      1 warp-group per query head, 0 spills):
//      Cuts per-thread register pressure from ~236-245 to ~158-164 regs, runs 3x parallel head
//      split-K combine with per-WG constant barriers (`bar.sync 1/2/3, 128`), uses compact
//      dead-CTA-free split grids (32 CTAs for `pos < 256`, 128 CTAs 1-wave for sliding
//      windows), tight partial-tile score/V bounds, and a zero-`cp.async` `n == 1` fast path.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cfloat>
#include <climits>
#include <cstdint>

#include "arch.cuh"
#include "cluster_sm89.cuh"
#include "conv_step.cuh"
#include "pdl.cuh"

namespace mega {

constexpr int kHidden = 2304;
constexpr int kDaBlocks = 5;
constexpr int kDaPartial = kDaBlocks;

constexpr int kGateCluster = 16;
constexpr int kGateThreads = 288;
constexpr int kGateWarps = 9;
constexpr int kGateRank = 64;
constexpr int kGateHalves = 2;
constexpr int kGateBlocks = kGateCluster * kGateHalves;       // 32
constexpr int kGateRowsPerRank = kGateRank / kGateCluster;    // 4
constexpr int kLanesPerRow = 4;
constexpr int kRowsPerWarp = 32 / kLanesPerRow;               // 8
constexpr int kGateRowsPerBlock = kGateWarps * kRowsPerWarp;  // 72
constexpr int kGateSteps = kGateRank / (4 * kLanesPerRow);    // 4
constexpr int kChPerBlock = kHidden / kGateCluster;           // 144

constexpr float kShortConvDivisor = static_cast<float>(2.23606797749979);

__device__ __forceinline__ float fadd(float a, float b) {
#if SIPHON_FAST_MATH
    return a + b;
#else
    float r;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#endif
}

__device__ __forceinline__ float fsub(float a, float b) {
#if SIPHON_FAST_MATH
    return a - b;
#else
    float r;
    asm("sub.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#endif
}

__device__ __forceinline__ float fmul(float a, float b) {
#if SIPHON_FAST_MATH
    return a * b;
#else
    float r;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#endif
}

__device__ __forceinline__ float ffma(float a, float b, float c) {
    float r;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

__device__ __forceinline__ float round_to_bf16(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

__device__ __forceinline__ float div_short_conv(float x) {
    const float r = 1.f / kShortConvDivisor;
    const float q = __fmul_rn(x, r);
    return copysignf(fmaf(fmaf(-q, kShortConvDivisor, x), r, q), x);
}

__device__ __forceinline__ float inv_rms_f32(float sum_squares, float eps) {
#if SIPHON_FAST_MATH
    return rsqrtf(sum_squares / static_cast<float>(kHidden) + eps);
#else
    return 1.f / sqrtf(sum_squares / static_cast<float>(kHidden) + eps);
#endif
}

__device__ __forceinline__ float fast_exp(float x) {
#if SIPHON_FAST_MATH
    return __expf(x);
#else
    return exp2f(__fmul_rn(x, 1.4426950408889634f));
#endif
}

__device__ __forceinline__ void prefetch_l2(const void* p) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_transpose_sum8_exact(float (&v)[8]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] += __shfl_xor_sync(0xffffffffu, v[k], 16);
        v[k] += __shfl_xor_sync(0xffffffffu, v[k], 8);
    }
#pragma unroll
    for (int half = 4; half >= 1; half /= 2) {
        const bool upper = (lane & half) != 0;
#pragma unroll
        for (int k = 0; k < half; ++k) {
            const float send = upper ? v[k] : v[k + half];
            const float keep = upper ? v[k + half] : v[k];
            v[k] = keep + __shfl_xor_sync(0xffffffffu, send, half);
        }
    }
    return v[0];
}

__device__ __forceinline__ float warp_transpose_sum32_exact(float (&v)[32]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int half = 16; half >= 1; half /= 2) {
        const bool upper = (lane & half) != 0;
#pragma unroll
        for (int k = 0; k < half; ++k) {
            const float send = upper ? v[k] : v[k + half];
            const float keep = upper ? v[k + half] : v[k];
            v[k] = keep + __shfl_xor_sync(0xffffffffu, send, half);
        }
    }
    return v[0];
}

#if !SIPHON_SM89
__device__ __forceinline__ uint32_t cluster_rank() {
    uint32_t r;
    asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}
#endif

__device__ __forceinline__ uint32_t gate_cluster_rank() {
#if SIPHON_CLUSTER16
    return cluster_rank();
#else
    return blockIdx.x % kGateCluster;
#endif
}

#if !SIPHON_CLUSTER16
// Per-block mailboxes for depth_gate_zerogather_fp8_run on non-GB202 Blackwell dies & sm_89
// (3 gates x 16 blocks, 24 KiB covers the full ~21.4 KiB static SMEM frame).
__device__ sm89::Mailboxes<3 * kGateCluster, 24576> mega_gate_mail;
#endif

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

#if !SIPHON_SM89
__device__ __forceinline__ uint32_t cluster_addr(uint32_t addr, uint32_t rank) {
    uint32_t out;
    asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(out) : "r"(addr), "r"(rank));
    return out;
}

__device__ __forceinline__ void mbarrier_expect(uint32_t barrier, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(barrier), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity0(uint32_t barrier) {
    asm volatile(
        "{\n .reg .pred p;\n wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        " @!p bra wait;\n}" ::"r"(barrier)
        : "memory");
}
#endif

__device__ __forceinline__ float bf16_lo(uint32_t pair) { return __uint_as_float(pair << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t pair) { return __uint_as_float(pair & 0xffff0000u); }

__device__ __forceinline__ void load4_f32(const float* p, float (&v)[4]) {
    const float4 t = *reinterpret_cast<const float4*>(p);
    v[0] = t.x; v[1] = t.y; v[2] = t.z; v[3] = t.w;
}

__device__ __forceinline__ void load8_f32(const float* p, int ca, int cb, float (&v)[8]) {
    const float4 a = *reinterpret_cast<const float4*>(p + ca);
    const float4 b = *reinterpret_cast<const float4*>(p + cb);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

__device__ __forceinline__ void unpack_bf16x4(uint2 packed, float* v) {
    v[0] = bf16_lo(packed.x);
    v[1] = bf16_hi(packed.x);
    v[2] = bf16_lo(packed.y);
    v[3] = bf16_hi(packed.y);
}

__device__ __forceinline__ uint2 pack_bf16x4(const float (&v)[4]) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(v[2], v[3]);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
}

__device__ __forceinline__ uint32_t cvt_e4m3x2_h2_pin(uint32_t pair) {
    uint32_t out;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(uint16_t(pair)));
    return out;
}

__device__ __forceinline__ void pre_cvt_chunk(uint4 w, uint32_t (&h)[8]) {
    h[0] = cvt_e4m3x2_h2_pin(w.x & 0xffffu);
    h[1] = cvt_e4m3x2_h2_pin(w.x >> 16);
    h[2] = cvt_e4m3x2_h2_pin(w.y & 0xffffu);
    h[3] = cvt_e4m3x2_h2_pin(w.y >> 16);
    h[4] = cvt_e4m3x2_h2_pin(w.z & 0xffffu);
    h[5] = cvt_e4m3x2_h2_pin(w.z >> 16);
    h[6] = cvt_e4m3x2_h2_pin(w.w & 0xffffu);
    h[7] = cvt_e4m3x2_h2_pin(w.w >> 16);
}

__device__ __forceinline__ float dot4_h2(uint32_t a_bits, uint32_t b_bits,
                                         uint32_t x01, uint32_t x23, float acc) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&a_bits));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&b_bits));
    acc = fmaf(a.x, bf16_lo(x01), acc);
    acc = fmaf(a.y, bf16_hi(x01), acc);
    acc = fmaf(b.x, bf16_lo(x23), acc);
    acc = fmaf(b.y, bf16_hi(x23), acc);
    return acc;
}

__device__ __forceinline__ int x_slot(int u) { return u ^ ((u >> 3) & 1); }

__device__ __forceinline__ float dot16_h2(const uint32_t (&h)[8], const uint4* xs, int seg, float acc) {
    const uint4 x0 = xs[x_slot(2 * seg)];
    const uint4 x1 = xs[x_slot(2 * seg + 1)];
    acc = dot4_h2(h[0], h[1], x0.x, x0.y, acc);
    acc = dot4_h2(h[2], h[3], x0.z, x0.w, acc);
    acc = dot4_h2(h[4], h[5], x1.x, x1.y, acc);
    acc = dot4_h2(h[6], h[7], x1.z, x1.w, acc);
    return acc;
}

__device__ __forceinline__ void unpack4_h2(uint32_t h0, uint32_t h1, float (&v)[4]) {
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    v[0] = lo.x; v[1] = lo.y; v[2] = hi.x; v[3] = hi.y;
}

// ===========================================================================
// Win #1: 16-CTA Zero-Gather FP8 Depth-Gate with swizzled SMEM + pre-converted F16x2 weights
// ===========================================================================
template <bool kConvResidual>
__device__ __forceinline__ void depth_gate_zerogather_fp8_run(
    const float* blocks, int nb, const __nv_bfloat16* partial_bf16,
    const __nv_bfloat16* __restrict__ conv_weight, float* conv_state,
    const __nv_bfloat16* conv_hidden, float* residual, float* normed_partial,
    const float* __restrict__ query,
    const uint8_t* __restrict__ down_w, const float* __restrict__ down_sc,
    const __nv_bfloat16* input_msg,
    const uint8_t* __restrict__ forget_w, const float* __restrict__ forget_sc,
    const uint8_t* __restrict__ gain_w, const float* __restrict__ gain_sc,
    const float* m, const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* normed, float eps, float scale) {

    struct MailSmem {
        __align__(16) __nv_bfloat16 down_s[kGateRank];       // 128 B
        __align__(16) float norm_parts[kGateBlocks];         // 128 B
        __align__(8) uint64_t arrived[2];                    // 16 B
    };
    __shared__ MailSmem mail;
    __shared__ __align__(16) float h_smem[kChPerBlock];       // 576 B
    __shared__ __align__(16) float conv_upd[3][kChPerBlock];  // 1,728 B
    __shared__ float red[kGateWarps][8];
    __shared__ float red_norm[kGateWarps];
    __shared__ float down_half[kGateRowsPerRank][2];          // 32 B
    __shared__ float warp_ss[kGateHalves][kGateWarps];

    union PhaseSmem {
        uint4 conv_taps[4][kGateThreads];                  // 18,432 B
        __align__(16) uint4 x_down_u4[(2 * kHidden) / 8];  // 576 uint4s = 9,216 B (swizzled!)
    };
    __shared__ __align__(16) PhaseSmem psm;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int sub = lane & 3;
    const int ca = 4 * t;
    const int cb = 4 * (t + kGateThreads);
    const uint32_t rank = gate_cluster_rank();
    const int ch0 = int(rank) * kChPerBlock;

    const uint32_t down_barrier = smem_addr(&mail.arrived[0]);
    const uint32_t norm_barrier = smem_addr(&mail.arrived[1]);

#if SIPHON_CLUSTER16
    if (t == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(down_barrier) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(norm_barrier) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        mbarrier_expect(down_barrier, sizeof(mail.down_s));
        mbarrier_expect(norm_barrier, sizeof(mail.norm_parts));
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif

    // Preload ALL read-only weights & pre-convert E4M3 -> F16x2 BEFORE `pdl_wait()`!
    float q[8];
    load8_f32(query, ca, cb, q);
    if constexpr (kConvResidual) {
        const uint4* cwa = reinterpret_cast<const uint4*>(conv_weight + 4 * ca);
        const uint4* cwb = reinterpret_cast<const uint4*>(conv_weight + 4 * cb);
        psm.conv_taps[0][t] = cwa[0];
        psm.conv_taps[1][t] = cwa[1];
        psm.conv_taps[2][t] = cwb[0];
        psm.conv_taps[3][t] = cwb[1];
    }

    uint32_t dh[5][8];
    if (warp < 8) {
        const int dr = int(rank) * kGateRowsPerRank + (warp >> 1);
        const int hk = warp & 1;
        const auto* drow = reinterpret_cast<const uint4*>(down_w + size_t(dr) * (2 * kHidden));
        const int base = hk == 0 ? 0 : 5;
        const int cnt = hk == 0 ? 5 : 4;
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            if (i < cnt) {
                const uint4 dw = drow[(base + i) * 32 + lane];
                pre_cvt_chunk(dw, dh[i]);
            }
        }
    }
    const float d_scale = (t < kGateRowsPerRank) ? down_sc[int(rank) * kGateRowsPerRank + t] : 1.f;

    uint32_t fh[kGateHalves][kGateSteps][2];
    uint32_t gh[kGateHalves][kGateSteps][2];
    float forget_scale[kGateHalves];
    float gain_scale[kGateHalves];
    float nw[kGateHalves];
    int rows[kGateHalves];
#pragma unroll
    for (int half = 0; half < kGateHalves; ++half) {
        const int blk = int(rank) * kGateHalves + half;
        rows[half] = blk * kGateRowsPerBlock + warp * kRowsPerWarp + (lane >> 2);
#pragma unroll
        for (int i = 0; i < kGateSteps; ++i) {
            const int col = i * 4 * kLanesPerRow + sub * 4;
            const uint32_t fw = *reinterpret_cast<const uint32_t*>(forget_w + size_t(rows[half]) * kGateRank + col);
            const uint32_t gw = *reinterpret_cast<const uint32_t*>(gain_w + size_t(rows[half]) * kGateRank + col);
            fh[half][i][0] = cvt_e4m3x2_h2_pin(fw & 0xffffu);
            fh[half][i][1] = cvt_e4m3x2_h2_pin(fw >> 16);
            gh[half][i][0] = cvt_e4m3x2_h2_pin(gw & 0xffffu);
            gh[half][i][1] = cvt_e4m3x2_h2_pin(gw >> 16);
        }
        forget_scale[half] = forget_sc[rows[half]];
        gain_scale[half] = gain_sc[rows[half]];
        nw[half] = __bfloat162float(norm_weight[rows[half]]);
#if !SIPHON_SM89
        if (sub == 0) {
            prefetch_l2(m + rows[half]);
        }
#endif
    }
#if !SIPHON_SM89
    if ((t & 7) == 0) {
        prefetch_l2(input_msg + 8 * t);
        for (int i = 0; i < nb; ++i) {
            prefetch_l2(blocks + size_t(i) * kHidden + ca);
            prefetch_l2(blocks + size_t(i) * kHidden + cb);
        }
        if constexpr (kConvResidual) {
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                prefetch_l2(conv_state + size_t(k) * kHidden + ca);
                prefetch_l2(conv_state + size_t(k) * kHidden + cb);
            }
        }
    }

    if ((t & 15) == 0) {
        prefetch_l2(partial_bf16 + ca);
        prefetch_l2(partial_bf16 + cb);
        if constexpr (kConvResidual) {
            if (conv_hidden != nullptr) {
                prefetch_l2(conv_hidden + ca);
                prefetch_l2(conv_hidden + cb);
            }
        }
    }
#endif

    pdl_trigger();
    pdl_wait();

    // Phase 1: Exact 288-thread post_conv + residual + 1-query depth attention.
    const bool own_a = int(rank) < 8 && (t / 36) == int(rank);
    const bool own_b = int(rank) >= 8 && (t / 36) == int(rank) - 8;

    float p[8];
    if constexpr (kConvResidual) {
        const uint4 conv_taps[4] = {
            psm.conv_taps[0][t], psm.conv_taps[1][t],
            psm.conv_taps[2][t], psm.conv_taps[3][t]};
        const auto* cw = reinterpret_cast<const __nv_bfloat16*>(conv_taps);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int col = half == 0 ? ca : cb;
            const bool own = half == 0 ? own_a : own_b;
            float xh[4];
            unpack_bf16x4(*reinterpret_cast<const uint2*>(partial_bf16 + col), xh);
            float w0[4], w1[4], w2[4];
            load4_f32(conv_state + col, w0);
            load4_f32(conv_state + kHidden + col, w1);
            load4_f32(conv_state + 2 * kHidden + col, w2);
            float hid[4];
            if (conv_hidden != nullptr) unpack_bf16x4(*reinterpret_cast<const uint2*>(conv_hidden + col), hid);
            const int base = 4 * half;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float acc = 0.f;
                acc = __fadd_rn(acc, __fmul_rn(round_to_bf16(w0[e]), __bfloat162float(cw[4 * (base + e) + 0])));
                acc = __fadd_rn(acc, __fmul_rn(round_to_bf16(w1[e]), __bfloat162float(cw[4 * (base + e) + 1])));
                acc = __fadd_rn(acc, __fmul_rn(round_to_bf16(w2[e]), __bfloat162float(cw[4 * (base + e) + 2])));
                acc = __fadd_rn(acc, __fmul_rn(round_to_bf16(xh[e]), __bfloat162float(cw[4 * (base + e) + 3])));
                const float y = round_to_bf16(div_short_conv(__fadd_rn(round_to_bf16(acc), xh[e])));
                p[base + e] = conv_hidden != nullptr ? __fadd_rn(hid[e], y) : y;
            }
            if (own) {
                *reinterpret_cast<float4*>(residual + col) =
                    make_float4(p[base], p[base + 1], p[base + 2], p[base + 3]);
                const int off = col - ch0;
                *reinterpret_cast<float4*>(conv_upd[0] + off) = make_float4(w1[0], w1[1], w1[2], w1[3]);
                *reinterpret_cast<float4*>(conv_upd[1] + off) = make_float4(w2[0], w2[1], w2[2], w2[3]);
                *reinterpret_cast<float4*>(conv_upd[2] + off) = make_float4(xh[0], xh[1], xh[2], xh[3]);
            }
        }
    } else {
        unpack_bf16x4(*reinterpret_cast<const uint2*>(partial_bf16 + ca), p);
        unpack_bf16x4(*reinterpret_cast<const uint2*>(partial_bf16 + cb), p + 4);
    }

    float s[kDaBlocks][8];
    float v[8] = {};
#pragma unroll
    for (int i = 0; i < kDaBlocks; ++i) {
        if (i < nb) {
            load8_f32(blocks + size_t(i) * kHidden, ca, cb, s[i]);
            float acc = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc = fmaf(s[i][e], q[e], acc);
            v[i] = acc;
        }
    }
    {
        float acc_q = 0.f;
        float acc_s = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            acc_q = fmaf(p[e], q[e], acc_q);
            acc_s = fmaf(p[e], p[e], acc_s);
        }
        v[kDaPartial] = acc_q;
        v[kDaPartial + 1] = acc_s;
    }
    const float wdot = warp_transpose_sum8_exact(v);
    if (lane < 8) red[warp][lane] = wdot;
    __syncthreads();
    float tot = 0.f;
    if (lane < 8) {
#pragma unroll
        for (int w = 0; w < kGateWarps; ++w) tot += red[w][lane];
    }
    const float squares = __shfl_sync(0xffffffffu, tot, kDaPartial + 1);
    const float inv_p = inv_rms_f32(squares, eps);

    if constexpr (!kConvResidual) {
        if (normed_partial != nullptr && blockIdx.y == 0) {
            if (own_a) {
                *reinterpret_cast<float4*>(normed_partial + ca) =
                    make_float4(p[0] * inv_p, p[1] * inv_p, p[2] * inv_p, p[3] * inv_p);
            }
            if (own_b) {
                *reinterpret_cast<float4*>(normed_partial + cb) =
                    make_float4(p[4] * inv_p, p[5] * inv_p, p[6] * inv_p, p[7] * inv_p);
            }
        }
    }

    const bool valid = lane < nb || lane == kDaPartial;
    const float logit_da = valid ? (lane == kDaPartial ? tot * inv_p : tot) * scale : -INFINITY;
    float mx = logit_da;
#pragma unroll
    for (int offset = 1; offset < 8; offset *= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, offset));
    const float ex = valid ? fast_exp(logit_da - mx) : 0.f;
    float z = ex;
#pragma unroll
    for (int offset = 1; offset < 8; offset *= 2) z += __shfl_xor_sync(0xffffffffu, z, offset);
    const float prob = valid ? ex / z : 0.f;
    float pr[kDaBlocks + 1];
#pragma unroll
    for (int i = 0; i <= kDaBlocks; ++i) pr[i] = __shfl_sync(0xffffffffu, prob, i);

    float h_vec[8];
    const float pp = pr[kDaPartial] * inv_p;
    float h_acc = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < kDaBlocks; ++i) {
            if (i < nb) acc = fmaf(pr[i], s[i][e], acc);
        }
        h_vec[e] = fmaf(pp, p[e], acc);
        h_acc = fmaf(h_vec[e], h_vec[e], h_acc);
    }
    if (own_a) {
        *reinterpret_cast<float4*>(h_smem + (ca - ch0)) = make_float4(h_vec[0], h_vec[1], h_vec[2], h_vec[3]);
    }
    if (own_b) {
        *reinterpret_cast<float4*>(h_smem + (cb - ch0)) = make_float4(h_vec[4], h_vec[5], h_vec[6], h_vec[7]);
    }
    h_acc = warp_sum(h_acc);
    if (lane == 0) red_norm[warp] = h_acc;
    const uint4 msg_u4 = reinterpret_cast<const uint4*>(input_msg)[t];
    __syncthreads();

    float h_sum = 0.f;
#pragma unroll
    for (int w = 0; w < kGateWarps; ++w) h_sum += red_norm[w];
    const float inv_h = inv_rms_f32(h_sum, eps);
    {
        const float ha[4] = {h_vec[0] * inv_h, h_vec[1] * inv_h, h_vec[2] * inv_h, h_vec[3] * inv_h};
        const float hb[4] = {h_vec[4] * inv_h, h_vec[5] * inv_h, h_vec[6] * inv_h, h_vec[7] * inv_h};
        const uint2 pa = pack_bf16x4(ha);
        const uint2 pb = pack_bf16x4(hb);
        // Shuffle adjacent thread pairs to assemble full 16B `uint4` units directly into
        // bank-conflict-free swizzled `psm.x_down_u4[x_slot(u)]` with zero extra barriers!
        const uint32_t pax = __shfl_xor_sync(0xffffffffu, pa.x, 1);
        const uint32_t pay = __shfl_xor_sync(0xffffffffu, pa.y, 1);
        const uint32_t pbx = __shfl_xor_sync(0xffffffffu, pb.x, 1);
        const uint32_t pby = __shfl_xor_sync(0xffffffffu, pb.y, 1);
        if ((t & 1) == 0) {
            psm.x_down_u4[x_slot(t >> 1)] = make_uint4(pa.x, pa.y, pax, pay);
        } else {
            psm.x_down_u4[x_slot(144 + (t >> 1))] = make_uint4(pbx, pby, pb.x, pb.y);
        }
        psm.x_down_u4[x_slot(288 + t)] = msg_u4;
    }
    __syncthreads();

    // Phase 2A: ZERO-GATHER `down_proj` with pre-converted F16x2 weights & swizzled SMEM!
    if (warp < 8) {
        const int r_loc = warp >> 1;
        const int hk = warp & 1;
        const int base = hk == 0 ? 0 : 5;
        const int cnt = hk == 0 ? 5 : 4;
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            if (i < cnt) {
                const int seg = (base + i) * 32 + lane;
                acc = dot16_h2(dh[i], psm.x_down_u4, seg, acc);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) down_half[r_loc][hk] = acc;
    }
    float hv[kGateHalves] = {};
    float mv[kGateHalves] = {};
    if (sub == 0) {
#pragma unroll
        for (int half = 0; half < kGateHalves; ++half) {
            hv[half] = h_smem[rows[half] - ch0];
            mv[half] = m[rows[half]];
        }
    }
    __syncthreads();

#if SIPHON_CLUSTER16
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
    if (warp == 0) {
        const float acc = lane < kGateRowsPerRank ? (down_half[lane][0] + down_half[lane][1]) : 0.f;
        const __nv_bfloat16 d = __float2bfloat16(d_scale * acc);
        const uint32_t bits = __bfloat16_as_ushort(d);
        const uint32_t b0 = __shfl_sync(0xffffffffu, bits, 0);
        const uint32_t b1 = __shfl_sync(0xffffffffu, bits, 1);
        const uint32_t b2 = __shfl_sync(0xffffffffu, bits, 2);
        const uint32_t b3 = __shfl_sync(0xffffffffu, bits, 3);
        if (lane < kGateCluster) {
#if SIPHON_CLUSTER16
            const uint32_t dst = cluster_addr(smem_addr(mail.down_s + int(rank) * kGateRowsPerRank), uint32_t(lane));
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                         ::"r"(dst), "r"(b0 | (b1 << 16)), "r"(b2 | (b3 << 16)),
                         "r"(cluster_addr(down_barrier, uint32_t(lane)))
                         : "memory");
#else
            mega_gate_mail.send<2>(kGateCluster, lane, smem_addr(mail.down_s + int(rank) * kGateRowsPerRank),
                                   down_barrier, {b0 | (b1 << 16), b2 | (b3 << 16)});
#endif
        }
    }
#if SIPHON_CLUSTER16
    mbarrier_wait_parity0(down_barrier);
    __syncthreads();
#else
    mega_gate_mail.wait<true>(kGateCluster, down_barrier, mail.down_s, sizeof(mail.down_s));
#endif

    if constexpr (kConvResidual) {
        if (t < kChPerBlock / 4) {
            const int off = 4 * t;
            const int col = ch0 + off;
            *reinterpret_cast<float4*>(conv_state + col) = *reinterpret_cast<const float4*>(conv_upd[0] + off);
            *reinterpret_cast<float4*>(conv_state + kHidden + col) =
                *reinterpret_cast<const float4*>(conv_upd[1] + off);
            *reinterpret_cast<float4*>(conv_state + 2 * kHidden + col) =
                *reinterpret_cast<const float4*>(conv_upd[2] + off);
        }
    }

    // Phase 2B: Exact `misc.cu` forget/gain + combine + norm using pre-converted F16x2 weights.
    float o[kGateHalves];
#pragma unroll
    for (int half = 0; half < kGateHalves; ++half) {
        float f = 0.f;
        float gg = 0.f;
#pragma unroll
        for (int i = 0; i < kGateSteps; ++i) {
            const int col = i * 4 * kLanesPerRow + sub * 4;
            const uint2 packed = *reinterpret_cast<const uint2*>(mail.down_s + col);
            float xv[4], fv[4], gv[4];
            unpack_bf16x4(packed, xv);
            unpack4_h2(fh[half][i][0], fh[half][i][1], fv);
            unpack4_h2(gh[half][i][0], gh[half][i][1], gv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                f = ffma(fv[k], xv[k], f);
                gg = ffma(gv[k], xv[k], gg);
            }
        }
#pragma unroll
        for (int offset = kLanesPerRow / 2; offset > 0; offset /= 2) {
            f = fadd(f, __shfl_down_sync(0xffffffffu, f, offset));
            gg = fadd(gg, __shfl_down_sync(0xffffffffu, gg, offset));
        }
        f = fmul(forget_scale[half], f);
        gg = fmul(gain_scale[half], gg);
        o[half] = 0.f;
        if (sub == 0) {
            o[half] = fadd(fmul(fsub(1.f, tanhf(f)), hv[half]), fmul(tanhf(gg), mv[half]));
        }
    }
#pragma unroll
    for (int half = 0; half < kGateHalves; ++half) {
        const float ss = warp_sum(o[half] * o[half]);
        if (lane == 0) warp_ss[half][warp] = ss;
    }
    __syncthreads();
    if (warp == 0) {
        float acc = 0.f;
        if (lane < kGateHalves) {
#pragma unroll
            for (int w = 0; w < kGateWarps; ++w) acc += warp_ss[lane][w];
        }
        const float s0 = __shfl_sync(0xffffffffu, acc, 0);
        const float s1 = __shfl_sync(0xffffffffu, acc, 1);
        if (lane < kGateCluster) {
#if SIPHON_CLUSTER16
            const uint32_t dst = cluster_addr(smem_addr(mail.norm_parts + int(rank) * kGateHalves), uint32_t(lane));
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                         ::"r"(dst), "r"(__float_as_uint(s0)), "r"(__float_as_uint(s1)),
                         "r"(cluster_addr(norm_barrier, uint32_t(lane)))
                         : "memory");
#else
            mega_gate_mail.send<2>(kGateCluster, lane, smem_addr(mail.norm_parts + int(rank) * kGateHalves),
                                   norm_barrier, {__float_as_uint(s0), __float_as_uint(s1)});
#endif
        }
    }
#if SIPHON_CLUSTER16
    mbarrier_wait_parity0(norm_barrier);
    __syncthreads();
#else
    mega_gate_mail.wait<true>(kGateCluster, norm_barrier, mail.norm_parts, sizeof(mail.norm_parts));
#endif
    const float total = warp_sum(mail.norm_parts[lane]);
    const float inv = inv_rms_f32(total, eps);
    if (sub == 0) {
#pragma unroll
        for (int half = 0; half < kGateHalves; ++half) {
            normed[rows[half]] = __float2bfloat16((o[half] * inv) * nw[half]);
        }
    }
}

// ===========================================================================
// Win #2: Fast single-row Depth Attention (1-CTA 576-thread, 4-CTA cluster, 8-CTA cluster)
// Covers all 48 single-row visits: 23 pre-attn (nq=1 or nq=3), 24 post-attn conv+residual+DA,
// and 1 final depth attention. Parameter names match `scripts/pdl_audit.py` READ_ONLY.
// ===========================================================================
template <int kCluster, int kThreads, bool kConvResidual>
__device__ __forceinline__ void depth_attn_fast_run(
    const float* blocks, int nb, const __nv_bfloat16* partial_bf16,
    const __nv_bfloat16* __restrict__ conv_weight, float* conv_state,
    const __nv_bfloat16* conv_hidden, float* residual, float* normed_partial,
    const float* __restrict__ queries, int nq,
    __nv_bfloat16* dst0, __nv_bfloat16* dst1, __nv_bfloat16* dst2,
    const __nv_bfloat16* __restrict__ weight0,
    const __nv_bfloat16* __restrict__ weight1,
    const __nv_bfloat16* __restrict__ weight2,
    float eps, float scale) {

    constexpr int kWarps = kThreads / 32;
    constexpr int kColsPerCta = kHidden / kCluster;
    constexpr int kActive = kColsPerCta / 4;
    static_assert(kHidden % (kCluster * 4) == 0);
    static_assert(kActive <= kThreads);

    __shared__ float red[kWarps][32];
    __shared__ float red_norm[3][kWarps];

    struct ClusterMail {
        __align__(16) float dots[kCluster][24];
        __align__(16) float norm_parts[kCluster][4];
        __align__(8) uint64_t arrived[2];
    };
    __shared__ ClusterMail mail;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
#if SIPHON_SM89
    const uint32_t rank = 0u;
#else
    const uint32_t rank = (kCluster > 1) ? cluster_rank() : 0u;
#endif
    const bool active = (kActive == kThreads) || (t < kActive);
    const int col = int(rank) * kColsPerCta + 4 * t;

    const uint32_t bar0 = (kCluster > 1) ? smem_addr(&mail.arrived[0]) : 0u;
    const uint32_t bar1 = (kCluster > 1) ? smem_addr(&mail.arrived[1]) : 0u;
#if !SIPHON_SM89
    if constexpr (kCluster > 1) {
        if (t == 0) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar0) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar1) : "memory");
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
            mbarrier_expect(bar0, (nq == 1) ? uint32_t(kCluster * 8 * sizeof(float))
                                            : uint32_t(kCluster * 24 * sizeof(float)));
            mbarrier_expect(bar1, (nq == 1) ? uint32_t(kCluster * sizeof(float))
                                            : uint32_t(kCluster * 4 * sizeof(float)));
        }
        asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    }
#else
    (void)bar0;
    (void)bar1;
#endif

    // Preload read-only weights before `pdl_wait()`.
    float q0[4] = {};
    float q1[4] = {};
    float q2[4] = {};
    uint2 nw0 = {}, nw1 = {}, nw2 = {};
    uint4 ct0 = {}, ct1 = {};
    if (active) {
        load4_f32(queries + col, q0);
        if (nq > 1) {
            load4_f32(queries + kHidden + col, q1);
            load4_f32(queries + 2 * kHidden + col, q2);
        }
        if (weight0 != nullptr) nw0 = *reinterpret_cast<const uint2*>(weight0 + col);
        if (nq > 1) {
            if (weight1 != nullptr) nw1 = *reinterpret_cast<const uint2*>(weight1 + col);
            if (weight2 != nullptr) nw2 = *reinterpret_cast<const uint2*>(weight2 + col);
        }
        if constexpr (kConvResidual) {
            const uint4* cw = reinterpret_cast<const uint4*>(conv_weight + 4 * col);
            ct0 = cw[0];
            ct1 = cw[1];
        }
#if !SIPHON_SM89
        if ((t & 7) == 0) {
            for (int i = 0; i < nb; ++i) prefetch_l2(blocks + size_t(i) * kHidden + col);
            if constexpr (kConvResidual) {
                prefetch_l2(conv_state + col);
                prefetch_l2(conv_state + kHidden + col);
                prefetch_l2(conv_state + 2 * kHidden + col);
            }
        }
        if ((t & 15) == 0) {
            prefetch_l2(partial_bf16 + col);
            if constexpr (kConvResidual) {
                if (conv_hidden != nullptr) prefetch_l2(conv_hidden + col);
            }
        }
#endif
    }

    // On post-attn conv (`kConvResidual`), successor is 16-CTA `moe_router_step_2304` (no
    // side-stream `prefetch_l2_paced`), so trigger BEFORE `pdl_wait()` for full router weight
    // preload overlap. On pre-attn (`!kConvResidual`), wait first so `prefetch_l2_paced` gets
    // its 32 SM slots before 1,075-CTA `gemv_fp8_k2304` launches!
    if constexpr (kConvResidual) {
        pdl_trigger();
        pdl_wait();
    } else {
        pdl_wait();
        pdl_trigger();
    }

    float s[kDaBlocks][4];
    float p[4] = {};
    if (active) {
#pragma unroll
        for (int i = 0; i < kDaBlocks; ++i) {
            if (i < nb) load4_f32(blocks + size_t(i) * kHidden + col, s[i]);
        }
        if constexpr (kConvResidual) {
            float x[4], w0[4], w1[4], w2[4], hid[4];
            unpack_bf16x4(*reinterpret_cast<const uint2*>(partial_bf16 + col), x);
            load4_f32(conv_state + col, w0);
            load4_f32(conv_state + kHidden + col, w1);
            load4_f32(conv_state + 2 * kHidden + col, w2);
            if (conv_hidden != nullptr) unpack_bf16x4(*reinterpret_cast<const uint2*>(conv_hidden + col), hid);
            const uint4 taps[2] = {ct0, ct1};
            const auto* cw = reinterpret_cast<const __nv_bfloat16*>(taps);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float acc = 0.f;
                acc = __fadd_rn(acc, __fmul_rn(round_to_bf16(w0[e]), __bfloat162float(cw[4 * e + 0])));
                acc = __fadd_rn(acc, __fmul_rn(round_to_bf16(w1[e]), __bfloat162float(cw[4 * e + 1])));
                acc = __fadd_rn(acc, __fmul_rn(round_to_bf16(w2[e]), __bfloat162float(cw[4 * e + 2])));
                acc = __fadd_rn(acc, __fmul_rn(round_to_bf16(x[e]), __bfloat162float(cw[4 * e + 3])));
                const float y = round_to_bf16(div_short_conv(__fadd_rn(round_to_bf16(acc), x[e])));
                p[e] = conv_hidden != nullptr ? __fadd_rn(hid[e], y) : y;
            }
            // Each CTA owns a disjoint slice `[ch0 .. ch0+kColsPerCta-1]` — safe to store immediately!
            *reinterpret_cast<float4*>(residual + col) = make_float4(p[0], p[1], p[2], p[3]);
            *reinterpret_cast<float4*>(conv_state + col) = make_float4(w1[0], w1[1], w1[2], w1[3]);
            *reinterpret_cast<float4*>(conv_state + kHidden + col) = make_float4(w2[0], w2[1], w2[2], w2[3]);
            *reinterpret_cast<float4*>(conv_state + 2 * kHidden + col) = make_float4(x[0], x[1], x[2], x[3]);
        } else {
            unpack_bf16x4(*reinterpret_cast<const uint2*>(partial_bf16 + col), p);
        }
    }

    if (nq == 1) {
        // Fast path: 44 out of 48 single-row visits (only 7 reduction scalars -> warp_transpose_sum8!).
        float v[8] = {};
        if (active) {
#pragma unroll
            for (int i = 0; i < kDaBlocks; ++i) {
                if (i < nb) {
                    float acc = 0.f;
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc = fmaf(s[i][e], q0[e], acc);
                    v[i] = acc;
                }
            }
            float acc_q = 0.f, acc_s = 0.f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc_q = fmaf(p[e], q0[e], acc_q);
                acc_s = fmaf(p[e], p[e], acc_s);
            }
            v[kDaPartial] = acc_q;
            v[kDaPartial + 1] = acc_s;
        }
        const float wdot = warp_transpose_sum8_exact(v);
        if (lane < 8) red[warp][lane] = wdot;
        __syncthreads();

        float tot = 0.f;
        if constexpr (kCluster == 1) {
            if (lane < 8) {
#pragma unroll
                for (int w = 0; w < kWarps; ++w) tot += red[w][lane];
            }
        } else {
#if !SIPHON_SM89
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            if (warp == 0) {
                float s_loc = 0.f;
                if (lane < 8) {
#pragma unroll
                    for (int w = 0; w < kWarps; ++w) s_loc += red[w][lane];
                }
                const uint32_t u0 = __float_as_uint(__shfl_sync(0xffffffffu, s_loc, 0));
                const uint32_t u1 = __float_as_uint(__shfl_sync(0xffffffffu, s_loc, 1));
                const uint32_t u2 = __float_as_uint(__shfl_sync(0xffffffffu, s_loc, 2));
                const uint32_t u3 = __float_as_uint(__shfl_sync(0xffffffffu, s_loc, 3));
                const uint32_t u4 = __float_as_uint(__shfl_sync(0xffffffffu, s_loc, 4));
                const uint32_t u5 = __float_as_uint(__shfl_sync(0xffffffffu, s_loc, 5));
                const uint32_t u6 = __float_as_uint(__shfl_sync(0xffffffffu, s_loc, 6));
                const uint32_t u7 = __float_as_uint(__shfl_sync(0xffffffffu, s_loc, 7));
                if (lane < kCluster) {
                    const uint32_t b = cluster_addr(bar0, uint32_t(lane));
                    const uint32_t d0 = cluster_addr(smem_addr(&mail.dots[rank][0]), uint32_t(lane));
                    const uint32_t d1 = cluster_addr(smem_addr(&mail.dots[rank][4]), uint32_t(lane));
                    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                                 ::"r"(d0), "r"(u0), "r"(u1), "r"(u2), "r"(u3), "r"(b) : "memory");
                    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                                 ::"r"(d1), "r"(u4), "r"(u5), "r"(u6), "r"(u7), "r"(b) : "memory");
                }
            }
            mbarrier_wait_parity0(bar0);
            __syncthreads();
            if (lane < 8) {
#pragma unroll
                for (int r = 0; r < kCluster; ++r) tot += mail.dots[r][lane];
            }
#endif
        }

        const float squares = __shfl_sync(0xffffffffu, tot, kDaPartial + 1);
        const float inv_p = inv_rms_f32(squares, eps);
        if constexpr (!kConvResidual) {
            if (active && normed_partial != nullptr) {
                *reinterpret_cast<float4*>(normed_partial + col) =
                    make_float4(p[0] * inv_p, p[1] * inv_p, p[2] * inv_p, p[3] * inv_p);
            }
        }

        const bool valid = lane < nb || lane == kDaPartial;
        const float logit = valid ? (lane == kDaPartial ? tot * inv_p : tot) * scale : -INFINITY;
        float mx = logit;
#pragma unroll
        for (int offset = 1; offset < 8; offset *= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, offset));
        const float ex = valid ? fast_exp(logit - mx) : 0.f;
        float z = ex;
#pragma unroll
        for (int offset = 1; offset < 8; offset *= 2) z += __shfl_xor_sync(0xffffffffu, z, offset);
        const float prob = valid ? ex / z : 0.f;
        float pr[kDaBlocks + 1];
#pragma unroll
        for (int i = 0; i <= kDaBlocks; ++i) pr[i] = __shfl_sync(0xffffffffu, prob, i);

        float o[4] = {};
        float n_acc = 0.f;
        if (active) {
            const float pp = pr[kDaPartial] * inv_p;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float acc = 0.f;
#pragma unroll
                for (int i = 0; i < kDaBlocks; ++i) {
                    if (i < nb) acc = fmaf(pr[i], s[i][e], acc);
                }
                o[e] = fmaf(pp, p[e], acc);
                n_acc = fmaf(o[e], o[e], n_acc);
            }
        }
        n_acc = warp_sum(n_acc);
        if (lane == 0) red_norm[0][warp] = n_acc;
        __syncthreads();

        float sum_sq = 0.f;
        if constexpr (kCluster == 1) {
#pragma unroll
            for (int w = 0; w < kWarps; ++w) sum_sq += red_norm[0][w];
        } else {
#if !SIPHON_SM89
            if (warp == 0) {
                float s_loc = 0.f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) s_loc += red_norm[0][w];
                if (lane < kCluster) {
                    const uint32_t dst = cluster_addr(smem_addr(&mail.norm_parts[rank][0]), uint32_t(lane));
                    const uint32_t b = cluster_addr(bar1, uint32_t(lane));
                    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
                                 ::"r"(dst), "r"(__float_as_uint(s_loc)), "r"(b) : "memory");
                }
            }
            mbarrier_wait_parity0(bar1);
            __syncthreads();
#pragma unroll
            for (int r = 0; r < kCluster; ++r) sum_sq += mail.norm_parts[r][0];
#endif
        }

        if (active) {
            const float inv = inv_rms_f32(sum_sq, eps);
            float y[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) y[e] = o[e] * inv;
            if (weight0 != nullptr) {
                float wv[4];
                unpack_bf16x4(nw0, wv);
#pragma unroll
                for (int e = 0; e < 4; ++e) y[e] *= wv[e];
            }
            *reinterpret_cast<uint2*>(dst0 + col) = pack_bf16x4(y);
        }
        return;
    }

    // Multi-query path (`nq == 3`, non-looped global pre-attn).
    if constexpr (!kConvResidual) {
        float v[32] = {};
        if (active) {
#pragma unroll
            for (int i = 0; i < kDaBlocks; ++i) {
                if (i < nb) {
                    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        a0 = fmaf(s[i][e], q0[e], a0);
                        a1 = fmaf(s[i][e], q1[e], a1);
                        a2 = fmaf(s[i][e], q2[e], a2);
                    }
                    v[i] = a0;
                    v[8 + i] = a1;
                    v[16 + i] = a2;
                }
            }
            float p0 = 0.f, p1 = 0.f, p2 = 0.f, ps = 0.f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                p0 = fmaf(p[e], q0[e], p0);
                p1 = fmaf(p[e], q1[e], p1);
                p2 = fmaf(p[e], q2[e], p2);
                ps = fmaf(p[e], p[e], ps);
            }
            v[kDaPartial] = p0;
            v[kDaPartial + 1] = ps;
            v[8 + kDaPartial] = p1;
            v[16 + kDaPartial] = p2;
        }
        red[warp][lane] = warp_transpose_sum32_exact(v);
        __syncthreads();

        float tot = 0.f;
        if constexpr (kCluster == 1) {
#pragma unroll
            for (int w = 0; w < kWarps; ++w) tot += red[w][lane];
        } else {
#if !SIPHON_SM89
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            if (warp == 0) {
                float s_loc = 0.f;
                if (lane < 24) {
#pragma unroll
                    for (int w = 0; w < kWarps; ++w) s_loc += red[w][lane];
                }
#pragma unroll
                for (int g = 0; g < 6; ++g) {
                    const uint32_t u0 = __float_as_uint(__shfl_sync(0xffffffffu, s_loc, 4 * g + 0));
                    const uint32_t u1 = __float_as_uint(__shfl_sync(0xffffffffu, s_loc, 4 * g + 1));
                    const uint32_t u2 = __float_as_uint(__shfl_sync(0xffffffffu, s_loc, 4 * g + 2));
                    const uint32_t u3 = __float_as_uint(__shfl_sync(0xffffffffu, s_loc, 4 * g + 3));
                    if (lane < kCluster) {
                        const uint32_t b = cluster_addr(bar0, uint32_t(lane));
                        const uint32_t d = cluster_addr(smem_addr(&mail.dots[rank][4 * g]), uint32_t(lane));
                        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                                     ::"r"(d), "r"(u0), "r"(u1), "r"(u2), "r"(u3), "r"(b) : "memory");
                    }
                }
            }
            mbarrier_wait_parity0(bar0);
            __syncthreads();
            if (lane < 24) {
#pragma unroll
                for (int r = 0; r < kCluster; ++r) tot += mail.dots[r][lane];
            }
#endif
        }

        const float squares = __shfl_sync(0xffffffffu, tot, kDaPartial + 1);
        const float inv_p = inv_rms_f32(squares, eps);
        if (active && normed_partial != nullptr) {
            *reinterpret_cast<float4*>(normed_partial + col) =
                make_float4(p[0] * inv_p, p[1] * inv_p, p[2] * inv_p, p[3] * inv_p);
        }

        const int q_lane = lane >> 3;
        const int c_lane = lane & 7;
        const bool valid = q_lane < 3 && (c_lane < nb || c_lane == kDaPartial);
        const float logit = valid ? (c_lane == kDaPartial ? tot * inv_p : tot) * scale : -INFINITY;
        float mx = logit;
#pragma unroll
        for (int offset = 1; offset < 8; offset *= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, offset));
        const float ex = valid ? fast_exp(logit - mx) : 0.f;
        float z = ex;
#pragma unroll
        for (int offset = 1; offset < 8; offset *= 2) z += __shfl_xor_sync(0xffffffffu, z, offset);
        const float prob = valid ? ex / z : 0.f;

        float o[3][4] = {};
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            float pr[kDaBlocks + 1];
#pragma unroll
            for (int i = 0; i <= kDaBlocks; ++i) pr[i] = __shfl_sync(0xffffffffu, prob, 8 * j + i);
            float n_acc = 0.f;
            if (active) {
                const float pp = pr[kDaPartial] * inv_p;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float acc = 0.f;
#pragma unroll
                    for (int i = 0; i < kDaBlocks; ++i) {
                        if (i < nb) acc = fmaf(pr[i], s[i][e], acc);
                    }
                    o[j][e] = fmaf(pp, p[e], acc);
                    n_acc = fmaf(o[j][e], o[j][e], n_acc);
                }
            }
            n_acc = warp_sum(n_acc);
            if (lane == 0) red_norm[j][warp] = n_acc;
        }
        __syncthreads();

        float sum_sq[3] = {};
        if constexpr (kCluster == 1) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
#pragma unroll
                for (int w = 0; w < kWarps; ++w) sum_sq[j] += red_norm[j][w];
            }
        } else {
#if !SIPHON_SM89
            if (warp == 0) {
                float s_loc = 0.f;
                if (lane < 3) {
#pragma unroll
                    for (int w = 0; w < kWarps; ++w) s_loc += red_norm[lane][w];
                }
                const uint32_t u0 = __float_as_uint(__shfl_sync(0xffffffffu, s_loc, 0));
                const uint32_t u1 = __float_as_uint(__shfl_sync(0xffffffffu, s_loc, 1));
                const uint32_t u2 = __float_as_uint(__shfl_sync(0xffffffffu, s_loc, 2));
                if (lane < kCluster) {
                    const uint32_t dst = cluster_addr(smem_addr(&mail.norm_parts[rank][0]), uint32_t(lane));
                    const uint32_t b = cluster_addr(bar1, uint32_t(lane));
                    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                                 ::"r"(dst), "r"(u0), "r"(u1), "r"(u2), "r"(0u), "r"(b) : "memory");
                }
            }
            mbarrier_wait_parity0(bar1);
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 3; ++j) {
#pragma unroll
                for (int r = 0; r < kCluster; ++r) sum_sq[j] += mail.norm_parts[r][j];
            }
#endif
        }

        if (active) {
            __nv_bfloat16* const dsts[3] = {dst0, dst1, dst2};
            const uint2 nws[3] = {nw0, nw1, nw2};
            const bool has_w[3] = {weight0 != nullptr, weight1 != nullptr, weight2 != nullptr};
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const float inv = inv_rms_f32(sum_sq[j], eps);
                float y[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) y[e] = o[j][e] * inv;
                if (has_w[j]) {
                    float wv[4];
                    unpack_bf16x4(nws[j], wv);
#pragma unroll
                    for (int e = 0; e < 4; ++e) y[e] *= wv[e];
                }
                *reinterpret_cast<uint2*>(dsts[j] + col) = pack_bf16x4(y);
            }
        }
    }
}

}  // namespace mega

// ===========================================================================
// Win #3: 3-Warp-Group (384-thread, 1 warp-group per query head) `decode_step_wg3_*`
//   - 3x parallel query heads inside one CTA (12 warps = 3 x 4 warps, ~100 regs vs 236!)
//   - Single-split (`kSingleSplit = true`, grid = (8, 1)): ZERO global partials, ZERO atomics,
//     ZERO `__ldcg` readback for `pos < 256`!
//   - Multi-split (`kSingleSplit = false`): dead-CTA-free sliding/global grids with 3x parallel
//     head combine and `pdl_wait()` before `pdl_trigger()` (zero QKV contention!).
// ===========================================================================
namespace mega_attn {

constexpr int kHeads = 24;
constexpr int kKvHeads = 8;
constexpr int kGroup = kHeads / kKvHeads;
constexpr int kHeadDim = 128;
constexpr int kRelDim = 16;
constexpr int kKvRow = kKvHeads * kHeadDim;
constexpr int kGroupWarps = 4;
constexpr int kWarps = kGroup * kGroupWarps;  // 12
constexpr int kThreads = kWarps * 32;         // 384
constexpr int kWarpDims = kHeadDim / kGroupWarps;  // 32
constexpr int kMaxSplits = 64;

constexpr int kFp4HeadBytes = kHeadDim / 2;
constexpr int kFp4HeadScales = kHeadDim / 16;
constexpr int kFp4G32HeadScales = kHeadDim / 32;
constexpr int kFp4Data = kKvHeads * kFp4HeadBytes;
constexpr int kFp4Row = kKvHeads * (kFp4HeadBytes + kFp4HeadScales);
constexpr int kFp4G32Row = kKvHeads * (kFp4HeadBytes + kFp4G32HeadScales);

__device__ __forceinline__ float fadd(float a, float b) {
    float r;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float fsub(float a, float b) {
    float r;
    asm("sub.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float fmul(float a, float b) {
    float r;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float fdiv(float a, float b) {
    float r;
    asm("div.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float fast_exp(float x) { return exp2f(x * 1.4426950408889634f); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}
__device__ __forceinline__ float warp_sum_metal(float v) {
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}
__device__ __forceinline__ void unpack_bf16x8(uint4 raw, float (&v)[8]) {
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i] = __uint_as_float(words[i] << 16);
        v[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
    }
}
__device__ __forceinline__ void unpack_bf16x4(uint2 raw, float (&v)[4]) {
    v[0] = __uint_as_float(raw.x << 16);
    v[1] = __uint_as_float(raw.x & 0xffff0000u);
    v[2] = __uint_as_float(raw.y << 16);
    v[3] = __uint_as_float(raw.y & 0xffff0000u);
}
__device__ __forceinline__ float2 e4m3x2_to_float2(uint32_t pair) {
    return __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(pair), __NV_E4M3)));
}
__device__ __forceinline__ void unpack_e4m3x4(uint32_t raw, float (&v)[4]) {
    const float2 a = e4m3x2_to_float2(raw & 0xffffu);
    const float2 b = e4m3x2_to_float2(raw >> 16);
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}
__device__ __forceinline__ void unpack_e4m3x16(uint4 raw, float (&v)[16]) {
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float w[4];
        unpack_e4m3x4(words[i], w);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[4 * i + j] = w[j];
    }
}
__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
    uint32_t r;
    asm("{\n.reg .b16 lo, hi;\n"
        "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
        "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
        "mov.b32 %0, {lo, hi};\n}"
        : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
    return r;
}
#if SIPHON_SM89
__device__ __forceinline__ float2 e2m1x2_to_f32x2_m112_sm89(uint32_t byte) {
    const uint32_t select = ((byte & 0x7u) << 4) | ((byte & 0x70u) << 8);
    uint32_t h;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(h) : "r"(0x3e3c3800u), "r"(0x46444240u), "r"(select));
    const uint32_t lo = ((h & 0xffffu) << 13) | ((byte & 0x8u) << 28);
    const uint32_t hi = ((h & 0xffff0000u) >> 3) | ((byte & 0x80u) << 24);
    return make_float2(__uint_as_float(lo), __uint_as_float(hi));
}
template <int kExpShift>
__device__ __forceinline__ float e4m3_to_f32_scaled_sm89(uint8_t s) {
    const uint32_t h = uint32_t(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3).x);
    const uint32_t mag = h & 0x7fffu;
    const uint32_t add = uint32_t(112 + kExpShift) << 23;
    const uint32_t f = mag == 0u ? 0u : (((mag << 13) + add) | ((h & 0x8000u) << 16));
    return __uint_as_float(f);
}
template <int kExpShift>
__device__ __forceinline__ float2 e4m3x2_to_f32x2_scaled_sm89(uint32_t pair) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(pair), __NV_E4M3);
    const uint32_t add = uint32_t(112 + kExpShift) << 23;
    const uint32_t m0 = uint32_t(h.x) & 0x7fffu;
    const uint32_t m1 = uint32_t(h.y) & 0x7fffu;
    const uint32_t f0 = m0 == 0u ? 0u : (((m0 << 13) + add) | ((uint32_t(h.x) & 0x8000u) << 16));
    const uint32_t f1 = m1 == 0u ? 0u : (((m1 << 13) + add) | ((uint32_t(h.y) & 0x8000u) << 16));
    return make_float2(__uint_as_float(f0), __uint_as_float(f1));
}
__device__ __forceinline__ uint32_t e2m1_code_sm89(float y) {
    const float a = fabsf(y);
    const uint32_t code = uint32_t(a > 0.25f) + uint32_t(a >= 0.75f) + uint32_t(a > 1.25f) +
                          uint32_t(a >= 1.75f) + uint32_t(a > 2.5f) + uint32_t(a >= 3.5f) + uint32_t(a > 5.f);
    return isnan(y) ? 7u : code | (__float_as_uint(y) >> 31 << 3);
}
#else
__device__ __forceinline__ void e2m1x8_to_f16x8(uint32_t raw, uint32_t (&h)[4]) {
    asm("{\n.reg .b8 b0, b1, b2, b3;\nmov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\ncvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\ncvt.rn.f16x2.e2m1x2 %3, b3;\n}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3]) : "r"(raw));
}
__device__ __forceinline__ void e2m1x4_to_f16x4(uint32_t raw, uint32_t (&h)[2]) {
    asm("{\n.reg .b8 b0, b1, b2, b3;\nmov.b32 {b0, b1, b2, b3}, %2;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\ncvt.rn.f16x2.e2m1x2 %1, b1;\n}"
        : "=r"(h[0]), "=r"(h[1]) : "r"(raw));
}
__device__ __forceinline__ float2 f16x2_to_f32x2_m112(uint32_t u) {
    const uint32_t lo = ((u & 0x8000u) << 16) | ((u & 0x7fffu) << 13);
    const uint32_t hi = (u & 0x80000000u) | ((u & 0x7fff0000u) >> 3);
    return make_float2(__uint_as_float(lo), __uint_as_float(hi));
}
#endif
__device__ __forceinline__ uint32_t pack_e2m1x8(const float (&x)[8]) {
#if SIPHON_SM89
    uint32_t r = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        r |= e2m1_code_sm89(x[i]) << (4 * i);
    }
    return r;
#else
    uint32_t r;
    asm("{\n.reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\ncvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\ncvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n}"
        : "=r"(r) : "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3]), "f"(x[4]), "f"(x[5]), "f"(x[6]), "f"(x[7]));
    return r;
#endif
}
__device__ __forceinline__ uint8_t fp4_scale_of(float amax) {
    return __nv_cvt_float_to_fp8(amax / 6.f, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float e4m3_value(uint8_t s) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3)));
}

struct Bf16Format {
    using Elem = __nv_bfloat16;
    static constexpr bool kFp4 = false;
    static constexpr int kFp4Group = 16;
    static constexpr int kFp4Scales = kHeadDim / 16;
    static constexpr int kFp4RowBytes = kFp4Row;
    static constexpr int kTile = 32;
    static constexpr int kChunkElems = 8;
    static constexpr int kRowElems = kHeadDim;
    static constexpr int kChunkStride = 8;
    __device__ static void unpack_chunk(uint4 raw, float (&v)[kChunkElems]) { unpack_bf16x8(raw, v); }
    __device__ static void unpack4(const Elem* p, float (&v)[4]) { unpack_bf16x4(*reinterpret_cast<const uint2*>(p), v); }
    __device__ static void store4(Elem* p, const float (&v)[4]) {
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(v[2], v[3]);
        *reinterpret_cast<uint2*>(p) = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    }
};
struct Fp8Format {
    using Elem = uint8_t;
    static constexpr bool kFp4 = false;
    static constexpr int kFp4Group = 16;
    static constexpr int kFp4Scales = kHeadDim / 16;
    static constexpr int kFp4RowBytes = kFp4Row;
    static constexpr int kTile = 64;
    static constexpr int kChunkElems = 16;
    static constexpr int kRowElems = kHeadDim;
    static constexpr int kChunkStride = 16;
    __device__ static void unpack_chunk(uint4 raw, float (&v)[kChunkElems]) { unpack_e4m3x16(raw, v); }
    __device__ static void unpack4(const Elem* p, float (&v)[4]) { unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(p), v); }
    __device__ static void store4(Elem* p, const float (&v)[4]) {
        *reinterpret_cast<uint32_t*>(p) = pack_e4m3x4(v[0], v[1], v[2], v[3]);
    }
};
struct Fp4Format {
    using Elem = uint8_t;
    static constexpr bool kFp4 = true;
    static constexpr int kFp4Group = 16;
    static constexpr int kFp4Scales = kFp4HeadScales;
    static constexpr int kFp4RowBytes = kFp4Row;
    static constexpr int kTile = 64;
    static constexpr int kChunkElems = 32;
    static constexpr int kRowElems = kFp4HeadBytes;
    static constexpr int kChunkStride = 16;
};
struct Fp4G32Format {
    using Elem = uint8_t;
    static constexpr bool kFp4 = true;
    static constexpr int kFp4Group = 32;
    static constexpr int kFp4Scales = kFp4G32HeadScales;
    static constexpr int kFp4RowBytes = kFp4G32Row;
    static constexpr int kTile = 64;
    static constexpr int kChunkElems = 32;
    static constexpr int kRowElems = kFp4HeadBytes;
    static constexpr int kChunkStride = 16;
};

template <class F> __device__ __forceinline__ size_t fp4_data_f(unsigned slot, int head) {
    return size_t(slot) * F::kFp4RowBytes + head * kFp4HeadBytes;
}
template <class F> __device__ __forceinline__ size_t fp4_scales_f(unsigned slot, int head) {
    return size_t(slot) * F::kFp4RowBytes + kFp4Data + head * F::kFp4Scales;
}
__device__ __forceinline__ uint64_t l2_evict_first() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}
__device__ __forceinline__ void copy_async4(void* dst, const void* src, bool valid) {
    const auto shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(shared), "l"(src), "r"(valid ? 4 : 0));
}
__device__ __forceinline__ void copy_async8(void* dst, const void* src, bool valid) {
    const auto shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(shared), "l"(src), "r"(valid ? 8 : 0));
}
template <int kBytes> __device__ __forceinline__ void copy_async_scales(void* dst, const void* src, bool valid) {
    if constexpr (kBytes == 4) copy_async4(dst, src, valid); else copy_async8(dst, src, valid);
}
__device__ __forceinline__ void copy_async16(void* dst, const void* src, bool valid) {
    const auto shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(shared), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void copy_async16_evict(void* dst, const void* src, bool valid, uint64_t policy) {
    const auto shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" ::"r"(shared), "l"(src),
                 "r"(valid ? 16 : 0), "l"(policy));
}
__device__ __forceinline__ void copy_async_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void copy_async_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void copy_async_wait_one() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }
__device__ __forceinline__ unsigned atomic_add_acq_rel(unsigned* p, unsigned v) {
    unsigned old;
    asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
__device__ __forceinline__ void sync_wg(int wg) {
    if (wg == 0) {
        asm volatile("bar.sync 1, 128;" ::: "memory");
    } else if (wg == 1) {
        asm volatile("bar.sync 2, 128;" ::: "memory");
    } else {
        asm volatile("bar.sync 3, 128;" ::: "memory");
    }
}

template <class F>
struct alignas(16) DecodeWg3Shared {
    static constexpr int kTile = F::kTile;
    static constexpr int kStages = F::kFp4 ? 3 : 2;
    static constexpr int kChunks = kHeadDim / F::kChunkElems;
    typename F::Elem k[kStages][kTile * F::kRowElems];
    typename F::Elem v[kStages][kTile * F::kRowElems];
    static constexpr int kScaleTile = F::kFp4 ? kTile * F::kFp4Scales : 16;
    uint8_t ks[kStages][kScaleTile];
    uint8_t vs[kStages][kScaleTile];
    float scores[kGroup][kGroupWarps][kTile];
    float weights[kGroup][kTile];
    float factor[kGroup];
    float total[kGroup];
    float q[kGroup][kHeadDim];
    float rel[kGroup][kRelDim];
    alignas(16) typename F::Elem new_k[F::kRowElems];
    alignas(16) typename F::Elem new_v[F::kRowElems];
    alignas(8) uint8_t new_ks[F::kFp4Scales];
    alignas(8) uint8_t new_vs[F::kFp4Scales];
    bool last;
};

template <class F> __device__ __forceinline__ int decode_k_chunk(int chunk, int row) {
    return chunk ^ (row % DecodeWg3Shared<F>::kChunks);
}

template <class F>
__device__ __forceinline__ void load_tile_wg3(DecodeWg3Shared<F>& sm, int stage, const typename F::Elem* k_cache,
                                              const typename F::Elem* v_cache, int kv_head, unsigned first,
                                              unsigned end, bool evict_first) {
    constexpr int kTile = F::kTile;
    constexpr int kChunks = DecodeWg3Shared<F>::kChunks;
    constexpr int kTotal = kTile * kChunks;
    constexpr int kElems = F::kChunkStride;
    constexpr int kRow = F::kRowElems;
    const uint64_t policy = evict_first ? l2_evict_first() : 0ull;
#pragma unroll
    for (int i = threadIdx.x; i < kTotal; i += kThreads) {
        const int row = i / kChunks;
        const int chunk = i % kChunks;
        const unsigned slot = first + row;
        const bool valid = slot < end;
        const size_t offset = F::kFp4 ? fp4_data_f<F>(valid ? slot : 0, kv_head) + chunk * kElems
                                      : size_t(valid ? slot : 0) * kKvRow + kv_head * kHeadDim + chunk * kElems;
        if (evict_first) {
            copy_async16_evict(&sm.k[stage][row * kRow + decode_k_chunk<F>(chunk, row) * kElems],
                               k_cache + offset, valid, policy);
            copy_async16_evict(&sm.v[stage][row * kRow + chunk * kElems], v_cache + offset, valid, policy);
        } else {
            copy_async16(&sm.k[stage][row * kRow + decode_k_chunk<F>(chunk, row) * kElems], k_cache + offset, valid);
            copy_async16(&sm.v[stage][row * kRow + chunk * kElems], v_cache + offset, valid);
        }
    }
    if constexpr (F::kFp4) {
        if (threadIdx.x < 2 * kTile) {
            const int row = threadIdx.x % kTile;
            const unsigned slot = first + row;
            const bool valid = slot < end;
            const size_t offset = fp4_scales_f<F>(valid ? slot : 0, kv_head);
            if (threadIdx.x < kTile) {
                copy_async_scales<F::kFp4Scales>(&sm.ks[stage][row * F::kFp4Scales], k_cache + offset, valid);
            } else {
                copy_async_scales<F::kFp4Scales>(&sm.vs[stage][row * F::kFp4Scales], v_cache + offset, valid);
            }
        }
    }
    copy_async_commit();
}

template <class F>
__device__ __forceinline__ void patch_tile_wg3(DecodeWg3Shared<F>& sm, int stage, int row) {
    constexpr int kChunks = DecodeWg3Shared<F>::kChunks;
    constexpr int kTotal = F::kTile * kChunks;
    constexpr int kElems = F::kChunkStride;
    constexpr int kRow = F::kRowElems;
#pragma unroll
    for (int i = threadIdx.x; i < kTotal; i += kThreads) {
        if (i / kChunks == row) {
            const int chunk = i % kChunks;
            *reinterpret_cast<uint4*>(&sm.k[stage][row * kRow + decode_k_chunk<F>(chunk, row) * kElems]) =
                *reinterpret_cast<const uint4*>(&sm.new_k[chunk * kElems]);
            *reinterpret_cast<uint4*>(&sm.v[stage][row * kRow + chunk * kElems]) =
                *reinterpret_cast<const uint4*>(&sm.new_v[chunk * kElems]);
        }
    }
    if constexpr (F::kFp4) {
        if constexpr (F::kFp4Scales == 4) {
            if (threadIdx.x == row) {
                *reinterpret_cast<uint32_t*>(&sm.ks[stage][row * F::kFp4Scales]) =
                    *reinterpret_cast<const uint32_t*>(sm.new_ks);
            } else if (threadIdx.x == F::kTile + row) {
                *reinterpret_cast<uint32_t*>(&sm.vs[stage][row * F::kFp4Scales]) =
                    *reinterpret_cast<const uint32_t*>(sm.new_vs);
            }
        } else {
            if (threadIdx.x == row) {
                *reinterpret_cast<uint2*>(&sm.ks[stage][row * F::kFp4Scales]) =
                    *reinterpret_cast<const uint2*>(sm.new_ks);
            } else if (threadIdx.x == F::kTile + row) {
                *reinterpret_cast<uint2*>(&sm.vs[stage][row * F::kFp4Scales]) =
                    *reinterpret_cast<const uint2*>(sm.new_vs);
            }
        }
    }
}

__device__ __forceinline__ float relative_bias_dot(const float (&r)[kRelDim], const float (&t)[kRelDim]) {
    float x[kRelDim];
#pragma unroll
    for (int k = 0; k < kRelDim; ++k) x[k] = fmul(r[k], t[k]);
    float pair[kRelDim / 2];
#pragma unroll
    for (int k = 0; k < kRelDim / 2; ++k) pair[k] = fadd(x[2 * k], x[2 * k + 1]);
    float quad[kRelDim / 4];
#pragma unroll
    for (int k = 0; k < kRelDim / 4; ++k) quad[k] = fadd(pair[k], pair[k + kRelDim / 4]);
    return fadd(fadd(fadd(quad[0], quad[1]), quad[2]), quad[3]);
}

template <int kLaneKeys>
__device__ __forceinline__ void load_columns(unsigned short (&columns)[kLaneKeys][kRelDim], const __nv_bfloat16* table,
                                             unsigned extent, unsigned first, unsigned end, unsigned newest,
                                             unsigned slots, int lane) {
#pragma unroll
    for (int j = 0; j < kLaneKeys; ++j) {
        const unsigned slot = first + lane + 32 * j;
        const unsigned distance = (newest + slots - slot) % slots;
        if (slot < end && distance < extent) {
#pragma unroll
            for (int k = 0; k < kRelDim; ++k) {
                columns[j][k] = __bfloat16_as_ushort(table[size_t(k) * extent + distance]);
            }
        }
    }
}

__device__ __forceinline__ float l2_clip_factor(float sum_squares, float threshold) {
    const float norm = __fsqrt_rn(sum_squares);
    return fminf(__fdiv_rn(threshold, __fadd_rn(norm, 1e-6f)), 1.f);
}
__device__ __forceinline__ float l2_sum_128(const float (&v)[4]) {
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc = __fadd_rn(acc, __fmul_rn(v[i], v[i]));
    return warp_sum_metal(acc);
}
__device__ __forceinline__ float fma_sum_squares(const float (&v)[4]) {
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc = fmaf(v[i], v[i], acc);
    return acc;
}
__device__ __forceinline__ float inv_rms_f32(float sum_squares, int n, float eps) {
    return 1.f / sqrtf(sum_squares / static_cast<float>(n) + eps);
}
__device__ __forceinline__ float log_scale_tau(uint32_t position, float alpha, float n_floor) {
    const float pos = float(position);
    const float ratio = fmaxf(__fdiv_rn(__fadd_rn(pos, 1.f), n_floor), 1.f);
    return __fadd_rn(1.f, __fmul_rn(alpha, __logf(ratio)));
}
__device__ __forceinline__ float mlx_sigmoid(float x) {
    const float y = fdiv(1.f, fadd(1.f, expf(fabsf(x))));
    return x < 0.f ? y : fsub(1.f, y);
}
__device__ __forceinline__ __nv_bfloat16 to_bf16_ftz(float x) {
    return __float2bfloat16(fabsf(x) < FLT_MIN ? copysignf(0.f, x) : x);
}
__device__ __forceinline__ float short_conv_taps(const float (&win)[conv_step::kKernel],
                                                 const float (&taps)[conv_step::kKernel]) {
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < conv_step::kKernel; ++k) acc = __fadd_rn(acc, __fmul_rn(conv_step::round_bf16(win[k]), taps[k]));
    const float conv = conv_step::round_bf16(acc);
    return conv_step::round_bf16(__fdiv_rn(__fadd_rn(conv, win[conv_step::kKernel - 1]), conv_step::kShortDivisor));
}
__device__ __forceinline__ float dynamic_conv_taps(const float (&win)[conv_step::kKernel],
                                                   const float (&statics)[conv_step::kKernel],
                                                   const float (&dynamic)[conv_step::kKernel]) {
    float acc = 0.f;
#pragma unroll
    for (int lag = 0; lag < conv_step::kKernel; ++lag) {
        const float w = __fadd_rn(statics[lag], dynamic[lag]);
        acc = __fadd_rn(acc, __fmul_rn(win[conv_step::kKernel - 1 - lag], w));
    }
    return conv_step::round_bf16(__fdiv_rn(__fadd_rn(acc, win[conv_step::kKernel - 1]), conv_step::kDynamicDivisor));
}

template <class F, bool kSingleSplit>
__device__ __forceinline__ void decode_step_wg3_run(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* __restrict__ k_weight,
    const __nv_bfloat16* __restrict__ v_weight, const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
    const float* __restrict__ k_static, const float* __restrict__ v_static, float* k_state, float* v_state,
    const __nv_bfloat16* q_raw_ptr, const __nv_bfloat16* __restrict__ q_scale, const __nv_bfloat16* r_raw_ptr,
    const __nv_bfloat16* __restrict__ r_scale, const __nv_bfloat16* __restrict__ table, const __nv_bfloat16* sinks,
    const __nv_bfloat16* gate_ptr, typename F::Elem* k_cache, typename F::Elem* v_cache, float* partial_out,
    float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out, const unsigned* position_ptr,
    unsigned slots, unsigned window, unsigned extent, int log_scale, float alpha, float n_floor, float qk_threshold,
    float rel_threshold, float eps, float scale) {

    constexpr int kTile = F::kTile;
    constexpr int kLaneKeys = kTile / 32;
    constexpr int kWarpKeys = kTile / kGroupWarps;
    constexpr int kElems = F::kChunkElems;
    constexpr int kChunks = DecodeWg3Shared<F>::kChunks;
    constexpr int kStages = DecodeWg3Shared<F>::kStages;

    __shared__ DecodeWg3Shared<F> sm;
    const int kv_head = blockIdx.x;
    const int split = kSingleSplit ? 0 : int(blockIdx.y);
    const int splits = kSingleSplit ? 1 : int(gridDim.y);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wg = warp >> 2;               // 0, 1, 2 (query head inside GQA group)
    const int lw = warp & 3;                // 0..3 (32-dim slice / V-quarter)
    const int tid_in_wg = lw * 32 + lane;   // 0..127
    const int head0 = kv_head * kGroup;
    const int head = head0 + wg;
    const int c0 = kv_head * kHeadDim + lane * 4;
    const bool is_kv_warp = (warp == 3);

    // Preload read-only weights BEFORE `pdl_wait()` (all in pdl_audit READ_ONLY!).
    const bool dynamic = k_static != nullptr;
    uint2 q_scale_raw = {};
    if (lw == 0) {
        q_scale_raw = *reinterpret_cast<const uint2*>(q_scale + head * kHeadDim + lane * 4);
    }
    uint2 r_scale_raw[kRelDim / 4];
    if (lw == 1 && lane == 0) {
#pragma unroll
        for (int i = 0; i < kRelDim / 4; ++i) {
            r_scale_raw[i] = *reinterpret_cast<const uint2*>(r_scale + head * kRelDim + 4 * i);
        }
    }
    uint4 taps_raw[2][2];
    float4 statics[2][conv_step::kKernel];
    if (is_kv_warp) {
#pragma unroll
        for (int kv = 0; kv < 2; ++kv) {
            if (dynamic) {
                const float* weights = kv == 0 ? k_static : v_static;
#pragma unroll
                for (int lag = 0; lag < conv_step::kKernel; ++lag) {
                    statics[kv][lag] = *reinterpret_cast<const float4*>(weights + lag * kKvRow + c0);
                }
            } else {
                const __nv_bfloat16* weights = kv == 0 ? k_weight : v_weight;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    taps_raw[kv][i] = *reinterpret_cast<const uint4*>(weights + c0 * conv_step::kKernel + 8 * i);
                }
            }
        }
    }

    // Wait for QKV projections BEFORE triggering `W_o` (zero QKV contention!).
    pdl_wait();

    const unsigned position = *position_ptr;
    const unsigned n = min(position + 1, slots);
    const unsigned newest = position % slots;
    unsigned begin = 0;
    unsigned end = n;
    int used = 1;
    if constexpr (!kSingleSplit) {
        const unsigned share = (n + splits - 1) / splits;
        const unsigned chunk = (share + kTile - 1) / kTile * kTile;
        used = int((n + chunk - 1) / chunk);
        if (split >= used) return;
        begin = unsigned(split) * chunk;
        end = min(begin + chunk, n);
    }
    pdl_trigger();

    const int tiles = int((end - begin + kTile - 1) / kTile);
    const bool appends = kSingleSplit ? true : (newest - begin < end - begin);

    // Every thread computes ONLY ONE gate sigmoid (3x less than 128-thread kernel!).
    const uint16_t gate_raw = __bfloat16_as_ushort(gate_ptr[head * kHeadDim + tid_in_wg]);
    uint2 q_raw = {};
    if (lw == 0) {
        q_raw = *reinterpret_cast<const uint2*>(q_raw_ptr + head * kHeadDim + lane * 4);
    }
    uint2 r_raw[kRelDim / 4];
    if (lw == 1 && lane == 0) {
#pragma unroll
        for (int i = 0; i < kRelDim / 4; ++i) {
            r_raw[i] = *reinterpret_cast<const uint2*>(r_raw_ptr + head * kRelDim + 4 * i);
        }
    }
    uint2 x_raw[2];
    float4 state[2][conv_step::kKernel - 1];
    uint2 dynamic_raw[2];
    if (appends && is_kv_warp) {
#pragma unroll
        for (int kv = 0; kv < 2; ++kv) {
            x_raw[kv] = *reinterpret_cast<const uint2*>((kv == 0 ? k_raw : v_raw) + c0);
#pragma unroll
            for (int k = 0; k < conv_step::kKernel - 1; ++k) {
                state[kv][k] =
                    *reinterpret_cast<const float4*>((kv == 0 ? k_state : v_state) + k * kKvRow + c0);
            }
            if (dynamic) {
                dynamic_raw[kv] = *reinterpret_cast<const uint2*>((kv == 0 ? k_dynamic : v_dynamic) +
                                                                  kv_head * conv_step::kKernel);
            }
        }
    }

    const bool evict_first = window == 0;
    if (n > 1) {
        load_tile_wg3(sm, 0, k_cache, v_cache, kv_head, begin, end, evict_first);
        if constexpr (kStages > 2) {
#pragma unroll
            for (int s = 1; s < kStages - 1; ++s) {
                if (s < tiles) {
                    load_tile_wg3(sm, s, k_cache, v_cache, kv_head, begin + s * kTile, end, evict_first);
                }
            }
        }
    }

    const auto tile_may_have_bias = [&](unsigned tile_first) {
        return window != 0 || newest < extent || tile_first + unsigned(kTile) > newest - extent;
    };

    unsigned short columns[kLaneKeys][kRelDim];
    if (lw == 0 && tile_may_have_bias(begin)) {
        load_columns(columns, table, extent, begin, end, newest, slots, lane);
    }

    const float tau = log_scale ? log_scale_tau(position, alpha, n_floor) : 1.f;
    const auto scaled = [&](float x) {
        return log_scale ? conv_step::round_bf16(__fmul_rn(x, tau)) : x;
    };
    if (lw == 0) {
        float s[4], sc[4];
        unpack_bf16x4(q_raw, s);
        unpack_bf16x4(q_scale_raw, sc);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] = __fmul_rn(s[i], sc[i]);
        const float factor = l2_clip_factor(l2_sum_128(s), qk_threshold);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sm.q[wg][lane * 4 + i] = scale * scaled(conv_step::round_bf16(__fmul_rn(s[i], factor)));
        }
    }
    if (lw == 1 && lane == 0) {
        float s[kRelDim];
#pragma unroll
        for (int i = 0; i < kRelDim / 4; ++i) {
            float part[4], sc[4];
            unpack_bf16x4(r_raw[i], part);
            unpack_bf16x4(r_scale_raw[i], sc);
#pragma unroll
            for (int j = 0; j < 4; ++j) s[4 * i + j] = __fmul_rn(part[j], sc[j]);
        }
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < kRelDim; ++i) acc = __fadd_rn(acc, __fmul_rn(s[i], s[i]));
        const float factor = l2_clip_factor(acc, rel_threshold);
#pragma unroll
        for (int i = 0; i < kRelDim; ++i) {
            sm.rel[wg][i] = scaled(conv_step::round_bf16(__fmul_rn(s[i], factor)));
        }
    }
    if (appends && is_kv_warp) {
        float win[2][4][conv_step::kKernel];
        float y[2][4];
#pragma unroll
        for (int kv = 0; kv < 2; ++kv) {
            float x[4];
            unpack_bf16x4(x_raw[kv], x);
            float taps[16];
            float lag_taps[conv_step::kKernel];
            if (dynamic) {
                unpack_bf16x4(dynamic_raw[kv], lag_taps);
            } else {
                float half[8];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    unpack_bf16x8(taps_raw[kv][i], half);
#pragma unroll
                    for (int j = 0; j < 8; ++j) taps[8 * i + j] = half[j];
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const auto element = [i](float4 v) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; };
#pragma unroll
                for (int k = 0; k < conv_step::kKernel - 1; ++k) win[kv][i][k] = element(state[kv][k]);
                win[kv][i][conv_step::kKernel - 1] = x[i];
                if (dynamic) {
                    float lag_statics[conv_step::kKernel];
#pragma unroll
                    for (int lag = 0; lag < conv_step::kKernel; ++lag) lag_statics[lag] = element(statics[kv][lag]);
                    y[kv][i] = dynamic_conv_taps(win[kv][i], lag_statics, lag_taps);
                } else {
                    const float channel_taps[conv_step::kKernel] = {taps[4 * i], taps[4 * i + 1],
                                                                    taps[4 * i + 2], taps[4 * i + 3]};
                    y[kv][i] = short_conv_taps(win[kv][i], channel_taps);
                }
            }
        }
        const float factor = l2_clip_factor(l2_sum_128(y[0]), qk_threshold);
        const float norm = inv_rms_f32(warp_sum_metal(fma_sum_squares(y[1])), kHeadDim, eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            y[0][i] = conv_step::round_bf16(__fmul_rn(y[0][i], factor));
            y[1][i] = conv_step::round_bf16(y[1][i] * norm);
        }
        if constexpr (F::kFp4) {
#pragma unroll
            for (int kv = 0; kv < 2; ++kv) {
                float amax = fmaxf(fmaxf(fabsf(y[kv][0]), fabsf(y[kv][1])), fmaxf(fabsf(y[kv][2]), fabsf(y[kv][3])));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                if constexpr (F::kFp4Group == 32) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                const uint8_t s8 = fp4_scale_of(amax);
                const float sc = e4m3_value(s8);
                float x[8] = {};
#pragma unroll
                for (int i = 0; i < 4; ++i) x[i] = sc == 0.f ? 0.f : __fdiv_rn(y[kv][i], sc);
                const auto code = uint16_t(pack_e2m1x8(x) & 0xffffu);
                uint8_t* cache = kv == 0 ? k_cache : v_cache;
                *reinterpret_cast<uint16_t*>(cache + fp4_data_f<F>(newest, kv_head) + 2 * lane) = code;
                *reinterpret_cast<uint16_t*>((kv == 0 ? sm.new_k : sm.new_v) + 2 * lane) = code;
                constexpr int kGroupLanes = F::kFp4Group / 4;
                if (lane % kGroupLanes == 0) {
                    cache[fp4_scales_f<F>(newest, kv_head) + lane / kGroupLanes] = s8;
                    (kv == 0 ? sm.new_ks : sm.new_vs)[lane / kGroupLanes] = s8;
                }
            }
        } else {
            const size_t row = size_t(newest) * kKvRow + c0;
            F::store4(k_cache + row, y[0]);
            F::store4(v_cache + row, y[1]);
            F::store4(sm.new_k + lane * 4, y[0]);
            F::store4(sm.new_v + lane * 4, y[1]);
        }
#pragma unroll
        for (int kv = 0; kv < 2; ++kv) {
#pragma unroll
            for (int k = 0; k < conv_step::kKernel - 1; ++k) {
                *reinterpret_cast<float4*>((kv == 0 ? k_state : v_state) + k * kKvRow + c0) =
                    make_float4(win[kv][0][k + 1], win[kv][1][k + 1], win[kv][2][k + 1], win[kv][3][k + 1]);
            }
        }
    }
    const float gate_val = mlx_sigmoid(__uint_as_float(unsigned(gate_raw) << 16));
    __syncthreads();

    // Only 32 query floats per thread (instead of 96)!
    float qs[kWarpDims];
#pragma unroll
    for (int c = 0; c < kWarpDims; ++c) {
        qs[c] = sm.q[wg][lw * kWarpDims + c];
        if constexpr (F::kFp4) qs[c] *= 0x1p56f;
    }
    float rel[kRelDim];
    if (lw == 0) {
#pragma unroll
        for (int k = 0; k < kRelDim; ++k) rel[k] = sm.rel[wg][k];
    }

    float m = -FLT_MAX;
    float sum = 0.f;
    if (split == 0 && lw == 0) {
        m = __bfloat162float(sinks[head]);
        sum = lane == 0 ? 1.f : 0.f;
    }
    float o[4] = {};

    for (int t = 0; t < tiles; ++t) {
        const int stage = t % kStages;
        const unsigned first = begin + t * kTile;
        const int tile_n = int(min(unsigned(kTile), end - first));
        if (n > 1) {
            if constexpr (kStages == 3) {
                if (t + 1 < tiles) copy_async_wait_one();
                else copy_async_wait_all();
            } else {
                copy_async_wait_all();
            }
        }
        if (appends && newest - first < unsigned(kTile)) {
            patch_tile_wg3(sm, stage, int(newest - first));
        }
        __syncthreads();
        if (n > 1 && t + kStages - 1 < tiles) {
            load_tile_wg3(sm, (t + kStages - 1) % kStages, k_cache, v_cache, kv_head,
                          first + (kStages - 1) * kTile, end, evict_first);
        }

        // 1. Partial scores for THIS warp-group's single head `wg` over dims `32*lw..32*lw+31`.
#pragma unroll
        for (int j = 0; j < kLaneKeys; ++j) {
            const int row = lane + 32 * j;
            if (row >= tile_n) break;
            const typename F::Elem* keys = sm.k[stage] + row * F::kRowElems;
            float acc = 0.f;
            if constexpr (F::kFp4) {
                const uint4 raw = *reinterpret_cast<const uint4*>(keys + (lw ^ (row % kChunks)) * 16);
                const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
                if constexpr (F::kFp4Group == 32) {
                    float dot = 0.f;
#if SIPHON_SM89
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t word = words[w];
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const float2 f = e2m1x2_to_f32x2_m112_sm89(word >> (8 * b));
                            const int d0 = 8 * w + 2 * b;
                            dot = fmaf(qs[d0], f.x, dot);
                            dot = fmaf(qs[d0 + 1], f.y, dot);
                        }
                    }
                    const float s0 = e4m3_to_f32_scaled_sm89<56>(sm.ks[stage][row * F::kFp4Scales + lw]);
                    acc = dot * s0;
#else
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        uint32_t hh[4];
                        e2m1x8_to_f16x8(words[w], hh);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 f = f16x2_to_f32x2_m112(hh[i]);
                            const int d0 = 8 * w + 2 * i;
                            dot = fmaf(qs[d0], f.x, dot);
                            dot = fmaf(qs[d0 + 1], f.y, dot);
                        }
                    }
                    const float s0 = e4m3_value(sm.ks[stage][row * F::kFp4Scales + lw]) * 0x1p56f;
                    acc = dot * s0;
#endif
                } else {
                    const uint8_t* sc = &sm.ks[stage][row * F::kFp4Scales + 2 * lw];
                    float dot0 = 0.f, dot1 = 0.f;
#if SIPHON_SM89
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        float& dot = w < 2 ? dot0 : dot1;
                        const uint32_t word = words[w];
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const float2 f = e2m1x2_to_f32x2_m112_sm89(word >> (8 * b));
                            const int d0 = 8 * w + 2 * b;
                            dot = fmaf(qs[d0], f.x, dot);
                            dot = fmaf(qs[d0 + 1], f.y, dot);
                        }
                    }
                    const float2 sc2 = e4m3x2_to_f32x2_scaled_sm89<56>(uint32_t(sc[0]) | (uint32_t(sc[1]) << 8));
                    acc = fmaf(dot0, sc2.x, dot1 * sc2.y);
#else
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        float& dot = w < 2 ? dot0 : dot1;
                        uint32_t hh[4];
                        e2m1x8_to_f16x8(words[w], hh);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 f = f16x2_to_f32x2_m112(hh[i]);
                            const int d0 = 8 * w + 2 * i;
                            dot = fmaf(qs[d0], f.x, dot);
                            dot = fmaf(qs[d0 + 1], f.y, dot);
                        }
                    }
                    const float2 sc2 = e4m3x2_to_float2(uint32_t(sc[0]) | (uint32_t(sc[1]) << 8));
                    acc = fmaf(dot0, sc2.x * 0x1p56f, dot1 * (sc2.y * 0x1p56f));
#endif
                }
            }
#pragma unroll
            for (int c = 0; c < (F::kFp4 ? 0 : kWarpDims / kElems); ++c) {
                const int chunk_index = lw * (kWarpDims / kElems) + c;
                const uint4 raw =
                    *reinterpret_cast<const uint4*>(keys + (chunk_index ^ (row % kChunks)) * F::kChunkStride);
                float kv[kElems];
                if constexpr (!F::kFp4) F::unpack_chunk(raw, kv);
#pragma unroll
                for (int i = 0; i < kElems; ++i) acc = fmaf(qs[c * kElems + i], kv[i], acc);
            }
            sm.scores[wg][lw][row] = acc;
        }
        // Per-warp-group 128-thread named barrier (no global CTA stall between score & softmax!).
        sync_wg(wg);

        // 2. Softmax weights for head `wg` (`lw == 0`, all 3 heads run in parallel!).
        if (lw == 0) {
            float score[kLaneKeys];
            const bool plain_tile = window == 0 && tile_n == kTile && !tile_may_have_bias(first);
            if (plain_tile) {
#pragma unroll
                for (int j = 0; j < kLaneKeys; ++j) {
                    const int row = lane + 32 * j;
                    score[j] = (sm.scores[wg][0][row] + sm.scores[wg][1][row]) +
                               (sm.scores[wg][2][row] + sm.scores[wg][3][row]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < kLaneKeys; ++j) {
                    const int row = lane + 32 * j;
                    const unsigned slot = first + row;
                    const unsigned distance = window == 0 ? newest - slot : (newest + slots - slot) % slots;
                    score[j] = -INFINITY;
                    if (slot < end && (window == 0 || distance < window)) {
                        score[j] = (sm.scores[wg][0][row] + sm.scores[wg][1][row]) +
                                   (sm.scores[wg][2][row] + sm.scores[wg][3][row]);
                        if (distance < extent) {
                            float column[kRelDim];
#pragma unroll
                            for (int k = 0; k < kRelDim; ++k) {
                                column[k] = __uint_as_float(unsigned(columns[j][k]) << 16);
                            }
                            score[j] += conv_step::round_bf16(relative_bias_dot(rel, column));
                        }
                    }
                }
            }
            if (t + 1 < tiles && tile_may_have_bias(first + kTile)) {
                load_columns(columns, table, extent, first + kTile, end, newest, slots, lane);
            }
            float tile_max = score[0];
#pragma unroll
            for (int j = 1; j < kLaneKeys; ++j) tile_max = fmaxf(tile_max, score[j]);
            const float new_m = fmaxf(m, warp_max(tile_max));
            const float factor = fast_exp(m - new_m);
#pragma unroll
            for (int j = 0; j < kLaneKeys; ++j) {
                const float weight = fast_exp(score[j] - new_m);
                sum = j == 0 ? fmaf(sum, factor, weight) : sum + weight;
                sm.weights[wg][lane + 32 * j] = weight;
            }
            m = new_m;
            if (lane == 0) sm.factor[wg] = factor;
        }
        sync_wg(wg);

        // 3. Weighted values for THIS head `wg` ONLY (3x fewer FMAs!).
        const float factor = sm.factor[wg];
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] *= factor;
        const typename F::Elem* values = sm.v[stage];
        const auto accum_row = [&](int r) {
            float w = sm.weights[wg][r];
            float v[4];
            if constexpr (F::kFp4) {
                constexpr int kGroupLanes = F::kFp4Group / 4;
#if SIPHON_SM89
                const uint32_t raw2 = *reinterpret_cast<const uint16_t*>(values + r * kFp4HeadBytes + 2 * lane);
                const float sc = e4m3_to_f32_scaled_sm89<112>(sm.vs[stage][r * F::kFp4Scales + lane / kGroupLanes]);
                const float2 a = e2m1x2_to_f32x2_m112_sm89(raw2);
                const float2 b = e2m1x2_to_f32x2_m112_sm89(raw2 >> 8);
#else
                uint32_t hh[2];
                e2m1x4_to_f16x4(*reinterpret_cast<const uint16_t*>(values + r * kFp4HeadBytes + 2 * lane), hh);
                const float sc = e4m3_value(sm.vs[stage][r * F::kFp4Scales + lane / kGroupLanes]) * 0x1p112f;
                const float2 a = f16x2_to_f32x2_m112(hh[0]);
                const float2 b = f16x2_to_f32x2_m112(hh[1]);
#endif
                v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
                w *= sc;
            } else {
                F::unpack4(values + r * kHeadDim + lane * 4, v);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = fmaf(w, v[i], o[i]);
        };
        if (tile_n == kTile) {
#pragma unroll
            for (int r = lw * kWarpKeys; r < (lw + 1) * kWarpKeys; ++r) accum_row(r);
        } else {
            const int r_end = min((lw + 1) * kWarpKeys, tile_n);
            for (int r = lw * kWarpKeys; r < r_end; ++r) accum_row(r);
        }
    }

    __syncthreads();
    auto* reduce = reinterpret_cast<float(*)[kGroupWarps][kHeadDim]>(&sm.k[0][0]);
#pragma unroll
    for (int i = 0; i < 4; ++i) reduce[wg][lw][lane * 4 + i] = o[i];

    if constexpr (kSingleSplit) {
        if (lw == 0) {
            sum = warp_sum(sum);
            if (lane == 0) sm.total[wg] = sum;
        }
        sync_wg(wg);
        const float* r = &reduce[wg][0][tid_in_wg];
        const float value = (r[0] + r[kHeadDim]) + (r[2 * kHeadDim] + r[3 * kHeadDim]);
        const float total = sm.total[wg];
        const __nv_bfloat16 attn = __float2bfloat16(total == 0.f ? value : value / total);
        out[head * kHeadDim + tid_in_wg] = to_bf16_ftz(fmul(__bfloat162float(attn), gate_val));
        return;
    } else {
        if (used == 1) {
            if (lw == 0) {
                sum = warp_sum(sum);
                if (lane == 0) sm.total[wg] = sum;
            }
            sync_wg(wg);
            const float* r = &reduce[wg][0][tid_in_wg];
            const float value = (r[0] + r[kHeadDim]) + (r[2 * kHeadDim] + r[3 * kHeadDim]);
            const float total = sm.total[wg];
            const __nv_bfloat16 attn = __float2bfloat16(total == 0.f ? value : value / total);
            out[head * kHeadDim + tid_in_wg] = to_bf16_ftz(fmul(__bfloat162float(attn), gate_val));
            return;
        }
        sync_wg(wg);
        const float* r = &reduce[wg][0][tid_in_wg];
        const float value = (r[0] + r[kHeadDim]) + (r[2 * kHeadDim] + r[3 * kHeadDim]);
        partial_out[(size_t(head) * kMaxSplits + split) * kHeadDim + tid_in_wg] = value;
        if (lw == 0) {
            sum = warp_sum(sum);
            if (lane == 0) {
                partial_max[head * kMaxSplits + split] = m;
                partial_sum[head * kMaxSplits + split] = sum;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            sm.last = atomic_add_acq_rel(&counters[kv_head], 1u) == unsigned(used - 1);
        }
        __syncthreads();
        if (!sm.last) return;

        // Parallel 3-head split-K combine!
        constexpr int kFastSplits = 16;
        float4 parts[kFastSplits / kGroupWarps];
        if (used <= kFastSplits) {
#pragma unroll
            for (int i = 0; i < kFastSplits / kGroupWarps; ++i) {
                const int j = lw + kGroupWarps * i;
                parts[i] = j < used ? __ldcg(reinterpret_cast<const float4*>(
                                          partial_out + (size_t(head) * kMaxSplits + j) * kHeadDim) +
                                      lane)
                                    : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        auto* factors = reinterpret_cast<float(*)[kMaxSplits]>(sm.v[0]);
        if (lw == 0) {
            float maxs[2], sums[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int j = lane + 32 * i;
                maxs[i] = j < used ? __ldcg(&partial_max[head * kMaxSplits + j]) : -FLT_MAX;
                sums[i] = j < used ? __ldcg(&partial_sum[head * kMaxSplits + j]) : 0.f;
            }
            const float mm = warp_max(fmaxf(maxs[0], maxs[1]));
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float factor = lane + 32 * i < used ? fast_exp(maxs[i] - mm) : 0.f;
                factors[wg][lane + 32 * i] = factor;
                ss = fmaf(factor, sums[i], ss);
            }
            ss = warp_sum(ss);
            if (lane == 0) sm.total[wg] = ss;
        }
        sync_wg(wg);
        float c[4] = {};
        const auto accumulate = [&](int j, float4 p) {
            const float factor = factors[wg][j];
            c[0] = fmaf(factor, p.x, c[0]);
            c[1] = fmaf(factor, p.y, c[1]);
            c[2] = fmaf(factor, p.z, c[2]);
            c[3] = fmaf(factor, p.w, c[3]);
        };
        if (used <= kFastSplits) {
#pragma unroll
            for (int i = 0; i < kFastSplits / kGroupWarps; ++i) {
                const int j = lw + kGroupWarps * i;
                if (j < used) accumulate(j, parts[i]);
            }
        } else {
            for (int j = lw; j < used; j += kGroupWarps) {
                accumulate(j, __ldcg(reinterpret_cast<const float4*>(
                                         partial_out + (size_t(head) * kMaxSplits + j) * kHeadDim) +
                                     lane));
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) reduce[wg][lw][lane * 4 + i] = c[i];
        sync_wg(wg);
        const float* r2 = &reduce[wg][0][tid_in_wg];
        const float value2 = (r2[0] + r2[kHeadDim]) + (r2[2 * kHeadDim] + r2[3 * kHeadDim]);
        const float total2 = sm.total[wg];
        const __nv_bfloat16 attn2 = __float2bfloat16(total2 == 0.f ? value2 : value2 / total2);
        out[head * kHeadDim + tid_in_wg] = to_bf16_ftz(fmul(__bfloat162float(attn2), gate_val));
        if (threadIdx.x == 0) counters[kv_head] = 0;
    }
}

}  // namespace mega_attn

// ===========================================================================
// Exported Entry Points
// ===========================================================================

// Win #1A: 16-CTA Zero-Gather FP8 Post-Attention Depth-Gate MLP (24 looped visits)
extern "C" __global__ void SIPHON_CLUSTER16_DIMS(mega::kGateCluster)
    __launch_bounds__(mega::kGateThreads, 1)
depth_gate_mlp_zerogather_fp8_2304(
    const float* blocks, int nb, const __nv_bfloat16* partial_bf16,
    const __nv_bfloat16* __restrict__ conv_weight, float* conv_state,
    const __nv_bfloat16* conv_hidden, float* residual,
    const float* __restrict__ queries,
    const uint8_t* __restrict__ down_weight0, const float* __restrict__ down_scale0,
    const __nv_bfloat16* input0,
    const uint8_t* __restrict__ forget0, const float* __restrict__ forget_scale0,
    const uint8_t* __restrict__ gain0, const float* __restrict__ gain_scale0,
    const float* m, const __nv_bfloat16* __restrict__ norm_weight0, __nv_bfloat16* normed0,
    float eps, float scale) {
    mega::depth_gate_zerogather_fp8_run<true>(
        blocks, nb, partial_bf16, conv_weight, conv_state, conv_hidden, residual, nullptr,
        queries, down_weight0, down_scale0, input0, forget0, forget_scale0, gain0, gain_scale0,
        m, norm_weight0, normed0, eps, scale);
}

// Win #1B: 16-CTA Zero-Gather FP8 Pre-Attention Depth-Gate (24 looped visits)
extern "C" __global__ void SIPHON_CLUSTER16_DIMS(mega::kGateCluster)
    __launch_bounds__(mega::kGateThreads, 1)
depth_gate_pre_zerogather_fp8_2304(
    const float* blocks, int nb, const __nv_bfloat16* partial_bf16, float* normed_partial,
    const float* __restrict__ queries, int q_stride,
    const uint8_t* __restrict__ down_weight0, const uint8_t* __restrict__ down_weight1,
    const uint8_t* __restrict__ down_weight2, const float* __restrict__ down_scale0,
    const float* __restrict__ down_scale1, const float* __restrict__ down_scale2,
    const __nv_bfloat16* input0, const __nv_bfloat16* input1, const __nv_bfloat16* input2,
    const uint8_t* __restrict__ forget0, const uint8_t* __restrict__ forget1,
    const uint8_t* __restrict__ forget2, const float* __restrict__ forget_scale0,
    const float* __restrict__ forget_scale1, const float* __restrict__ forget_scale2,
    const uint8_t* __restrict__ gain0, const uint8_t* __restrict__ gain1,
    const uint8_t* __restrict__ gain2, const float* __restrict__ gain_scale0,
    const float* __restrict__ gain_scale1, const float* __restrict__ gain_scale2,
    const float* m, const __nv_bfloat16* __restrict__ norm_weight0,
    const __nv_bfloat16* __restrict__ norm_weight1, const __nv_bfloat16* __restrict__ norm_weight2,
    __nv_bfloat16* normed0, __nv_bfloat16* normed1, __nv_bfloat16* normed2,
    float eps, float scale) {
    const int g = blockIdx.y;
    const uint8_t* dw = down_weight0;
    const float* dsc = down_scale0;
    const __nv_bfloat16* inp = input0;
    const uint8_t* fw = forget0;
    const float* fsc = forget_scale0;
    const uint8_t* gw = gain0;
    const float* gsc = gain_scale0;
    const __nv_bfloat16* nw = norm_weight0;
    __nv_bfloat16* nm = normed0;
    if (g == 1) {
        dw = down_weight1; dsc = down_scale1; inp = input1;
        fw = forget1; fsc = forget_scale1; gw = gain1; gsc = gain_scale1;
        nw = norm_weight1; nm = normed1;
    } else if (g == 2) {
        dw = down_weight2; dsc = down_scale2; inp = input2;
        fw = forget2; fsc = forget_scale2; gw = gain2; gsc = gain_scale2;
        nw = norm_weight2; nm = normed2;
    }
    mega::depth_gate_zerogather_fp8_run<false>(
        blocks, nb, partial_bf16, nullptr, nullptr, nullptr, nullptr, normed_partial,
        queries + size_t(g) * q_stride, dw, dsc, inp, fw, fsc, gw, gsc,
        m + size_t(g) * mega::kHidden, nw, nm, eps, scale);
}

// Win #2: Fast Single-Row Depth Attention
//   - 4-CTA cluster (160 threads/CTA) on sm_120a
//   - 1-CTA zero-mailbox (576 threads/CTA) on sm_89
#if !SIPHON_SM89
extern "C" __global__ void SIPHON_CLUSTER_DIMS(4) __launch_bounds__(160)
depth_attn_c4_pre_2304(
    const float* blocks, int nb, const __nv_bfloat16* partial_bf16, float* normed_partial,
    const float* __restrict__ queries, int nq,
    __nv_bfloat16* dst0, __nv_bfloat16* dst1, __nv_bfloat16* dst2,
    const __nv_bfloat16* __restrict__ weight0, const __nv_bfloat16* __restrict__ weight1,
    const __nv_bfloat16* __restrict__ weight2, float eps, float scale) {
    mega::depth_attn_fast_run<4, 160, false>(
        blocks, nb, partial_bf16, nullptr, nullptr, nullptr, nullptr, normed_partial,
        queries, nq, dst0, dst1, dst2, weight0, weight1, weight2, eps, scale);
}

extern "C" __global__ void SIPHON_CLUSTER_DIMS(4) __launch_bounds__(160)
depth_attn_c4_conv_2304(
    const float* blocks, int nb, const __nv_bfloat16* partial_bf16,
    const __nv_bfloat16* __restrict__ conv_weight, float* conv_state,
    const __nv_bfloat16* conv_hidden, float* residual,
    const float* __restrict__ queries, __nv_bfloat16* dst0,
    const __nv_bfloat16* __restrict__ weight0, float eps, float scale) {
    mega::depth_attn_fast_run<4, 160, true>(
        blocks, nb, partial_bf16, conv_weight, conv_state, conv_hidden, residual, nullptr,
        queries, 1, dst0, nullptr, nullptr, weight0, nullptr, nullptr, eps, scale);
}
#else
extern "C" __global__ void __launch_bounds__(576, 1)
depth_attn_c1_pre_2304(
    const float* blocks, int nb, const __nv_bfloat16* partial_bf16, float* normed_partial,
    const float* __restrict__ queries, int nq,
    __nv_bfloat16* dst0, __nv_bfloat16* dst1, __nv_bfloat16* dst2,
    const __nv_bfloat16* __restrict__ weight0, const __nv_bfloat16* __restrict__ weight1,
    const __nv_bfloat16* __restrict__ weight2, float eps, float scale) {
    mega::depth_attn_fast_run<1, 576, false>(
        blocks, nb, partial_bf16, nullptr, nullptr, nullptr, nullptr, normed_partial,
        queries, nq, dst0, dst1, dst2, weight0, weight1, weight2, eps, scale);
}

extern "C" __global__ void __launch_bounds__(576, 1)
depth_attn_c1_conv_2304(
    const float* blocks, int nb, const __nv_bfloat16* partial_bf16,
    const __nv_bfloat16* __restrict__ conv_weight, float* conv_state,
    const __nv_bfloat16* conv_hidden, float* residual,
    const float* __restrict__ queries, __nv_bfloat16* dst0,
    const __nv_bfloat16* __restrict__ weight0, float eps, float scale) {
    mega::depth_attn_fast_run<1, 576, true>(
        blocks, nb, partial_bf16, conv_weight, conv_state, conv_hidden, residual, nullptr,
        queries, 1, dst0, nullptr, nullptr, weight0, nullptr, nullptr, eps, scale);
}
#endif

// Win #3: 3-Warp-Group `decode_step_wg3_split_{bf16,fp8,fp4,fp4_g32}`
#define DEFINE_DECODE_WG3(name, ElemT, FmtT)                                                           \
    extern "C" __global__ void __launch_bounds__(mega_attn::kThreads)                                  \
    decode_step_wg3_split_##name(                                                                      \
        const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,                                        \
        const __nv_bfloat16* __restrict__ k_weight, const __nv_bfloat16* __restrict__ v_weight,        \
        const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,                                \
        const float* __restrict__ k_static, const float* __restrict__ v_static,                        \
        float* k_state, float* v_state, const __nv_bfloat16* q_raw,                                    \
        const __nv_bfloat16* __restrict__ q_scale, const __nv_bfloat16* r_raw,                         \
        const __nv_bfloat16* __restrict__ r_scale, const __nv_bfloat16* __restrict__ table,            \
        const __nv_bfloat16* sinks, const __nv_bfloat16* gate, ElemT* k_cache, ElemT* v_cache,         \
        float* partial_out, float* partial_max, float* partial_sum, unsigned* counters,                \
        __nv_bfloat16* out, const unsigned* position, unsigned slots, unsigned window,                 \
        unsigned extent, int log_scale, float alpha, float n_floor, float qk_threshold,                \
        float rel_threshold, float eps, float scale) {                                                 \
        mega_attn::decode_step_wg3_run<FmtT, false>(                                                   \
            k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static, v_static, k_state,       \
            v_state, q_raw, q_scale, r_raw, r_scale, table, sinks, gate, k_cache, v_cache,             \
            partial_out, partial_max, partial_sum, counters, out, position, slots, window, extent,     \
            log_scale, alpha, n_floor, qk_threshold, rel_threshold, eps, scale);                       \
    }
DEFINE_DECODE_WG3(bf16, __nv_bfloat16, mega_attn::Bf16Format)
DEFINE_DECODE_WG3(fp8, uint8_t, mega_attn::Fp8Format)
DEFINE_DECODE_WG3(fp4, uint8_t, mega_attn::Fp4Format)
DEFINE_DECODE_WG3(fp4_g32, uint8_t, mega_attn::Fp4G32Format)
