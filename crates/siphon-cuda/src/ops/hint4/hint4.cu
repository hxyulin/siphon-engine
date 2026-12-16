// Optimized CUDA kernels for HINT4L (`L4G16-H256-B256F`, 4.375 bpw) and
// HINT4XL (`L4G16M8-H256-B256F`, 4.625 bpw) on Ada (`sm_89`) and Blackwell (`sm_120a`).
//
// Format specification (matching TurboNAX `docs/formats/hint4.md` byte-for-byte):
// - Weight codes: 4-bit codes packed in unified `m16n8k32` paired-word order via
//   `hint4_repack_codes_paired` so one VRAM buffer serves BOTH prefill Tensor Core MMA and
//   B=1 decode GEMV with zero duplication.
// - Selectors (`mscales`):
//   - HINT4L:  4-bit selector per 16 weights (`u8 [..., K/32]`, low nibble = even group-16).
//   - HINT4XL: 8-bit selector per 16 weights (`u8 [..., K/16]`).
// - Block scales (`scales`): one `f32` per 256-element K-block (`B256F`).
// - Canonical int8 lookup tables (`HINT4_LUT_G16`, `HINT4_LUT_G16_M8`) live in `hint4_lut.cuh`.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "arch.cuh"
#include "hint4_lut.cuh"
#include "ptx_common.cuh"

namespace {

using siphon_hint4::decode_lut16_8w;
using siphon_hint4::kHint4LutG16;
using siphon_hint4::kHint4LutG16M8;
using siphon_hint4::warp_h256_fwht;
using siphon_ptx::cp_async16_ca_zfill;
using siphon_ptx::cp_async16_cg_evict_zfill;
using siphon_ptx::cp_async16_cg_zfill;
using siphon_ptx::cp_async8_ca_zfill;
using siphon_ptx::cp_async_commit;
using siphon_ptx::cp_async_wait;
using siphon_ptx::evict_first_policy;
using siphon_ptx::ldmatrix_x4;
using siphon_ptx::smem_addr;

__device__ __forceinline__ void mma_s8_s8_s32(int32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0,
                                              uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 ld_streaming_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_evict_u4(const uint4* p, uint64_t policy) {
    uint4 v;
    asm volatile("ld.global.L1::evict_first.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(policy));
    return v;
}

__device__ __forceinline__ float dot_s8x4_h2x2_f32(uint32_t s8x4, __half2 x01, __half2 x23,
                                                   float acc) {
    int b0, b1, b2, b3;
    asm("bfe.s32 %0, %1, 0, 8;" : "=r"(b0) : "r"(s8x4));
    asm("bfe.s32 %0, %1, 8, 8;" : "=r"(b1) : "r"(s8x4));
    asm("bfe.s32 %0, %1, 16, 8;" : "=r"(b2) : "r"(s8x4));
    asm("bfe.s32 %0, %1, 24, 8;" : "=r"(b3) : "r"(s8x4));
    const float2 f01 = __half22float2(x01);
    const float2 f23 = __half22float2(x23);
    acc = __fmaf_rn(float(b0), f01.x, acc);
    acc = __fmaf_rn(float(b1), f01.y, acc);
    acc = __fmaf_rn(float(b2), f23.x, acc);
    acc = __fmaf_rn(float(b3), f23.y, acc);
    return acc;
}

__device__ __forceinline__ float sigmoidf_exact(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf_fast(float x) { return x / (1.0f + __expf(-x)); }

// ---------------------------------------------------------------------------
// 1. Prefill Tensor Core Grouped / Dense GEMM (HINT4L & HINT4XL)
// ---------------------------------------------------------------------------
// Clean 3-stage unrolled cp.async ring (no modulo-3 LDGSTS duplication),
// precomputed pointer increments (no 64-bit IMAD.WIDE in K-loop),
// pure __align__(16) SMEM LDS.128 LUT reads, and 0 register spills.

template <bool kIsXL, int kTileN, int kTileT, int kWarpsN, int kWarpsT>
__device__ void hint4_gemm_b256f_impl(
    const int8_t* __restrict__ X,       // [E, M_e, K]
    const float* __restrict__ Xs,       // [E, K/256, M_e] block-major
    const uint8_t* __restrict__ W,      // [E, N, K/2] paired MMA layout
    const uint8_t* __restrict__ Wsel,   // HINT4L: [E, N, K/32], HINT4XL: [E, N, K/16]
    const float* __restrict__ Ws,       // [E, K/256, N] block-major
    __nv_bfloat16* __restrict__ Out,    // [E, M_e, N]
    int M_e, int N, int K) {
    constexpr int kTileK = 64;
    constexpr int kStages = 3;
    constexpr int kThreads = kWarpsN * kWarpsT * 32;
    constexpr int kWarpN = kTileN / kWarpsN;  // 16
    constexpr int kWarpT = kTileT / kWarpsT;  // 64 or 128
    constexpr int kFrags = kWarpT / 8;        // 8 or 16
    static_assert(kWarpN == 16, "one m16 tile per N-warp");

    const int e = blockIdx.z;
    const int n0 = blockIdx.x * kTileN;
    const int t0 = blockIdx.y * kTileT;
    if (n0 >= N || t0 >= M_e) return;

    constexpr int kWR = 32;
    constexpr int kXR = 64;
    constexpr int kStageW = kTileN * kWR;
    constexpr int kStageX = kTileT * kXR;
    constexpr int kStageBytes = kStageW + kStageX;
    constexpr int kSelRowBytes = kIsXL ? 16 : 8;
    constexpr int kSelSlotBytes = kTileN * kSelRowBytes;
    constexpr int kLutRows = kIsXL ? 256 : 16;

    extern __shared__ __align__(16) uint4 smem_u4[];
    uint8_t* const smem = reinterpret_cast<uint8_t*>(smem_u4);
    const uint32_t smem0 = smem_addr(smem);
    uint8_t* const sel_slots = smem + kStages * kStageBytes;
    uint4* const smem_lut = reinterpret_cast<uint4*>(sel_slots + 2 * kSelSlotBytes);

    const int tid = threadIdx.x;
    const uint4* const src_lut =
        reinterpret_cast<const uint4*>(kIsXL ? kHint4LutG16M8 : kHint4LutG16);
    if constexpr (kLutRows <= kThreads) {
        if (tid < kLutRows) smem_lut[tid] = src_lut[tid];
    } else {
        static_assert(kLutRows % kThreads == 0);
#pragma unroll
        for (int p = 0; p < kLutRows / kThreads; ++p) {
            smem_lut[p * kThreads + tid] = src_lut[p * kThreads + tid];
        }
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wn = warp % kWarpsN;
    const int wt = warp / kWarpsN;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int col0 = wn * 16;
    const int pair0 = wt * kWarpT;

    const int blocks_k = K >> 8;
    const int stages = K / kTileK;
    const size_t k_half = size_t(K >> 1);
    const size_t k_sel = size_t(kIsXL ? (K >> 4) : (K >> 5));

    const int8_t* const X_e = X + size_t(e) * size_t(M_e) * K;
    const uint8_t* const W_e = W + size_t(e) * size_t(N) * k_half;
    const uint8_t* const Wsel_e = Wsel + size_t(e) * size_t(N) * k_sel;
    __nv_bfloat16* const O_e = Out + size_t(e) * size_t(M_e) * N;

    // Precompute scale pointers once outside K-loop (eliminates 64-bit IMAD.WIDE in hot loop!).
    const int r0_gl = n0 + col0 + g;
    const int r1_gl = r0_gl + 8;
    const float* ws0_ptr = Ws + size_t(e) * size_t(blocks_k) * N + r0_gl;
    const float* ws1_ptr = Ws + size_t(e) * size_t(blocks_k) * N + r1_gl;
    const float* xs_base = Xs + size_t(e) * size_t(blocks_k) * M_e;

    auto woff = [](int r, int u) { return r * kWR + ((u ^ ((r >> 2) & 1)) << 4); };
    auto xoff = [](int p, int u) { return kStageW + p * kXR + ((u ^ ((p >> 1) & 3)) << 4); };

    auto load_stage = [&](int idx, int st) {
        const uint32_t base = smem0 + st * kStageBytes;
        constexpr int kWChunks = kTileN * 2;
        static_assert(kWChunks % kThreads == 0 || kWChunks < kThreads);
        if constexpr (kWChunks >= kThreads) {
#pragma unroll
            for (int p = 0; p < kWChunks / kThreads; ++p) {
                const int c = p * kThreads + tid;
                const int wr = c >> 1;
                const int wu = c & 1;
                cp_async16_cg_zfill(base + woff(wr, wu),
                                    W_e + size_t(n0 + wr) * k_half + idx * kWR + wu * 16,
                                    (n0 + wr < N) ? 16 : 0);
            }
        } else {
            if (tid < kWChunks) {
                const int wr = tid >> 1;
                const int wu = tid & 1;
                cp_async16_cg_zfill(base + woff(wr, wu),
                                    W_e + size_t(n0 + wr) * k_half + idx * kWR + wu * 16,
                                    (n0 + wr < N) ? 16 : 0);
            }
        }
        constexpr int kXChunks = kTileT * 4;
        static_assert(kXChunks % kThreads == 0);
#pragma unroll
        for (int p = 0; p < kXChunks / kThreads; ++p) {
            const int c = p * kThreads + tid;
            const int xr = c >> 2;
            const int xu = c & 3;
            cp_async16_cg_zfill(base + xoff(xr, xu),
                                X_e + size_t(t0 + xr) * K + idx * kXR + xu * 16,
                                (t0 + xr < M_e) ? 16 : 0);
        }
        if ((idx & 3) == 0 && tid < kTileN) {
            const int sc_slot = (idx >> 2) & 1;
            if constexpr (kIsXL) {
                cp_async16_ca_zfill(sel_slots + sc_slot * kSelSlotBytes + tid * 16,
                                    Wsel_e + size_t(n0 + tid) * k_sel + idx * 4,
                                    (n0 + tid < N) ? 16 : 0);
            } else {
                cp_async8_ca_zfill(sel_slots + sc_slot * kSelSlotBytes + tid * 8,
                                   Wsel_e + size_t(n0 + tid) * k_sel + idx * 2,
                                   (n0 + tid < N) ? 8 : 0);
            }
        }
        cp_async_commit();
    };

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < stages) {
            load_stage(s, s);
        } else {
            cp_async_commit();
        }
    }

    int32_t iacc[kFrags][4] = {};
    float facc[kFrags][4] = {};

    const int a_row = col0 + (lane & 15);
    const int b_pair_base = pair0 + (lane & 7) + ((lane >> 4) << 3);
    const int b_u_half = (lane >> 3) & 1;

    auto compute_stage = [&](int idx, int st) {
        const uint32_t base = smem0 + st * kStageBytes;
        const uint8_t* const sel_slot = sel_slots + ((idx >> 2) & 1) * kSelSlotBytes;
        uint32_t r[4];
        ldmatrix_x4(r, base + woff(a_row, lane >> 4));

        [[maybe_unused]] uint16_t sel_h0_16 = 0, sel_h1_16 = 0;
        [[maybe_unused]] uint32_t sel_h0_32 = 0, sel_h1_32 = 0;
        if constexpr (!kIsXL) {
            sel_h0_16 =
                *reinterpret_cast<const uint16_t*>(sel_slot + (col0 + g) * 8 + (idx & 3) * 2);
            sel_h1_16 =
                *reinterpret_cast<const uint16_t*>(sel_slot + (col0 + g + 8) * 8 + (idx & 3) * 2);
        } else {
            sel_h0_32 =
                *reinterpret_cast<const uint32_t*>(sel_slot + (col0 + g) * 16 + (idx & 3) * 4);
            sel_h1_32 =
                *reinterpret_cast<const uint32_t*>(sel_slot + (col0 + g + 8) * 16 + (idx & 3) * 4);
        }

        const bool is_fold = ((idx & 3) == 3);
        float ws0_pf = 0.0f, ws1_pf = 0.0f;
        if (is_fold) {
            ws0_pf = (r0_gl < N) ? __ldg(ws0_ptr) : 0.0f;
            ws1_pf = (r1_gl < N) ? __ldg(ws1_ptr) : 0.0f;
            ws0_ptr += N;
            ws1_ptr += N;
        }

#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t a_u[4];
            uint32_t s00, s01, s10, s11;
            if constexpr (!kIsXL) {
                const uint32_t b0 = (sel_h0_16 >> (8 * s)) & 0xFFu;
                const uint32_t b1 = (sel_h1_16 >> (8 * s)) & 0xFFu;
                s00 = b0 & 0xFu;
                s01 = b0 >> 4;
                s10 = b1 & 0xFu;
                s11 = b1 >> 4;
            } else {
                const uint32_t b0 = (sel_h0_32 >> (16 * s)) & 0xFFFFu;
                const uint32_t b1 = (sel_h1_32 >> (16 * s)) & 0xFFFFu;
                s00 = b0 & 0xFFu;
                s01 = b0 >> 8;
                s10 = b1 & 0xFFu;
                s11 = b1 >> 8;
            }
            decode_lut16_8w(r[2 * s + 0], smem_lut[s00], smem_lut[s01], a_u[0], a_u[2]);
            decode_lut16_8w(r[2 * s + 1], smem_lut[s10], smem_lut[s11], a_u[1], a_u[3]);

            constexpr int kQCount = kFrags / 2;
            uint32_t b[2][4];
            ldmatrix_x4(b[0], base + xoff(b_pair_base, 2 * s + b_u_half));
#pragma unroll
            for (int q = 0; q < kQCount; ++q) {
                const int cur = q & 1;
                if (q + 1 < kQCount) {
                    ldmatrix_x4(b[cur ^ 1],
                                base + xoff(b_pair_base + 16 * (q + 1), 2 * s + b_u_half));
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    mma_s8_s8_s32(iacc[2 * q + h], a_u, b[cur][2 * h], b[cur][2 * h + 1]);
                }
            }
        }

        if (is_fold) {
#pragma unroll
            for (int j = 0; j < kFrags; ++j) {
                const int p0 = t0 + pair0 + j * 8 + 2 * t;
                const int p1 = p0 + 1;
                const float xs0 = (p0 < M_e) ? __ldg(xs_base + p0) : 0.0f;
                const float xs1 = (p1 < M_e) ? __ldg(xs_base + p1) : 0.0f;
                facc[j][0] = __fmaf_rn(float(iacc[j][0]), ws0_pf * xs0, facc[j][0]);
                facc[j][1] = __fmaf_rn(float(iacc[j][1]), ws0_pf * xs1, facc[j][1]);
                facc[j][2] = __fmaf_rn(float(iacc[j][2]), ws1_pf * xs0, facc[j][2]);
                facc[j][3] = __fmaf_rn(float(iacc[j][3]), ws1_pf * xs1, facc[j][3]);
                iacc[j][0] = iacc[j][1] = iacc[j][2] = iacc[j][3] = 0;
            }
            xs_base += M_e;
        }
    };

    // Ring stage tracked with cheap integer wrap (zero modulo-3 division / zero code bloat).
    // Empty commit in tail keeps exactly kStages groups in flight so wait<kStages - 1> hides 2 loads.
    int st = 0;
    int next_st = kStages - 1;
    for (int idx = 0; idx < stages; ++idx) {
        const int next_idx = idx + (kStages - 1);
        if (next_idx < stages) {
            load_stage(next_idx, next_st);
            if (++next_st == kStages) next_st = 0;
        } else {
            cp_async_commit();
        }
        cp_async_wait<kStages - 1>();
        __syncthreads();
        compute_stage(idx, st);
        if (++st == kStages) st = 0;
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < kFrags; ++j) {
        const int p0 = t0 + pair0 + j * 8 + 2 * t;
        const int p1 = p0 + 1;
        if (p0 < M_e && r0_gl < N) O_e[size_t(p0) * N + r0_gl] = __float2bfloat16_rn(facc[j][0]);
        if (p1 < M_e && r0_gl < N) O_e[size_t(p1) * N + r0_gl] = __float2bfloat16_rn(facc[j][1]);
        if (p0 < M_e && r1_gl < N) O_e[size_t(p0) * N + r1_gl] = __float2bfloat16_rn(facc[j][2]);
        if (p1 < M_e && r1_gl < N) O_e[size_t(p1) * N + r1_gl] = __float2bfloat16_rn(facc[j][3]);
    }
}

// ---------------------------------------------------------------------------
// 2. Fused MoE gate_up + SwiGLU Prefill Grouped GEMM
// ---------------------------------------------------------------------------
// Supports two tile geometries:
// - 128x64 (`kHalfN=64, kTileT=64`, 256 threads = 8 warps): optimal for small M_e (<= 128).
// - 64x128 (`kHalfN=32, kTileT=128`, 128 threads = 4 warps): 2x W reuse -> ~321 TFLOP/s on sm_89!
// Half the warps compute `gate`, the other half compute `up`, sharing ONE X tile in SMEM,
// then fuse `silu(bf16(gate)) * bf16(up)` in SMEM before coalesced `uint4` writes to `Mid`.

template <bool kIsXL, int kHalfN, int kTileT>
__device__ void hint4_moe_gate_up_swiglu_prefill_impl(
    const int8_t* __restrict__ X,       // [E, M_e, K]
    const float* __restrict__ Xs,       // [E, K/256, M_e]
    const uint8_t* __restrict__ W_gu,   // [E, 2*inter, K/2] paired MMA layout
    const uint8_t* __restrict__ Sel_gu, // HINT4L: [E, 2*inter, K/32], HINT4XL: [E, 2*inter, K/16]
    const float* __restrict__ Sc_gu,    // [E, K/256, 2*inter] block-major
    __nv_bfloat16* __restrict__ Mid,    // [E, M_e, inter]
    int M_e, int inter, int K) {
    constexpr int kTileN = kHalfN * 2;
    constexpr int kTileK = 64;
    constexpr int kStages = 3;
    constexpr int kWarpsHalf = kHalfN / 16;  // 4 for 128x64, 2 for 64x128
    constexpr int kWarps = kWarpsHalf * 2;
    constexpr int kThreads = kWarps * 32;
    constexpr int kFrags = kTileT / 8;  // 8 or 16
    constexpr int kWR = 32;
    constexpr int kXR = 64;
    constexpr int kStageW = kTileN * kWR;
    constexpr int kStageX = kTileT * kXR;
    constexpr int kStageBytes = kStageW + kStageX;
    constexpr int kSelRowBytes = kIsXL ? 16 : 8;
    constexpr int kSelSlotBytes = kTileN * kSelRowBytes;
    constexpr int kLutRows = kIsXL ? 256 : 16;

    const int e = blockIdx.z;
    const int n0 = blockIdx.x * kHalfN;
    const int t0 = blockIdx.y * kTileT;
    if (n0 >= inter || t0 >= M_e) return;

    extern __shared__ __align__(16) uint4 smem_u4[];
    uint8_t* const smem = reinterpret_cast<uint8_t*>(smem_u4);
    const uint32_t smem0 = smem_addr(smem);
    uint8_t* const sel_slots = smem + kStages * kStageBytes;
    uint4* const smem_lut = reinterpret_cast<uint4*>(sel_slots + 2 * kSelSlotBytes);

    const int tid = threadIdx.x;
    const uint4* const src_lut =
        reinterpret_cast<const uint4*>(kIsXL ? kHint4LutG16M8 : kHint4LutG16);
    if constexpr (kLutRows <= kThreads) {
        if (tid < kLutRows) smem_lut[tid] = src_lut[tid];
    } else {
        static_assert(kLutRows % kThreads == 0);
#pragma unroll
        for (int p = 0; p < kLutRows / kThreads; ++p) {
            smem_lut[p * kThreads + tid] = src_lut[p * kThreads + tid];
        }
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int is_up = (warp >= kWarpsHalf) ? 1 : 0;
    const int local_n = (warp - is_up * kWarpsHalf) * 16;
    const int col0 = warp * 16;

    const int blocks_k = K >> 8;
    const int stages = K / kTileK;
    const int total_n = 2 * inter;
    const size_t k_half = size_t(K >> 1);
    const size_t k_sel = size_t(kIsXL ? (K >> 4) : (K >> 5));

    const int8_t* const X_e = X + size_t(e) * size_t(M_e) * K;
    const uint8_t* const W_e = W_gu + size_t(e) * size_t(total_n) * k_half;
    const uint8_t* const Wsel_e = Sel_gu + size_t(e) * size_t(total_n) * k_sel;
    __nv_bfloat16* const Mid_e = Mid + size_t(e) * size_t(M_e) * inter;

    const int w_row_gl0 = is_up * inter + n0 + local_n + g;
    const int w_row_gl1 = w_row_gl0 + 8;
    const float* ws0_ptr = Sc_gu + size_t(e) * size_t(blocks_k) * total_n + w_row_gl0;
    const float* ws1_ptr = Sc_gu + size_t(e) * size_t(blocks_k) * total_n + w_row_gl1;
    const float* xs_base = Xs + size_t(e) * size_t(blocks_k) * M_e;

    auto woff = [](int r, int u) { return r * kWR + ((u ^ ((r >> 2) & 1)) << 4); };
    auto xoff = [](int p, int u) { return kStageW + p * kXR + ((u ^ ((p >> 1) & 3)) << 4); };

    // kTileN * 2 == kThreads for both (128x64 -> 256) and (64x128 -> 128).
    static_assert(kTileN * 2 == kThreads);
    const int cp_wr = tid >> 1;
    const int cp_wu = tid & 1;
    const int cp_w_local = (cp_wr < kHalfN) ? cp_wr : (cp_wr - kHalfN);
    const int cp_w_gl = (cp_wr < kHalfN) ? (n0 + cp_w_local) : (inter + n0 + cp_w_local);
    const bool cp_w_ok = (n0 + cp_w_local) < inter;

    const int cp_sel_local = (tid < kHalfN) ? tid : (tid - kHalfN);
    const int cp_sel_gl = (tid < kHalfN) ? (n0 + cp_sel_local) : (inter + n0 + cp_sel_local);
    const bool cp_sel_ok = (tid < kTileN) && ((n0 + cp_sel_local) < inter);

    constexpr int kXChunks = kTileT * 4;
    static_assert(kXChunks % kThreads == 0);

    auto load_stage = [&](int idx, int st) {
        const uint32_t base = smem0 + st * kStageBytes;
        cp_async16_cg_zfill(base + woff(cp_wr, cp_wu),
                            W_e + size_t(cp_w_gl) * k_half + idx * kWR + cp_wu * 16,
                            cp_w_ok ? 16 : 0);
#pragma unroll
        for (int p = 0; p < kXChunks / kThreads; ++p) {
            const int c = p * kThreads + tid;
            const int xr = c >> 2;
            const int xu = c & 3;
            cp_async16_cg_zfill(base + xoff(xr, xu),
                                X_e + size_t(t0 + xr) * K + idx * kXR + xu * 16,
                                (t0 + xr < M_e) ? 16 : 0);
        }
        if ((idx & 3) == 0 && tid < kTileN) {
            const int sc_slot = (idx >> 2) & 1;
            if constexpr (kIsXL) {
                cp_async16_ca_zfill(sel_slots + sc_slot * kSelSlotBytes + tid * 16,
                                    Wsel_e + size_t(cp_sel_gl) * k_sel + idx * 4,
                                    cp_sel_ok ? 16 : 0);
            } else {
                cp_async8_ca_zfill(sel_slots + sc_slot * kSelSlotBytes + tid * 8,
                                   Wsel_e + size_t(cp_sel_gl) * k_sel + idx * 2,
                                   cp_sel_ok ? 8 : 0);
            }
        }
        cp_async_commit();
    };

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < stages) {
            load_stage(s, s);
        } else {
            cp_async_commit();
        }
    }

    int32_t iacc[kFrags][4] = {};
    float facc[kFrags][4] = {};

    const int a_row = col0 + (lane & 15);
    const int b_pair = (lane & 7) + ((lane >> 4) << 3);
    const int b_u_half = (lane >> 3) & 1;

    int st = 0;
    int next_st = kStages - 1;
    for (int idx = 0; idx < stages; ++idx) {
        const int next_idx = idx + (kStages - 1);
        if (next_idx < stages) {
            load_stage(next_idx, next_st);
            if (++next_st == kStages) next_st = 0;
        } else {
            cp_async_commit();
        }
        cp_async_wait<kStages - 1>();
        __syncthreads();

        const uint32_t base = smem0 + st * kStageBytes;
        const uint8_t* const sel_slot = sel_slots + ((idx >> 2) & 1) * kSelSlotBytes;
        uint32_t r[4];
        ldmatrix_x4(r, base + woff(a_row, lane >> 4));

        [[maybe_unused]] uint16_t sel_h0_16 = 0, sel_h1_16 = 0;
        [[maybe_unused]] uint32_t sel_h0_32 = 0, sel_h1_32 = 0;
        if constexpr (!kIsXL) {
            sel_h0_16 =
                *reinterpret_cast<const uint16_t*>(sel_slot + (col0 + g) * 8 + (idx & 3) * 2);
            sel_h1_16 =
                *reinterpret_cast<const uint16_t*>(sel_slot + (col0 + g + 8) * 8 + (idx & 3) * 2);
        } else {
            sel_h0_32 =
                *reinterpret_cast<const uint32_t*>(sel_slot + (col0 + g) * 16 + (idx & 3) * 4);
            sel_h1_32 =
                *reinterpret_cast<const uint32_t*>(sel_slot + (col0 + g + 8) * 16 + (idx & 3) * 4);
        }

        const bool is_fold = ((idx & 3) == 3);
        float ws0_pf = 0.0f, ws1_pf = 0.0f;
        if (is_fold) {
            ws0_pf = (n0 + local_n + g < inter) ? __ldg(ws0_ptr) : 0.0f;
            ws1_pf = (n0 + local_n + g + 8 < inter) ? __ldg(ws1_ptr) : 0.0f;
            ws0_ptr += total_n;
            ws1_ptr += total_n;
        }

#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t a_u[4];
            uint32_t s00, s01, s10, s11;
            if constexpr (!kIsXL) {
                const uint32_t b0 = (sel_h0_16 >> (8 * s)) & 0xFFu;
                const uint32_t b1 = (sel_h1_16 >> (8 * s)) & 0xFFu;
                s00 = b0 & 0xFu;
                s01 = b0 >> 4;
                s10 = b1 & 0xFu;
                s11 = b1 >> 4;
            } else {
                const uint32_t b0 = (sel_h0_32 >> (16 * s)) & 0xFFFFu;
                const uint32_t b1 = (sel_h1_32 >> (16 * s)) & 0xFFFFu;
                s00 = b0 & 0xFFu;
                s01 = b0 >> 8;
                s10 = b1 & 0xFFu;
                s11 = b1 >> 8;
            }
            decode_lut16_8w(r[2 * s + 0], smem_lut[s00], smem_lut[s01], a_u[0], a_u[2]);
            decode_lut16_8w(r[2 * s + 1], smem_lut[s10], smem_lut[s11], a_u[1], a_u[3]);

            constexpr int kQCount = kFrags / 2;
            uint32_t b[2][4];
            ldmatrix_x4(b[0], base + xoff(b_pair, 2 * s + b_u_half));
#pragma unroll
            for (int q = 0; q < kQCount; ++q) {
                const int cur = q & 1;
                if (q + 1 < kQCount) {
                    ldmatrix_x4(b[cur ^ 1], base + xoff(b_pair + 16 * (q + 1), 2 * s + b_u_half));
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    mma_s8_s8_s32(iacc[2 * q + h], a_u, b[cur][2 * h], b[cur][2 * h + 1]);
                }
            }
        }

        if (is_fold) {
#pragma unroll
            for (int j = 0; j < kFrags; ++j) {
                const int p0 = t0 + j * 8 + 2 * t;
                const int p1 = p0 + 1;
                const float xs0 = (p0 < M_e) ? __ldg(xs_base + p0) : 0.0f;
                const float xs1 = (p1 < M_e) ? __ldg(xs_base + p1) : 0.0f;
                facc[j][0] = __fmaf_rn(float(iacc[j][0]), ws0_pf * xs0, facc[j][0]);
                facc[j][1] = __fmaf_rn(float(iacc[j][1]), ws0_pf * xs1, facc[j][1]);
                facc[j][2] = __fmaf_rn(float(iacc[j][2]), ws1_pf * xs0, facc[j][2]);
                facc[j][3] = __fmaf_rn(float(iacc[j][3]), ws1_pf * xs1, facc[j][3]);
                iacc[j][0] = iacc[j][1] = iacc[j][2] = iacc[j][3] = 0;
            }
            xs_base += M_e;
        }
        if (++st == kStages) st = 0;
        __syncthreads();
    }

    // Fused SwiGLU epilogue in SMEM (reuses smem[0..<=18.4 KiB] < loop SMEM).
    constexpr int kPadStride = kHalfN + 4;
    __nv_bfloat16* const st_gate = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* const st_up = st_gate + kTileT * kPadStride;
    __nv_bfloat16* const my_st = is_up ? st_up : st_gate;
    const int lr0 = local_n + g;
#pragma unroll
    for (int j = 0; j < kFrags; ++j) {
        const int p0 = j * 8 + 2 * t;
        my_st[p0 * kPadStride + lr0] = __float2bfloat16_rn(facc[j][0]);
        my_st[(p0 + 1) * kPadStride + lr0] = __float2bfloat16_rn(facc[j][1]);
        my_st[p0 * kPadStride + lr0 + 8] = __float2bfloat16_rn(facc[j][2]);
        my_st[(p0 + 1) * kPadStride + lr0 + 8] = __float2bfloat16_rn(facc[j][3]);
    }
    __syncthreads();

    constexpr int kCols8 = kHalfN / 8;  // 8 for 128x64, 4 for 64x128
    constexpr int kOutPasses = (kTileT * kCols8) / kThreads;
    static_assert((kTileT * kCols8) % kThreads == 0);
#pragma unroll
    for (int p = 0; p < kOutPasses; ++p) {
        const int idx = p * kThreads + tid;
        const int lp = idx / kCols8;
        const int lc = (idx % kCols8) * 8;
        if (t0 + lp < M_e && n0 + lc < inter) {
            __nv_bfloat16 out8[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float gv = __bfloat162float(st_gate[lp * kPadStride + lc + i]);
                const float uv = __bfloat162float(st_up[lp * kPadStride + lc + i]);
                out8[i] = __float2bfloat16_rn(siluf_fast(gv) * uv);
            }
            *reinterpret_cast<uint4*>(Mid_e + size_t(t0 + lp) * inter + n0 + lc) =
                *reinterpret_cast<const uint4*>(out8);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. High-Bandwidth B=1 MoE Decode GEMV Kernels (Fused H256 + W4A8 dp4a / W4A16)
// ---------------------------------------------------------------------------
// Fuses H256 activation rotation directly into the CTA prologue while hiding its latency
// behind the cold DRAM prefetch of the first weight row (`ld.global.cs.v4.u32`).
// Eliminates separate H256 kernel launches and intermediate quantized activation buffers.

template <bool kIsXL, bool kW4A16>
__device__ void hint4_moe_gate_up_swiglu_decode_impl(
    const __nv_bfloat16* __restrict__ X_bf16, // [2048] unrotated BF16 activation
    const int32_t* __restrict__ topk_ids,     // [top_k]
    const uint8_t* __restrict__ W_gu,         // [E, 2*inter, 1024] paired layout
    const uint8_t* __restrict__ Sel_gu,       // HINT4L: [E, 2*inter, 64], HINT4XL: [E, 2*inter, 128]
    const float* __restrict__ Sc_gu,          // [E, 2*inter, 8]
    __nv_bfloat16* __restrict__ Mid,          // [top_k, inter]
    int inter) {
    constexpr int K = 2048;
    constexpr int kWarpsPerCta = 8;
    constexpr int kRowsPerWarp = 2;
    constexpr int kLutRows = kIsXL ? 256 : 16;
    constexpr int kXBytes = kW4A16 ? (K * 2) : K;
    constexpr int kSelRow = kIsXL ? 128 : 64;

    extern __shared__ __align__(16) uint4 smem_u4[];
    uint8_t* const x_smem = reinterpret_cast<uint8_t*>(smem_u4);
    float* const xs_smem = reinterpret_cast<float*>(x_smem + kXBytes);
    uint4* const lut_smem = reinterpret_cast<uint4*>(x_smem + kXBytes + (kW4A16 ? 0 : 64));

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = blockIdx.y;
    const int e = topk_ids[slot];
    const size_t expert_rows = size_t(2) * inter;
    const int blk0 = lane >> 3;
    const int blk1 = blk0 + 4;
    const int chunk = lane & 7;
    const uint64_t policy = evict_first_policy();

    auto load_row_dp4a = [&](int row, uint4& wg0, uint4& wg1, uint4& wu0, uint4& wu1,
                             uint32_t& sg0_a, uint32_t& sg0_b, uint32_t& sg1_a, uint32_t& sg1_b,
                             uint32_t& su0_a, uint32_t& su0_b, uint32_t& su1_a, uint32_t& su1_b,
                             float& fg0, float& fg1, float& fu0, float& fu1) {
        const size_t g_idx = size_t(e) * expert_rows + row;
        const size_t u_idx = g_idx + inter;
        const uint8_t* const wg = W_gu + g_idx * 1024;
        const uint8_t* const wu = W_gu + u_idx * 1024;
        wg0 = ld_evict_u4(reinterpret_cast<const uint4*>(wg + lane * 16), policy);
        wg1 = ld_evict_u4(reinterpret_cast<const uint4*>(wg + 512 + lane * 16), policy);
        wu0 = ld_evict_u4(reinterpret_cast<const uint4*>(wu + lane * 16), policy);
        wu1 = ld_evict_u4(reinterpret_cast<const uint4*>(wu + 512 + lane * 16), policy);
        const uint8_t* const sg = Sel_gu + g_idx * kSelRow;
        const uint8_t* const su = Sel_gu + u_idx * kSelRow;
        if constexpr (!kIsXL) {
            uint8_t b = __ldg(sg + lane);
            sg0_a = b & 15;
            sg0_b = b >> 4;
            b = __ldg(sg + 32 + lane);
            sg1_a = b & 15;
            sg1_b = b >> 4;
            b = __ldg(su + lane);
            su0_a = b & 15;
            su0_b = b >> 4;
            b = __ldg(su + 32 + lane);
            su1_a = b & 15;
            su1_b = b >> 4;
        } else {
            uint16_t p = __ldg(reinterpret_cast<const uint16_t*>(sg + lane * 2));
            sg0_a = p & 255;
            sg0_b = p >> 8;
            p = __ldg(reinterpret_cast<const uint16_t*>(sg + 64 + lane * 2));
            sg1_a = p & 255;
            sg1_b = p >> 8;
            p = __ldg(reinterpret_cast<const uint16_t*>(su + lane * 2));
            su0_a = p & 255;
            su0_b = p >> 8;
            p = __ldg(reinterpret_cast<const uint16_t*>(su + 64 + lane * 2));
            su1_a = p & 255;
            su1_b = p >> 8;
        }
        fg0 = (chunk == 0) ? __ldg(Sc_gu + g_idx * 8 + blk0) : 0.0f;
        fg1 = (chunk == 0) ? __ldg(Sc_gu + g_idx * 8 + blk1) : 0.0f;
        fu0 = (chunk == 0) ? __ldg(Sc_gu + u_idx * 8 + blk0) : 0.0f;
        fu1 = (chunk == 0) ? __ldg(Sc_gu + u_idx * 8 + blk1) : 0.0f;
    };

    // Issue cold DRAM fetch for ALL of row 0 (weights + selectors + scales) BEFORE the H256 FWHT
    // prologue so GDDR6X latency completely overlaps the Hadamard rotation + LUT load!
    const int row0 = (blockIdx.x * kWarpsPerCta + warp) * kRowsPerWarp;
    uint4 wg0_c = {0, 0, 0, 0}, wg1_c = {0, 0, 0, 0}, wu0_c = {0, 0, 0, 0}, wu1_c = {0, 0, 0, 0};
    uint32_t sg0_ac = 0, sg0_bc = 0, sg1_ac = 0, sg1_bc = 0;
    uint32_t su0_ac = 0, su0_bc = 0, su1_ac = 0, su1_bc = 0;
    float fg0_c = 0.0f, fg1_c = 0.0f, fu0_c = 0.0f, fu1_c = 0.0f;
    if constexpr (!kW4A16) {
        if (row0 < inter) {
            load_row_dp4a(row0, wg0_c, wg1_c, wu0_c, wu1_c, sg0_ac, sg0_bc, sg1_ac, sg1_bc, su0_ac,
                          su0_bc, su1_ac, su1_bc, fg0_c, fg1_c, fu0_c, fu1_c);
        }
    }

    // Fused H256 rotation in CTA prologue: 8 warps = 8 blocks of 256 elements (1 pass!).
    {
        const int k_base = (warp << 8) + (lane << 3);
        const uint4 raw = *reinterpret_cast<const uint4*>(X_bf16 + k_base);
        const __nv_bfloat162* const hp = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float v[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[2 * i + 0] = __bfloat162float(hp[i].x);
            v[2 * i + 1] = __bfloat162float(hp[i].y);
        }
        warp_h256_fwht(v, k_base);
        if constexpr (!kW4A16) {
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
            }
            const float sc = fmaxf(amax / 127.0f, 1e-20f);
            const float inv = 1.0f / sc;
            int8_t q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[i] * inv))));
            }
            uint2 pk;
            static_assert(sizeof(pk) == sizeof(q));
            memcpy(&pk, q, 8);
            *reinterpret_cast<uint2*>(x_smem + k_base) = pk;
            if (lane == 0) xs_smem[warp] = sc;
        } else {
            __half2 h4[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                h4[i] = __floats2half2_rn(v[2 * i + 0], v[2 * i + 1]);
            }
            *reinterpret_cast<uint4*>(x_smem + k_base * 2) = *reinterpret_cast<const uint4*>(h4);
        }
    }

    const uint4* const src_lut =
        reinterpret_cast<const uint4*>(kIsXL ? kHint4LutG16M8 : kHint4LutG16);
    if (tid < kLutRows) lut_smem[tid] = src_lut[tid];
    __syncthreads();

    auto eval_half = [&](uint4 w16, uint32_t s0, uint32_t s1, int k_off, float sc) -> float {
        const uint4 r0 = lut_smem[s0];
        const uint4 r1 = lut_smem[s1];
        const uint32_t wv[4] = {w16.x, w16.y, w16.z, w16.w};
        if constexpr (!kW4A16) {
            const uint4 xl = *reinterpret_cast<const uint4*>(x_smem + k_off);
            const uint4 xh = *reinterpret_cast<const uint4*>(x_smem + k_off + 16);
            const uint32_t xlo[4] = {xl.x, xl.y, xl.z, xl.w};
            const uint32_t xhi[4] = {xh.x, xh.y, xh.z, xh.w};
            int32_t iacc = 0;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                uint32_t d0, d1;
                decode_lut16_8w(wv[t], r0, r1, d0, d1);
                iacc = __dp4a(static_cast<int32_t>(d0), static_cast<int32_t>(xlo[t]), iacc);
                iacc = __dp4a(static_cast<int32_t>(d1), static_cast<int32_t>(xhi[t]), iacc);
            }
            iacc += __shfl_xor_sync(0xffffffffu, iacc, 1);
            iacc += __shfl_xor_sync(0xffffffffu, iacc, 2);
            iacc += __shfl_xor_sync(0xffffffffu, iacc, 4);
            return (chunk == 0) ? (float(iacc) * sc) : 0.0f;
        } else {
            const __half2* const xlo = reinterpret_cast<const __half2*>(x_smem + k_off * 2);
            const __half2* const xhi = reinterpret_cast<const __half2*>(x_smem + (k_off + 16) * 2);
            float acc = 0.0f;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                uint32_t d0, d1;
                decode_lut16_8w(wv[t], r0, r1, d0, d1);
                acc = dot_s8x4_h2x2_f32(d0, xlo[2 * t], xlo[2 * t + 1], acc);
                acc = dot_s8x4_h2x2_f32(d1, xhi[2 * t], xhi[2 * t + 1], acc);
            }
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            acc += __shfl_xor_sync(0xffffffffu, acc, 4);
            return (chunk == 0) ? (acc * sc) : 0.0f;
        }
    };

    if constexpr (!kW4A16) {
        const float xs0 = xs_smem[blk0];
        const float xs1 = xs_smem[blk1];
#pragma unroll
        for (int ri = 0; ri < kRowsPerWarp; ++ri) {
            const int row = row0 + ri;
            if (row >= inter) break;

            // Pipeline row 1 DRAM fetch BEFORE computing row 0 so GDDR6X latency is 100% hidden!
            uint4 wg0_n = {0, 0, 0, 0}, wg1_n = {0, 0, 0, 0}, wu0_n = {0, 0, 0, 0},
                  wu1_n = {0, 0, 0, 0};
            uint32_t sg0_an = 0, sg0_bn = 0, sg1_an = 0, sg1_bn = 0;
            uint32_t su0_an = 0, su0_bn = 0, su1_an = 0, su1_bn = 0;
            float fg0_n = 0.0f, fg1_n = 0.0f, fu0_n = 0.0f, fu1_n = 0.0f;
            if (ri + 1 < kRowsPerWarp && row + 1 < inter) {
                load_row_dp4a(row + 1, wg0_n, wg1_n, wu0_n, wu1_n, sg0_an, sg0_bn, sg1_an, sg1_bn,
                              su0_an, su0_bn, su1_an, su1_bn, fg0_n, fg1_n, fu0_n, fu1_n);
            }

            float g_val = eval_half(wg0_c, sg0_ac, sg0_bc, lane * 32, fg0_c * xs0) +
                          eval_half(wg1_c, sg1_ac, sg1_bc, 1024 + lane * 32, fg1_c * xs1);
            float u_val = eval_half(wu0_c, su0_ac, su0_bc, lane * 32, fu0_c * xs0) +
                          eval_half(wu1_c, su1_ac, su1_bc, 1024 + lane * 32, fu1_c * xs1);

            g_val += __shfl_xor_sync(0xffffffffu, g_val, 8);
            g_val += __shfl_xor_sync(0xffffffffu, g_val, 16);
            u_val += __shfl_xor_sync(0xffffffffu, u_val, 8);
            u_val += __shfl_xor_sync(0xffffffffu, u_val, 16);
            if (lane == 0) {
                Mid[size_t(slot) * inter + row] = __float2bfloat16_rn(siluf_fast(g_val) * u_val);
            }

            wg0_c = wg0_n;
            wg1_c = wg1_n;
            wu0_c = wu0_n;
            wu1_c = wu1_n;
            sg0_ac = sg0_an;
            sg0_bc = sg0_bn;
            sg1_ac = sg1_an;
            sg1_bc = sg1_bn;
            su0_ac = su0_an;
            su0_bc = su0_bn;
            su1_ac = su1_an;
            su1_bc = su1_bn;
            fg0_c = fg0_n;
            fg1_c = fg1_n;
            fu0_c = fu0_n;
            fu1_c = fu1_n;
        }
    } else {
#pragma unroll
        for (int ri = 0; ri < kRowsPerWarp; ++ri) {
            const int row = row0 + ri;
            if (row >= inter) continue;
            const size_t g_idx = size_t(e) * expert_rows + row;
            const size_t u_idx = g_idx + inter;
            const uint8_t* const wg = W_gu + g_idx * 1024;
            const uint8_t* const wu = W_gu + u_idx * 1024;
            const uint4 wg0 = ld_streaming_u4(reinterpret_cast<const uint4*>(wg + lane * 16));
            const uint4 wg1 = ld_streaming_u4(reinterpret_cast<const uint4*>(wg + 512 + lane * 16));
            const uint4 wu0 = ld_streaming_u4(reinterpret_cast<const uint4*>(wu + lane * 16));
            const uint4 wu1 = ld_streaming_u4(reinterpret_cast<const uint4*>(wu + 512 + lane * 16));

            const uint8_t* const sg = Sel_gu + g_idx * kSelRow;
            const uint8_t* const su = Sel_gu + u_idx * kSelRow;
            uint32_t sg0_a, sg0_b, sg1_a, sg1_b, su0_a, su0_b, su1_a, su1_b;
            if constexpr (!kIsXL) {
                uint8_t b = __ldg(sg + lane);      sg0_a = b & 15; sg0_b = b >> 4;
                b = __ldg(sg + 32 + lane);         sg1_a = b & 15; sg1_b = b >> 4;
                b = __ldg(su + lane);              su0_a = b & 15; su0_b = b >> 4;
                b = __ldg(su + 32 + lane);         su1_a = b & 15; su1_b = b >> 4;
            } else {
                uint16_t p = __ldg(reinterpret_cast<const uint16_t*>(sg + lane * 2));      sg0_a = p & 255; sg0_b = p >> 8;
                p = __ldg(reinterpret_cast<const uint16_t*>(sg + 64 + lane * 2));          sg1_a = p & 255; sg1_b = p >> 8;
                p = __ldg(reinterpret_cast<const uint16_t*>(su + lane * 2));               su0_a = p & 255; su0_b = p >> 8;
                p = __ldg(reinterpret_cast<const uint16_t*>(su + 64 + lane * 2));          su1_a = p & 255; su1_b = p >> 8;
            }

            const float fg0 = (chunk == 0) ? __ldg(Sc_gu + g_idx * 8 + blk0) : 0.0f;
            const float fg1 = (chunk == 0) ? __ldg(Sc_gu + g_idx * 8 + blk1) : 0.0f;
            const float fu0 = (chunk == 0) ? __ldg(Sc_gu + u_idx * 8 + blk0) : 0.0f;
            const float fu1 = (chunk == 0) ? __ldg(Sc_gu + u_idx * 8 + blk1) : 0.0f;

            float g_val = eval_half(wg0, sg0_a, sg0_b, lane * 32, fg0) +
                          eval_half(wg1, sg1_a, sg1_b, 1024 + lane * 32, fg1);
            float u_val = eval_half(wu0, su0_a, su0_b, lane * 32, fu0) +
                          eval_half(wu1, su1_a, su1_b, 1024 + lane * 32, fu1);

            g_val += __shfl_xor_sync(0xffffffffu, g_val, 8);
            g_val += __shfl_xor_sync(0xffffffffu, g_val, 16);
            u_val += __shfl_xor_sync(0xffffffffu, u_val, 8);
            u_val += __shfl_xor_sync(0xffffffffu, u_val, 16);
            if (lane == 0) {
                Mid[size_t(slot) * inter + row] = __float2bfloat16_rn(siluf_fast(g_val) * u_val);
            }
        }
    }
}

template <bool kIsXL, bool kW4A16>
__device__ void hint4_moe_down_combine_decode_impl(
    const __nv_bfloat16* __restrict__ Mid_bf16,    // [top_k, 512] unrotated BF16 intermediate
    const int32_t* __restrict__ topk_ids,          // [top_k]
    const float* __restrict__ topk_weights,        // [top_k]
    const uint8_t* __restrict__ W_dn,              // [E, H, 256] paired layout
    const uint8_t* __restrict__ Sel_dn,            // HINT4L: [E, H, 16], HINT4XL: [E, H, 32]
    const float* __restrict__ Sc_dn,               // [E, H, 2]
    const __nv_bfloat16* __restrict__ shared_out,  // optional [H] shared expert output
    const __nv_bfloat16* __restrict__ shared_gate, // optional [1] shared expert scalar gate
    __nv_bfloat16* __restrict__ Out,               // [H]
    int H, int top_k) {
    if (top_k <= 0 || top_k > 8) return;
    constexpr int K = 512;
    constexpr int kRowsPerCta = 16;
    constexpr int kThreads = kRowsPerCta * 16;  // 256 (8 warps)
    constexpr int kWarps = kThreads / 32;       // 8
    constexpr int kLutRows = kIsXL ? 256 : 16;
    constexpr int kMidBytes = kW4A16 ? (8 * K * 2) : (8 * K);
    constexpr int kSelRow = kIsXL ? 32 : 16;

    extern __shared__ __align__(16) uint4 smem_u4[];
    uint8_t* const m_smem = reinterpret_cast<uint8_t*>(smem_u4);
    float* const ms_smem = reinterpret_cast<float*>(m_smem + kMidBytes);
    uint4* const lut_smem = reinterpret_cast<uint4*>(m_smem + kMidBytes + (kW4A16 ? 0 : 64));

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * kRowsPerCta + (tid >> 4);
    const int lane16 = tid & 15;
    const int blk = lane16 >> 3;
    const int chunk = lane16 & 7;
    const bool row_ok = (row < H);
    const uint64_t policy = evict_first_policy();

    auto load_exp = [&](int slot, uint4& w16, uint32_t& sel0, uint32_t& sel1, float& ws) {
        const int e = topk_ids[slot];
        const size_t ridx = size_t(e) * H + row;
        w16 = ld_evict_u4(reinterpret_cast<const uint4*>(W_dn + ridx * 256 + lane16 * 16), policy);
        if constexpr (!kIsXL) {
            const uint8_t sb = __ldg(Sel_dn + ridx * kSelRow + lane16);
            sel0 = sb & 0xFu;
            sel1 = sb >> 4;
        } else {
            const uint16_t sp2 =
                __ldg(reinterpret_cast<const uint16_t*>(Sel_dn + ridx * kSelRow + lane16 * 2));
            sel0 = sp2 & 0xFFu;
            sel1 = sp2 >> 8;
        }
        ws = (chunk == 0) ? (__ldg(Sc_dn + ridx * 2 + blk) * topk_weights[slot]) : 0.0f;
    };

    // Fast path (`dp4a`, `top_k == 8`): 4x+4x double-buffered MLP saturates GDDR6X latency
    // while keeping 0 register spills (`128 CTAs = 1 CTA/SM` on RTX 4090 -> single H256 prologue!).
    uint4 dw0[4] = {};
    uint16_t ds0[4] = {};
    float ws0[4] = {};
    uint4 w_cur = {0, 0, 0, 0}, w_nxt = {0, 0, 0, 0};
    uint32_t s0_cur = 0, s1_cur = 0, s0_nxt = 0, s1_nxt = 0;
    float ws_cur = 0.0f, ws_nxt = 0.0f;
    if constexpr (!kW4A16) {
        if (top_k == 8) {
            if (row_ok) {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int e = topk_ids[s];
                    const size_t ridx = size_t(e) * H + row;
                    dw0[s] = ld_evict_u4(
                        reinterpret_cast<const uint4*>(W_dn + ridx * 256 + lane16 * 16), policy);
                    if constexpr (!kIsXL) {
                        ds0[s] = __ldg(Sel_dn + ridx * kSelRow + lane16);
                    } else {
                        ds0[s] = __ldg(
                            reinterpret_cast<const uint16_t*>(Sel_dn + ridx * kSelRow + lane16 * 2));
                    }
                    ws0[s] =
                        (chunk == 0) ? (__ldg(Sc_dn + ridx * 2 + blk) * topk_weights[s]) : 0.0f;
                }
            }
        } else if (row_ok) {
            load_exp(0, w_cur, s0_cur, s1_cur, ws_cur);
        }
    } else if (row_ok) {
        load_exp(0, w_cur, s0_cur, s1_cur, ws_cur);
    }

    // Fused H256 rotation on Mid_bf16[top_k, 512] (<= 16 blocks = <= 2 passes across 8 warps).
    const int total_blks = top_k * 2;
    for (int wb = warp; wb < total_blks; wb += kWarps) {
        const int slot = wb >> 1;
        const int b = wb & 1;
        const int k_base = (b << 8) + (lane << 3);
        const uint4 raw = *reinterpret_cast<const uint4*>(Mid_bf16 + size_t(slot) * K + k_base);
        const __nv_bfloat162* const hp = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float v[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[2 * i + 0] = __bfloat162float(hp[i].x);
            v[2 * i + 1] = __bfloat162float(hp[i].y);
        }
        warp_h256_fwht(v, k_base);
        if constexpr (!kW4A16) {
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
            }
            const float sc = fmaxf(amax / 127.0f, 1e-20f);
            const float inv = 1.0f / sc;
            int8_t q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[i] * inv))));
            }
            uint2 pk;
            static_assert(sizeof(pk) == sizeof(q));
            memcpy(&pk, q, 8);
            *reinterpret_cast<uint2*>(m_smem + slot * K + k_base) = pk;
            if (lane == 0) ms_smem[wb] = sc;
        } else {
            __half2 h4[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                h4[i] = __floats2half2_rn(v[2 * i + 0], v[2 * i + 1]);
            }
            *reinterpret_cast<uint4*>(m_smem + (slot * K + k_base) * 2) =
                *reinterpret_cast<const uint4*>(h4);
        }
    }

    const uint4* const src_lut =
        reinterpret_cast<const uint4*>(kIsXL ? kHint4LutG16M8 : kHint4LutG16);
    if (tid < kLutRows) lut_smem[tid] = src_lut[tid];
    __syncthreads();

    if (!row_ok) return;

    float total = 0.0f;
    if constexpr (!kW4A16) {
        if (top_k == 8) {
            // Issue second half (slots 4..7) into registers BEFORE computing slots 0..3!
            uint4 dw1[4];
            uint16_t ds1[4];
            float ws1[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int e = topk_ids[4 + s];
                const size_t ridx = size_t(e) * H + row;
                dw1[s] = ld_evict_u4(
                    reinterpret_cast<const uint4*>(W_dn + ridx * 256 + lane16 * 16), policy);
                if constexpr (!kIsXL) {
                    ds1[s] = __ldg(Sel_dn + ridx * kSelRow + lane16);
                } else {
                    ds1[s] = __ldg(
                        reinterpret_cast<const uint16_t*>(Sel_dn + ridx * kSelRow + lane16 * 2));
                }
                ws1[s] =
                    (chunk == 0) ? (__ldg(Sc_dn + ridx * 2 + blk) * topk_weights[4 + s]) : 0.0f;
            }
            auto eval_slot = [&](int slot, uint4 w16, uint16_t sp, float wscale) {
                const uint32_t s0 = kIsXL ? (sp & 0xFFu) : (sp & 0xFu);
                const uint32_t s1 = kIsXL ? (sp >> 8) : (sp >> 4);
                const uint4 r0 = lut_smem[s0];
                const uint4 r1 = lut_smem[s1];
                const uint32_t wv[4] = {w16.x, w16.y, w16.z, w16.w};
                const uint8_t* const mp = m_smem + slot * K + lane16 * 32;
                const uint4 xl = *reinterpret_cast<const uint4*>(mp);
                const uint4 xh = *reinterpret_cast<const uint4*>(mp + 16);
                const uint32_t xlo[4] = {xl.x, xl.y, xl.z, xl.w};
                const uint32_t xhi[4] = {xh.x, xh.y, xh.z, xh.w};
                int32_t iacc = 0;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    uint32_t d0, d1;
                    decode_lut16_8w(wv[t], r0, r1, d0, d1);
                    iacc = __dp4a(static_cast<int32_t>(d0), static_cast<int32_t>(xlo[t]), iacc);
                    iacc = __dp4a(static_cast<int32_t>(d1), static_cast<int32_t>(xhi[t]), iacc);
                }
                iacc += __shfl_xor_sync(0xffffffffu, iacc, 1);
                iacc += __shfl_xor_sync(0xffffffffu, iacc, 2);
                iacc += __shfl_xor_sync(0xffffffffu, iacc, 4);
                if (chunk == 0)
                    total = __fmaf_rn(float(iacc), ms_smem[slot * 2 + blk] * wscale, total);
            };
#pragma unroll
            for (int s = 0; s < 4; ++s) eval_slot(s, dw0[s], ds0[s], ws0[s]);
#pragma unroll
            for (int s = 0; s < 4; ++s) eval_slot(4 + s, dw1[s], ds1[s], ws1[s]);
        } else {
            for (int slot = 0; slot < top_k; ++slot) {
                if (slot + 1 < top_k) load_exp(slot + 1, w_nxt, s0_nxt, s1_nxt, ws_nxt);
                const uint4 r0 = lut_smem[s0_cur];
                const uint4 r1 = lut_smem[s1_cur];
                const uint32_t wv[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
                const uint8_t* const mp = m_smem + slot * K + lane16 * 32;
                const uint4 xl = *reinterpret_cast<const uint4*>(mp);
                const uint4 xh = *reinterpret_cast<const uint4*>(mp + 16);
                const uint32_t xlo[4] = {xl.x, xl.y, xl.z, xl.w};
                const uint32_t xhi[4] = {xh.x, xh.y, xh.z, xh.w};
                int32_t iacc = 0;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    uint32_t d0, d1;
                    decode_lut16_8w(wv[t], r0, r1, d0, d1);
                    iacc = __dp4a(static_cast<int32_t>(d0), static_cast<int32_t>(xlo[t]), iacc);
                    iacc = __dp4a(static_cast<int32_t>(d1), static_cast<int32_t>(xhi[t]), iacc);
                }
                iacc += __shfl_xor_sync(0xffffffffu, iacc, 1);
                iacc += __shfl_xor_sync(0xffffffffu, iacc, 2);
                iacc += __shfl_xor_sync(0xffffffffu, iacc, 4);
                if (chunk == 0)
                    total = __fmaf_rn(float(iacc), ms_smem[slot * 2 + blk] * ws_cur, total);
                w_cur = w_nxt;
                s0_cur = s0_nxt;
                s1_cur = s1_nxt;
                ws_cur = ws_nxt;
            }
        }
    } else {
        for (int slot = 0; slot < top_k; ++slot) {
            if (slot + 1 < top_k) load_exp(slot + 1, w_nxt, s0_nxt, s1_nxt, ws_nxt);
            const uint4 r0 = lut_smem[s0_cur];
            const uint4 r1 = lut_smem[s1_cur];
            const uint32_t wv[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
            const uint8_t* const mp = m_smem + (slot * K + lane16 * 32) * 2;
            const __half2* const xlo = reinterpret_cast<const __half2*>(mp);
            const __half2* const xhi = reinterpret_cast<const __half2*>(mp + 32);
            float acc = 0.0f;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                uint32_t d0, d1;
                decode_lut16_8w(wv[t], r0, r1, d0, d1);
                acc = dot_s8x4_h2x2_f32(d0, xlo[2 * t], xlo[2 * t + 1], acc);
                acc = dot_s8x4_h2x2_f32(d1, xhi[2 * t], xhi[2 * t + 1], acc);
            }
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            acc += __shfl_xor_sync(0xffffffffu, acc, 4);
            if (chunk == 0) total = __fmaf_rn(acc, ws_cur, total);
            w_cur = w_nxt;
            s0_cur = s0_nxt;
            s1_cur = s1_nxt;
            ws_cur = ws_nxt;
        }
    }
    total += __shfl_xor_sync(0xffffffffu, total, 8);
    if (lane16 == 0) {
        if (shared_out != nullptr && shared_gate != nullptr) {
            const float sg = sigmoidf_exact(__bfloat162float(shared_gate[0]));
            total = __fmaf_rn(sg, __bfloat162float(shared_out[row]), total);
        }
        Out[row] = __float2bfloat16_rn(total);
    }
}

// ---------------------------------------------------------------------------
// 4. Variable-Length Expert-Grouped MoE Prefill & Verify Kernels (`qwen4_expert_group`)
// ---------------------------------------------------------------------------
// Plugs directly into Siphon's `qwen4_expert_group` descriptor table:
// - `tiles[tile * 4 + {0: expert, 1: start, 2: count}]`, `group_counts[0] = active_tiles`
// - `perm[start + p]` holds flat pair index `pair = row * top_k + slot` (`p < count <= 64`)
// - Reads on-disk row-major weight scales `Sc[E, N, K/256]` directly (zero transpose / zero copy!).

template <bool kIsXL>
__device__ void hint4_moe_gate_up_swiglu_grouped_impl(
    const int8_t* __restrict__ X_i8,      // [rows, K]
    const float* __restrict__ Xs_rm,      // [rows, K/256] row-major
    const uint8_t* __restrict__ W_gu,     // [E, 2*inter, K/2] paired layout
    const uint8_t* __restrict__ Sel_gu,   // [E, 2*inter, K/32 or K/16]
    const float* __restrict__ Sc_gu,      // [E, 2*inter, K/256] row-major
    __nv_bfloat16* __restrict__ Mid,      // [pairs, inter]
    const int32_t* __restrict__ perm,     // [pairs]
    const int32_t* __restrict__ tiles,    // [max_tiles * 4]
    const int32_t* __restrict__ group_counts,
    int inter, int K, int top_k) {
    const int tile_idx = blockIdx.y;
    const int tile_count = group_counts[0];
    if (tile_idx >= tile_count) return;
    const int e = tiles[tile_idx * 4 + 0];
    const int start = tiles[tile_idx * 4 + 1];
    const int count = tiles[tile_idx * 4 + 2];

    constexpr int kHalfN = 64;
    constexpr int kTileN = 128;
    constexpr int kTileT = 64;
    constexpr int kTileK = 64;
    constexpr int kStages = 3;
    constexpr int kThreads = 256;
    constexpr int kWR = 32;
    constexpr int kXR = 64;
    constexpr int kStageW = kTileN * kWR;
    constexpr int kStageX = kTileT * kXR;
    constexpr int kStageBytes = kStageW + kStageX;
    constexpr int kSelRowBytes = kIsXL ? 16 : 8;
    constexpr int kSelSlotBytes = kTileN * kSelRowBytes;
    constexpr int kLutRows = kIsXL ? 256 : 16;

    const int n0 = blockIdx.x * kHalfN;
    if (n0 >= inter || count <= 0) return;

    extern __shared__ __align__(16) uint4 smem_u4[];
    uint8_t* const smem = reinterpret_cast<uint8_t*>(smem_u4);
    const uint32_t smem0 = smem_addr(smem);
    uint8_t* const sel_slots = smem + kStages * kStageBytes;
    uint4* const smem_lut = reinterpret_cast<uint4*>(sel_slots + 2 * kSelSlotBytes);
    int32_t* const smem_pair = reinterpret_cast<int32_t*>(smem_lut + kLutRows);
    int32_t* const smem_row = smem_pair + kTileT;
    float* const xs_slots = reinterpret_cast<float*>(smem_row + kTileT);  // 2 * 64 floats (512 B)

    const int tid = threadIdx.x;
    const uint4* const src_lut =
        reinterpret_cast<const uint4*>(kIsXL ? kHint4LutG16M8 : kHint4LutG16);
    if (tid < kLutRows) smem_lut[tid] = src_lut[tid];
    if (tid < kTileT) {
        const int pid = (tid < count) ? perm[start + tid] : -1;
        smem_pair[tid] = pid;
        smem_row[tid] = (pid >= 0) ? (pid / top_k) : -1;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int is_up = warp >> 2;
    const int local_n = (warp & 3) * 16;
    const int col0 = warp * 16;

    const int blocks_k = K >> 8;
    const int stages = K / kTileK;
    const int total_n = 2 * inter;
    const size_t k_half = size_t(K >> 1);
    const size_t k_sel = size_t(kIsXL ? (K >> 4) : (K >> 5));

    const uint8_t* const W_e = W_gu + size_t(e) * size_t(total_n) * k_half;
    const uint8_t* const Wsel_e = Sel_gu + size_t(e) * size_t(total_n) * k_sel;
    const int w_row_gl0 = is_up * inter + n0 + local_n + g;
    const int w_row_gl1 = w_row_gl0 + 8;
    const float* ws0_ptr = Sc_gu + (size_t(e) * total_n + w_row_gl0) * blocks_k;
    const float* ws1_ptr = Sc_gu + (size_t(e) * total_n + w_row_gl1) * blocks_k;

    auto woff = [](int r, int u) { return r * kWR + ((u ^ ((r >> 2) & 1)) << 4); };
    auto xoff = [](int p, int u) { return kStageW + p * kXR + ((u ^ ((p >> 1) & 3)) << 4); };

    const int cp_wr = tid >> 1;
    const int cp_wu = tid & 1;
    const int cp_w_local = (cp_wr < kHalfN) ? cp_wr : (cp_wr - kHalfN);
    const int cp_w_gl = (cp_wr < kHalfN) ? (n0 + cp_w_local) : (inter + n0 + cp_w_local);
    const bool cp_w_ok = (n0 + cp_w_local) < inter;

    const int fragments = (count + 7) >> 3;
    const int active_frags = (fragments + 1) & ~1;
    const int active_pairs = min(active_frags * 8, kTileT);

    const int cp_xr = tid >> 2;
    const int cp_xu = tid & 3;
    const bool in_load = (cp_xr < active_pairs);
    const int cp_x_row = smem_row[cp_xr];
    const int cp_sel_local = (tid < kHalfN) ? tid : (tid - kHalfN);
    const int cp_sel_gl = (tid < kHalfN) ? (n0 + cp_sel_local) : (inter + n0 + cp_sel_local);
    const bool cp_sel_ok = (tid < kTileN) && ((n0 + cp_sel_local) < inter);
    const int tid_row = (tid < kTileT) ? smem_row[tid] : -1;

    const bool first_tile = (tile_idx == 0) || (tiles[(tile_idx - 1) * 4] != e);
    const bool last_tile = (tile_idx + 1 >= tile_count) || (tiles[(tile_idx + 1) * 4] != e);
    const bool single_tile = first_tile && last_tile;
    const bool promote_l2 = (first_tile || count < kTileT) && (cp_wu == 0) && cp_w_ok;
    const uint64_t policy = evict_first_policy();

    const uint8_t* const w_src_base = W_e + size_t(cp_w_gl) * k_half + cp_wu * 16;
    const int8_t* const x_src_base = X_i8 + size_t(cp_x_row >= 0 ? cp_x_row : 0) * K + cp_xu * 16;
    const uint32_t w_dst_off = woff(cp_wr, cp_wu);
    const uint32_t x_dst_off = xoff(cp_xr, cp_xu);

    auto load_stage = [&](int idx, int st) {
        const uint32_t base = smem0 + st * kStageBytes;
        if (promote_l2 && (idx & 3) == 0) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(w_src_base + idx * kWR) : "memory");
        }
        if (single_tile && (idx & 3) == 3) {
            cp_async16_cg_evict_zfill(base + w_dst_off, w_src_base + idx * kWR, cp_w_ok ? 16 : 0,
                                      policy);
        } else {
            cp_async16_cg_zfill(base + w_dst_off, w_src_base + idx * kWR, cp_w_ok ? 16 : 0);
        }
        if (in_load) {
            cp_async16_cg_zfill(base + x_dst_off, x_src_base + idx * kXR,
                                (cp_x_row >= 0) ? 16 : 0);
        }
        if ((idx & 3) == 0) {
            const int sc_slot = (idx >> 2) & 1;
            if (tid < kTileN) {
                if constexpr (kIsXL) {
                    cp_async16_ca_zfill(sel_slots + sc_slot * kSelSlotBytes + tid * 16,
                                        Wsel_e + size_t(cp_sel_gl) * k_sel + idx * 4,
                                        cp_sel_ok ? 16 : 0);
                } else {
                    cp_async8_ca_zfill(sel_slots + sc_slot * kSelSlotBytes + tid * 8,
                                       Wsel_e + size_t(cp_sel_gl) * k_sel + idx * 2,
                                       cp_sel_ok ? 8 : 0);
                }
            }
            if (tid < active_pairs) {
                xs_slots[sc_slot * kTileT + tid] =
                    (tid_row >= 0) ? __ldg(Xs_rm + size_t(tid_row) * blocks_k + (idx >> 2)) : 0.0f;
            }
        }
    };

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < stages) load_stage(s, s);
        cp_async_commit();
    }

    int32_t iacc[8][4] = {};
    float facc[8][4] = {};
    const int a_row = col0 + (lane & 15);
    const int b_pair = (lane & 7) + ((lane >> 4) << 3);
    const int b_u_half = (lane >> 3) & 1;

    auto compute_stage = [&]<int kFragments>(int idx, int st) {
        const uint32_t base = smem0 + st * kStageBytes;
        const int sc_slot = (idx >> 2) & 1;
        const uint8_t* const sel_slot = sel_slots + sc_slot * kSelSlotBytes;
        uint32_t r[4];
        ldmatrix_x4(r, base + woff(a_row, lane >> 4));

        [[maybe_unused]] uint16_t sel_h0_16 = 0, sel_h1_16 = 0;
        [[maybe_unused]] uint32_t sel_h0_32 = 0, sel_h1_32 = 0;
        if constexpr (!kIsXL) {
            sel_h0_16 =
                *reinterpret_cast<const uint16_t*>(sel_slot + (col0 + g) * 8 + (idx & 3) * 2);
            sel_h1_16 =
                *reinterpret_cast<const uint16_t*>(sel_slot + (col0 + g + 8) * 8 + (idx & 3) * 2);
        } else {
            sel_h0_32 =
                *reinterpret_cast<const uint32_t*>(sel_slot + (col0 + g) * 16 + (idx & 3) * 4);
            sel_h1_32 =
                *reinterpret_cast<const uint32_t*>(sel_slot + (col0 + g + 8) * 16 + (idx & 3) * 4);
        }

        const bool is_fold = ((idx & 3) == 3);
        float ws0_pf = 0.0f, ws1_pf = 0.0f;
        if (is_fold) {
            ws0_pf = (n0 + local_n + g < inter) ? __ldg(ws0_ptr) : 0.0f;
            ws1_pf = (n0 + local_n + g + 8 < inter) ? __ldg(ws1_ptr) : 0.0f;
            ws0_ptr += 1;
            ws1_ptr += 1;
        }

#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t a_u[4];
            uint32_t s00, s01, s10, s11;
            if constexpr (!kIsXL) {
                const uint32_t b0 = (sel_h0_16 >> (8 * s)) & 0xFFu;
                const uint32_t b1 = (sel_h1_16 >> (8 * s)) & 0xFFu;
                s00 = b0 & 0xFu;
                s01 = b0 >> 4;
                s10 = b1 & 0xFu;
                s11 = b1 >> 4;
            } else {
                const uint32_t b0 = (sel_h0_32 >> (16 * s)) & 0xFFFFu;
                const uint32_t b1 = (sel_h1_32 >> (16 * s)) & 0xFFFFu;
                s00 = b0 & 0xFFu;
                s01 = b0 >> 8;
                s10 = b1 & 0xFFu;
                s11 = b1 >> 8;
            }
            decode_lut16_8w(r[2 * s + 0], smem_lut[s00], smem_lut[s01], a_u[0], a_u[2]);
            decode_lut16_8w(r[2 * s + 1], smem_lut[s10], smem_lut[s11], a_u[1], a_u[3]);

            constexpr int kQCount = kFragments / 2;
            uint32_t b[2][4];
            ldmatrix_x4(b[0], base + xoff(b_pair, 2 * s + b_u_half));
#pragma unroll
            for (int q = 0; q < kQCount; ++q) {
                const int cur = q & 1;
                if (q + 1 < kQCount) {
                    ldmatrix_x4(b[cur ^ 1],
                                base + xoff(b_pair + 16 * (q + 1), 2 * s + b_u_half));
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    mma_s8_s8_s32(iacc[2 * q + h], a_u, b[cur][2 * h], b[cur][2 * h + 1]);
                }
            }
        }

        if (is_fold) {
            const float* const xs_cur = xs_slots + sc_slot * kTileT;
#pragma unroll
            for (int j = 0; j < kFragments; ++j) {
                const int lp0 = j * 8 + 2 * t;
                const float xs0 = xs_cur[lp0];
                const float xs1 = xs_cur[lp0 + 1];
                facc[j][0] = __fmaf_rn(float(iacc[j][0]), ws0_pf * xs0, facc[j][0]);
                facc[j][1] = __fmaf_rn(float(iacc[j][1]), ws0_pf * xs1, facc[j][1]);
                facc[j][2] = __fmaf_rn(float(iacc[j][2]), ws1_pf * xs0, facc[j][2]);
                facc[j][3] = __fmaf_rn(float(iacc[j][3]), ws1_pf * xs1, facc[j][3]);
                iacc[j][0] = iacc[j][1] = iacc[j][2] = iacc[j][3] = 0;
            }
        }
    };

    // Single __syncthreads() per K-stage with true 3-stage cp.async overlap.
    auto main_loop = [&]<int kFragments>() {
        for (int idx0 = 0; idx0 < stages; idx0 += kStages) {
#pragma unroll
            for (int st = 0; st < kStages; ++st) {
                const int idx = idx0 + st;
                if (idx < stages) {
                    cp_async_wait<kStages - 2>();
                    __syncthreads();
                    const int next = idx + (kStages - 1);
                    if (next < stages) {
                        load_stage(next, (st + kStages - 1) % kStages);
                    }
                    cp_async_commit();
                    compute_stage.template operator()<kFragments>(idx, st);
                }
            }
        }
    };

    if (active_frags <= 2) {
        main_loop.template operator()<2>();
    } else if (active_frags <= 4) {
        main_loop.template operator()<4>();
    } else if (active_frags <= 6) {
        main_loop.template operator()<6>();
    } else {
        main_loop.template operator()<8>();
    }
    cp_async_wait<0>();
    __syncthreads();

    // Fused SwiGLU epilogue in SMEM (reuses smem[0..17,408 B], leaving smem_pair intact!).
    constexpr int kPadStride = kHalfN + 4;
    __nv_bfloat16* const st_gate = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* const st_up = st_gate + kTileT * kPadStride;
    __nv_bfloat16* const my_st = is_up ? st_up : st_gate;
    const int lr0 = local_n + g;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < fragments) {
            const int lp0 = j * 8 + 2 * t;
            my_st[lp0 * kPadStride + lr0] = __float2bfloat16_rn(facc[j][0]);
            my_st[(lp0 + 1) * kPadStride + lr0] = __float2bfloat16_rn(facc[j][1]);
            my_st[lp0 * kPadStride + lr0 + 8] = __float2bfloat16_rn(facc[j][2]);
            my_st[(lp0 + 1) * kPadStride + lr0 + 8] = __float2bfloat16_rn(facc[j][3]);
        }
    }
    __syncthreads();

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx = p * kThreads + tid;
        const int lp = idx >> 3;
        const int lc = (idx & 7) << 3;
        if (lp < count && n0 + lc < inter) {
            const int pid = smem_pair[lp];
            __nv_bfloat16 out8[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float gv = __bfloat162float(st_gate[lp * kPadStride + lc + i]);
                const float uv = __bfloat162float(st_up[lp * kPadStride + lc + i]);
                out8[i] = __float2bfloat16_rn(gv * sigmoidf_exact(gv) * uv);
            }
            *reinterpret_cast<uint4*>(Mid + size_t(pid) * inter + n0 + lc) =
                *reinterpret_cast<const uint4*>(out8);
        }
    }
}

template <bool kIsXL>
__device__ void hint4_moe_down_grouped_impl(
    const int8_t* __restrict__ Mid_i8,    // [pairs, K]
    const float* __restrict__ Mid_s_rm,   // [pairs, K/256] row-major
    const uint8_t* __restrict__ W_dn,     // [E, H, K/2] paired layout
    const uint8_t* __restrict__ Sel_dn,   // [E, H, K/32 or K/16]
    const float* __restrict__ Sc_dn,      // [E, H, K/256] row-major
    __nv_bfloat16* __restrict__ DownPair, // [pairs, H]
    const int32_t* __restrict__ perm,     // [pairs]
    const int32_t* __restrict__ tiles,    // [max_tiles * 4]
    const int32_t* __restrict__ group_counts,
    int H, int K) {
    const int tile_idx = blockIdx.y;
    const int tile_count = group_counts[0];
    if (tile_idx >= tile_count) return;
    const int e = tiles[tile_idx * 4 + 0];
    const int start = tiles[tile_idx * 4 + 1];
    const int count = tiles[tile_idx * 4 + 2];

    constexpr int kTileN = 128;
    constexpr int kTileT = 64;
    constexpr int kTileK = 64;
    constexpr int kStages = 3;
    constexpr int kThreads = 256;
    constexpr int kWR = 32;
    constexpr int kXR = 64;
    constexpr int kStageW = kTileN * kWR;
    constexpr int kStageX = kTileT * kXR;
    constexpr int kStageBytes = kStageW + kStageX;
    constexpr int kSelRowBytes = kIsXL ? 16 : 8;
    constexpr int kSelSlotBytes = kTileN * kSelRowBytes;
    constexpr int kLutRows = kIsXL ? 256 : 16;

    const int n0 = blockIdx.x * kTileN;
    if (n0 >= H || count <= 0) return;

    extern __shared__ __align__(16) uint4 smem_u4[];
    uint8_t* const smem = reinterpret_cast<uint8_t*>(smem_u4);
    const uint32_t smem0 = smem_addr(smem);
    uint8_t* const sel_slots = smem + kStages * kStageBytes;
    uint4* const smem_lut = reinterpret_cast<uint4*>(sel_slots + 2 * kSelSlotBytes);
    int32_t* const smem_pair = reinterpret_cast<int32_t*>(smem_lut + kLutRows);
    float* const xs_slots = reinterpret_cast<float*>(smem_pair + kTileT);  // 2 * 64 floats (512 B)

    const int tid = threadIdx.x;
    const uint4* const src_lut =
        reinterpret_cast<const uint4*>(kIsXL ? kHint4LutG16M8 : kHint4LutG16);
    if (tid < kLutRows) smem_lut[tid] = src_lut[tid];
    if (tid < kTileT) smem_pair[tid] = (tid < count) ? perm[start + tid] : -1;
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int col0 = warp * 16;

    const int blocks_k = K >> 8;
    const int stages = K / kTileK;
    const size_t k_half = size_t(K >> 1);
    const size_t k_sel = size_t(kIsXL ? (K >> 4) : (K >> 5));

    const uint8_t* const W_e = W_dn + size_t(e) * size_t(H) * k_half;
    const uint8_t* const Wsel_e = Sel_dn + size_t(e) * size_t(H) * k_sel;
    const int r0_gl = n0 + col0 + g;
    const int r1_gl = r0_gl + 8;
    const float* ws0_ptr = Sc_dn + (size_t(e) * H + r0_gl) * blocks_k;
    const size_t ws_row8_stride = size_t(8) * blocks_k;

    auto woff = [](int r, int u) { return r * kWR + ((u ^ ((r >> 2) & 1)) << 4); };
    auto xoff = [](int p, int u) { return kStageW + p * kXR + ((u ^ ((p >> 1) & 3)) << 4); };

    const int cp_wr = tid >> 1;
    const int cp_wu = tid & 1;
    const bool cp_w_ok = (n0 + cp_wr) < H;

    const int fragments = (count + 7) >> 3;
    const int active_frags = (fragments + 1) & ~1;
    const int active_pairs = min(active_frags * 8, kTileT);

    const int cp_xr = tid >> 2;
    const int cp_xu = tid & 3;
    const bool in_load = (cp_xr < active_pairs);
    const int cp_x_pair = smem_pair[cp_xr];
    const int tid_pair = (tid < kTileT) ? smem_pair[tid] : -1;

    const bool first_tile = (tile_idx == 0) || (tiles[(tile_idx - 1) * 4] != e);
    const bool last_tile = (tile_idx + 1 >= tile_count) || (tiles[(tile_idx + 1) * 4] != e);
    const bool single_tile = first_tile && last_tile;
    const bool promote_l2 = (first_tile || count < kTileT) && (cp_wu == 0) && cp_w_ok;
    const uint64_t policy = evict_first_policy();

    const uint8_t* const w_src_base = W_e + size_t(n0 + cp_wr) * k_half + cp_wu * 16;
    const int8_t* const x_src_base =
        Mid_i8 + size_t(cp_x_pair >= 0 ? cp_x_pair : 0) * K + cp_xu * 16;
    const uint32_t w_dst_off = woff(cp_wr, cp_wu);
    const uint32_t x_dst_off = xoff(cp_xr, cp_xu);

    auto load_stage = [&](int idx, int st) {
        const uint32_t base = smem0 + st * kStageBytes;
        if (promote_l2 && (idx & 3) == 0) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(w_src_base + idx * kWR) : "memory");
        }
        if (single_tile && (idx & 3) == 3) {
            cp_async16_cg_evict_zfill(base + w_dst_off, w_src_base + idx * kWR, cp_w_ok ? 16 : 0,
                                      policy);
        } else {
            cp_async16_cg_zfill(base + w_dst_off, w_src_base + idx * kWR, cp_w_ok ? 16 : 0);
        }
        if (in_load) {
            cp_async16_cg_zfill(base + x_dst_off, x_src_base + idx * kXR,
                                (cp_x_pair >= 0) ? 16 : 0);
        }
        if ((idx & 3) == 0) {
            const int sc_slot = (idx >> 2) & 1;
            if (tid < kTileN) {
                if constexpr (kIsXL) {
                    cp_async16_ca_zfill(sel_slots + sc_slot * kSelSlotBytes + tid * 16,
                                        Wsel_e + size_t(n0 + tid) * k_sel + idx * 4,
                                        (n0 + tid < H) ? 16 : 0);
                } else {
                    cp_async8_ca_zfill(sel_slots + sc_slot * kSelSlotBytes + tid * 8,
                                       Wsel_e + size_t(n0 + tid) * k_sel + idx * 2,
                                       (n0 + tid < H) ? 8 : 0);
                }
            }
            if (tid < active_pairs) {
                xs_slots[sc_slot * kTileT + tid] =
                    (tid_pair >= 0)
                        ? __ldg(Mid_s_rm + size_t(tid_pair) * blocks_k + (idx >> 2))
                        : 0.0f;
            }
        }
    };

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < stages) load_stage(s, s);
        cp_async_commit();
    }

    int32_t iacc[8][4] = {};
    float facc[8][4] = {};
    const int a_row = col0 + (lane & 15);
    const int b_pair = (lane & 7) + ((lane >> 4) << 3);
    const int b_u_half = (lane >> 3) & 1;

    auto compute_stage = [&]<int kFragments>(int idx, int st) {
        const uint32_t base = smem0 + st * kStageBytes;
        const int sc_slot = (idx >> 2) & 1;
        const uint8_t* const sel_slot = sel_slots + sc_slot * kSelSlotBytes;
        uint32_t r[4];
        ldmatrix_x4(r, base + woff(a_row, lane >> 4));

        [[maybe_unused]] uint16_t sel_h0_16 = 0, sel_h1_16 = 0;
        [[maybe_unused]] uint32_t sel_h0_32 = 0, sel_h1_32 = 0;
        if constexpr (!kIsXL) {
            sel_h0_16 =
                *reinterpret_cast<const uint16_t*>(sel_slot + (col0 + g) * 8 + (idx & 3) * 2);
            sel_h1_16 =
                *reinterpret_cast<const uint16_t*>(sel_slot + (col0 + g + 8) * 8 + (idx & 3) * 2);
        } else {
            sel_h0_32 =
                *reinterpret_cast<const uint32_t*>(sel_slot + (col0 + g) * 16 + (idx & 3) * 4);
            sel_h1_32 =
                *reinterpret_cast<const uint32_t*>(sel_slot + (col0 + g + 8) * 16 + (idx & 3) * 4);
        }

        const bool is_fold = ((idx & 3) == 3);
        float ws0_pf = 0.0f, ws1_pf = 0.0f;
        if (is_fold) {
            ws0_pf = (r0_gl < H) ? __ldg(ws0_ptr) : 0.0f;
            ws1_pf = (r1_gl < H) ? __ldg(ws0_ptr + ws_row8_stride) : 0.0f;
            ws0_ptr += 1;
        }

#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t a_u[4];
            uint32_t s00, s01, s10, s11;
            if constexpr (!kIsXL) {
                const uint32_t b0 = (sel_h0_16 >> (8 * s)) & 0xFFu;
                const uint32_t b1 = (sel_h1_16 >> (8 * s)) & 0xFFu;
                s00 = b0 & 0xFu;
                s01 = b0 >> 4;
                s10 = b1 & 0xFu;
                s11 = b1 >> 4;
            } else {
                const uint32_t b0 = (sel_h0_32 >> (16 * s)) & 0xFFFFu;
                const uint32_t b1 = (sel_h1_32 >> (16 * s)) & 0xFFFFu;
                s00 = b0 & 0xFFu;
                s01 = b0 >> 8;
                s10 = b1 & 0xFFu;
                s11 = b1 >> 8;
            }
            decode_lut16_8w(r[2 * s + 0], smem_lut[s00], smem_lut[s01], a_u[0], a_u[2]);
            decode_lut16_8w(r[2 * s + 1], smem_lut[s10], smem_lut[s11], a_u[1], a_u[3]);

            constexpr int kQCount = kFragments / 2;
            uint32_t b[2][4];
            ldmatrix_x4(b[0], base + xoff(b_pair, 2 * s + b_u_half));
#pragma unroll
            for (int q = 0; q < kQCount; ++q) {
                const int cur = q & 1;
                if (q + 1 < kQCount) {
                    ldmatrix_x4(b[cur ^ 1],
                                base + xoff(b_pair + 16 * (q + 1), 2 * s + b_u_half));
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    mma_s8_s8_s32(iacc[2 * q + h], a_u, b[cur][2 * h], b[cur][2 * h + 1]);
                }
            }
        }

        if (is_fold) {
            const float* const xs_cur = xs_slots + sc_slot * kTileT;
#pragma unroll
            for (int j = 0; j < kFragments; ++j) {
                const int lp0 = j * 8 + 2 * t;
                const float xs0 = xs_cur[lp0];
                const float xs1 = xs_cur[lp0 + 1];
                facc[j][0] = __fmaf_rn(float(iacc[j][0]), ws0_pf * xs0, facc[j][0]);
                facc[j][1] = __fmaf_rn(float(iacc[j][1]), ws0_pf * xs1, facc[j][1]);
                facc[j][2] = __fmaf_rn(float(iacc[j][2]), ws1_pf * xs0, facc[j][2]);
                facc[j][3] = __fmaf_rn(float(iacc[j][3]), ws1_pf * xs1, facc[j][3]);
                iacc[j][0] = iacc[j][1] = iacc[j][2] = iacc[j][3] = 0;
            }
        }
    };

    auto main_loop = [&]<int kFragments>() {
        for (int idx0 = 0; idx0 < stages; idx0 += kStages) {
#pragma unroll
            for (int st = 0; st < kStages; ++st) {
                const int idx = idx0 + st;
                if (idx < stages) {
                    cp_async_wait<kStages - 2>();
                    __syncthreads();
                    const int next = idx + (kStages - 1);
                    if (next < stages) {
                        load_stage(next, (st + kStages - 1) % kStages);
                    }
                    cp_async_commit();
                    compute_stage.template operator()<kFragments>(idx, st);
                }
            }
        }
    };

    if (active_frags <= 2) {
        main_loop.template operator()<2>();
    } else if (active_frags <= 4) {
        main_loop.template operator()<4>();
    } else if (active_frags <= 6) {
        main_loop.template operator()<6>();
    } else {
        main_loop.template operator()<8>();
    }
    cp_async_wait<0>();
    __syncthreads();

    // Coalesced SMEM transpose epilogue (64 x 136 BF16 = 17,408 B < loop SMEM, leaving smem_pair intact!).
    // Pad by +8 BF16 (16 B) so every row is 16-byte aligned for `uint4` loads while avoiding bank conflicts.
    constexpr int kPadStride = kTileN + 8;
    __nv_bfloat16* const st_out = reinterpret_cast<__nv_bfloat16*>(smem);
    const int lr0 = col0 + g;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < fragments) {
            const int lp0 = j * 8 + 2 * t;
            st_out[lp0 * kPadStride + lr0] = __float2bfloat16_rn(facc[j][0]);
            st_out[(lp0 + 1) * kPadStride + lr0] = __float2bfloat16_rn(facc[j][1]);
            st_out[lp0 * kPadStride + lr0 + 8] = __float2bfloat16_rn(facc[j][2]);
            st_out[(lp0 + 1) * kPadStride + lr0 + 8] = __float2bfloat16_rn(facc[j][3]);
        }
    }
    __syncthreads();

    // 256 threads x 4 passes = 1024 x 8 BF16 = 64 x 128 coalesced uint4 writes!
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = p * kThreads + tid;
        const int lp = idx >> 4;
        const int lc = (idx & 15) << 3;
        if (lp < count && n0 + lc < H) {
            const int pid = smem_pair[lp];
            *reinterpret_cast<uint4*>(DownPair + size_t(pid) * H + n0 + lc) =
                *reinterpret_cast<const uint4*>(st_out + lp * kPadStride + lc);
        }
    }
}

}  // namespace

// ===========================================================================
// Exported C ABI Entry Points
// ===========================================================================

extern "C" {

// H256 activation rotation + symmetric int8 quantization (`I8-H256-B256F`).
// Writes codes `[M, K]` row-major and scales `[K/256, M]` block-major.
__global__ void hint4_h256_quant_b256f(const __nv_bfloat16* __restrict__ x,
                                       int8_t* __restrict__ xq, float* __restrict__ xs_bm,
                                       int M, int K) {
    const int blocks_per_row = K >> 8;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= M * blocks_per_row) return;

    const int row = warp_global / blocks_per_row;
    const int blk = warp_global - row * blocks_per_row;
    const int lane = threadIdx.x & 31;
    const int k_base = (blk << 8) + (lane << 3);

    const uint4 raw = *reinterpret_cast<const uint4*>(x + size_t(row) * K + k_base);
    const __nv_bfloat162* const hp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i + 0] = __bfloat162float(hp[i].x);
        v[2 * i + 1] = __bfloat162float(hp[i].y);
    }
    warp_h256_fwht(v, k_base);

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }
    const float scale = fmaxf(amax / 127.0f, 1e-20f);
    const float inv = 1.0f / scale;

    int8_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qi = __float2int_rn(v[i] * inv);
        q[i] = static_cast<int8_t>(max(-127, min(127, qi)));
    }
    uint2 packed;
    static_assert(sizeof(packed) == sizeof(q));
    memcpy(&packed, q, 8);
    *reinterpret_cast<uint2*>(xq + size_t(row) * K + k_base) = packed;
    if (lane == 0) xs_bm[size_t(blk) * M + row] = scale;
}

// H256 activation rotation + symmetric int8 quantization with row-major scales `[M, K/256]`
// (consumed by variable-length expert-grouped MoE prefill/verify kernels).
__global__ void hint4_h256_quant_b256f_rm(const __nv_bfloat16* __restrict__ x,
                                          int8_t* __restrict__ xq, float* __restrict__ xs_rm,
                                          int M, int K) {
    const int blocks_per_row = K >> 8;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= M * blocks_per_row) return;

    const int row = warp_global / blocks_per_row;
    const int blk = warp_global - row * blocks_per_row;
    const int lane = threadIdx.x & 31;
    const int k_base = (blk << 8) + (lane << 3);

    const uint4 raw = *reinterpret_cast<const uint4*>(x + size_t(row) * K + k_base);
    const __nv_bfloat162* const hp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i + 0] = __bfloat162float(hp[i].x);
        v[2 * i + 1] = __bfloat162float(hp[i].y);
    }
    warp_h256_fwht(v, k_base);

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }
    const float scale = fmaxf(amax / 127.0f, 1e-20f);
    const float inv = 1.0f / scale;

    int8_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qi = __float2int_rn(v[i] * inv);
        q[i] = static_cast<int8_t>(max(-127, min(127, qi)));
    }
    uint2 packed;
    static_assert(sizeof(packed) == sizeof(q));
    memcpy(&packed, q, 8);
    *reinterpret_cast<uint2*>(xq + size_t(row) * K + k_base) = packed;
    if (lane == 0) xs_rm[size_t(row) * blocks_per_row + blk] = scale;
}

// H256 activation rotation to exact FP16 (for W4A16 B=1 decode with zero activation quant error).
__global__ void hint4_h256_rot_bf16_to_f16(const __nv_bfloat16* __restrict__ x,
                                           __half* __restrict__ out, int M, int K) {
    const int blocks_per_row = K >> 8;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= M * blocks_per_row) return;

    const int row = warp_global / blocks_per_row;
    const int blk = warp_global - row * blocks_per_row;
    const int lane = threadIdx.x & 31;
    const int k_base = (blk << 8) + (lane << 3);

    const uint4 raw = *reinterpret_cast<const uint4*>(x + size_t(row) * K + k_base);
    const __nv_bfloat162* const hp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i + 0] = __bfloat162float(hp[i].x);
        v[2 * i + 1] = __bfloat162float(hp[i].y);
    }
    warp_h256_fwht(v, k_base);

    __half2 out4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out4[i] = __floats2half2_rn(v[2 * i + 0], v[2 * i + 1]);
    }
    *reinterpret_cast<uint4*>(out + size_t(row) * K + k_base) =
        *reinterpret_cast<const uint4*>(out4);
}

// One-time load-time repacker: contiguous HINT4 codes `[total_rows, K/2]` -> paired `m16n8k32`
// layout shared by both prefill Tensor Core MMA and B=1 decode GEMV.
// Each thread handles one 32-element chunk (16 bytes).
__global__ void hint4_repack_codes_paired(const uint8_t* __restrict__ src,
                                          uint8_t* __restrict__ dst, int total_rows, int K) {
    const int chunks_per_row = K >> 5;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total_chunks = size_t(total_rows) * chunks_per_row;
    if (idx >= total_chunks) return;

    const uint8_t* const s = src + idx * 16;
    uint8_t* const d = dst + idx * 16;
    // Contiguous s[0..7] holds k=0..15 (2 nibbles/byte); s[8..15] holds k=16..31.
    // Paired d[4*t + {0,1}] = s[2*t + {0,1}]; d[4*t + {2,3}] = s[8 + 2*t + {0,1}].
    const uint4 in_v = *reinterpret_cast<const uint4*>(s);
    const uint16_t* const s16 = reinterpret_cast<const uint16_t*>(&in_v);
    uint16_t out16[8];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        out16[2 * t + 0] = s16[t];
        out16[2 * t + 1] = s16[4 + t];
    }
    *reinterpret_cast<uint4*>(d) = *reinterpret_cast<const uint4*>(out16);
}

// Prefill grouped / dense GEMM entry points (HINT4L & HINT4XL, 128x64 & 64x128 tiles).
__global__ __launch_bounds__(256, 2) void hint4l_gemm_b256f_128x64(
    const int8_t* __restrict__ X, const float* __restrict__ Xs, const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ Wsel, const float* __restrict__ Ws,
    __nv_bfloat16* __restrict__ Out, int M_e, int N, int K) {
    hint4_gemm_b256f_impl<false, 128, 64, 8, 1>(X, Xs, W, Wsel, Ws, Out, M_e, N, K);
}

__global__ __launch_bounds__(128, 2) void hint4l_gemm_b256f_64x128(
    const int8_t* __restrict__ X, const float* __restrict__ Xs, const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ Wsel, const float* __restrict__ Ws,
    __nv_bfloat16* __restrict__ Out, int M_e, int N, int K) {
    hint4_gemm_b256f_impl<false, 64, 128, 4, 1>(X, Xs, W, Wsel, Ws, Out, M_e, N, K);
}

__global__ __launch_bounds__(256, 2) void hint4xl_gemm_b256f_128x64(
    const int8_t* __restrict__ X, const float* __restrict__ Xs, const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ Wsel, const float* __restrict__ Ws,
    __nv_bfloat16* __restrict__ Out, int M_e, int N, int K) {
    hint4_gemm_b256f_impl<true, 128, 64, 8, 1>(X, Xs, W, Wsel, Ws, Out, M_e, N, K);
}

__global__ __launch_bounds__(128, 2) void hint4xl_gemm_b256f_64x128(
    const int8_t* __restrict__ X, const float* __restrict__ Xs, const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ Wsel, const float* __restrict__ Ws,
    __nv_bfloat16* __restrict__ Out, int M_e, int N, int K) {
    hint4_gemm_b256f_impl<true, 64, 128, 4, 1>(X, Xs, W, Wsel, Ws, Out, M_e, N, K);
}

// Fused MoE gate_up + SwiGLU prefill grouped GEMM entry points (128x64 and 64x128 tiles).
__global__ __launch_bounds__(256, 2) void hint4l_moe_gate_up_swiglu_prefill_128x64(
    const int8_t* __restrict__ X, const float* __restrict__ Xs, const uint8_t* __restrict__ W_gu,
    const uint8_t* __restrict__ Sel_gu, const float* __restrict__ Sc_gu,
    __nv_bfloat16* __restrict__ Mid, int M_e, int inter, int K) {
    hint4_moe_gate_up_swiglu_prefill_impl<false, 64, 64>(
        X, Xs, W_gu, Sel_gu, Sc_gu, Mid, M_e, inter, K);
}

__global__ __launch_bounds__(128, 2) void hint4l_moe_gate_up_swiglu_prefill_64x128(
    const int8_t* __restrict__ X, const float* __restrict__ Xs, const uint8_t* __restrict__ W_gu,
    const uint8_t* __restrict__ Sel_gu, const float* __restrict__ Sc_gu,
    __nv_bfloat16* __restrict__ Mid, int M_e, int inter, int K) {
    hint4_moe_gate_up_swiglu_prefill_impl<false, 32, 128>(
        X, Xs, W_gu, Sel_gu, Sc_gu, Mid, M_e, inter, K);
}

__global__ __launch_bounds__(256, 2) void hint4xl_moe_gate_up_swiglu_prefill_128x64(
    const int8_t* __restrict__ X, const float* __restrict__ Xs, const uint8_t* __restrict__ W_gu,
    const uint8_t* __restrict__ Sel_gu, const float* __restrict__ Sc_gu,
    __nv_bfloat16* __restrict__ Mid, int M_e, int inter, int K) {
    hint4_moe_gate_up_swiglu_prefill_impl<true, 64, 64>(
        X, Xs, W_gu, Sel_gu, Sc_gu, Mid, M_e, inter, K);
}

__global__ __launch_bounds__(128, 2) void hint4xl_moe_gate_up_swiglu_prefill_64x128(
    const int8_t* __restrict__ X, const float* __restrict__ Xs, const uint8_t* __restrict__ W_gu,
    const uint8_t* __restrict__ Sel_gu, const float* __restrict__ Sc_gu,
    __nv_bfloat16* __restrict__ Mid, int M_e, int inter, int K) {
    hint4_moe_gate_up_swiglu_prefill_impl<true, 32, 128>(
        X, Xs, W_gu, Sel_gu, Sc_gu, Mid, M_e, inter, K);
}

// B=1 MoE Decode GEMV entry points (Fused H256 BF16 prologue + W4A8 dp4a / W4A16 F32-accum).
__global__ __launch_bounds__(256, 2) void hint4l_moe_gate_up_swiglu_decode_dp4a(
    const __nv_bfloat16* __restrict__ X_bf16, const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ W_gu, const uint8_t* __restrict__ Sel_gu,
    const float* __restrict__ Sc_gu, __nv_bfloat16* __restrict__ Mid, int inter) {
    hint4_moe_gate_up_swiglu_decode_impl<false, false>(
        X_bf16, topk_ids, W_gu, Sel_gu, Sc_gu, Mid, inter);
}

__global__ __launch_bounds__(256, 2) void hint4xl_moe_gate_up_swiglu_decode_dp4a(
    const __nv_bfloat16* __restrict__ X_bf16, const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ W_gu, const uint8_t* __restrict__ Sel_gu,
    const float* __restrict__ Sc_gu, __nv_bfloat16* __restrict__ Mid, int inter) {
    hint4_moe_gate_up_swiglu_decode_impl<true, false>(
        X_bf16, topk_ids, W_gu, Sel_gu, Sc_gu, Mid, inter);
}

__global__ __launch_bounds__(256, 2) void hint4l_moe_gate_up_swiglu_decode_w4a16(
    const __nv_bfloat16* __restrict__ X_bf16, const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ W_gu, const uint8_t* __restrict__ Sel_gu,
    const float* __restrict__ Sc_gu, __nv_bfloat16* __restrict__ Mid, int inter) {
    hint4_moe_gate_up_swiglu_decode_impl<false, true>(
        X_bf16, topk_ids, W_gu, Sel_gu, Sc_gu, Mid, inter);
}

__global__ __launch_bounds__(256, 2) void hint4xl_moe_gate_up_swiglu_decode_w4a16(
    const __nv_bfloat16* __restrict__ X_bf16, const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ W_gu, const uint8_t* __restrict__ Sel_gu,
    const float* __restrict__ Sc_gu, __nv_bfloat16* __restrict__ Mid, int inter) {
    hint4_moe_gate_up_swiglu_decode_impl<true, true>(
        X_bf16, topk_ids, W_gu, Sel_gu, Sc_gu, Mid, inter);
}

__global__ __launch_bounds__(256, 2) void hint4l_moe_down_combine_decode_dp4a(
    const __nv_bfloat16* __restrict__ Mid_bf16, const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, const uint8_t* __restrict__ W_dn,
    const uint8_t* __restrict__ Sel_dn, const float* __restrict__ Sc_dn,
    const __nv_bfloat16* __restrict__ shared_out, const __nv_bfloat16* __restrict__ shared_gate,
    __nv_bfloat16* __restrict__ Out, int H, int top_k) {
    hint4_moe_down_combine_decode_impl<false, false>(
        Mid_bf16, topk_ids, topk_weights, W_dn, Sel_dn, Sc_dn, shared_out, shared_gate, Out, H,
        top_k);
}

__global__ __launch_bounds__(256, 2) void hint4xl_moe_down_combine_decode_dp4a(
    const __nv_bfloat16* __restrict__ Mid_bf16, const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, const uint8_t* __restrict__ W_dn,
    const uint8_t* __restrict__ Sel_dn, const float* __restrict__ Sc_dn,
    const __nv_bfloat16* __restrict__ shared_out, const __nv_bfloat16* __restrict__ shared_gate,
    __nv_bfloat16* __restrict__ Out, int H, int top_k) {
    hint4_moe_down_combine_decode_impl<true, false>(
        Mid_bf16, topk_ids, topk_weights, W_dn, Sel_dn, Sc_dn, shared_out, shared_gate, Out, H,
        top_k);
}

__global__ __launch_bounds__(256, 3) void hint4l_moe_down_combine_decode_w4a16(
    const __nv_bfloat16* __restrict__ Mid_bf16, const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, const uint8_t* __restrict__ W_dn,
    const uint8_t* __restrict__ Sel_dn, const float* __restrict__ Sc_dn,
    const __nv_bfloat16* __restrict__ shared_out, const __nv_bfloat16* __restrict__ shared_gate,
    __nv_bfloat16* __restrict__ Out, int H, int top_k) {
    hint4_moe_down_combine_decode_impl<false, true>(
        Mid_bf16, topk_ids, topk_weights, W_dn, Sel_dn, Sc_dn, shared_out, shared_gate, Out, H,
        top_k);
}

__global__ __launch_bounds__(256, 3) void hint4xl_moe_down_combine_decode_w4a16(
    const __nv_bfloat16* __restrict__ Mid_bf16, const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, const uint8_t* __restrict__ W_dn,
    const uint8_t* __restrict__ Sel_dn, const float* __restrict__ Sc_dn,
    const __nv_bfloat16* __restrict__ shared_out, const __nv_bfloat16* __restrict__ shared_gate,
    __nv_bfloat16* __restrict__ Out, int H, int top_k) {
    hint4_moe_down_combine_decode_impl<true, true>(
        Mid_bf16, topk_ids, topk_weights, W_dn, Sel_dn, Sc_dn, shared_out, shared_gate, Out, H,
        top_k);
}

// Variable-length expert-grouped MoE prefill / verify entry points (`qwen4_expert_group`).
__global__ __launch_bounds__(256, 2) void hint4l_moe_gate_up_swiglu_grouped(
    const int8_t* __restrict__ X_i8, const float* __restrict__ Xs_rm,
    const uint8_t* __restrict__ W_gu, const uint8_t* __restrict__ Sel_gu,
    const float* __restrict__ Sc_gu, __nv_bfloat16* __restrict__ Mid,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ group_counts, int inter, int K, int top_k) {
    hint4_moe_gate_up_swiglu_grouped_impl<false>(
        X_i8, Xs_rm, W_gu, Sel_gu, Sc_gu, Mid, perm, tiles, group_counts, inter, K, top_k);
}

__global__ __launch_bounds__(256, 2) void hint4xl_moe_gate_up_swiglu_grouped(
    const int8_t* __restrict__ X_i8, const float* __restrict__ Xs_rm,
    const uint8_t* __restrict__ W_gu, const uint8_t* __restrict__ Sel_gu,
    const float* __restrict__ Sc_gu, __nv_bfloat16* __restrict__ Mid,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ group_counts, int inter, int K, int top_k) {
    hint4_moe_gate_up_swiglu_grouped_impl<true>(
        X_i8, Xs_rm, W_gu, Sel_gu, Sc_gu, Mid, perm, tiles, group_counts, inter, K, top_k);
}

__global__ __launch_bounds__(256, 2) void hint4l_moe_down_grouped(
    const int8_t* __restrict__ Mid_i8, const float* __restrict__ Mid_s_rm,
    const uint8_t* __restrict__ W_dn, const uint8_t* __restrict__ Sel_dn,
    const float* __restrict__ Sc_dn, __nv_bfloat16* __restrict__ DownPair,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ group_counts, int H, int K) {
    hint4_moe_down_grouped_impl<false>(
        Mid_i8, Mid_s_rm, W_dn, Sel_dn, Sc_dn, DownPair, perm, tiles, group_counts, H, K);
}

__global__ __launch_bounds__(256, 2) void hint4xl_moe_down_grouped(
    const int8_t* __restrict__ Mid_i8, const float* __restrict__ Mid_s_rm,
    const uint8_t* __restrict__ W_dn, const uint8_t* __restrict__ Sel_dn,
    const float* __restrict__ Sc_dn, __nv_bfloat16* __restrict__ DownPair,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ tiles,
    const int32_t* __restrict__ group_counts, int H, int K) {
    hint4_moe_down_grouped_impl<true>(
        Mid_i8, Mid_s_rm, W_dn, Sel_dn, Sc_dn, DownPair, perm, tiles, group_counts, H, K);
}

}  // extern "C"
