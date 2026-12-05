// Expert-grouped Tensor Core MMA (`mma.sync.aligned.m16n8k16`) kernels for Qwen 4 MoE
// (`qwen4_moe`): supports both official block-128x128 FP8-E4M3 and ModelOpt/RadixArk NVFP4
// routed experts across speculative verify (`W=2..8`) and prefill (`N=2..1024+`).
//
// Pipeline per MoE layer:
// 1. `qwen4_expert_group`: single 1024-thread CTA counts `(row, slot)` pairs per expert,
//    computes prefix sums, emits 64-pair tile descriptors `(expert, start, count, 0)`, and
//    scatters flat pair indices `0..pairs` into `perm`.
// 2. `qwen4_experts_gate_up_{fp8_b128,nvfp4}_grouped`: each CTA computes 64 output columns
//    of BOTH `gate` (warps 0..3) and `up` (warps 4..7) for up to 64 pairs of one expert,
//    sharing the `cp.async`-pipelined BF16 `x` tile in SMEM once across both projections,
//    and fuses BF16-rounded SwiGLU (`silu(bf16(gate)) * bf16(up)`) into coalesced `uint4`
//    writes to `mid[pair, n]`.
// 3. `qwen4_experts_down_{fp8_b128,nvfp4}_grouped`: each CTA computes 128 output columns of
//    `down` for up to 64 pairs of one expert, writing `down_pair[pair, d]` with coalesced
//    `uint4` stores.
// 4. `qwen4_experts_combine_shared`: vectorized `uint4` deterministic slot-order weighted sum
//    across `slot = 0..top_k` plus `+ sigmoid(shared_gate[r]) * shared_out[r, d]`.
//
// Numerics:
// - FP8-b128: E4M3 weights widen bit-exact to BF16 (`e4m3x2_to_bf16x2`), accumulate 64 K-values
//   per stage in full F32 via `mma.sync.m16n8k16`, then apply the exact F32 block-128x128
//   `weight_scale_inv[e, n_blk, k_blk]` (`fmaf(tmp, s, acc)`).
// - NVFP4: E2M1 weights times E4M3 block scales fit bit-exact in BF16 (<= 6 sig bits, full
//   normal range via 2^-112 / 2^+112 scale lifting), accumulate in full F32 across all K-stages
//   via `mma.sync.m16n8k16`, and multiply once by `weight_scale_2[e]` in the epilogue.
// - Row independence: every pair column executes the exact same MMA instructions in the same
//   K-order regardless of other pairs in the tile, guaranteeing bit-exact row invariance.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#if !SIPHON_SM89
#include <cuda_fp4.h>
#endif
#include <cuda_fp8.h>
#include <cstdint>

#include "arch.cuh"
#include "ptx_common.cuh"
#include "quant_common.cuh"

namespace {

using siphon_ptx::cp_async16_cg_evict_zfill;
using siphon_ptx::cp_async16_cg_zfill;
using siphon_ptx::cp_async_commit;
using siphon_ptx::cp_async_wait;
using siphon_ptx::evict_first_policy;
using siphon_ptx::mma_bf16_m16n8k16;
using siphon_ptx::smem_addr;
using siphon_quant::bf16x2_mul;
using siphon_quant::e2m1x2_to_scaled_bf16x2;
using siphon_quant::e4m3x2_scale_pairs;
using siphon_quant::e4m3x2_to_bf16x2;

constexpr int kTileN = 128;       // Weight rows per CTA (64 gate + 64 up, or 128 down)
constexpr int kGateUpOutN = 64;   // Output columns per CTA for fused gate+up
constexpr int kTileT = 64;        // Max pairs per tile
constexpr int kTileK = 64;        // K elements per pipeline stage
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;  // 256 threads/CTA
constexpr int kStages = 3;
constexpr int kMaxExperts = 1024;
constexpr int kGroupThreads = 1024;

__device__ __forceinline__ float bf16_lo(uint32_t pair) { return __uint_as_float(pair << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t pair) { return __uint_as_float(pair & 0xffff0000u); }
__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float sigmoidf_fast(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x * sigmoidf_fast(x); }

__device__ __forceinline__ uint32_t pack_bf16x2_f32(float lo, float hi) {
    const uint16_t a = __bfloat16_as_ushort(f32_to_bf16(lo));
    const uint16_t b = __bfloat16_as_ushort(f32_to_bf16(hi));
    return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ void cp_async16_w(void* dst, const void* src, int src_bytes,
                                             uint64_t policy) {
#if SIPHON_SM89
    cp_async16_cg_evict_zfill(smem_addr(dst), src, src_bytes, policy);
#else
    (void)policy;
    cp_async16_cg_zfill(smem_addr(dst), src, src_bytes);
#endif
}

__device__ __forceinline__ void cp_async16_x(void* dst, const void* src, int src_bytes) {
    cp_async16_cg_zfill(smem_addr(dst), src, src_bytes);
}

template <int kBytes>
__device__ __forceinline__ void cp_async_scale(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;" ::"r"(smem_addr(dst)), "l"(src),
                 "n"(kBytes), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void prefetch_l2_bulk(const void* src, uint32_t bytes) {
#if SIPHON_SM89
    const auto* p = static_cast<const char*>(src);
    for (uint32_t line = 0; line < bytes; line += 128) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p + line) : "memory");
    }
#else
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
#endif
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0,
                                         uint32_t b1) {
    mma_bf16_m16n8k16(c, a[0], a[1], a[2], a[3], b0, b1);
}

// Inclusive prefix sum over 1024 threads.
__device__ __forceinline__ int block_scan_1024(int v, int* warp_sums) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_up_sync(0xffffffffu, v, offset);
        if (lane >= offset) v += other;
    }
    if (lane == 31) warp_sums[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int s = warp_sums[lane];
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int other = __shfl_up_sync(0xffffffffu, s, offset);
            if (lane >= offset) s += other;
        }
        warp_sums[lane] = s;
    }
    __syncthreads();
    const int res = v + (warp > 0 ? warp_sums[warp - 1] : 0);
    __syncthreads();
    return res;
}

// Shared memory layout for one pipeline stage.
template <bool kFp4>
struct StageLayout {
    static constexpr int kWeightRow = kFp4 ? (kTileK / 2) : kTileK;  // 32B (NVFP4) or 64B (FP8)
    static constexpr int kWeight = kTileN * kWeightRow;              // 4096B or 8192B
    static constexpr int kInput = kTileT * kTileK * 2;               // 8192B (64 pairs x 64 bf16)
    static constexpr int kBytes = kWeight + kInput;                  // 12288B or 16384B
};

// NVFP4 block scales: 4 bytes per row per 64-K stage -> load 8 bytes every even stage (2 chunks).
struct Nvfp4ScaleLayout {
    static constexpr int kScaleRow = 8;
    static constexpr int kScaleSlot = kTileN * kScaleRow;  // 1024B
    static constexpr int kScaleSlots = (kStages + 2) / 2;  // 2 slots = 2048B
};

// Epilogue write helper for fused gate+up SwiGLU:
// reads `staged_gate[64][72]` and `staged_up[64][72]`, writes coalesced `uint4` to `mid[pair, n]`.
constexpr int kGateUpOutStride = kGateUpOutN + 8;  // 72 bf16 (144 B) -> bank-conflict free
constexpr int kDownOutStride = kTileN + 8;         // 136 bf16 (272 B) -> bank-conflict free

__device__ __noinline__ void write_gate_up_swiglu(const __nv_bfloat16* staged_gate,
                                                  const __nv_bfloat16* staged_up,
                                                  __nv_bfloat16* __restrict__ mid,
                                                  const int32_t* __restrict__ pairs, int count,
                                                  int inter, int n0) {
    const int cols = min(kGateUpOutN, inter - n0);
    constexpr int kVecsPerPair = kGateUpOutN / 8;  // 8 uint4s per pair
    for (int unit = threadIdx.x; unit < count * kVecsPerPair; unit += kThreads) {
        const int pair = unit / kVecsPerPair;
        const int part = unit % kVecsPerPair;
        if (part * 8 < cols) {
            const int off = pair * kGateUpOutStride + part * 8;
            const uint4 gv = *reinterpret_cast<const uint4*>(staged_gate + off);
            const uint4 uv = *reinterpret_cast<const uint4*>(staged_up + off);
            uint4 ov;
            ov.x = pack_bf16x2_f32(siluf(bf16_lo(gv.x)) * bf16_lo(uv.x),
                                   siluf(bf16_hi(gv.x)) * bf16_hi(uv.x));
            ov.y = pack_bf16x2_f32(siluf(bf16_lo(gv.y)) * bf16_lo(uv.y),
                                   siluf(bf16_hi(gv.y)) * bf16_hi(uv.y));
            ov.z = pack_bf16x2_f32(siluf(bf16_lo(gv.z)) * bf16_lo(uv.z),
                                   siluf(bf16_hi(gv.z)) * bf16_hi(uv.z));
            ov.w = pack_bf16x2_f32(siluf(bf16_lo(gv.w)) * bf16_lo(uv.w),
                                   siluf(bf16_hi(gv.w)) * bf16_hi(uv.w));
            __nv_bfloat16* dst = mid + static_cast<size_t>(pairs[pair]) * inter + n0 + part * 8;
            *reinterpret_cast<uint4*>(dst) = ov;
        }
    }
}

__device__ __noinline__ void write_down_tile(const __nv_bfloat16* staged,
                                             __nv_bfloat16* __restrict__ out,
                                             const int32_t* __restrict__ pairs, int count,
                                             int hidden, int n0) {
    const int cols = min(kTileN, hidden - n0);
    constexpr int kVecsPerPair = kTileN / 8;  // 16 uint4s per pair
    for (int unit = threadIdx.x; unit < count * kVecsPerPair; unit += kThreads) {
        const int pair = unit / kVecsPerPair;
        const int part = unit % kVecsPerPair;
        if (part * 8 < cols) {
            const uint4 v =
                *reinterpret_cast<const uint4*>(staged + pair * kDownOutStride + part * 8);
            __nv_bfloat16* dst = out + static_cast<size_t>(pairs[pair]) * hidden + n0 + part * 8;
            *reinterpret_cast<uint4*>(dst) = v;
        }
    }
}

// ---------------------------------------------------------------------------
// FP8-b128 Grouped Tensor Core MMA Implementation (`kGateUp = true` or `false`)
// ---------------------------------------------------------------------------

template <bool kGateUp>
__device__ void experts_fp8_b128_grouped_impl(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w0,
    const float* __restrict__ s0, const uint8_t* __restrict__ w1, const float* __restrict__ s1,
    __nv_bfloat16* __restrict__ out, const int32_t* __restrict__ perm,
    const int4* __restrict__ tiles, const int32_t* __restrict__ group_counts, int n, int k,
    int top_k) {
    using S = StageLayout<false>;
    const int tile_count = group_counts[0];
    if (static_cast<int>(blockIdx.y) >= tile_count) return;

    const int4 tile = tiles[blockIdx.y];
    const int expert = tile.x;
    const int start = tile.y;
    const int count = tile.z;
    const int n0 = static_cast<int>(blockIdx.x) * (kGateUp ? kGateUpOutN : kTileN);

    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t policy = evict_first_policy();

    // Weight cp.async source pointers: 512 uint4 units / 256 threads = 2 units/thread.
    constexpr int kWeightUnits = S::kWeight / 16 / kThreads;  // 2
    const uint8_t* weight_src[kWeightUnits];
    uint32_t weight_valid_mask = 0;
#pragma unroll
    for (int i = 0; i < kWeightUnits; ++i) {
        const int unit = tid + i * kThreads;
        const int row_in_cta = unit / (S::kWeightRow / 16);  // 0..127
        const int part = unit % (S::kWeightRow / 16);        // 0..3
        if constexpr (kGateUp) {
            const bool is_up = row_in_cta >= kGateUpOutN;
            const int r = is_up ? (row_in_cta - kGateUpOutN) : row_in_cta;
            const bool valid = (n0 + r) < n;
            weight_valid_mask |= static_cast<uint32_t>(valid) << i;
            const uint8_t* w_base = is_up ? w1 : w0;
            weight_src[i] = valid ? (w_base + (static_cast<size_t>(expert) * n + n0 + r) * k +
                                     part * 16)
                                  : w_base;
        } else {
            const bool valid = (n0 + row_in_cta) < n;
            weight_valid_mask |= static_cast<uint32_t>(valid) << i;
            weight_src[i] =
                valid ? (w0 + (static_cast<size_t>(expert) * n + n0 + row_in_cta) * k + part * 16)
                      : w0;
        }
    }
    const int weight_dst0 = tid * 16;

    // Input cp.async source pointers: 512 uint4 units / 256 threads = 2 units/thread.
    const int fragments = (count + 7) >> 3;
    const int active_frags = fragments <= 4 ? fragments : ((fragments + 1) & ~1);
    constexpr int kInputUnits = S::kInput / 16 / kThreads;  // 2
    const __nv_bfloat16* input_src[kInputUnits];
    const int input_pair0 = tid >> 3;  // 0..31
    const int input_part = tid & 7;    // 0..7
    const int input_dst0 = S::kWeight + input_pair0 * 128 + (input_part ^ (input_pair0 & 1)) * 16;
    uint32_t input_valid_mask = 0;
    uint32_t input_load_mask = 0;
#pragma unroll
    for (int i = 0; i < kInputUnits; ++i) {
        const int pair = input_pair0 + 32 * i;
        const int entry = perm[start + (pair < count ? pair : 0)];
        const int input_row = kGateUp ? (entry / top_k) : entry;
        input_src[i] = x + static_cast<size_t>(input_row) * k + input_part * 8;
        input_valid_mask |= static_cast<uint32_t>(pair < count) << i;
        input_load_mask |= static_cast<uint32_t>(pair < active_frags * 8) << i;
    }

    auto load_stage = [&](int chunk, int stage) {
        uint8_t* base = smem + stage * S::kBytes;
        const int k0 = chunk * kTileK;
#pragma unroll
        for (int i = 0; i < kWeightUnits; ++i) {
            const int bytes = ((weight_valid_mask >> i) & 1u) ? 16 : 0;
            cp_async16_w(base + weight_dst0 + i * 4096, weight_src[i] + k0, bytes, policy);
        }
#pragma unroll
        for (int i = 0; i < kInputUnits; ++i) {
            if ((input_load_mask >> i) & 1u) {
                cp_async16_x(base + input_dst0 + i * 4096, input_src[i] + k0,
                             ((input_valid_mask >> i) & 1u) ? 16 : 0);
            }
        }
    };

    const int n_blocks = (n + 127) >> 7;
    const int k_blocks = (k + 127) >> 7;
    const int n_blk = n0 >> 7;
    const size_t s_base = (static_cast<size_t>(expert) * n_blocks + n_blk) * k_blocks;
    const float* warp_scale_ptr = (kGateUp && warp >= 4) ? (s1 + s_base) : (s0 + s_base);

    const bool warp_active = kGateUp ? (n0 + (warp & 3) * 16 < n) : (n0 + warp * 16 < n);
    const bool first_tile = (blockIdx.y == 0) || (tiles[blockIdx.y - 1].x != expert);
    if (first_tile && warp_active && lane == 0) {
        const uint8_t* w_base = (kGateUp && warp >= 4) ? w1 : w0;
        const int w_r0 = n0 + (kGateUp ? (warp & 3) : warp) * 16;
        const uint32_t bytes = static_cast<uint32_t>(min(16, n - w_r0)) * static_cast<uint32_t>(k);
        prefetch_l2_bulk(w_base + (static_cast<size_t>(expert) * n + w_r0) * k, bytes);
    }

    const int chunks = k / kTileK;
    float acc[kTileT / 8][4];
#pragma unroll
    for (int j = 0; j < kTileT / 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
    }

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < chunks) load_stage(s, s);
        cp_async_commit();
    }

    const int row0 = warp * 16 + g;

    auto compute = [&]<int kFragments>(int chunk, int stage) {
        const uint8_t* base = smem + stage * S::kBytes;
        const float blk_scale = warp_scale_ptr[chunk >> 1];

        const uint8_t* w_lo_ptr = base + row0 * S::kWeightRow + 16 * t;
        const uint8_t* w_hi_ptr = base + (row0 + 8) * S::kWeightRow + 16 * t;

        const uint4* inputs = reinterpret_cast<const uint4*>(base + S::kWeight);
        const int swap = g & 1;
        const uint4* in0 = inputs + g * 8 + ((2 * t) ^ swap);
        const uint4* in1 = inputs + g * 8 + ((2 * t + 1) ^ swap);

        auto run_half = [&](const uint2 w_lo, const uint2 w_hi, const uint4* in_ptr) {
            uint32_t a[2][4];
            a[0][0] = e4m3x2_to_bf16x2(w_lo.x & 0xffffu);
            a[0][1] = e4m3x2_to_bf16x2(w_hi.x & 0xffffu);
            a[0][2] = e4m3x2_to_bf16x2(w_lo.x >> 16);
            a[0][3] = e4m3x2_to_bf16x2(w_hi.x >> 16);
            a[1][0] = e4m3x2_to_bf16x2(w_lo.y & 0xffffu);
            a[1][1] = e4m3x2_to_bf16x2(w_hi.y & 0xffffu);
            a[1][2] = e4m3x2_to_bf16x2(w_lo.y >> 16);
            a[1][3] = e4m3x2_to_bf16x2(w_hi.y >> 16);

#pragma unroll
            for (int j = 0; j < kFragments; ++j) {
                const uint4 v = in_ptr[j * 64];
                float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_bf16(tmp, a[0], v.x, v.y);
                mma_bf16(tmp, a[1], v.z, v.w);
                acc[j][0] = fmaf(tmp[0], blk_scale, acc[j][0]);
                acc[j][1] = fmaf(tmp[1], blk_scale, acc[j][1]);
                acc[j][2] = fmaf(tmp[2], blk_scale, acc[j][2]);
                acc[j][3] = fmaf(tmp[3], blk_scale, acc[j][3]);
            }
        };

        run_half(*reinterpret_cast<const uint2*>(w_lo_ptr),
                 *reinterpret_cast<const uint2*>(w_hi_ptr), in0);
        run_half(*reinterpret_cast<const uint2*>(w_lo_ptr + 8),
                 *reinterpret_cast<const uint2*>(w_hi_ptr + 8), in1);
    };

    auto main_loop = [&]<int kFragments>() {
        for (int chunk0 = 0; chunk0 < chunks; chunk0 += kStages) {
#pragma unroll
            for (int stage = 0; stage < kStages; ++stage) {
                const int chunk = chunk0 + stage;
                if (chunk < chunks) {
                    cp_async_wait<kStages - 2>();
                    __syncthreads();
                    const int next = chunk + kStages - 1;
                    if (next < chunks) {
                        load_stage(next, (stage + kStages - 1) % kStages);
                    }
                    cp_async_commit();
                    if (warp_active) {
                        compute.template operator()<kFragments>(chunk, stage);
                    }
                }
            }
        }
    };

    if (fragments <= 1) {
        main_loop.template operator()<1>();
    } else if (fragments <= 2) {
        main_loop.template operator()<2>();
    } else if (fragments <= 3) {
        main_loop.template operator()<3>();
    } else if (fragments <= 4) {
        main_loop.template operator()<4>();
    } else if (fragments <= 6) {
        main_loop.template operator()<6>();
    } else {
        main_loop.template operator()<8>();
    }

    cp_async_wait<0>();
    __syncthreads();

    if constexpr (kGateUp) {
        __nv_bfloat16* staged_gate = reinterpret_cast<__nv_bfloat16*>(smem);
        __nv_bfloat16* staged_up = staged_gate + kTileT * kGateUpOutStride;
        __nv_bfloat16* my_staged = (warp >= 4) ? staged_up : staged_gate;
        const int local_row0 = (warp & 3) * 16 + g;
        if (warp_active) {
#pragma unroll
            for (int j = 0; j < kTileT / 8; ++j) {
                const int pair = j * 8 + 2 * t;
                my_staged[pair * kGateUpOutStride + local_row0] = f32_to_bf16(acc[j][0]);
                my_staged[(pair + 1) * kGateUpOutStride + local_row0] = f32_to_bf16(acc[j][1]);
                my_staged[pair * kGateUpOutStride + local_row0 + 8] = f32_to_bf16(acc[j][2]);
                my_staged[(pair + 1) * kGateUpOutStride + local_row0 + 8] = f32_to_bf16(acc[j][3]);
            }
        }
        __syncthreads();
        write_gate_up_swiglu(staged_gate, staged_up, out, perm + start, count, n, n0);
    } else {
        __nv_bfloat16* staged = reinterpret_cast<__nv_bfloat16*>(smem);
        if (warp_active) {
#pragma unroll
            for (int j = 0; j < kTileT / 8; ++j) {
                const int pair = j * 8 + 2 * t;
                staged[pair * kDownOutStride + row0] = f32_to_bf16(acc[j][0]);
                staged[(pair + 1) * kDownOutStride + row0] = f32_to_bf16(acc[j][1]);
                staged[pair * kDownOutStride + row0 + 8] = f32_to_bf16(acc[j][2]);
                staged[(pair + 1) * kDownOutStride + row0 + 8] = f32_to_bf16(acc[j][3]);
            }
        }
        __syncthreads();
        write_down_tile(staged, out, perm + start, count, n, n0);
    }
}

// ---------------------------------------------------------------------------
// NVFP4 Grouped Tensor Core MMA Implementation (`kGateUp = true` or `false`)
// ---------------------------------------------------------------------------

template <bool kGateUp>
__device__ void experts_nvfp4_grouped_impl(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ s0, const float* __restrict__ s2_0,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1,
    const float* __restrict__ s2_1, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ perm, const int4* __restrict__ tiles,
    const int32_t* __restrict__ group_counts, int n, int k, int top_k) {
    using S = StageLayout<true>;
    using SC = Nvfp4ScaleLayout;
    const int tile_count = group_counts[0];
    if (static_cast<int>(blockIdx.y) >= tile_count) return;

    const int4 tile = tiles[blockIdx.y];
    const int expert = tile.x;
    const int start = tile.y;
    const int count = tile.z;
    const int n0 = static_cast<int>(blockIdx.x) * (kGateUp ? kGateUpOutN : kTileN);

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const scale_ring = smem + kStages * S::kBytes;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t policy = evict_first_policy();

    // Weight cp.async source pointers: 256 uint4 units / 256 threads = 1 unit/thread.
    const size_t w_row_bytes = static_cast<size_t>(k >> 1);
    const size_t s_row_bytes = static_cast<size_t>(k >> 4);
    const int w_row_in_cta = tid >> 1;  // 0..127
    const int w_part = tid & 1;         // 0..1
    const uint8_t* weight_src;
    bool weight_valid;
    if constexpr (kGateUp) {
        const bool is_up = w_row_in_cta >= kGateUpOutN;
        const int r = is_up ? (w_row_in_cta - kGateUpOutN) : w_row_in_cta;
        weight_valid = (n0 + r) < n;
        const uint8_t* w_base = is_up ? w1 : w0;
        weight_src = weight_valid
                         ? (w_base + (static_cast<size_t>(expert) * n + n0 + r) * w_row_bytes +
                            w_part * 16)
                         : w_base;
    } else {
        weight_valid = (n0 + w_row_in_cta) < n;
        weight_src =
            weight_valid
                ? (w0 + (static_cast<size_t>(expert) * n + n0 + w_row_in_cta) * w_row_bytes +
                   w_part * 16)
                : w0;
    }
    const int weight_dst0 = tid * 16;

    // Scale cp.async source pointers: threads 0..127 load 8 bytes (2 chunks of 4 groups) per row.
    bool scale_load = false;
    const uint8_t* scale_src = s0;
    if (tid < kTileN) {
        if constexpr (kGateUp) {
            const bool is_up = tid >= kGateUpOutN;
            const int r = is_up ? (tid - kGateUpOutN) : tid;
            scale_load = (n0 + r) < n;
            const uint8_t* s_base = is_up ? s1 : s0;
            scale_src = scale_load
                            ? (s_base + (static_cast<size_t>(expert) * n + n0 + r) * s_row_bytes)
                            : s_base;
        } else {
            scale_load = (n0 + tid) < n;
            scale_src = scale_load
                            ? (s0 + (static_cast<size_t>(expert) * n + n0 + tid) * s_row_bytes)
                            : s0;
        }
    }

    // Input cp.async source pointers: 512 uint4 units / 256 threads = 2 units/thread.
    const int fragments = (count + 7) >> 3;
    const int active_frags = fragments <= 4 ? fragments : ((fragments + 1) & ~1);
    constexpr int kInputUnits = S::kInput / 16 / kThreads;  // 2
    const __nv_bfloat16* input_src[kInputUnits];
    const int input_pair0 = tid >> 3;
    const int input_part = tid & 7;
    const int input_dst0 = S::kWeight + input_pair0 * 128 + (input_part ^ (input_pair0 & 1)) * 16;
    uint32_t input_valid_mask = 0;
    uint32_t input_load_mask = 0;
#pragma unroll
    for (int i = 0; i < kInputUnits; ++i) {
        const int pair = input_pair0 + 32 * i;
        const int entry = perm[start + (pair < count ? pair : 0)];
        const int input_row = kGateUp ? (entry / top_k) : entry;
        input_src[i] = x + static_cast<size_t>(input_row) * k + input_part * 8;
        input_valid_mask |= static_cast<uint32_t>(pair < count) << i;
        input_load_mask |= static_cast<uint32_t>(pair < active_frags * 8) << i;
    }

    const int chunks = k / kTileK;
    auto load_stage = [&](int chunk, int stage) {
        uint8_t* base = smem + stage * S::kBytes;
        const int k0 = chunk * kTileK;
        if ((chunk & 1) == 0 && scale_load) {
            const int slot = (chunk >> 1) % SC::kScaleSlots;
            const int rem_bytes =
                min(SC::kScaleRow, static_cast<int>(s_row_bytes) - (chunk >> 1) * SC::kScaleRow);
            cp_async_scale<SC::kScaleRow>(scale_ring + slot * SC::kScaleSlot + tid * SC::kScaleRow,
                                          scale_src + (chunk >> 1) * SC::kScaleRow,
                                          max(rem_bytes, 0));
        }
        cp_async16_w(base + weight_dst0, weight_src + (k0 >> 1), weight_valid ? 16 : 0, policy);
#pragma unroll
        for (int i = 0; i < kInputUnits; ++i) {
            if ((input_load_mask >> i) & 1u) {
                cp_async16_x(base + input_dst0 + i * 4096, input_src[i] + k0,
                             ((input_valid_mask >> i) & 1u) ? 16 : 0);
            }
        }
    };

    const bool warp_active = kGateUp ? (n0 + (warp & 3) * 16 < n) : (n0 + warp * 16 < n);
    const bool first_tile = (blockIdx.y == 0) || (tiles[blockIdx.y - 1].x != expert);
    if (first_tile && warp_active && lane == 0) {
        const uint8_t* w_base = (kGateUp && warp >= 4) ? w1 : w0;
        const uint8_t* s_base = (kGateUp && warp >= 4) ? s1 : s0;
        const int w_r0 = n0 + (kGateUp ? (warp & 3) : warp) * 16;
        const uint32_t rows_w = static_cast<uint32_t>(min(16, n - w_r0));
        prefetch_l2_bulk(w_base + (static_cast<size_t>(expert) * n + w_r0) * w_row_bytes,
                         rows_w * static_cast<uint32_t>(w_row_bytes));
        prefetch_l2_bulk(s_base + (static_cast<size_t>(expert) * n + w_r0) * s_row_bytes,
                         rows_w * static_cast<uint32_t>(s_row_bytes));
    }

    float acc[kTileT / 8][4];
#pragma unroll
    for (int j = 0; j < kTileT / 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
    }

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < chunks) load_stage(s, s);
        cp_async_commit();
    }

    const int row0 = warp * 16 + g;

    auto compute = [&]<int kFragments>(int chunk, int stage) {
        const uint8_t* base = smem + stage * S::kBytes;
        const uint8_t* scale_slot =
            scale_ring + ((chunk >> 1) % SC::kScaleSlots) * SC::kScaleSlot + 4 * (chunk & 1) + t;
        const uint32_t s_pair_bytes =
            static_cast<uint32_t>(scale_slot[row0 * SC::kScaleRow]) |
            (static_cast<uint32_t>(scale_slot[(row0 + 8) * SC::kScaleRow]) << 8);
        uint32_t sc_lo, sc_hi;
        e4m3x2_scale_pairs(s_pair_bytes, sc_lo, sc_hi);

        const uint2 w_lo = *reinterpret_cast<const uint2*>(base + row0 * S::kWeightRow + 8 * t);
        const uint2 w_hi =
            *reinterpret_cast<const uint2*>(base + (row0 + 8) * S::kWeightRow + 8 * t);

        const uint4* inputs = reinterpret_cast<const uint4*>(base + S::kWeight);
        const int swap = g & 1;
        const uint4* in0 = inputs + g * 8 + ((2 * t) ^ swap);
        const uint4* in1 = inputs + g * 8 + ((2 * t + 1) ^ swap);

        auto run_half = [&](const uint32_t (&a)[2][4], const uint4* in_ptr) {
            uint4 v[2];
            v[0] = in_ptr[0];
#pragma unroll
            for (int j = 0; j < kFragments; ++j) {
                const int cur = j & 1;
                if (j + 1 < kFragments) v[cur ^ 1] = in_ptr[(j + 1) * 64];
                mma_bf16(acc[j], a[0], v[cur].x, v[cur].y);
                mma_bf16(acc[j], a[1], v[cur].z, v[cur].w);
            }
        };

        uint32_t a[2][4];
        a[0][0] = bf16x2_mul(e2m1x2_to_scaled_bf16x2(w_lo.x), sc_lo);
        a[0][1] = bf16x2_mul(e2m1x2_to_scaled_bf16x2(w_hi.x), sc_hi);
        a[0][2] = bf16x2_mul(e2m1x2_to_scaled_bf16x2(w_lo.x >> 8), sc_lo);
        a[0][3] = bf16x2_mul(e2m1x2_to_scaled_bf16x2(w_hi.x >> 8), sc_hi);
        a[1][0] = bf16x2_mul(e2m1x2_to_scaled_bf16x2(w_lo.x >> 16), sc_lo);
        a[1][1] = bf16x2_mul(e2m1x2_to_scaled_bf16x2(w_hi.x >> 16), sc_hi);
        a[1][2] = bf16x2_mul(e2m1x2_to_scaled_bf16x2(w_lo.x >> 24), sc_lo);
        a[1][3] = bf16x2_mul(e2m1x2_to_scaled_bf16x2(w_hi.x >> 24), sc_hi);
        run_half(a, in0);

        a[0][0] = bf16x2_mul(e2m1x2_to_scaled_bf16x2(w_lo.y), sc_lo);
        a[0][1] = bf16x2_mul(e2m1x2_to_scaled_bf16x2(w_hi.y), sc_hi);
        a[0][2] = bf16x2_mul(e2m1x2_to_scaled_bf16x2(w_lo.y >> 8), sc_lo);
        a[0][3] = bf16x2_mul(e2m1x2_to_scaled_bf16x2(w_hi.y >> 8), sc_hi);
        a[1][0] = bf16x2_mul(e2m1x2_to_scaled_bf16x2(w_lo.y >> 16), sc_lo);
        a[1][1] = bf16x2_mul(e2m1x2_to_scaled_bf16x2(w_hi.y >> 16), sc_hi);
        a[1][2] = bf16x2_mul(e2m1x2_to_scaled_bf16x2(w_lo.y >> 24), sc_lo);
        a[1][3] = bf16x2_mul(e2m1x2_to_scaled_bf16x2(w_hi.y >> 24), sc_hi);
        run_half(a, in1);
    };

    auto main_loop = [&]<int kFragments>() {
        for (int chunk0 = 0; chunk0 < chunks; chunk0 += kStages) {
#pragma unroll
            for (int stage = 0; stage < kStages; ++stage) {
                const int chunk = chunk0 + stage;
                if (chunk < chunks) {
                    cp_async_wait<kStages - 2>();
                    __syncthreads();
                    const int next = chunk + kStages - 1;
                    if (next < chunks) {
                        load_stage(next, (stage + kStages - 1) % kStages);
                    }
                    cp_async_commit();
                    if (warp_active) {
                        compute.template operator()<kFragments>(chunk, stage);
                    }
                }
            }
        }
    };

    if (fragments <= 1) {
        main_loop.template operator()<1>();
    } else if (fragments <= 2) {
        main_loop.template operator()<2>();
    } else if (fragments <= 3) {
        main_loop.template operator()<3>();
    } else if (fragments <= 4) {
        main_loop.template operator()<4>();
    } else if (fragments <= 6) {
        main_loop.template operator()<6>();
    } else {
        main_loop.template operator()<8>();
    }

    cp_async_wait<0>();
    __syncthreads();

    if constexpr (kGateUp) {
        const float outer = (warp >= 4) ? s2_1[expert] : s2_0[expert];
        __nv_bfloat16* staged_gate = reinterpret_cast<__nv_bfloat16*>(smem);
        __nv_bfloat16* staged_up = staged_gate + kTileT * kGateUpOutStride;
        __nv_bfloat16* my_staged = (warp >= 4) ? staged_up : staged_gate;
        const int local_row0 = (warp & 3) * 16 + g;
        if (warp_active) {
#pragma unroll
            for (int j = 0; j < kTileT / 8; ++j) {
                const int pair = j * 8 + 2 * t;
                my_staged[pair * kGateUpOutStride + local_row0] = f32_to_bf16(acc[j][0] * outer);
                my_staged[(pair + 1) * kGateUpOutStride + local_row0] =
                    f32_to_bf16(acc[j][1] * outer);
                my_staged[pair * kGateUpOutStride + local_row0 + 8] =
                    f32_to_bf16(acc[j][2] * outer);
                my_staged[(pair + 1) * kGateUpOutStride + local_row0 + 8] =
                    f32_to_bf16(acc[j][3] * outer);
            }
        }
        __syncthreads();
        write_gate_up_swiglu(staged_gate, staged_up, out, perm + start, count, n, n0);
    } else {
        const float outer = s2_0[expert];
        __nv_bfloat16* staged = reinterpret_cast<__nv_bfloat16*>(smem);
        if (warp_active) {
#pragma unroll
            for (int j = 0; j < kTileT / 8; ++j) {
                const int pair = j * 8 + 2 * t;
                staged[pair * kDownOutStride + row0] = f32_to_bf16(acc[j][0] * outer);
                staged[(pair + 1) * kDownOutStride + row0] = f32_to_bf16(acc[j][1] * outer);
                staged[pair * kDownOutStride + row0 + 8] = f32_to_bf16(acc[j][2] * outer);
                staged[(pair + 1) * kDownOutStride + row0 + 8] = f32_to_bf16(acc[j][3] * outer);
            }
        }
        __syncthreads();
        write_down_tile(staged, out, perm + start, count, n, n0);
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Entry Points
// ---------------------------------------------------------------------------

// Buckets `pairs = rows * top_k` routed assignments by `expert_id in 0..num_experts` into
// 64-pair tile descriptors `tiles[tile_count] = (expert, start, count, 0)` and `perm[pairs]`.
// Grid: 1, Block: 1024.
extern "C" __global__ void __launch_bounds__(kGroupThreads)
    qwen4_expert_group(const int32_t* __restrict__ topk_ids, int32_t* __restrict__ perm,
                       int4* __restrict__ tiles, int32_t* __restrict__ group_counts, int pairs,
                       int num_experts) {
    __shared__ int counts[kMaxExperts];
    __shared__ int write_off[kMaxExperts];
    __shared__ int warp_sums[32];

    const int tid = threadIdx.x;
    counts[tid] = 0;
    __syncthreads();

    for (int p = tid; p < pairs; p += kGroupThreads) {
        const int e = topk_ids[p];
        if (e >= 0 && e < num_experts) {
            atomicAdd(&counts[e], 1);
        }
    }
    __syncthreads();

    const int cnt = tid < num_experts ? counts[tid] : 0;
    const int tile_cnt = (cnt + kTileT - 1) / kTileT;
    const int end_pos = block_scan_1024(cnt, warp_sums);
    const int start_pos = end_pos - cnt;
    if (tid < num_experts) {
        write_off[tid] = start_pos;
    }
    const int end_tile = block_scan_1024(tile_cnt, warp_sums);
    const int start_tile = end_tile - tile_cnt;

    if (tid == num_experts - 1) {
        group_counts[0] = end_tile;
        group_counts[1] = end_pos;
    }
    if (tid < num_experts) {
        for (int ti = 0; ti < tile_cnt; ++ti) {
            tiles[start_tile + ti] =
                make_int4(tid, start_pos + ti * kTileT, min(kTileT, cnt - ti * kTileT), 0);
        }
    }
    __syncthreads();

    for (int p = tid; p < pairs; p += kGroupThreads) {
        const int e = topk_ids[p];
        if (e >= 0 && e < num_experts) {
            const int dst = atomicAdd(&write_off[e], 1);
            perm[dst] = p;
        }
    }
}

// Grouped FP8-b128 gate+up+SwiGLU Tensor Core GEMM.
// Grid: (ceil(inter / 64), max_tiles), Block: 256, Dynamic SMEM: 49152 B (3 * 16384 B).
extern "C" __global__ void __launch_bounds__(kThreads, 2)
    qwen4_experts_gate_up_fp8_b128_grouped(
        const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ gate_w,
        const float* __restrict__ gate_s, const uint8_t* __restrict__ up_w,
        const float* __restrict__ up_s, __nv_bfloat16* __restrict__ mid,
        const int32_t* __restrict__ perm, const int4* __restrict__ tiles,
        const int32_t* __restrict__ group_counts, int inter, int hidden, int top_k) {
    experts_fp8_b128_grouped_impl<true>(x, gate_w, gate_s, up_w, up_s, mid, perm, tiles,
                                        group_counts, inter, hidden, top_k);
}

// Grouped FP8-b128 down Tensor Core GEMM -> `down_pair[pair, hidden]`.
// Grid: (ceil(hidden / 128), max_tiles), Block: 256, Dynamic SMEM: 49152 B (3 * 16384 B).
extern "C" __global__ void __launch_bounds__(kThreads, 2)
    qwen4_experts_down_fp8_b128_grouped(
        const __nv_bfloat16* __restrict__ mid, const uint8_t* __restrict__ down_w,
        const float* __restrict__ down_s, __nv_bfloat16* __restrict__ down_pair,
        const int32_t* __restrict__ perm, const int4* __restrict__ tiles,
        const int32_t* __restrict__ group_counts, int hidden, int inter, int top_k) {
    experts_fp8_b128_grouped_impl<false>(mid, down_w, down_s, nullptr, nullptr, down_pair, perm,
                                         tiles, group_counts, hidden, inter, top_k);
}

// Grouped NVFP4 gate+up+SwiGLU Tensor Core GEMM.
// Grid: (ceil(inter / 64), max_tiles), Block: 256, Dynamic SMEM: 38912 B (3 * 12288 + 2 * 1024 B).
extern "C" __global__ void __launch_bounds__(kThreads, 2)
    qwen4_experts_gate_up_nvfp4_grouped(
        const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ gate_w,
        const uint8_t* __restrict__ gate_s, const float* __restrict__ gate_s2,
        const uint8_t* __restrict__ up_w, const uint8_t* __restrict__ up_s,
        const float* __restrict__ up_s2, __nv_bfloat16* __restrict__ mid,
        const int32_t* __restrict__ perm, const int4* __restrict__ tiles,
        const int32_t* __restrict__ group_counts, int inter, int hidden, int top_k) {
    experts_nvfp4_grouped_impl<true>(x, gate_w, gate_s, gate_s2, up_w, up_s, up_s2, mid, perm,
                                     tiles, group_counts, inter, hidden, top_k);
}

// Grouped NVFP4 down Tensor Core GEMM -> `down_pair[pair, hidden]`.
// Grid: (ceil(hidden / 128), max_tiles), Block: 256, Dynamic SMEM: 38912 B (3 * 12288 + 2 * 1024 B).
extern "C" __global__ void __launch_bounds__(kThreads, 2)
    qwen4_experts_down_nvfp4_grouped(
        const __nv_bfloat16* __restrict__ mid, const uint8_t* __restrict__ down_w,
        const uint8_t* __restrict__ down_s, const float* __restrict__ down_s2,
        __nv_bfloat16* __restrict__ down_pair, const int32_t* __restrict__ perm,
        const int4* __restrict__ tiles, const int32_t* __restrict__ group_counts, int hidden,
        int inter, int top_k) {
    experts_nvfp4_grouped_impl<false>(mid, down_w, down_s, down_s2, nullptr, nullptr, nullptr,
                                      down_pair, perm, tiles, group_counts, hidden, inter, top_k);
}

// Deterministic slot-order combine of `down_pair[rows, top_k, hidden]` with `topk_weights`
// plus `+ sigmoid(shared_gate[r]) * shared_out[r, d]`.
// Grid: rows, Block: 256 (vectorized uint4 = 8 bf16/thread).
extern "C" __global__ void qwen4_experts_combine_shared(
    const __nv_bfloat16* __restrict__ down_pair, const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ shared_out, const __nv_bfloat16* __restrict__ shared_gate,
    __nv_bfloat16* __restrict__ out, int rows, int top_k, int hidden) {
    const int r = blockIdx.x;
    if (r >= rows) return;

    const float sg = sigmoidf_fast(bf16_to_f32(shared_gate[r]));
    const int vec8 = hidden >> 3;
    const uint4* sh_v4 =
        reinterpret_cast<const uint4*>(shared_out + static_cast<size_t>(r) * hidden);
    uint4* out_v4 = reinterpret_cast<uint4*>(out + static_cast<size_t>(r) * hidden);
    const size_t row_pair_base = static_cast<size_t>(r) * top_k;

    for (int i = threadIdx.x; i < vec8; i += blockDim.x) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (int slot = 0; slot < top_k; ++slot) {
            const float w = topk_weights[row_pair_base + slot];
            const uint4 dp = reinterpret_cast<const uint4*>(
                down_pair + (row_pair_base + slot) * hidden)[i];
            a0 = fmaf(bf16_lo(dp.x), w, a0);
            a1 = fmaf(bf16_hi(dp.x), w, a1);
            a2 = fmaf(bf16_lo(dp.y), w, a2);
            a3 = fmaf(bf16_hi(dp.y), w, a3);
            a4 = fmaf(bf16_lo(dp.z), w, a4);
            a5 = fmaf(bf16_hi(dp.z), w, a5);
            a6 = fmaf(bf16_lo(dp.w), w, a6);
            a7 = fmaf(bf16_hi(dp.w), w, a7);
        }
        const uint4 sh = sh_v4[i];
        uint4 res;
        res.x = pack_bf16x2_f32(fmaf(sg, bf16_lo(sh.x), a0), fmaf(sg, bf16_hi(sh.x), a1));
        res.y = pack_bf16x2_f32(fmaf(sg, bf16_lo(sh.y), a2), fmaf(sg, bf16_hi(sh.y), a3));
        res.z = pack_bf16x2_f32(fmaf(sg, bf16_lo(sh.z), a4), fmaf(sg, bf16_hi(sh.z), a5));
        res.w = pack_bf16x2_f32(fmaf(sg, bf16_lo(sh.w), a6), fmaf(sg, bf16_hi(sh.w), a7));
        out_v4[i] = res;
    }
}
