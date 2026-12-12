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
#include "pdl.cuh"
#include "ptx_common.cuh"
#include "quant_common.cuh"

namespace {

using siphon_ptx::cp_async16_ca_zfill;
using siphon_ptx::cp_async16_cg_evict_zfill;
using siphon_ptx::cp_async16_cg_zfill;
using siphon_ptx::cp_async8_ca_zfill;
using siphon_ptx::cp_async_commit;
using siphon_ptx::cp_async_wait;
using siphon_ptx::evict_first_policy;
using siphon_ptx::ldmatrix_x4;
using siphon_ptx::mma_bf16_m16n8k16;
using siphon_ptx::smem_addr;
using siphon_quant::bf16x2_mul;
using siphon_quant::e2m1x2_to_scaled_bf16x2;
using siphon_quant::e4m3_scale_field;
using siphon_quant::e4m3x2_scale_pairs;
using siphon_quant::e4m3x2_to_bf16x2;
using siphon_quant::quantize_row_nvfp4;
#if SIPHON_SM89
using siphon_quant::kSm89Fp4MaxSpread;
using siphon_quant::kSm89Fp4TableEntries;
using siphon_quant::sm89_decode_e2m1x8;
using siphon_quant::sm89_fp4_table_entry;
using siphon_quant::sm89_mma_fp8_f16_fma;
#endif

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

#if !SIPHON_SM89
// ---------------------------------------------------------------------------
// Native Blackwell Block-Scaled NVFP4 (`mxf4nvf4`, 838 TFLOPS) Grouped GEMM
// ---------------------------------------------------------------------------
//
// Each CTA computes `kTileN = 128` weight rows (`64` gate + `64` up for fused
// gate+up, or `128` down) across up to `kTileT = 64` pairs using 8 warps
// (each warp owns 16 weight rows x all 64 pairs = 32 accumulator registers).
// Each pipeline stage holds `kQRowBytes = 64` bytes (`128` E2M1 values = 2
// `m16n8k64` MMA steps) with XOR-swizzled 16B banks for bank-conflict-free
// `ldmatrix.x4`. 3 stages + 2 scale slots = 43,008 B dynamic SMEM -> 2 CTAs/SM.
constexpr int kQRowBytes = 64;
constexpr int kQRows = kTileN + kTileT;  // 192
constexpr int kQStages = 3;
constexpr int kQSlots = 2;
constexpr int kQSlotRow = 16;  // 16 E4M3 scales = 4 m16n8k64 steps (256 K)
constexpr int kQStageBytes = kQRows * kQRowBytes;  // 12,288 B
constexpr int kQSlotBytes = kQRows * kQSlotRow;    // 3,072 B
constexpr int kQSharedBytes = kQStages * kQStageBytes + kQSlots * kQSlotBytes;  // 43,008 B

static_assert(kTileT * kGateUpOutStride * 2 * 2 <= kQSharedBytes, "gate_up epilogue fits");
static_assert(kTileT * kDownOutStride * 2 <= kQSharedBytes, "down epilogue fits");

__device__ __forceinline__ int q_offset(int row, int u) {
    return row * kQRowBytes + ((u ^ ((row >> 1) & 3)) << 4);
}

template <int kThreadB>
__device__ __forceinline__ void mma_fp4(float (&c)[4], const uint32_t (&a)[4], uint32_t b0,
                                        uint32_t b1, uint32_t scale_a, uint32_t scale_b) {
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1."
        "e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, "
        "{%13}, {%14,%15};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(scale_a),
          "h"(uint16_t(0)), "h"(uint16_t(0)), "r"(scale_b), "h"(uint16_t(0)),
          "h"(uint16_t(kThreadB)));
}

template <bool kGateUp>
__device__ void experts_nvfp4_tc_impl(
    const uint8_t* xq, const uint8_t* xq_s, const float* xq_outer,
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ s0,
    const float* __restrict__ s2_0, const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ s1, const float* __restrict__ s2_1,
    __nv_bfloat16* __restrict__ out, const int32_t* __restrict__ perm,
    const int4* __restrict__ tiles, const int32_t* __restrict__ group_counts, int n, int k,
    int top_k) {
    const int tile_count = group_counts[0];
    if (static_cast<int>(blockIdx.y) >= tile_count) {
        pdl_wait();
        pdl_trigger();
        return;
    }

    const int4 tile = tiles[blockIdx.y];
    const int expert = tile.x;
    const int start = tile.y;
    const int count = tile.z;
    const int n0 = static_cast<int>(blockIdx.x) * (kGateUp ? kGateUpOutN : kTileN);

    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* const slots = smem + kQStages * kQStageBytes;
    __shared__ float pair_outer[kTileT];
    const uint32_t smem0 = smem_addr(smem);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int copy_row = tid >> 2;  // 0..63
    const int copy_unit = tid & 3;  // 0..3
    const uint32_t w_dst0 = static_cast<uint32_t>(q_offset(copy_row, copy_unit));
    const uint32_t x_dst0 = static_cast<uint32_t>(q_offset(kTileN + copy_row, copy_unit));

    const size_t row_bytes = static_cast<size_t>(k >> 1);
    const size_t scale_row_bytes = static_cast<size_t>(k >> 4);
    const bool scale_vec16 = (scale_row_bytes & 15) == 0;
    const int stages = static_cast<int>(row_bytes) / kQRowBytes;

    // Weight cp.async source pointers: 512 uint4 units / 256 threads = 2 units/thread.
    const uint8_t* weight_src[2];
    uint32_t weight_valid_mask = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int row_in_cta = copy_row + 64 * i;
        if constexpr (kGateUp) {
            const bool is_up = row_in_cta >= kGateUpOutN;
            const int r = is_up ? (row_in_cta - kGateUpOutN) : row_in_cta;
            const bool valid = (n0 + r) < n;
            weight_valid_mask |= static_cast<uint32_t>(valid) << i;
            const uint8_t* w_base = is_up ? w1 : w0;
            weight_src[i] = valid ? (w_base + (static_cast<size_t>(expert) * n + n0 + r) * row_bytes +
                                     copy_unit * 16)
                                  : w_base;
        } else {
            const bool valid = (n0 + row_in_cta) < n;
            weight_valid_mask |= static_cast<uint32_t>(valid) << i;
            weight_src[i] =
                valid ? (w0 + (static_cast<size_t>(expert) * n + n0 + row_in_cta) * row_bytes +
                         copy_unit * 16)
                      : w0;
        }
    }

    const int fragments = (count + 7) >> 3;
    const int active_pairs = fragments * 8;

    // Weight scale cp.async source pointer (tid 0..127 -> weights, strictly read-only before wait).
    bool w_scale_load = false;
    const uint8_t* w_scale_src = s0;
    if (tid < kTileN) {
        if constexpr (kGateUp) {
            const bool is_up = tid >= kGateUpOutN;
            const int r = is_up ? (tid - kGateUpOutN) : tid;
            w_scale_load = (n0 + r) < n;
            const uint8_t* s_base = is_up ? s1 : s0;
            w_scale_src = w_scale_load
                              ? (s_base + (static_cast<size_t>(expert) * n + n0 + r) * scale_row_bytes)
                              : s_base;
        } else {
            w_scale_load = (n0 + tid) < n;
            w_scale_src = w_scale_load
                              ? (s0 + (static_cast<size_t>(expert) * n + n0 + tid) * scale_row_bytes)
                              : s0;
        }
    }

    auto load_weight_stage = [&](int index, int stage) {
        const uint32_t base = smem0 + stage * kQStageBytes;
        const int off = index * kQRowBytes;
        if (w_scale_load) {
            uint8_t* slot_row =
                slots + ((index >> 1) % kQSlots) * kQSlotBytes + tid * kQSlotRow;
            if (scale_vec16) {
                if ((index & 1) == 0) {
                    cp_async16_ca_zfill(slot_row, w_scale_src + (index >> 1) * 16, 16);
                }
            } else {
                cp_async8_ca_zfill(slot_row + (index & 1) * 8, w_scale_src + index * 8, 8);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int bytes = ((weight_valid_mask >> i) & 1u) ? 16 : 0;
            cp_async16_cg_zfill(base + w_dst0 + i * 4096, weight_src[i] + off, bytes);
        }
    };

    const bool warp_active = kGateUp ? (n0 + (warp & 3) * 16 < n) : (n0 + warp * 16 < n);
    const bool first_tile = (blockIdx.y == 0) || (tiles[blockIdx.y - 1].x != expert);
    if (first_tile && warp_active && lane == 0) {
        const uint8_t* w_base = (kGateUp && warp >= 4) ? w1 : w0;
        const uint8_t* s_base = (kGateUp && warp >= 4) ? s1 : s0;
        const int w_r0 = n0 + (kGateUp ? (warp & 3) : warp) * 16;
        const uint32_t rows_w = static_cast<uint32_t>(min(16, n - w_r0));
        prefetch_l2_bulk(w_base + (static_cast<size_t>(expert) * n + w_r0) * row_bytes,
                         rows_w * static_cast<uint32_t>(row_bytes));
        prefetch_l2_bulk(s_base + (static_cast<size_t>(expert) * n + w_r0) * scale_row_bytes,
                         rows_w * static_cast<uint32_t>(scale_row_bytes));
    }

    // Pre-pdl_wait(): stream stage 0 + stage 1 weights & weight scales into SMEM while
    // `quantize_rows_nvfp4` is still finishing (50% of all down weights on K=512!).
#pragma unroll
    for (int s = 0; s < kQStages - 1; ++s) {
        if (s < stages) load_weight_stage(s, s);
    }
    cp_async_commit();

    float acc[kTileT / 8][4];
#pragma unroll
    for (int j = 0; j < kTileT / 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
    }

    pdl_wait();
    pdl_trigger();

    auto input_of = [&](int pair) {
        const int entry = perm[start + (pair < count ? pair : 0)];
        return kGateUp ? (entry / top_k) : entry;
    };

    const uint8_t* input_src =
        xq + static_cast<size_t>(input_of(copy_row)) * row_bytes + copy_unit * 16;
    const bool input_load = copy_row < active_pairs;
    const int input_bytes = (copy_row < count) ? 16 : 0;

    bool x_scale_load = false;
    const uint8_t* x_scale_src = xq_s;
    if (tid >= kTileN && tid < kQRows) {
        const int pair = tid - kTileN;
        x_scale_load = pair < active_pairs;
        x_scale_src = xq_s + static_cast<size_t>(input_of(pair)) * scale_row_bytes;
    }
    if (tid < kTileT) {
        pair_outer[tid] = xq_outer[input_of(tid)];
    }

    auto load_input_stage = [&](int index, int stage) {
        const uint32_t base = smem0 + stage * kQStageBytes;
        const int off = index * kQRowBytes;
        if (x_scale_load) {
            uint8_t* slot_row =
                slots + ((index >> 1) % kQSlots) * kQSlotBytes + tid * kQSlotRow;
            if (scale_vec16) {
                if ((index & 1) == 0) {
                    cp_async16_ca_zfill(slot_row, x_scale_src + (index >> 1) * 16, 16);
                }
            } else {
                cp_async8_ca_zfill(slot_row + (index & 1) * 8, x_scale_src + index * 8, 8);
            }
        }
        if (input_load) {
            cp_async16_cg_zfill(base + x_dst0, input_src + off, input_bytes);
        }
    };

    auto load_stage = [&](int index, int stage) {
        load_weight_stage(index, stage);
        load_input_stage(index, stage);
    };

#pragma unroll
    for (int s = 0; s < kQStages - 1; ++s) {
        if (s < stages) load_input_stage(s, s);
        cp_async_commit();
    }

    const int a_row = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int b_pair = kTileN + (lane & 7) + 8 * (lane >> 4);
    const int scale_row = warp * 16 + g + 8 * (t & 1);

    auto compute_stage = [&]<int kFragments, int kSub0, int kSub1>(int index, int stage) {
        const uint32_t base = smem0 + stage * kQStageBytes;
        const uint8_t* slot = slots + ((index >> 1) % kQSlots) * kQSlotBytes;
        uint32_t sb[8];
        {
            uint32_t r[4];
            ldmatrix_x4(r, smem_addr(slot) + (kTileN + lane) * kQSlotRow);
            sb[0] = r[0];
            sb[1] = r[1];
            sb[2] = r[2];
            sb[3] = r[3];
            if constexpr (kFragments > 4) {
                ldmatrix_x4(r, smem_addr(slot) + (kTileN + 32 + lane) * kQSlotRow);
                sb[4] = r[0];
                sb[5] = r[1];
                sb[6] = r[2];
                sb[7] = r[3];
            }
        }
        auto run_sub = [&]<int kSub>(int sub) {
            uint32_t a[4];
            ldmatrix_x4(a, base + q_offset(a_row, 2 * sub + (lane >> 4)));
            const uint32_t sa =
                *reinterpret_cast<const uint32_t*>(slot + scale_row * kQSlotRow + 4 * kSub);
            constexpr int kQCount = (kFragments + 1) / 2;
            uint32_t b[2][4];
            ldmatrix_x4(b[0], base + q_offset(b_pair, 2 * sub + ((lane >> 3) & 1)));
#pragma unroll
            for (int q = 0; q < kQCount; ++q) {
                const int cur = q & 1;
                if (q + 1 < kQCount) {
                    ldmatrix_x4(b[cur ^ 1],
                                base + q_offset(b_pair + 16 * (q + 1),
                                                2 * sub + ((lane >> 3) & 1)));
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * q + h;
                    if (j < kFragments) {
                        mma_fp4<kSub>(acc[j], a, b[cur][2 * h], b[cur][2 * h + 1], sa, sb[j]);
                    }
                }
            }
        };
        run_sub.template operator()<kSub0>(0);
        run_sub.template operator()<kSub1>(1);
    };

    auto main_loop = [&]<int kFragments>() {
        int st = 0;
        for (int index0 = 0; index0 < stages; index0 += 2) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int index = index0 + u;
                if (index < stages) {
                    const int cur_st = st;
                    const int next_st = (cur_st == 0) ? 2 : (cur_st - 1);
                    if (++st == 3) st = 0;
                    cp_async_wait<kQStages - 2>();
                    __syncthreads();
                    const int next = index + kQStages - 1;
                    if (next < stages) {
                        load_stage(next, next_st);
                    }
                    cp_async_commit();
                    if (warp_active) {
                        if (u == 0) {
                            compute_stage.template operator()<kFragments, 0, 1>(index, cur_st);
                        } else {
                            compute_stage.template operator()<kFragments, 2, 3>(index, cur_st);
                        }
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
        const float w_scale = (warp >= 4) ? s2_1[expert] : s2_0[expert];
        __nv_bfloat16* staged_gate = reinterpret_cast<__nv_bfloat16*>(smem);
        __nv_bfloat16* staged_up = staged_gate + kTileT * kGateUpOutStride;
        __nv_bfloat16* my_staged = (warp >= 4) ? staged_up : staged_gate;
        const int local_row0 = (warp & 3) * 16 + g;
        if (warp_active) {
#pragma unroll
            for (int j = 0; j < kTileT / 8; ++j) {
                if (j < fragments) {
                    const int pair = j * 8 + 2 * t;
                    const float s0_p = __fmul_rn(pair_outer[pair], w_scale);
                    const float s1_p = __fmul_rn(pair_outer[pair + 1], w_scale);
                    my_staged[pair * kGateUpOutStride + local_row0] = f32_to_bf16(acc[j][0] * s0_p);
                    my_staged[(pair + 1) * kGateUpOutStride + local_row0] =
                        f32_to_bf16(acc[j][1] * s1_p);
                    my_staged[pair * kGateUpOutStride + local_row0 + 8] =
                        f32_to_bf16(acc[j][2] * s0_p);
                    my_staged[(pair + 1) * kGateUpOutStride + local_row0 + 8] =
                        f32_to_bf16(acc[j][3] * s1_p);
                }
            }
        }
        __syncthreads();
        write_gate_up_swiglu(staged_gate, staged_up, out, perm + start, count, n, n0);
    } else {
        const float w_scale = s2_0[expert];
        __nv_bfloat16* staged = reinterpret_cast<__nv_bfloat16*>(smem);
        const int row0 = warp * 16 + g;
        if (warp_active) {
#pragma unroll
            for (int j = 0; j < kTileT / 8; ++j) {
                if (j < fragments) {
                    const int pair = j * 8 + 2 * t;
                    const float s0_p = __fmul_rn(pair_outer[pair], w_scale);
                    const float s1_p = __fmul_rn(pair_outer[pair + 1], w_scale);
                    staged[pair * kDownOutStride + row0] = f32_to_bf16(acc[j][0] * s0_p);
                    staged[(pair + 1) * kDownOutStride + row0] = f32_to_bf16(acc[j][1] * s1_p);
                    staged[pair * kDownOutStride + row0 + 8] = f32_to_bf16(acc[j][2] * s0_p);
                    staged[(pair + 1) * kDownOutStride + row0 + 8] = f32_to_bf16(acc[j][3] * s1_p);
                }
            }
        }
        __syncthreads();
        write_down_tile(staged, out, perm + start, count, n, n0);
    }
}
#else
// ---------------------------------------------------------------------------
// Ada `sm_89` 660 TFLOP/s FP8-E4M3 (`f16`-acc) Grouped NVFP4 GEMM
// ---------------------------------------------------------------------------
//
// Each CTA computes `kTileN = 128` weight rows (`64` gate + `64` up for fused
// gate+up, or `128` down) across up to `kTileT = 64` pairs using 8 warps.
// Activations are per-row E4M3 quantized in paired word order with `kMaxFp8 = 44.f`
// so `32 * 45 * 44 = 63,360 < 65,504` is overflow-proof in `f16`-acc FP8 MMA
// (`mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16`). E2M1 weights are decoded
// on the fly through a 176-entry 8-byte SMEM LUT (`1,408 B`).
// Dynamic SMEM: `3 * 8,192 + 2 * 2,048 + 1,408 = 30,080 B` (+ 256 B static) -> 2 CTAs/SM.
constexpr int kQ8WeightRow = 32;
constexpr int kQ8InputRow = 64;
constexpr int kQ8Weights = kTileN * kQ8WeightRow;                   // 4,096 B
constexpr int kQ8StageBytes = kQ8Weights + kTileT * kQ8InputRow;    // 8,192 B
constexpr int kQ8Stages = 3;
constexpr int kQ8Slots = 2;
constexpr int kQ8SlotRow = 16;                                      // 16 E4M3 scales = 256 K
constexpr int kQ8SlotBytes = kTileN * kQ8SlotRow;                   // 2,048 B
constexpr int kQ8TableOff = kQ8Stages * kQ8StageBytes + kQ8Slots * kQ8SlotBytes;  // 28,672 B
constexpr int kQ8SharedBytes = kQ8TableOff + kSm89Fp4TableEntries * 8;            // 30,080 B

static_assert(kTileT * kGateUpOutStride * 2 * 2 <= kQ8TableOff, "sm89 gate_up epilogue fits");
static_assert(kTileT * kDownOutStride * 2 <= kQ8TableOff, "sm89 down epilogue fits");

__device__ __forceinline__ int q8_weight_offset(int row, int u) {
    return row * kQ8WeightRow + ((u ^ ((row >> 2) & 1)) << 4);
}

__device__ __forceinline__ int q8_input_offset(int pair, int u) {
    return kQ8Weights + pair * kQ8InputRow + ((u ^ ((pair >> 1) & 3)) << 4);
}

__device__ __forceinline__ uint32_t pack4_bf16_to_e4m3_sm89(uint32_t p0, uint32_t p1, float inv) {
    const float2 f0 = make_float2(bf16_lo(p0) * inv, bf16_hi(p0) * inv);
    const float2 f1 = make_float2(bf16_lo(p1) * inv, bf16_hi(p1) * inv);
    const uint32_t lo2 = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3));
    const uint32_t hi2 = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3));
    return lo2 | (hi2 << 16);
}

__device__ void quantize_row_fp8_paired_sm89(const __nv_bfloat16* __restrict__ row, int k,
                                             uint8_t* __restrict__ values,
                                             float* __restrict__ outer) {
    const int lane = threadIdx.x & 31;
    const int blocks = k >> 5;
    constexpr float kMaxFp8 = 44.f;
    if (blocks <= 96) {
        uint4 buf[3][4];
        float amax = 0.f;
#pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int b = lane + 32 * it;
            if (b < blocks) {
                const uint4* src = reinterpret_cast<const uint4*>(row + b * 32);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint4 v = src[q];
                    buf[it][q] = v;
                    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        amax = fmaxf(amax, fabsf(bf16_lo(w[j])));
                        amax = fmaxf(amax, fabsf(bf16_hi(w[j])));
                    }
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float scale = amax > 0.f ? __fmul_rn(amax, 1.f / kMaxFp8) : 0.f;
        const float inv = amax > 0.f ? __fdiv_rn(kMaxFp8, amax) : 0.f;
        if (lane == 0) *outer = scale;
#pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int b = lane + 32 * it;
            if (b < blocks) {
                uint32_t words[8];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint4 v = buf[it][q];
                    words[2 * q] = pack4_bf16_to_e4m3_sm89(v.x, v.y, inv);
                    words[2 * q + 1] = pack4_bf16_to_e4m3_sm89(v.z, v.w, inv);
                }
                uint4* dst = reinterpret_cast<uint4*>(values + b * 32);
                dst[0] = make_uint4(words[0], words[2], words[4], words[6]);
                dst[1] = make_uint4(words[1], words[3], words[5], words[7]);
            }
        }
        return;
    }

    float amax = 0.f;
    for (int b = lane; b < blocks; b += 32) {
        const uint4* src = reinterpret_cast<const uint4*>(row + b * 32);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint4 v = src[q];
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                amax = fmaxf(amax, fabsf(bf16_lo(w[j])));
                amax = fmaxf(amax, fabsf(bf16_hi(w[j])));
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float scale = amax > 0.f ? __fmul_rn(amax, 1.f / kMaxFp8) : 0.f;
    const float inv = amax > 0.f ? __fdiv_rn(kMaxFp8, amax) : 0.f;
    if (lane == 0) *outer = scale;
    for (int b = lane; b < blocks; b += 32) {
        const uint4* src = reinterpret_cast<const uint4*>(row + b * 32);
        uint32_t words[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint4 v = src[q];
            words[2 * q] = pack4_bf16_to_e4m3_sm89(v.x, v.y, inv);
            words[2 * q + 1] = pack4_bf16_to_e4m3_sm89(v.z, v.w, inv);
        }
        uint4* dst = reinterpret_cast<uint4*>(values + b * 32);
        dst[0] = make_uint4(words[0], words[2], words[4], words[6]);
        dst[1] = make_uint4(words[1], words[3], words[5], words[7]);
    }
}

template <bool kGateUp>
__device__ void experts_nvfp4_sm89_tc_impl(
    const uint8_t* __restrict__ xq, const float* __restrict__ xq_outer,
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ s0,
    const float* __restrict__ s2_0, const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ s1, const float* __restrict__ s2_1,
    __nv_bfloat16* __restrict__ out, const int32_t* __restrict__ perm,
    const int4* __restrict__ tiles, const int32_t* __restrict__ group_counts, int n, int k,
    int top_k) {
    const int tile_count = group_counts[0];
    if (static_cast<int>(blockIdx.y) >= tile_count) return;

    const int4 tile = tiles[blockIdx.y];
    const int expert = tile.x;
    const int start = tile.y;
    const int count = tile.z;
    const int n0 = static_cast<int>(blockIdx.x) * (kGateUp ? kGateUpOutN : kTileN);

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const slots = smem + kQ8Stages * kQ8StageBytes;
    const uint2* const table = reinterpret_cast<const uint2*>(smem + kQ8TableOff);
    __shared__ float pair_outer[kTileT];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t policy = evict_first_policy();

    if (tid < kSm89Fp4TableEntries) {
        sm89_fp4_table_entry(smem + kQ8TableOff + tid * 8, tid);
    }

    auto input_of = [&](int pair) -> int {
        const int entry = perm[start + (pair < count ? pair : 0)];
        return kGateUp ? (entry / top_k) : entry;
    };
    if (tid < kTileT) {
        pair_outer[tid] = xq_outer[input_of(tid)];
    }

    const size_t w_row_bytes = static_cast<size_t>(k >> 1);
    const size_t s_row_bytes = static_cast<size_t>(k >> 4);
    const int w_row = tid >> 1;  // 0..127
    const int w_u = tid & 1;     // 0..1
    const uint8_t* weight_src;
    bool weight_valid;
    if constexpr (kGateUp) {
        const bool is_up = w_row >= kGateUpOutN;
        const int r = is_up ? (w_row - kGateUpOutN) : w_row;
        weight_valid = (n0 + r) < n;
        const uint8_t* w_base = is_up ? w1 : w0;
        weight_src = weight_valid
                         ? (w_base + (static_cast<size_t>(expert) * n + n0 + r) * w_row_bytes +
                            w_u * 16)
                         : w_base;
    } else {
        weight_valid = (n0 + w_row) < n;
        weight_src =
            weight_valid
                ? (w0 + (static_cast<size_t>(expert) * n + n0 + w_row) * w_row_bytes + w_u * 16)
                : w0;
    }
    const int weight_dst = q8_weight_offset(w_row, w_u);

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

    const int fragments = (count + 7) >> 3;
    const int active_frags = (fragments + 1) & ~1;
    const int active_pairs = min(active_frags * 8, kTileT);
    const int in_pair = tid >> 2;  // 0..63
    const int in_u = tid & 3;      // 0..3
    const bool in_load = in_pair < active_pairs;
    const bool in_valid = in_pair < count;
    const uint8_t* input_src = xq + static_cast<size_t>(input_of(in_pair)) * k + in_u * 16;
    const int input_dst = q8_input_offset(in_pair, in_u);

    const bool first_tile = (blockIdx.y == 0) || (tiles[blockIdx.y - 1].x != expert);
    const bool last_tile =
        (static_cast<int>(blockIdx.y) + 1 >= tile_count) || (tiles[blockIdx.y + 1].x != expert);
    const bool promote_l2 = first_tile && (w_u == 0) && weight_valid;
    const bool single_tile = first_tile && last_tile;

    const int stages = k / kTileK;
    auto load_stage = [&](int index, int stage) {
        uint8_t* base = smem + stage * kQ8StageBytes;
        if ((index & 1) == 0 && scale_load) {
            const int slot = (index >> 2) % kQ8Slots;
            const int half = (index >> 1) & 1;
            const int src_off = (index >> 1) * 8;
            const int rem = min(8, static_cast<int>(s_row_bytes) - src_off);
            cp_async_scale<8>(slots + slot * kQ8SlotBytes + tid * kQ8SlotRow + 8 * half,
                              scale_src + src_off, max(rem, 0));
        }
        if (promote_l2 && (index & 3) == 0) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(weight_src + index * kQ8WeightRow)
                         : "memory");
        }
        const int w_bytes = weight_valid ? 16 : 0;
        if (single_tile && (index & 3) == 3) {
            cp_async16_cg_evict_zfill(smem_addr(base + weight_dst),
                                      weight_src + index * kQ8WeightRow, w_bytes, policy);
        } else {
            cp_async16_cg_zfill(smem_addr(base + weight_dst), weight_src + index * kQ8WeightRow,
                                w_bytes);
        }
        if (in_load) {
            cp_async16_x(base + input_dst, input_src + index * kQ8InputRow, in_valid ? 16 : 0);
        }
    };

    const bool warp_active = kGateUp ? (n0 + (warp & 3) * 16 < n) : (n0 + warp * 16 < n);
    float acc[kTileT / 8][4];
#pragma unroll
    for (int j = 0; j < kTileT / 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
    }

#pragma unroll
    for (int s = 0; s < kQ8Stages - 1; ++s) {
        if (s < stages) load_stage(s, s);
        cp_async_commit();
    }

    const uint32_t smem0 = smem_addr(smem);
    const int col0 = warp * 16;
    const int a_row = col0 + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int b_pair = (lane & 7) + 8 * (lane >> 4);
    const int group_shift = (t < 2) ? 0 : 8;
    const int b_u_half = (lane >> 3) & 1;

    auto compute_stage = [&]<int kFragments>(int index, int stage) {
        const uint32_t base = smem0 + stage * kQ8StageBytes;
        const uint8_t* slot = slots + ((index >> 2) % kQ8Slots) * kQ8SlotBytes;
        uint32_t r[4];
        ldmatrix_x4(r, base + q8_weight_offset(a_row, lane >> 4));
        const uint32_t scale_words[2] = {
            *reinterpret_cast<const uint32_t*>(slot + (col0 + g) * kQ8SlotRow + (index & 3) * 4),
            *reinterpret_cast<const uint32_t*>(slot + (col0 + g + 8) * kQ8SlotRow +
                                               (index & 3) * 4),
        };
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t a_rn[4];
            float row_scale[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t pair = scale_words[h] >> (16 * s);
                const uint32_t field =
                    max(e4m3_scale_field(pair & 0xffu), e4m3_scale_field((pair >> 8) & 0xffu));
                const uint32_t sc = (pair >> group_shift) & 0x7fu;
                const uint32_t m_sig = (sc & 7u) | (sc >= 8u ? 8u : 0u);
                const uint32_t gap =
                    min(field - e4m3_scale_field(sc), static_cast<uint32_t>(kSm89Fp4MaxSpread));
                uint32_t rn[2];
                sm89_decode_e2m1x8(r[2 * s + h], table[m_sig * (kSm89Fp4MaxSpread + 1) + gap], rn);
                a_rn[h] = rn[0];
                a_rn[2 + h] = rn[1];
                row_scale[h] = __uint_as_float((field + 127u - 9u) << 23);
            }
            constexpr int kQCount = kFragments / 2;
            uint32_t b[2][4];
            ldmatrix_x4(b[0], base + q8_input_offset(b_pair, 2 * s + b_u_half));
#pragma unroll
            for (int q = 0; q < kQCount; ++q) {
                const int cur = q & 1;
                if (q + 1 < kQCount) {
                    ldmatrix_x4(b[cur ^ 1],
                                base + q8_input_offset(b_pair + 16 * (q + 1), 2 * s + b_u_half));
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    sm89_mma_fp8_f16_fma(acc[2 * q + h], a_rn, b[cur][2 * h], b[cur][2 * h + 1],
                                         row_scale[0], row_scale[1]);
                }
            }
        }
    };

    auto main_loop = [&]<int kFragments>() {
        for (int index0 = 0; index0 < stages; index0 += kQ8Stages) {
#pragma unroll
            for (int stage = 0; stage < kQ8Stages; ++stage) {
                const int index = index0 + stage;
                if (index < stages) {
                    cp_async_wait<kQ8Stages - 2>();
                    __syncthreads();
                    const int next = index + kQ8Stages - 1;
                    if (next < stages) {
                        load_stage(next, (stage + kQ8Stages - 1) % kQ8Stages);
                    }
                    cp_async_commit();
                    if (warp_active) {
                        compute_stage.template operator()<kFragments>(index, stage);
                    }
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

    if constexpr (kGateUp) {
        const float w_scale = (warp >= 4) ? s2_1[expert] : s2_0[expert];
        __nv_bfloat16* staged_gate = reinterpret_cast<__nv_bfloat16*>(smem);
        __nv_bfloat16* staged_up = staged_gate + kTileT * kGateUpOutStride;
        __nv_bfloat16* my_staged = (warp >= 4) ? staged_up : staged_gate;
        const int local_row0 = (warp & 3) * 16 + g;
        if (warp_active) {
#pragma unroll
            for (int j = 0; j < kTileT / 8; ++j) {
                if (j < fragments) {
                    const int pair = j * 8 + 2 * t;
                    const float s0_p = __fmul_rn(pair_outer[pair], w_scale);
                    const float s1_p = __fmul_rn(pair_outer[pair + 1], w_scale);
                    my_staged[pair * kGateUpOutStride + local_row0] = f32_to_bf16(acc[j][0] * s0_p);
                    my_staged[(pair + 1) * kGateUpOutStride + local_row0] =
                        f32_to_bf16(acc[j][1] * s1_p);
                    my_staged[pair * kGateUpOutStride + local_row0 + 8] =
                        f32_to_bf16(acc[j][2] * s0_p);
                    my_staged[(pair + 1) * kGateUpOutStride + local_row0 + 8] =
                        f32_to_bf16(acc[j][3] * s1_p);
                }
            }
        }
        __syncthreads();
        write_gate_up_swiglu(staged_gate, staged_up, out, perm + start, count, n, n0);
    } else {
        const float w_scale = s2_0[expert];
        __nv_bfloat16* staged = reinterpret_cast<__nv_bfloat16*>(smem);
        const int row0 = warp * 16 + g;
        if (warp_active) {
#pragma unroll
            for (int j = 0; j < kTileT / 8; ++j) {
                if (j < fragments) {
                    const int pair = j * 8 + 2 * t;
                    const float s0_p = __fmul_rn(pair_outer[pair], w_scale);
                    const float s1_p = __fmul_rn(pair_outer[pair + 1], w_scale);
                    staged[pair * kDownOutStride + row0] = f32_to_bf16(acc[j][0] * s0_p);
                    staged[(pair + 1) * kDownOutStride + row0] = f32_to_bf16(acc[j][1] * s1_p);
                    staged[pair * kDownOutStride + row0 + 8] = f32_to_bf16(acc[j][2] * s0_p);
                    staged[(pair + 1) * kDownOutStride + row0 + 8] = f32_to_bf16(acc[j][3] * s1_p);
                }
            }
        }
        __syncthreads();
        write_down_tile(staged, out, perm + start, count, n, n0);
    }
}
#endif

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

// Row quantization for prefill NVFP4 TC expert activations (`[rows, k]`):
// - Blackwell (`sm_120a`): Four-Over-Six MAE NVFP4 (`values[rows, k/2]`, `scales[rows, k/16]`).
// - Ada (`sm_89`): paired-order per-row E4M3 (`kMaxFp8 = 44.f`, `values[rows, k]`, `outer[rows]`).
// One warp per row, 8 rows per block of 256 threads. `k` must be a multiple of 32.
extern "C" __global__ void __launch_bounds__(kThreads)
    qwen4_quantize_rows_nvfp4(const __nv_bfloat16* __restrict__ x, int rows, int k,
                              uint8_t* __restrict__ values, uint8_t* __restrict__ scales,
                              float* __restrict__ outer) {
    pdl_trigger();
    const int row = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (row < rows) {
#if SIPHON_SM89
        (void)scales;
        quantize_row_fp8_paired_sm89(x + static_cast<size_t>(row) * k, k,
                                     values + static_cast<size_t>(row) * k, outer + row);
#else
        quantize_row_nvfp4<false>(x + static_cast<size_t>(row) * k, k,
                                  values + static_cast<size_t>(row) * (k >> 1),
                                  scales + static_cast<size_t>(row) * (k >> 4), outer + row);
#endif
    }
}

// Grouped NVFP4 gate+up+SwiGLU Tensor Core GEMM:
// - Blackwell (`sm_120a`): native `mxf4nvf4` (43,008 B dynamic SMEM).
// - Ada (`sm_89`): 660 TFLOP/s FP8-E4M3 `f16`-acc MMA + SMEM LUT decode (30,080 B dynamic SMEM).
// Grid: (ceil(inter / 64), max_tiles), Block: 256.
extern "C" __global__ void __launch_bounds__(kThreads, 2)
    qwen4_experts_gate_up_nvfp4_tc(
        const uint8_t* xq, const uint8_t* xq_s,
        const float* xq_outer, const uint8_t* __restrict__ gate_w,
        const uint8_t* __restrict__ gate_s, const float* __restrict__ gate_s2,
        const uint8_t* __restrict__ up_w, const uint8_t* __restrict__ up_s,
        const float* __restrict__ up_s2, __nv_bfloat16* __restrict__ mid,
        const int32_t* __restrict__ perm, const int4* __restrict__ tiles,
        const int32_t* __restrict__ group_counts, int inter, int hidden, int top_k) {
#if !SIPHON_SM89
    experts_nvfp4_tc_impl<true>(xq, xq_s, xq_outer, gate_w, gate_s, gate_s2, up_w, up_s, up_s2, mid,
                                perm, tiles, group_counts, inter, hidden, top_k);
#else
    (void)xq_s;
    experts_nvfp4_sm89_tc_impl<true>(xq, xq_outer, gate_w, gate_s, gate_s2, up_w, up_s, up_s2, mid,
                                     perm, tiles, group_counts, inter, hidden, top_k);
#endif
}

// Grouped NVFP4 down Tensor Core GEMM -> `down_pair[pair, hidden]`.
// Grid: (ceil(hidden / 128), max_tiles), Block: 256.
extern "C" __global__ void __launch_bounds__(kThreads, 2)
    qwen4_experts_down_nvfp4_tc(
        const uint8_t* mid_q, const uint8_t* mid_s,
        const float* mid_outer, const uint8_t* __restrict__ down_w,
        const uint8_t* __restrict__ down_s, const float* __restrict__ down_s2,
        __nv_bfloat16* __restrict__ down_pair, const int32_t* __restrict__ perm,
        const int4* __restrict__ tiles, const int32_t* __restrict__ group_counts, int hidden,
        int inter, int top_k) {
#if !SIPHON_SM89
    experts_nvfp4_tc_impl<false>(mid_q, mid_s, mid_outer, down_w, down_s, down_s2, nullptr, nullptr,
                                 nullptr, down_pair, perm, tiles, group_counts, hidden, inter,
                                 top_k);
#else
    (void)mid_s;
    experts_nvfp4_sm89_tc_impl<false>(mid_q, mid_outer, down_w, down_s, down_s2, nullptr, nullptr,
                                      nullptr, down_pair, perm, tiles, group_counts, hidden, inter,
                                      top_k);
#endif
}

// Deterministic slot-order combine of `down_pair[rows, top_k, hidden]` with `topk_weights`
// plus `+ sigmoid(shared_gate[r]) * shared_out[r, d]`.
// Grid: rows, Block: 256 (vectorized uint4 = 8 bf16/thread).
extern "C" __global__ void qwen4_experts_combine_shared(
    const __nv_bfloat16* down_pair, const float* topk_weights,
    const __nv_bfloat16* shared_out, const __nv_bfloat16* shared_gate,
    __nv_bfloat16* __restrict__ out, int rows, int top_k, int hidden) {
    pdl_wait();
    pdl_trigger();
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
