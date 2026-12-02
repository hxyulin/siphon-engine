// RMS normalization and L2 clipping, bit-exact with MLX 0.32.4 on Apple GPUs.
//
// Float sums depend on the order of additions, so each kernel copies the
// order of the MLX Metal kernel it replaces:
//
// - `mx.fast.rms_norm` (kernels/rms_norm.metal, `rms_single_row`): each thread
//   owns 4 consecutive elements and accumulates their squares with FMA. Each
//   simdgroup reduces with `simd_sum`, which on Apple GPUs is a butterfly over
//   lane offsets 1, 2, 4, 8, 16. The per-simdgroup sums are then reduced by
//   another `simd_sum` with zeros in the unused lanes. `metal::precise::rsqrt`
//   is correctly rounded, which `rsqrtf` and `1 / sqrtf` are not.
// - The L2 clip's `sum(axis=-1)` (kernels/reduction/reduce_row.h): for rows of
//   128 each lane adds its 4 rounded squares in order starting from zero, then
//   `simd_sum`. Rows of 16 are summed sequentially by one thread. The squares
//   are separate rounded products, not FMAs.
//
// nvcc contracts `a * b + c` into an FMA by default, so the L2 clip uses
// `__fmul_rn` and `__fadd_rn`, which it never contracts.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

#include "packed.cuh"
#include "pdl.cuh"
#include "quant_epilogue.cuh"

namespace {

constexpr int kHidden = 2304;
constexpr int kHeadDim = 128;
// MLX's RMS_N_READS and REDUCE_N_READS.
constexpr int kVec = 4;
constexpr int kRowThreads = kHidden / kVec;
constexpr int kRowWarps = kRowThreads / 32;
static_assert(kRowThreads % 32 == 0, "row must split into whole warps");
static_assert(kHeadDim == 32 * kVec, "one warp covers one head");

// Matches Metal's `simd_sum`. Every lane ends with the same value because each
// pair adds the same two operands.
__device__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ float fma_sum_squares(const float (&v)[kVec]) {
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
        acc = fmaf(v[i], v[i], acc);
    }
    return acc;
}

// Sum of squares of one `kHidden` row, returned to every thread of the block.
__device__ float row_sum_squares(const float (&v)[kVec]) {
    __shared__ float warp_sums[kRowWarps];
    const float acc = warp_sum(fma_sum_squares(v));
    const int lane = threadIdx.x % 32;
    if (lane == 0) {
        warp_sums[threadIdx.x / 32] = acc;
    }
    __syncthreads();
    // Every warp repeats warp 0's final reduction, so no second barrier is needed
    // to broadcast it.
    return warp_sum(lane < kRowWarps ? warp_sums[lane] : 0.f);
}

__device__ float inv_rms(float sum_squares, int n, float eps) {
    const float mean_eps = sum_squares / static_cast<float>(n) + eps;
#if SIPHON_FAST_MATH
    return rsqrtf(mean_eps);
#else
    // IEEE double sqrt and divide, then one rounding to float, equal
    // `metal::precise::rsqrt` for every normal float (checked exhaustively on
    // the Mac against both exponent parities).
    return static_cast<float>(1.0 / sqrt(static_cast<double>(mean_eps)));
#endif
}

__device__ void load_bf16x4(const __nv_bfloat16* p, float (&v)[kVec]) {
    const uint2 packed = *reinterpret_cast<const uint2*>(p);
    const auto* vals = reinterpret_cast<const __nv_bfloat16*>(&packed);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
        v[i] = __bfloat162float(vals[i]);
    }
}

__device__ __forceinline__ void load_bf16x4_cs(const __nv_bfloat16* p, float (&v)[kVec]) {
    const uint2 packed = __ldcs(reinterpret_cast<const uint2*>(p));
    const auto* vals = reinterpret_cast<const __nv_bfloat16*>(&packed);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
        v[i] = __bfloat162float(vals[i]);
    }
}

__device__ void load_f32x4(const float* p, float (&v)[kVec]) {
    const float4 packed = *reinterpret_cast<const float4*>(p);
    v[0] = packed.x;
    v[1] = packed.y;
    v[2] = packed.z;
    v[3] = packed.w;
}

__device__ void store_bf16x4(__nv_bfloat16* p, const float (&v)[kVec]) {
    uint2 packed;
    auto* vals = reinterpret_cast<__nv_bfloat16*>(&packed);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
        vals[i] = __float2bfloat16(v[i]);
    }
    *reinterpret_cast<uint2*>(p) = packed;
}

}  // namespace

// Weighted RMSNorm of BF16 rows. MLX rounds the normalized value to BF16
// before the weight multiply because the Metal kernel's T is bfloat.
extern "C" __global__ void __launch_bounds__(kRowThreads)
rms_norm_bf16_2304(const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out, float eps) {
    const size_t offset = size_t(blockIdx.x) * kHidden + threadIdx.x * kVec;
    float v[kVec];
    load_bf16x4(x + offset, v);
    const float scale = inv_rms(row_sum_squares(v), kHidden, eps);
    float w[kVec];
    load_bf16x4(weight + threadIdx.x * kVec, w);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
        v[i] = __bfloat162float(__float2bfloat16(v[i] * scale)) * w[i];
    }
    store_bf16x4(out + offset, v);
}

// Fused weighted RMSNorm -> MXFP8 / NVFP4 quantization for 2304-wide BF16 rows. Rounds each
// normalized value to BF16 first (optionally storing `out` if non-null), then quantizes
// directly from registers bit-for-bit with `quantize_rows_{mxfp8_dense,mxfp8,fp8,nvfp4}`.
extern "C" __global__ void __launch_bounds__(kRowThreads)
rms_norm_quant_bf16_2304(const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ weight,
                         __nv_bfloat16* out, uint8_t* q_values, uint8_t* q_scales, float* q_outer,
                         int q_mode, float eps) {
    pdl_trigger();
    pdl_wait();
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int warp = t / 32;
    const size_t row = blockIdx.x;
    const size_t offset = row * kHidden + t * kVec;
    float v[kVec];
    load_bf16x4(x + offset, v);
    const float scale = inv_rms(row_sum_squares(v), kHidden, eps);
    float w[kVec];
    load_bf16x4(weight + t * kVec, w);
    uint2 packed;
    auto* vals = reinterpret_cast<__nv_bfloat16*>(&packed);
    float q[kVec];
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
        const float y = __bfloat162float(__float2bfloat16(v[i] * scale)) * w[i];
        vals[i] = __float2bfloat16(y);
        q[i] = __bfloat162float(vals[i]);
    }
    if (out != nullptr) {
        *reinterpret_cast<uint2*>(out + offset) = packed;
    }
    if (q_mode == quant_epilogue::kQuantMxfp8 || q_mode == quant_epilogue::kQuantMxfp8Paired) {
        const bool paired = q_mode == quant_epilogue::kQuantMxfp8Paired;
#if SIPHON_SM89
        __shared__ float warp_maxs[kRowWarps];
        float local_max = fmaxf(fmaxf(fabsf(q[0]), fabsf(q[1])), fmaxf(fabsf(q[2]), fabsf(q[3])));
        local_max = quant_epilogue::warp_max(local_max);
        if (lane == 0) {
            warp_maxs[warp] = local_max;
        }
        __syncthreads();
        const float row_amax =
            quant_epilogue::warp_max(lane < kRowWarps ? warp_maxs[lane] : 0.f);
        const float max_fp8 =
            paired ? 44.f : (q_outer != nullptr ? 448.f : quant_epilogue::kSm89DenseFp8Max);
        const float inv = row_amax > 0.f ? __fdiv_rn(max_fp8, row_amax) : 0.f;
        if (t == 0) {
            if (q_outer != nullptr) {
                q_outer[row] = row_amax > 0.f ? __fmul_rn(row_amax, 1.f / max_fp8) : 0.f;
            } else {
                reinterpret_cast<float*>(q_scales)[row] = row_amax / max_fp8;
            }
        }
        quant_epilogue::quantize_vec4_fp8_per_row(q, inv, t / 8, lane % 8, paired,
                                                  q_values + row * kHidden);
#else
        quant_epilogue::quantize_vec4_mxfp8(q, t / 8, lane % 8, paired, q_values + row * kHidden,
                                            q_scales + row * (kHidden / 32));
#endif
    } else if (q_mode == quant_epilogue::kQuantNvfp4) {
        __shared__ float warp_maxs[kRowWarps];
        float local_max = 0.f;
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            local_max = fmaxf(local_max, fabsf(q[i]));
        }
        local_max = quant_epilogue::warp_max(local_max);
        if (lane == 0) {
            warp_maxs[warp] = local_max;
        }
        __syncthreads();
        const float row_amax =
            quant_epilogue::warp_max(lane < kRowWarps ? warp_maxs[lane] : 0.f);
        if (t == 0) {
            q_outer[row] = __fmul_rn(row_amax, 1.f / 1536.f);
        }
        quant_epilogue::quantize_vec4_nvfp4(q, row_amax, t / 4, lane % 4,
                                            q_values + row * (kHidden / 2),
                                            q_scales + row * (kHidden / 16));
    }
}

// Unweighted RMSNorm of BF16 rows, written as F32: `unweighted_rms_norm(x.astype(float32))`.
extern "C" __global__ void __launch_bounds__(kRowThreads)
unweighted_rms_norm_bf16_f32_2304(const __nv_bfloat16* x, float* out, float eps) {
    pdl_trigger();
    pdl_wait();
    const size_t offset = size_t(blockIdx.x) * kHidden + threadIdx.x * kVec;
    float v[kVec];
    load_bf16x4(x + offset, v);
    const float scale = inv_rms(row_sum_squares(v), kHidden, eps);
    *reinterpret_cast<float4*>(out + offset) =
        make_float4(v[0] * scale, v[1] * scale, v[2] * scale, v[3] * scale);
}

// Unweighted RMSNorm of BF16 rows, computed in F32 and stored as BF16 for non-invariant
// prefill inter-layer block/bank states.
extern "C" __global__ void __launch_bounds__(kRowThreads)
unweighted_rms_norm_bf16_bf16_2304(const __nv_bfloat16* x, __nv_bfloat16* out, float eps) {
    pdl_trigger();
    pdl_wait();
    const size_t offset = size_t(blockIdx.x) * kHidden + threadIdx.x * kVec;
    float v[kVec];
    load_bf16x4(x + offset, v);
    const float scale = inv_rms(row_sum_squares(v), kHidden, eps);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
        v[i] *= scale;
    }
    store_bf16x4(out + offset, v);
}

// ---------------------------------------------------------------------------
// Fused multi-row attention post-processing kernels. They keep MLX's summation
// order, differing from double-precision rsqrt only by at most one float ulp.
// ---------------------------------------------------------------------------

#include "conv_step.cuh"

namespace {

// `states * min(threshold / (norm + 1e-6), 1)` with MLX's F32 constants.
__device__ float l2_clip_factor(float sum_squares, float threshold) {
    const float norm = __fsqrt_rn(sum_squares);
    return fminf(__fdiv_rn(threshold, __fadd_rn(norm, 1e-6f)), 1.f);
}

constexpr int kKvHeads = 8;
constexpr int kKvDims = kKvHeads * kHeadDim;
constexpr int kQHeads = 24;
constexpr int kRelDim = 16;
// Blocks of 4 warps, one head per warp and 4 consecutive elements per lane:
// keys, values and queries, then one block whose threads clip relative-position heads.
constexpr int kPostThreads = 128;
constexpr int kHeadsPerBlock = kPostThreads / 32;
constexpr int kKBlock0 = 0;
constexpr int kVBlock0 = kKBlock0 + kKvHeads / kHeadsPerBlock;
constexpr int kQBlock0 = kVBlock0 + kKvHeads / kHeadsPerBlock;
constexpr int kRBlock = kQBlock0 + kQHeads / kHeadsPerBlock;

// 1 / sqrt(mean + eps) with two correctly rounded float operations; inv_rms rounds a
// double rsqrt once. They differ by at most one ulp.
__device__ float inv_rms_f32(float sum_squares, int n, float eps) {
#if SIPHON_FAST_MATH
    return rsqrtf(sum_squares / static_cast<float>(n) + eps);
#else
    return 1.f / sqrtf(sum_squares / static_cast<float>(n) + eps);
#endif
}

// The `FullAttention` query scale for the row at `position`.
__device__ float log_scale_tau(uint32_t position, float alpha, float n_floor) {
    const float pos = float(position);
    const float ratio = fmaxf(__fdiv_rn(__fadd_rn(pos, 1.f), n_floor), 1.f);
    return __fadd_rn(1.f, __fmul_rn(alpha, __logf(ratio)));
}

// Sum of squares for one 128-wide head: each lane adds its 4 rounded squares, then a
// warp_sum.
__device__ float l2_sum_128(const float (&v)[kVec]) {
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
        acc = __fadd_rn(acc, __fmul_rn(v[i], v[i]));
    }
    return warp_sum(acc);
}

// Blocks per row of attention_post_rows_bf16 that compute the relative bias, and the heads
// each one takes.
constexpr int kBiasBlocks = 24;
constexpr int kBiasHeads = kQHeads / kBiasBlocks;
static_assert(kBiasHeads * kBiasBlocks == kQHeads && kBiasHeads <= kPostThreads, "whole heads");

// The relative state of `head` in row `row` before rounding to BF16 storage: the scaled L2
// clip, summed in order as l2_clip_bf16_16 does. `scaled` applies the log scale.
template <class Scaled>
__device__ __forceinline__ void rel_head(const __nv_bfloat16* r_raw, const __nv_bfloat16* r_scale, int row,
                                         int head, float rel_threshold, const Scaled& scaled,
                                         float (&out)[kRelDim]) {
    const size_t at = (size_t(row) * kQHeads + head) * kRelDim;
    float x[kRelDim];
#pragma unroll
    for (int i = 0; i < kRelDim; i += kVec) {
        float part[kVec];
        float sc[kVec];
        load_bf16x4(r_raw + at + i, part);
        load_bf16x4(r_scale + head * kRelDim + i, sc);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            x[i + j] = __fmul_rn(part[j], sc[j]);
        }
    }
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < kRelDim; ++i) {
        acc = __fadd_rn(acc, __fmul_rn(x[i], x[i]));
    }
    const float factor = l2_clip_factor(acc, rel_threshold);
#pragma unroll
    for (int i = 0; i < kRelDim; ++i) {
        out[i] = scaled(__bfloat162float(__float2bfloat16(__fmul_rn(x[i], factor))));
    }
}

__device__ __forceinline__ float fmul_ftz(float a, float b) {
    float r;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float fadd_ftz(float a, float b) {
    float r;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// relative_bias_dot in attention.cu: sum_k r[k] * t[k] in MLX's BF16 matmul order.
__device__ __forceinline__ float relative_bias_dot(const float (&r)[kRelDim], const float (&t)[kRelDim]) {
    float x[kRelDim];
#pragma unroll
    for (int k = 0; k < kRelDim; ++k) {
        x[k] = fmul_ftz(r[k], t[k]);
    }
    float pair[kRelDim / 2];
#pragma unroll
    for (int k = 0; k < kRelDim / 2; ++k) {
        pair[k] = fadd_ftz(x[2 * k], x[2 * k + 1]);
    }
    float quad[kRelDim / 4];
#pragma unroll
    for (int k = 0; k < kRelDim / 4; ++k) {
        quad[k] = fadd_ftz(pair[k], pair[k + kRelDim / 4]);
    }
    return fadd_ftz(fadd_ftz(fadd_ftz(quad[0], quad[1]), quad[2]), quad[3]);
}

}  // namespace

// attention_post_bf16 for each row (blockIdx.y) of a chunk whose first row sits at
// position *start. The per-row buffers are [rows, ...]. The k and v conv states are
// only read; shift_state_rows in conv.cu shifts k_raw and v_raw into them afterwards.
// With a non-null `table` [16, extent], kBiasBlocks more blocks per row also compute the
// relative bias [rows, 24, extent] of the rows' relative states, as relative_bias_rows_bf16
// in attention.cu does, bit for bit; extent is a multiple of 4.
// Every value rounds as attention_post_row computes it. Inputs that earlier kernels write
// are not __restrict__, so that no load of them becomes a non-coherent load, which ptxas
// may move above pdl_wait.
// For a batched step or batched verify, `states` (seqs x 6 device addresses, see
// attention_batch in attention.cu) and `positions` ([seqs]) are not null: each group of
// `rows_per_seq` rows is its own chunk, with its own k and v conv states (words 2 and 3)
// starting at `positions[row / rows_per_seq]`.
// Nearest E2M1 value (ties to even), bit-identical to `e2m1_round` in `attention.cu`.
__device__ __forceinline__ float norm_e2m1_round(float y) {
    const float a = fabsf(y);
    float r;
    if (a <= 0.25f) {
        r = 0.f;
    } else if (a < 0.75f) {
        r = 0.5f;
    } else if (a <= 1.25f) {
        r = 1.f;
    } else if (a < 1.75f) {
        r = 1.5f;
    } else if (a <= 2.5f) {
        r = 2.f;
    } else if (a < 3.5f) {
        r = 3.f;
    } else if (a <= 5.f) {
        r = 4.f;
    } else {
        r = 6.f;
    }
    return copysignf(r, y);
}

// In-register NVFP4 (mode == 1, group 16) or NVFP4-G32 (mode == 4, group 32) rounding
// across a warp owning one 128-dim head (4 elements per lane), bit-identical to
// `kv_round_bf16` in `attention.cu`.
__device__ __forceinline__ void norm_round_nvfp4(float (&x)[4], int mode) {
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    if (mode == 4) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    }
    const __nv_fp8_storage_t s8 = __nv_cvt_float_to_fp8(amax / 6.f, __NV_SATFINITE, __NV_E4M3);
    const float s = __half2float(__half(__nv_cvt_fp8_to_halfraw(s8, __NV_E4M3)));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = s == 0.f ? 0.f : norm_e2m1_round(__fdiv_rn(x[j], s)) * s;
    }
}

namespace {

constexpr int kPostTileRows = 8;

// Bit-exact x / conv_step::kShortDivisor (see div_short_conv in routing.cu).
__device__ __forceinline__ float post_div_short_conv(float x) {
    const float r = 1.f / conv_step::kShortDivisor;
    const float q = __fmul_rn(x, r);
    return copysignf(fmaf(fmaf(-q, conv_step::kShortDivisor, x), r, q), x);
}

__device__ __forceinline__ void post_finish_kv_row(bool is_k, int row, int c0, float (&y)[kVec],
                                                   __nv_bfloat16* k, __nv_bfloat16* v,
                                                   float qk_threshold, float eps,
                                                   int kv_round_mode) {
    const size_t at = size_t(row) * kKvDims + c0;
    if (is_k) {
        const float factor = l2_clip_factor(l2_sum_128(y), qk_threshold);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            y[i] = __fmul_rn(y[i], factor);
        }
    } else {
        const float scale = inv_rms_f32(warp_sum(fma_sum_squares(y)), kHeadDim, eps);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            y[i] *= scale;
        }
    }
    if (kv_round_mode != 0) {
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            y[i] = __bfloat162float(__float2bfloat16(y[i]));
        }
        norm_round_nvfp4(y, kv_round_mode);
    }
    store_bf16x4((is_k ? k : v) + at, y);
}

enum class PostRowMode { Standard, Packed, Tree };

// Unified single-row-per-block attention post-processing for standard/batch (`Standard`),
// ragged packed multi-slice (`Packed`), and speculative tree verify (`Tree`).
template <PostRowMode kMode>
__device__ __forceinline__ void attention_post_single_row_impl(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
    const __nv_bfloat16* __restrict__ k_weight, const __nv_bfloat16* __restrict__ v_weight,
    const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
    const float* __restrict__ k_static, const float* __restrict__ v_static, const float* k_state,
    const float* v_state, const __nv_bfloat16* q_raw, const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* r_raw, const __nv_bfloat16* __restrict__ r_scale, __nv_bfloat16* k,
    __nv_bfloat16* v, __nv_bfloat16* q, __nv_bfloat16* r, const uint32_t* start, int log_scale,
    float alpha, float n_floor, float qk_threshold, float rel_threshold, float eps,
    const __nv_bfloat16* __restrict__ table, __nv_bfloat16* bias, int extent,
    const unsigned long long* states, const uint32_t* positions, int rows_per_seq,
    const PackedSlice* slices, int num_slices, const int* conv_anc, const uint32_t* depth,
    int kv_round_mode) {
    const int row = blockIdx.y;
    const int b = blockIdx.x;
    const int seq = (kMode == PostRowMode::Standard && states != nullptr) ? row / rows_per_seq : 0;
    const int local = (kMode == PostRowMode::Standard && states != nullptr) ? row % rows_per_seq : row;

    if (b >= kQBlock0) {
        pdl_trigger();
        pdl_wait();
        float tau = 1.f;
        if (log_scale) {
            uint32_t pos = 0u;
            if constexpr (kMode == PostRowMode::Packed) {
                const PackedSlice sl = slices[find_packed_slice(slices, num_slices, uint32_t(row))];
                pos = sl.kv_start + uint32_t(row) - sl.row_start;
            } else if constexpr (kMode == PostRowMode::Tree) {
                pos = *start + depth[row];
            } else {
                pos = positions != nullptr ? positions[seq] + uint32_t(local) : *start + uint32_t(row);
            }
            tau = log_scale_tau(pos, alpha, n_floor);
        }
        const auto scaled = [&](float x) {
            return log_scale ? __bfloat162float(__float2bfloat16(__fmul_rn(x, tau))) : x;
        };
        if (b > kRBlock) {
            __shared__ __align__(16) float rel_s[kBiasHeads][kRelDim];
            const int h0 = (b - kRBlock - 1) * kBiasHeads;
            if (threadIdx.x < kBiasHeads) {
                float rel[kRelDim];
                rel_head(r_raw, r_scale, row, h0 + threadIdx.x, rel_threshold, scaled, rel);
#pragma unroll
                for (int i = 0; i < kRelDim; ++i) {
                    rel_s[threadIdx.x][i] = rel[i];
                }
            }
            __syncthreads();
            for (int c = kVec * threadIdx.x; c < extent; c += kVec * kPostThreads) {
                float t[kVec][kRelDim];
#pragma unroll
                for (int kk = 0; kk < kRelDim; ++kk) {
                    float val[kVec];
                    load_bf16x4(table + size_t(kk) * extent + c, val);
#pragma unroll
                    for (int j = 0; j < kVec; ++j) {
                        t[j][kk] = val[j];
                    }
                }
#pragma unroll
                for (int h = 0; h < kBiasHeads; ++h) {
                    float rv[kRelDim];
#pragma unroll
                    for (int kk = 0; kk < kRelDim; ++kk) {
                        rv[kk] = rel_s[h][kk];
                    }
                    float out[kVec];
#pragma unroll
                    for (int j = 0; j < kVec; ++j) {
                        out[j] = relative_bias_dot(rv, t[j]);
                    }
                    store_bf16x4(bias + (size_t(row) * kQHeads + h0 + h) * extent + c, out);
                }
            }
            return;
        }
        if (b < kRBlock) {
            const int head = (b - kQBlock0) * kHeadsPerBlock + threadIdx.x / 32;
            const size_t c0 = size_t(row) * kQHeads * kHeadDim + head * kHeadDim + threadIdx.x % 32 * kVec;
            float x[kVec];
            float sc[kVec];
            load_bf16x4(q_raw + c0, x);
            load_bf16x4(q_scale + head * kHeadDim + threadIdx.x % 32 * kVec, sc);
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                x[i] = __fmul_rn(x[i], sc[i]);
            }
            const float factor = l2_clip_factor(l2_sum_128(x), qk_threshold);
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                x[i] = scaled(__bfloat162float(__float2bfloat16(__fmul_rn(x[i], factor))));
            }
            store_bf16x4(q + c0, x);
            return;
        }
        const int head = threadIdx.x;
        if (head >= kQHeads) {
            return;
        }
        float rel[kRelDim];
        rel_head(r_raw, r_scale, row, head, rel_threshold, scaled, rel);
#pragma unroll
        for (int i = 0; i < kRelDim; i += kVec) {
            const float part[kVec] = {rel[i], rel[i + 1], rel[i + 2], rel[i + 3]};
            store_bf16x4(r + (size_t(row) * kQHeads + head) * kRelDim + i, part);
        }
        return;
    }

    const bool is_k = b < kVBlock0;
    const int head = (is_k ? b - kKBlock0 : b - kVBlock0) * kHeadsPerBlock + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int c0 = head * kHeadDim + lane * kVec;
    const __nv_bfloat16* x = is_k ? k_raw : v_raw;
    const __nv_bfloat16* dynamic = is_k ? k_dynamic : v_dynamic;
    const bool dyn = dynamic != nullptr;

    float taps[kVec][conv_step::kKernel];
    float stat[conv_step::kKernel][kVec];
    if (dyn) {
        const float* sw = is_k ? k_static : v_static;
#pragma unroll
        for (int lag = 0; lag < conv_step::kKernel; ++lag) {
            load_f32x4(sw + lag * kKvDims + c0, stat[lag]);
        }
    } else {
        const __nv_bfloat16* w = is_k ? k_weight : v_weight;
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            load_bf16x4(w + size_t(c0 + i) * conv_step::kKernel, taps[i]);
        }
    }
    pdl_trigger();
    pdl_wait();

    const float* state = nullptr;
    int first = 0;
    if constexpr (kMode == PostRowMode::Packed) {
        const PackedSlice sl = slices[find_packed_slice(slices, num_slices, uint32_t(row))];
        first = int(sl.row_start);
        state = reinterpret_cast<const float*>(states[size_t(sl.state_idx) * 6 + (is_k ? 2 : 3)]);
    } else if constexpr (kMode == PostRowMode::Tree) {
        state = is_k ? k_state : v_state;
    } else {
        first = states != nullptr ? seq * rows_per_seq : 0;
        state = states != nullptr
                    ? reinterpret_cast<const float*>(states[size_t(seq) * 6 + (is_k ? 2 : 3)])
                    : (is_k ? k_state : v_state);
    }

    float win[conv_step::kKernel][kVec];
#pragma unroll
    for (int kk = 0; kk < conv_step::kKernel; ++kk) {
        if constexpr (kMode == PostRowMode::Tree) {
            const int anc = conv_anc[row * conv_step::kKernel + kk];
            if (anc >= 0) {
                load_bf16x4(x + size_t(anc) * kKvDims + c0, win[kk]);
            } else {
                load_f32x4(state + size_t(conv_step::kKernel - 1 + anc) * kKvDims + c0, win[kk]);
            }
        } else {
            const int t = row - first - (conv_step::kKernel - 1) + kk;
            if (t >= 0) {
                load_bf16x4(x + size_t(first + t) * kKvDims + c0, win[kk]);
            } else {
                load_f32x4(state + size_t(conv_step::kKernel - 1 + t) * kKvDims + c0, win[kk]);
            }
        }
    }
    float dw[conv_step::kKernel];
    if (dyn) {
        load_bf16x4(dynamic + size_t(row) * kKvHeads * conv_step::kKernel + head * conv_step::kKernel, dw);
    }
    float y[kVec];
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
        float acc = 0.f;
        float out;
        if (dyn) {
#pragma unroll
            for (int lag = 0; lag < conv_step::kKernel; ++lag) {
                const float w = __fadd_rn(stat[lag][i], dw[lag]);
                acc = __fadd_rn(acc, __fmul_rn(win[conv_step::kKernel - 1 - lag][i], w));
            }
            out = __fdiv_rn(__fadd_rn(acc, win[conv_step::kKernel - 1][i]), conv_step::kDynamicDivisor);
        } else {
#pragma unroll
            for (int kk = 0; kk < conv_step::kKernel; ++kk) {
                acc = __fadd_rn(acc, __fmul_rn(conv_step::round_bf16(win[kk][i]), taps[i][kk]));
            }
            out = __fdiv_rn(__fadd_rn(conv_step::round_bf16(acc), win[conv_step::kKernel - 1][i]),
                            conv_step::kShortDivisor);
        }
        y[i] = __bfloat162float(__float2bfloat16(out));
    }
    post_finish_kv_row(is_k, row, c0, y, k, v, qk_threshold, eps, kv_round_mode);
}

// Unified tiled attention post-processing for prefill (`kBatch = false`, 8-row tiles) and
// batched verify (`kBatch = true`, 2..8 rows per sequence, optional fused bias).
template <bool kBatch>
__device__ __forceinline__ void attention_post_tiled_impl(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
    const __nv_bfloat16* __restrict__ k_weight, const __nv_bfloat16* __restrict__ v_weight,
    const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
    const float* __restrict__ k_static, const float* __restrict__ v_static, const float* k_state,
    const float* v_state, const __nv_bfloat16* q_raw, const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* r_raw, const __nv_bfloat16* __restrict__ r_scale, __nv_bfloat16* k,
    __nv_bfloat16* v, __nv_bfloat16* q, __nv_bfloat16* r, const uint32_t* start, int log_scale,
    float alpha, float n_floor, float qk_threshold, float rel_threshold, float eps,
    const __nv_bfloat16* __restrict__ table, __nv_bfloat16* bias, int extent,
    const unsigned long long* states, const uint32_t* positions, int rows_or_per_seq,
    int kv_round_mode) {
    const int b = blockIdx.x;
    const int seq = kBatch ? int(blockIdx.y) : 0;
    const int r0 = kBatch ? seq * rows_or_per_seq : int(blockIdx.y) * kPostTileRows;
    const int n_rows = kBatch ? rows_or_per_seq : (min(r0 + kPostTileRows, rows_or_per_seq) - r0);
    const auto base_pos = [&]() -> uint32_t {
        if (!log_scale) {
            return 0u;
        }
        return kBatch ? positions[seq] : (*start + uint32_t(r0));
    };

    if (b >= kQBlock0) {
        if constexpr (kBatch) {
            if (b > kRBlock) {
                __shared__ __align__(16) float rel_s[kPostTileRows][kBiasHeads][kRelDim];
                const int h0 = (b - kRBlock - 1) * kBiasHeads;
                pdl_trigger();
                if (n_rows > 0) {
                    pdl_wait();
                }
                const uint32_t start_pos = base_pos();
                if (int(threadIdx.x) < n_rows * kBiasHeads) {
                    const int dr = int(threadIdx.x) / kBiasHeads;
                    const int h = int(threadIdx.x) % kBiasHeads;
                    const float tau =
                        log_scale ? log_scale_tau(start_pos + uint32_t(dr), alpha, n_floor) : 1.f;
                    const auto scaled = [&](float x) {
                        return log_scale ? __bfloat162float(__float2bfloat16(__fmul_rn(x, tau))) : x;
                    };
                    float rel[kRelDim];
                    rel_head(r_raw, r_scale, r0 + dr, h0 + h, rel_threshold, scaled, rel);
#pragma unroll
                    for (int i = 0; i < kRelDim; ++i) {
                        rel_s[dr][h][i] = rel[i];
                    }
                }
                __syncthreads();
                for (int c = kVec * threadIdx.x; c < extent; c += kVec * kPostThreads) {
                    float t[kVec][kRelDim];
#pragma unroll
                    for (int kk = 0; kk < kRelDim; ++kk) {
                        float val[kVec];
                        load_bf16x4(table + size_t(kk) * extent + c, val);
#pragma unroll
                        for (int j = 0; j < kVec; ++j) {
                            t[j][kk] = val[j];
                        }
                    }
                    for (int dr = 0; dr < n_rows; ++dr) {
                        const int row = r0 + dr;
#pragma unroll
                        for (int h = 0; h < kBiasHeads; ++h) {
                            float rv[kRelDim];
#pragma unroll
                            for (int kk = 0; kk < kRelDim; ++kk) {
                                rv[kk] = rel_s[dr][h][kk];
                            }
                            float out[kVec];
#pragma unroll
                            for (int j = 0; j < kVec; ++j) {
                                out[j] = relative_bias_dot(rv, t[j]);
                            }
                            store_bf16x4(bias + (size_t(row) * kQHeads + h0 + h) * extent + c, out);
                        }
                    }
                }
                return;
            }
        }
        if (b < kRBlock) {
            const int head = (b - kQBlock0) * kHeadsPerBlock + (threadIdx.x >> 5);
            const int lane = threadIdx.x & 31;
            const int col = head * kHeadDim + lane * kVec;
            float sc[kVec];
            load_bf16x4(q_scale + col, sc);
            pdl_trigger();
            if (rows_or_per_seq > 0) {
                pdl_wait();
            }
            const uint32_t start_pos = base_pos();
            for (int dr = 0; dr < n_rows; ++dr) {
                const int row = r0 + dr;
                const float tau =
                    log_scale ? log_scale_tau(start_pos + uint32_t(dr), alpha, n_floor) : 1.f;
                const size_t c0 = size_t(row) * kQHeads * kHeadDim + col;
                float x[kVec];
                load_bf16x4_cs(q_raw + c0, x);
#pragma unroll
                for (int i = 0; i < kVec; ++i) {
                    x[i] = __fmul_rn(x[i], sc[i]);
                }
                const float factor = l2_clip_factor(l2_sum_128(x), qk_threshold);
#pragma unroll
                for (int i = 0; i < kVec; ++i) {
                    const float clipped = __bfloat162float(__float2bfloat16(__fmul_rn(x[i], factor)));
                    x[i] = log_scale ? __bfloat162float(__float2bfloat16(__fmul_rn(clipped, tau))) : clipped;
                }
                store_bf16x4(q + c0, x);
            }
            return;
        }
        const int w = threadIdx.x >> 5;
        const int head = threadIdx.x & 31;
        float sc[kRelDim];
        if (head < kQHeads) {
#pragma unroll
            for (int i = 0; i < kRelDim; i += kVec) {
                float part[kVec];
                load_bf16x4(r_scale + head * kRelDim + i, part);
#pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    sc[i + j] = part[j];
                }
            }
        }
        pdl_trigger();
        if (rows_or_per_seq > 0) {
            pdl_wait();
        }
        if (head >= kQHeads) {
            return;
        }
        const uint32_t start_pos = base_pos();
        for (int dr = w; dr < n_rows; dr += 4) {
            const int row = r0 + dr;
            const float tau =
                log_scale ? log_scale_tau(start_pos + uint32_t(dr), alpha, n_floor) : 1.f;
            const size_t at = (size_t(row) * kQHeads + head) * kRelDim;
            float x[kRelDim];
#pragma unroll
            for (int i = 0; i < kRelDim; i += kVec) {
                float part[kVec];
                load_bf16x4_cs(r_raw + at + i, part);
#pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    x[i + j] = __fmul_rn(part[j], sc[i + j]);
                }
            }
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < kRelDim; ++i) {
                acc = __fadd_rn(acc, __fmul_rn(x[i], x[i]));
            }
            const float factor = l2_clip_factor(acc, rel_threshold);
#pragma unroll
            for (int i = 0; i < kRelDim; i += kVec) {
                float part[kVec];
#pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    const float clipped = __bfloat162float(__float2bfloat16(__fmul_rn(x[i + j], factor)));
                    part[j] = log_scale ? __bfloat162float(__float2bfloat16(__fmul_rn(clipped, tau))) : clipped;
                }
                store_bf16x4(r + at + i, part);
            }
        }
        return;
    }

    constexpr int kOld = conv_step::kKernel - 1;
    const bool is_k = b < kVBlock0;
    const int head = (is_k ? b - kKBlock0 : b - kVBlock0) * kHeadsPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int c0 = head * kHeadDim + lane * kVec;
    const __nv_bfloat16* x = is_k ? k_raw : v_raw;
    const __nv_bfloat16* dynamic = is_k ? k_dynamic : v_dynamic;
    const int halo_start = r0 + kPostTileRows - kOld;

    auto load_row_in = [&](int row, float (&dst)[kVec]) {
        if constexpr (kBatch) {
            load_bf16x4(x + size_t(row) * kKvDims + c0, dst);
        } else {
            if (row < halo_start) {
                load_bf16x4_cs(x + size_t(row) * kKvDims + c0, dst);
            } else {
                load_bf16x4(x + size_t(row) * kKvDims + c0, dst);
            }
        }
    };

    if (dynamic != nullptr) {
        float stat[conv_step::kKernel][kVec];
        const float* sw = is_k ? k_static : v_static;
#pragma unroll
        for (int lag = 0; lag < conv_step::kKernel; ++lag) {
            load_f32x4(sw + lag * kKvDims + c0, stat[lag]);
        }
        pdl_trigger();
        if (rows_or_per_seq > 0) {
            pdl_wait();
        }
        const float* state =
            kBatch ? reinterpret_cast<const float*>(states[size_t(seq) * 6 + (is_k ? 2 : 3)])
                   : (is_k ? k_state : v_state);
        float win[conv_step::kKernel][kVec];
#pragma unroll
        for (int kk = 0; kk < kOld; ++kk) {
            if constexpr (kBatch) {
                load_f32x4(state + size_t(kk) * kKvDims + c0, win[kk]);
            } else {
                const int t = r0 - kOld + kk;
                if (t >= 0) {
                    load_bf16x4_cs(x + size_t(t) * kKvDims + c0, win[kk]);
                } else {
                    load_f32x4(state + size_t(kOld + t) * kKvDims + c0, win[kk]);
                }
            }
        }
        for (int dr = 0; dr < n_rows; ++dr) {
            const int row = r0 + dr;
            load_row_in(row, win[kOld]);
            float dw[conv_step::kKernel];
            load_bf16x4(dynamic + size_t(row) * kKvHeads * conv_step::kKernel + head * conv_step::kKernel, dw);
            float y[kVec];
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                float acc = 0.f;
#pragma unroll
                for (int lag = 0; lag < conv_step::kKernel; ++lag) {
                    const float w = __fadd_rn(stat[lag][i], dw[lag]);
                    acc = __fadd_rn(acc, __fmul_rn(win[kOld - lag][i], w));
                }
                const float out = __fdiv_rn(__fadd_rn(acc, win[kOld][i]), conv_step::kDynamicDivisor);
                y[i] = __bfloat162float(__float2bfloat16(out));
            }
#pragma unroll
            for (int kk = 0; kk < kOld; ++kk) {
#pragma unroll
                for (int i = 0; i < kVec; ++i) {
                    win[kk][i] = win[kk + 1][i];
                }
            }
            post_finish_kv_row(is_k, row, c0, y, k, v, qk_threshold, eps, kv_round_mode);
        }
    } else {
        float taps[kVec][conv_step::kKernel];
        const __nv_bfloat16* w = is_k ? k_weight : v_weight;
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            load_bf16x4(w + size_t(c0 + i) * conv_step::kKernel, taps[i]);
        }
        pdl_trigger();
        if (rows_or_per_seq > 0) {
            pdl_wait();
        }
        const float* state =
            kBatch ? reinterpret_cast<const float*>(states[size_t(seq) * 6 + (is_k ? 2 : 3)])
                   : (is_k ? k_state : v_state);
        float win[conv_step::kKernel][kVec];
#pragma unroll
        for (int kk = 0; kk < kOld; ++kk) {
            if constexpr (kBatch) {
                load_f32x4(state + size_t(kk) * kKvDims + c0, win[kk]);
#pragma unroll
                for (int i = 0; i < kVec; ++i) {
                    win[kk][i] = conv_step::round_bf16(win[kk][i]);
                }
            } else {
                const int t = r0 - kOld + kk;
                if (t >= 0) {
                    load_bf16x4_cs(x + size_t(t) * kKvDims + c0, win[kk]);
                } else {
                    load_f32x4(state + size_t(kOld + t) * kKvDims + c0, win[kk]);
#pragma unroll
                    for (int i = 0; i < kVec; ++i) {
                        win[kk][i] = conv_step::round_bf16(win[kk][i]);
                    }
                }
            }
        }
        for (int dr = 0; dr < n_rows; ++dr) {
            const int row = r0 + dr;
            load_row_in(row, win[kOld]);
            float y[kVec];
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                float acc = 0.f;
#pragma unroll
                for (int kk = 0; kk < conv_step::kKernel; ++kk) {
                    acc = __fadd_rn(acc, __fmul_rn(win[kk][i], taps[i][kk]));
                }
                const float out = post_div_short_conv(__fadd_rn(conv_step::round_bf16(acc), win[kOld][i]));
                y[i] = __bfloat162float(__float2bfloat16(out));
            }
#pragma unroll
            for (int kk = 0; kk < kOld; ++kk) {
#pragma unroll
                for (int i = 0; i < kVec; ++i) {
                    win[kk][i] = win[kk + 1][i];
                }
            }
            post_finish_kv_row(is_k, row, c0, y, k, v, qk_threshold, eps, kv_round_mode);
        }
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kPostThreads)
attention_post_rows_bf16(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
                         const __nv_bfloat16* __restrict__ k_weight, const __nv_bfloat16* __restrict__ v_weight,
                         const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
                         const float* __restrict__ k_static, const float* __restrict__ v_static,
                         const float* k_state, const float* v_state, const __nv_bfloat16* q_raw,
                         const __nv_bfloat16* __restrict__ q_scale, const __nv_bfloat16* r_raw,
                         const __nv_bfloat16* __restrict__ r_scale, __nv_bfloat16* k, __nv_bfloat16* v,
                         __nv_bfloat16* q, __nv_bfloat16* r, const uint32_t* start, int log_scale, float alpha,
                         float n_floor, float qk_threshold, float rel_threshold, float eps,
                         const __nv_bfloat16* __restrict__ table, __nv_bfloat16* bias, int extent,
                         const unsigned long long* states, const uint32_t* positions, int rows_per_seq,
                         int kv_round_mode) {
    attention_post_single_row_impl<PostRowMode::Standard>(
        k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static, v_static, k_state, v_state,
        q_raw, q_scale, r_raw, r_scale, k, v, q, r, start, log_scale, alpha, n_floor, qk_threshold,
        rel_threshold, eps, table, bias, extent, states, positions, rows_per_seq, nullptr, 0, nullptr,
        nullptr, kv_round_mode);
}

extern "C" __global__ void __launch_bounds__(kPostThreads)
attention_post_rows_tiled_bf16(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
                               const __nv_bfloat16* __restrict__ k_weight,
                               const __nv_bfloat16* __restrict__ v_weight,
                               const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
                               const float* __restrict__ k_static, const float* __restrict__ v_static,
                               const float* k_state, const float* v_state, const __nv_bfloat16* q_raw,
                               const __nv_bfloat16* __restrict__ q_scale, const __nv_bfloat16* r_raw,
                               const __nv_bfloat16* __restrict__ r_scale, __nv_bfloat16* k,
                               __nv_bfloat16* v, __nv_bfloat16* q, __nv_bfloat16* r,
                               const uint32_t* start, int log_scale, float alpha, float n_floor,
                               float qk_threshold, float rel_threshold, float eps, int rows,
                               int kv_round_mode) {
    attention_post_tiled_impl<false>(k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static,
                                     v_static, k_state, v_state, q_raw, q_scale, r_raw, r_scale, k, v,
                                     q, r, start, log_scale, alpha, n_floor, qk_threshold,
                                     rel_threshold, eps, nullptr, nullptr, 0, nullptr, nullptr, rows,
                                     kv_round_mode);
}

extern "C" __global__ void __launch_bounds__(kPostThreads)
attention_post_rows_batch_tiled_bf16(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
                                     const __nv_bfloat16* __restrict__ k_weight,
                                     const __nv_bfloat16* __restrict__ v_weight,
                                     const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
                                     const float* __restrict__ k_static, const float* __restrict__ v_static,
                                     const __nv_bfloat16* q_raw, const __nv_bfloat16* __restrict__ q_scale,
                                     const __nv_bfloat16* r_raw, const __nv_bfloat16* __restrict__ r_scale,
                                     __nv_bfloat16* k, __nv_bfloat16* v, __nv_bfloat16* q,
                                     __nv_bfloat16* r, int log_scale, float alpha, float n_floor,
                                     float qk_threshold, float rel_threshold, float eps,
                                     const __nv_bfloat16* __restrict__ table, __nv_bfloat16* bias,
                                     int extent, const unsigned long long* states,
                                     const uint32_t* positions, int rows_per_seq, int kv_round_mode) {
    attention_post_tiled_impl<true>(k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static,
                                    v_static, nullptr, nullptr, q_raw, q_scale, r_raw, r_scale, k, v, q,
                                    r, nullptr, log_scale, alpha, n_floor, qk_threshold, rel_threshold,
                                    eps, table, bias, extent, states, positions, rows_per_seq,
                                    kv_round_mode);
}

extern "C" __global__ void __launch_bounds__(kPostThreads)
attention_post_rows_packed_bf16(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
                                const __nv_bfloat16* __restrict__ k_weight,
                                const __nv_bfloat16* __restrict__ v_weight,
                                const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
                                const float* __restrict__ k_static, const float* __restrict__ v_static,
                                const __nv_bfloat16* q_raw, const __nv_bfloat16* __restrict__ q_scale,
                                const __nv_bfloat16* r_raw, const __nv_bfloat16* __restrict__ r_scale,
                                __nv_bfloat16* k, __nv_bfloat16* v, __nv_bfloat16* q, __nv_bfloat16* r,
                                int log_scale, float alpha, float n_floor, float qk_threshold,
                                float rel_threshold, float eps, const __nv_bfloat16* __restrict__ table,
                                __nv_bfloat16* bias, int extent, const unsigned long long* states,
                                const PackedSlice* slices, int num_slices, int kv_round_mode) {
    attention_post_single_row_impl<PostRowMode::Packed>(
        k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static, v_static, nullptr, nullptr,
        q_raw, q_scale, r_raw, r_scale, k, v, q, r, nullptr, log_scale, alpha, n_floor, qk_threshold,
        rel_threshold, eps, table, bias, extent, states, nullptr, 1, slices, num_slices, nullptr,
        nullptr, kv_round_mode);
}

extern "C" __global__ void __launch_bounds__(kPostThreads)
attention_post_rows_tree_bf16(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
                              const __nv_bfloat16* __restrict__ k_weight,
                              const __nv_bfloat16* __restrict__ v_weight,
                              const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
                              const float* __restrict__ k_static, const float* __restrict__ v_static,
                              const float* k_state, const float* v_state, const __nv_bfloat16* q_raw,
                              const __nv_bfloat16* __restrict__ q_scale, const __nv_bfloat16* r_raw,
                              const __nv_bfloat16* __restrict__ r_scale, __nv_bfloat16* k, __nv_bfloat16* v,
                              __nv_bfloat16* q, __nv_bfloat16* r, const uint32_t* start, int log_scale,
                              float alpha, float n_floor, float qk_threshold, float rel_threshold, float eps,
                              const __nv_bfloat16* __restrict__ table, __nv_bfloat16* bias, int extent,
                              const int* conv_anc, const uint32_t* depth, int kv_round_mode) {
    attention_post_single_row_impl<PostRowMode::Tree>(
        k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static, v_static, k_state, v_state,
        q_raw, q_scale, r_raw, r_scale, k, v, q, r, start, log_scale, alpha, n_floor, qk_threshold,
        rel_threshold, eps, table, bias, extent, nullptr, nullptr, 1, nullptr, 0, conv_anc, depth,
        kv_round_mode);
}
