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

// Weighted RMSNorm of F32 rows with a BF16 weight, written as BF16. MLX
// promotes the weight to F32 and returns F32 (`x * inv_rms`, then `* weight`,
// each rounded to F32); every caller then casts to BF16, which happens here.
extern "C" __global__ void __launch_bounds__(kRowThreads)
rms_norm_f32_2304(const float* x, const __nv_bfloat16* weight, __nv_bfloat16* out, float eps) {
    const size_t offset = size_t(blockIdx.x) * kHidden + threadIdx.x * kVec;
    float v[kVec];
    load_f32x4(x + offset, v);
    const float scale = inv_rms(row_sum_squares(v), kHidden, eps);
    float w[kVec];
    load_bf16x4(weight + threadIdx.x * kVec, w);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
        v[i] = (v[i] * scale) * w[i];
    }
    store_bf16x4(out + offset, v);
}

namespace {

// Fused weighted RMSNorm -> MXFP8 / NVFP4 quantization for 2304-wide rows. Rounds each
// normalized value to BF16 first (optionally storing `out` if non-null), then quantizes
// directly from registers bit-for-bit with `quantize_rows_{mxfp8_dense,mxfp8,fp8,nvfp4}`.
template <bool kF32>
__device__ __forceinline__ void rms_norm_quant_2304(const void* x,
                                                    const __nv_bfloat16* __restrict__ weight,
                                                    __nv_bfloat16* out, uint8_t* q_values,
                                                    uint8_t* q_scales, float* q_outer, int q_mode,
                                                    float eps) {
    pdl_trigger();
    pdl_wait();
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int warp = t / 32;
    const size_t row = blockIdx.x;
    const size_t offset = row * kHidden + t * kVec;
    float v[kVec];
    if constexpr (kF32) {
        load_f32x4(reinterpret_cast<const float*>(x) + offset, v);
    } else {
        load_bf16x4(reinterpret_cast<const __nv_bfloat16*>(x) + offset, v);
    }
    const float scale = inv_rms(row_sum_squares(v), kHidden, eps);
    float w[kVec];
    load_bf16x4(weight + t * kVec, w);
    uint2 packed;
    auto* vals = reinterpret_cast<__nv_bfloat16*>(&packed);
    float q[kVec];
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
        const float y = kF32 ? ((v[i] * scale) * w[i])
                             : (__bfloat162float(__float2bfloat16(v[i] * scale)) * w[i]);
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

}  // namespace

extern "C" __global__ void __launch_bounds__(kRowThreads)
rms_norm_quant_bf16_2304(const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ weight,
                         __nv_bfloat16* out, uint8_t* q_values, uint8_t* q_scales, float* q_outer,
                         int q_mode, float eps) {
    rms_norm_quant_2304<false>(x, weight, out, q_values, q_scales, q_outer, q_mode, eps);
}

extern "C" __global__ void __launch_bounds__(kRowThreads)
rms_norm_quant_f32_2304(const float* x, const __nv_bfloat16* __restrict__ weight,
                        __nv_bfloat16* out, uint8_t* q_values, uint8_t* q_scales, float* q_outer,
                        int q_mode, float eps) {
    rms_norm_quant_2304<true>(x, weight, out, q_values, q_scales, q_outer, q_mode, eps);
}

// Unweighted RMSNorm of F32 rows.
extern "C" __global__ void __launch_bounds__(kRowThreads)
unweighted_rms_norm_f32_2304(const float* x, float* out, float eps) {
    const size_t offset = size_t(blockIdx.x) * kHidden + threadIdx.x * kVec;
    float v[kVec];
    load_f32x4(x + offset, v);
    const float scale = inv_rms(row_sum_squares(v), kHidden, eps);
    *reinterpret_cast<float4*>(out + offset) =
        make_float4(v[0] * scale, v[1] * scale, v[2] * scale, v[3] * scale);
}

// Unweighted RMSNorm of BF16 rows, written as F32: `unweighted_rms_norm(x.astype(float32))`.
// Widening is exact, so this equals cast_bf16_to_f32 followed by
// unweighted_rms_norm_f32_2304 bit for bit.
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

// Unweighted RMSNorm of each 128-wide BF16 head, computed in F32. One warp per
// head. MLX uses a single simdgroup for rows of 128, so its second `simd_sum`
// adds only zeros and is skipped here.
extern "C" __global__ void __launch_bounds__(32)
unweighted_rms_norm_bf16_128(const __nv_bfloat16* x, __nv_bfloat16* out, float eps) {
    const size_t offset = size_t(blockIdx.x) * kHeadDim + threadIdx.x * kVec;
    float v[kVec];
    load_bf16x4(x + offset, v);
    const float scale = inv_rms(warp_sum(fma_sum_squares(v)), kHeadDim, eps);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
        v[i] *= scale;
    }
    store_bf16x4(out + offset, v);
}

namespace {

// `states * min(threshold / (norm + 1e-6), 1)` with MLX's F32 constants.
__device__ float l2_clip_factor(float sum_squares, float threshold) {
    const float norm = __fsqrt_rn(sum_squares);
    return fminf(__fdiv_rn(threshold, __fadd_rn(norm, 1e-6f)), 1.f);
}

}  // namespace

// L2 clip of each 128-wide BF16 head. One warp per head. `scale` is
// `[heads, 128]`, or null for an unscaled clip; multiplying by MLX's scalar
// 1.0 is exact, so null skips the multiply.
extern "C" __global__ void __launch_bounds__(32)
l2_clip_bf16_128(const __nv_bfloat16* x, const __nv_bfloat16* scale, __nv_bfloat16* out, int heads,
                 float threshold) {
    const size_t offset = size_t(blockIdx.x) * kHeadDim + threadIdx.x * kVec;
    float s[kVec];
    load_bf16x4(x + offset, s);
    if (scale != nullptr) {
        float sc[kVec];
        load_bf16x4(scale + (blockIdx.x % unsigned(heads)) * kHeadDim + threadIdx.x * kVec, sc);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            s[i] = __fmul_rn(s[i], sc[i]);
        }
    }
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
        acc = __fadd_rn(acc, __fmul_rn(s[i], s[i]));
    }
    const float factor = l2_clip_factor(warp_sum(acc), threshold);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
        s[i] = __fmul_rn(s[i], factor);
    }
    store_bf16x4(out + offset, s);
}

// L2 clip of each 16-wide BF16 head (the relative-position states). One thread
// per head, summing in order as MLX's `row_reduce_small` does. `scale` is
// `[heads, 16]`, or null for an unscaled clip.
extern "C" __global__ void __launch_bounds__(128)
l2_clip_bf16_16(const __nv_bfloat16* x, const __nv_bfloat16* scale, __nv_bfloat16* out, int heads,
                float threshold, unsigned total_heads) {
    constexpr int kDim = 16;
    const unsigned head = blockIdx.x * blockDim.x + threadIdx.x;
    if (head >= total_heads) {
        return;
    }
    float s[kDim];
#pragma unroll
    for (int i = 0; i < kDim; i += kVec) {
        float part[kVec];
        load_bf16x4(x + size_t(head) * kDim + i, part);
        float sc[kVec] = {1.f, 1.f, 1.f, 1.f};
        if (scale != nullptr) {
            load_bf16x4(scale + (head % unsigned(heads)) * kDim + i, sc);
        }
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            s[i + j] = __fmul_rn(part[j], sc[j]);
        }
    }
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < kDim; ++i) {
        acc = __fadd_rn(acc, __fmul_rn(s[i], s[i]));
    }
    const float factor = l2_clip_factor(acc, threshold);
#pragma unroll
    for (int i = 0; i < kDim; i += kVec) {
        float part[kVec];
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            part[j] = __fmul_rn(s[i + j], factor);
        }
        store_bf16x4(out + size_t(head) * kDim + i, part);
    }
}

// ---------------------------------------------------------------------------
// Fused decode kernel. It keeps the summation order of the separate kernels, so
// its results differ from theirs only where rsqrt rounds differently.
// ---------------------------------------------------------------------------

#include "conv_step.cuh"

namespace {

constexpr int kKvHeads = 8;
constexpr int kKvDims = kKvHeads * kHeadDim;
constexpr int kQHeads = 24;
constexpr int kRelDim = 16;
// Blocks of 4 warps, one head per warp and 4 consecutive elements per lane as in the
// separate kernels: keys, values and queries, then one block whose first 24 threads
// each clip one relative-position head.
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

// The `FullAttention` query scale for the row at `position`, as log_scale_bf16 computes it.
__device__ float log_scale_tau(uint32_t position, float alpha, float n_floor) {
    const float pos = float(position);
    const float ratio = fmaxf(__fdiv_rn(__fadd_rn(pos, 1.f), n_floor), 1.f);
    return __fadd_rn(1.f, __fmul_rn(alpha, __logf(ratio)));
}

// l2_clip_bf16_128's sum for one head: each lane adds its 4 rounded squares, then a
// warp_sum.
__device__ float l2_sum_128(const float (&v)[kVec]) {
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
        acc = __fadd_rn(acc, __fmul_rn(v[i], v[i]));
    }
    return warp_sum(acc);
}

}  // namespace

// Everything between attention's projections and its KV append for one row:
// - keys: short conv (static, or dynamic when k_dynamic is not null), then the L2 clip;
// - values: the same conv, then the unweighted RMS norm of each head;
// - queries and relative-position states: the scaled L2 clip, then, with log_scale set,
//   the `FullAttention` position scale.
// Each step rounds to BF16 where the separate kernels do.
//
// With kRows, the row is row `row` of a chunk: every per-row pointer is the chunk's,
// the convs read the chunk's earlier rows and leave the state alone, and the row sits
// at position `position`. Without it, the row is the only one and the convs update the
// state.
namespace {

template <bool kRows>
__device__ __forceinline__ void
attention_post_row(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
                   const __nv_bfloat16* __restrict__ k_weight, const __nv_bfloat16* __restrict__ v_weight,
                   const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
                   const float* __restrict__ k_static, const float* __restrict__ v_static,
                   float* k_state, float* v_state,
                   const __nv_bfloat16* q_raw, const __nv_bfloat16* __restrict__ q_scale,
                   const __nv_bfloat16* r_raw, const __nv_bfloat16* __restrict__ r_scale,
                   __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ v,
                   __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ r, int row,
                   uint32_t position, int log_scale, float alpha, float n_floor, float qk_threshold,
                   float rel_threshold, float eps) {
    if constexpr (kRows) {
        k += size_t(row) * kKvDims;
        v += size_t(row) * kKvDims;
        q_raw += size_t(row) * kQHeads * kHeadDim;
        q += size_t(row) * kQHeads * kHeadDim;
        r_raw += size_t(row) * kQHeads * kRelDim;
        r += size_t(row) * kQHeads * kRelDim;
        if (k_dynamic != nullptr) {
            k_dynamic += size_t(row) * kKvHeads * conv_step::kKernel;
            v_dynamic += size_t(row) * kKvHeads * conv_step::kKernel;
        }
    }
    const int b = blockIdx.x;
    const int head_in_block = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (b < kQBlock0) {
        const bool is_k = b < kVBlock0;
        const int head = (is_k ? b - kKBlock0 : b - kVBlock0) * kHeadsPerBlock + head_in_block;
        const int c0 = head * kHeadDim + lane * kVec;
        float* state = is_k ? k_state : v_state;
        const __nv_bfloat16* dynamic = is_k ? k_dynamic : v_dynamic;
        float y[kVec];
        if constexpr (kRows) {
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                const int c = c0 + i;
                float win[conv_step::kKernel];
                conv_step::load_window(is_k ? k_raw : v_raw, state, c, kKvDims, row, win);
                const __nv_bfloat16 conv =
                    dynamic != nullptr
                        ? conv_step::dynamic_conv_window(win, dynamic + head * conv_step::kKernel,
                                                         is_k ? k_static : v_static, c, kKvDims)
                        : conv_step::short_conv_window(win, is_k ? k_weight : v_weight, c);
                y[i] = __bfloat162float(conv);
            }
        } else {
            float x[kVec];
            load_bf16x4((is_k ? k_raw : v_raw) + c0, x);
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                const int c = c0 + i;
                const __nv_bfloat16 conv =
                    dynamic != nullptr
                        ? conv_step::dynamic_conv(x[i], dynamic + head * conv_step::kKernel,
                                                  is_k ? k_static : v_static, state, c, kKvDims)
                        : conv_step::short_conv(x[i], is_k ? k_weight : v_weight, state, c, kKvDims);
                y[i] = __bfloat162float(conv);
            }
        }
        if (is_k) {
            const float factor = l2_clip_factor(l2_sum_128(y), qk_threshold);
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                y[i] = __fmul_rn(y[i], factor);
            }
            store_bf16x4(k + c0, y);
        } else {
            const float scale = inv_rms_f32(warp_sum(fma_sum_squares(y)), kHeadDim, eps);
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                y[i] *= scale;
            }
            store_bf16x4(v + c0, y);
        }
        return;
    }
    const float tau = log_scale ? log_scale_tau(position, alpha, n_floor) : 1.f;
    // bf16(x * tau) as log_scale_bf16 does it, or x unchanged.
    const auto scaled = [&](float x) {
        return log_scale ? __bfloat162float(__float2bfloat16(__fmul_rn(x, tau))) : x;
    };
    if (b < kRBlock) {
        const int head = (b - kQBlock0) * kHeadsPerBlock + head_in_block;
        const int c0 = head * kHeadDim + lane * kVec;
        float s[kVec];
        float sc[kVec];
        load_bf16x4(q_raw + c0, s);
        load_bf16x4(q_scale + c0, sc);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            s[i] = __fmul_rn(s[i], sc[i]);
        }
        const float factor = l2_clip_factor(l2_sum_128(s), qk_threshold);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            s[i] = scaled(__bfloat162float(__float2bfloat16(__fmul_rn(s[i], factor))));
        }
        store_bf16x4(q + c0, s);
        return;
    }
    // Relative-position heads: one thread each, summing in order as l2_clip_bf16_16 does.
    const int head = threadIdx.x;
    if (head >= kQHeads) {
        return;
    }
    float s[kRelDim];
#pragma unroll
    for (int i = 0; i < kRelDim; i += kVec) {
        float part[kVec];
        float sc[kVec];
        load_bf16x4(r_raw + head * kRelDim + i, part);
        load_bf16x4(r_scale + head * kRelDim + i, sc);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            s[i + j] = __fmul_rn(part[j], sc[j]);
        }
    }
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < kRelDim; ++i) {
        acc = __fadd_rn(acc, __fmul_rn(s[i], s[i]));
    }
    const float factor = l2_clip_factor(acc, rel_threshold);
#pragma unroll
    for (int i = 0; i < kRelDim; i += kVec) {
        float part[kVec];
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            part[j] = scaled(__bfloat162float(__float2bfloat16(__fmul_rn(s[i + j], factor))));
        }
        store_bf16x4(r + head * kRelDim + i, part);
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kPostThreads)
attention_post_bf16(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
                    const __nv_bfloat16* __restrict__ k_weight, const __nv_bfloat16* __restrict__ v_weight,
                    const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
                    const float* __restrict__ k_static, const float* __restrict__ v_static,
                    float* k_state, float* v_state,
                    const __nv_bfloat16* q_raw, const __nv_bfloat16* __restrict__ q_scale,
                    const __nv_bfloat16* r_raw, const __nv_bfloat16* __restrict__ r_scale,
                    __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ v,
                    __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ r,
                    const uint32_t* position, int log_scale, float alpha, float n_floor,
                    float qk_threshold, float rel_threshold, float eps) {
    pdl_trigger();
    pdl_wait();
    attention_post_row<false>(k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static, v_static,
                              k_state, v_state, q_raw, q_scale, r_raw, r_scale, k, v, q, r, 0,
                              log_scale ? *position : 0u, log_scale, alpha, n_floor, qk_threshold,
                              rel_threshold, eps);
}

namespace {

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
    const int row = blockIdx.y;
    const int b = blockIdx.x;
    const int seq = states != nullptr ? row / rows_per_seq : 0;
    const int local = states != nullptr ? row % rows_per_seq : row;
    if (b >= kQBlock0) {
        pdl_trigger();
        pdl_wait();
        const float tau =
            log_scale ? log_scale_tau(positions != nullptr ? positions[seq] + uint32_t(local)
                                                           : *start + uint32_t(row),
                                      alpha, n_floor)
                      : 1.f;
        // bf16(x * tau) as log_scale_bf16 does it, or x unchanged.
        const auto scaled = [&](float x) {
            return log_scale ? __bfloat162float(__float2bfloat16(__fmul_rn(x, tau))) : x;
        };
        if (b > kRBlock) {
            // The relative bias of heads h0 .. h0 + kBiasHeads from their relative states,
            // which these blocks compute as the r block does. Thread t takes table columns
            // 4t.. and every 4 * kPostThreads further on.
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
                for (int k = 0; k < kRelDim; ++k) {
                    float v[kVec];
                    load_bf16x4(table + size_t(k) * extent + c, v);
#pragma unroll
                    for (int j = 0; j < kVec; ++j) {
                        t[j][k] = v[j];
                    }
                }
#pragma unroll
                for (int h = 0; h < kBiasHeads; ++h) {
                    float rv[kRelDim];
#pragma unroll
                    for (int k = 0; k < kRelDim; ++k) {
                        rv[k] = rel_s[h][k];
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
            // Queries: the scaled L2 clip of each head, one warp per head.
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
        // Relative-position heads: one thread each, summing in order as l2_clip_bf16_16 does.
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
    // Keys and values: short conv (static, or dynamic when k_dynamic is not null) of
    // rows row - 3 .. row, reaching into the conv state before the chunk, then the L2 clip
    // (keys) or the unweighted RMS norm of the head (values).
    const bool is_k = b < kVBlock0;
    const int head = (is_k ? b - kKBlock0 : b - kVBlock0) * kHeadsPerBlock + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int c0 = head * kHeadDim + lane * kVec;
    const __nv_bfloat16* x = is_k ? k_raw : v_raw;
    const float* state = states != nullptr ? reinterpret_cast<const float*>(states[size_t(seq) * 6 + (is_k ? 2 : 3)])
                         : is_k            ? k_state
                                           : v_state;
    // The row's place in its chunk: each batched sequence starts at seq * rows_per_seq.
    const int first = states != nullptr ? seq * rows_per_seq : 0;
    const __nv_bfloat16* dynamic = is_k ? k_dynamic : v_dynamic;
    const bool dyn = dynamic != nullptr;
    // Weights first. Static conv: 4 taps per channel. Dynamic conv: the static weights by
    // lag, [4, 1024].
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
    float win[conv_step::kKernel][kVec];
#pragma unroll
    for (int kk = 0; kk < conv_step::kKernel; ++kk) {
        const int t = row - first - (conv_step::kKernel - 1) + kk;
        if (t >= 0) {
            load_bf16x4(x + size_t(first + t) * kKvDims + c0, win[kk]);
        } else {
            load_f32x4(state + size_t(conv_step::kKernel - 1 + t) * kKvDims + c0, win[kk]);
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
            // dynamic_conv_window in conv_step.cuh.
#pragma unroll
            for (int lag = 0; lag < conv_step::kKernel; ++lag) {
                const float w = __fadd_rn(stat[lag][i], dw[lag]);
                acc = __fadd_rn(acc, __fmul_rn(win[conv_step::kKernel - 1 - lag][i], w));
            }
            out = __fdiv_rn(__fadd_rn(acc, win[conv_step::kKernel - 1][i]), conv_step::kDynamicDivisor);
        } else {
            // short_conv_window in conv_step.cuh.
#pragma unroll
            for (int kk = 0; kk < conv_step::kKernel; ++kk) {
                acc = __fadd_rn(acc, __fmul_rn(conv_step::round_bf16(win[kk][i]), taps[i][kk]));
            }
            out = __fdiv_rn(__fadd_rn(conv_step::round_bf16(acc), win[conv_step::kKernel - 1][i]),
                            conv_step::kShortDivisor);
        }
        y[i] = __bfloat162float(__float2bfloat16(out));
    }
    const size_t at = size_t(row) * kKvDims + c0;
    if (is_k) {
        const float factor = l2_clip_factor(l2_sum_128(y), qk_threshold);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            y[i] = __fmul_rn(y[i], factor);
        }
        if (kv_round_mode != 0) {
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                y[i] = __bfloat162float(__float2bfloat16(y[i]));
            }
            norm_round_nvfp4(y, kv_round_mode);
        }
        store_bf16x4(k + at, y);
    } else {
        const float scale = inv_rms_f32(warp_sum(fma_sum_squares(y)), kHeadDim, eps);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            y[i] *= scale;
        }
        if (kv_round_mode != 0) {
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                y[i] = __bfloat162float(__float2bfloat16(y[i]));
            }
            norm_round_nvfp4(y, kv_round_mode);
        }
        store_bf16x4(v + at, y);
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

}  // namespace

// Tiled prefill fast path for `attention_post_rows_bf16` (no `batch`, no legacy `bias`):
// each block handles `kPostTileRows` (8) consecutive rows, loading conv weights and L2-clip
// scales once per tile, carrying the 4-tap K/V conv window in registers (1.375x vs 4x reads),
// streaming dead inputs with `__ldcs` so `q`/`k`/`v`/`r` stay pinned in L2, and running 4
// warps in parallel on the R block (96/128 threads active instead of 24/128). Bit-exact
// with `attention_post_rows_bf16`. Grid: (kPostBlocks, ceil(rows / 8), 1), 128 threads.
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
                               float qk_threshold, float rel_threshold, float eps, int rows) {
    const int b = blockIdx.x;
    const int r0 = int(blockIdx.y) * kPostTileRows;
    const int r_end = min(r0 + kPostTileRows, rows);
    if (b >= kQBlock0) {
        if (b < kRBlock) {
            // Queries: load read-only q_scale once before pdl_wait(), then process tile rows.
            const int head = (b - kQBlock0) * kHeadsPerBlock + (threadIdx.x >> 5);
            const int lane = threadIdx.x & 31;
            const int col = head * kHeadDim + lane * kVec;
            float sc[kVec];
            load_bf16x4(q_scale + col, sc);
            pdl_trigger();
            if (rows > 0) {
                pdl_wait();
            }
            const uint32_t start_pos = log_scale ? *start : 0u;
            for (int row = r0; row < r_end; ++row) {
                const float tau = log_scale ? log_scale_tau(start_pos + uint32_t(row), alpha, n_floor) : 1.f;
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
        // Relative-position heads: 1 warp per row (4 rows in parallel, 24 active lanes/warp).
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
        if (rows > 0) {
            pdl_wait();
        }
        if (head >= kQHeads) {
            return;
        }
        const uint32_t start_pos = log_scale ? *start : 0u;
        for (int dr = w; dr < r_end - r0; dr += 4) {
            const int row = r0 + dr;
            const float tau = log_scale ? log_scale_tau(start_pos + uint32_t(row), alpha, n_floor) : 1.f;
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

    // Keys and values: load weights once before pdl_wait(), then carry the 4-tap window
    // in registers across the tile's rows. Separate `dyn` / static paths keep register
    // pressure low (~48 regs vs 77) for higher SM occupancy.
    constexpr int kOld = conv_step::kKernel - 1;
    const bool is_k = b < kVBlock0;
    const int head = (is_k ? b - kKBlock0 : b - kVBlock0) * kHeadsPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int c0 = head * kHeadDim + lane * kVec;
    const __nv_bfloat16* x = is_k ? k_raw : v_raw;
    const float* state = is_k ? k_state : v_state;
    const __nv_bfloat16* dynamic = is_k ? k_dynamic : v_dynamic;
    const int halo_start = r0 + kPostTileRows - kOld;

    auto finish_kv_row = [&](int row, float (&y)[kVec]) {
        const size_t at = size_t(row) * kKvDims + c0;
        if (is_k) {
            const float factor = l2_clip_factor(l2_sum_128(y), qk_threshold);
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                y[i] = __fmul_rn(y[i], factor);
            }
            store_bf16x4(k + at, y);
        } else {
            const float scale = inv_rms_f32(warp_sum(fma_sum_squares(y)), kHeadDim, eps);
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                y[i] *= scale;
            }
            store_bf16x4(v + at, y);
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
        if (rows > 0) {
            pdl_wait();
        }
        float win[conv_step::kKernel][kVec];
#pragma unroll
        for (int kk = 0; kk < kOld; ++kk) {
            const int t = r0 - kOld + kk;
            if (t >= 0) {
                load_bf16x4_cs(x + size_t(t) * kKvDims + c0, win[kk]);
            } else {
                load_f32x4(state + size_t(kOld + t) * kKvDims + c0, win[kk]);
            }
        }
        for (int row = r0; row < r_end; ++row) {
            if (row < halo_start) {
                load_bf16x4_cs(x + size_t(row) * kKvDims + c0, win[kOld]);
            } else {
                load_bf16x4(x + size_t(row) * kKvDims + c0, win[kOld]);
            }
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
            finish_kv_row(row, y);
        }
    } else {
        float taps[kVec][conv_step::kKernel];
        const __nv_bfloat16* w = is_k ? k_weight : v_weight;
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            load_bf16x4(w + size_t(c0 + i) * conv_step::kKernel, taps[i]);
        }
        pdl_trigger();
        if (rows > 0) {
            pdl_wait();
        }
        float win[conv_step::kKernel][kVec];
#pragma unroll
        for (int kk = 0; kk < kOld; ++kk) {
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
        for (int row = r0; row < r_end; ++row) {
            if (row < halo_start) {
                load_bf16x4_cs(x + size_t(row) * kKvDims + c0, win[kOld]);
            } else {
                load_bf16x4(x + size_t(row) * kKvDims + c0, win[kOld]);
            }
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
            finish_kv_row(row, y);
        }
    }
}

// Batched verify tiled form of `attention_post_rows_bf16` for `rows_per_seq` in `2..=8`:
// one block per `(b, seq)` processes all `rows_per_seq` consecutive rows of sequence `seq`,
// loading conv weights, L2-clip scales, and the relative bias table ONCE per sequence,
// carrying the 4-tap K/V conv window in registers, and running 4 warps in parallel on `kRBlock`.
// 0-ULP bit-for-bit identical to `attention_post_rows_bf16`.
// Grid: (kPostBlocks + (table ? kBiasBlocks : 0), seqs, 1), 128 threads.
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
                                     const uint32_t* positions, int rows_per_seq) {
    const int b = blockIdx.x;
    const int seq = blockIdx.y;
    const int r0 = seq * rows_per_seq;
    if (b >= kQBlock0) {
        if (b > kRBlock) {
            __shared__ __align__(16) float rel_s[kPostTileRows][kBiasHeads][kRelDim];
            const int h0 = (b - kRBlock - 1) * kBiasHeads;
            pdl_trigger();
            if (rows_per_seq > 0) {
                pdl_wait();
            }
            const uint32_t start_pos = log_scale ? positions[seq] : 0u;
            if (int(threadIdx.x) < rows_per_seq * kBiasHeads) {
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
                for (int dr = 0; dr < rows_per_seq; ++dr) {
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
        if (b < kRBlock) {
            const int head = (b - kQBlock0) * kHeadsPerBlock + (threadIdx.x >> 5);
            const int lane = threadIdx.x & 31;
            const int col = head * kHeadDim + lane * kVec;
            float sc[kVec];
            load_bf16x4(q_scale + col, sc);
            pdl_trigger();
            if (rows_per_seq > 0) {
                pdl_wait();
            }
            const uint32_t start_pos = log_scale ? positions[seq] : 0u;
            for (int dr = 0; dr < rows_per_seq; ++dr) {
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
        if (rows_per_seq > 0) {
            pdl_wait();
        }
        if (head >= kQHeads) {
            return;
        }
        const uint32_t start_pos = log_scale ? positions[seq] : 0u;
        for (int dr = w; dr < rows_per_seq; dr += 4) {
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

    auto finish_kv_row = [&](int row, float (&y)[kVec]) {
        const size_t at = size_t(row) * kKvDims + c0;
        if (is_k) {
            const float factor = l2_clip_factor(l2_sum_128(y), qk_threshold);
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                y[i] = __fmul_rn(y[i], factor);
            }
            store_bf16x4(k + at, y);
        } else {
            const float scale = inv_rms_f32(warp_sum(fma_sum_squares(y)), kHeadDim, eps);
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                y[i] *= scale;
            }
            store_bf16x4(v + at, y);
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
        if (rows_per_seq > 0) {
            pdl_wait();
        }
        const float* state = reinterpret_cast<const float*>(states[size_t(seq) * 6 + (is_k ? 2 : 3)]);
        float win[conv_step::kKernel][kVec];
#pragma unroll
        for (int kk = 0; kk < kOld; ++kk) {
            load_f32x4(state + size_t(kk) * kKvDims + c0, win[kk]);
        }
        for (int dr = 0; dr < rows_per_seq; ++dr) {
            const int row = r0 + dr;
            load_bf16x4(x + size_t(row) * kKvDims + c0, win[kOld]);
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
            finish_kv_row(row, y);
        }
    } else {
        float taps[kVec][conv_step::kKernel];
        const __nv_bfloat16* w = is_k ? k_weight : v_weight;
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            load_bf16x4(w + size_t(c0 + i) * conv_step::kKernel, taps[i]);
        }
        pdl_trigger();
        if (rows_per_seq > 0) {
            pdl_wait();
        }
        const float* state = reinterpret_cast<const float*>(states[size_t(seq) * 6 + (is_k ? 2 : 3)]);
        float win[conv_step::kKernel][kVec];
#pragma unroll
        for (int kk = 0; kk < kOld; ++kk) {
            load_f32x4(state + size_t(kk) * kKvDims + c0, win[kk]);
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                win[kk][i] = conv_step::round_bf16(win[kk][i]);
            }
        }
        for (int dr = 0; dr < rows_per_seq; ++dr) {
            const int row = r0 + dr;
            load_bf16x4(x + size_t(row) * kKvDims + c0, win[kOld]);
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
            finish_kv_row(row, y);
        }
    }
}

// Ragged packed multi-slice form of `attention_post_rows_bf16`: runs across all `m`
// packed rows (`gridDim.y = m`) belonging to `num_slices` variable-length slices in one
// launch. Each row finds its slice in `slices` (sorted by `row_start`), computes its
// causal K/V conv window strictly within its own slice (reaching into that slice's K/V
// conv state in `states[sl.state_idx * 6 + {2,3}]` before `sl.row_start`), and applies
// FullAttention log scaling at position `sl.kv_start + (row - sl.row_start)`.
// Every value rounds bit-for-bit identically to per-slice `attention_post_rows_bf16`.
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
                                const PackedSlice* slices, int num_slices) {
    const int row = blockIdx.y;
    const int b = blockIdx.x;
    if (b >= kQBlock0) {
        pdl_trigger();
        pdl_wait();
        float tau = 1.f;
        if (log_scale) {
            const int si = find_packed_slice(slices, num_slices, uint32_t(row));
            const PackedSlice sl = slices[si];
            tau = log_scale_tau(sl.kv_start + uint32_t(row) - sl.row_start, alpha, n_floor);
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
                    float vals[kVec];
                    load_bf16x4(table + size_t(kk) * extent + c, vals);
#pragma unroll
                    for (int j = 0; j < kVec; ++j) {
                        t[j][kk] = vals[j];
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
    const int si = find_packed_slice(slices, num_slices, uint32_t(row));
    const PackedSlice sl = slices[si];
    const int first = int(sl.row_start);
    const float* state = reinterpret_cast<const float*>(states[size_t(sl.state_idx) * 6 + (is_k ? 2 : 3)]);
    float win[conv_step::kKernel][kVec];
#pragma unroll
    for (int kk = 0; kk < conv_step::kKernel; ++kk) {
        const int t = row - first - (conv_step::kKernel - 1) + kk;
        if (t >= 0) {
            load_bf16x4(x + size_t(first + t) * kKvDims + c0, win[kk]);
        } else {
            load_f32x4(state + size_t(conv_step::kKernel - 1 + t) * kKvDims + c0, win[kk]);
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
    const size_t at = size_t(row) * kKvDims + c0;
    if (is_k) {
        const float factor = l2_clip_factor(l2_sum_128(y), qk_threshold);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            y[i] = __fmul_rn(y[i], factor);
        }
        store_bf16x4(k + at, y);
    } else {
        const float scale = inv_rms_f32(warp_sum(fma_sum_squares(y)), kHeadDim, eps);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            y[i] *= scale;
        }
        store_bf16x4(v + at, y);
    }
}

// Tree-verify variant of attention_post_rows_bf16: each row `row` (blockIdx.y) sits at
// sequence position `*start + depth[row]` (for full-attention log scaling) and convolves
// its key and value windows from its 4 tree ancestors `conv_anc[row * 4 + 0..4]` (oldest
// first; negative values index `state[3 + anc]`). Leaves `k_state` and `v_state` intact;
// `conv_commit_tree` in spec.cu commits the winning branch after acceptance.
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
                              const int* conv_anc, const uint32_t* depth) {
    const int row = blockIdx.y;
    const int b = blockIdx.x;
    if (b >= kQBlock0) {
        pdl_trigger();
        pdl_wait();
        const float tau = log_scale ? log_scale_tau(*start + depth[row], alpha, n_floor) : 1.f;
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
    const float* state = is_k ? k_state : v_state;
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
    float win[conv_step::kKernel][kVec];
#pragma unroll
    for (int kk = 0; kk < conv_step::kKernel; ++kk) {
        const int anc = conv_anc[row * conv_step::kKernel + kk];
        if (anc >= 0) {
            load_bf16x4(x + size_t(anc) * kKvDims + c0, win[kk]);
        } else {
            load_f32x4(state + size_t(conv_step::kKernel - 1 + anc) * kKvDims + c0, win[kk]);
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
    const size_t at = size_t(row) * kKvDims + c0;
    if (is_k) {
        const float factor = l2_clip_factor(l2_sum_128(y), qk_threshold);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            y[i] = __fmul_rn(y[i], factor);
        }
        store_bf16x4(k + at, y);
    } else {
        const float scale = inv_rms_f32(warp_sum(fma_sum_squares(y)), kHeadDim, eps);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            y[i] *= scale;
        }
        store_bf16x4(v + at, y);
    }
}
