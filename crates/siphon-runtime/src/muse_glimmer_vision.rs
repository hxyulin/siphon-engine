//! Native NVIDIA CUDA vision encoder for Meta Muse Glimmer 1.5 (`50`-layer ViT + `2x2`
//! channel-major pixel-shuffle + 2-layer GELU `vision_adapter` + `vision_projection` +
//! weightless `perception_emb_norm`).
//!
//! Keeps quantized ModelOpt weights compact in VRAM (~1.73 GiB total: MXFP8 block-32 E8M0 for
//! attention projections and `mlp.fc2`, W4A16 NVFP4 block-16 for `mlp.fc1`, BF16 for patch
//! embedder, position table, norms, adapter, and projection) and dequantizes per-layer on GPU
//! into a single 27.5 MiB BF16 scratch buffer before running Tensor-Core BF16 GEMM (`cuBLASLt`
//! with canonical Laminar `laminar_gemm_bf16` fallback).
//!
//! Custom elementwise, dequantization, LayerNorm, 2D axial RoPE, FlashAttention-style variable-
//! length bidirectional attention (`head_dim = 96`), pixel-shuffle, and weightless RMSNorm
//! kernels are header-free CUDA C compiled once on demand via NVRTC (`cudarc::nvrtc`).

use std::{path::Path, sync::Arc, time::Instant};

use anyhow::{Context as _, Result, ensure};
use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr as _,
        DevicePtrMut as _, LaunchConfig, sys::CUdevice_attribute,
    },
    nvrtc::{CompileError, CompileOptions, compile_ptx_with_opts},
};
use half::bf16;
use safetensors::Dtype;
use siphon::{
    Checkpoint,
    muse_glimmer::{MG_VIT_MLP_CHUNK_PATCHES, muse_glimmer_vision_worst_case_scratch_bytes},
    muse_glimmer_vision::{
        MuseGlimmerPreparedImage, MuseGlimmerVisionConfig, compute_pos_interp_taps,
        compute_rope_cos_sin, compute_window_order,
    },
    vision::PreparedImage,
};

/// Maximum patches (and merged tokens) processed per chunk through the wide MLP / projection scratch.
pub const VIT_MLP_CHUNK_PATCHES: usize = MG_VIT_MLP_CHUNK_PATCHES;

use crate::{
    Gpu,
    gpu::KernelArgs,
    nvfp4_host::{parse_bf16_bytes, parse_nvfp4_slices},
    ops::cublaslt::CublasLt,
};

/// Header-free CUDA C kernels for Muse Glimmer 1.5 vision encoding (compiled via NVRTC).
const MG_VISION_CUDA_SRC: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t bias = 0x7fffu + lsb;
    return (uint16_t)((bits + bias) >> 16);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t u) {
    uint32_t sign = (u >> 7) & 1u;
    uint32_t exp = (u >> 3) & 0x0fu;
    uint32_t mant = u & 0x07u;
    float val;
    if (exp == 0u) {
        val = (float)mant * (1.0f / 512.0f);
    } else if (exp == 15u && mant == 7u) {
        val = 0.0f;
    } else {
        uint32_t fbits = ((exp + 120u) << 23) | (mant << 20);
        val = __uint_as_float(fbits);
    }
    return sign ? -val : val;
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t u) {
    if (u == 255u) return 0.0f;
    if (u == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(((uint32_t)u) << 23);
}

__device__ __forceinline__ float fp4_e2m1_to_f32(uint8_t nibble) {
    static const float LUT[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nibble & 0x0fu];
}

// Dequantizes MXFP8 [rows, cols] (F8_E4M3 weights, U8 E8M0 scale per 32 weights) -> BF16.
// Each thread processes 8 consecutive weights inside a single 32-element scale block.
extern "C" __global__ void siphon_vis_dequant_mxfp8_to_bf16(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ scale_inv,
    uint16_t* __restrict__ out_bf16,
    uint32_t rows,
    uint32_t cols
) {
    uint32_t cols8 = cols >> 3;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = rows * cols8;
    if (tid >= total) return;

    uint32_t r = tid / cols8;
    uint32_t c8 = tid - r * cols8;
    uint32_t c0 = c8 << 3;
    uint32_t scale_cols = cols >> 5;
    float s = e8m0_to_f32(scale_inv[(size_t)r * scale_cols + (c0 >> 5)]);

    size_t base = (size_t)r * cols + c0;
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        out_bf16[base + i] = f32_to_bf16(fp8_e4m3_to_f32(w_fp8[base + i]) * s);
    }
}

// Dequantizes NVFP4 [rows, cols] (packed U8 [rows, cols/2], F8_E4M3 scale [rows, cols/16], F32 gs2) -> BF16.
// Each thread processes one 16-element NVFP4 block.
extern "C" __global__ void siphon_vis_dequant_nvfp4_to_bf16(
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ scale_fp8,
    float gs2,
    uint16_t* __restrict__ out_bf16,
    uint32_t rows,
    uint32_t cols
) {
    uint32_t blocks_per_row = cols >> 4;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = rows * blocks_per_row;
    if (tid >= total) return;

    uint32_t r = tid / blocks_per_row;
    uint32_t blk = tid - r * blocks_per_row;
    float s = fp8_e4m3_to_f32(scale_fp8[(size_t)r * blocks_per_row + blk]) * gs2;

    size_t in_base = (size_t)r * (cols >> 1) + (size_t)blk * 8;
    size_t out_base = (size_t)r * cols + (size_t)blk * 16;
    #pragma unroll
    for (uint32_t b = 0; b < 8; ++b) {
        uint8_t byte = w_packed[in_base + b];
        out_bf16[out_base + 2 * b]     = f32_to_bf16(fp4_e2m1_to_f32(byte & 0x0fu) * s);
        out_bf16[out_base + 2 * b + 1] = f32_to_bf16(fp4_e2m1_to_f32(byte >> 4) * s);
    }
}

// Adds 4-tap bilinear interpolated position embeddings to patch embeddings in-place.
extern "C" __global__ void siphon_vis_add_pos_embed_bf16(
    uint16_t* __restrict__ emb,
    const uint16_t* __restrict__ pos_table,
    const uint32_t* __restrict__ interp_idx,
    const float* __restrict__ interp_w,
    uint32_t n_patches,
    uint32_t dim
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = n_patches * dim;
    if (tid >= total) return;

    uint32_t p = tid / dim;
    uint32_t d = tid - p * dim;
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t t = 0; t < 4; ++t) {
        uint32_t idx = interp_idx[p * 4 + t];
        float w = interp_w[p * 4 + t];
        acc += w * bf16_to_f32(pos_table[(size_t)idx * dim + d]);
    }
    float pe = bf16_to_f32(f32_to_bf16(acc));
    float e = bf16_to_f32(emb[tid]);
    emb[tid] = f32_to_bf16(e + pe);
}

// Standard LayerNorm over [rows, dim] in F32 with BF16 input/weight/bias/output.
// Launch with grid=(rows, 1, 1), block=(256, 1, 1).
extern "C" __global__ void siphon_vis_layernorm_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ out,
    uint32_t dim,
    float eps
) {
    uint32_t row = blockIdx.x;
    const uint16_t* x_row = x + (size_t)row * dim;
    uint16_t* out_row = out + (size_t)row * dim;

    __shared__ float s_sum[256];
    __shared__ float s_sq[256];

    float sum = 0.0f;
    for (uint32_t d = threadIdx.x; d < dim; d += 256) {
        sum += bf16_to_f32(x_row[d]);
    }
    s_sum[threadIdx.x] = sum;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        __syncthreads();
    }
    float mean = s_sum[0] / (float)dim;

    float sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < dim; d += 256) {
        float diff = bf16_to_f32(x_row[d]) - mean;
        sq += diff * diff;
    }
    s_sq[threadIdx.x] = sq;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_sq[threadIdx.x] += s_sq[threadIdx.x + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(s_sq[0] / (float)dim + eps);

    for (uint32_t d = threadIdx.x; d < dim; d += 256) {
        float norm = (bf16_to_f32(x_row[d]) - mean) * inv_std;
        float y = norm * bf16_to_f32(weight[d]) + bf16_to_f32(bias[d]);
        out_row[d] = f32_to_bf16(y);
    }
}

// Row gather: dst[r, d] = src[idx[r], d].
extern "C" __global__ void siphon_vis_permute_rows_bf16(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    const uint32_t* __restrict__ idx,
    uint32_t rows,
    uint32_t dim
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = rows * dim;
    if (tid >= total) return;
    uint32_t r = tid / dim;
    uint32_t d = tid - r * dim;
    dst[tid] = src[(size_t)idx[r] * dim + d];
}

// In-place broadcast bias add: x[r, c] += bias[c].
extern "C" __global__ void siphon_vis_add_bias_bf16(
    uint16_t* __restrict__ x,
    const uint16_t* __restrict__ bias,
    uint32_t rows,
    uint32_t cols
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = rows * cols;
    if (tid >= total) return;
    uint32_t c = tid % cols;
    x[tid] = f32_to_bf16(bf16_to_f32(x[tid]) + bf16_to_f32(bias[c]));
}

// In-place optional bias add + exact erf GELU.
extern "C" __global__ void siphon_vis_add_bias_gelu_bf16(
    uint16_t* __restrict__ x,
    const uint16_t* __restrict__ bias,
    uint32_t rows,
    uint32_t cols
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = rows * cols;
    if (tid >= total) return;
    float v = bf16_to_f32(x[tid]);
    if (bias != 0) {
        v = bf16_to_f32(f32_to_bf16(v + bf16_to_f32(bias[tid % cols])));
    }
    float y = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    x[tid] = f32_to_bf16(y);
}

// In-place fused bias + residual add: residual += bf16(delta + bias).
extern "C" __global__ void siphon_vis_add_bias_residual_bf16(
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ bias,
    uint32_t rows,
    uint32_t cols
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = rows * cols;
    if (tid >= total) return;
    float d = bf16_to_f32(delta[tid]);
    if (bias != 0) {
        d = bf16_to_f32(f32_to_bf16(d + bf16_to_f32(bias[tid % cols])));
    }
    residual[tid] = f32_to_bf16(bf16_to_f32(residual[tid]) + d);
}

// Applies 2D axial RoPE (rotate_half over full head_dim) to Q and K in-place.
// Q, K layout: [n_patches, num_heads, head_dim]; cos_half, sin_half: [n_patches, head_dim/2].
extern "C" __global__ void siphon_vis_rope_qk_bf16(
    uint16_t* __restrict__ q,
    uint16_t* __restrict__ k,
    const float* __restrict__ cos_half,
    const float* __restrict__ sin_half,
    uint32_t n_patches,
    uint32_t num_heads,
    uint32_t head_dim
) {
    uint32_t half_d = head_dim >> 1;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = n_patches * num_heads * half_d;
    if (tid >= total) return;

    uint32_t d = tid % half_d;
    uint32_t tmp = tid / half_d;
    uint32_t h = tmp % num_heads;
    uint32_t p = tmp / num_heads;

    float c = cos_half[(size_t)p * half_d + d];
    float s = sin_half[(size_t)p * half_d + d];

    size_t base = ((size_t)p * num_heads + h) * head_dim;
    float q0 = bf16_to_f32(q[base + d]);
    float q1 = bf16_to_f32(q[base + d + half_d]);
    q[base + d]          = f32_to_bf16(q0 * c - q1 * s);
    q[base + d + half_d] = f32_to_bf16(q1 * c + q0 * s);

    float k0 = bf16_to_f32(k[base + d]);
    float k1 = bf16_to_f32(k[base + d + half_d]);
    k[base + d]          = f32_to_bf16(k0 * c - k1 * s);
    k[base + d + half_d] = f32_to_bf16(k1 * c + k0 * s);
}

// FlashAttention-style tiled bidirectional varlen attention for head_dim <= 128 (96 for Muse Glimmer).
// Grid: (num_tiles, num_heads, 1), Block: (256, 1, 1) (8 warps, 1 warp per query row).
// Dynamic shared memory: 2 * 32 * head_dim * sizeof(uint16_t) bytes.
// tiles[tile_idx * 4 + {0,1,2,3}] = {q_start, q_end, kv_start, kv_end}.
extern "C" __global__ void siphon_vis_varlen_attn_bf16(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    uint16_t* __restrict__ out,
    const uint32_t* __restrict__ tiles,
    uint32_t num_heads,
    uint32_t head_dim,
    float scale
) {
    extern __shared__ uint16_t smem[];
    uint16_t* s_k = smem;
    uint16_t* s_v = smem + 32 * head_dim;
    __shared__ float s_scores[8][32];

    uint32_t tile_idx = blockIdx.x;
    uint32_t head = blockIdx.y;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    uint32_t q_start  = tiles[tile_idx * 4 + 0];
    uint32_t q_end    = tiles[tile_idx * 4 + 1];
    uint32_t kv_start = tiles[tile_idx * 4 + 2];
    uint32_t kv_end   = tiles[tile_idx * 4 + 3];

    uint32_t q_row = q_start + warp_id;
    uint32_t stride = num_heads * head_dim;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (q_row < q_end) {
        size_t q_base = (size_t)q_row * stride + (size_t)head * head_dim;
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            uint32_t d = lane + i * 32;
            if (d < head_dim) q_reg[i] = bf16_to_f32(q[q_base + d]);
        }
    }

    float m_prev = -1e38f;
    float l_acc = 0.0f;

    for (uint32_t kv_base = kv_start; kv_base < kv_end; kv_base += 32) {
        uint32_t tlen = (kv_end - kv_base < 32) ? (kv_end - kv_base) : 32;
        uint32_t total_elems = tlen * head_dim;
        for (uint32_t idx = threadIdx.x; idx < total_elems; idx += 256) {
            uint32_t r = idx / head_dim;
            uint32_t d = idx - r * head_dim;
            size_t g_off = (size_t)(kv_base + r) * stride + (size_t)head * head_dim + d;
            s_k[idx] = k[g_off];
            s_v[idx] = v[g_off];
        }
        __syncthreads();

        if (q_row < q_end) {
            float m_tile = -1e38f;
            for (uint32_t j = 0; j < tlen; ++j) {
                const uint16_t* kj = s_k + j * head_dim;
                float dot = 0.0f;
                #pragma unroll
                for (uint32_t i = 0; i < 4; ++i) {
                    uint32_t d = lane + i * 32;
                    if (d < head_dim) dot += q_reg[i] * bf16_to_f32(kj[d]);
                }
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, mask);
                }
                float sc = dot * scale;
                if (lane == 0) s_scores[warp_id][j] = sc;
                if (sc > m_tile) m_tile = sc;
            }
            __syncwarp();

            float m_new = (m_prev > m_tile) ? m_prev : m_tile;
            float alpha = (m_prev == -1e38f) ? 0.0f : expf(m_prev - m_new);
            l_acc *= alpha;
            #pragma unroll
            for (uint32_t i = 0; i < 4; ++i) o_reg[i] *= alpha;

            for (uint32_t j = 0; j < tlen; ++j) {
                float p = expf(s_scores[warp_id][j] - m_new);
                l_acc += p;
                const uint16_t* vj = s_v + j * head_dim;
                #pragma unroll
                for (uint32_t i = 0; i < 4; ++i) {
                    uint32_t d = lane + i * 32;
                    if (d < head_dim) o_reg[i] += p * bf16_to_f32(vj[d]);
                }
            }
            m_prev = m_new;
        }
        __syncthreads();
    }

    if (q_row < q_end) {
        float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
        size_t o_base = (size_t)q_row * stride + (size_t)head * head_dim;
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            uint32_t d = lane + i * 32;
            if (d < head_dim) out[o_base + d] = f32_to_bf16(o_reg[i] * inv_l);
        }
    }
}

// 2x2 pixel-shuffle matching MuseGlimmerVisionModel.pixel_shuffle:
//   hidden_states[shuffle_index].view(-1, 4, dim).permute(0, 2, 1).reshape(-1, dim * 4)
// i.e. dst[tok, d * 4 + m] = src[((bh*2 + m/2) * grid_w + (bw*2 + m%2)), d].
extern "C" __global__ void siphon_vis_pixel_shuffle_bf16(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t dim
) {
    uint32_t bh_max = grid_h >> 1;
    uint32_t bw_max = grid_w >> 1;
    uint32_t tokens = bh_max * bw_max;
    uint32_t out_dim = dim << 2;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = tokens * out_dim;
    if (tid >= total) return;

    uint32_t tok = tid / out_dim;
    uint32_t od = tid - tok * out_dim;
    uint32_t d = od >> 2;
    uint32_t m = od & 3u;

    uint32_t bh = tok / bw_max;
    uint32_t bw = tok - bh * bw_max;
    uint32_t mh = m >> 1;
    uint32_t mw = m & 1u;
    uint32_t src_patch = (bh * 2 + mh) * grid_w + (bw * 2 + mw);
    dst[tid] = src[(size_t)src_patch * dim + d];
}

// Weightless RMSNorm (MuseGlimmerRMSNorm(with_scale=False)) for perception_emb_norm.
// Launch with grid=(rows, 1, 1), block=(256, 1, 1).
extern "C" __global__ void siphon_vis_rmsnorm_weightless_bf16(
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ out,
    uint32_t dim,
    float eps
) {
    uint32_t row = blockIdx.x;
    const uint16_t* x_row = x + (size_t)row * dim;
    uint16_t* out_row = out + (size_t)row * dim;

    __shared__ float s_sq[256];
    float sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < dim; d += 256) {
        float v = bf16_to_f32(x_row[d]);
        sq += v * v;
    }
    s_sq[threadIdx.x] = sq;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_sq[threadIdx.x] += s_sq[threadIdx.x + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_sq[0] / (float)dim + eps);
    for (uint32_t d = threadIdx.x; d < dim; d += 256) {
        out_row[d] = f32_to_bf16(bf16_to_f32(x_row[d]) * inv_rms);
    }
}
"#;

struct VisionKernels {
    _module: Arc<CudaModule>,
    dequant_mxfp8: CudaFunction,
    dequant_nvfp4: CudaFunction,
    add_pos_embed: CudaFunction,
    layernorm: CudaFunction,
    permute_rows: CudaFunction,
    add_bias: CudaFunction,
    add_bias_gelu: CudaFunction,
    add_bias_residual: CudaFunction,
    rope_qk: CudaFunction,
    varlen_attn: CudaFunction,
    pixel_shuffle: CudaFunction,
    rmsnorm_weightless: CudaFunction,
}

impl VisionKernels {
    fn compile(ctx: &Arc<CudaContext>) -> Result<Self> {
        let major = ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .context("reading CUDA compute capability major")?;
        let minor = ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .context("reading CUDA compute capability minor")?;
        let arch_opt = format!("--gpu-architecture=compute_{major}{minor}");
        let opts = CompileOptions {
            options: vec![arch_opt],
            name: Some("muse_glimmer_vision.cu".to_owned()),
            ..CompileOptions::default()
        };
        let ptx = compile_ptx_with_opts(MG_VISION_CUDA_SRC, opts).map_err(|err| match err {
            CompileError::CompileError {
                nvrtc,
                options,
                log,
            } => anyhow::anyhow!(
                "NVRTC failed compiling muse_glimmer_vision.cu ({nvrtc:?}, opts={options:?}):\n{}",
                log.to_string_lossy()
            ),
            other => anyhow::anyhow!("NVRTC failed compiling muse_glimmer_vision.cu: {other}"),
        })?;
        let module = ctx
            .load_module(ptx)
            .context("loading compiled muse_glimmer_vision PTX module")?;
        let f = |name: &str| {
            module
                .load_function(name)
                .with_context(|| format!("loading CUDA function {name}"))
        };
        Ok(Self {
            dequant_mxfp8: f("siphon_vis_dequant_mxfp8_to_bf16")?,
            dequant_nvfp4: f("siphon_vis_dequant_nvfp4_to_bf16")?,
            add_pos_embed: f("siphon_vis_add_pos_embed_bf16")?,
            layernorm: f("siphon_vis_layernorm_bf16")?,
            permute_rows: f("siphon_vis_permute_rows_bf16")?,
            add_bias: f("siphon_vis_add_bias_bf16")?,
            add_bias_gelu: f("siphon_vis_add_bias_gelu_bf16")?,
            add_bias_residual: f("siphon_vis_add_bias_residual_bf16")?,
            rope_qk: f("siphon_vis_rope_qk_bf16")?,
            varlen_attn: f("siphon_vis_varlen_attn_bf16")?,
            pixel_shuffle: f("siphon_vis_pixel_shuffle_bf16")?,
            rmsnorm_weightless: f("siphon_vis_rmsnorm_weightless_bf16")?,
            _module: module,
        })
    }
}

enum VisionLinearWeight {
    Bf16 {
        w: CudaSlice<bf16>,
        out_dim: usize,
        in_dim: usize,
    },
    Mxfp8 {
        w_fp8: CudaSlice<u8>,
        scale_inv: CudaSlice<u8>,
        out_dim: usize,
        in_dim: usize,
    },
    Nvfp4 {
        w_packed: CudaSlice<u8>,
        scale_fp8: CudaSlice<u8>,
        gs2: f32,
        out_dim: usize,
        in_dim: usize,
    },
}

impl VisionLinearWeight {
    const fn dims(&self) -> (usize, usize) {
        match self {
            Self::Bf16 {
                out_dim, in_dim, ..
            }
            | Self::Mxfp8 {
                out_dim, in_dim, ..
            }
            | Self::Nvfp4 {
                out_dim, in_dim, ..
            } => (*out_dim, *in_dim),
        }
    }

    const fn dequant_elems(&self) -> usize {
        match self {
            Self::Bf16 { .. } => 0,
            Self::Mxfp8 {
                out_dim, in_dim, ..
            }
            | Self::Nvfp4 {
                out_dim, in_dim, ..
            } => *out_dim * *in_dim,
        }
    }

    fn byte_len(&self) -> usize {
        match self {
            Self::Bf16 { w, .. } => w.len() * 2,
            Self::Mxfp8 {
                w_fp8, scale_inv, ..
            } => w_fp8.len() + scale_inv.len(),
            Self::Nvfp4 {
                w_packed,
                scale_fp8,
                ..
            } => w_packed.len() + scale_fp8.len(),
        }
    }
}

struct VisionLayerWeights {
    norm1_w: CudaSlice<bf16>,
    norm1_b: CudaSlice<bf16>,
    norm2_w: CudaSlice<bf16>,
    norm2_b: CudaSlice<bf16>,
    q_proj: VisionLinearWeight,
    q_bias: CudaSlice<bf16>,
    k_proj: VisionLinearWeight,
    k_bias: CudaSlice<bf16>,
    v_proj: VisionLinearWeight,
    v_bias: CudaSlice<bf16>,
    proj: VisionLinearWeight,
    proj_bias: CudaSlice<bf16>,
    fc1: VisionLinearWeight,
    fc1_bias: CudaSlice<bf16>,
    fc2: VisionLinearWeight,
    fc2_bias: CudaSlice<bf16>,
}

impl VisionLayerWeights {
    fn byte_len(&self) -> usize {
        (self.norm1_w.len()
            + self.norm1_b.len()
            + self.norm2_w.len()
            + self.norm2_b.len()
            + self.q_bias.len()
            + self.k_bias.len()
            + self.v_bias.len()
            + self.proj_bias.len()
            + self.fc1_bias.len()
            + self.fc2_bias.len())
            * 2
            + self.q_proj.byte_len()
            + self.k_proj.byte_len()
            + self.v_proj.byte_len()
            + self.proj.byte_len()
            + self.fc1.byte_len()
            + self.fc2.byte_len()
    }
}

/// Reusable device activation buffers sized for up to `max_patches` raw patches.
///
/// Aliases `x_b`, `xn`, and `attn_out` into a single `aux` buffer (`5` `[max_patches, h]`
/// buffers total, down from `7`) and bounds `wide` to `VIT_MLP_CHUNK_PATCHES` (`2048`),
/// capping worst-case 4K scratch (`16,384` patches) to `275 MiB` (down from `616 MiB`).
struct VisionScratch {
    max_patches: usize,
    /// Residual stream `[max_patches, hidden_size]`.
    x: CudaSlice<bf16>,
    /// Multi-purpose scratch `[max_patches, hidden_size]` (`ln_pre`/`rev_permute` temp,
    /// `norm1`/`norm2` output `xn`, and `varlen_attn` output).
    aux: CudaSlice<bf16>,
    /// Q `[max_patches, hidden_size]` (reused for `attn.proj` output, `mlp.fc2` chunk output,
    /// and post-ViT merged `[T, 6144]` pixel-shuffle output).
    q: CudaSlice<bf16>,
    /// K `[max_patches, hidden_size]` (reused post-ViT for `adapter_fc1` `[T, 4096]`).
    k: CudaSlice<bf16>,
    /// V `[max_patches, hidden_size]` (reused post-ViT for `adapter_fc2` `[T, 4096]`).
    v: CudaSlice<bf16>,
    /// Chunk-bounded wide scratch `[min(max_patches, 2048), 8960]` (`35 MiB` max at 4K),
    /// reused for chunked patch upload, ViT MLP hidden, and chunked `vision_projection`.
    wide: CudaSlice<bf16>,
}

impl VisionScratch {
    fn new(
        stream: &Arc<CudaStream>,
        cfg: &MuseGlimmerVisionConfig,
        max_patches: usize,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let max_tokens = max_patches.div_ceil(cfg.merge_size * cfg.merge_size);
        let chunk_patches = max_patches.min(VIT_MLP_CHUNK_PATCHES);
        let chunk_tokens = max_tokens.min(VIT_MLP_CHUNK_PATCHES);
        let q_elems = (max_patches * h).max(max_tokens * cfg.out_hidden_size);
        let kv_elems = (max_patches * h).max(max_tokens * cfg.projector_hidden_size);
        let wide_elems = (chunk_patches * cfg.intermediate_size)
            .max(chunk_patches * cfg.patch_values())
            .max(chunk_tokens * cfg.text_hidden_size);
        Ok(Self {
            max_patches,
            x: stream.alloc_zeros(max_patches * h)?,
            aux: stream.alloc_zeros(max_patches * h)?,
            q: stream.alloc_zeros(q_elems)?,
            k: stream.alloc_zeros(kv_elems)?,
            v: stream.alloc_zeros(kv_elems)?,
            wide: stream.alloc_zeros(wide_elems)?,
        })
    }
}

/// Fallback canonical Laminar BF16 GEMM (`laminar_gemm_bf16`) used only when `libcublasLt.so`
/// cannot be loaded dynamically at runtime.
struct LaminarGemmFallback {
    _module: Arc<CudaModule>,
    gemm_bf16: CudaFunction,
}

impl LaminarGemmFallback {
    fn load(gpu: &Gpu) -> Result<Self> {
        let spec = siphon_kernels::CanonicalBundleSpec {
            weight_precisions: vec![siphon_kernels::CanonicalWeightPrecision::Bf16],
            kv_precision: siphon_kernels::CanonicalKvPrecision::Bf16,
            attention_modes: Vec::new(),
            moe: siphon_kernels::CanonicalMoeKind::None,
            include_dflash: false,
            include_nvfp4_embed: false,
            include_mamba2: false,
            include_frontier_ops: false,
        };
        let target = gpu.arch_caps().to_engine_target();
        let cache = siphon_kernels::KernelJitCache::default_root();
        let artifact = cache
            .compile_canonical_cuda_bundle(&target, "vision_bf16_gemm", &spec)
            .context("JIT-compiling canonical Laminar BF16 GEMM fallback for vision encoder")?;
        let bytes = std::fs::read(&artifact.artifact_path).with_context(|| {
            format!(
                "reading JIT vision BF16 GEMM cubin {}",
                artifact.artifact_path.display()
            )
        })?;
        let module = crate::load_module(gpu.context(), "vision_bf16_gemm", &bytes)?;
        let gemm_bf16 = module
            .load_function("laminar_gemm_bf16")
            .context("loading canonical laminar_gemm_bf16")?;
        Ok(Self {
            _module: module,
            gemm_bf16,
        })
    }

    #[expect(clippy::too_many_arguments, reason = "standard BLAS GEMM parameters")]
    fn gemm_bf16(
        &self,
        stream: &Arc<CudaStream>,
        weight: &impl crate::DeviceIn<bf16>,
        input: &impl crate::DeviceIn<bf16>,
        out: &mut impl crate::DeviceOut<bf16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let (grid_x, grid_y) = if m == 1 {
            ((n as u32).div_ceil(4), 1)
        } else {
            ((n as u32).div_ceil(16), (m as u32).div_ceil(16))
        };
        let x_view = input.view();
        let w_view = weight.view();
        let mut y_view = out.view_mut();
        let mut args = KernelArgs::default();
        args.arg(x_view.device_ptr(stream).0)
            .arg(w_view.device_ptr(stream).0)
            .arg(y_view.device_ptr_mut(stream).0)
            .arg(m as u32)
            .arg(n as u32)
            .arg(k as u32);
        // SAFETY: exact ABI match for canonical `laminar_gemm_bf16(x, w, y, m, n, k)`.
        unsafe {
            args.launch(
                stream,
                &self.gemm_bf16,
                LaunchConfig {
                    grid_dim: (grid_x, grid_y, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                },
            )
        }
    }
}

enum VisionGemmBackend {
    CublasLt(CublasLt),
    Laminar(LaminarGemmFallback),
}

/// Native CUDA vision encoder for Meta Muse Glimmer 1.5.
pub struct MuseGlimmerVisionCuda {
    stream: Arc<CudaStream>,
    cfg: MuseGlimmerVisionConfig,
    kernels: VisionKernels,
    gemm: VisionGemmBackend,
    patch_embedding: CudaSlice<bf16>,
    position_table: CudaSlice<bf16>,
    ln_pre_w: CudaSlice<bf16>,
    ln_pre_b: CudaSlice<bf16>,
    layers: Vec<VisionLayerWeights>,
    ln_post_w: CudaSlice<bf16>,
    ln_post_b: CudaSlice<bf16>,
    adapter_fc1: VisionLinearWeight,
    adapter_fc2: VisionLinearWeight,
    vision_projection: VisionLinearWeight,
    /// Single reusable BF16 dequantization scratch `[max_weight_elems]` (~27.5 MiB).
    w_bf16_scratch: CudaSlice<bf16>,
    scratch: Option<VisionScratch>,
    weight_bytes: usize,
}

// SAFETY: `MuseGlimmerVisionCuda` is exclusively owned by a single engine worker thread; its
// `CublasLt` handle and CUDA buffers are never accessed concurrently from multiple threads.
unsafe impl Send for MuseGlimmerVisionCuda {}

impl MuseGlimmerVisionCuda {
    /// Loads the 50-layer vision tower, `vision_adapter`, and `vision_projection` from `model_dir`.
    ///
    /// Keeps quantized MXFP8 and NVFP4 weights compact in VRAM (~1.73 GiB) and compiles the
    /// self-contained CUDA vision kernels once via NVRTC.
    #[expect(
        clippy::too_many_lines,
        reason = "loads all 50 vision layers, adapter, projection, and compiles NVRTC kernels"
    )]
    pub fn load(gpu: &Gpu, model_dir: &Path) -> Result<Self> {
        let t0 = Instant::now();
        let cfg = MuseGlimmerVisionConfig::load(model_dir)?;
        let ckpt = Checkpoint::open(model_dir)?;
        let stream = Arc::clone(gpu.stream());
        let ctx = gpu.context();

        ensure!(
            cfg.head_dim <= 128 && cfg.head_dim.is_multiple_of(4),
            "unsupported vision head_dim {}",
            cfg.head_dim
        );
        ensure!(
            cfg.merge_size == 2,
            "MuseGlimmerVisionCuda requires merge_size == 2, got {}",
            cfg.merge_size
        );

        let kernels = VisionKernels::compile(ctx)?;
        let gemm = if let Ok(lt) = CublasLt::new(&stream) {
            VisionGemmBackend::CublasLt(lt)
        } else {
            VisionGemmBackend::Laminar(
                LaminarGemmFallback::load(gpu)
                    .context("loading fallback canonical Laminar BF16 GEMM")?,
            )
        };

        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let patch_vals = cfg.patch_values();

        let patch_embedding = load_bf16(
            &stream,
            &ckpt,
            "model.vision_tower.patch_embedder.patch_embedding.weight",
            &[h, patch_vals],
        )?;
        let position_table = load_bf16(
            &stream,
            &ckpt,
            "model.vision_tower.patch_embedder.position_embedding_table.weight",
            &[cfg.max_position_embeddings, h],
        )?;
        let ln_pre_w = load_bf16(&stream, &ckpt, "model.vision_tower.ln_pre.weight", &[h])?;
        let ln_pre_b = load_bf16(&stream, &ckpt, "model.vision_tower.ln_pre.bias", &[h])?;
        let ln_post_w = load_bf16(&stream, &ckpt, "model.vision_tower.ln_post.weight", &[h])?;
        let ln_post_b = load_bf16(&stream, &ckpt, "model.vision_tower.ln_post.bias", &[h])?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("model.vision_tower.layers.{l}");
            layers.push(VisionLayerWeights {
                norm1_w: load_bf16(&stream, &ckpt, &format!("{lp}.norm1.weight"), &[h])?,
                norm1_b: load_bf16(&stream, &ckpt, &format!("{lp}.norm1.bias"), &[h])?,
                norm2_w: load_bf16(&stream, &ckpt, &format!("{lp}.norm2.weight"), &[h])?,
                norm2_b: load_bf16(&stream, &ckpt, &format!("{lp}.norm2.bias"), &[h])?,
                q_proj: load_linear(&stream, &ckpt, &format!("{lp}.attn.q_proj"), h, h)?,
                q_bias: load_bf16(&stream, &ckpt, &format!("{lp}.attn.q_proj.bias"), &[h])?,
                k_proj: load_linear(&stream, &ckpt, &format!("{lp}.attn.k_proj"), h, h)?,
                k_bias: load_bf16(&stream, &ckpt, &format!("{lp}.attn.k_proj.bias"), &[h])?,
                v_proj: load_linear(&stream, &ckpt, &format!("{lp}.attn.v_proj"), h, h)?,
                v_bias: load_bf16(&stream, &ckpt, &format!("{lp}.attn.v_proj.bias"), &[h])?,
                proj: load_linear(&stream, &ckpt, &format!("{lp}.attn.proj"), h, h)?,
                proj_bias: load_bf16(&stream, &ckpt, &format!("{lp}.attn.proj.bias"), &[h])?,
                fc1: load_linear(&stream, &ckpt, &format!("{lp}.mlp.fc1"), inter, h)?,
                fc1_bias: load_bf16(&stream, &ckpt, &format!("{lp}.mlp.fc1.bias"), &[inter])?,
                fc2: load_linear(&stream, &ckpt, &format!("{lp}.mlp.fc2"), h, inter)?,
                fc2_bias: load_bf16(&stream, &ckpt, &format!("{lp}.mlp.fc2.bias"), &[h])?,
            });
        }

        let adapter_fc1 = load_linear(
            &stream,
            &ckpt,
            "model.vision_adapter.fc1",
            cfg.projector_hidden_size,
            cfg.out_hidden_size,
        )?;
        let adapter_fc2 = load_linear(
            &stream,
            &ckpt,
            "model.vision_adapter.fc2",
            cfg.projector_hidden_size,
            cfg.projector_hidden_size,
        )?;
        let vision_projection = load_linear(
            &stream,
            &ckpt,
            "model.vision_projection",
            cfg.text_hidden_size,
            cfg.projector_hidden_size,
        )?;

        let mut max_w_elems = adapter_fc1
            .dequant_elems()
            .max(adapter_fc2.dequant_elems())
            .max(vision_projection.dequant_elems());
        for layer in &layers {
            max_w_elems = max_w_elems
                .max(layer.q_proj.dequant_elems())
                .max(layer.k_proj.dequant_elems())
                .max(layer.v_proj.dequant_elems())
                .max(layer.proj.dequant_elems())
                .max(layer.fc1.dequant_elems())
                .max(layer.fc2.dequant_elems());
        }
        let w_bf16_scratch = stream.alloc_zeros::<bf16>(max_w_elems.max(1))?;

        let weight_bytes = (patch_embedding.len()
            + position_table.len()
            + ln_pre_w.len()
            + ln_pre_b.len()
            + ln_post_w.len()
            + ln_post_b.len())
            * 2
            + layers
                .iter()
                .map(VisionLayerWeights::byte_len)
                .sum::<usize>()
            + adapter_fc1.byte_len()
            + adapter_fc2.byte_len()
            + vision_projection.byte_len();

        stream.synchronize()?;
        eprintln!(
            "[muse-glimmer-vision-cuda] loaded {} ViT layers + adapter + projection ({:.2} GiB weights + {:.1} MiB dequant scratch) in {:.2}s",
            cfg.num_hidden_layers,
            weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            (w_bf16_scratch.len() * 2) as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );

        Ok(Self {
            stream,
            cfg,
            kernels,
            gemm,
            patch_embedding,
            position_table,
            ln_pre_w,
            ln_pre_b,
            layers,
            ln_post_w,
            ln_post_b,
            adapter_fc1,
            adapter_fc2,
            vision_projection,
            w_bf16_scratch,
            scratch: None,
            weight_bytes,
        })
    }

    /// Vision configuration loaded from the checkpoint.
    #[must_use]
    pub const fn config(&self) -> &MuseGlimmerVisionConfig {
        &self.cfg
    }

    /// Total GPU memory occupied by vision weights in bytes (excluding dequant & activation scratch).
    #[must_use]
    pub const fn weight_vram_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// GPU memory occupied by the reusable BF16 weight dequantization scratch buffer in bytes.
    #[must_use]
    pub fn dequant_scratch_bytes(&self) -> usize {
        self.w_bf16_scratch.len() * 2
    }

    /// Exact closed-form worst-case transient GPU scratch + output bytes during vision encoding
    /// at `max_patches = cfg.max_image_tokens * cfg.merge_size^2` (`16,384` patches at 4K).
    #[must_use]
    pub fn worst_case_scratch_bytes(cfg: &MuseGlimmerVisionConfig) -> usize {
        muse_glimmer_vision_worst_case_scratch_bytes(cfg)
    }

    /// The CUDA stream on which all vision kernels are enqueued.
    #[must_use]
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Pre-allocates reusable activation buffers for images of up to `max_patches` raw patches.
    pub fn reserve(&mut self, max_patches: usize) -> Result<()> {
        ensure!(max_patches > 0, "max_patches must be positive");
        if self
            .scratch
            .as_ref()
            .is_some_and(|s| s.max_patches >= max_patches)
        {
            return Ok(());
        }
        self.scratch = None;
        self.scratch = Some(VisionScratch::new(&self.stream, &self.cfg, max_patches)?);
        Ok(())
    }

    /// Convenience wrapper accepting the server's generic [`PreparedImage`].
    pub fn encode_prepared_image_bf16(&mut self, img: &PreparedImage) -> Result<CudaSlice<u8>> {
        let mg = MuseGlimmerPreparedImage::from_prepared_image(img, self.cfg.merge_size)?;
        self.encode_image_bf16(&mg)
    }

    /// Encodes one preprocessed image into `[img.merged_tokens, text_hidden_size]` BF16
    /// embeddings (returned as raw `CudaSlice<u8>` of length `img.merged_tokens * 6656 * 2`)
    /// on the shared CUDA stream, ready to scatter into `GenericCudaDecoderModel`'s residual buffer.
    ///
    /// Immediately releases `self.scratch` on both `Ok` and `Err` so idle vision scratch VRAM
    /// is always `0 B`.
    pub fn encode_image_bf16(&mut self, img: &MuseGlimmerPreparedImage) -> Result<CudaSlice<u8>> {
        let result = self.encode_image_bf16_inner(img);
        if result.is_err() {
            let _ = self.stream.synchronize();
        }
        self.scratch = None;
        trim_cuda_mem_pool(&self.stream);
        result
    }

    #[expect(
        clippy::too_many_lines,
        reason = "executes the full 50-layer ViT + pixel-shuffle + adapter + projection + RMSNorm pipeline step by step"
    )]
    fn encode_image_bf16_inner(&mut self, img: &MuseGlimmerPreparedImage) -> Result<CudaSlice<u8>> {
        let n_patches = img.num_raw_patches();
        let patch_vals = self.cfg.patch_values();
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let num_heads = self.cfg.num_attention_heads;
        let head_dim = self.cfg.head_dim;
        let merge = self.cfg.merge_size;
        let tokens = img.merged_tokens;

        ensure!(
            n_patches > 0 && img.grid_h.is_multiple_of(merge) && img.grid_w.is_multiple_of(merge),
            "invalid Muse Glimmer patch grid {}x{}",
            img.grid_h,
            img.grid_w
        );
        ensure!(
            tokens == (img.grid_h / merge) * (img.grid_w / merge),
            "merged_tokens ({tokens}) mismatches grid {}x{} with merge {merge}",
            img.grid_h,
            img.grid_w
        );
        ensure!(
            img.patches.len() == n_patches * patch_vals,
            "patch float count {} != {n_patches} * {patch_vals}",
            img.patches.len()
        );

        self.reserve(n_patches)?;

        // Precompute position-table bilinear taps, window permutation, attention tiles, and 2D RoPE.
        let (interp_idx_h, interp_w_h) =
            compute_pos_interp_taps(img.grid_h, img.grid_w, self.cfg.pos_emb_height);
        let (win_idx_h, rev_idx_h, cu_win_h) =
            compute_window_order(img.grid_h, img.grid_w, self.cfg.window_patches());
        let (cos_h, sin_h) = compute_rope_cos_sin(
            img.grid_h,
            img.grid_w,
            &win_idx_h,
            head_dim,
            self.cfg.rope_theta,
        );
        let full_tiles_h = build_attn_tiles(&[0u32, n_patches as u32]);
        let win_tiles_h = build_attn_tiles(&cu_win_h);

        let d_interp_idx = self.stream.clone_htod(&interp_idx_h)?;
        let d_interp_w = self.stream.clone_htod(&interp_w_h)?;
        let d_win_idx = self.stream.clone_htod(&win_idx_h)?;
        let d_rev_idx = self.stream.clone_htod(&rev_idx_h)?;
        let d_cos = self.stream.clone_htod(&cos_h)?;
        let d_sin = self.stream.clone_htod(&sin_h)?;
        let d_full_tiles = self.stream.clone_htod(&full_tiles_h)?;
        let d_win_tiles = self.stream.clone_htod(&win_tiles_h)?;

        // Allocate final BF16 output buffer as raw bytes [tokens * text_hidden_size * 2].
        let mut out_bytes = self
            .stream
            .alloc_zeros::<u8>(tokens * self.cfg.text_hidden_size * 2)?;

        let Self {
            stream,
            cfg,
            kernels,
            gemm,
            patch_embedding,
            position_table,
            ln_pre_w,
            ln_pre_b,
            layers,
            ln_post_w,
            ln_post_b,
            adapter_fc1,
            adapter_fc2,
            vision_projection,
            w_bf16_scratch,
            scratch,
            ..
        } = self;
        let s = scratch.as_mut().context("scratch was just reserved")?;

        // 1. Convert raw F32 patches -> BF16 in `VIT_MLP_CHUNK_PATCHES` chunks on CPU, upload
        //    directly into `s.wide`, and run `patch_embedding` `[N, 1176] -> [N, 1536]` (`s.x`).
        {
            let mut patches_bf16_host =
                Vec::with_capacity(n_patches.min(VIT_MLP_CHUNK_PATCHES) * patch_vals);
            let mut p0 = 0usize;
            while p0 < n_patches {
                let pc = (n_patches - p0).min(VIT_MLP_CHUNK_PATCHES);
                let src = &img.patches[p0 * patch_vals..(p0 + pc) * patch_vals];
                patches_bf16_host.clear();
                patches_bf16_host.extend(src.iter().map(|&v| bf16::from_f32(v)));
                let mut patches_bf16 = s.wide.slice_mut(..pc * patch_vals);
                stream.memcpy_htod(&patches_bf16_host, &mut patches_bf16)?;
                let mut emb = s.x.slice_mut(p0 * h..(p0 + pc) * h);
                gemm_bf16(
                    stream,
                    gemm,
                    patch_embedding,
                    &patches_bf16.as_view(),
                    &mut emb,
                    pc,
                    h,
                    patch_vals,
                )?;
                p0 += pc;
            }
        }

        // 2. Add 4-tap bilinear interpolated position embeddings.
        launch_add_pos_embed(
            stream,
            &kernels.add_pos_embed,
            s.x.device_ptr_mut(stream).0,
            position_table.device_ptr(stream).0,
            d_interp_idx.device_ptr(stream).0,
            d_interp_w.device_ptr(stream).0,
            n_patches as u32,
            h as u32,
        )?;

        // 3. ln_pre -> s.aux, then window reorder s.aux[window_index] -> s.x.
        launch_layernorm(
            stream,
            &kernels.layernorm,
            s.x.device_ptr(stream).0,
            ln_pre_w.device_ptr(stream).0,
            ln_pre_b.device_ptr(stream).0,
            s.aux.device_ptr_mut(stream).0,
            n_patches as u32,
            h as u32,
            cfg.layer_norm_eps,
        )?;
        launch_permute_rows(
            stream,
            &kernels.permute_rows,
            s.aux.device_ptr(stream).0,
            s.x.device_ptr_mut(stream).0,
            d_win_idx.device_ptr(stream).0,
            n_patches as u32,
            h as u32,
        )?;

        let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();
        let attn_smem_bytes = 2 * 32 * head_dim * 2;
        let n_full_tiles = (full_tiles_h.len() / 4) as u32;
        let n_win_tiles = (win_tiles_h.len() / 4) as u32;

        // 4. 50 ViT encoder layers (residual lives in s.x).
        for (layer_idx, layer) in layers.iter().enumerate() {
            // norm1(x) -> aux
            launch_layernorm(
                stream,
                &kernels.layernorm,
                s.x.device_ptr(stream).0,
                layer.norm1_w.device_ptr(stream).0,
                layer.norm1_b.device_ptr(stream).0,
                s.aux.device_ptr_mut(stream).0,
                n_patches as u32,
                h as u32,
                cfg.layer_norm_eps,
            )?;

            // Q, K, V projections + bias.
            {
                let xn_v = s.aux.slice(..n_patches * h);
                let mut q_v = s.q.slice_mut(..n_patches * h);
                run_linear(
                    stream,
                    kernels,
                    gemm,
                    &layer.q_proj,
                    w_bf16_scratch,
                    &xn_v,
                    &mut q_v,
                    n_patches,
                )?;
                launch_add_bias(
                    stream,
                    &kernels.add_bias,
                    q_v.device_ptr_mut(stream).0,
                    layer.q_bias.device_ptr(stream).0,
                    n_patches as u32,
                    h as u32,
                )?;

                let mut k_v = s.k.slice_mut(..n_patches * h);
                run_linear(
                    stream,
                    kernels,
                    gemm,
                    &layer.k_proj,
                    w_bf16_scratch,
                    &xn_v,
                    &mut k_v,
                    n_patches,
                )?;
                launch_add_bias(
                    stream,
                    &kernels.add_bias,
                    k_v.device_ptr_mut(stream).0,
                    layer.k_bias.device_ptr(stream).0,
                    n_patches as u32,
                    h as u32,
                )?;

                let mut v_v = s.v.slice_mut(..n_patches * h);
                run_linear(
                    stream,
                    kernels,
                    gemm,
                    &layer.v_proj,
                    w_bf16_scratch,
                    &xn_v,
                    &mut v_v,
                    n_patches,
                )?;
                launch_add_bias(
                    stream,
                    &kernels.add_bias,
                    v_v.device_ptr_mut(stream).0,
                    layer.v_bias.device_ptr(stream).0,
                    n_patches as u32,
                    h as u32,
                )?;
            }

            // 2D axial RoPE on Q and K.
            launch_rope_qk(
                stream,
                &kernels.rope_qk,
                s.q.device_ptr_mut(stream).0,
                s.k.device_ptr_mut(stream).0,
                d_cos.device_ptr(stream).0,
                d_sin.device_ptr(stream).0,
                n_patches as u32,
                num_heads as u32,
                head_dim as u32,
            )?;

            // Bidirectional window or full attention -> s.aux (reusing `xn` buffer).
            let is_full = cfg.is_full_attention[layer_idx];
            let (tiles_ptr, num_tiles) = if is_full {
                (d_full_tiles.device_ptr(stream).0, n_full_tiles)
            } else {
                (d_win_tiles.device_ptr(stream).0, n_win_tiles)
            };
            launch_varlen_attn(
                stream,
                &kernels.varlen_attn,
                s.q.device_ptr(stream).0,
                s.k.device_ptr(stream).0,
                s.v.device_ptr(stream).0,
                s.aux.device_ptr_mut(stream).0,
                tiles_ptr,
                num_tiles,
                num_heads as u32,
                head_dim as u32,
                attn_scale,
                attn_smem_bytes as u32,
            )?;

            // attn.proj(aux) -> q (Q is dead), then x += bf16(q + proj_bias).
            {
                let ao_v = s.aux.slice(..n_patches * h);
                let mut proj_v = s.q.slice_mut(..n_patches * h);
                run_linear(
                    stream,
                    kernels,
                    gemm,
                    &layer.proj,
                    w_bf16_scratch,
                    &ao_v,
                    &mut proj_v,
                    n_patches,
                )?;
            }
            launch_add_bias_residual(
                stream,
                &kernels.add_bias_residual,
                s.x.device_ptr_mut(stream).0,
                s.q.device_ptr(stream).0,
                layer.proj_bias.device_ptr(stream).0,
                n_patches as u32,
                h as u32,
            )?;

            // norm2(x) -> aux
            launch_layernorm(
                stream,
                &kernels.layernorm,
                s.x.device_ptr(stream).0,
                layer.norm2_w.device_ptr(stream).0,
                layer.norm2_b.device_ptr(stream).0,
                s.aux.device_ptr_mut(stream).0,
                n_patches as u32,
                h as u32,
                cfg.layer_norm_eps,
            )?;

            // Chunked MLP: fc1 -> +fc1_bias + GELU -> fc2 -> +fc2_bias + residual, bounded by
            // `VIT_MLP_CHUNK_PATCHES` (`2048`) so `s.wide` stays <= 35 MiB even at 4K.
            let mut p0 = 0usize;
            while p0 < n_patches {
                let pc = (n_patches - p0).min(VIT_MLP_CHUNK_PATCHES);
                {
                    let xn_v = s.aux.slice(p0 * h..(p0 + pc) * h);
                    let mut wide_v = s.wide.slice_mut(..pc * inter);
                    run_linear(
                        stream,
                        kernels,
                        gemm,
                        &layer.fc1,
                        w_bf16_scratch,
                        &xn_v,
                        &mut wide_v,
                        pc,
                    )?;
                }
                launch_add_bias_gelu(
                    stream,
                    &kernels.add_bias_gelu,
                    s.wide.device_ptr_mut(stream).0,
                    layer.fc1_bias.device_ptr(stream).0,
                    pc as u32,
                    inter as u32,
                )?;
                {
                    let wide_v = s.wide.slice(..pc * inter);
                    let mut out_v = s.q.slice_mut(..pc * h);
                    run_linear(
                        stream,
                        kernels,
                        gemm,
                        &layer.fc2,
                        w_bf16_scratch,
                        &wide_v,
                        &mut out_v,
                        pc,
                    )?;
                }
                let x_off = (p0 * h * 2) as u64;
                launch_add_bias_residual(
                    stream,
                    &kernels.add_bias_residual,
                    s.x.device_ptr_mut(stream).0 + x_off,
                    s.q.device_ptr(stream).0,
                    layer.fc2_bias.device_ptr(stream).0,
                    pc as u32,
                    h as u32,
                )?;
                p0 += pc;
            }
        }

        // 5. Reverse window permutation x[reverse_index] -> aux, then ln_post(aux) -> x.
        launch_permute_rows(
            stream,
            &kernels.permute_rows,
            s.x.device_ptr(stream).0,
            s.aux.device_ptr_mut(stream).0,
            d_rev_idx.device_ptr(stream).0,
            n_patches as u32,
            h as u32,
        )?;
        launch_layernorm(
            stream,
            &kernels.layernorm,
            s.aux.device_ptr(stream).0,
            ln_post_w.device_ptr(stream).0,
            ln_post_b.device_ptr(stream).0,
            s.x.device_ptr_mut(stream).0,
            n_patches as u32,
            h as u32,
            cfg.layer_norm_eps,
        )?;

        // 6. 2x2 channel-major pixel_shuffle: [N, 1536] (s.x) -> [tokens, 6144] (s.q).
        launch_pixel_shuffle(
            stream,
            &kernels.pixel_shuffle,
            s.x.device_ptr(stream).0,
            s.q.device_ptr_mut(stream).0,
            img.grid_h as u32,
            img.grid_w as u32,
            h as u32,
        )?;

        // 7. vision_adapter: GELU(fc2(GELU(fc1(merged)))) — no biases.
        let proj_h = cfg.projector_hidden_size;
        {
            let merged_v = s.q.slice(..tokens * cfg.out_hidden_size);
            let mut a1_v = s.k.slice_mut(..tokens * proj_h);
            run_linear(
                stream,
                kernels,
                gemm,
                adapter_fc1,
                w_bf16_scratch,
                &merged_v,
                &mut a1_v,
                tokens,
            )?;
        }
        launch_add_bias_gelu(
            stream,
            &kernels.add_bias_gelu,
            s.k.device_ptr_mut(stream).0,
            0, // no bias
            tokens as u32,
            proj_h as u32,
        )?;
        {
            let a1_v = s.k.slice(..tokens * proj_h);
            let mut a2_v = s.v.slice_mut(..tokens * proj_h);
            run_linear(
                stream,
                kernels,
                gemm,
                adapter_fc2,
                w_bf16_scratch,
                &a1_v,
                &mut a2_v,
                tokens,
            )?;
        }
        launch_add_bias_gelu(
            stream,
            &kernels.add_bias_gelu,
            s.v.device_ptr_mut(stream).0,
            0, // no bias
            tokens as u32,
            proj_h as u32,
        )?;

        // 8 & 9. Chunked vision_projection ([tc, 4096] -> [tc, 6656] in s.wide) +
        //        perception_emb_norm (weightless RMSNorm) -> out_bytes.
        let mut t0 = 0usize;
        while t0 < tokens {
            let tc = (tokens - t0).min(VIT_MLP_CHUNK_PATCHES);
            {
                let a2_v = s.v.slice(t0 * proj_h..(t0 + tc) * proj_h);
                let mut proj_v = s.wide.slice_mut(..tc * cfg.text_hidden_size);
                run_linear(
                    stream,
                    kernels,
                    gemm,
                    vision_projection,
                    w_bf16_scratch,
                    &a2_v,
                    &mut proj_v,
                    tc,
                )?;
            }
            let out_off = (t0 * cfg.text_hidden_size * 2) as u64;
            launch_rmsnorm_weightless(
                stream,
                &kernels.rmsnorm_weightless,
                s.wide.device_ptr(stream).0,
                out_bytes.device_ptr_mut(stream).0 + out_off,
                tc as u32,
                cfg.text_hidden_size as u32,
                cfg.perception_norm_eps,
            )?;
            t0 += tc;
        }

        // Synchronize before temporary host-uploaded index slices and `self.scratch` drop.
        stream.synchronize()?;

        Ok(out_bytes)
    }
}

/// Returns unused stream-ordered memory pool pages back to the CUDA driver so idle VRAM drops
/// immediately after transient `VisionScratch` allocations are released.
fn trim_cuda_mem_pool(stream: &CudaStream) {
    let ctx = stream.context();
    // SAFETY: `ctx.cu_device()` is the active device for this live CUDA stream/context.
    if let Ok(pool) = unsafe { cudarc::driver::result::device::get_mem_pool(ctx.cu_device()) } {
        // SAFETY: `pool` is the device's default memory pool; trimming to 0 frees only unused pages.
        let _ = unsafe { cudarc::driver::sys::cuMemPoolTrimTo(pool, 0) };
    }
}

/// Splits cumulative attention segments into `(q_start, q_end, kv_start, kv_end)` tiles of up
/// to 8 queries each (matching 8 warps per block in `siphon_vis_varlen_attn_bf16`).
fn build_attn_tiles(cu_seqlens: &[u32]) -> Vec<u32> {
    let mut tiles = Vec::new();
    for pair in cu_seqlens.windows(2) {
        let start = pair[0];
        let end = pair[1];
        let mut q = start;
        while q < end {
            let q_end = (q + 8).min(end);
            tiles.extend_from_slice(&[q, q_end, start, end]);
            q = q_end;
        }
    }
    tiles
}

#[expect(clippy::too_many_arguments, reason = "dispatches BF16 GEMM backend")]
fn gemm_bf16(
    stream: &Arc<CudaStream>,
    gemm: &VisionGemmBackend,
    weight: &impl crate::DeviceIn<bf16>,
    input: &impl crate::DeviceIn<bf16>,
    out: &mut impl crate::DeviceOut<bf16>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    match gemm {
        VisionGemmBackend::CublasLt(lt) => lt.gemm_bf16(stream, weight, input, out, m, n, k),
        VisionGemmBackend::Laminar(lam) => lam.gemm_bf16(stream, weight, input, out, m, n, k),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "dequantizes quantized weight into scratch and dispatches BF16 GEMM"
)]
fn run_linear(
    stream: &Arc<CudaStream>,
    kernels: &VisionKernels,
    gemm: &VisionGemmBackend,
    weight: &VisionLinearWeight,
    w_bf16_scratch: &mut CudaSlice<bf16>,
    input: &impl crate::DeviceIn<bf16>,
    out: &mut impl crate::DeviceOut<bf16>,
    m: usize,
) -> Result<()> {
    let (n, k) = weight.dims();
    match weight {
        VisionLinearWeight::Bf16 { w, .. } => gemm_bf16(stream, gemm, w, input, out, m, n, k),
        VisionLinearWeight::Mxfp8 {
            w_fp8, scale_inv, ..
        } => {
            let mut w_dst = w_bf16_scratch.slice_mut(..n * k);
            launch_dequant_mxfp8(
                stream,
                &kernels.dequant_mxfp8,
                w_fp8.device_ptr(stream).0,
                scale_inv.device_ptr(stream).0,
                w_dst.device_ptr_mut(stream).0,
                n as u32,
                k as u32,
            )?;
            gemm_bf16(stream, gemm, &w_dst.as_view(), input, out, m, n, k)
        }
        VisionLinearWeight::Nvfp4 {
            w_packed,
            scale_fp8,
            gs2,
            ..
        } => {
            let mut w_dst = w_bf16_scratch.slice_mut(..n * k);
            launch_dequant_nvfp4(
                stream,
                &kernels.dequant_nvfp4,
                w_packed.device_ptr(stream).0,
                scale_fp8.device_ptr(stream).0,
                *gs2,
                w_dst.device_ptr_mut(stream).0,
                n as u32,
                k as u32,
            )?;
            gemm_bf16(stream, gemm, &w_dst.as_view(), input, out, m, n, k)
        }
    }
}

fn load_bf16(
    stream: &Arc<CudaStream>,
    ckpt: &Checkpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<CudaSlice<bf16>> {
    let bytes = parse_bf16_bytes(ckpt, name, expected_shape)?;
    let values: Vec<bf16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_le_bytes(*b))
        .collect();
    stream
        .clone_htod(&values)
        .with_context(|| format!("uploading {name}"))
}

fn load_raw_u8(
    stream: &Arc<CudaStream>,
    ckpt: &Checkpoint,
    name: &str,
    expected_dtype: Dtype,
    expected_shape: &[usize],
) -> Result<CudaSlice<u8>> {
    let entry = ckpt
        .get(name)
        .with_context(|| format!("missing tensor {name}"))?;
    ensure!(
        entry.dtype == expected_dtype,
        "{name} has dtype {:?}, expected {expected_dtype:?}",
        entry.dtype
    );
    ensure!(
        entry.shape == expected_shape,
        "{name} has shape {:?}, expected {expected_shape:?}",
        entry.shape
    );
    stream
        .clone_htod(ckpt.bytes(entry))
        .with_context(|| format!("uploading {name}"))
}

fn load_linear(
    stream: &Arc<CudaStream>,
    ckpt: &Checkpoint,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<VisionLinearWeight> {
    let w_name = format!("{prefix}.weight");
    let entry = ckpt
        .get(&w_name)
        .with_context(|| format!("missing tensor {w_name}"))?;
    match entry.dtype {
        Dtype::BF16 => {
            let w = load_bf16(stream, ckpt, &w_name, &[out_dim, in_dim])?;
            Ok(VisionLinearWeight::Bf16 { w, out_dim, in_dim })
        }
        Dtype::F8_E4M3 => {
            ensure!(
                in_dim.is_multiple_of(32),
                "MXFP8 {w_name} in_dim ({in_dim}) must be a multiple of 32"
            );
            let w_fp8 = load_raw_u8(stream, ckpt, &w_name, Dtype::F8_E4M3, &[out_dim, in_dim])?;
            let sc_name = format!("{prefix}.weight_scale_inv");
            let scale_inv =
                load_raw_u8(stream, ckpt, &sc_name, Dtype::U8, &[out_dim, in_dim / 32])?;
            Ok(VisionLinearWeight::Mxfp8 {
                w_fp8,
                scale_inv,
                out_dim,
                in_dim,
            })
        }
        Dtype::U8 => {
            let raw = parse_nvfp4_slices(ckpt, prefix, out_dim, in_dim)?;
            let w_packed = stream
                .clone_htod(raw.weight)
                .with_context(|| format!("uploading {prefix}.weight"))?;
            let scale_fp8 = stream
                .clone_htod(raw.scale)
                .with_context(|| format!("uploading {prefix}.weight_scale"))?;
            Ok(VisionLinearWeight::Nvfp4 {
                w_packed,
                scale_fp8,
                gs2: raw.gs2,
                out_dim,
                in_dim,
            })
        }
        other => anyhow::bail!("unsupported dtype {other:?} for vision linear {w_name}"),
    }
}

const fn lcfg(
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shared_mem_bytes: u32,
) -> LaunchConfig {
    LaunchConfig {
        grid_dim: grid,
        block_dim: block,
        shared_mem_bytes,
    }
}

fn launch_dequant_mxfp8(
    stream: &CudaStream,
    func: &CudaFunction,
    w_ptr: u64,
    sc_ptr: u64,
    out_ptr: u64,
    rows: u32,
    cols: u32,
) -> Result<()> {
    let total = rows * (cols / 8);
    let mut args = KernelArgs::default();
    args.arg(w_ptr).arg(sc_ptr).arg(out_ptr).arg(rows).arg(cols);
    // SAFETY: buffers match `siphon_vis_dequant_mxfp8_to_bf16`.
    unsafe {
        args.launch(
            stream,
            func,
            lcfg((total.div_ceil(256), 1, 1), (256, 1, 1), 0),
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel launch wrapper")]
fn launch_dequant_nvfp4(
    stream: &CudaStream,
    func: &CudaFunction,
    w_ptr: u64,
    sc_ptr: u64,
    gs2: f32,
    out_ptr: u64,
    rows: u32,
    cols: u32,
) -> Result<()> {
    let total = rows * (cols / 16);
    let mut args = KernelArgs::default();
    args.arg(w_ptr)
        .arg(sc_ptr)
        .arg(gs2)
        .arg(out_ptr)
        .arg(rows)
        .arg(cols);
    // SAFETY: buffers match `siphon_vis_dequant_nvfp4_to_bf16`.
    unsafe {
        args.launch(
            stream,
            func,
            lcfg((total.div_ceil(256), 1, 1), (256, 1, 1), 0),
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel launch wrapper")]
fn launch_add_pos_embed(
    stream: &CudaStream,
    func: &CudaFunction,
    emb_ptr: u64,
    table_ptr: u64,
    idx_ptr: u64,
    w_ptr: u64,
    n_patches: u32,
    dim: u32,
) -> Result<()> {
    let total = n_patches * dim;
    let mut args = KernelArgs::default();
    args.arg(emb_ptr)
        .arg(table_ptr)
        .arg(idx_ptr)
        .arg(w_ptr)
        .arg(n_patches)
        .arg(dim);
    // SAFETY: buffers match `siphon_vis_add_pos_embed_bf16`.
    unsafe {
        args.launch(
            stream,
            func,
            lcfg((total.div_ceil(256), 1, 1), (256, 1, 1), 0),
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel launch wrapper")]
fn launch_layernorm(
    stream: &CudaStream,
    func: &CudaFunction,
    x_ptr: u64,
    w_ptr: u64,
    b_ptr: u64,
    out_ptr: u64,
    rows: u32,
    dim: u32,
    eps: f32,
) -> Result<()> {
    let mut args = KernelArgs::default();
    args.arg(x_ptr)
        .arg(w_ptr)
        .arg(b_ptr)
        .arg(out_ptr)
        .arg(dim)
        .arg(eps);
    // SAFETY: buffers match `siphon_vis_layernorm_bf16`.
    unsafe { args.launch(stream, func, lcfg((rows, 1, 1), (256, 1, 1), 0)) }
}

fn launch_permute_rows(
    stream: &CudaStream,
    func: &CudaFunction,
    src_ptr: u64,
    dst_ptr: u64,
    idx_ptr: u64,
    rows: u32,
    dim: u32,
) -> Result<()> {
    let total = rows * dim;
    let mut args = KernelArgs::default();
    args.arg(src_ptr)
        .arg(dst_ptr)
        .arg(idx_ptr)
        .arg(rows)
        .arg(dim);
    // SAFETY: buffers match `siphon_vis_permute_rows_bf16`.
    unsafe {
        args.launch(
            stream,
            func,
            lcfg((total.div_ceil(256), 1, 1), (256, 1, 1), 0),
        )
    }
}

fn launch_add_bias(
    stream: &CudaStream,
    func: &CudaFunction,
    x_ptr: u64,
    bias_ptr: u64,
    rows: u32,
    cols: u32,
) -> Result<()> {
    let total = rows * cols;
    let mut args = KernelArgs::default();
    args.arg(x_ptr).arg(bias_ptr).arg(rows).arg(cols);
    // SAFETY: buffers match `siphon_vis_add_bias_bf16`.
    unsafe {
        args.launch(
            stream,
            func,
            lcfg((total.div_ceil(256), 1, 1), (256, 1, 1), 0),
        )
    }
}

fn launch_add_bias_gelu(
    stream: &CudaStream,
    func: &CudaFunction,
    x_ptr: u64,
    bias_ptr: u64,
    rows: u32,
    cols: u32,
) -> Result<()> {
    let total = rows * cols;
    let mut args = KernelArgs::default();
    args.arg(x_ptr).arg(bias_ptr).arg(rows).arg(cols);
    // SAFETY: buffers match `siphon_vis_add_bias_gelu_bf16`.
    unsafe {
        args.launch(
            stream,
            func,
            lcfg((total.div_ceil(256), 1, 1), (256, 1, 1), 0),
        )
    }
}

fn launch_add_bias_residual(
    stream: &CudaStream,
    func: &CudaFunction,
    res_ptr: u64,
    delta_ptr: u64,
    bias_ptr: u64,
    rows: u32,
    cols: u32,
) -> Result<()> {
    let total = rows * cols;
    let mut args = KernelArgs::default();
    args.arg(res_ptr)
        .arg(delta_ptr)
        .arg(bias_ptr)
        .arg(rows)
        .arg(cols);
    // SAFETY: buffers match `siphon_vis_add_bias_residual_bf16`.
    unsafe {
        args.launch(
            stream,
            func,
            lcfg((total.div_ceil(256), 1, 1), (256, 1, 1), 0),
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel launch wrapper")]
fn launch_rope_qk(
    stream: &CudaStream,
    func: &CudaFunction,
    q_ptr: u64,
    k_ptr: u64,
    cos_ptr: u64,
    sin_ptr: u64,
    n_patches: u32,
    num_heads: u32,
    head_dim: u32,
) -> Result<()> {
    let total = n_patches * num_heads * (head_dim / 2);
    let mut args = KernelArgs::default();
    args.arg(q_ptr)
        .arg(k_ptr)
        .arg(cos_ptr)
        .arg(sin_ptr)
        .arg(n_patches)
        .arg(num_heads)
        .arg(head_dim);
    // SAFETY: buffers match `siphon_vis_rope_qk_bf16`.
    unsafe {
        args.launch(
            stream,
            func,
            lcfg((total.div_ceil(256), 1, 1), (256, 1, 1), 0),
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel launch wrapper")]
fn launch_varlen_attn(
    stream: &CudaStream,
    func: &CudaFunction,
    q_ptr: u64,
    k_ptr: u64,
    v_ptr: u64,
    out_ptr: u64,
    tiles_ptr: u64,
    num_tiles: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
    smem_bytes: u32,
) -> Result<()> {
    let mut args = KernelArgs::default();
    args.arg(q_ptr)
        .arg(k_ptr)
        .arg(v_ptr)
        .arg(out_ptr)
        .arg(tiles_ptr)
        .arg(num_heads)
        .arg(head_dim)
        .arg(scale);
    // SAFETY: buffers and dynamic shared memory size match `siphon_vis_varlen_attn_bf16`.
    unsafe {
        args.launch(
            stream,
            func,
            lcfg((num_tiles, num_heads, 1), (256, 1, 1), smem_bytes),
        )
    }
}

fn launch_pixel_shuffle(
    stream: &CudaStream,
    func: &CudaFunction,
    src_ptr: u64,
    dst_ptr: u64,
    grid_h: u32,
    grid_w: u32,
    dim: u32,
) -> Result<()> {
    let tokens = (grid_h / 2) * (grid_w / 2);
    let total = tokens * (dim * 4);
    let mut args = KernelArgs::default();
    args.arg(src_ptr)
        .arg(dst_ptr)
        .arg(grid_h)
        .arg(grid_w)
        .arg(dim);
    // SAFETY: buffers match `siphon_vis_pixel_shuffle_bf16`.
    unsafe {
        args.launch(
            stream,
            func,
            lcfg((total.div_ceil(256), 1, 1), (256, 1, 1), 0),
        )
    }
}

fn launch_rmsnorm_weightless(
    stream: &CudaStream,
    func: &CudaFunction,
    x_ptr: u64,
    out_ptr: u64,
    rows: u32,
    dim: u32,
    eps: f32,
) -> Result<()> {
    let mut args = KernelArgs::default();
    args.arg(x_ptr).arg(out_ptr).arg(dim).arg(eps);
    // SAFETY: buffers match `siphon_vis_rmsnorm_weightless_bf16`.
    unsafe { args.launch(stream, func, lcfg((rows, 1, 1), (256, 1, 1), 0)) }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn synthetic_prepared_image(grid_h: usize, grid_w: usize) -> MuseGlimmerPreparedImage {
        let n_patches = grid_h * grid_w;
        let mut patches = Vec::with_capacity(n_patches * 1176);
        for gh in 0..grid_h {
            for gw in 0..grid_w {
                let start = patches.len();
                for c in 0..3 {
                    for py in 0..14 {
                        for px in 0..14 {
                            let y = (gh * 14 + py) as f32 / (grid_h * 14) as f32;
                            let x = (gw * 14 + px) as f32 / (grid_w * 14) as f32;
                            let v = match c {
                                0 => 2.0 * x - 1.0,
                                1 => 2.0 * y - 1.0,
                                _ => (x + y) - 1.0,
                            };
                            patches.push(v);
                        }
                    }
                }
                // Temporal slice 1 duplicates slice 0 for still images.
                patches.extend_from_within(start..start + 588);
            }
        }
        MuseGlimmerPreparedImage {
            grid_h,
            grid_w,
            merged_tokens: (grid_h / 2) * (grid_w / 2),
            patches,
            hash: [0u8; 32],
        }
    }

    #[test]
    #[ignore = "requires CUDA GPU and SIPHON_MODEL pointing to Muse-Glimmer-1.5-30B-NVFP4"]
    fn cuda_vision_encode_real_checkpoint_no_nans() -> Result<()> {
        let model_dir = PathBuf::from(
            std::env::var("SIPHON_MODEL")
                .context("set SIPHON_MODEL to Muse-Glimmer-1.5-30B-NVFP4 directory")?,
        );
        let gpu = Gpu::new(0)?;
        let mut vision = MuseGlimmerVisionCuda::load(&gpu, &model_dir)?;

        // Test single-window (24x32 -> 192 tokens), multi-window (36x40 -> 360 tokens), and
        // worst-case 4K (128x128 -> 4096 tokens, 16,384 raw patches).
        for (grid_h, grid_w) in [(24usize, 32usize), (36usize, 40usize), (128usize, 128usize)] {
            let prepared = synthetic_prepared_image(grid_h, grid_w);
            // Warmup + timed run.
            let _ = vision.encode_image_bf16(&prepared)?;
            assert!(
                vision.scratch.is_none(),
                "VisionScratch must be released immediately after encode_image_bf16"
            );
            let t0 = Instant::now();
            let out_gpu = vision.encode_image_bf16(&prepared)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert!(
                vision.scratch.is_none(),
                "VisionScratch must be released immediately after encode_image_bf16"
            );

            let expected_bytes = prepared.merged_tokens * vision.config().text_hidden_size * 2;
            assert_eq!(out_gpu.len(), expected_bytes);

            let host_bytes = vision.stream().clone_dtoh(&out_gpu)?;
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            let mut sum_sq = 0.0_f64;
            let mut count = 0usize;
            for chunk in host_bytes.as_chunks::<2>().0 {
                let v = bf16::from_le_bytes(*chunk).to_f32();
                assert!(v.is_finite(), "non-finite BF16 value {v} at elem {count}");
                min_v = min_v.min(v);
                max_v = max_v.max(v);
                sum_sq += f64::from(v) * f64::from(v);
                count += 1;
            }
            let rms = (sum_sq / count as f64).sqrt();
            // After weightless RMSNorm (perception_emb_norm), RMS of every token row must be ~1.0!
            assert!(
                (rms - 1.0).abs() < 0.05,
                "expected post-perception_emb_norm RMS ~ 1.0, got {rms}"
            );
            eprintln!(
                "[muse-glimmer-vision-cuda] test ok: {grid_h}x{grid_w} -> {} merged tokens -> [{}, {}] BF16, rms={:.4}, range=[{:.3}, {:.3}], weight_vram={:.2} GiB, dequant_scratch={:.2} MiB, worst_case_scratch={:.2} MiB, latency={:.2} ms",
                prepared.merged_tokens,
                prepared.merged_tokens,
                vision.config().text_hidden_size,
                rms,
                min_v,
                max_v,
                vision.weight_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                vision.dequant_scratch_bytes() as f64 / (1024.0 * 1024.0),
                MuseGlimmerVisionCuda::worst_case_scratch_bytes(vision.config()) as f64
                    / (1024.0 * 1024.0),
                elapsed_ms,
            );
        }
        Ok(())
    }
}
