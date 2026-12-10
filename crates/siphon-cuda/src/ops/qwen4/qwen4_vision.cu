// Kernels for Qwen 4 MoE's 27-layer vision encoder (`Qwen3VLVisionModel` / `qwen4_moe_vision`):
//   - F32 -> BF16 patch upload conversion
//   - Fused patch bias + 48x48 bilinear position embedding + LayerNorm (dim = 1152)
//   - Fused QKV bias + 2D NeoX vision RoPE (head_dim = 72, half = 36) + Q scale + head-major pad-to-80
//   - Flash-style bidirectional attention (16 heads, head_dim = 72, mma.sync.m16n8k16)
//   - Fused F32 residual update + LayerNorm (dim = 1152)
//   - Bias + GELU (tanh approximation for block MLPs, exact erf for spatial merger)
//   - In-place bias add (merger fc2 output)
//
// Plain sm_80 PTX only (`mma.sync`, `ldmatrix`, `cp.async`), so this compiles cleanly for both
// Blackwell (`sm_120a`) and Ada (`sm_89`).

#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kDim = 1152;
constexpr int kHeads = 16;
constexpr int kHeadDim = 72;
constexpr int kHeadDimPad = 80;
constexpr int kTableSide = 48;
constexpr int kRowThreads = 288;  // 9 warps, 4 cols/thread -> 288 * 4 = 1152 exact.
constexpr int kPerThread = kDim / kRowThreads;
static_assert(kPerThread == 4);
static_assert(kRowThreads == kHeads * 18);

__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 rb(float x) { return __float2bfloat16_rn(x); }

__device__ __forceinline__ void load4(const __nv_bfloat16* p, float (&v)[4]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    v[0] = __low2float(a);
    v[1] = __high2float(a);
    v[2] = __low2float(b);
    v[3] = __high2float(b);
}

__device__ __forceinline__ void store4(__nv_bfloat16* p, const float (&v)[4]) {
    __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]);
    __nv_bfloat162 b = __floats2bfloat162_rn(v[2], v[3]);
    uint2 raw;
    raw.x = *reinterpret_cast<uint32_t*>(&a);
    raw.y = *reinterpret_cast<uint32_t*>(&b);
    *reinterpret_cast<uint2*>(p) = raw;
}

// Row and column of patch `p` in a `grid_h x grid_w` grid stored in 2x2 spatial-merge order.
__device__ __forceinline__ void patch_cell(int p, int grid_h, int grid_w, int& row, int& col) {
    const int within = p % (grid_h * grid_w);
    const int blocks_w = grid_w / 2;
    const int block = within / 4;
    row = (block / blocks_w) * 2 + (within / 2) % 2;
    col = (block % blocks_w) * 2 + within % 2;
}

// Block-wide sum across kRowThreads (9 warps = 288 threads).
__device__ __forceinline__ float block_sum(float v, float* shared) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = v;
    __syncthreads();
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < kRowThreads / 32; ++w) total += shared[w];
    return total;
}

__device__ __forceinline__ void layer_norm(float (&v)[4], const __nv_bfloat16* w,
                                           const __nv_bfloat16* b, int col, float eps,
                                           float* shared) {
    const float mean = block_sum(v[0] + v[1] + v[2] + v[3], shared) / float(kDim);
    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float d = v[i] - mean;
        sq += d * d;
    }
    const float rstd = rsqrtf(block_sum(sq, shared) / float(kDim) + eps);
    float wv[4], bv[4];
    load4(w + col, wv);
    load4(b + col, bv);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = (v[i] - mean) * rstd * wv[i] + bv[i];
}

}  // namespace

// Converts `n` F32 values to BF16 (`n` a multiple of 4).
extern "C" __global__ void qwen4_vision_f32_to_bf16(const float* __restrict__ in,
                                                    __nv_bfloat16* __restrict__ out,
                                                    long long n) {
    const long long stride = (long long)gridDim.x * blockDim.x * 4;
    for (long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 4; i < n;
         i += stride) {
        const float4 v = *reinterpret_cast<const float4*>(in + i);
        const float a[4] = {v.x, v.y, v.z, v.w};
        store4(out + i, a);
    }
}

// Fused patch bias + 48x48 bilinear position embedding interpolation (matching
// `pos_embed_interpolate_native`: linspace(0, 47, grid_h/w)) -> F32 residual `x`,
// and `xn = BF16(LayerNorm(x, ln1_w, ln1_b, eps))`. One block (288 threads) per patch row.
extern "C" __global__ void __launch_bounds__(kRowThreads)
qwen4_vision_embed(const __nv_bfloat16* __restrict__ patch_emb,
                   const __nv_bfloat16* __restrict__ patch_bias,
                   const __nv_bfloat16* __restrict__ pos_table,
                   const __nv_bfloat16* __restrict__ ln1_w,
                   const __nv_bfloat16* __restrict__ ln1_b, int grid_h, int grid_w, float eps,
                   float* __restrict__ x, __nv_bfloat16* __restrict__ xn) {
    __shared__ float shared[kRowThreads / 32];
    const int r = blockIdx.x;
    const int col = threadIdx.x * kPerThread;
    int row, column;
    patch_cell(r, grid_h, grid_w, row, column);

    const float h_idx =
        (grid_h > 1) ? (float(row) * float(kTableSide - 1) / float(grid_h - 1)) : 0.f;
    const float w_idx =
        (grid_w > 1) ? (float(column) * float(kTableSide - 1) / float(grid_w - 1)) : 0.f;
    const int hf = int(h_idx);
    const int wf = int(w_idx);
    const int hc = min(hf + 1, kTableSide - 1);
    const int wc = min(wf + 1, kTableSide - 1);
    const float dh = h_idx - float(hf);
    const float dw = w_idx - float(wf);
    const float w11 = bf(rb(dh * dw));
    const float w10 = bf(rb(dh - dh * dw));
    const float w01 = bf(rb(dw - dh * dw));
    const float w00 = bf(rb(1.f - dh - (dw - dh * dw)));

    float e00[4], e01[4], e10[4], e11[4];
    load4(pos_table + size_t(hf * kTableSide + wf) * kDim + col, e00);
    load4(pos_table + size_t(hf * kTableSide + wc) * kDim + col, e01);
    load4(pos_table + size_t(hc * kTableSide + wf) * kDim + col, e10);
    load4(pos_table + size_t(hc * kTableSide + wc) * kDim + col, e11);

    float pe[4], pb[4];
    const size_t base = size_t(r) * kDim + col;
    load4(patch_emb + base, pe);
    load4(patch_bias + col, pb);

    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float pos_val = bf(rb(e00[i] * w00 + e01[i] * w01 + e10[i] * w10 + e11[i] * w11));
        v[i] = bf(rb(pe[i] + pb[i])) + pos_val;
    }
    *reinterpret_cast<float4*>(x + base) = make_float4(v[0], v[1], v[2], v[3]);
    layer_norm(v, ln1_w, ln1_b, col, eps, shared);
    store4(xn + base, v);
}

// Fused F32 residual update `x += delta + bias` followed by optional LayerNorm -> BF16 `out`.
// When `ln_w == nullptr`, writes `BF16(x)`. One block (288 threads) per row.
extern "C" __global__ void __launch_bounds__(kRowThreads)
qwen4_vision_residual_norm(float* __restrict__ x, const __nv_bfloat16* __restrict__ delta,
                           const __nv_bfloat16* __restrict__ bias,
                           const __nv_bfloat16* __restrict__ ln_w,
                           const __nv_bfloat16* __restrict__ ln_b, float eps,
                           __nv_bfloat16* __restrict__ out) {
    __shared__ float shared[kRowThreads / 32];
    const int col = threadIdx.x * kPerThread;
    const size_t base = size_t(blockIdx.x) * kDim + col;
    const float4 x4 = *reinterpret_cast<const float4*>(x + base);
    float v[4] = {x4.x, x4.y, x4.z, x4.w};
    if (delta != nullptr) {
        float d[4], b[4];
        load4(delta + base, d);
        load4(bias + col, b);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] += d[i] + b[i];
        *reinterpret_cast<float4*>(x + base) = make_float4(v[0], v[1], v[2], v[3]);
    }
    if (ln_w != nullptr) layer_norm(v, ln_w, ln_b, col, eps, shared);
    store4(out + base, v);
}

// Splits fused QKV GEMM output `[B * S, 3 * 1152]` (layout `[Q(1152), K(1152), V(1152)]`),
// adds `qkv_bias[3456]`, applies 2D NeoX vision RoPE (`head_dim = 72`, `half = 36`:
// dims `0..18` use row, `18..36` use col, `inv_freq[j] = 10000^(-2j/36)`), scales Q by
// `1/sqrt(72)`, and writes head-major padded `[B, 16, S, 80]` buffers (`q_hm`, `k_hm`, `v_hm`)
// with columns `72..79` zeroed for aligned 16-byte FlashAttention loads.
// `seq_len` is the per-frame patch count `S = grid_h * grid_w`.
//
// Launch: grid = B * S, block = 288 (= 16 heads * 18 threads/head).
extern "C" __global__ void __launch_bounds__(kRowThreads)
qwen4_vision_qkv_rope(const __nv_bfloat16* __restrict__ qkv,
                      const __nv_bfloat16* __restrict__ qkv_bias,
                      __nv_bfloat16* __restrict__ q_hm, __nv_bfloat16* __restrict__ k_hm,
                      __nv_bfloat16* __restrict__ v_hm, int seq_len, int grid_h, int grid_w) {
    __shared__ float s_ch[18], s_sh[18], s_cw[18], s_sw[18];
    const int r = blockIdx.x;
    const int h = threadIdx.x / 18;
    const int j = threadIdx.x % 18;
    if (threadIdx.x < 18) {
        int pos_h, pos_w;
        patch_cell(r, grid_h, grid_w, pos_h, pos_w);
        const float inv_freq = 1.f / powf(10000.f, float(2 * j) / 36.f);
        float cs_h, sn_h, cs_w, sn_w;
        sincosf(float(pos_h) * inv_freq, &sn_h, &cs_h);
        sincosf(float(pos_w) * inv_freq, &sn_w, &cs_w);
        // Match BF16 cos/sin rounding from PyTorch reference.
        s_ch[j] = bf(rb(cs_h));
        s_sh[j] = bf(rb(sn_h));
        s_cw[j] = bf(rb(cs_w));
        s_sw[j] = bf(rb(sn_w));
    }
    __syncthreads();
    const float cs_h = s_ch[j];
    const float sn_h = s_sh[j];
    const float cs_w = s_cw[j];
    const float sn_w = s_sw[j];

    const float q_scale = 0.11785113019775793f;  // 1 / sqrt(72)
    const size_t row_qkv = size_t(r) * (3 * kDim);
    const int h_off = h * kHeadDim;
    const int batch_idx = r / seq_len;
    const int local_r = r - batch_idx * seq_len;
    const size_t hm_base =
        ((size_t(batch_idx) * kHeads + size_t(h)) * size_t(seq_len) + size_t(local_r)) *
        kHeadDimPad;

    // Indices within head: (j, j+36) rotated by pos_h; (j+18, j+54) rotated by pos_w.
    const int d0 = j;
    const int d1 = j + 36;
    const int d2 = j + 18;
    const int d3 = j + 54;

    // Q (offset 0) and K (offset kDim).
#pragma unroll
    for (int which = 0; which < 2; ++which) {
        const size_t src_off = row_qkv + size_t(which * kDim + h_off);
        const int b_off = which * kDim + h_off;
        const float x0 = bf(rb(bf(qkv[src_off + d0]) + bf(qkv_bias[b_off + d0])));
        const float x1 = bf(rb(bf(qkv[src_off + d1]) + bf(qkv_bias[b_off + d1])));
        const float x2 = bf(rb(bf(qkv[src_off + d2]) + bf(qkv_bias[b_off + d2])));
        const float x3 = bf(rb(bf(qkv[src_off + d3]) + bf(qkv_bias[b_off + d3])));

        float y0 = x0 * cs_h - x1 * sn_h;
        float y1 = x1 * cs_h + x0 * sn_h;
        float y2 = x2 * cs_w - x3 * sn_w;
        float y3 = x3 * cs_w + x2 * sn_w;
        if (which == 0) {
            y0 = bf(rb(y0)) * q_scale;
            y1 = bf(rb(y1)) * q_scale;
            y2 = bf(rb(y2)) * q_scale;
            y3 = bf(rb(y3)) * q_scale;
        }
        __nv_bfloat16* dst = (which == 0) ? q_hm : k_hm;
        dst[hm_base + d0] = rb(y0);
        dst[hm_base + d1] = rb(y1);
        dst[hm_base + d2] = rb(y2);
        dst[hm_base + d3] = rb(y3);
    }

    // V (offset 2 * kDim).
    const size_t v_src = row_qkv + size_t(2 * kDim + h_off);
    const int v_b = 2 * kDim + h_off;
    v_hm[hm_base + d0] = rb(bf(qkv[v_src + d0]) + bf(qkv_bias[v_b + d0]));
    v_hm[hm_base + d1] = rb(bf(qkv[v_src + d1]) + bf(qkv_bias[v_b + d1]));
    v_hm[hm_base + d2] = rb(bf(qkv[v_src + d2]) + bf(qkv_bias[v_b + d2]));
    v_hm[hm_base + d3] = rb(bf(qkv[v_src + d3]) + bf(qkv_bias[v_b + d3]));

    // Zero pad columns 72..79 for aligned 16-byte FlashAttention loads.
    if (j < 8) {
        const __nv_bfloat16 zero = rb(0.f);
        q_hm[hm_base + kHeadDim + j] = zero;
        k_hm[hm_base + kHeadDim + j] = zero;
        v_hm[hm_base + kHeadDim + j] = zero;
    }
}

// h = BF16(gelu_pytorch_tanh(h + bias)), `cols` columns per row. `n` and `cols` multiples of 4.
extern "C" __global__ void qwen4_vision_gelu_tanh(__nv_bfloat16* __restrict__ h,
                                                  const __nv_bfloat16* __restrict__ bias, int cols,
                                                  long long n) {
    const long long stride = (long long)gridDim.x * blockDim.x * 4;
    for (long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 4; i < n;
         i += stride) {
        float v[4];
        load4(h + i, v);
        if (bias != nullptr) {
            float b[4];
            load4(bias + i % cols, b);
#pragma unroll
            for (int c = 0; c < 4; ++c) v[c] += b[c];
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float x = v[c];
            v[c] = 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
        }
        store4(h + i, v);
    }
}

// h = BF16(gelu_erf(h + bias)), `cols` columns per row (spatial merger fc1).
extern "C" __global__ void qwen4_vision_gelu_erf(__nv_bfloat16* __restrict__ h,
                                                 const __nv_bfloat16* __restrict__ bias, int cols,
                                                 long long n) {
    const long long stride = (long long)gridDim.x * blockDim.x * 4;
    for (long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 4; i < n;
         i += stride) {
        float v[4];
        load4(h + i, v);
        if (bias != nullptr) {
            float b[4];
            load4(bias + i % cols, b);
#pragma unroll
            for (int c = 0; c < 4; ++c) v[c] += b[c];
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            v[c] = 0.5f * v[c] * (1.f + erff(v[c] * 0.70710678118654752f));
        }
        store4(h + i, v);
    }
}

// In-place bias addition `h[r, c] += bias[c]` (`n` and `cols` multiples of 4).
extern "C" __global__ void qwen4_vision_add_bias(__nv_bfloat16* __restrict__ h,
                                                 const __nv_bfloat16* __restrict__ bias, int cols,
                                                 long long n) {
    const long long stride = (long long)gridDim.x * blockDim.x * 4;
    for (long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 4; i < n;
         i += stride) {
        float v[4], b[4];
        load4(h + i, v);
        load4(bias + i % cols, b);
#pragma unroll
        for (int c = 0; c < 4; ++c) v[c] += b[c];
        store4(h + i, v);
    }
}

// ---------------------------------------------------------------------------------------
// Bidirectional Flash-style attention for Qwen 4 Vision:
//   - 16 heads, head_dim = 72 (padded to 80 in head-major Q/K/V `[16, S, 80]`)
//   - Writes `[S, 1152]` row-major BF16 output directly ready for `attn.proj` GEMM
//   - Uses `mma.sync.aligned.m16n8k16` + 2-stage `cp.async` (44 KiB SMEM, 0 register spills)
//
// Launch: grid = (ceil(S / 64), 16, B), block = 128 (4 warps, 16 Q rows per warp).

namespace q4attn {

constexpr int kQRows = 64;
constexpr int kKeys = 64;
constexpr int kThreads = 128;
constexpr int kKChunks = kHeadDimPad / 8;  // 10 chunks of 8 BF16s (16 bytes each).
constexpr int kSmemStride = 88;            // 176 bytes/row: 16B-aligned, minimizes bank conflicts.
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src),
                 "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t (&r)[2], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr));
}

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                    uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}

// Copies a `64 x 80` tile (640 chunks of 16 bytes) for `head` into SMEM `dst` (stride 88).
// 128 threads * 5 chunks = 640 exact!
__device__ __forceinline__ void load_tile_single(const __nv_bfloat16* src_head, int tile_start,
                                                 int seq_len, __nv_bfloat16* dst) {
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const int idx = i * kThreads + threadIdx.x;  // 0..639
        const int row = idx / kKChunks;              // 0..63
        const int chunk = idx % kKChunks;            // 0..9
        const int g_row = tile_start + row;
        const bool valid = g_row < seq_len;
        const __nv_bfloat16* g_ptr =
            src_head + size_t(valid ? g_row : 0) * kHeadDimPad + chunk * 8;
        cp_async16(smem_addr(dst + row * kSmemStride + chunk * 8), g_ptr, valid);
    }
}

}  // namespace q4attn

extern "C" __global__ void __launch_bounds__(q4attn::kThreads)
qwen4_vision_attention(const __nv_bfloat16* __restrict__ q_hm,
                       const __nv_bfloat16* __restrict__ k_hm,
                       const __nv_bfloat16* __restrict__ v_hm, __nv_bfloat16* __restrict__ out,
                       int seq_len) {
    using namespace q4attn;
    // 2 stages * 2 buffers (K, V) * 64 * 88 * 2B = 45,056 bytes (< 48 KiB default SMEM).
    __shared__ __align__(16) __nv_bfloat16 sk[2][kKeys * kSmemStride];
    __shared__ __align__(16) __nv_bfloat16 sv[2][kKeys * kSmemStride];

    const int q_tile = blockIdx.x * kQRows;
    const int head = blockIdx.y;
    const int batch = blockIdx.z;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int warp_q = q_tile + warp * 16;

    const size_t head_stride = size_t(seq_len) * kHeadDimPad;
    const size_t batch_head = size_t(batch) * kHeads + size_t(head);
    const __nv_bfloat16* q_head = q_hm + batch_head * head_stride;
    const __nv_bfloat16* k_head = k_hm + batch_head * head_stride;
    const __nv_bfloat16* v_head = v_hm + batch_head * head_stride;

    // Load Q tile into sk[0] temporarily, then into per-warp MMA fragments `q_frag[5][4]`.
    load_tile_single(q_head, q_tile, seq_len, sk[0]);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t q_frag[5][4];
    const int q_row_base = warp * 16 + (lane & 15);
    const int q_col_half = (lane >> 4) * 8;
#pragma unroll
    for (int kt = 0; kt < 5; ++kt) {
        const __nv_bfloat16* ptr = sk[0] + q_row_base * kSmemStride + kt * 16 + q_col_half;
        ldmatrix_x4(q_frag[kt], smem_addr(ptr));
    }
    __syncthreads();

    // Prime stage 0 of K and V.
    const int num_tiles = (seq_len + kKeys - 1) / kKeys;
    load_tile_single(k_head, 0, seq_len, sk[0]);
    load_tile_single(v_head, 0, seq_len, sv[0]);
    cp_async_commit();

    float o_acc[9][4];
#pragma unroll
    for (int n = 0; n < 9; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) o_acc[n][i] = 0.f;
    }
    float row_max[2] = {-1e30f, -1e30f};
    float row_sum[2] = {0.f, 0.f};

    const int lane_group = lane >> 2;  // 0..7
    const int lane_col = (lane & 3) * 2;

    for (int t = 0; t < num_tiles; ++t) {
        const int cur = t & 1;
        const int nxt = cur ^ 1;
        if (t + 1 < num_tiles) {
            load_tile_single(k_head, (t + 1) * kKeys, seq_len, sk[nxt]);
            load_tile_single(v_head, (t + 1) * kKeys, seq_len, sv[nxt]);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // Scores S[16, 64] = Q[16, 80] * K[64, 80]^T: 8 tiles of N=8.
        float scores[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            scores[nt][0] = 0.f;
            scores[nt][1] = 0.f;
            scores[nt][2] = 0.f;
            scores[nt][3] = 0.f;
        }
#pragma unroll
        for (int kt = 0; kt < 5; ++kt) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int k_row = nt * 8 + (lane & 7);
                const int k_col = kt * 16 + ((lane >> 3) & 1) * 8;
                uint32_t kb[2];
                ldmatrix_x2(kb, smem_addr(sk[cur] + k_row * kSmemStride + k_col));
                mma(scores[nt], q_frag[kt], kb[0], kb[1]);
            }
        }

        // Mask keys past seq_len.
        const int key_base = t * kKeys;
        if (key_base + kKeys > seq_len) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = key_base + nt * 8 + lane_col;
                const int c1 = c0 + 1;
                if (c0 >= seq_len) {
                    scores[nt][0] = -1e30f;
                    scores[nt][2] = -1e30f;
                }
                if (c1 >= seq_len) {
                    scores[nt][1] = -1e30f;
                    scores[nt][3] = -1e30f;
                }
            }
        }

        // Online softmax row max across 4 threads per row (lane & 3).
        float m_tile[2] = {-1e30f, -1e30f};
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            m_tile[0] = fmaxf(m_tile[0], fmaxf(scores[nt][0], scores[nt][1]));
            m_tile[1] = fmaxf(m_tile[1], fmaxf(scores[nt][2], scores[nt][3]));
        }
        m_tile[0] = fmaxf(m_tile[0], __shfl_xor_sync(0xffffffffu, m_tile[0], 1));
        m_tile[0] = fmaxf(m_tile[0], __shfl_xor_sync(0xffffffffu, m_tile[0], 2));
        m_tile[1] = fmaxf(m_tile[1], __shfl_xor_sync(0xffffffffu, m_tile[1], 1));
        m_tile[1] = fmaxf(m_tile[1], __shfl_xor_sync(0xffffffffu, m_tile[1], 2));

        const float m_new0 = fmaxf(row_max[0], m_tile[0]);
        const float m_new1 = fmaxf(row_max[1], m_tile[1]);
        const float rescale0 = exp2f((row_max[0] - m_new0) * kLog2e);
        const float rescale1 = exp2f((row_max[1] - m_new1) * kLog2e);
        row_max[0] = m_new0;
        row_max[1] = m_new1;
        row_sum[0] *= rescale0;
        row_sum[1] *= rescale1;

#pragma unroll
        for (int dn = 0; dn < 9; ++dn) {
            o_acc[dn][0] *= rescale0;
            o_acc[dn][1] *= rescale0;
            o_acc[dn][2] *= rescale1;
            o_acc[dn][3] *= rescale1;
        }

        // Exponentiate scores -> BF16 P fragments [4 k-tiles of 16][4 u32].
        const float m_new0_l2 = m_new0 * kLog2e;
        const float m_new1_l2 = m_new1 * kLog2e;
        uint32_t p_frag[4][4];
        float l_tile0 = 0.f, l_tile1 = 0.f;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int n0 = kt * 2;
            const int n1 = kt * 2 + 1;
            const float p00 = exp2f(fmaf(scores[n0][0], kLog2e, -m_new0_l2));
            const float p01 = exp2f(fmaf(scores[n0][1], kLog2e, -m_new0_l2));
            const float p02 = exp2f(fmaf(scores[n0][2], kLog2e, -m_new1_l2));
            const float p03 = exp2f(fmaf(scores[n0][3], kLog2e, -m_new1_l2));
            const float p10 = exp2f(fmaf(scores[n1][0], kLog2e, -m_new0_l2));
            const float p11 = exp2f(fmaf(scores[n1][1], kLog2e, -m_new0_l2));
            const float p12 = exp2f(fmaf(scores[n1][2], kLog2e, -m_new1_l2));
            const float p13 = exp2f(fmaf(scores[n1][3], kLog2e, -m_new1_l2));
            l_tile0 += p00 + p01 + p10 + p11;
            l_tile1 += p02 + p03 + p12 + p13;
            p_frag[kt][0] = pack(p00, p01);
            p_frag[kt][1] = pack(p02, p03);
            p_frag[kt][2] = pack(p10, p11);
            p_frag[kt][3] = pack(p12, p13);
        }
        l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 1);
        l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 2);
        l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 1);
        l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 2);
        row_sum[0] += l_tile0;
        row_sum[1] += l_tile1;

        // O[16, 72] += P[16, 64] * V[64, 72]: 4 k-tiles of 16, 9 n-tiles of 8 (= 72 exact).
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
            for (int dn = 0; dn < 9; ++dn) {
                const int v_row = kt * 16 + (lane & 15);
                const int v_col = dn * 8;
                uint32_t vb[2];
                ldmatrix_x2_trans(vb, smem_addr(sv[cur] + v_row * kSmemStride + v_col));
                mma(o_acc[dn], p_frag[kt], vb[0], vb[1]);
            }
        }
        __syncthreads();
    }

    // Normalize and write `[B, S, 1152]` row-major BF16 directly.
    const float inv0 = 1.f / row_sum[0];
    const float inv1 = 1.f / row_sum[1];
    const int r0 = warp_q + lane_group;
    const int r1 = r0 + 8;
    const int h_col = head * kHeadDim;
    __nv_bfloat16* out_batch = out + size_t(batch) * size_t(seq_len) * kDim;
    if (r0 < seq_len) {
        __nv_bfloat16* dst0 = out_batch + size_t(r0) * kDim + h_col;
#pragma unroll
        for (int dn = 0; dn < 9; ++dn) {
            const int c = dn * 8 + lane_col;
            *reinterpret_cast<__nv_bfloat162*>(dst0 + c) =
                __floats2bfloat162_rn(o_acc[dn][0] * inv0, o_acc[dn][1] * inv0);
        }
    }
    if (r1 < seq_len) {
        __nv_bfloat16* dst1 = out_batch + size_t(r1) * kDim + h_col;
#pragma unroll
        for (int dn = 0; dn < 9; ++dn) {
            const int c = dn * 8 + lane_col;
            *reinterpret_cast<__nv_bfloat162*>(dst1 + c) =
                __floats2bfloat162_rn(o_acc[dn][2] * inv1, o_acc[dn][3] * inv1);
        }
    }
}
