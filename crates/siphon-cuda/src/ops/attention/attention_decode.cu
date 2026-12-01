#include "attention_common.cuh"

// bias[h, r] = sum_k rel[h, k] * table[k, r] for rel [24, 16] and table
// [16, extent], written as BF16 [24, extent]. One thread per output.
extern "C" __global__ void __launch_bounds__(256)
relative_bias_bf16(const __nv_bfloat16* rel, const __nv_bfloat16* table, __nv_bfloat16* bias, int extent) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = blockIdx.y;
    if (r >= extent) {
        return;
    }
    float a[kRelDim];
    float b[kRelDim];
#pragma unroll
    for (int k = 0; k < kRelDim; ++k) {
        a[k] = __bfloat162float(rel[h * kRelDim + k]);
        b[k] = __bfloat162float(table[size_t(k) * extent + r]);
    }
    bias[h * extent + r] = __float2bfloat16(relative_bias_dot(a, b));
}

// The bias of `rows` = gridDim.x rows at once: rel [rows, 24, 16] and table
// [16, extent] give bias [rows, 24, extent], each value as relative_bias_bf16
// computes it, bit for bit. Block i takes row i. Thread t keeps table columns
// 4t..4t+3 (and those 4 * blockDim.x further on) in registers and computes
// them for all 24 heads, writing 4 values at a time. `extent` is a multiple
// of 4.
extern "C" __global__ void __launch_bounds__(256)
relative_bias_rows_bf16(const __nv_bfloat16* rel, const __nv_bfloat16* table, __nv_bfloat16* bias, int extent) {
    __shared__ __align__(16) float rel_s[kHeads * kRelDim];
    const size_t row = blockIdx.x;
    for (int i = threadIdx.x; i < kHeads * kRelDim; i += blockDim.x) {
        rel_s[i] = __bfloat162float(rel[row * kHeads * kRelDim + i]);
    }
    __syncthreads();
    for (int c = 4 * threadIdx.x; c < extent; c += 4 * blockDim.x) {
        float t[4][kRelDim];
#pragma unroll
        for (int k = 0; k < kRelDim; ++k) {
            float v[4];
            unpack_bf16x4(*reinterpret_cast<const uint2*>(table + size_t(k) * extent + c), v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                t[j][k] = v[j];
            }
        }
#pragma unroll 2
        for (int h = 0; h < kHeads; ++h) {
            float r[kRelDim];
#pragma unroll
            for (int k = 0; k < kRelDim; k += 4) {
                const float4 x = *reinterpret_cast<const float4*>(&rel_s[h * kRelDim + k]);
                r[k] = x.x;
                r[k + 1] = x.y;
                r[k + 2] = x.z;
                r[k + 3] = x.w;
            }
            uint32_t packed[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const __nv_bfloat162 pair =
                    __floats2bfloat162_rn(relative_bias_dot(r, t[2 * j]), relative_bias_dot(r, t[2 * j + 1]));
                packed[j] = *reinterpret_cast<const uint32_t*>(&pair);
            }
            *reinterpret_cast<uint2*>(bias + (row * kHeads + h) * extent + c) = make_uint2(packed[0], packed[1]);
        }
    }
}

// Writes one token's k and v ([8, 128] each) into the caches ([slots, 8, 128])
// at slot *position mod slots. One block of 128 threads, 8 elements per thread.
extern "C" __global__ void __launch_bounds__(128)
kv_append_bf16(const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
               const unsigned* position, unsigned slots) {
    const size_t i = threadIdx.x * 8;
    const size_t dst = size_t(*position % slots) * kKvRow + i;
    *reinterpret_cast<uint4*>(k_cache + dst) = *reinterpret_cast<const uint4*>(k + i);
    *reinterpret_cast<uint4*>(v_cache + dst) = *reinterpret_cast<const uint4*>(v + i);
}

// The FP8 variant of `kv_append_bf16`: rounds each BF16 value to E4M3, nearest
// even and saturated to +-448, without a scale. Keys are L2-clipped to norm
// sqrt(512) and values RMS-normed per head, so no element exceeds 22.7 and
// saturation never happens. E4M3 keeps 3 mantissa bits (relative error at most
// 2^-4) down to 2^-6; smaller elements round to multiples of 2^-9.
extern "C" __global__ void __launch_bounds__(128)
kv_append_fp8(const __nv_bfloat16* k, const __nv_bfloat16* v, uint8_t* k_cache, uint8_t* v_cache,
              const unsigned* position, unsigned slots) {
    const size_t i = threadIdx.x * 8;
    const size_t dst = size_t(*position % slots) * kKvRow + i;
    float x[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(k + i), x);
    *reinterpret_cast<uint2*>(k_cache + dst) =
        make_uint2(pack_e4m3x4(x[0], x[1], x[2], x[3]), pack_e4m3x4(x[4], x[5], x[6], x[7]));
    unpack_bf16x8(*reinterpret_cast<const uint4*>(v + i), x);
    *reinterpret_cast<uint2*>(v_cache + dst) =
        make_uint2(pack_e4m3x4(x[0], x[1], x[2], x[3]), pack_e4m3x4(x[4], x[5], x[6], x[7]));
}

namespace {

// The helpers below repeat those of the same names in norm.cu and
// elementwise.cu, so that the fused decode step rounds exactly as
// attention_post_bf16 and attention_gate_bf16 do.

// Metal's `simd_sum`: a butterfly over lane offsets 1, 2, 4, 8, 16.
__device__ __forceinline__ float warp_sum_metal(float v) {
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// `states * min(threshold / (norm + 1e-6), 1)` with MLX's F32 constants.
__device__ __forceinline__ float l2_clip_factor(float sum_squares, float threshold) {
    const float norm = __fsqrt_rn(sum_squares);
    return fminf(__fdiv_rn(threshold, __fadd_rn(norm, 1e-6f)), 1.f);
}

// The L2 clip's sum for one 128-wide head: each lane adds its 4 rounded
// squares, then a warp sum.
__device__ __forceinline__ float l2_sum_128(const float (&v)[4]) {
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc = __fadd_rn(acc, __fmul_rn(v[i], v[i]));
    }
    return warp_sum_metal(acc);
}

__device__ __forceinline__ float fma_sum_squares(const float (&v)[4]) {
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc = fmaf(v[i], v[i], acc);
    }
    return acc;
}

__device__ __forceinline__ float inv_rms_f32(float sum_squares, int n, float eps) {
    return 1.f / sqrtf(sum_squares / static_cast<float>(n) + eps);
}

// The `FullAttention` query scale at `position`.
__device__ __forceinline__ float log_scale_tau(uint32_t position, float alpha, float n_floor) {
    const float pos = float(position);
    const float ratio = fmaxf(__fdiv_rn(__fadd_rn(pos, 1.f), n_floor), 1.f);
    return __fadd_rn(1.f, __fmul_rn(alpha, __logf(ratio)));
}


// conv_step::short_conv_window with the channel's 4 taps in registers: the
// BF16 output as F32.
__device__ __forceinline__ float short_conv_taps(const float (&win)[conv_step::kKernel],
                                                 const float (&taps)[conv_step::kKernel]) {
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < conv_step::kKernel; ++k) {
        acc = __fadd_rn(acc, __fmul_rn(conv_step::round_bf16(win[k]), taps[k]));
    }
    const float conv = conv_step::round_bf16(acc);
    return conv_step::round_bf16(
        __fdiv_rn(__fadd_rn(conv, win[conv_step::kKernel - 1]), conv_step::kShortDivisor));
}

// conv_step::dynamic_conv_window with the channel's F32 static weights and the
// row's BF16 dynamic taps, per lag, in registers: the BF16 output as F32.
__device__ __forceinline__ float dynamic_conv_taps(const float (&win)[conv_step::kKernel],
                                                   const float (&statics)[conv_step::kKernel],
                                                   const float (&dynamic)[conv_step::kKernel]) {
    float acc = 0.f;
#pragma unroll
    for (int lag = 0; lag < conv_step::kKernel; ++lag) {
        const float w = __fadd_rn(statics[lag], dynamic[lag]);
        acc = __fadd_rn(acc, __fmul_rn(win[conv_step::kKernel - 1 - lag], w));
    }
    return conv_step::round_bf16(
        __fdiv_rn(__fadd_rn(acc, win[conv_step::kKernel - 1]), conv_step::kDynamicDivisor));
}

// Inputs of the fused decode step (`decode_step_bf16`) beyond those of decode
// attention: those of attention_post_bf16, the bias table, the gate and the
// caches to append to.
template <class F>
struct StepInputs {
    const __nv_bfloat16* k_raw;
    const __nv_bfloat16* v_raw;
    const __nv_bfloat16* k_weight;
    const __nv_bfloat16* v_weight;
    const __nv_bfloat16* k_dynamic;
    const __nv_bfloat16* v_dynamic;
    const float* k_static;
    const float* v_static;
    float* k_state;
    float* v_state;
    const __nv_bfloat16* q_raw;
    const __nv_bfloat16* q_scale;
    const __nv_bfloat16* r_raw;
    const __nv_bfloat16* r_scale;
    const __nv_bfloat16* table;
    const __nv_bfloat16* gate;
    typename F::Elem* k_cache;
    typename F::Elem* v_cache;
    int log_scale;
    float alpha;
    float n_floor;
    float qk_threshold;
    float rel_threshold;
    float eps;
};

// Table columns [16] of this lane's keys in the tile that starts at slot
// `first`, as BF16 bits: key lane + 32 j at distance d < extent gets
// table[:, d]. Other entries are left alone; the score phase skips their
// bias. The bits stay unconverted so that nothing waits for the loads until
// the score phase.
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

// Writes the step's new key and value row of this block's KV head over row
// `row` of the tile in `stage`. Each thread rewrites the chunks it copied in
// load_tile, after its own copies have landed, so the barrier that follows
// publishes them with the rest of the tile.
template <class F>
__device__ __forceinline__ void patch_tile(DecodeShared<F>& sm, int stage, int row) {
    constexpr int kChunks = DecodeShared<F>::kChunks;
    constexpr int kElems = F::kChunkStride;
    constexpr int kRow = F::kRowElems;
#pragma unroll
    for (int k = 0; k < F::kTile * kChunks / kThreads; ++k) {
        const int i = threadIdx.x + k * kThreads;
        if (i / kChunks == row) {
            const int chunk = i % kChunks;
            *reinterpret_cast<uint4*>(&sm.k[stage][row * kRow + decode_k_chunk<F>(chunk, row) * kElems]) =
                *reinterpret_cast<const uint4*>(&sm.new_k[chunk * kElems]);
            *reinterpret_cast<uint4*>(&sm.v[stage][row * kRow + chunk * kElems]) =
                *reinterpret_cast<const uint4*>(&sm.new_v[chunk * kElems]);
        }
    }
    if constexpr (F::kFp4) {
        // The threads that copied row `row`'s scales in load_tile.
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

// Decode attention of one token over a KV cache, for all 24 query heads.
//
// Block (g, j) handles KV head g = blockIdx.x and its query heads 3g..3g+2
// over split j = blockIdx.y of the cache slots. The n = min(p + 1, slots) live
// slots are cut into gridDim.y contiguous splits of whole tiles; splits past
// the last live slot hold no keys, and their blocks exit at once. The launch
// therefore stays the same at every position p = *position_ptr, and a captured
// graph serves them all.
//
// Within a block, for each tile of T = 32 (BF16) or 64 (E4M3) keys:
// 1. Warp w multiplies dims 32w..32w+31 of the 3 queries with the T keys,
//    lane l taking keys l, l + 32, ...
// 2. Warp h < 3 adds the 4 partial scores and the bias of head h, and updates
//    head h's running max over the split. Lane l keeps a running sum over its
//    own keys.
// 3. Every warp rescales its accumulators [3 heads, 4 dims per lane] by the
//    change in each head's max, then adds the weighted values of T / 4 of the
//    tile's keys.
// The next tile's copy runs during the current tile's arithmetic.
//
// Each block writes its unnormalized output, max and sum per head to
// partial_out[h, j, 128], partial_max[h, j] and partial_sum[h, j] (F32). The
// last block of KV head g to finish, counted in counters[g], combines the
// splits of heads 3g..3g+2 into out[h, 128] and resets counters[g] to zero for
// the next call. The sink enters split 0 as a key with score sinks[h] and a
// zero value.
//
// `slots` is the cache size, `window` the sliding window (0 for none) and
// `extent` the bias table width.
//
// With kStep, the block also does the work of the kernels around attention in
// a decode step (see decode_step_bf16), from `step`: q and bias are unused.
template <class F, bool kStep>
__device__ __forceinline__ void decode_attention(const __nv_bfloat16* q, const typename F::Elem* k_cache,
                                                 const typename F::Elem* v_cache, const __nv_bfloat16* bias,
                                                 const __nv_bfloat16* sinks, float* partial_out, float* partial_max,
                                                 float* partial_sum, unsigned* counters, __nv_bfloat16* out,
                                                 const unsigned* position_ptr, unsigned slots, unsigned window,
                                                 unsigned extent, float scale, const StepInputs<F>& step) {
    constexpr int kTile = F::kTile;
    // Keys of a tile each lane scores, and each warp accumulates in the value
    // phase.
    constexpr int kLaneKeys = kTile / 32;
    constexpr int kWarpKeys = kTile / kWarps;
    constexpr int kElems = F::kChunkElems;
    constexpr int kChunks = DecodeShared<F>::kChunks;
    __shared__ DecodeShared<F> sm;
    const int kv_head = blockIdx.x;
    const int split = blockIdx.y;
    const int splits = gridDim.y;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    // The 3 query heads of this block are rows head0..head0+2.
    const int head0 = kv_head * kGroup;
    // Score and softmax state of head h = warp, for warps 0..2.
    const int head = head0 + min(warp, kGroup - 1);
    // With kStep: the relative head of lane l < 3 of warp 2, and the key and
    // value channels c0..c0+3 that each lane of warp 3 computes in the
    // appending block. Index kv is 0 for the key, 1 for the value.
    const int rel_head = head0 + min(lane, kGroup - 1);
    const int c0 = kv_head * kHeadDim + lane * 4;
    const bool is_kv_warp = warp == kWarps - 1;
    const bool is_rel_warp = warp == kGroup - 1;

    // Position is written by the previous step (never by the preceding QKV projections), so
    // inactive split blocks exit immediately before issuing weight loads or waiting on PDL.
    const unsigned position = *position_ptr;
    const unsigned n = min(position + 1, slots);
    const unsigned newest = position % slots;
    // Slots per split: an even share of n, rounded up to whole tiles.
    const unsigned share = (n + splits - 1) / splits;
    const unsigned chunk = (share + kTile - 1) / kTile * kTile;
    const int used = (n + chunk - 1) / chunk;
    if (split >= used) {
        return;
    }
    const unsigned begin = split * chunk;
    const unsigned end = min(begin + chunk, n);
    const int tiles = (end - begin + kTile - 1) / kTile;
    // With kStep, only the block whose split holds the newest slot appends and updates conv.
    const bool appends = kStep && newest - begin < end - begin;

    // With kStep, the weights load first, since they do not depend on the preceding QKV
    // projections. Warp 3 loads the conv weights only in the appending block: 16 BF16 taps
    // [channel, tap] for a static conv, the F32 static weights [lag, channel] for a dynamic one.
    const bool dynamic = step.k_dynamic != nullptr;
    uint2 q_scale_raw;
    uint2 r_scale_raw[kRelDim / 4];
    uint4 taps_raw[2][2];
    float4 statics[2][conv_step::kKernel];
    if constexpr (kStep) {
        q_scale_raw = *reinterpret_cast<const uint2*>(step.q_scale + head * kHeadDim + lane * 4);
#pragma unroll
        for (int i = 0; i < kRelDim / 4; ++i) {
            r_scale_raw[i] = *reinterpret_cast<const uint2*>(step.r_scale + rel_head * kRelDim + 4 * i);
        }
        if (appends && is_kv_warp) {
#pragma unroll
            for (int kv = 0; kv < 2; ++kv) {
                if (dynamic) {
                    const float* weights = kv == 0 ? step.k_static : step.v_static;
#pragma unroll
                    for (int lag = 0; lag < conv_step::kKernel; ++lag) {
                        statics[kv][lag] = *reinterpret_cast<const float4*>(weights + lag * kKvRow + c0);
                    }
                } else {
                    const __nv_bfloat16* weights = kv == 0 ? step.k_weight : step.v_weight;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        taps_raw[kv][i] = *reinterpret_cast<const uint4*>(weights + c0 * conv_step::kKernel + 8 * i);
                    }
                }
            }
        }
    }

    // With kStep, warp 3 loads the raw inputs, conv states [3 rows] and dynamic taps of its
    // key (index 0) and value (1) channels only in the appending block.
    uint16_t gate_raw[kGroup];
    uint2 q_raw;
    uint2 r_raw[kRelDim / 4];
    uint2 x_raw[2];
    float4 state[2][conv_step::kKernel - 1];
    uint2 dynamic_raw[2];
    if constexpr (kStep) {
        // The output projection after this kernel launches with PDL; triggering here lets
        // it launch once every active block has started, 0.04 ms per decode step.
        pdl_trigger();
        pdl_wait();
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            gate_raw[h] = __bfloat16_as_ushort(step.gate[(head0 + h) * kHeadDim + threadIdx.x]);
        }
        q_raw = *reinterpret_cast<const uint2*>(step.q_raw + head * kHeadDim + lane * 4);
        if (is_rel_warp) {
#pragma unroll
            for (int i = 0; i < kRelDim / 4; ++i) {
                r_raw[i] = *reinterpret_cast<const uint2*>(step.r_raw + rel_head * kRelDim + 4 * i);
            }
        }
        if (appends && is_kv_warp) {
#pragma unroll
            for (int kv = 0; kv < 2; ++kv) {
                x_raw[kv] = *reinterpret_cast<const uint2*>((kv == 0 ? step.k_raw : step.v_raw) + c0);
#pragma unroll
                for (int k = 0; k < conv_step::kKernel - 1; ++k) {
                    state[kv][k] =
                        *reinterpret_cast<const float4*>((kv == 0 ? step.k_state : step.v_state) + k * kKvRow + c0);
                }
                if (dynamic) {
                    dynamic_raw[kv] = *reinterpret_cast<const uint2*>((kv == 0 ? step.k_dynamic : step.v_dynamic) +
                                                                      kv_head * conv_step::kKernel);
                }
            }
        }
    }

    constexpr int kStages = DecodeShared<F>::kStages;
    constexpr bool kFp4Mma = F::kFp4 && SIPHON_SM89;
    const bool evict_first = window == 0;
    load_tile(sm, 0, k_cache, v_cache, kv_head, begin, end, evict_first);
    if constexpr (kStages > 2) {
#pragma unroll
        for (int s = 1; s < kStages - 1; ++s) {
            if (s < tiles) {
                load_tile(sm, s, k_cache, v_cache, kv_head, begin + s * kTile, end, evict_first);
            }
        }
    }

    // Whether any slot in tile `[tile_first .. tile_first + kTile - 1]` can have distance < extent.
    const auto tile_may_have_bias = [&](unsigned tile_first) {
        return window != 0 || newest < extent || tile_first + unsigned(kTile) > newest - extent;
    };

    // This warp's quarter of the 3 scaled queries (`qf` on sm_89 NVFP4 uses 4 regs instead of
    // 96 and omits live `rel`/`columns` regs so 4 blocks/SM fit at <= 128 regs/thread).
    float qs[kFp4Mma ? 1 : kGroup][kFp4Mma ? 1 : kWarpDims];
    uint32_t qf[2][2] = {};
    // With kStep: head `head`'s relative state, the table columns of this
    // lane's keys in the current tile, and the output gates (the sigmoids)
    // of this thread's dims.
    float rel[kFp4Mma ? 1 : kRelDim];
    unsigned short columns[kFp4Mma ? 1 : kLaneKeys][kFp4Mma ? 1 : kRelDim];
    float gate[kGroup];
    if constexpr (kStep) {
        if constexpr (!kFp4Mma) {
            if (warp < kGroup && tile_may_have_bias(begin)) {
                load_columns(columns, step.table, extent, begin, end, newest, slots, lane);
            }
        }
        const float tau = step.log_scale ? log_scale_tau(position, step.alpha, step.n_floor) : 1.f;
        // bf16(x * tau) as log_scale_bf16 does it, or x unchanged.
        const auto scaled = [&](float x) {
            return step.log_scale ? conv_step::round_bf16(__fmul_rn(x, tau)) : x;
        };
        if (warp < kGroup) {
            // The query of head `head`: scaled L2 clip and log scale.
            float s[4];
            float sc[4];
            unpack_bf16x4(q_raw, s);
            unpack_bf16x4(q_scale_raw, sc);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[i] = __fmul_rn(s[i], sc[i]);
            }
            const float factor = l2_clip_factor(l2_sum_128(s), step.qk_threshold);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sm.q[warp][lane * 4 + i] = scale * scaled(conv_step::round_bf16(__fmul_rn(s[i], factor)));
            }
        }
        if (is_rel_warp && lane < kGroup) {
            // The relative state of head head0 + lane, summed in order as
            // l2_clip_bf16_16 does.
            float s[kRelDim];
#pragma unroll
            for (int i = 0; i < kRelDim / 4; ++i) {
                float part[4];
                float sc[4];
                unpack_bf16x4(r_raw[i], part);
                unpack_bf16x4(r_scale_raw[i], sc);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s[4 * i + j] = __fmul_rn(part[j], sc[j]);
                }
            }
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < kRelDim; ++i) {
                acc = __fadd_rn(acc, __fmul_rn(s[i], s[i]));
            }
            const float factor = l2_clip_factor(acc, step.rel_threshold);
#pragma unroll
            for (int i = 0; i < kRelDim; ++i) {
                sm.rel[lane][i] = scaled(conv_step::round_bf16(__fmul_rn(s[i], factor)));
            }
        }
        if (appends && is_kv_warp) {
            // The convs, then the L2 clip of the key and the RMS norm of the
            // value, rounded to BF16, then stored in the cache format.
            // win[kv][i]: channel c0 + i's window, oldest row first.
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
                        for (int j = 0; j < 8; ++j) {
                            taps[8 * i + j] = half[j];
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const auto element = [i](float4 v) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; };
#pragma unroll
                    for (int k = 0; k < conv_step::kKernel - 1; ++k) {
                        win[kv][i][k] = element(state[kv][k]);
                    }
                    win[kv][i][conv_step::kKernel - 1] = x[i];
                    if (dynamic) {
                        float lag_statics[conv_step::kKernel];
#pragma unroll
                        for (int lag = 0; lag < conv_step::kKernel; ++lag) {
                            lag_statics[lag] = element(statics[kv][lag]);
                        }
                        y[kv][i] = dynamic_conv_taps(win[kv][i], lag_statics, lag_taps);
                    } else {
                        const float channel_taps[conv_step::kKernel] = {taps[4 * i], taps[4 * i + 1],
                                                                        taps[4 * i + 2], taps[4 * i + 3]};
                        y[kv][i] = short_conv_taps(win[kv][i], channel_taps);
                    }
                }
            }
            const float factor = l2_clip_factor(l2_sum_128(y[0]), step.qk_threshold);
            const float norm = inv_rms_f32(warp_sum_metal(fma_sum_squares(y[1])), kHeadDim, step.eps);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                y[0][i] = conv_step::round_bf16(__fmul_rn(y[0][i], factor));
                y[1][i] = conv_step::round_bf16(y[1][i] * norm);
            }
            if constexpr (F::kFp4) {
                // Lanes 4i..4i+3 (g16) or 8i..8i+7 (g32) hold group i of the head.
#pragma unroll
                for (int kv = 0; kv < 2; ++kv) {
                    float amax = fmaxf(fmaxf(fabsf(y[kv][0]), fabsf(y[kv][1])), fmaxf(fabsf(y[kv][2]), fabsf(y[kv][3])));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    if constexpr (F::kFp4Group == 32) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    }
                    const uint8_t s8 = fp4_scale_of(amax);
                    const float sc = e4m3_value(s8);
                    float x[8] = {};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        x[i] = sc == 0.f ? 0.f : __fdiv_rn(y[kv][i], sc);
                    }
                    const auto code = uint16_t(pack_e2m1x8(x) & 0xffffu);
                    uint8_t* cache = kv == 0 ? step.k_cache : step.v_cache;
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
                F::store4(step.k_cache + row, y[0]);
                F::store4(step.v_cache + row, y[1]);
                F::store4(sm.new_k + lane * 4, y[0]);
                F::store4(sm.new_v + lane * 4, y[1]);
            }
            // Shift the raw inputs into the conv states.
#pragma unroll
            for (int kv = 0; kv < 2; ++kv) {
#pragma unroll
                for (int k = 0; k < conv_step::kKernel - 1; ++k) {
                    *reinterpret_cast<float4*>((kv == 0 ? step.k_state : step.v_state) + k * kKvRow + c0) =
                        make_float4(win[kv][0][k + 1], win[kv][1][k + 1], win[kv][2][k + 1], win[kv][3][k + 1]);
                }
            }
        }
        // Warp 3 takes its gates in the softmax phase of the first tile, where
        // it waits anyway.
        if (!is_kv_warp) {
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                gate[h] = mlx_sigmoid(__uint_as_float(unsigned(gate_raw[h]) << 16));
            }
        }
        __syncthreads();
        if constexpr (kFp4Mma) {
            const int g = lane / 4;
            const int t = lane % 4;
            if (g < kGroup) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int d0 = warp * kWarpDims + ks * 16 + 2 * t;
                    const __half2 h0 = __floats2half2_rn(sm.q[g][d0], sm.q[g][d0 + 1]);
                    const __half2 h1 = __floats2half2_rn(sm.q[g][d0 + 8], sm.q[g][d0 + 9]);
                    qf[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
                    qf[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
                }
            }
        } else {
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
#pragma unroll
                for (int c = 0; c < kWarpDims; ++c) {
                    qs[h][c] = sm.q[h][warp * kWarpDims + c];
                }
            }
#pragma unroll
            for (int k = 0; k < kRelDim; ++k) {
                rel[k] = sm.rel[min(warp, kGroup - 1)][k];
            }
        }
    } else if constexpr (!kFp4Mma) {
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
#pragma unroll
            for (int c = 0; c < kWarpDims / 8; ++c) {
                const uint4 raw =
                    *reinterpret_cast<const uint4*>(q + (head0 + h) * kHeadDim + warp * kWarpDims + c * 8);
                float vals[8];
                unpack_bf16x8(raw, vals);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    qs[h][c * 8 + i] = scale * vals[i];
                }
            }
        }
    }

    if constexpr (F::kFp4 && !kFp4Mma) {
        // Pre-scale qs by 2^+56 once so QK dot products can decode E2M1 directly to
        // F32 * 2^-112 via bit-shifts (zero F2F) and fold 2^+56 into the group scale.
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
#pragma unroll
            for (int c = 0; c < kWarpDims; ++c) {
                qs[h][c] *= 0x1p56f;
            }
        }
    }
    float m = -FLT_MAX;
    float sum = 0.f;
    if (split == 0) {
        m = __bfloat162float(sinks[head]);
        sum = lane == 0 ? 1.f : 0.f;
    }
    float o[kGroup][4] = {};

    for (int t = 0; t < tiles; ++t) {
        const int stage = t % kStages;
        const unsigned first = begin + t * kTile;
        if constexpr (kStages == 4) {
            const int rem = tiles - 1 - t;
            if (rem >= 2) {
                asm volatile("cp.async.wait_group 2;" ::: "memory");
            } else if (rem == 1) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                copy_async_wait_all();
            }
        } else if constexpr (kStages == 3) {
            if (t + 1 < tiles) {
                copy_async_wait_one();
            } else {
                copy_async_wait_all();
            }
        } else {
            copy_async_wait_all();
        }
        if (appends && newest - first < unsigned(kTile)) {
            patch_tile(sm, stage, int(newest - first));
        }
        __syncthreads();
        if (t + kStages - 1 < tiles) {
            load_tile(sm, (t + kStages - 1) % kStages, k_cache, v_cache, kv_head,
                      first + (kStages - 1) * kTile, end, evict_first);
        }

        // 1. Partial scores of keys `0..kTile-1` over this warp's 32 dims.
        if constexpr (kFp4Mma) {
#if SIPHON_SM89
            const int g = lane / 4;
            const int t = lane % 4;
            const int sh = 8 * t;
#pragma unroll
            for (int rt = 0; rt < kTile / 16; ++rt) {
                const int r0 = rt * 16 + g;
                const int r1 = r0 + 8;
                const uint4 v0 = *reinterpret_cast<const uint4*>(
                    sm.k[stage] + r0 * F::kRowElems + decode_k_chunk<F>(warp, r0) * 16);
                const uint4 v1 = *reinterpret_cast<const uint4*>(
                    sm.k[stage] + r1 * F::kRowElems + decode_k_chunk<F>(warp, r1) * 16);
                if constexpr (F::kFp4Group == 32) {
                    float acc[4] = {};
                    decode_mma_f16(acc, e2m1x2_to_f16x2_sm89(v0.x >> sh), e2m1x2_to_f16x2_sm89(v1.x >> sh),
                                   e2m1x2_to_f16x2_sm89(v0.y >> sh), e2m1x2_to_f16x2_sm89(v1.y >> sh), qf[0][0],
                                   qf[0][1]);
                    decode_mma_f16(acc, e2m1x2_to_f16x2_sm89(v0.z >> sh), e2m1x2_to_f16x2_sm89(v1.z >> sh),
                                   e2m1x2_to_f16x2_sm89(v0.w >> sh), e2m1x2_to_f16x2_sm89(v1.w >> sh), qf[1][0],
                                   qf[1][1]);
                    if (t < 2) {
                        const float s0 = e4m3_to_f32_scaled_sm89<0>(sm.ks[stage][r0 * F::kFp4Scales + warp]);
                        const float s1 = e4m3_to_f32_scaled_sm89<0>(sm.ks[stage][r1 * F::kFp4Scales + warp]);
                        if (t == 0) {
                            sm.scores[warp][0][r0] = acc[0] * s0;
                            sm.scores[warp][1][r0] = acc[1] * s0;
                            sm.scores[warp][0][r1] = acc[2] * s1;
                            sm.scores[warp][1][r1] = acc[3] * s1;
                        } else {
                            sm.scores[warp][2][r0] = acc[0] * s0;
                            sm.scores[warp][2][r1] = acc[2] * s1;
                        }
                    }
                } else {
                    float acc0[4] = {};
                    float acc1[4] = {};
                    decode_mma_f16(acc0, e2m1x2_to_f16x2_sm89(v0.x >> sh), e2m1x2_to_f16x2_sm89(v1.x >> sh),
                                   e2m1x2_to_f16x2_sm89(v0.y >> sh), e2m1x2_to_f16x2_sm89(v1.y >> sh), qf[0][0],
                                   qf[0][1]);
                    decode_mma_f16(acc1, e2m1x2_to_f16x2_sm89(v0.z >> sh), e2m1x2_to_f16x2_sm89(v1.z >> sh),
                                   e2m1x2_to_f16x2_sm89(v0.w >> sh), e2m1x2_to_f16x2_sm89(v1.w >> sh), qf[1][0],
                                   qf[1][1]);
                    if (t < 2) {
                        const uint8_t* sc0 = &sm.ks[stage][r0 * F::kFp4Scales + 2 * warp];
                        const uint8_t* sc1 = &sm.ks[stage][r1 * F::kFp4Scales + 2 * warp];
                        const float2 f0 = e4m3x2_to_f32x2_scaled_sm89<0>(uint32_t(sc0[0]) | (uint32_t(sc0[1]) << 8));
                        const float2 f1 = e4m3x2_to_f32x2_scaled_sm89<0>(uint32_t(sc1[0]) | (uint32_t(sc1[1]) << 8));
                        if (t == 0) {
                            sm.scores[warp][0][r0] = fmaf(acc0[0], f0.x, acc1[0] * f0.y);
                            sm.scores[warp][1][r0] = fmaf(acc0[1], f0.x, acc1[1] * f0.y);
                            sm.scores[warp][0][r1] = fmaf(acc0[2], f1.x, acc1[2] * f1.y);
                            sm.scores[warp][1][r1] = fmaf(acc0[3], f1.x, acc1[3] * f1.y);
                        } else {
                            sm.scores[warp][2][r0] = fmaf(acc0[0], f0.x, acc1[0] * f0.y);
                            sm.scores[warp][2][r1] = fmaf(acc0[2], f1.x, acc1[2] * f1.y);
                        }
                    }
                }
            }
#endif
        } else {
#pragma unroll
        for (int j = 0; j < kLaneKeys; ++j) {
            const int row = lane + 32 * j;
            const typename F::Elem* keys = sm.k[stage] + row * F::kRowElems;
            float acc[kGroup] = {};
            if constexpr (F::kFp4) {
                const uint4 raw = *reinterpret_cast<const uint4*>(keys + (warp ^ (row % kChunks)) * 16);
                const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
                if constexpr (F::kFp4Group == 32) {
                    // Chunk `warp` holds this warp's 32 dims, all sharing one E4M3 scale.
                    float dot[kGroup] = {};
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        uint32_t hh[4];
                        e2m1x8_to_f16x8(words[w], hh);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 f = f16x2_to_f32x2_m112(hh[i]);
                            const int d0 = 8 * w + 2 * i;
#pragma unroll
                            for (int h = 0; h < kGroup; ++h) {
                                dot[h] = fmaf(qs[h][d0], f.x, dot[h]);
                                dot[h] = fmaf(qs[h][d0 + 1], f.y, dot[h]);
                            }
                        }
                    }
                    const float s0 = e4m3_value(sm.ks[stage][row * F::kFp4Scales + warp]) * 0x1p56f;
#pragma unroll
                    for (int h = 0; h < kGroup; ++h) {
                        acc[h] = dot[h] * s0;
                    }
                } else {
                    // Chunk `warp` holds this warp's 32 dims, with scales 2 warp and 2 warp + 1.
                    // Factor each 16-element group's E4M3 scale out of the inner dot product
                    // (6 scale muls per key instead of 32) and decode 8 values at a time.
                    const uint8_t* sc = &sm.ks[stage][row * F::kFp4Scales + 2 * warp];
                    float dot0[kGroup] = {};
                    float dot1[kGroup] = {};
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        float (&dot)[kGroup] = w < 2 ? dot0 : dot1;
                        uint32_t hh[4];
                        e2m1x8_to_f16x8(words[w], hh);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 f = f16x2_to_f32x2_m112(hh[i]);
                            const int d0 = 8 * w + 2 * i;
#pragma unroll
                            for (int h = 0; h < kGroup; ++h) {
                                dot[h] = fmaf(qs[h][d0], f.x, dot[h]);
                                dot[h] = fmaf(qs[h][d0 + 1], f.y, dot[h]);
                            }
                        }
                    }
                    const float2 sc2 = e4m3x2_to_float2(uint32_t(sc[0]) | (uint32_t(sc[1]) << 8));
                    const float s0 = sc2.x * 0x1p56f;
                    const float s1 = sc2.y * 0x1p56f;
#pragma unroll
                    for (int h = 0; h < kGroup; ++h) {
                        acc[h] = fmaf(dot0[h], s0, dot1[h] * s1);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < (F::kFp4 ? 0 : kWarpDims / kElems); ++c) {
                const int chunk_index = warp * (kWarpDims / kElems) + c;
                const uint4 raw =
                    *reinterpret_cast<const uint4*>(keys + (chunk_index ^ (row % kChunks)) * F::kChunkStride);
                float kv[kElems];
                if constexpr (!F::kFp4) {
                    F::unpack_chunk(raw, kv);
                }
#pragma unroll
                for (int i = 0; i < kElems; ++i) {
#pragma unroll
                    for (int h = 0; h < kGroup; ++h) {
                        acc[h] = fmaf(qs[h][c * kElems + i], kv[i], acc[h]);
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                sm.scores[warp][h][row] = acc[h];
            }
        }
        }
        __syncthreads();

        // 2. Softmax weights of head `warp`.
        if (warp < kGroup) {
            float score[kLaneKeys];
            const bool plain_tile = window == 0 && first + unsigned(kTile) <= end && !tile_may_have_bias(first);
            if (plain_tile) {
#pragma unroll
                for (int j = 0; j < kLaneKeys; ++j) {
                    const int row = lane + 32 * j;
                    score[j] = (sm.scores[0][warp][row] + sm.scores[1][warp][row]) +
                               (sm.scores[2][warp][row] + sm.scores[3][warp][row]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < kLaneKeys; ++j) {
                    const int row = lane + 32 * j;
                    const unsigned slot = first + row;
                    const unsigned distance = window == 0 ? newest - slot : (newest + slots - slot) % slots;
                    score[j] = -INFINITY;
                    if (slot < end && (window == 0 || distance < window)) {
                        score[j] = (sm.scores[0][warp][row] + sm.scores[1][warp][row]) +
                                   (sm.scores[2][warp][row] + sm.scores[3][warp][row]);
                        if (distance < extent) {
                            if constexpr (kStep) {
                                float column[kRelDim];
                                if constexpr (kFp4Mma) {
                                    float r_loc[kRelDim];
#pragma unroll
                                    for (int k = 0; k < kRelDim; ++k) {
                                        r_loc[k] = sm.rel[warp][k];
                                        column[k] = __bfloat162float(step.table[size_t(k) * extent + distance]);
                                    }
                                    score[j] += conv_step::round_bf16(relative_bias_dot(r_loc, column));
                                } else {
#pragma unroll
                                    for (int k = 0; k < kRelDim; ++k) {
                                        column[k] = __uint_as_float(unsigned(columns[j][k]) << 16);
                                    }
                                    score[j] += conv_step::round_bf16(relative_bias_dot(rel, column));
                                }
                            } else {
                                score[j] += __bfloat162float(bias[head * extent + distance]);
                            }
                        }
                    }
                }
            }
            if constexpr (kStep && !kFp4Mma) {
                if (t + 1 < tiles && tile_may_have_bias(first + kTile)) {
                    load_columns(columns, step.table, extent, first + kTile, end, newest, slots, lane);
                }
            }
            float tile_max = score[0];
#pragma unroll
            for (int j = 1; j < kLaneKeys; ++j) {
                tile_max = fmaxf(tile_max, score[j]);
            }
            const float new_m = fmaxf(m, warp_max(tile_max));
            const float factor = fast_exp(m - new_m);
#pragma unroll
            for (int j = 0; j < kLaneKeys; ++j) {
                const float weight = fast_exp(score[j] - new_m);
                sum = j == 0 ? fmaf(sum, factor, weight) : sum + weight;
                reinterpret_cast<float*>(&sm.weights[lane + 32 * j])[warp] = weight;
            }
            m = new_m;
            if (lane == 0) {
                sm.factor[warp] = factor;
            }
        } else if (kStep && t == 0) {
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                gate[h] = mlx_sigmoid(__uint_as_float(unsigned(gate_raw[h]) << 16));
            }
        }
        __syncthreads();

        // 3. Weighted values of keys 8w..8w+7, dims 4l..4l+3.
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            const float factor = sm.factor[h];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                o[h][i] *= factor;
            }
        }
        const typename F::Elem* values = sm.v[stage];
#pragma unroll
        for (int r = warp * kWarpKeys; r < (warp + 1) * kWarpKeys; ++r) {
            float4 w = sm.weights[r];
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
                v[0] = a.x;
                v[1] = a.y;
                v[2] = b.x;
                v[3] = b.y;
                w.x *= sc;
                w.y *= sc;
                w.z *= sc;
            } else {
                F::unpack4(values + r * kHeadDim + lane * 4, v);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                o[0][i] = fmaf(w.x, v[i], o[0][i]);
                o[1][i] = fmaf(w.y, v[i], o[1][i]);
                o[2][i] = fmaf(w.z, v[i], o[2][i]);
            }
        }
    }

    // Sum the 4 warps' accumulators. When a single split covers the whole context (`used == 1`),
    // normalize and apply the output gate directly from shared memory, skipping global partials,
    // atomic counter synchronization, `__ldcg` readbacks, and the second reduction (0-ULP exact).
    __syncthreads();
    static_assert(sizeof(sm.k) >= kWarps * kGroup * kHeadDim * sizeof(float));
    auto* reduce = reinterpret_cast<float(*)[kGroup][kHeadDim]>(&sm.k[0][0]);
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            reduce[warp][h][lane * 4 + i] = o[h][i];
        }
    }
    if (used == 1) {
        if (warp < kGroup) {
            sum = warp_sum(sum);
            if (lane == 0) {
                sm.total[warp] = sum;
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            const float* r = &reduce[0][h][threadIdx.x];
            const float value =
                (r[0] + r[kGroup * kHeadDim]) + (r[2 * kGroup * kHeadDim] + r[3 * kGroup * kHeadDim]);
            const float total = sm.total[h];
            const __nv_bfloat16 attn = __float2bfloat16(total == 0.f ? value : value / total);
            if constexpr (kStep) {
                out[(head0 + h) * kHeadDim + threadIdx.x] =
                    to_bf16_ftz(fmul(__bfloat162float(attn), gate[h]));
            } else {
                out[(head0 + h) * kHeadDim + threadIdx.x] = attn;
            }
        }
        return;
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        const float* r = &reduce[0][h][threadIdx.x];
        const float value = (r[0] + r[kGroup * kHeadDim]) + (r[2 * kGroup * kHeadDim] + r[3 * kGroup * kHeadDim]);
        partial_out[(size_t(head0 + h) * kMaxSplits + split) * kHeadDim + threadIdx.x] = value;
    }
    if (warp < kGroup) {
        sum = warp_sum(sum);
        if (lane == 0) {
            partial_max[head * kMaxSplits + split] = m;
            partial_sum[head * kMaxSplits + split] = sum;
        }
    }

    // Count finished blocks; the last one of this KV head combines. The
    // barrier orders the block's partial stores before thread 0's release,
    // and its acquire before the other threads' loads after the second
    // barrier.
    __syncthreads();
    if (threadIdx.x == 0) {
        sm.last = atomic_add_acq_rel(&counters[kv_head], 1u) == unsigned(used - 1);
    }
    __syncthreads();
    if (!sm.last) {
        return;
    }

    // Up to kFastSplits splits, the partial outputs load together with the
    // maxes and sums: warp w takes splits w, w + 4, ... for dims 4l..4l+3.
    constexpr int kFastSplits = 16;
    float4 parts[kFastSplits / kWarps][kGroup];
    if (used <= kFastSplits) {
#pragma unroll
        for (int i = 0; i < kFastSplits / kWarps; ++i) {
            const int j = warp + kWarps * i;
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                parts[i][h] = j < used ? __ldcg(reinterpret_cast<const float4*>(
                                             partial_out + (size_t(head0 + h) * kMaxSplits + j) * kHeadDim) +
                                         lane)
                                       : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    }

    // Rescale factors of the used splits, per head, and the combined sums.
    auto* factors = reinterpret_cast<float(*)[kMaxSplits]>(sm.v[0]);
    if (warp < kGroup) {
        float maxs[2];
        float sums[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int j = lane + 32 * i;
            maxs[i] = j < used ? __ldcg(&partial_max[head * kMaxSplits + j]) : -FLT_MAX;
            sums[i] = j < used ? __ldcg(&partial_sum[head * kMaxSplits + j]) : 0.f;
        }
        const float m = warp_max(fmaxf(maxs[0], maxs[1]));
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float factor = lane + 32 * i < used ? fast_exp(maxs[i] - m) : 0.f;
            factors[warp][lane + 32 * i] = factor;
            sum = fmaf(factor, sums[i], sum);
        }
        sum = warp_sum(sum);
        if (lane == 0) {
            sm.total[warp] = sum;
        }
    }
    __syncthreads();

    // Warp w sums splits w, w + 4, ... for dims 4l..4l+3 of each head.
    float c[kGroup][4] = {};
    const auto accumulate = [&](int h, int j, float4 p) {
        const float factor = factors[h][j];
        c[h][0] = fmaf(factor, p.x, c[h][0]);
        c[h][1] = fmaf(factor, p.y, c[h][1]);
        c[h][2] = fmaf(factor, p.z, c[h][2]);
        c[h][3] = fmaf(factor, p.w, c[h][3]);
    };
    if (used <= kFastSplits) {
#pragma unroll
        for (int i = 0; i < kFastSplits / kWarps; ++i) {
            const int j = warp + kWarps * i;
            if (j < used) {
#pragma unroll
                for (int h = 0; h < kGroup; ++h) {
                    accumulate(h, j, parts[i][h]);
                }
            }
        }
    } else {
        for (int j = warp; j < used; j += kWarps) {
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                accumulate(h, j, __ldcg(reinterpret_cast<const float4*>(
                                            partial_out + (size_t(head0 + h) * kMaxSplits + j) * kHeadDim) +
                                        lane));
            }
        }
    }
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            reduce[warp][h][lane * 4 + i] = c[h][i];
        }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        const float* r = &reduce[0][h][threadIdx.x];
        const float value = (r[0] + r[kGroup * kHeadDim]) + (r[2 * kGroup * kHeadDim] + r[3 * kGroup * kHeadDim]);
        const float total = sm.total[h];
        const __nv_bfloat16 attn = __float2bfloat16(total == 0.f ? value : value / total);
        if constexpr (kStep) {
            // attention_gate_bf16.
            out[(head0 + h) * kHeadDim + threadIdx.x] = to_bf16_ftz(fmul(__bfloat162float(attn), gate[h]));
        } else {
            out[(head0 + h) * kHeadDim + threadIdx.x] = attn;
        }
    }
    if (threadIdx.x == 0) {
        counters[kv_head] = 0;
    }
}

// The fused decode step of one layer; see decode_step_bf16.
template <class F>
__device__ __forceinline__ void decode_step(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_weight,
    const __nv_bfloat16* v_weight, const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
    const float* k_static, const float* v_static, float* k_state, float* v_state, const __nv_bfloat16* q_raw,
    const __nv_bfloat16* q_scale, const __nv_bfloat16* r_raw, const __nv_bfloat16* r_scale,
    const __nv_bfloat16* table, const __nv_bfloat16* sinks, const __nv_bfloat16* gate, typename F::Elem* k_cache,
    typename F::Elem* v_cache, float* partial_out, float* partial_max, float* partial_sum, unsigned* counters,
    __nv_bfloat16* out, const unsigned* position, unsigned slots, unsigned window, unsigned extent, int log_scale,
    float alpha, float n_floor, float qk_threshold, float rel_threshold, float eps, float scale) {
    const StepInputs<F> step{k_raw,   v_raw,   k_weight, v_weight, k_dynamic, v_dynamic, k_static,
                             v_static, k_state, v_state,  q_raw,    q_scale,   r_raw,     r_scale,
                             table,   gate,    k_cache,  v_cache,  log_scale, alpha,     n_floor,
                             qk_threshold, rel_threshold, eps};
    decode_attention<F, true>(nullptr, k_cache, v_cache, nullptr, sinks, partial_out, partial_max, partial_sum,
                              counters, out, position, slots, window, extent, scale, step);
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
decode_attention_bf16(const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                      const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out, float* partial_max,
                      float* partial_sum, unsigned* counters, __nv_bfloat16* out, const unsigned* position_ptr,
                      unsigned slots, unsigned window, unsigned extent, float scale) {
    decode_attention<Bf16Format, false>(q, k_cache, v_cache, bias, sinks, partial_out, partial_max, partial_sum,
                                        counters, out, position_ptr, slots, window, extent, scale, {});
}

// `decode_attention_bf16` over E4M3 caches written by `kv_append_fp8`.
extern "C" __global__ void __launch_bounds__(kThreads)
decode_attention_fp8(const __nv_bfloat16* q, const uint8_t* k_cache, const uint8_t* v_cache,
                     const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out, float* partial_max,
                     float* partial_sum, unsigned* counters, __nv_bfloat16* out, const unsigned* position_ptr,
                     unsigned slots, unsigned window, unsigned extent, float scale) {
    decode_attention<Fp8Format, false>(q, k_cache, v_cache, bias, sinks, partial_out, partial_max, partial_sum,
                                       counters, out, position_ptr, slots, window, extent, scale, {});
}

// One layer's decode step from its projections to the input of the output
// projection, in one launch: attention_post_bf16, relative_bias_bf16,
// kv_append_bf16, decode_attention_bf16 and attention_gate_bf16 in sequence,
// with the same results bit for bit.
//
// None of them needs a grid-wide barrier: each attention block recomputes the
// post-processed query and relative state of its 3 heads (a few hundred
// values), computes the bias of its keys from the table, and the block whose
// split holds the newest slot computes KV head g's new key and value, updates
// the conv states of their channels, writes them to the cache and patches its
// shared copy of that tile. No other block reads the newest slot. The
// combining block applies the gate.
//
// Launched with PDL after the projections. Before pdl_wait a block reads only
// weights and the position, so the previous kernel must not write the
// position.
extern "C" __global__ void __launch_bounds__(kThreads)
decode_step_bf16(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_weight,
                 const __nv_bfloat16* v_weight, const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
                 const float* k_static, const float* v_static, float* k_state, float* v_state,
                 const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale, const __nv_bfloat16* r_raw,
                 const __nv_bfloat16* r_scale, const __nv_bfloat16* table, const __nv_bfloat16* sinks,
                 const __nv_bfloat16* gate, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, float* partial_out,
                 float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,
                 const unsigned* position, unsigned slots, unsigned window, unsigned extent, int log_scale,
                 float alpha, float n_floor, float qk_threshold, float rel_threshold, float eps, float scale) {
    decode_step<Bf16Format>(k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static, v_static, k_state,
                            v_state, q_raw, q_scale, r_raw, r_scale, table, sinks, gate, k_cache, v_cache,
                            partial_out, partial_max, partial_sum, counters, out, position, slots, window, extent,
                            log_scale, alpha, n_floor, qk_threshold, rel_threshold, eps, scale);
}

// `decode_step_bf16` with an E4M3 cache, appending as `kv_append_fp8`.
extern "C" __global__ void __launch_bounds__(kThreads)
decode_step_fp8(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_weight,
                const __nv_bfloat16* v_weight, const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
                const float* k_static, const float* v_static, float* k_state, float* v_state,
                const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale, const __nv_bfloat16* r_raw,
                const __nv_bfloat16* r_scale, const __nv_bfloat16* table, const __nv_bfloat16* sinks,
                const __nv_bfloat16* gate, uint8_t* k_cache, uint8_t* v_cache, float* partial_out,
                float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,
                const unsigned* position, unsigned slots, unsigned window, unsigned extent, int log_scale,
                float alpha, float n_floor, float qk_threshold, float rel_threshold, float eps, float scale) {
    decode_step<Fp8Format>(k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static, v_static, k_state,
                           v_state, q_raw, q_scale, r_raw, r_scale, table, sinks, gate, k_cache, v_cache,
                           partial_out, partial_max, partial_sum, counters, out, position, slots, window, extent,
                           log_scale, alpha, n_floor, qk_threshold, rel_threshold, eps, scale);
}

// `decode_step_bf16` with an NVFP4 cache, appending each group as kv_append_rows_fp4.
extern "C" __global__ void __launch_bounds__(kThreads, 2)
decode_step_fp4(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_weight,
                const __nv_bfloat16* v_weight, const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
                const float* k_static, const float* v_static, float* k_state, float* v_state,
                const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale, const __nv_bfloat16* r_raw,
                const __nv_bfloat16* r_scale, const __nv_bfloat16* table, const __nv_bfloat16* sinks,
                const __nv_bfloat16* gate, uint8_t* k_cache, uint8_t* v_cache, float* partial_out,
                float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,
                const unsigned* position, unsigned slots, unsigned window, unsigned extent, int log_scale,
                float alpha, float n_floor, float qk_threshold, float rel_threshold, float eps, float scale) {
    decode_step<Fp4Format>(k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static, v_static, k_state,
                           v_state, q_raw, q_scale, r_raw, r_scale, table, sinks, gate, k_cache, v_cache,
                           partial_out, partial_max, partial_sum, counters, out, position, slots, window, extent,
                           log_scale, alpha, n_floor, qk_threshold, rel_threshold, eps, scale);
}

// `decode_step_bf16` with a group-32 NVFP4 cache (`KvFormat::Nvfp4G32`, 544 B/slot).
extern "C" __global__ void __launch_bounds__(kThreads, 2)
decode_step_fp4_g32(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_weight,
                    const __nv_bfloat16* v_weight, const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
                    const float* k_static, const float* v_static, float* k_state, float* v_state,
                    const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale, const __nv_bfloat16* r_raw,
                    const __nv_bfloat16* r_scale, const __nv_bfloat16* table, const __nv_bfloat16* sinks,
                    const __nv_bfloat16* gate, uint8_t* k_cache, uint8_t* v_cache, float* partial_out,
                    float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,
                    const unsigned* position, unsigned slots, unsigned window, unsigned extent, int log_scale,
                    float alpha, float n_floor, float qk_threshold, float rel_threshold, float eps, float scale) {
    decode_step<Fp4G32Format>(k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static, v_static, k_state,
                              v_state, q_raw, q_scale, r_raw, r_scale, table, sinks, gate, k_cache, v_cache,
                              partial_out, partial_max, partial_sum, counters, out, position, slots, window, extent,
                              log_scale, alpha, n_floor, qk_threshold, rel_threshold, eps, scale);
}

namespace {

// All-8-KV-heads contiguous streaming decode step for long global NVFP4 / NVFP4-G32 caches.
//
// In an NVFP4 (576 B/slot) or NVFP4-G32 (544 B/slot) cache, all 8 KV heads' scales share
// one or two 32-byte DRAM sectors per slot. Streaming one KV head per CTA forces scattered
// 4B/8B `cp.async.ca` scale loads and relies on cross-SM L2 sharing across heads, which
// degrades at 512K-1M context. By placing all 8 KV heads in one 8-warp (256-thread) CTA
// (warp w owns KV head w and its 3 query heads), each tile of `kWideTile = 16` slots is a
// single contiguous linear stream of `16 * kFp4RowBytes` bytes (`9,216 B` or `8,704 B` per
// K/V buffer), loaded exclusively with 16-byte `cp.async.cg.L2::evict_first`:
//   - 100% DRAM sector efficiency (zero scale amplification, zero L1 thrashing)
//   - Zero cross-CTA L2 scale dependency (immune to SM skew at 1M context)
//   - Q.K, softmax, and P.V run entirely warp-locally with 1 `__syncthreads()` per tile
//   - `qs` takes 48 regs/thread -> 2 CTAs/SM (16 warps/SM), 340 CTAs = exact 2.0/SM wave
template <class F>
struct alignas(16) DecodeWideShared {
    static constexpr int kRowBytes = F::kFp4RowBytes;
    static constexpr int kTileBytes = kWideTile * kRowBytes;
    alignas(16) uint8_t k[kWideStages][kTileBytes];
    alignas(16) uint8_t v[kWideStages][kTileBytes];
    alignas(16) float q_tmp[kWideWarps][kHeadDim];
    alignas(16) float rel[kHeads][kRelDim];
    alignas(16) uint8_t new_k[kRowBytes];
    alignas(16) uint8_t new_v[kRowBytes];
};

template <class F>
__device__ __forceinline__ void load_tile_wide(uint8_t* dst_k, uint8_t* dst_v, const uint8_t* k_cache,
                                               const uint8_t* v_cache, unsigned first, unsigned end,
                                               bool evict_first) {
    constexpr int kRowBytes = F::kFp4RowBytes;
    constexpr int kRowChunks = kRowBytes / 16;
    constexpr int kTotalChunks = kWideTile * kRowChunks;
    const uint64_t policy = evict_first ? l2_evict_first() : 0ull;
    const size_t base = size_t(first) * kRowBytes;
    const unsigned live_rows = first < end ? min(end - first, unsigned(kWideTile)) : 0u;
    if (live_rows == unsigned(kWideTile)) {
#if SIPHON_SM89
#pragma unroll
        for (int c = threadIdx.x; c < kTotalChunks; c += kWideThreads) {
            const size_t off = base + size_t(c) * 16;
            if (evict_first) {
                copy_async16_evict(dst_k + c * 16, k_cache + off, true, policy);
            } else {
                copy_async16(dst_k + c * 16, k_cache + off, true);
            }
        }
#pragma unroll
        for (int c = threadIdx.x; c < kTotalChunks; c += kWideThreads) {
            const size_t off = base + size_t(c) * 16;
            if (evict_first) {
                copy_async16_evict(dst_v + c * 16, v_cache + off, true, policy);
            } else {
                copy_async16(dst_v + c * 16, v_cache + off, true);
            }
        }
#else
#pragma unroll
        for (int c = threadIdx.x; c < kTotalChunks; c += kWideThreads) {
            const size_t off = base + size_t(c) * 16;
            if (evict_first) {
                copy_async16_evict(dst_k + c * 16, k_cache + off, true, policy);
                copy_async16_evict(dst_v + c * 16, v_cache + off, true, policy);
            } else {
                copy_async16(dst_k + c * 16, k_cache + off, true);
                copy_async16(dst_v + c * 16, v_cache + off, true);
            }
        }
#endif
    } else {
        const int valid_chunks = int(live_rows) * kRowChunks;
#pragma unroll
        for (int c = threadIdx.x; c < kTotalChunks; c += kWideThreads) {
            const bool valid = c < valid_chunks;
            const size_t off = valid ? base + size_t(c) * 16 : 0;
            if (evict_first) {
                copy_async16_evict(dst_k + c * 16, k_cache + off, valid, policy);
                copy_async16_evict(dst_v + c * 16, v_cache + off, valid, policy);
            } else {
                copy_async16(dst_k + c * 16, k_cache + off, valid);
                copy_async16(dst_v + c * 16, v_cache + off, valid);
            }
        }
    }
    copy_async_commit();
}

template <class F>
__device__ __forceinline__ void patch_tile_wide(DecodeWideShared<F>& sm, int stage, int row) {
    constexpr int kRowBytes = F::kFp4RowBytes;
    constexpr int kRowChunks = kRowBytes / 16;
    if (threadIdx.x < kRowChunks) {
        const int off = threadIdx.x * 16;
        *reinterpret_cast<uint4*>(sm.k[stage] + row * kRowBytes + off) =
            *reinterpret_cast<const uint4*>(sm.new_k + off);
        *reinterpret_cast<uint4*>(sm.v[stage] + row * kRowBytes + off) =
            *reinterpret_cast<const uint4*>(sm.new_v + off);
    }
}

template <class F>
__device__ __forceinline__ void decode_step_wide(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_weight,
    const __nv_bfloat16* v_weight, const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
    const float* k_static, const float* v_static, float* k_state, float* v_state, const __nv_bfloat16* q_raw,
    const __nv_bfloat16* q_scale, const __nv_bfloat16* r_raw, const __nv_bfloat16* r_scale,
    const __nv_bfloat16* table, const __nv_bfloat16* sinks, const __nv_bfloat16* gate, uint8_t* k_cache,
    uint8_t* v_cache, float* partial_out, float* partial_max, float* partial_sum, unsigned* counters,
    __nv_bfloat16* out, const unsigned* position_ptr, unsigned slots, unsigned window, unsigned extent,
    int log_scale, float alpha, float n_floor, float qk_threshold, float rel_threshold, float eps, float scale) {
    constexpr int kRowBytes = F::kFp4RowBytes;
    constexpr int kGroupLanes = F::kFp4Group / 4;
    extern __shared__ __align__(16) char wide_smem[];
    auto& sm = *reinterpret_cast<DecodeWideShared<F>*>(wide_smem);

    const int split = blockIdx.y;
    const int splits = gridDim.y;

    // Exit unused splits immediately before weight loads or pdl_wait (saves overhead at short
    // contexts where `used << splits`). `*position_ptr` is written before the pass.
    const unsigned position = *position_ptr;
    const unsigned n = min(position + 1, slots);
    const unsigned total_tiles = (n + kWideTile - 1) / kWideTile;
    const int used = int(min(total_tiles, unsigned(splits)));
    if (split >= used) {
        return;
    }
    // Cyclic (striped) tile assignment: split `s` takes tiles `s, s + used, s + 2*used, ...`.
    // Spreads the 64 biased tiles (`distance < 1024`) across 64 distinct SMs (at most 1 biased
    // tile per SM instead of 64 on the last SM) and sweeps all SMs together through DRAM/VMM
    // pages for minimal TLB pressure.
    const int tiles = int((total_tiles - 1u - unsigned(split)) / unsigned(used) + 1u);

    const int warp = threadIdx.x / 32;  // KV head 0..7
    const int lane = threadIdx.x % 32;
    const int head0 = warp * kGroup;
    const int c0 = warp * kHeadDim + lane * 4;
    const bool dynamic = k_dynamic != nullptr;

    // Preload weights before pdl_wait.
    uint2 q_scale_raw[kGroup];
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        q_scale_raw[h] = *reinterpret_cast<const uint2*>(q_scale + (head0 + h) * kHeadDim + lane * 4);
    }
    uint2 r_scale_raw[kRelDim / 4];
    if (lane < kGroup) {
#pragma unroll
        for (int i = 0; i < kRelDim / 4; ++i) {
            r_scale_raw[i] = *reinterpret_cast<const uint2*>(r_scale + (head0 + lane) * kRelDim + 4 * i);
        }
    }

    const unsigned newest = position % slots;
    if (n <= 4096u) {
        pdl_trigger();
    }
    pdl_wait();

    const unsigned newest_tile = newest / kWideTile;
    const bool appends = newest < n && int(newest_tile % unsigned(used)) == split;
    const bool evict_first = window == 0;
    const unsigned stride_slots = unsigned(used) * kWideTile;

    // Issue the first 32-key tile copy immediately (35-37 KB in flight per SM) while
    // computing q, rel, and (if appending) k/v.
    const unsigned first0 = unsigned(split) * kWideTile;
    load_tile_wide<F>(sm.k[0], sm.v[0], k_cache, v_cache, first0, n, evict_first);

    const float tau = log_scale ? log_scale_tau(position, alpha, n_floor) : 1.f;
    const auto scaled = [&](float x) { return log_scale ? conv_step::round_bf16(__fmul_rn(x, tau)) : x; };

#if SIPHON_SM89
    // Each warp computes its 3 query heads into `sm.q_tmp[warp]` and packs them as F16x2
    // fragments `qf[8][2]` (16 regs/thread vs 48 for F32 `qs`) for Ada's F16 Tensor Core
    // `decode_mma_f16` (`m16n8k16` -> F32).
    const int g_mma = lane >> 2;
    const int t_mma = lane & 3;
    uint32_t qf[kHeadDim / 16][2] = {};
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        const uint2 q_raw_h = *reinterpret_cast<const uint2*>(q_raw + (head0 + h) * kHeadDim + lane * 4);
        float s[4];
        float sc[4];
        unpack_bf16x4(q_raw_h, s);
        unpack_bf16x4(q_scale_raw[h], sc);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i] = __fmul_rn(s[i], sc[i]);
        }
        const float factor = l2_clip_factor(l2_sum_128(s), qk_threshold);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sm.q_tmp[warp][lane * 4 + i] = scale * scaled(conv_step::round_bf16(__fmul_rn(s[i], factor)));
        }
        __syncwarp();
        if (g_mma == h) {
#pragma unroll
            for (int ks = 0; ks < kHeadDim / 16; ++ks) {
                const int d0 = ks * 16 + 2 * t_mma;
                const __half2 h0 = __floats2half2_rn(sm.q_tmp[warp][d0], sm.q_tmp[warp][d0 + 1]);
                const __half2 h1 = __floats2half2_rn(sm.q_tmp[warp][d0 + 8], sm.q_tmp[warp][d0 + 9]);
                qf[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
                qf[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
            }
        }
        __syncwarp();
    }
#else
    // Each warp computes its 3 query heads and distributes dims 16*g..16*g+15 (g = lane & 7)
    // into `qs[3][16]`, pre-scaled by 2^+56 for zero-F2F bit-shift E2M1 decoding.
    const int g = lane & 7;
    const int kl = lane >> 3;
    float qs[kGroup][16];
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        const uint2 q_raw_h = *reinterpret_cast<const uint2*>(q_raw + (head0 + h) * kHeadDim + lane * 4);
        float s[4];
        float sc[4];
        unpack_bf16x4(q_raw_h, s);
        unpack_bf16x4(q_scale_raw[h], sc);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i] = __fmul_rn(s[i], sc[i]);
        }
        const float factor = l2_clip_factor(l2_sum_128(s), qk_threshold);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sm.q_tmp[warp][lane * 4 + i] = scale * scaled(conv_step::round_bf16(__fmul_rn(s[i], factor))) * 0x1p56f;
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            qs[h][i] = sm.q_tmp[warp][16 * g + i];
        }
        __syncwarp();
    }
#endif

    // Relative state of the 3 heads of this warp (lanes 0..2).
    if (lane < kGroup) {
        float s[kRelDim];
#pragma unroll
        for (int i = 0; i < kRelDim / 4; ++i) {
            float part[4];
            float sc[4];
            unpack_bf16x4(*reinterpret_cast<const uint2*>(r_raw + (head0 + lane) * kRelDim + 4 * i), part);
            unpack_bf16x4(r_scale_raw[i], sc);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[4 * i + j] = __fmul_rn(part[j], sc[j]);
            }
        }
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < kRelDim; ++i) {
            acc = __fadd_rn(acc, __fmul_rn(s[i], s[i]));
        }
        const float factor = l2_clip_factor(acc, rel_threshold);
#pragma unroll
        for (int i = 0; i < kRelDim; ++i) {
            sm.rel[head0 + lane][i] = scaled(conv_step::round_bf16(__fmul_rn(s[i], factor)));
        }
    }

    // Appending split: all 8 warps compute their own KV head's conv, norm, NVFP4 quant, and
    // cache append in parallel, and stage the contiguous row in sm.new_k / sm.new_v.
    if (appends) {
        float win[2][4][conv_step::kKernel];
        float y[2][4];
#pragma unroll
        for (int kv = 0; kv < 2; ++kv) {
            float x[4];
            unpack_bf16x4(*reinterpret_cast<const uint2*>((kv == 0 ? k_raw : v_raw) + c0), x);
            float4 st[conv_step::kKernel - 1];
#pragma unroll
            for (int k = 0; k < conv_step::kKernel - 1; ++k) {
                st[k] = *reinterpret_cast<const float4*>((kv == 0 ? k_state : v_state) + k * kKvRow + c0);
            }
            float taps[16];
            float lag_taps[conv_step::kKernel];
            float4 statics[conv_step::kKernel];
            if (dynamic) {
                unpack_bf16x4(
                    *reinterpret_cast<const uint2*>((kv == 0 ? k_dynamic : v_dynamic) + warp * conv_step::kKernel),
                    lag_taps);
                const float* weights = kv == 0 ? k_static : v_static;
#pragma unroll
                for (int lag = 0; lag < conv_step::kKernel; ++lag) {
                    statics[lag] = *reinterpret_cast<const float4*>(weights + lag * kKvRow + c0);
                }
            } else {
                const __nv_bfloat16* weights = kv == 0 ? k_weight : v_weight;
                float half[8];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    unpack_bf16x8(*reinterpret_cast<const uint4*>(weights + c0 * conv_step::kKernel + 8 * i), half);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        taps[8 * i + j] = half[j];
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const auto element = [i](float4 v) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; };
#pragma unroll
                for (int k = 0; k < conv_step::kKernel - 1; ++k) {
                    win[kv][i][k] = element(st[k]);
                }
                win[kv][i][conv_step::kKernel - 1] = x[i];
                if (dynamic) {
                    float lag_statics[conv_step::kKernel];
#pragma unroll
                    for (int lag = 0; lag < conv_step::kKernel; ++lag) {
                        lag_statics[lag] = element(statics[lag]);
                    }
                    y[kv][i] = dynamic_conv_taps(win[kv][i], lag_statics, lag_taps);
                } else {
                    const float channel_taps[conv_step::kKernel] = {taps[4 * i], taps[4 * i + 1], taps[4 * i + 2],
                                                                    taps[4 * i + 3]};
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
#pragma unroll
        for (int kv = 0; kv < 2; ++kv) {
            float amax = fmaxf(fmaxf(fabsf(y[kv][0]), fabsf(y[kv][1])), fmaxf(fabsf(y[kv][2]), fabsf(y[kv][3])));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            if constexpr (F::kFp4Group == 32) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            }
            const uint8_t s8 = fp4_scale_of(amax);
            const float sc = e4m3_value(s8);
            float x[8] = {};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[i] = sc == 0.f ? 0.f : __fdiv_rn(y[kv][i], sc);
            }
            const auto code = uint16_t(pack_e2m1x8(x) & 0xffffu);
            uint8_t* cache = kv == 0 ? k_cache : v_cache;
            uint8_t* sm_row = kv == 0 ? sm.new_k : sm.new_v;
            *reinterpret_cast<uint16_t*>(cache + fp4_data_f<F>(newest, warp) + 2 * lane) = code;
            *reinterpret_cast<uint16_t*>(sm_row + warp * kFp4HeadBytes + 2 * lane) = code;
            if (lane % kGroupLanes == 0) {
                cache[fp4_scales_f<F>(newest, warp) + lane / kGroupLanes] = s8;
                sm_row[kFp4Data + warp * F::kFp4Scales + lane / kGroupLanes] = s8;
            }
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
    __syncthreads();

    float m[kGroup];
    float sum[kGroup];
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        if (split == 0) {
            m[h] = __bfloat162float(sinks[head0 + h]);
            sum[h] = lane == 0 ? 1.f : 0.f;
        } else {
            m[h] = -FLT_MAX;
            sum[h] = 0.f;
        }
    }
    float o[kGroup][4] = {};

    const auto tile_may_have_bias = [&](unsigned tile_first) {
        return window != 0 || newest < extent || tile_first + unsigned(kWideTile) > newest - extent;
    };
#if SIPHON_SM89
    const int my_key = lane;
#else
    const int my_key = 4 * g + kl;
#endif

    for (int t = 0; t < tiles; ++t) {
        const int stage = t & 1;
        const unsigned first = first0 + unsigned(t) * stride_slots;
        copy_async_wait_all();
        if (appends && first <= newest && newest - first < unsigned(kWideTile)) {
            __syncthreads();
            patch_tile_wide<F>(sm, stage, int(newest - first));
        }
        __syncthreads();
        if (t + 1 < tiles) {
            load_tile_wide<F>(sm.k[1 - stage], sm.v[1 - stage], k_cache, v_cache, first + stride_slots, n,
                              evict_first);
        }

        // 1. Warp-local Q.K over kWideTile = 32 keys (-> 1 key/lane in `key_score`).
        float key_score[kGroup];
        const uint8_t* k_tile = sm.k[stage];
#if SIPHON_SM89
        const int sh = 8 * t_mma;
        float tot[2][4] = {};
#pragma unroll
        for (int rt = 0; rt < kWideTile / 16; ++rt) {
            const int r0 = rt * 16 + g_mma;
            const int r1 = r0 + 8;
            const uint8_t* row0 = k_tile + r0 * kRowBytes;
            const uint8_t* row1 = k_tile + r1 * kRowBytes;
#pragma unroll
            for (int sg = 0; sg < kHeadDim / 32; ++sg) {
                const uint4 v0 = *reinterpret_cast<const uint4*>(row0 + warp * kFp4HeadBytes + sg * 16);
                const uint4 v1 = *reinterpret_cast<const uint4*>(row1 + warp * kFp4HeadBytes + sg * 16);
                if constexpr (F::kFp4Group == 32) {
                    float acc[4] = {};
                    decode_mma_f16(acc, e2m1x2_to_f16x2_fast_sm89(v0.x >> sh), e2m1x2_to_f16x2_fast_sm89(v1.x >> sh),
                                   e2m1x2_to_f16x2_fast_sm89(v0.y >> sh), e2m1x2_to_f16x2_fast_sm89(v1.y >> sh),
                                   qf[2 * sg][0], qf[2 * sg][1]);
                    decode_mma_f16(acc, e2m1x2_to_f16x2_fast_sm89(v0.z >> sh), e2m1x2_to_f16x2_fast_sm89(v1.z >> sh),
                                   e2m1x2_to_f16x2_fast_sm89(v0.w >> sh), e2m1x2_to_f16x2_fast_sm89(v1.w >> sh),
                                   qf[2 * sg + 1][0], qf[2 * sg + 1][1]);
                    if (t_mma < 2) {
                        const uint32_t s_pair =
                            uint32_t(row0[kFp4Data + warp * F::kFp4Scales + sg]) |
                            (uint32_t(row1[kFp4Data + warp * F::kFp4Scales + sg]) << 8);
                        const float2 sf = e4m3x2_to_f32x2_scaled_sm89<0>(s_pair);
                        tot[rt][0] = fmaf(acc[0], sf.x, tot[rt][0]);
                        tot[rt][1] = fmaf(acc[1], sf.x, tot[rt][1]);
                        tot[rt][2] = fmaf(acc[2], sf.y, tot[rt][2]);
                        tot[rt][3] = fmaf(acc[3], sf.y, tot[rt][3]);
                    }
                } else {
                    float acc0[4] = {};
                    float acc1[4] = {};
                    decode_mma_f16(acc0, e2m1x2_to_f16x2_fast_sm89(v0.x >> sh), e2m1x2_to_f16x2_fast_sm89(v1.x >> sh),
                                   e2m1x2_to_f16x2_fast_sm89(v0.y >> sh), e2m1x2_to_f16x2_fast_sm89(v1.y >> sh),
                                   qf[2 * sg][0], qf[2 * sg][1]);
                    decode_mma_f16(acc1, e2m1x2_to_f16x2_fast_sm89(v0.z >> sh), e2m1x2_to_f16x2_fast_sm89(v1.z >> sh),
                                   e2m1x2_to_f16x2_fast_sm89(v0.w >> sh), e2m1x2_to_f16x2_fast_sm89(v1.w >> sh),
                                   qf[2 * sg + 1][0], qf[2 * sg + 1][1]);
                    if (t_mma < 2) {
                        const uint8_t* sc0 = row0 + kFp4Data + warp * F::kFp4Scales + 2 * sg;
                        const uint8_t* sc1 = row1 + kFp4Data + warp * F::kFp4Scales + 2 * sg;
                        const float2 f0 = e4m3x2_to_f32x2_scaled_sm89<0>(uint32_t(sc0[0]) | (uint32_t(sc0[1]) << 8));
                        const float2 f1 = e4m3x2_to_f32x2_scaled_sm89<0>(uint32_t(sc1[0]) | (uint32_t(sc1[1]) << 8));
                        tot[rt][0] = fmaf(acc0[0], f0.x, fmaf(acc1[0], f0.y, tot[rt][0]));
                        tot[rt][1] = fmaf(acc0[1], f0.x, fmaf(acc1[1], f0.y, tot[rt][1]));
                        tot[rt][2] = fmaf(acc0[2], f1.x, fmaf(acc1[2], f1.y, tot[rt][2]));
                        tot[rt][3] = fmaf(acc0[3], f1.x, fmaf(acc1[3], f1.y, tot[rt][3]));
                    }
                }
            }
        }
        {
            const int src01 = (lane & 7) << 2;
            const int src2 = src01 | 1;
            const bool hi8 = (lane & 8) != 0;
            const bool hi16 = lane >= 16;
            const float h0_00 = __shfl_sync(0xffffffffu, tot[0][0], src01);
            const float h0_01 = __shfl_sync(0xffffffffu, tot[0][2], src01);
            const float h0_10 = __shfl_sync(0xffffffffu, tot[1][0], src01);
            const float h0_11 = __shfl_sync(0xffffffffu, tot[1][2], src01);
            key_score[0] = hi16 ? (hi8 ? h0_11 : h0_10) : (hi8 ? h0_01 : h0_00);
            const float h1_00 = __shfl_sync(0xffffffffu, tot[0][1], src01);
            const float h1_01 = __shfl_sync(0xffffffffu, tot[0][3], src01);
            const float h1_10 = __shfl_sync(0xffffffffu, tot[1][1], src01);
            const float h1_11 = __shfl_sync(0xffffffffu, tot[1][3], src01);
            key_score[1] = hi16 ? (hi8 ? h1_11 : h1_10) : (hi8 ? h1_01 : h1_00);
            const float h2_00 = __shfl_sync(0xffffffffu, tot[0][0], src2);
            const float h2_01 = __shfl_sync(0xffffffffu, tot[0][2], src2);
            const float h2_10 = __shfl_sync(0xffffffffu, tot[1][0], src2);
            const float h2_11 = __shfl_sync(0xffffffffu, tot[1][2], src2);
            key_score[2] = hi16 ? (hi8 ? h2_11 : h2_10) : (hi8 ? h2_01 : h2_00);
        }
#else
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            key_score[h] = -INFINITY;
        }
#pragma unroll
        for (int it = 0; it < kWideTile / 4; ++it) {
            const int r = 4 * it + kl;
            const uint8_t* row_ptr = k_tile + r * kRowBytes;
            const uint2 raw = *reinterpret_cast<const uint2*>(row_ptr + warp * kFp4HeadBytes + g * 8);
            float dot[kGroup] = {};
            uint32_t hh[4];
            e2m1x8_to_f16x8(raw.x, hh);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = f16x2_to_f32x2_m112(hh[i]);
                const int d0 = 2 * i;
#pragma unroll
                for (int h = 0; h < kGroup; ++h) {
                    dot[h] = fmaf(qs[h][d0], f.x, dot[h]);
                    dot[h] = fmaf(qs[h][d0 + 1], f.y, dot[h]);
                }
            }
            e2m1x8_to_f16x8(raw.y, hh);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = f16x2_to_f32x2_m112(hh[i]);
                const int d0 = 8 + 2 * i;
#pragma unroll
                for (int h = 0; h < kGroup; ++h) {
                    dot[h] = fmaf(qs[h][d0], f.x, dot[h]);
                    dot[h] = fmaf(qs[h][d0 + 1], f.y, dot[h]);
                }
            }
            const int s_idx = F::kFp4Group == 32 ? (g >> 1) : g;
            const float s0 = e4m3_value(row_ptr[kFp4Data + warp * F::kFp4Scales + s_idx]) * 0x1p56f;
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                float v = dot[h] * s0;
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                if (g == it) {
                    key_score[h] = v;
                }
            }
        }
#endif

        // 2. Boundary mask + relative bias (at most 1 biased tile per SM via cyclic striping).
        const bool plain_tile = window == 0 && first + unsigned(kWideTile) <= n && !tile_may_have_bias(first);
        if (!plain_tile) {
            const unsigned slot = first + unsigned(my_key);
            const unsigned distance = window == 0 ? newest - slot : (newest + slots - slot) % slots;
            if (slot >= n || (window != 0 && distance >= window)) {
#pragma unroll
                for (int h = 0; h < kGroup; ++h) {
                    key_score[h] = -INFINITY;
                }
            } else if (distance < extent) {
                float column[kRelDim];
#pragma unroll
                for (int k = 0; k < kRelDim; ++k) {
                    column[k] = __bfloat162float(table[size_t(k) * extent + distance]);
                }
#pragma unroll
                for (int h = 0; h < kGroup; ++h) {
                    float rel_h[kRelDim];
#pragma unroll
                    for (int k = 0; k < kRelDim; ++k) {
                        rel_h[k] = sm.rel[head0 + h][k];
                    }
                    key_score[h] += conv_step::round_bf16(relative_bias_dot(rel_h, column));
                }
            }
        }

        float w_key[kGroup];
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            const float new_m = fmaxf(m[h], warp_max(key_score[h]));
            const float factor = fast_exp(m[h] - new_m);
            const float wt = fast_exp(key_score[h] - new_m);
            sum[h] = fmaf(sum[h], factor, wt);
            m[h] = new_m;
            w_key[h] = wt;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                o[h][i] *= factor;
            }
        }

        // 3. Warp-local P.V over kWideTile = 32 keys (lane l owns dims 4l..4l+3).
        const uint8_t* v_tile = sm.v[stage];
#if SIPHON_SM89
#pragma unroll
        for (int r = 0; r < kWideTile; r += 2) {
            const uint8_t* rp0 = v_tile + r * kRowBytes;
            const uint8_t* rp1 = v_tile + (r + 1) * kRowBytes;
            const int s_off = kFp4Data + warp * F::kFp4Scales + lane / kGroupLanes;
            const float2 sc2 = e4m3x2_to_f32x2_scaled_sm89<112>(uint32_t(rp0[s_off]) | (uint32_t(rp1[s_off]) << 8));
            {
                const float wx = __shfl_sync(0xffffffffu, w_key[0], r) * sc2.x;
                const float wy = __shfl_sync(0xffffffffu, w_key[1], r) * sc2.x;
                const float wz = __shfl_sync(0xffffffffu, w_key[2], r) * sc2.x;
                const uint32_t raw2 = *reinterpret_cast<const uint16_t*>(rp0 + warp * kFp4HeadBytes + 2 * lane);
                const float2 a = e2m1x2_to_f32x2_m112_sm89(raw2);
                const float2 b = e2m1x2_to_f32x2_m112_sm89(raw2 >> 8);
                o[0][0] = fmaf(wx, a.x, o[0][0]);
                o[0][1] = fmaf(wx, a.y, o[0][1]);
                o[0][2] = fmaf(wx, b.x, o[0][2]);
                o[0][3] = fmaf(wx, b.y, o[0][3]);
                o[1][0] = fmaf(wy, a.x, o[1][0]);
                o[1][1] = fmaf(wy, a.y, o[1][1]);
                o[1][2] = fmaf(wy, b.x, o[1][2]);
                o[1][3] = fmaf(wy, b.y, o[1][3]);
                o[2][0] = fmaf(wz, a.x, o[2][0]);
                o[2][1] = fmaf(wz, a.y, o[2][1]);
                o[2][2] = fmaf(wz, b.x, o[2][2]);
                o[2][3] = fmaf(wz, b.y, o[2][3]);
            }
            {
                const float wx = __shfl_sync(0xffffffffu, w_key[0], r + 1) * sc2.y;
                const float wy = __shfl_sync(0xffffffffu, w_key[1], r + 1) * sc2.y;
                const float wz = __shfl_sync(0xffffffffu, w_key[2], r + 1) * sc2.y;
                const uint32_t raw2 = *reinterpret_cast<const uint16_t*>(rp1 + warp * kFp4HeadBytes + 2 * lane);
                const float2 a = e2m1x2_to_f32x2_m112_sm89(raw2);
                const float2 b = e2m1x2_to_f32x2_m112_sm89(raw2 >> 8);
                o[0][0] = fmaf(wx, a.x, o[0][0]);
                o[0][1] = fmaf(wx, a.y, o[0][1]);
                o[0][2] = fmaf(wx, b.x, o[0][2]);
                o[0][3] = fmaf(wx, b.y, o[0][3]);
                o[1][0] = fmaf(wy, a.x, o[1][0]);
                o[1][1] = fmaf(wy, a.y, o[1][1]);
                o[1][2] = fmaf(wy, b.x, o[1][2]);
                o[1][3] = fmaf(wy, b.y, o[1][3]);
                o[2][0] = fmaf(wz, a.x, o[2][0]);
                o[2][1] = fmaf(wz, a.y, o[2][1]);
                o[2][2] = fmaf(wz, b.x, o[2][2]);
                o[2][3] = fmaf(wz, b.y, o[2][3]);
            }
        }
#else
#pragma unroll
        for (int r = 0; r < kWideTile; ++r) {
            const int src_lane = (r & 3) * 8 + (r >> 2);
            float wx = __shfl_sync(0xffffffffu, w_key[0], src_lane);
            float wy = __shfl_sync(0xffffffffu, w_key[1], src_lane);
            float wz = __shfl_sync(0xffffffffu, w_key[2], src_lane);
            const uint8_t* row_ptr = v_tile + r * kRowBytes;
            uint32_t hh[2];
            e2m1x4_to_f16x4(*reinterpret_cast<const uint16_t*>(row_ptr + warp * kFp4HeadBytes + 2 * lane), hh);
            const float sc = e4m3_value(row_ptr[kFp4Data + warp * F::kFp4Scales + lane / kGroupLanes]) * 0x1p112f;
            const float2 a = f16x2_to_f32x2_m112(hh[0]);
            const float2 b = f16x2_to_f32x2_m112(hh[1]);
            wx *= sc;
            wy *= sc;
            wz *= sc;
            o[0][0] = fmaf(wx, a.x, o[0][0]);
            o[0][1] = fmaf(wx, a.y, o[0][1]);
            o[0][2] = fmaf(wx, b.x, o[0][2]);
            o[0][3] = fmaf(wx, b.y, o[0][3]);
            o[1][0] = fmaf(wy, a.x, o[1][0]);
            o[1][1] = fmaf(wy, a.y, o[1][1]);
            o[1][2] = fmaf(wy, b.x, o[1][2]);
            o[1][3] = fmaf(wy, b.y, o[1][3]);
            o[2][0] = fmaf(wz, a.x, o[2][0]);
            o[2][1] = fmaf(wz, a.y, o[2][1]);
            o[2][2] = fmaf(wz, b.x, o[2][2]);
            o[2][3] = fmaf(wz, b.y, o[2][3]);
        }
#endif
    }

    if (n > 4096u) {
        pdl_trigger();
    }

    // Write this split's partials for all 24 query heads (3 per warp); `decode_combine_wide`
    // combines all 24 heads in parallel across 24 SMs immediately after via PDL.
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        const int head = head0 + h;
        *reinterpret_cast<float4*>(partial_out + (size_t(head) * kMaxWideSplits + split) * kHeadDim + 4 * lane) =
            make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
        const float total_sum = warp_sum(sum[h]);
        if (lane == 0) {
            partial_max[head * kMaxWideSplits + split] = m[h];
            partial_sum[head * kMaxWideSplits + split] = total_sum;
        }
    }
}

}  // namespace

// Parallel 24-block combine + output gate for `decode_step_fp4[_g32]_wide`.
// Block `head = blockIdx.x` (0..23) of 8 warps (256 threads) combines all `used` splits of
// query head `head` in parallel across 24 SMs (~3-4 us vs ~70 us on 1 SM), then applies the
// output gate and triggers PDL for the output projection.
extern "C" __global__ void __launch_bounds__(256)
decode_combine_wide(const float* partial_out, const float* partial_max, const float* partial_sum,
                    const __nv_bfloat16* gate, __nv_bfloat16* out, const unsigned* position_ptr, unsigned slots,
                    int splits) {
    constexpr int kCombineWarps = 8;
    __shared__ float factors[kMaxWideSplits];
    __shared__ float reduce[kCombineWarps][kHeadDim];
    __shared__ float sm_total;

    const int head = blockIdx.x;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    const unsigned position = *position_ptr;
    const unsigned n = min(position + 1, slots);
    const unsigned total_tiles = (n + kWideTile - 1) / kWideTile;
    const int used = int(min(total_tiles, unsigned(splits)));

    pdl_trigger();
    pdl_wait();

    if (used == 1) {
        if (threadIdx.x < kHeadDim) {
            const float val = __ldcg(&partial_out[size_t(head) * kMaxWideSplits * kHeadDim + threadIdx.x]);
            const float total = __ldcg(&partial_sum[head * kMaxWideSplits]);
            const __nv_bfloat16 attn = __float2bfloat16(total == 0.f ? val : val / total);
            const float g = __uint_as_float(unsigned(__bfloat16_as_ushort(gate[head * kHeadDim + threadIdx.x])) << 16);
            out[head * kHeadDim + threadIdx.x] = to_bf16_ftz(fmul(__bfloat162float(attn), mlx_sigmoid(g)));
        }
        return;
    }

    if (warp == 0) {
        constexpr int kSteps = kMaxWideSplits / 32;
        float mj_arr[kSteps];
        float sj_arr[kSteps];
        float mx = -FLT_MAX;
#pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int j = lane + 32 * s;
            const bool valid = j < used;
            mj_arr[s] = valid ? __ldcg(&partial_max[head * kMaxWideSplits + j]) : -FLT_MAX;
            sj_arr[s] = valid ? __ldcg(&partial_sum[head * kMaxWideSplits + j]) : 0.f;
            mx = fmaxf(mx, mj_arr[s]);
        }
        mx = warp_max(mx);
        float total = 0.f;
#pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int j = lane + 32 * s;
            if (j < used) {
                const float fj = fast_exp(mj_arr[s] - mx);
                factors[j] = fj;
                total = fmaf(fj, sj_arr[s], total);
            }
        }
        total = warp_sum(total);
        if (lane == 0) {
            sm_total = total;
        }
    }
    float g_sig = 0.f;
    if (threadIdx.x < kHeadDim) {
        const float g_val =
            __uint_as_float(unsigned(__bfloat16_as_ushort(gate[head * kHeadDim + threadIdx.x])) << 16);
        g_sig = mlx_sigmoid(g_val);
    }
    __syncthreads();

    float c[4] = {};
    const float4* p_base = reinterpret_cast<const float4*>(partial_out + size_t(head) * kMaxWideSplits * kHeadDim);
    for (int j = warp; j < used; j += kCombineWarps) {
        const float fj = factors[j];
        const float4 p = __ldcg(p_base + j * 32 + lane);
        c[0] = fmaf(fj, p.x, c[0]);
        c[1] = fmaf(fj, p.y, c[1]);
        c[2] = fmaf(fj, p.z, c[2]);
        c[3] = fmaf(fj, p.w, c[3]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        reduce[warp][4 * lane + i] = c[i];
    }
    __syncthreads();

    if (threadIdx.x < kHeadDim) {
        const float lo = (reduce[0][threadIdx.x] + reduce[1][threadIdx.x]) +
                         (reduce[2][threadIdx.x] + reduce[3][threadIdx.x]);
        const float hi = (reduce[4][threadIdx.x] + reduce[5][threadIdx.x]) +
                         (reduce[6][threadIdx.x] + reduce[7][threadIdx.x]);
        const float val = lo + hi;
        const float total = sm_total;
        const __nv_bfloat16 attn = __float2bfloat16(total == 0.f ? val : val / total);
        out[head * kHeadDim + threadIdx.x] = to_bf16_ftz(fmul(__bfloat162float(attn), g_sig));
    }
}

extern "C" __global__ void __launch_bounds__(kWideThreads, 1)
decode_step_fp4_wide(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_weight,
                     const __nv_bfloat16* v_weight, const __nv_bfloat16* k_dynamic, const __nv_bfloat16* v_dynamic,
                     const float* k_static, const float* v_static, float* k_state, float* v_state,
                     const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale, const __nv_bfloat16* r_raw,
                     const __nv_bfloat16* r_scale, const __nv_bfloat16* table, const __nv_bfloat16* sinks,
                     const __nv_bfloat16* gate, uint8_t* k_cache, uint8_t* v_cache, float* partial_out,
                     float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,
                     const unsigned* position, unsigned slots, unsigned window, unsigned extent, int log_scale,
                     float alpha, float n_floor, float qk_threshold, float rel_threshold, float eps, float scale) {
    decode_step_wide<Fp4Format>(k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static, v_static, k_state,
                                v_state, q_raw, q_scale, r_raw, r_scale, table, sinks, gate, k_cache, v_cache,
                                partial_out, partial_max, partial_sum, counters, out, position, slots, window, extent,
                                log_scale, alpha, n_floor, qk_threshold, rel_threshold, eps, scale);
}

extern "C" __global__ void __launch_bounds__(kWideThreads, 1)
decode_step_fp4_g32_wide(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_weight,
                         const __nv_bfloat16* v_weight, const __nv_bfloat16* k_dynamic,
                         const __nv_bfloat16* v_dynamic, const float* k_static, const float* v_static,
                         float* k_state, float* v_state, const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale,
                         const __nv_bfloat16* r_raw, const __nv_bfloat16* r_scale, const __nv_bfloat16* table,
                         const __nv_bfloat16* sinks, const __nv_bfloat16* gate, uint8_t* k_cache, uint8_t* v_cache,
                         float* partial_out, float* partial_max, float* partial_sum, unsigned* counters,
                         __nv_bfloat16* out, const unsigned* position, unsigned slots, unsigned window,
                         unsigned extent, int log_scale, float alpha, float n_floor, float qk_threshold,
                         float rel_threshold, float eps, float scale) {
    decode_step_wide<Fp4G32Format>(k_raw, v_raw, k_weight, v_weight, k_dynamic, v_dynamic, k_static, v_static, k_state,
                                   v_state, q_raw, q_scale, r_raw, r_scale, table, sinks, gate, k_cache, v_cache,
                                   partial_out, partial_max, partial_sum, counters, out, position, slots, window,
                                   extent, log_scale, alpha, n_floor, qk_threshold, rel_threshold, eps, scale);
}

static_assert(sizeof(DecodeWideShared<Fp4Format>) == 80512);
static_assert(sizeof(DecodeWideShared<Fp4G32Format>) == 76352);


// Rounds a global cache's keys and values through a 4-bit format and back, in place,
// to measure what a 4-bit cache would cost in quality (`KvQuant` on the host). The
// storage stays BF16, which holds every rounded value exactly for NVFP4 and to 8
// significant bits for q4_0. Row r is row *start + r of k and v, or row r without
// start; each row is [8 heads, 128]. One warp per head of one row of k (blockIdx.y
// 0) or v (1); lane l holds elements 4l .. 4l + 3.
//
// mode 1, NVFP4: per 16 elements, scale s = E4M3(amax / 6) rounded to nearest, each
// element E2M1(x / s) rounded to nearest, ties to even, saturated to +-6.
// mode 2, q4_0 as llama.cpp's quantize_row_q4_0: per 32 elements, d = m / -8 for the
// signed element m of largest magnitude, q = min(15, floor(x / d + 8.5)), value
// (q - 8) * F16(d).
// With rotate, each head goes through the orthonormal 128-point Hadamard transform
// before rounding and back after, as if queries and outputs were rotated the same way
// and the cache stored rotated keys and values.
namespace {

__device__ __forceinline__ float e2m1_round(float y) {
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

// The orthonormal Hadamard transform (Sylvester order) of the warp's 128 elements;
// its own inverse.
__device__ __forceinline__ void hadamard128(float (&x)[4]) {
    const float a0 = x[0] + x[1], a1 = x[0] - x[1], a2 = x[2] + x[3], a3 = x[2] - x[3];
    x[0] = a0 + a2;
    x[2] = a0 - a2;
    x[1] = a1 + a3;
    x[3] = a1 - a3;
    const unsigned lane = threadIdx.x & 31u;
#pragma unroll
    for (unsigned m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, x[j], m);
            x[j] = (lane & m) ? o - x[j] : x[j] + o;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] *= 0.08838834764831845f;
    }
}

__device__ __forceinline__ void round_nvfp4(float (&x)[4]) {
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const __nv_fp8_storage_t s8 = __nv_cvt_float_to_fp8(amax / 6.f, __NV_SATFINITE, __NV_E4M3);
    const float s = __half2float(__half(__nv_cvt_fp8_to_halfraw(s8, __NV_E4M3)));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = s == 0.f ? 0.f : e2m1_round(__fdiv_rn(x[j], s)) * s;
    }
}

__device__ __forceinline__ void round_nvfp4_g32(float (&x)[4]) {
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const __nv_fp8_storage_t s8 = __nv_cvt_float_to_fp8(amax / 6.f, __NV_SATFINITE, __NV_E4M3);
    const float s = __half2float(__half(__nv_cvt_fp8_to_halfraw(s8, __NV_E4M3)));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = s == 0.f ? 0.f : e2m1_round(__fdiv_rn(x[j], s)) * s;
    }
}

__device__ __forceinline__ void round_q4_0(float (&x)[4]) {
    float m = x[0];
#pragma unroll
    for (int j = 1; j < 4; ++j) {
        if (fabsf(x[j]) > fabsf(m)) {
            m = x[j];
        }
    }
#pragma unroll
    for (unsigned o = 1; o < 8; o <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, m, o);
        // Ties keep the earlier element, as llama.cpp's scan does.
        const bool lower = (threadIdx.x & o) != 0;
        if (fabsf(other) > fabsf(m) || (fabsf(other) == fabsf(m) && lower)) {
            m = other;
        }
    }
    const float d = m / -8.f;
    const float id = d != 0.f ? 1.f / d : 0.f;
    const float dh = __half2float(__float2half_rn(d));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = min(15, int(x[j] * id + 8.5f));
        x[j] = float(q - 8) * dh;
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256)
kv_round_bf16(__nv_bfloat16* k, __nv_bfloat16* v, const unsigned* start, unsigned first, int mode, int rotate,
              int which) {
    // Everything this kernel reads comes from earlier kernels. It never triggers early, so
    // the next kernel starts after it ends.
    pdl_wait();
    if (!(which & (1 << blockIdx.y))) {
        return;
    }
    const unsigned row = blockIdx.x + first + (start ? *start : 0u);
    __nv_bfloat16* base = (blockIdx.y == 0 ? k : v) + size_t(row) * kKvRow + (threadIdx.x / 32) * kHeadDim +
                          (threadIdx.x & 31u) * 4;
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = __bfloat162float(base[j]);
    }
    if (rotate) {
        hadamard128(x);
    }
    if (mode == 1) {
        round_nvfp4(x);
    } else if (mode == 2) {
        round_q4_0(x);
    } else if (mode == 4) {
        round_nvfp4_g32(x);
    } else {
        unpack_e4m3x4(pack_e4m3x4(x[0], x[1], x[2], x[3]), x);
    }
    if (rotate) {
        hadamard128(x);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        base[j] = __float2bfloat16_rn(x[j]);
    }
}

// Rounds keys per channel instead of per token, as KIVI quantizes them: each group of
// 16 (mode 1, NVFP4) or 32 (mode 2, q4_0) consecutive rows from row `first` shares one
// scale per channel. One thread per group and channel of k ([rows, 1024]).
extern "C" __global__ void __launch_bounds__(256)
kv_round_channels_bf16(__nv_bfloat16* k, unsigned first, unsigned groups, int mode) {
    pdl_wait();
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups * kKvRow) {
        return;
    }
    const int rows = mode == 1 ? 16 : 32;
    __nv_bfloat16* base = k + (size_t(first) + size_t(i / kKvRow) * rows) * kKvRow + i % kKvRow;
    float x[32];
    float amax = 0.f, m = 0.f;
    for (int r = 0; r < rows; ++r) {
        x[r] = __bfloat162float(base[size_t(r) * kKvRow]);
        if (fabsf(x[r]) > fabsf(m)) {
            m = x[r];
        }
        amax = fmaxf(amax, fabsf(x[r]));
    }
    if (mode == 1) {
        const __nv_fp8_storage_t s8 = __nv_cvt_float_to_fp8(amax / 6.f, __NV_SATFINITE, __NV_E4M3);
        const float sc = __half2float(__half(__nv_cvt_fp8_to_halfraw(s8, __NV_E4M3)));
        for (int r = 0; r < rows; ++r) {
            x[r] = sc == 0.f ? 0.f : e2m1_round(__fdiv_rn(x[r], sc)) * sc;
        }
    } else {
        const float d = m / -8.f;
        const float id = d != 0.f ? 1.f / d : 0.f;
        const float dh = __half2float(__float2half_rn(d));
        for (int r = 0; r < rows; ++r) {
            x[r] = float(min(15, int(x[r] * id + 8.5f)) - 8) * dh;
        }
    }
    for (int r = 0; r < rows; ++r) {
        base[size_t(r) * kKvRow] = __float2bfloat16_rn(x[r]);
    }
}
