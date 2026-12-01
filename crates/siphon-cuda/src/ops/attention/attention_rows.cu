#include "attention_common.cuh"

// ---------------------------------------------------------------------------
// Attention of the 1 to 8 rows of a step, such as a speculative verify, at positions
// p0 .. p0 + m - 1 (p0 = *start), before their keys and values are appended. Row j
// attends causally over the keys at positions up to p0 + j within the window, as a
// decode step at that position would after appending, with the relative bias and sink of
// its own row.
//
// Each row's keys split by their distance d from the row. The keys at d >= 8 come from
// the cache as it is: the rows' new keys sit at d <= 7 from every row that sees them, so
// these keys are the same whichever rows the call holds. Two extra blocks per KV head (the
// recent blocks, rows 0 .. 3 and 4 .. 7) take d = 0 .. 7 and the sink, reading each key
// from the cache or, for the rows' own keys, from k_new and v_new rounded as the append
// rounds them. An earlier row still sees the old entry of the slot a later row's key goes
// to, at d >= slots - 7, when the ring has fewer than window + m - 1 slots.
//
// The other kRowsBlocks blocks of a KV head cut the cache slots into splits of 64 by
// absolute slot: block b takes splits b, b + kRowsBlocks, and so on, up to the last live
// slot. Warp w of a block takes keys 16 w .. 16 w + 15 of each of its splits, in a chunk,
// with its own copies in flight and its own running max, sums and outputs. Per chunk it
// computes S^T = K Q^T and O^T += V^T P^T with mma.sync.m16n8k16 and F32 accumulators.
// The query rows of the KV head (3 heads x m rows, qi = 3 j + h) are the N dimension, in
// ceil(3 m / 8) tiles of 8, so that the keys fill the M dimension of S and the head dims
// that of O. Numerics follow prefill attention: S in BF16 for a BF16 cache and in F16 for
// an E4M3 cache (E4M3 converts to F16 exactly, and a BF16 query is exact in F16 from
// 2^-14 up), the scale multiplies the F32 dot product, and P V runs in F16 with weights
// scaled by 2^15 and values converted to F16. The softmax sums add the F32 weights. The
// block merges its 4 warps in a fixed order and writes one partial output, max and sum
// per query row. The last blocks of the KV head to finish add the partials of the blocks
// in order, then the row's recent partial (rows_combine).
//
// Keys a row must not see score -inf and weigh exactly zero, so their products add
// exact zeros, and blocks without any of its keys leave max -FLT_MAX, sum 0 and output 0,
// which add nothing. Every element of S and of O^T depends only on its query row's column
// of Q and P and the chunk's keys, and each key's place in a chunk depends only on its
// slot. So a row's result depends only on its position, its query and the cache, never
// on m or the other rows: a call of one row at position p0 + j gives it bit for bit.
// ---------------------------------------------------------------------------

namespace {

constexpr int kRowsMax = 8;
// Query rows per KV head: 3 heads of up to 8 rows.
constexpr int kRowsQueries = kGroup * kRowsMax;
constexpr int kRowsWarps = 4;
constexpr int kRowsThreads = kRowsWarps * 32;
// Keys per warp chunk, the M dimension of one mma tile, and slots per split.
constexpr int kRowsChunk = 16;
constexpr int kRowsSplitSlots = kRowsWarps * kRowsChunk;
// Split blocks per KV head, and the partials per query row: theirs and the recent one.
constexpr int kRowsBlocks = 32;
constexpr int kRowsParts = kRowsBlocks + 1;
// Recent blocks per KV head, one row per warp.
constexpr int kRowsRecentBlocks = 2;
// Distances the recent blocks take. A row sees the new keys of rows before it at
// distances up to kRowsMax - 1.
constexpr int kRowsRecent = 8;
static_assert(kRowsRecent >= kRowsMax && kRowsRecent == 8);

// Chunks each warp keeps in flight: one for BF16 (each warp refills its key and value
// tiles as soon as it has read them), three for E4M3, within two blocks per SM.
template <class F>
struct RowsStages;
template <>
struct RowsStages<Bf16Format> {
    static constexpr int kValue = 1;
};
template <>
struct RowsStages<Fp8Format> {
#if SIPHON_SM89
    // On sm_89 (100 KiB SMEM/SM), 2 stages = 32 KiB/CTA fits 3 CTAs/SM (12 warps/SM) for
    // NT=1/batch kernels and preserves 36 KiB L1 cache for NT=2/3 (vs 48 KiB -> 2 CTAs/SM
    // and only 4 KiB L1). Sliding windows (1024 slots / 16 splits = 1 chunk/warp) never use
    // a 3rd stage anyway.
    static constexpr int kValue = 2;
#else
    static constexpr int kValue = 3;
#endif
};
template <>
struct RowsStages<Fp4Format> {
    static constexpr int kValue = 3;
};
template <>
struct RowsStages<Fp4G32Format> {
    static constexpr int kValue = 3;
};

template <class F>
struct alignas(16) RowsShared {
    static constexpr int kStages = RowsStages<F>::kValue;
    // Each warp's key and value chunks, [16, 128], 16-byte chunk c of row r at c ^ (r & 7);
    // NVFP4: [16, 64] bytes, chunk c of row r at c ^ (r & 3), then [16, 4 or 8] scales.
    static constexpr int kTileElems =
        F::kFp4 ? kRowsChunk * (kFp4HeadBytes + F::kFp4Scales) : kRowsChunk * kHeadDim;
    typename F::Elem k[kRowsWarps][kStages][kTileElems];
    typename F::Elem v[kRowsWarps][kStages][kTileElems];
};
// Where a warp's NVFP4 tile keeps its scales.
constexpr int kRowsFp4Scales = kRowsChunk * kFp4HeadBytes;

// What a split block keeps in the chunks' place once its warps are done: two sums of
// scaled warp outputs, and each warp's max and sum per query row.
// Element (qi, dim) of a sum sits at column rows_merge_column(dim) of row qi: the padding
// and the XOR keep the lanes of a warp, which hold 8 dims 16 apart, on distinct banks.
constexpr int kRowsMergeStride = kHeadDim + 4;
__device__ __forceinline__ int rows_merge_column(int dim) {
    return dim ^ ((dim >> 4) & 7);
}
struct RowsMerge {
    float o[2][kRowsQueries][kRowsMergeStride];
    float m[kRowsWarps][kRowsQueries];
    float l[kRowsWarps][kRowsQueries];
};
static_assert(sizeof(RowsMerge) <= sizeof(RowsShared<Bf16Format>));

// What a combining block keeps in shared memory: its arrival order among the KV head's
// blocks, and the rescale factor of every partial and the combined sum of up to kRowsWarps
// query rows at once. On non-GB202 GPUs (`!SIPHON_CLUSTER16`: all sm_89 Ada cards and
// smaller sm_120a Blackwell cards), 12 combiners x 2 queries lets sliding-window
// attention_rows launch fewer blocks/head (e.g. 16 split + 2 recent = 18 blocks/head,
// 144 blocks = 1 exact wave on 128 SMs). On GB202 (`SIPHON_CLUSTER16=1`, 170-188 SMs),
// 24 combiners x 1 query keeps 1 query/combiner for all W=1..8 while `ops/attention.rs`
// clamps sliding `rows_blocks` to `max(19, 3 * rows)` (1 wave for W=1..7).
#if !SIPHON_CLUSTER16
constexpr int kRowsCombineQueries = 2;
constexpr int kRowsCombiners = 12;
#else
constexpr int kRowsCombineQueries = 1;
constexpr int kRowsCombiners = 24;
#endif
struct RowsCombine {
    float factor[kRowsWarps][kRowsParts];
    float total[kRowsWarps];
    unsigned arrival;
};
static_assert(kRowsCombiners * kRowsCombineQueries == kRowsQueries);

// Four BF16 values rounded as the cache stores and reads them back.
template <class F>
__device__ __forceinline__ void rows_cache_values4(float (&v)[4]) {
    if constexpr (sizeof(typename F::Elem) == 1 && !F::kFp4) {
        unpack_e4m3x4(pack_e4m3x4(v[0], v[1], v[2], v[3]), v);
    }
}

template <int N>
__device__ __forceinline__ void copy_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// The 8x8 B16 matrix of a fragment, transposed.
__device__ __forceinline__ uint32_t movmatrix_trans(uint32_t x) {
    uint32_t r;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}

// Byte offset of 16-byte chunk `chunk` of row `row` in a warp's [16, 128] chunk tile.
template <class F>
__device__ __forceinline__ int rows_offset(int row, int chunk) {
    if constexpr (F::kFp4) {
        return row * kFp4HeadBytes + ((chunk ^ (row & 3)) << 4);
    }
    constexpr int kRowBytes = kHeadDim * int(sizeof(typename F::Elem));
    return row * kRowBytes + ((chunk ^ (row & 7)) << 4);
}

// Starts copying the 16 keys or values of KV head `kv_head` from slot `first` into a
// warp's tile; slots at or past `end` read as zeros. Every lane of the warp calls it.
template <class F>
__device__ __forceinline__ void rows_copy_chunk(typename F::Elem* dst, const typename F::Elem* cache, int kv_head,
                                                unsigned first, unsigned end, int lane) {
    const uint64_t policy = l2_evict_first();
    if constexpr (F::kFp4) {
        // 4 data chunks per row, two per lane, and lanes 0 .. 15 copy row lane's scales.
        constexpr int kChunks = kFp4HeadBytes / 16;
#pragma unroll
        for (int k = 0; k < kRowsChunk * kChunks / 32; ++k) {
            const int i = lane + 32 * k;
            const int row = i / kChunks;
            const int chunk = i % kChunks;
            const unsigned slot = first + row;
            const bool valid = slot < end;
            copy_async16_evict(reinterpret_cast<char*>(dst) + rows_offset<F>(row, chunk),
                               cache + fp4_data_f<F>(valid ? slot : 0, kv_head) + chunk * 16, valid, policy);
        }
        if (lane < kRowsChunk) {
            const unsigned slot = first + lane;
            const bool valid = slot < end;
            // Keep scales at normal L2 priority so sibling KV-head CTAs share the 32-/64-B sector.
            copy_async_scales<F::kFp4Scales>(
                reinterpret_cast<char*>(dst) + kRowsFp4Scales + lane * F::kFp4Scales,
                cache + fp4_scales_f<F>(valid ? slot : 0, kv_head), valid);
        }
        return;
    }
    constexpr int kChunks = kHeadDim * int(sizeof(typename F::Elem)) / 16;
    constexpr int kElems = 16 / int(sizeof(typename F::Elem));
#pragma unroll
    for (int k = 0; k < kRowsChunk * kChunks / 32; ++k) {
        const int i = lane + 32 * k;
        const int row = i / kChunks;
        const int chunk = i % kChunks;
        const unsigned slot = first + row;
        const bool valid = slot < end;
        const size_t offset = size_t(valid ? slot : 0) * kKvRow + kv_head * kHeadDim + chunk * kElems;
        copy_async16_evict(reinterpret_cast<char*>(dst) + rows_offset<F>(row, chunk), cache + offset, valid, policy);
    }
}

// Distance from slot `slot` to a row's newest slot in a cache of `slots` slots.
__device__ __forceinline__ unsigned rows_distance(unsigned newest, unsigned slot, unsigned slots) {
    return newest >= slot ? newest - slot : newest + slots - slot;
}

// Four cache elements as loaded, and as F32.
template <class F>
struct RowsRaw4;
template <>
struct RowsRaw4<Bf16Format> {
    using Type = uint2;
    __device__ static void unpack(uint2 raw, float (&v)[4]) { unpack_bf16x4(raw, v); }
};
template <>
struct RowsRaw4<Fp8Format> {
    using Type = uint32_t;
    __device__ static void unpack(uint32_t raw, float (&v)[4]) { unpack_e4m3x4(raw, v); }
};
template <>
struct RowsRaw4<Fp4Format> {
    using Type = uint32_t;
    // Two bytes of E2M1 pairs, then the scale.
    __device__ static void unpack(uint32_t raw, float (&v)[4]) {
#if SIPHON_SM89
        const float sc = e4m3_to_f32_scaled_sm89<112>(uint8_t(raw >> 16));
        const float2 a = e2m1x2_to_f32x2_m112_sm89(raw);
        const float2 b = e2m1x2_to_f32x2_m112_sm89(raw >> 8);
#else
        uint32_t h[2];
        e2m1x4_to_f16x4(raw & 0xffffu, h);
        const float sc = e4m3_value(uint8_t(raw >> 16));
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h[0]));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h[1]));
#endif
        v[0] = a.x * sc;
        v[1] = a.y * sc;
        v[2] = b.x * sc;
        v[3] = b.y * sc;
    }
};
template <>
struct RowsRaw4<Fp4G32Format> : RowsRaw4<Fp4Format> {};

// A recent block: each row's keys at distances 0 .. 7 and its sink. Warp w of recent block
// r takes row 4 r + w. Lane l scores key d = l % 8 over dims 32 (l / 8) .. 32 (l / 8) + 31
// for the 3 heads, adds the 4 parts by a butterfly, and adds the weighted values of dims
// 4 l .. 4 l + 3 over d = 0 .. 7 in order. Writes partial kRowsBlocks of each query row.
// Every load goes out first, from both places a key or value may come from (row 0 or slot 0
// where one does not apply), so that the block waits for memory once.
template <class F, bool kDirectCombine = false, bool kTree = false>
__device__ __forceinline__ void rows_recent(const __nv_bfloat16* q, const __nv_bfloat16* k_new,
                                            const __nv_bfloat16* v_new, const typename F::Elem* k_cache,
                                            const typename F::Elem* v_cache, const __nv_bfloat16* bias,
                                            const __nv_bfloat16* sinks, float* partial_out, float* partial_max,
                                            float* partial_sum, unsigned start, int rows, unsigned slots,
                                            unsigned window, unsigned extent, float scale, int recent_block,
                                            const RowsMerge* mg = nullptr, __nv_bfloat16* out = nullptr,
                                            const __nv_bfloat16* gate = nullptr,
                                            const uint32_t* tree_depth = nullptr,
                                            const int* tree_attn_anc = nullptr) {
    using Raw4 = typename RowsRaw4<F>::Type;
    constexpr int kElems = F::kChunkElems;
    const int kv_head = blockIdx.x;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int head0 = kv_head * kGroup;
    const int d = lane % kRowsRecent;
    const int part = lane / kRowsRecent;
    static_assert(kRowsRecentBlocks * kRowsWarps == kRowsMax);
    const int j = recent_block * kRowsWarps + warp;
    if (j >= rows) {
        return;
    }
    const int row_depth = kTree ? int(tree_depth[j]) : j;
    const unsigned position = start + unsigned(row_depth);
    const unsigned newest = position % slots;
    // Whether key `dist` exists, whether it is a row's new key, and its slot otherwise.
    const auto exists = [&](int dist) { return unsigned(dist) <= position && (window == 0 || unsigned(dist) < window); };
    const auto old_slot = [&](int dist) {
        return exists(dist) && dist > row_depth ? (newest >= unsigned(dist) ? newest - dist : newest + slots - dist) : 0u;
    };
    const auto anc_row = [&](int dist) {
        if constexpr (kTree) {
            return tree_attn_anc[j * kRowsRecent + dist];
        } else {
            return dist <= j ? j - dist : -1;
        }
    };

    uint4 key_new[4];
    uint4 key_old[32 / kElems];
    uint16_t key_old_scales = 0;
    uint4 q_raw[kGroup][4];
    unsigned short bias_raw[kGroup];
    unsigned short sink_raw[kGroup];
    uint2 value_new[kRowsRecent];
    Raw4 value_old[kRowsRecent];
    {
        const int anc_d = anc_row(d);
        const __nv_bfloat16* src = k_new + (size_t(anc_d >= 0 ? anc_d : 0) * kKvHeads + kv_head) * kHeadDim + 32 * part;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            key_new[c] = *reinterpret_cast<const uint4*>(src + 8 * c);
        }
        if constexpr (F::kFp4) {
            key_old[0] = *reinterpret_cast<const uint4*>(k_cache + fp4_data_f<F>(old_slot(d), kv_head) + 16 * part);
            if constexpr (F::kFp4Group == 32) {
                const uint8_t s = k_cache[fp4_scales_f<F>(old_slot(d), kv_head) + part];
                key_old_scales = uint16_t(s) | (uint16_t(s) << 8);
            } else {
                key_old_scales =
                    *reinterpret_cast<const uint16_t*>(k_cache + fp4_scales_f<F>(old_slot(d), kv_head) + 2 * part);
            }
        } else {
            const typename F::Elem* old = k_cache + size_t(old_slot(d)) * kKvRow + kv_head * kHeadDim + 32 * part;
#pragma unroll
            for (int c = 0; c < 32 / kElems; ++c) {
                key_old[c] = *reinterpret_cast<const uint4*>(old + kElems * c);
            }
        }
    }
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        const size_t query = size_t(j) * kHeads + head0 + h;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            q_raw[h][c] = *reinterpret_cast<const uint4*>(q + query * kHeadDim + 32 * part + 8 * c);
        }
        bias_raw[h] = __bfloat16_as_ushort(bias[query * extent + min(unsigned(d), extent - 1)]);
        sink_raw[h] = __bfloat16_as_ushort(sinks[query]);
    }
#pragma unroll
    for (int key_d = 0; key_d < kRowsRecent; ++key_d) {
        const int anc_kd = anc_row(key_d);
        value_new[key_d] = *reinterpret_cast<const uint2*>(
            v_new + (size_t(anc_kd >= 0 ? anc_kd : 0) * kKvHeads + kv_head) * kHeadDim + 4 * lane);
        if constexpr (F::kFp4) {
            // Two data bytes in the low half, the group's scale above them.
            constexpr int kGroupLanes = F::kFp4Group / 4;
            value_old[key_d] =
                Raw4(*reinterpret_cast<const uint16_t*>(v_cache + fp4_data_f<F>(old_slot(key_d), kv_head) + 2 * lane)) |
                Raw4(v_cache[fp4_scales_f<F>(old_slot(key_d), kv_head) + lane / kGroupLanes]) << 16;
        } else {
            value_old[key_d] = *reinterpret_cast<const Raw4*>(v_cache + size_t(old_slot(key_d)) * kKvRow +
                                                              kv_head * kHeadDim + 4 * lane);
        }
    }

    // Key d of this row, dims 32 part .. 32 part + 31, as attention reads it.
    float key[32];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float lo[4], hi[4];
        unpack_bf16x4(make_uint2(key_new[c].x, key_new[c].y), lo);
        unpack_bf16x4(make_uint2(key_new[c].z, key_new[c].w), hi);
        rows_cache_values4<F>(lo);
        rows_cache_values4<F>(hi);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            key[8 * c + e] = lo[e];
            key[8 * c + 4 + e] = hi[e];
        }
    }
    if (d > row_depth) {
        if constexpr (F::kFp4) {
            unpack_fp4x32(key_old[0], uint8_t(key_old_scales & 0xffu), uint8_t(key_old_scales >> 8), key);
        } else {
#pragma unroll
            for (int c = 0; c < 32 / kElems; ++c) {
                float v[kElems];
                F::unpack_chunk(key_old[c], v);
#pragma unroll
                for (int e = 0; e < kElems; ++e) {
                    key[kElems * c + e] = v[e];
                }
            }
        }
    }
    float weight[kGroup];
    float row_max[kGroup];
    float row_sum[kGroup];
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        float dot = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float v[8];
            unpack_bf16x8(q_raw[h][c], v);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                dot = fmaf(v[e], key[8 * c + e], dot);
            }
        }
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        float score = -INFINITY;
        if (exists(d)) {
            score = dot * scale;
            if (unsigned(d) < extent) {
                score += __uint_as_float(unsigned(bias_raw[h]) << 16);
            }
        }
        float mx = score;
#pragma unroll
        for (int offset = 1; offset < kRowsRecent; offset *= 2) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, offset));
        }
        const float sink = __uint_as_float(unsigned(sink_raw[h]) << 16);
        row_max[h] = fmaxf(mx, sink);
        weight[h] = exp2_ftz(fmaf(score - row_max[h], kLog2e, kPScaleLog2));
        float total = weight[h];
#pragma unroll
        for (int offset = 1; offset < kRowsRecent; offset *= 2) {
            total += __shfl_xor_sync(0xffffffffu, total, offset);
        }
        row_sum[h] = total + exp2_ftz(fmaf(sink - row_max[h], kLog2e, kPScaleLog2));
    }
    // Weighted values of dims 4 lane .. 4 lane + 3. A key that does not exist weighs 0.
    float o[kGroup][4] = {};
#pragma unroll
    for (int key_d = 0; key_d < kRowsRecent; ++key_d) {
        float v[4];
        if (key_d <= row_depth) {
            unpack_bf16x4(value_new[key_d], v);
            rows_cache_values4<F>(v);
        } else {
            RowsRaw4<F>::unpack(value_old[key_d], v);
        }
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            const float w = __shfl_sync(0xffffffffu, weight[h], key_d);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                o[h][e] = fmaf(w, v[e], o[h][e]);
            }
        }
    }
    if constexpr (kDirectCombine) {
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            const int qi = j * kGroup + h;
            const float recent_m = __shfl_sync(0xffffffffu, row_max[h], 0);
            const float recent_l = __shfl_sync(0xffffffffu, row_sum[h], 0);
            const size_t query = size_t(j) * kHeads + head0 + h;
            const size_t at_base = query * kHeadDim + 4 * lane;
            if (mg != nullptr) {
                const float split_m = mg->m[0][qi];
                const float split_l = mg->l[0][qi];
                const float largest = fmaxf(split_m, recent_m);
                const float split_factor = exp2_ftz((split_m - largest) * kLog2e);
                const float recent_factor = exp2_ftz((recent_m - largest) * kLog2e);
                const float total = fmaf(recent_factor, recent_l, fmaf(split_factor, split_l, 0.f));
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float split_v = mg->o[0][qi][rows_merge_column(4 * lane + e)];
                    const float value = fmaf(recent_factor, o[h][e], fmaf(split_factor, split_v, 0.f));
                    const __nv_bfloat16 attn = __float2bfloat16(value / total);
                    const size_t at = at_base + e;
                    out[at] = gate != nullptr
                                  ? to_bf16_ftz(fmul(__bfloat162float(attn), mlx_sigmoid(__bfloat162float(gate[at]))))
                                  : attn;
                }
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const __nv_bfloat16 attn = __float2bfloat16(o[h][e] / recent_l);
                    const size_t at = at_base + e;
                    out[at] = gate != nullptr
                                  ? to_bf16_ftz(fmul(__bfloat162float(attn), mlx_sigmoid(__bfloat162float(gate[at]))))
                                  : attn;
                }
            }
        }
    } else {
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            const size_t query = size_t(j) * kHeads + head0 + h;
            *reinterpret_cast<float4*>(partial_out + (query * kRowsParts + kRowsBlocks) * kHeadDim + 4 * lane) =
                make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
            if (lane == 0) {
                partial_max[query * kRowsParts + kRowsBlocks] = row_max[h];
                partial_sum[query * kRowsParts + kRowsBlocks] = row_sum[h];
            }
        }
    }
}

// An acquire load at GPU scope.
__device__ __forceinline__ unsigned load_acquire(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// Appends row `row` of KV head `kv_head` from `k_new`/`v_new` into `dst_k`/`dst_v`
// (at slot `row` for tree staging, or `(start + row) % slots` otherwise). All 128 threads
// (`d = threadIdx.x`) participate uniformly; for NVFP4/NVFP4-G32, each group of 16 or 32
// lanes cooperates via warp shuffles (1 element/thread, bit-exact with `fp4_group` /
// `fp4_group32` and `kv_append_rows_fp4[_g32]`).
template <class F, bool kTree>
__device__ __forceinline__ void rows_append_kv(const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
                                               typename F::Elem* dst_k, typename F::Elem* dst_v, int kv_head,
                                               unsigned start, unsigned slots, int row) {
    const int d = threadIdx.x;
    const size_t channel = size_t(kv_head) * kHeadDim + d;
    const unsigned slot_idx = kTree ? unsigned(row) : (start + unsigned(row)) % slots;
    if constexpr (F::kFp4) {
        const int lane = d & 31;
#pragma unroll 1
        for (int kv = 0; kv < 2; ++kv) {
            const float x = __bfloat162float((kv == 0 ? k_new : v_new)[size_t(row) * kKvRow + channel]);
            float amax = fabsf(x);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            if constexpr (F::kFp4Group == 32) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
            }
            const uint8_t sc = fp4_scale_of(amax);
            const float s = e4m3_value(sc);
            const float q = s == 0.f ? 0.f : __fdiv_rn(x, s);
#if SIPHON_SM89
            uint32_t c = e2m1_code_sm89(q);
            c |= __shfl_xor_sync(0xffffffffu, c, 1) << 4;
            c |= __shfl_xor_sync(0xffffffffu, c, 2) << 8;
            c |= __shfl_xor_sync(0xffffffffu, c, 4) << 16;
#else
            const float q1 = __shfl_xor_sync(0xffffffffu, q, 1);
            const float q2 = __shfl_xor_sync(0xffffffffu, q, 2);
            const float q3 = __shfl_xor_sync(0xffffffffu, q1, 2);
            uint16_t h16;
            asm("{\n.reg .b8 b0, b1;\n"
                "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
                "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
                "mov.b16 %0, {b0, b1};\n}"
                : "=h"(h16)
                : "f"(q), "f"(q1), "f"(q2), "f"(q3));
            const uint32_t hi16 = __shfl_xor_sync(0xffffffffu, uint32_t(h16), 4);
            const uint32_t c = uint32_t(h16) | (hi16 << 16);
#endif
            typename F::Elem* cache = kv == 0 ? dst_k : dst_v;
            if ((lane & 7) == 0) {
                *reinterpret_cast<uint32_t*>(cache + fp4_data_f<F>(slot_idx, kv_head) + d / 2) = c;
            }
            if ((d & (F::kFp4Group - 1)) == 0) {
                cache[fp4_scales_f<F>(slot_idx, kv_head) + d / F::kFp4Group] = sc;
            }
        }
    } else {
        const size_t dst = size_t(slot_idx) * kKvRow + channel;
        F::store1(dst_k + dst, k_new[size_t(row) * kKvRow + channel]);
        F::store1(dst_v + dst, v_new[size_t(row) * kKvRow + channel]);
    }
}

// The combine of the partials of the KV head blockIdx.x, for its query row `combiner`. Each query row's partials (split blocks 0 ..
// used - 1, then the recent partial) are scaled by e^(their max - the largest max) and
// summed in that order, then the output is divided by the sum and rounded to BF16. With a
// non-null `gate`, the output is then gated as attention_gate_bf16 in elementwise.cu does.
// Then the key and value of the KV head's rows go to slot (*start + row) mod slots, as
// kv_append_rows does: every block of the KV head has finished reading the caches, and the
// other KV heads read other channels.
//
// Split blocks `used` and later hold no keys: their partials are max -FLT_MAX, sum 0 and
// output 0, which add exactly nothing, so they are not read.
template <class F, bool kSingleCombiner = false, bool kTree = false>
__device__ __forceinline__ void rows_combine(RowsCombine& sm, const float* partial_out, const float* partial_max,
                                             const float* partial_sum, __nv_bfloat16* out,
                                             const __nv_bfloat16* gate, const __nv_bfloat16* k_new,
                                             const __nv_bfloat16* v_new, typename F::Elem* k_cache,
                                             typename F::Elem* v_cache, unsigned start, int rows,
                                             unsigned slots, int used, int combiner, int combiners,
                                             typename F::Elem* k_stage = nullptr,
                                             typename F::Elem* v_stage = nullptr) {
    static_assert(kRowsBlocks == 32 && kRowsThreads == kHeadDim && kRowsWarps >= kRowsCombineQueries);
    static_assert(kRowsCombiners >= kRowsMax);
    const int kv_head = blockIdx.x;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int queries = kGroup * rows;
    const int d = threadIdx.x;
    const auto compute_factors = [&](int slot, size_t query) {
        const float m = lane < used ? __ldcg(&partial_max[query * kRowsParts + lane]) : -FLT_MAX;
        const float s = lane < used ? __ldcg(&partial_sum[query * kRowsParts + lane]) : 0.f;
        const float recent_max = __ldcg(&partial_max[query * kRowsParts + kRowsBlocks]);
        const float recent_sum = __ldcg(&partial_sum[query * kRowsParts + kRowsBlocks]);
        const float largest = fmaxf(warp_max(m), recent_max);
        const float factor = exp2_ftz((m - largest) * kLog2e);
        const float recent_factor = exp2_ftz((recent_max - largest) * kLog2e);
        sm.factor[slot][lane] = factor;
        float total = 0.f;
#pragma unroll
        for (int b = 0; b < kRowsBlocks; ++b) {
            total = fmaf(__shfl_sync(0xffffffffu, factor, b), __shfl_sync(0xffffffffu, s, b), total);
        }
        total = fmaf(recent_factor, recent_sum, total);
        if (lane == 0) {
            sm.factor[slot][kRowsBlocks] = recent_factor;
            sm.total[slot] = total;
        }
    };
    const auto finish_query = [&](int slot, size_t query, float value) {
        value = fmaf(sm.factor[slot][kRowsBlocks],
                     __ldcg(&partial_out[(query * kRowsParts + kRowsBlocks) * kHeadDim + d]), value);
        const float total = sm.total[slot];
        const __nv_bfloat16 attn = __float2bfloat16(value / total);
        const size_t at = query * kHeadDim + d;
        out[at] = gate != nullptr
                      ? to_bf16_ftz(fmul(__bfloat162float(attn), mlx_sigmoid(__bfloat162float(gate[at]))))
                      : attn;
    };
    typename F::Elem* const dst_k = kTree ? k_stage : k_cache;
    typename F::Elem* const dst_v = kTree ? v_stage : v_cache;
    if constexpr (kSingleCombiner) {
        // Single-block combine for batched decode / multi-row verify: up to 4 query rows per
        // iteration (one warp per query row for factor reduction), interleaving partial loads
        // across active query rows with branch-free inner loops for higher L2 MLP and
        // bit-exact summation order.
        for (int qi0 = 0; qi0 < queries; qi0 += kRowsWarps) {
            const int qi_w = qi0 + warp;
            if (qi_w < queries) {
                const size_t query = size_t(qi_w / kGroup) * kHeads + kv_head * kGroup + qi_w % kGroup;
                compute_factors(warp, query);
            }
            __syncthreads();
            const int batch_q = min(kRowsWarps, queries - qi0);
            const auto q_of = [&](int j) {
                const int qi = qi0 + j;
                return size_t(qi / kGroup) * kHeads + kv_head * kGroup + qi % kGroup;
            };
            if (batch_q == 3) {
                const size_t q0 = q_of(0), q1 = q_of(1), q2 = q_of(2);
                float v0 = 0.f, v1 = 0.f, v2 = 0.f;
                int b = 0;
                for (; b + 1 < used; b += 2) {
                    const float p0a = __ldcg(&partial_out[(q0 * kRowsParts + b) * kHeadDim + d]);
                    const float p1a = __ldcg(&partial_out[(q1 * kRowsParts + b) * kHeadDim + d]);
                    const float p2a = __ldcg(&partial_out[(q2 * kRowsParts + b) * kHeadDim + d]);
                    const float p0b = __ldcg(&partial_out[(q0 * kRowsParts + b + 1) * kHeadDim + d]);
                    const float p1b = __ldcg(&partial_out[(q1 * kRowsParts + b + 1) * kHeadDim + d]);
                    const float p2b = __ldcg(&partial_out[(q2 * kRowsParts + b + 1) * kHeadDim + d]);
                    v0 = fmaf(sm.factor[0][b], p0a, v0);
                    v1 = fmaf(sm.factor[1][b], p1a, v1);
                    v2 = fmaf(sm.factor[2][b], p2a, v2);
                    v0 = fmaf(sm.factor[0][b + 1], p0b, v0);
                    v1 = fmaf(sm.factor[1][b + 1], p1b, v1);
                    v2 = fmaf(sm.factor[2][b + 1], p2b, v2);
                }
                if (b < used) {
                    v0 = fmaf(sm.factor[0][b], __ldcg(&partial_out[(q0 * kRowsParts + b) * kHeadDim + d]), v0);
                    v1 = fmaf(sm.factor[1][b], __ldcg(&partial_out[(q1 * kRowsParts + b) * kHeadDim + d]), v1);
                    v2 = fmaf(sm.factor[2][b], __ldcg(&partial_out[(q2 * kRowsParts + b) * kHeadDim + d]), v2);
                }
                finish_query(0, q0, v0);
                finish_query(1, q1, v1);
                finish_query(2, q2, v2);
            } else if (batch_q == 4) {
                const size_t q0 = q_of(0), q1 = q_of(1), q2 = q_of(2), q3 = q_of(3);
                float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
                int b = 0;
                for (; b + 1 < used; b += 2) {
                    const float p0a = __ldcg(&partial_out[(q0 * kRowsParts + b) * kHeadDim + d]);
                    const float p1a = __ldcg(&partial_out[(q1 * kRowsParts + b) * kHeadDim + d]);
                    const float p2a = __ldcg(&partial_out[(q2 * kRowsParts + b) * kHeadDim + d]);
                    const float p3a = __ldcg(&partial_out[(q3 * kRowsParts + b) * kHeadDim + d]);
                    const float p0b = __ldcg(&partial_out[(q0 * kRowsParts + b + 1) * kHeadDim + d]);
                    const float p1b = __ldcg(&partial_out[(q1 * kRowsParts + b + 1) * kHeadDim + d]);
                    const float p2b = __ldcg(&partial_out[(q2 * kRowsParts + b + 1) * kHeadDim + d]);
                    const float p3b = __ldcg(&partial_out[(q3 * kRowsParts + b + 1) * kHeadDim + d]);
                    v0 = fmaf(sm.factor[0][b], p0a, v0);
                    v1 = fmaf(sm.factor[1][b], p1a, v1);
                    v2 = fmaf(sm.factor[2][b], p2a, v2);
                    v3 = fmaf(sm.factor[3][b], p3a, v3);
                    v0 = fmaf(sm.factor[0][b + 1], p0b, v0);
                    v1 = fmaf(sm.factor[1][b + 1], p1b, v1);
                    v2 = fmaf(sm.factor[2][b + 1], p2b, v2);
                    v3 = fmaf(sm.factor[3][b + 1], p3b, v3);
                }
                if (b < used) {
                    v0 = fmaf(sm.factor[0][b], __ldcg(&partial_out[(q0 * kRowsParts + b) * kHeadDim + d]), v0);
                    v1 = fmaf(sm.factor[1][b], __ldcg(&partial_out[(q1 * kRowsParts + b) * kHeadDim + d]), v1);
                    v2 = fmaf(sm.factor[2][b], __ldcg(&partial_out[(q2 * kRowsParts + b) * kHeadDim + d]), v2);
                    v3 = fmaf(sm.factor[3][b], __ldcg(&partial_out[(q3 * kRowsParts + b) * kHeadDim + d]), v3);
                }
                finish_query(0, q0, v0);
                finish_query(1, q1, v1);
                finish_query(2, q2, v2);
                finish_query(3, q3, v3);
            } else {
                for (int j = 0; j < batch_q; ++j) {
                    const size_t qj = q_of(j);
                    float vj = 0.f;
                    for (int b = 0; b < used; ++b) {
                        vj = fmaf(sm.factor[j][b], __ldcg(&partial_out[(qj * kRowsParts + b) * kHeadDim + d]), vj);
                    }
                    finish_query(j, qj, vj);
                }
            }
            if (qi0 + kRowsWarps < queries) {
                __syncthreads();
            }
        }
        if (dst_k != nullptr) {
            for (int row = 0; row < rows; ++row) {
                rows_append_kv<F, kTree>(k_new, v_new, dst_k, dst_v, kv_head, start, slots, row);
            }
        }
        return;
    }
    // This block's query rows j are qi = combiner + j * combiners.
    const auto query_of = [&](int j) {
        const int qi = combiner + j * combiners;
        return size_t(qi / kGroup) * kHeads + kv_head * kGroup + qi % kGroup;
    };
    const auto owns = [&](int j) { return combiner + j * combiners < queries; };
    if (warp < kRowsCombineQueries && owns(warp)) {
        compute_factors(warp, query_of(warp));
    }
    __syncthreads();
    if constexpr (kRowsCombineQueries == 2) {
        if (owns(1)) {
            const size_t q0 = query_of(0), q1 = query_of(1);
            float v0 = 0.f, v1 = 0.f;
            for (int b = 0; b < used; ++b) {
                v0 = fmaf(sm.factor[0][b], __ldcg(&partial_out[(q0 * kRowsParts + b) * kHeadDim + d]), v0);
                v1 = fmaf(sm.factor[1][b], __ldcg(&partial_out[(q1 * kRowsParts + b) * kHeadDim + d]), v1);
            }
            finish_query(0, q0, v0);
            finish_query(1, q1, v1);
        } else if (owns(0)) {
            const size_t q0 = query_of(0);
            float v0 = 0.f;
            for (int b = 0; b < used; ++b) {
                v0 = fmaf(sm.factor[0][b], __ldcg(&partial_out[(q0 * kRowsParts + b) * kHeadDim + d]), v0);
            }
            finish_query(0, q0, v0);
        }
    } else {
#pragma unroll
        for (int j = 0; j < kRowsCombineQueries; ++j) {
            if (owns(j)) {
                const size_t qj = query_of(j);
                float vj = 0.f;
                for (int b = 0; b < used; ++b) {
                    vj = fmaf(sm.factor[j][b], __ldcg(&partial_out[(qj * kRowsParts + b) * kHeadDim + d]), vj);
                }
                finish_query(j, qj, vj);
            }
        }
    }
    // Since combiners = min(3 * rows, kRowsCombiners) >= rows (for rows <= kRowsMax = 8),
    // combiners 0 .. rows - 1 each append one row in parallel with a single call site.
    if (dst_k != nullptr && combiner < rows) {
        rows_append_kv<F, kTree>(k_new, v_new, dst_k, dst_v, kv_head, start, slots, combiner);
    }
}

// A split block: see the section comment. NT is the number of 8-column tiles of query
// rows, ceil(3 m / 8). Strides splits by `split_stride` (1..=kRowsBlocks). With
// kWritePartials = true, writes the block's partials of every query row; with
// kWritePartials = false (single-block no-split fast path), leaves the merged output, max
// and sum in `RowsMerge::o[0]`, `m[0]` and `l[0]` in shared memory.
template <class F, int NT, bool kWritePartials = true, bool kTree = false>
__device__ __forceinline__ void rows_split(const __nv_bfloat16* q, const typename F::Elem* k_cache,
                                           const typename F::Elem* v_cache, const __nv_bfloat16* bias,
                                           float* partial_out, float* partial_max, float* partial_sum,
                                           unsigned start, int rows, unsigned slots, unsigned window,
                                           unsigned extent, float scale, unsigned live, int block, int split_stride,
                                           char* smem, const uint32_t* tree_depth = nullptr) {
    constexpr bool kFp8 = sizeof(typename F::Elem) == 1;
    constexpr int kStages = RowsStages<F>::kValue;
    auto& sm = *reinterpret_cast<RowsShared<F>*>(smem);
    const int kv_head = blockIdx.x;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int g = lane / 4;
    const int t = lane % 4;
    const int head0 = kv_head * kGroup;
    const int queries = kGroup * rows;

    // Chunk k of this warp starts at slot chunk_first(k); it has chunks below `live`.
    const auto chunk_first = [&](int k) {
        return unsigned(block + k * split_stride) * kRowsSplitSlots + unsigned(warp * kRowsChunk);
    };
    int chunks = 0;
    while (chunk_first(chunks) < live) {
        ++chunks;
    }
    // The host uploads the start before the pass, and no kernel of the pass writes this
    // visit's cache before its attention: the rows append after it. So the first chunk
    // copies before pdl_wait, while the previous kernel still runs. Copying all three E4M3
    // chunks early slowed the projections before the attention by as much as it saved.
    constexpr int kEarly = 1;
#pragma unroll
    for (int k = 0; k < kStages; ++k) {
        if (k == kEarly) {
            pdl_wait();
        }
        if (k < chunks) {
            rows_copy_chunk<F>(sm.k[warp][k], k_cache, kv_head, chunk_first(k), live, lane);
        }
        copy_async_commit();
        if (k < chunks) {
            rows_copy_chunk<F>(sm.v[warp][k], v_cache, kv_head, chunk_first(k), live, lane);
        }
        copy_async_commit();
    }
    if constexpr (kEarly == kStages) {
        pdl_wait();
    }

    // B fragments of the queries, for n-tile j's column g (query row 8 j + g) and k-step
    // ks. E4M3 tiles: lane (g, t) holds dims 32 t .. 32 t + 31 in F16, k-step ks taking dims
    // 32 t + 4 ks .. + 3, so that each lane reads 32 contiguous bytes of a key. BF16 tiles:
    // the standard fragment, dims 16 ks + 2 t, + 1, + 8, + 9.
    uint32_t qf[NT][8][2];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int qi = 8 * j + g;
        const __nv_bfloat16* qp = q + (size_t(qi / kGroup) * kHeads + head0 + qi % kGroup) * kHeadDim;
        if constexpr (kFp8) {
            uint4 raw[4] = {};
            if (qi < queries) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    raw[c] = *reinterpret_cast<const uint4*>(qp + 32 * t + 8 * c);
                }
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t w[4] = {raw[c].x, raw[c].y, raw[c].z, raw[c].w};
                qf[j][2 * c][0] = bf16x2_to_f16x2(w[0]);
                qf[j][2 * c][1] = bf16x2_to_f16x2(w[1]);
                qf[j][2 * c + 1][0] = bf16x2_to_f16x2(w[2]);
                qf[j][2 * c + 1][1] = bf16x2_to_f16x2(w[3]);
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                qf[j][ks][0] = qi < queries ? *reinterpret_cast<const uint32_t*>(qp + 16 * ks + 2 * t) : 0u;
                qf[j][ks][1] = qi < queries ? *reinterpret_cast<const uint32_t*>(qp + 16 * ks + 2 * t + 8) : 0u;
            }
        }
    }

    // Each lane's two columns per n-tile, 8 j + 2 t + e: query row, newest slot, live
    // slots and bias row.
    unsigned newest[NT][2];
    unsigned live_slots[NT][2];
    unsigned bias_row[NT][2];
    bool valid[NT][2];
    const unsigned first_newest = start % slots;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int qi = 8 * j + 2 * t + e;
            const unsigned row = unsigned(qi / kGroup);
            const unsigned row_depth = (kTree && qi < queries) ? tree_depth[row] : row;
            valid[j][e] = qi < queries;
            newest[j][e] =
                first_newest + row_depth < slots ? first_newest + row_depth : first_newest + row_depth - slots;
            live_slots[j][e] = min(start + row_depth + 1, slots);
            bias_row[j][e] = unsigned((qi / kGroup) * kHeads + head0 + qi % kGroup) * extent;
        }
    }

    // O^T fragments: o[j][i] holds dims dim_of(i, g) and dim_of(i, g + 8) of columns 2 t and
    // 2 t + 1 of n-tile j.
    float o[NT][8][4];
    float m[NT][2];
    float l[NT][2];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            m[j][e] = -FLT_MAX;
            l[j][e] = 0.f;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                o[j][i][r] = 0.f;
            }
        }
    }

    for (int k = 0; k < chunks; ++k) {
        const int stage = k % kStages;
        const unsigned first = chunk_first(k);
        // Chunks that every row sees in full, beyond the bias extent, skip the mask and bias.
        const bool plain = window == 0 && first + unsigned(kRowsChunk - 1) + max(extent, unsigned(kRowsRecent)) <= start;
        // Bias of element (key g + 8 (r / 2), column 2 t + r % 2), loaded before the scores.
        unsigned short bias_raw[NT][4];
        unsigned distance[NT][4];
        if (!plain) {
#pragma unroll
            for (int j = 0; j < NT; ++j) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int e = r % 2;
                    const unsigned slot = first + unsigned(g + 8 * (r / 2));
                    distance[j][r] = rows_distance(newest[j][e], slot, slots);
                    bias_raw[j][r] = 0;
                    if (valid[j][e] && distance[j][r] < extent) {
                        bias_raw[j][r] = __bfloat16_as_ushort(bias[bias_row[j][e] + distance[j][r]]);
                    }
                }
            }
        }

        copy_async_wait<2 * kStages - 1>();
        __syncwarp();
        float s[NT][4];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s[j][r] = 0.f;
            }
        }
        if constexpr (F::kFp4) {
            // Rows g and g + 8, dims 32 t .. 32 t + 31: chunk t and scales 2 t, 2 t + 1 (g16) or t (g32).
            // K-step ks takes dims 32 t + 4 ks .. + 3, as in the E4M3 layout: bytes 2 ks and 2 ks + 1.
            const char* tile = reinterpret_cast<const char*>(sm.k[warp][stage]);
            const uint4 ra = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(g, t));
            const uint4 rb = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(g + 8, t));
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(tile) + kRowsFp4Scales;
            __half2 sa[2];
            __half2 sb[2];
            if constexpr (F::kFp4Group == 32) {
                sa[0] = sa[1] = e4m3_half2(sc[g * F::kFp4Scales + t]);
                sb[0] = sb[1] = e4m3_half2(sc[(g + 8) * F::kFp4Scales + t]);
            } else {
                sa[0] = e4m3_half2(sc[g * F::kFp4Scales + 2 * t]);
                sa[1] = e4m3_half2(sc[g * F::kFp4Scales + 2 * t + 1]);
                sb[0] = e4m3_half2(sc[(g + 8) * F::kFp4Scales + 2 * t]);
                sb[1] = e4m3_half2(sc[(g + 8) * F::kFp4Scales + 2 * t + 1]);
            }
            const uint32_t wa[4] = {ra.x, ra.y, ra.z, ra.w};
            const uint32_t wb[4] = {rb.x, rb.y, rb.z, rb.w};
#if SIPHON_SM89
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const E2m1WordF16Sm89 ad(wa[w]);
                const E2m1WordF16Sm89 bd(wb[w]);
                const __half2 sa_w = sa[w / 2];
                const __half2 sb_w = sb[w / 2];
                {
                    const uint32_t a[4] = {hmul2_bits(ad.pair<0>(), sa_w), hmul2_bits(bd.pair<0>(), sb_w),
                                           hmul2_bits(ad.pair<1>(), sa_w), hmul2_bits(bd.pair<1>(), sb_w)};
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        mma_f16(s[j], a, qf[j][2 * w][0], qf[j][2 * w][1]);
                    }
                }
                {
                    const uint32_t a[4] = {hmul2_bits(ad.pair<2>(), sa_w), hmul2_bits(bd.pair<2>(), sb_w),
                                           hmul2_bits(ad.pair<3>(), sa_w), hmul2_bits(bd.pair<3>(), sb_w)};
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        mma_f16(s[j], a, qf[j][2 * w + 1][0], qf[j][2 * w + 1][1]);
                    }
                }
            }
#else
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int ks = 2 * w + half;
                    uint32_t ha[2];
                    uint32_t hb[2];
                    e2m1x4_to_f16x4(wa[w] >> (16 * half), ha);
                    e2m1x4_to_f16x4(wb[w] >> (16 * half), hb);
                    const uint32_t a[4] = {hmul2_bits(ha[0], sa[w / 2]), hmul2_bits(hb[0], sb[w / 2]),
                                           hmul2_bits(ha[1], sa[w / 2]), hmul2_bits(hb[1], sb[w / 2])};
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        mma_f16(s[j], a, qf[j][ks][0], qf[j][ks][1]);
                    }
                }
            }
#endif
        } else if constexpr (kFp8) {
            const char* tile = reinterpret_cast<const char*>(sm.k[warp][stage]);
            const uint4 a0 = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(g, 2 * t));
            const uint4 a1 = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(g, 2 * t + 1));
            const uint4 b0 = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(g + 8, 2 * t));
            const uint4 b1 = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(g + 8, 2 * t + 1));
            const uint32_t lo[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const uint32_t hi[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t a[4] = {e4m3x2_to_f16x2(lo[ks] & 0xffffu), e4m3x2_to_f16x2(hi[ks] & 0xffffu),
                                       e4m3x2_to_f16x2(lo[ks] >> 16), e4m3x2_to_f16x2(hi[ks] >> 16)};
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    mma_f16(s[j], a, qf[j][ks][0], qf[j][ks][1]);
                }
            }
        } else {
            const char* tile = reinterpret_cast<const char*>(sm.k[warp][stage]);
            const int row = lane % 8 + 8 * ((lane / 8) % 2);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a[4];
                ldmatrix_x4(a, tile + rows_offset<F>(row, 2 * ks + lane / 16));
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    mma_bf16(s[j], a, qf[j][ks][0], qf[j][ks][1]);
                }
            }
        }
        __syncwarp();
        if (k + kStages < chunks) {
            rows_copy_chunk<F>(sm.k[warp][stage], k_cache, kv_head, chunk_first(k + kStages), live, lane);
        }
        copy_async_commit();

        // Online softmax per column over the chunk's 16 keys: lanes g = 0 .. 7 hold them.
        float p[NT][4];
        float factor[NT][2];
        bool rescale = false;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float score[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = 2 * h + e;
                    score[h] = s[j][r] * scale;
                    if (!plain) {
                        const unsigned slot = first + unsigned(g + 8 * h);
                        const unsigned dist = distance[j][r];
                        const bool sees = valid[j][e] && slot < live_slots[j][e] && dist >= unsigned(kRowsRecent) &&
                                          (window == 0 || dist < window);
                        if (!sees) {
                            score[h] = -INFINITY;
                        } else if (dist < extent) {
                            score[h] += __uint_as_float(unsigned(bias_raw[j][r]) << 16);
                        }
                    }
                }
                float most = fmaxf(score[0], score[1]);
                most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 4));
                most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 8));
                most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 16));
                const float new_m = fmaxf(m[j][e], most);
                factor[j][e] = exp2_ftz((m[j][e] - new_m) * kLog2e);
                rescale |= factor[j][e] != 1.f;
                p[j][e] = exp2_ftz(fmaf(score[0] - new_m, kLog2e, kPScaleLog2));
                p[j][2 + e] = exp2_ftz(fmaf(score[1] - new_m, kLog2e, kPScaleLog2));
                l[j][e] = fmaf(l[j][e], factor[j][e], p[j][e] + p[j][2 + e]);
                m[j][e] = new_m;
            }
        }
        // Rescaling by exactly 1 changes nothing, so only chunks that raise a max rescale.
        if (__any_sync(0xffffffffu, rescale)) {
#pragma unroll
            for (int j = 0; j < NT; ++j) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        o[j][i][r] *= factor[j][r % 2];
                    }
                }
            }
        }
        // P^T as B fragments: the C fragment's 8x8 blocks of keys g and g + 8, transposed.
        uint32_t pb[NT][2];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            pb[j][0] = movmatrix_trans(pack_f16x2(p[j][0], p[j][1]));
            pb[j][1] = movmatrix_trans(pack_f16x2(p[j][2], p[j][3]));
        }

        copy_async_wait<2 * kStages - 1>();
        __syncwarp();
        if constexpr (F::kFp4) {
            // As the E4M3 layout: m-tile i holds dims 16 g + i and 16 g + 8 + i, here group g of
            // keys 2 t, 2 t + 1, 2 t + 8 and 2 t + 9, 8 bytes in half g % 2 of chunk g / 2.
            const char* tile = reinterpret_cast<const char*>(sm.v[warp][stage]);
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(tile) + kRowsFp4Scales;
            const int keys[4] = {2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9};
#if SIPHON_SM89
            // Decode and transpose adjacent keys directly on the fly (eliminating 32
            // __byte_perm transposes and the 32-register vals[4][8] live array).
            uint2 raw[4];
            uint8_t sc_b[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                raw[k] = *reinterpret_cast<const uint2*>(tile + rows_offset<F>(keys[k], g / 2) + 8 * (g % 2));
                sc_b[k] = sc[keys[k] * F::kFp4Scales + g / (F::kFp4Group / 16)];
            }
            const __half2_raw sc01_r = __nv_cvt_fp8x2_to_halfraw2(
                __nv_fp8x2_storage_t(uint32_t(sc_b[0]) | (uint32_t(sc_b[1]) << 8)), __NV_E4M3);
            const __half2_raw sc23_r = __nv_cvt_fp8x2_to_halfraw2(
                __nv_fp8x2_storage_t(uint32_t(sc_b[2]) | (uint32_t(sc_b[3]) << 8)), __NV_E4M3);
            const __half2 sc01 = *reinterpret_cast<const __half2*>(&sc01_r);
            const __half2 sc23 = *reinterpret_cast<const __half2*>(&sc23_r);
            const E2m1PairWordSm89 p01_lo(raw[0].x, raw[1].x);
            const E2m1PairWordSm89 p01_hi(raw[0].y, raw[1].y);
            const E2m1PairWordSm89 p23_lo(raw[2].x, raw[3].x);
            const E2m1PairWordSm89 p23_hi(raw[2].y, raw[3].y);
            auto emit_v_byte = [&]<int kByte>() {
                uint32_t e01_lo, o01_lo, e01_hi, o01_hi;
                uint32_t e23_lo, o23_lo, e23_hi, o23_hi;
                p01_lo.trans<kByte>(e01_lo, o01_lo);
                p01_hi.trans<kByte>(e01_hi, o01_hi);
                p23_lo.trans<kByte>(e23_lo, o23_lo);
                p23_hi.trans<kByte>(e23_hi, o23_hi);
                const uint32_t a0[4] = {hmul2_bits(e01_lo, sc01), hmul2_bits(e01_hi, sc01),
                                        hmul2_bits(e23_lo, sc23), hmul2_bits(e23_hi, sc23)};
                const uint32_t a1[4] = {hmul2_bits(o01_lo, sc01), hmul2_bits(o01_hi, sc01),
                                        hmul2_bits(o23_lo, sc23), hmul2_bits(o23_hi, sc23)};
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    mma_f16(o[j][2 * kByte], a0, pb[j][0], pb[j][1]);
                    mma_f16(o[j][2 * kByte + 1], a1, pb[j][0], pb[j][1]);
                }
            };
            emit_v_byte.template operator()<0>();
            emit_v_byte.template operator()<1>();
            emit_v_byte.template operator()<2>();
            emit_v_byte.template operator()<3>();
#else
            // vals[k][w]: F16 pairs of dims 16 g + 2 w, + 1 of key k, scaled.
            uint32_t vals[4][8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint2 raw =
                    *reinterpret_cast<const uint2*>(tile + rows_offset<F>(keys[k], g / 2) + 8 * (g % 2));
                const __half2 scale2 = e4m3_half2(sc[keys[k] * F::kFp4Scales + g / (F::kFp4Group / 16)]);
                uint32_t lo[4];
                uint32_t hi[4];
                e2m1x8_to_f16x8(raw.x, lo);
                e2m1x8_to_f16x8(raw.y, hi);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    vals[k][w] = hmul2_bits(lo[w], scale2);
                    vals[k][4 + w] = hmul2_bits(hi[w], scale2);
                }
            }
            // F16 pair of dim 16 g + d of keys k and k + 1, the first key in the low half.
            const auto pair = [&](int k, int dim) {
                return __byte_perm(vals[k][dim / 2], vals[k + 1][dim / 2], dim % 2 ? 0x7632u : 0x5410u);
            };
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t a[4] = {pair(0, i), pair(0, 8 + i), pair(2, i), pair(2, 8 + i)};
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    mma_f16(o[j][i], a, pb[j][0], pb[j][1]);
                }
            }
#endif
        } else if constexpr (kFp8) {
            // A fragments of V^T: m-tile i holds dims 16 g + i and 16 g + 8 + i of row g, from
            // chunk g of keys 2 t, 2 t + 1, 2 t + 8 and 2 t + 9.
            const char* tile = reinterpret_cast<const char*>(sm.v[warp][stage]);
            const uint4 va = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(2 * t, g));
            const uint4 vb = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(2 * t + 1, g));
            const uint4 vc = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(2 * t + 8, g));
            const uint4 vd = *reinterpret_cast<const uint4*>(tile + rows_offset<F>(2 * t + 9, g));
            const uint32_t wa[4] = {va.x, va.y, va.z, va.w};
            const uint32_t wb[4] = {vb.x, vb.y, vb.z, vb.w};
            const uint32_t wc[4] = {vc.x, vc.y, vc.z, vc.w};
            const uint32_t wd[4] = {vd.x, vd.y, vd.z, vd.w};
            // Byte i of two keys' chunks as an E4M3 pair, first key in the low byte.
            uint32_t ab[8];
            uint32_t cd[8];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                ab[2 * w] = __byte_perm(wa[w], wb[w], 0x5140);
                ab[2 * w + 1] = __byte_perm(wa[w], wb[w], 0x7362);
                cd[2 * w] = __byte_perm(wc[w], wd[w], 0x5140);
                cd[2 * w + 1] = __byte_perm(wc[w], wd[w], 0x7362);
            }
            const auto pair = [](const uint32_t(&x)[8], int i) { return (x[i / 2] >> (16 * (i % 2))) & 0xffffu; };
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t a[4] = {e4m3x2_to_f16x2(pair(ab, i)), e4m3x2_to_f16x2(pair(ab, 8 + i)),
                                       e4m3x2_to_f16x2(pair(cd, i)), e4m3x2_to_f16x2(pair(cd, 8 + i))};
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    mma_f16(o[j][i], a, pb[j][0], pb[j][1]);
                }
            }
        } else {
            // A fragments of V^T: m-tile i holds dims 16 i + g and 16 i + 8 + g.
            const char* tile = reinterpret_cast<const char*>(sm.v[warp][stage]);
            const int row = lane % 8 + 8 * (lane / 16);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t a[4];
                ldmatrix_x4_trans(a, tile + rows_offset<F>(row, 2 * i + (lane / 8) % 2));
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    a[r] = bf16x2_to_f16x2(a[r]);
                }
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    mma_f16(o[j][i], a, pb[j][0], pb[j][1]);
                }
            }
        }
        __syncwarp();
        if (k + kStages < chunks) {
            rows_copy_chunk<F>(sm.v[warp][stage], v_cache, kv_head, chunk_first(k + kStages), live, lane);
        }
        copy_async_commit();
    }

    // Each column's sum over lanes g = 0 .. 7.
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            l[j][e] += __shfl_xor_sync(0xffffffffu, l[j][e], 4);
            l[j][e] += __shfl_xor_sync(0xffffffffu, l[j][e], 8);
            l[j][e] += __shfl_xor_sync(0xffffffffu, l[j][e], 16);
        }
    }
    copy_async_wait_all();
    __syncthreads();

    // Merge the warps: each scales its outputs and sum by e^(its max - the block's max);
    // the outputs add as (o0 + o2) + (o1 + o3), the sums in warp order.
    auto& mg = *reinterpret_cast<RowsMerge*>(smem);
    if (g == 0) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int qi = 8 * j + 2 * t + e;
                mg.m[warp][qi] = m[j][e];
                mg.l[warp][qi] = l[j][e];
            }
        }
    }
    __syncthreads();
    float scale_w[NT][2];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int qi = 8 * j + 2 * t + e;
            float most = mg.m[0][qi];
#pragma unroll
            for (int w = 1; w < kRowsWarps; ++w) {
                most = fmaxf(most, mg.m[w][qi]);
            }
            scale_w[j][e] = exp2_ftz((m[j][e] - most) * kLog2e);
        }
    }
    const auto dim_of = [&](int i, int row) { return kFp8 ? 16 * (row % 8) + 8 * (row / 8) + i : 16 * i + row; };
    const auto store = [&](bool add) {
        float(&dst)[kRowsQueries][kRowsMergeStride] = mg.o[warp % 2];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            if constexpr (NT == 1) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int qi = 2 * t + e;
                    if (qi < queries) {
                        const float sw = scale_w[0][e];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
#pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                const int r = 2 * h + e;
                                const int dim = rows_merge_column(dim_of(i, g + 8 * h));
                                const float x = o[0][i][r] * sw;
                                dst[qi][dim] = add ? dst[qi][dim] + x : x;
                            }
                        }
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int qi = 8 * j + 2 * t + r % 2;
                        const int dim = rows_merge_column(dim_of(i, g + 8 * (r / 2)));
                        const float x = o[j][i][r] * scale_w[j][r % 2];
                        dst[qi][dim] = add ? dst[qi][dim] + x : x;
                    }
                }
            }
        }
    };
    if (warp < 2) {
        store(false);
    }
    __syncthreads();
    if (warp >= 2) {
        store(true);
    }
    __syncthreads();
    const int d = threadIdx.x;
    const int column = rows_merge_column(d);
    if constexpr (kWritePartials) {
        for (int qi = 0; qi < queries; ++qi) {
            const size_t query = size_t(qi / kGroup) * kHeads + head0 + qi % kGroup;
            partial_out[(query * kRowsParts + block) * kHeadDim + d] = mg.o[0][qi][column] + mg.o[1][qi][column];
        }
        if (threadIdx.x < queries) {
            const int qi = threadIdx.x;
            float most = mg.m[0][qi];
#pragma unroll
            for (int w = 1; w < kRowsWarps; ++w) {
                most = fmaxf(most, mg.m[w][qi]);
            }
            float total = 0.f;
#pragma unroll
            for (int w = 0; w < kRowsWarps; ++w) {
                total = fmaf(exp2_ftz((mg.m[w][qi] - most) * kLog2e), mg.l[w][qi], total);
            }
            const size_t query = size_t(qi / kGroup) * kHeads + head0 + qi % kGroup;
            partial_max[query * kRowsParts + block] = most;
            partial_sum[query * kRowsParts + block] = total;
        }
    } else {
        for (int qi = 0; qi < queries; ++qi) {
            mg.o[0][qi][column] += mg.o[1][qi][column];
        }
        if (threadIdx.x < queries) {
            const int qi = threadIdx.x;
            float most = mg.m[0][qi];
#pragma unroll
            for (int w = 1; w < kRowsWarps; ++w) {
                most = fmaxf(most, mg.m[w][qi]);
            }
            float total = 0.f;
#pragma unroll
            for (int w = 0; w < kRowsWarps; ++w) {
                total = fmaf(exp2_ftz((mg.m[w][qi] - most) * kLog2e), mg.l[w][qi], total);
            }
            mg.m[0][qi] = most;
            mg.l[0][qi] = total;
        }
    }
}

template <class F, int NT, bool kSingleCombiner = false, bool kTree = false>
__device__ __forceinline__ void attention_rows(const __nv_bfloat16* q, const __nv_bfloat16* k_new,
                                               const __nv_bfloat16* v_new, typename F::Elem* k_cache,
                                               typename F::Elem* v_cache, const __nv_bfloat16* bias,
                                               const __nv_bfloat16* sinks, float* partial_out, float* partial_max,
                                               float* partial_sum, unsigned* counters, __nv_bfloat16* out,
                                               const __nv_bfloat16* gate, const unsigned* start_ptr, int rows,
                                               unsigned slots, unsigned window, unsigned extent, float scale,
                                               int split_blocks, char* smem, const uint32_t* tree_depth = nullptr,
                                               const int* tree_attn_anc = nullptr,
                                               typename F::Elem* k_stage = nullptr,
                                               typename F::Elem* v_stage = nullptr) {
    const int kv_head = blockIdx.x;
    // Place the short recent blocks first (indices 0 .. recent_blocks - 1) and split blocks
    // after them so when the grid exceeds one wave, recent blocks launch and exit within a
    // few microseconds instead of stalling in wave 2 while combiners spin-wait.
    // For batched kernels (`kSingleCombiner = true`), a positive `split_blocks` selects
    // `(kv_head, seq, split)` so all sequences' recent blocks finish first in 1-wave grids;
    // a negative `split_blocks` passes `-split_blocks` with `(kv_head, split, seq)` so
    // multi-wave grids stream each sequence contiguously and combine early.
    const bool split_in_z = kSingleCombiner && split_blocks > 0;
    const int sb = split_blocks > 0 ? split_blocks : -split_blocks;
    const int y = split_in_z ? int(blockIdx.z) : int(blockIdx.y);
    const unsigned blocks = split_in_z ? gridDim.z : gridDim.y;
    const int recent_blocks = int(blocks) - sb;
    const int block = y < recent_blocks ? kRowsBlocks + y : y - recent_blocks;
    const int queries = kGroup * rows;
    if constexpr (!F::kFp4) {
        pdl_trigger();
    }
    const unsigned start = *start_ptr;
    // Live slots of the cache: in tree mode only prefix slots below `start` hold keys
    // (new tree keys are staged separately and never written to the cache during forward).
    const unsigned live = kTree ? min(start, slots) : min(start + unsigned(rows), slots);
    // Split blocks with any key: those whose first split starts below the live slots.
    const int used = min(sb, int((live + kRowsSplitSlots - 1) / kRowsSplitSlots));
    if (block >= kRowsBlocks) {
        pdl_wait();
        rows_recent<F, false, kTree>(q, k_new, v_new, k_cache, v_cache, bias, sinks, partial_out, partial_max,
                                     partial_sum, start, rows, slots, window, extent, scale, block - kRowsBlocks,
                                     nullptr, nullptr, nullptr, tree_depth, tree_attn_anc);
    } else if (block < used) {
        rows_split<F, NT, true, kTree>(q, k_cache, v_cache, bias, partial_out, partial_max, partial_sum, start, rows,
                                       slots, window, extent, scale, live, block, sb, smem, tree_depth);
    } else {
        pdl_wait();
    }
    if constexpr (F::kFp4) {
        pdl_trigger();
    }

    __syncthreads();
    auto& combine = *reinterpret_cast<RowsCombine*>(smem);
    if constexpr (kSingleCombiner) {
        if (threadIdx.x == 0) {
            combine.arrival = atomic_add_acq_rel(&counters[kv_head], 1u);
        }
        __syncthreads();
        if (combine.arrival != blocks - 1) {
            return;
        }
        rows_combine<F, true, kTree>(combine, partial_out, partial_max, partial_sum, out, gate, k_new, v_new, k_cache,
                                     v_cache, start, rows, slots, used, 0, 1, k_stage, v_stage);
        __syncthreads();
        if (threadIdx.x == 0) {
            counters[kv_head] = 0;
        }
        return;
    }

    // Count finished blocks. The last `combiners` to finish share the KV head's combine;
    // all but the very last wait until every block has counted. At most 23 blocks per KV
    // head wait, and every other block leaves once counted, so a block that has not started yet gets
    // an SM; the next kernel, which waits for this one, launches only once every block of
    // this one has started, so it takes none of their SMs first. The barrier
    // orders the block's partial stores before thread 0's release, and its acquire before
    // the other threads' loads after the second barrier. counters[kv_head] counts the
    // arrivals and counters[8 + kv_head] the finished combiners; the last combiner resets
    // both for the next call.
    const int combiners = min(queries, kRowsCombiners);
    if (threadIdx.x == 0) {
        const unsigned arrival = atomic_add_acq_rel(&counters[kv_head], 1u);
        if (arrival >= blocks - unsigned(combiners) && arrival != blocks - 1) {
            while (load_acquire(&counters[kv_head]) != blocks) {
                __nanosleep(64);
            }
        }
        combine.arrival = arrival;
    }
    __syncthreads();
    const int combiner = int(combine.arrival) - int(blocks - unsigned(combiners));
    if (combiner < 0) {
        return;
    }
    rows_combine<F, false, kTree>(combine, partial_out, partial_max, partial_sum, out, gate, k_new, v_new, k_cache,
                                  v_cache, start, rows, slots, used, combiner, combiners, k_stage, v_stage);
    __syncthreads();
    if (threadIdx.x == 0 && atomic_add_acq_rel(&counters[kKvHeads + kv_head], 1u) == unsigned(combiners - 1)) {
        counters[kv_head] = 0;
        counters[kKvHeads + kv_head] = 0;
    }
}

// Fused single-block no-split attention for large batches (when `seqs * kKvHeads` already
// saturates the GPU's SMs): one block per (kv_head, seq) streams all cache slots (stride 1),
// keeps the merged split result in shared memory (`RowsMerge`), runs `rows_recent` in
// registers with direct combine into `out`, and appends `k_new` and `v_new` to the caches.
// Zero partial-buffer traffic, zero atomic counters, zero spin-waiting.
template <class F, int NT>
__device__ __forceinline__ void attention_rows_nosplit(
    const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, typename F::Elem* k_cache,
    typename F::Elem* v_cache, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, __nv_bfloat16* out,
    const __nv_bfloat16* gate, const unsigned* start_ptr, int rows, unsigned slots, unsigned window,
    unsigned extent, float scale, char* smem) {
    const int kv_head = blockIdx.x;
    pdl_trigger();
    const unsigned start = *start_ptr;
    const unsigned live = min(start + unsigned(rows), slots);
    // Any row has a key at distance >= kRowsRecent iff the last row's position >= kRowsRecent.
    const bool has_far = start + unsigned(rows - 1) >= unsigned(kRowsRecent);
    auto& mg = *reinterpret_cast<RowsMerge*>(smem);
    if (has_far) {
        rows_split<F, NT, false>(q, k_cache, v_cache, bias, nullptr, nullptr, nullptr, start, rows, slots, window,
                                 extent, scale, live, 0, 1, smem);
        __syncthreads();
    } else {
        pdl_wait();
    }
    const int recent_blocks = (rows + kRowsWarps - 1) / kRowsWarps;
    for (int rb = 0; rb < recent_blocks; ++rb) {
        rows_recent<F, true>(q, k_new, v_new, k_cache, v_cache, bias, sinks, nullptr, nullptr, nullptr, start, rows,
                             slots, window, extent, scale, rb, has_far ? &mg : nullptr, out, gate);
    }
    // Wait until every warp finishes reading the caches before appending the rows' new keys
    // and values (a sliding ring's new slot may be read by another row of the same call).
    __syncthreads();
    if (k_cache != nullptr) {
        for (int row = 0; row < rows; ++row) {
            rows_append_kv<F, false>(k_new, v_new, k_cache, v_cache, kv_head, start, slots, row);
        }
    }
}

}  // namespace

// The attention of `rows` rows (see above), combined and appended by the last blocks of
// each KV head to finish (rows_combine). q: [rows, 24, 128]; k_new, v_new: the rows' keys and
// values, [rows, 8, 128], not yet in the cache; bias: [rows, 24, extent]; sinks: [rows,
// 24]; partials: [rows * 24, kRowsParts] of 128, 1 and 1 floats; counters: 16 zeros,
// left zero; out and gate (or null): [rows, 24, 128]. Grid (8, kRowsBlocks +
// kRowsRecentBlocks), 128 threads, sizeof(RowsShared<F>) bytes of dynamic shared memory.
// `attention_rows_<format>_<NT>` takes rows with ceil(3 rows / 8) = NT.
#define ATTENTION_ROWS(NT)                                                                                   \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_rows_bf16_##NT(                  \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, __nv_bfloat16* k_cache, \
        __nv_bfloat16* v_cache, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out,       \
        float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,                         \
        const __nv_bfloat16* gate, const unsigned* start, int rows, unsigned slots, unsigned window,            \
        unsigned extent, float scale) {                                                                          \
        extern __shared__ __align__(16) char rows_smem[];                                                        \
        attention_rows<Bf16Format, NT>(q, k_new, v_new, k_cache, v_cache, bias, sinks, partial_out,              \
                                       partial_max, partial_sum, counters, out, gate, start, rows, slots,        \
                                       window, extent, scale, int(gridDim.y) - kRowsRecentBlocks, rows_smem);    \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_rows_fp8_##NT(                   \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, uint8_t* k_cache,      \
        uint8_t* v_cache, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out,             \
        float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,                         \
        const __nv_bfloat16* gate, const unsigned* start, int rows, unsigned slots, unsigned window,            \
        unsigned extent, float scale) {                                                                          \
        extern __shared__ __align__(16) char rows_smem[];                                                        \
        attention_rows<Fp8Format, NT>(q, k_new, v_new, k_cache, v_cache, bias, sinks, partial_out,               \
                                      partial_max, partial_sum, counters, out, gate, start, rows, slots,         \
                                      window, extent, scale, int(gridDim.y) - kRowsRecentBlocks, rows_smem);     \
    }

ATTENTION_ROWS(1)
ATTENTION_ROWS(2)
ATTENTION_ROWS(3)

// The NVFP4 and NVFP4-G32 variants of attention_rows, `attention_rows_fp4[_g32]_<NT>`.
// On sm_89, NT=1 fits 3 CTAs/SM (26-27 KiB smem, <=168 regs); enforce minBlocks=3 so
// ptxas keeps 3-block occupancy instead of drifting to ~172 regs.
#define ATTENTION_ROWS_FP4(NT, MIN_BLKS)                                                                      \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, MIN_BLKS) attention_rows_fp4_##NT(             \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, uint8_t* k_cache,      \
        uint8_t* v_cache, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out,             \
        float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,                         \
        const __nv_bfloat16* gate, const unsigned* start, int rows, unsigned slots, unsigned window,            \
        unsigned extent, float scale) {                                                                          \
        extern __shared__ __align__(16) char rows_smem[];                                                        \
        attention_rows<Fp4Format, NT>(q, k_new, v_new, k_cache, v_cache, bias, sinks, partial_out,               \
                                      partial_max, partial_sum, counters, out, gate, start, rows, slots,         \
                                      window, extent, scale, int(gridDim.y) - kRowsRecentBlocks, rows_smem);     \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, MIN_BLKS) attention_rows_fp4_g32_##NT(         \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, uint8_t* k_cache,      \
        uint8_t* v_cache, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out,             \
        float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,                         \
        const __nv_bfloat16* gate, const unsigned* start, int rows, unsigned slots, unsigned window,            \
        unsigned extent, float scale) {                                                                          \
        extern __shared__ __align__(16) char rows_smem[];                                                        \
        attention_rows<Fp4G32Format, NT>(q, k_new, v_new, k_cache, v_cache, bias, sinks, partial_out,            \
                                         partial_max, partial_sum, counters, out, gate, start, rows, slots,      \
                                         window, extent, scale, int(gridDim.y) - kRowsRecentBlocks, rows_smem);  \
    }

#if SIPHON_SM89
ATTENTION_ROWS_FP4(1, 3)
#else
ATTENTION_ROWS_FP4(1, 2)
#endif
ATTENTION_ROWS_FP4(2, 2)
ATTENTION_ROWS_FP4(3, 2)

// Tree-verify attention (`attention_rows_tree_{bf16,fp8,fp4}_<NT>`): each row attends over
// the committed prefix (`k_cache`, `v_cache`) plus its own tree ancestors (`tree_attn_anc`)
// at true sequence position `*start + tree_depth[row]`, and stages its native-format K/V
// into `k_stage`, `v_stage` (`[8, row_bytes]`) instead of mutating the caches.
#define ATTENTION_ROWS_TREE(NT)                                                                                     \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_rows_tree_bf16_##NT(                    \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, __nv_bfloat16* k_cache,     \
        __nv_bfloat16* v_cache, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out,          \
        float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out, const __nv_bfloat16* gate,  \
        const unsigned* start, int rows, unsigned slots, unsigned window, unsigned extent, float scale,             \
        const uint32_t* tree_depth, const int* tree_attn_anc, __nv_bfloat16* k_stage, __nv_bfloat16* v_stage) {     \
        extern __shared__ __align__(16) char rows_smem[];                                                           \
        attention_rows<Bf16Format, NT, false, true>(q, k_new, v_new, k_cache, v_cache, bias, sinks, partial_out,    \
                                                    partial_max, partial_sum, counters, out, gate, start, rows,     \
                                                    slots, window, extent, scale,                                   \
                                                    int(gridDim.y) - kRowsRecentBlocks, rows_smem,                  \
                                                    tree_depth, tree_attn_anc, k_stage, v_stage);                   \
    }                                                                                                               \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_rows_tree_fp8_##NT(                     \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, uint8_t* k_cache,           \
        uint8_t* v_cache, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out,                \
        float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out, const __nv_bfloat16* gate,  \
        const unsigned* start, int rows, unsigned slots, unsigned window, unsigned extent, float scale,             \
        const uint32_t* tree_depth, const int* tree_attn_anc, uint8_t* k_stage, uint8_t* v_stage) {                 \
        extern __shared__ __align__(16) char rows_smem[];                                                           \
        attention_rows<Fp8Format, NT, false, true>(q, k_new, v_new, k_cache, v_cache, bias, sinks, partial_out,     \
                                                   partial_max, partial_sum, counters, out, gate, start, rows,      \
                                                   slots, window, extent, scale,                                    \
                                                   int(gridDim.y) - kRowsRecentBlocks, rows_smem,                   \
                                                   tree_depth, tree_attn_anc, k_stage, v_stage);                    \
    }                                                                                                               \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_rows_tree_fp4_##NT(                     \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, uint8_t* k_cache,           \
        uint8_t* v_cache, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out,                \
        float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out, const __nv_bfloat16* gate,  \
        const unsigned* start, int rows, unsigned slots, unsigned window, unsigned extent, float scale,             \
        const uint32_t* tree_depth, const int* tree_attn_anc, uint8_t* k_stage, uint8_t* v_stage) {                 \
        extern __shared__ __align__(16) char rows_smem[];                                                           \
        attention_rows<Fp4Format, NT, false, true>(q, k_new, v_new, k_cache, v_cache, bias, sinks, partial_out,     \
                                                   partial_max, partial_sum, counters, out, gate, start, rows,      \
                                                   slots, window, extent, scale,                                    \
                                                   int(gridDim.y) - kRowsRecentBlocks, rows_smem,                   \
                                                   tree_depth, tree_attn_anc, k_stage, v_stage);                    \
    }                                                                                                               \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_rows_tree_fp4_g32_##NT(                 \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, uint8_t* k_cache,           \
        uint8_t* v_cache, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out,                \
        float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out, const __nv_bfloat16* gate,  \
        const unsigned* start, int rows, unsigned slots, unsigned window, unsigned extent, float scale,             \
        const uint32_t* tree_depth, const int* tree_attn_anc, uint8_t* k_stage, uint8_t* v_stage) {                 \
        extern __shared__ __align__(16) char rows_smem[];                                                           \
        attention_rows<Fp4G32Format, NT, false, true>(q, k_new, v_new, k_cache, v_cache, bias, sinks, partial_out,  \
                                                      partial_max, partial_sum, counters, out, gate, start, rows,   \
                                                      slots, window, extent, scale,                                 \
                                                      int(gridDim.y) - kRowsRecentBlocks, rows_smem,                \
                                                      tree_depth, tree_attn_anc, k_stage, v_stage);                 \
    }

ATTENTION_ROWS_TREE(1)
ATTENTION_ROWS_TREE(2)
ATTENTION_ROWS_TREE(3)

// Words per row of a batched step's state table (see `BATCH_STATE_WORDS` in ops/spec.rs):
// the device addresses of the row's key cache, value cache, and key, value,
// post-attention and post-MLP conv states.
constexpr int kBatchStateWords = 6;

// The attention of a batched step: row z of the batch (blockIdx.z), each from its own
// sequence, attends from its query into its own cache at its own position, as
// attention_rows does for one row, and appends its key and value there. states: the
// rows' state tables, [rows, kBatchStateWords] addresses; positions: [rows]. q, k_new,
// v_new, bias, sinks, gate and out are [rows, ...] as in attention_rows; each row takes
// its own 24 query rows of the partials and its own 16 counters ([rows, 16]).
// Each instance launches `split_blocks` split blocks (1..=kRowsBlocks, striding cache splits
// by `split_blocks`) and the first recent block (row 0), using single-block combine
// (`kSingleCombiner = true`) so zero blocks ever spin-wait and any `split_blocks >= 1` is
// valid. With `split_blocks == slots.div_ceil(64).clamp(1, 32)`, results are bit-identical
// to `attention_rows`.
// Grid (8, rows, split_blocks + 1), 128 threads, sizeof(RowsShared<F>) bytes of dynamic
// shared memory.
template <class F>
__device__ __forceinline__ void attention_batch(const __nv_bfloat16* q, const __nv_bfloat16* k_new,
                                                const __nv_bfloat16* v_new, const unsigned long long* states,
                                                const __nv_bfloat16* bias, const __nv_bfloat16* sinks,
                                                float* partial_out, float* partial_max, float* partial_sum,
                                                unsigned* counters, __nv_bfloat16* out, const __nv_bfloat16* gate,
                                                const unsigned* positions, unsigned slots, unsigned window,
                                                unsigned extent, float scale, int split_blocks, char* smem) {
    const size_t z = split_blocks > 0 ? blockIdx.y : blockIdx.z;
    const size_t q_at = z * kHeads * kHeadDim;
    const size_t kv_at = z * kKvRow;
    const size_t query0 = z * kHeads * kRowsParts;
    auto* const k_cache = reinterpret_cast<typename F::Elem*>(states[z * kBatchStateWords]);
    auto* const v_cache = reinterpret_cast<typename F::Elem*>(states[z * kBatchStateWords + 1]);
    attention_rows<F, 1, true>(q + q_at, k_new + kv_at, v_new + kv_at, k_cache, v_cache,
                               bias + z * kHeads * extent, sinks + z * kHeads, partial_out + query0 * kHeadDim,
                               partial_max + query0, partial_sum + query0, counters + z * 2 * kKvHeads, out + q_at,
                               gate != nullptr ? gate + q_at : nullptr, positions + z, 1, slots, window, extent,
                               scale, split_blocks, smem);
}

#if SIPHON_SM89
extern "C" __global__ void __launch_bounds__(kRowsThreads, 3)
#else
extern "C" __global__ void __launch_bounds__(kRowsThreads, 2)
#endif
attention_batch_bf16(const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
                     const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,
                     float* partial_out, float* partial_max, float* partial_sum, unsigned* counters,
                     __nv_bfloat16* out, const __nv_bfloat16* gate, const unsigned* positions, unsigned slots,
                     unsigned window, unsigned extent, float scale, int split_blocks) {
    extern __shared__ __align__(16) char rows_smem[];
    attention_batch<Bf16Format>(q, k_new, v_new, states, bias, sinks, partial_out, partial_max, partial_sum,
                                counters, out, gate, positions, slots, window, extent, scale, split_blocks,
                                rows_smem);
}

#if SIPHON_SM89
extern "C" __global__ void __launch_bounds__(kRowsThreads, 3)
#else
extern "C" __global__ void __launch_bounds__(kRowsThreads, 2)
#endif
attention_batch_fp8(const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
                    const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,
                    float* partial_out, float* partial_max, float* partial_sum, unsigned* counters,
                    __nv_bfloat16* out, const __nv_bfloat16* gate, const unsigned* positions, unsigned slots,
                    unsigned window, unsigned extent, float scale, int split_blocks) {
    extern __shared__ __align__(16) char rows_smem[];
    attention_batch<Fp8Format>(q, k_new, v_new, states, bias, sinks, partial_out, partial_max, partial_sum,
                               counters, out, gate, positions, slots, window, extent, scale, split_blocks,
                               rows_smem);
}

#if SIPHON_SM89
extern "C" __global__ void __launch_bounds__(kRowsThreads, 3)
#else
extern "C" __global__ void __launch_bounds__(kRowsThreads, 2)
#endif
attention_batch_fp4(const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
                    const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,
                    float* partial_out, float* partial_max, float* partial_sum, unsigned* counters,
                    __nv_bfloat16* out, const __nv_bfloat16* gate, const unsigned* positions, unsigned slots,
                    unsigned window, unsigned extent, float scale, int split_blocks) {
    extern __shared__ __align__(16) char rows_smem[];
    attention_batch<Fp4Format>(q, k_new, v_new, states, bias, sinks, partial_out, partial_max, partial_sum,
                               counters, out, gate, positions, slots, window, extent, scale, split_blocks,
                               rows_smem);
}

#if SIPHON_SM89
extern "C" __global__ void __launch_bounds__(kRowsThreads, 3)
#else
extern "C" __global__ void __launch_bounds__(kRowsThreads, 2)
#endif
attention_batch_fp4_g32(const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
                        const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,
                        float* partial_out, float* partial_max, float* partial_sum, unsigned* counters,
                        __nv_bfloat16* out, const __nv_bfloat16* gate, const unsigned* positions, unsigned slots,
                        unsigned window, unsigned extent, float scale, int split_blocks) {
    extern __shared__ __align__(16) char rows_smem[];
    attention_batch<Fp4G32Format>(q, k_new, v_new, states, bias, sinks, partial_out, partial_max, partial_sum,
                                  counters, out, gate, positions, slots, window, extent, scale, split_blocks,
                                  rows_smem);
}

// Batched multi-row verify attention: sequence z (blockIdx.z) verifies `rows` (1..=8)
// consecutive tokens starting at `positions[z]` in its own cache (`states[z * 6 + {0,1}]`).
// Uses single-block combine (kSingleCombiner = true) so zero blocks ever spin-wait and
// `split_blocks` may be below `3 * rows` (e.g. 16 for 1,024-slot sliding rings).
// Grid (8, seqs, split_blocks + ceil(rows / 4)), 128 threads, sizeof(RowsShared<F>) smem.
template <class F, int NT>
__device__ __forceinline__ void attention_batch_verify(
    const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
    const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks, float* partial_out,
    float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out, const __nv_bfloat16* gate,
    const unsigned* positions, int rows, unsigned slots, unsigned window, unsigned extent, float scale,
    int split_blocks, char* smem) {
    const size_t z = split_blocks > 0 ? blockIdx.y : blockIdx.z;
    const size_t row0 = z * size_t(rows);
    const size_t q_at = row0 * kHeads * kHeadDim;
    const size_t kv_at = row0 * kKvRow;
    const size_t query0 = row0 * kHeads * kRowsParts;
    auto* const k_cache = reinterpret_cast<typename F::Elem*>(states[z * kBatchStateWords]);
    auto* const v_cache = reinterpret_cast<typename F::Elem*>(states[z * kBatchStateWords + 1]);
    attention_rows<F, NT, true>(q + q_at, k_new + kv_at, v_new + kv_at, k_cache, v_cache,
                                bias + row0 * kHeads * extent, sinks + row0 * kHeads,
                                partial_out + query0 * kHeadDim, partial_max + query0, partial_sum + query0,
                                counters + z * 2 * kKvHeads, out + q_at,
                                gate != nullptr ? gate + q_at : nullptr, positions + z, rows, slots, window,
                                extent, scale, split_blocks, smem);
}

#define ATTENTION_BATCH_VERIFY(NT)                                                                             \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_batch_verify_bf16_##NT(            \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,                        \
        const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,               \
        float* partial_out, float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,    \
        const __nv_bfloat16* gate, const unsigned* positions, int rows, unsigned slots, unsigned window,       \
        unsigned extent, float scale, int split_blocks) {                                                      \
        extern __shared__ __align__(16) char rows_smem[];                                                      \
        attention_batch_verify<Bf16Format, NT>(q, k_new, v_new, states, bias, sinks, partial_out, partial_max, \
                                               partial_sum, counters, out, gate, positions, rows, slots,       \
                                               window, extent, scale, split_blocks, rows_smem);                \
    }                                                                                                          \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_batch_verify_fp8_##NT(             \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,                        \
        const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,               \
        float* partial_out, float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,    \
        const __nv_bfloat16* gate, const unsigned* positions, int rows, unsigned slots, unsigned window,       \
        unsigned extent, float scale, int split_blocks) {                                                      \
        extern __shared__ __align__(16) char rows_smem[];                                                      \
        attention_batch_verify<Fp8Format, NT>(q, k_new, v_new, states, bias, sinks, partial_out, partial_max,  \
                                              partial_sum, counters, out, gate, positions, rows, slots,        \
                                              window, extent, scale, split_blocks, rows_smem);                 \
    }                                                                                                          \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_batch_verify_fp4_##NT(             \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,                        \
        const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,               \
        float* partial_out, float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,    \
        const __nv_bfloat16* gate, const unsigned* positions, int rows, unsigned slots, unsigned window,       \
        unsigned extent, float scale, int split_blocks) {                                                      \
        extern __shared__ __align__(16) char rows_smem[];                                                      \
        attention_batch_verify<Fp4Format, NT>(q, k_new, v_new, states, bias, sinks, partial_out, partial_max,  \
                                              partial_sum, counters, out, gate, positions, rows, slots,        \
                                              window, extent, scale, split_blocks, rows_smem);                 \
    }                                                                                                          \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, 2) attention_batch_verify_fp4_g32_##NT(         \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,                        \
        const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,               \
        float* partial_out, float* partial_max, float* partial_sum, unsigned* counters, __nv_bfloat16* out,    \
        const __nv_bfloat16* gate, const unsigned* positions, int rows, unsigned slots, unsigned window,       \
        unsigned extent, float scale, int split_blocks) {                                                      \
        extern __shared__ __align__(16) char rows_smem[];                                                      \
        attention_batch_verify<Fp4G32Format, NT>(q, k_new, v_new, states, bias, sinks, partial_out,            \
                                                 partial_max, partial_sum, counters, out, gate, positions,     \
                                                 rows, slots, window, extent, scale, split_blocks, rows_smem); \
    }

ATTENTION_BATCH_VERIFY(1)
ATTENTION_BATCH_VERIFY(2)
ATTENTION_BATCH_VERIFY(3)

// Fused single-block no-split batched attention (both decode `rows == 1` and verify
// `rows == 1..=8`): one CTA per `(kv_head, seq)` reads all cache slots + recent keys,
// combines in shared memory/registers, writes `out` (with optional `gate`), and appends
// `k_new, v_new`. Zero partial-buffer traffic and zero atomic counters.
// Grid (8, 1, seqs), 128 threads, sizeof(RowsShared<F>) smem.
template <class F, int NT>
__device__ __forceinline__ void attention_batch_nosplit(
    const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
    const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,
    __nv_bfloat16* out, const __nv_bfloat16* gate, const unsigned* positions, int rows, unsigned slots,
    unsigned window, unsigned extent, float scale, char* smem) {
    const size_t z = blockIdx.z;
    const size_t row0 = z * size_t(rows);
    const size_t q_at = row0 * kHeads * kHeadDim;
    const size_t kv_at = row0 * kKvRow;
    auto* const k_cache = reinterpret_cast<typename F::Elem*>(states[z * kBatchStateWords]);
    auto* const v_cache = reinterpret_cast<typename F::Elem*>(states[z * kBatchStateWords + 1]);
    attention_rows_nosplit<F, NT>(q + q_at, k_new + kv_at, v_new + kv_at, k_cache, v_cache,
                                  bias + row0 * kHeads * extent, sinks + row0 * kHeads, out + q_at,
                                  gate != nullptr ? gate + q_at : nullptr, positions + z, rows, slots, window,
                                  extent, scale, smem);
}

#define ATTENTION_BATCH_NOSPLIT(NT, MIN_BLKS)                                                                    \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, MIN_BLKS) attention_batch_nosplit_bf16_##NT(     \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,                         \
        const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,                \
        __nv_bfloat16* out, const __nv_bfloat16* gate, const unsigned* positions, int rows, unsigned slots,     \
        unsigned window, unsigned extent, float scale) {                                                        \
        extern __shared__ __align__(16) char rows_smem[];                                                       \
        attention_batch_nosplit<Bf16Format, NT>(q, k_new, v_new, states, bias, sinks, out, gate, positions,     \
                                                rows, slots, window, extent, scale, rows_smem);                 \
    }                                                                                                           \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, MIN_BLKS) attention_batch_nosplit_fp8_##NT(      \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,                         \
        const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,                \
        __nv_bfloat16* out, const __nv_bfloat16* gate, const unsigned* positions, int rows, unsigned slots,     \
        unsigned window, unsigned extent, float scale) {                                                        \
        extern __shared__ __align__(16) char rows_smem[];                                                       \
        attention_batch_nosplit<Fp8Format, NT>(q, k_new, v_new, states, bias, sinks, out, gate, positions,      \
                                               rows, slots, window, extent, scale, rows_smem);                  \
    }                                                                                                           \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, MIN_BLKS) attention_batch_nosplit_fp4_##NT(      \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,                         \
        const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,                \
        __nv_bfloat16* out, const __nv_bfloat16* gate, const unsigned* positions, int rows, unsigned slots,     \
        unsigned window, unsigned extent, float scale) {                                                        \
        extern __shared__ __align__(16) char rows_smem[];                                                       \
        attention_batch_nosplit<Fp4Format, NT>(q, k_new, v_new, states, bias, sinks, out, gate, positions,      \
                                               rows, slots, window, extent, scale, rows_smem);                  \
    }                                                                                                           \
    extern "C" __global__ void __launch_bounds__(kRowsThreads, MIN_BLKS) attention_batch_nosplit_fp4_g32_##NT(  \
        const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,                         \
        const unsigned long long* states, const __nv_bfloat16* bias, const __nv_bfloat16* sinks,                \
        __nv_bfloat16* out, const __nv_bfloat16* gate, const unsigned* positions, int rows, unsigned slots,     \
        unsigned window, unsigned extent, float scale) {                                                        \
        extern __shared__ __align__(16) char rows_smem[];                                                       \
        attention_batch_nosplit<Fp4G32Format, NT>(q, k_new, v_new, states, bias, sinks, out, gate, positions,   \
                                                  rows, slots, window, extent, scale, rows_smem);               \
    }

#if SIPHON_SM89
ATTENTION_BATCH_NOSPLIT(1, 3)
#else
ATTENTION_BATCH_NOSPLIT(1, 2)
#endif
ATTENTION_BATCH_NOSPLIT(2, 2)
ATTENTION_BATCH_NOSPLIT(3, 2)

// The launcher passes these as the dynamic shared memory of the four kernels.
static_assert(sizeof(RowsShared<Bf16Format>) == 32768);
#if SIPHON_SM89
static_assert(sizeof(RowsShared<Fp8Format>) == 32768);
#else
static_assert(sizeof(RowsShared<Fp8Format>) == 49152);
#endif
static_assert(sizeof(RowsShared<Fp4Format>) == 27648);
static_assert(sizeof(RowsShared<Fp4G32Format>) == 26112);
static_assert(sizeof(RowsMerge) <= sizeof(RowsShared<Fp4G32Format>));
static_assert(sizeof(RowsCombine) <= sizeof(RowsShared<Fp4G32Format>));
