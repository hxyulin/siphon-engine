#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct EmbedParams {
    uint rows;
    uint vocab_size;
    uint hidden_size;
    uint _pad;
};

struct RmsNormParams {
    uint rows;
    uint cols;
    float eps;
    uint one_plus_weight;
};

struct LinearParams {
    uint rows;
    uint in_features;
    uint out_features;
    uint has_bias;
};

struct Q4LinearParams {
    uint rows;
    uint in_features;
    uint out_features;
    uint blocks_per_row;
};

struct GateUpParams {
    uint rows;
    uint in_features;
    uint intermediate_size;
    uint _pad;
};

struct ElementwiseParams {
    uint n;
    uint _p0;
    uint _p1;
    uint _p2;
};

struct RopeParams {
    uint batch;
    uint seq_len;
    uint num_heads;
    uint head_dim;
    uint rot_dim;
    float rope_theta;
    uint _p0;
    uint _p1;
};

struct SdpaParams {
    uint batch;
    uint seq_len;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint causal;
    uint sliding_window;
    uint _pad;
};

struct MoeRouteParams {
    uint rows;
    uint hidden_size;
    uint num_experts;
    uint top_k;
    uint norm_topk_prob;
    uint _p0;
    uint _p1;
    uint _p2;
};

struct MoeFfnParams {
    uint rows;
    uint num_experts;
    uint top_k;
    uint hidden_size;
    uint intermediate_size;
    uint _p0;
    uint _p1;
    uint _p2;
};

struct LmHeadParams {
    uint rows;
    uint hidden_size;
    uint vocab_size;
    uint _pad;
};

struct SampleParams {
    uint rows;
    uint vocab_size;
    uint _p0;
    uint _p1;
};

// 32-element 4-bit block-quantized weight block (18 bytes = 4.5 bits/elem, matching DType::Int4).
struct Q4Block {
    half scale;
    uchar qs[16];
};

static inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

static inline float gelu_tanh_f32(float x) {
    const float kSqrt2OverPi = 0.7978845608f;
    return 0.5f * x * (1.0f + tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

// -----------------------------------------------------------------------------
// 1. Token Embedding Lookup
// -----------------------------------------------------------------------------
kernel void siphon_embed_f32(
    device const uint *tokens [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant EmbedParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (r >= p.rows || c >= p.hidden_size) {
        return;
    }
    uint tok = tokens[r];
    out[r * p.hidden_size + c] = (tok < p.vocab_size) ? weight[tok * p.hidden_size + c] : 0.0f;
}

// -----------------------------------------------------------------------------
// 2. RMSNorm (supports one_plus_weight)
// -----------------------------------------------------------------------------
kernel void siphon_rmsnorm_f32(
    device const float *x [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant RmsNormParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) {
        return;
    }
    device const float *x_row = x + row * p.cols;
    device float *o_row = out + row * p.cols;

    threadgroup float sg_sums[8];
    float sum_sq = 0.0f;
    if ((p.cols & 3u) == 0u && p.cols <= 6144u) {
        uint vec_n = p.cols >> 2;
        device const float4 *x4 = (device const float4 *)x_row;
        float4 x_reg[6];
        float4 acc = float4(0.0f);
        uint count = 0u;
        for (uint i = tid; i < vec_n; i += 256u) {
            float4 v = x4[i];
            x_reg[count++] = v;
            acc = fma(v, v, acc);
        }
        sum_sq = (acc.x + acc.y) + (acc.z + acc.w);

        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) {
            sg_sums[sg] = sum_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float total_sq = (lane < 8u) ? sg_sums[lane] : 0.0f;
            total_sq = simd_sum(total_sq);
            if (lane == 0u) {
                sg_sums[0] = rsqrt(total_sq / float(p.cols) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = sg_sums[0];

        device const float4 *w4 = (device const float4 *)weight;
        device float4 *o4 = (device float4 *)o_row;
        float4 bias = (p.one_plus_weight != 0u) ? float4(1.0f) : float4(0.0f);
        uint j = 0u;
        for (uint i = tid; i < vec_n; i += 256u) {
            o4[i] = x_reg[j++] * inv_rms * (bias + w4[i]);
        }
        return;
    }
    if ((p.cols & 3u) == 0u) {
        uint vec_n = p.cols >> 2;
        device const float4 *x4 = (device const float4 *)x_row;
        float4 acc = float4(0.0f);
        for (uint i = tid; i < vec_n; i += 256u) {
            float4 v = x4[i];
            acc += v * v;
        }
        sum_sq = (acc.x + acc.y) + (acc.z + acc.w);
    } else {
        for (uint c = tid; c < p.cols; c += 256u) {
            float v = x_row[c];
            sum_sq += v * v;
        }
    }

    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) {
        sg_sums[sg] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    if (sg == 0u) {
        total_sq = (lane < 8u) ? sg_sums[lane] : 0.0f;
        total_sq = simd_sum(total_sq);
        if (lane == 0u) {
            sg_sums[0] = rsqrt(total_sq / float(p.cols) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    if ((p.cols & 3u) == 0u) {
        uint vec_n = p.cols >> 2;
        device const float4 *x4 = (device const float4 *)x_row;
        device const float4 *w4 = (device const float4 *)weight;
        device float4 *o4 = (device float4 *)o_row;
        float4 bias = (p.one_plus_weight != 0u) ? float4(1.0f) : float4(0.0f);
        for (uint i = tid; i < vec_n; i += 256u) {
            o4[i] = x4[i] * inv_rms * (bias + w4[i]);
        }
    } else {
        float bias = (p.one_plus_weight != 0u) ? 1.0f : 0.0f;
        for (uint c = tid; c < p.cols; c += 256u) {
            o_row[c] = x_row[c] * inv_rms * (bias + weight[c]);
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Fused Add + RMSNorm
// -----------------------------------------------------------------------------
kernel void siphon_fused_add_rmsnorm_f32(
    device const float *lhs [[buffer(0)]],
    device const float *rhs [[buffer(1)]],
    device const float *weight [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant RmsNormParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) {
        return;
    }
    device const float *a_row = lhs + row * p.cols;
    device const float *b_row = rhs + row * p.cols;
    device float *o_row = out + row * p.cols;

    float sum_sq = 0.0f;
    if ((p.cols & 3u) == 0u) {
        uint vec_n = p.cols >> 2;
        device const float4 *a4 = (device const float4 *)a_row;
        device const float4 *b4 = (device const float4 *)b_row;
        float4 acc = float4(0.0f);
        for (uint i = tid; i < vec_n; i += 256u) {
            float4 s = a4[i] + b4[i];
            acc += s * s;
        }
        sum_sq = (acc.x + acc.y) + (acc.z + acc.w);
    } else {
        for (uint c = tid; c < p.cols; c += 256u) {
            float s = a_row[c] + b_row[c];
            sum_sq += s * s;
        }
    }

    sum_sq = simd_sum(sum_sq);
    threadgroup float sg_sums[8];
    if (lane == 0u) {
        sg_sums[sg] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float total_sq = (lane < 8u) ? sg_sums[lane] : 0.0f;
        total_sq = simd_sum(total_sq);
        if (lane == 0u) {
            sg_sums[0] = rsqrt(total_sq / float(p.cols) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    if ((p.cols & 3u) == 0u) {
        uint vec_n = p.cols >> 2;
        device const float4 *a4 = (device const float4 *)a_row;
        device const float4 *b4 = (device const float4 *)b_row;
        device const float4 *w4 = (device const float4 *)weight;
        device float4 *o4 = (device float4 *)o_row;
        float4 bias = (p.one_plus_weight != 0u) ? float4(1.0f) : float4(0.0f);
        for (uint i = tid; i < vec_n; i += 256u) {
            o4[i] = (a4[i] + b4[i]) * inv_rms * (bias + w4[i]);
        }
    } else {
        float bias = (p.one_plus_weight != 0u) ? 1.0f : 0.0f;
        for (uint c = tid; c < p.cols; c += 256u) {
            o_row[c] = (a_row[c] + b_row[c]) * inv_rms * (bias + weight[c]);
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Simdgroup-Cooperative FP32 Linear (2 output rows/simdgroup, float4 loads)
//    Grid: (ceil(out_features / 16), rows, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_linear_f32(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant LinearParams &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint r = tgid.y;
    if (r >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o0 = (tgid.x * 8u + sg) * 2u;
    uint o1 = o0 + 1u;
    if (o0 >= p.out_features) {
        return;
    }
    bool has_o1 = (o1 < p.out_features);

    device const float *x_row = x + r * p.in_features;
    device const float *w0 = w + o0 * p.in_features;
    device const float *w1 = has_o1 ? (w + o1 * p.in_features) : w0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    if ((p.in_features & 3u) == 0u) {
        uint vec_n = p.in_features >> 2;
        device const float4 *x4 = (device const float4 *)x_row;
        device const float4 *w0_4 = (device const float4 *)w0;
        device const float4 *w1_4 = (device const float4 *)w1;

        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        uint i = lane;
        for (; i + 32u < vec_n; i += 64u) {
            float4 xv_a = x4[i];
            float4 xv_b = x4[i + 32u];
            acc0 = fma(xv_a, w0_4[i], acc0);
            acc0 = fma(xv_b, w0_4[i + 32u], acc0);
            if (has_o1) {
                acc1 = fma(xv_a, w1_4[i], acc1);
                acc1 = fma(xv_b, w1_4[i + 32u], acc1);
            }
        }
        for (; i < vec_n; i += 32u) {
            float4 xv = x4[i];
            acc0 = fma(xv, w0_4[i], acc0);
            if (has_o1) {
                acc1 = fma(xv, w1_4[i], acc1);
            }
        }
        sum0 = (acc0.x + acc0.y) + (acc0.z + acc0.w);
        sum1 = (acc1.x + acc1.y) + (acc1.z + acc1.w);
    } else {
        for (uint k = lane; k < p.in_features; k += 32u) {
            float xv = x_row[k];
            sum0 = fma(xv, w0[k], sum0);
            if (has_o1) {
                sum1 = fma(xv, w1[k], sum1);
            }
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    if (lane == 0u) {
        out[r * p.out_features + o0] = sum0 + ((p.has_bias != 0u) ? bias[o0] : 0.0f);
        if (has_o1) {
            out[r * p.out_features + o1] = sum1 + ((p.has_bias != 0u) ? bias[o1] : 0.0f);
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Simdgroup-Cooperative 4-bit Block-Quantized GEMV (Q4, 4.5 bits/elem)
//    Grid: (ceil(out_features / 16), rows, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_linear_q4_f32(
    device const float *x [[buffer(0)]],
    device const Q4Block *w_q4 [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Q4LinearParams &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint r = tgid.y;
    if (r >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o0 = (tgid.x * 8u + sg) * 2u;
    uint o1 = o0 + 1u;
    if (o0 >= p.out_features) {
        return;
    }
    bool has_o1 = (o1 < p.out_features);

    device const float4 *x4 = (device const float4 *)(x + r * p.in_features);
    device const Q4Block *row0 = w_q4 + o0 * p.blocks_per_row;
    device const Q4Block *row1 = has_o1 ? (w_q4 + o1 * p.blocks_per_row) : row0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (uint b = lane; b < p.blocks_per_row; b += 32u) {
        uint xbase = b * 8u;
        float4 xl0 = x4[xbase + 0u];
        float4 xl1 = x4[xbase + 1u];
        float4 xl2 = x4[xbase + 2u];
        float4 xl3 = x4[xbase + 3u];
        float4 xh0 = x4[xbase + 4u];
        float4 xh1 = x4[xbase + 5u];
        float4 xh2 = x4[xbase + 6u];
        float4 xh3 = x4[xbase + 7u];

        Q4Block blk0 = row0[b];
        float s0 = float(blk0.scale);
        float4 a0 = float4(0.0f);
        a0 = fma(xl0, float4(int(blk0.qs[0] & 0x0Fu) - 8, int(blk0.qs[1] & 0x0Fu) - 8, int(blk0.qs[2] & 0x0Fu) - 8, int(blk0.qs[3] & 0x0Fu) - 8), a0);
        a0 = fma(xl1, float4(int(blk0.qs[4] & 0x0Fu) - 8, int(blk0.qs[5] & 0x0Fu) - 8, int(blk0.qs[6] & 0x0Fu) - 8, int(blk0.qs[7] & 0x0Fu) - 8), a0);
        a0 = fma(xl2, float4(int(blk0.qs[8] & 0x0Fu) - 8, int(blk0.qs[9] & 0x0Fu) - 8, int(blk0.qs[10] & 0x0Fu) - 8, int(blk0.qs[11] & 0x0Fu) - 8), a0);
        a0 = fma(xl3, float4(int(blk0.qs[12] & 0x0Fu) - 8, int(blk0.qs[13] & 0x0Fu) - 8, int(blk0.qs[14] & 0x0Fu) - 8, int(blk0.qs[15] & 0x0Fu) - 8), a0);
        a0 = fma(xh0, float4(int(blk0.qs[0] >> 4) - 8, int(blk0.qs[1] >> 4) - 8, int(blk0.qs[2] >> 4) - 8, int(blk0.qs[3] >> 4) - 8), a0);
        a0 = fma(xh1, float4(int(blk0.qs[4] >> 4) - 8, int(blk0.qs[5] >> 4) - 8, int(blk0.qs[6] >> 4) - 8, int(blk0.qs[7] >> 4) - 8), a0);
        a0 = fma(xh2, float4(int(blk0.qs[8] >> 4) - 8, int(blk0.qs[9] >> 4) - 8, int(blk0.qs[10] >> 4) - 8, int(blk0.qs[11] >> 4) - 8), a0);
        a0 = fma(xh3, float4(int(blk0.qs[12] >> 4) - 8, int(blk0.qs[13] >> 4) - 8, int(blk0.qs[14] >> 4) - 8, int(blk0.qs[15] >> 4) - 8), a0);
        sum0 = fma((a0.x + a0.y) + (a0.z + a0.w), s0, sum0);

        if (has_o1) {
            Q4Block blk1 = row1[b];
            float s1 = float(blk1.scale);
            float4 a1 = float4(0.0f);
            a1 = fma(xl0, float4(int(blk1.qs[0] & 0x0Fu) - 8, int(blk1.qs[1] & 0x0Fu) - 8, int(blk1.qs[2] & 0x0Fu) - 8, int(blk1.qs[3] & 0x0Fu) - 8), a1);
            a1 = fma(xl1, float4(int(blk1.qs[4] & 0x0Fu) - 8, int(blk1.qs[5] & 0x0Fu) - 8, int(blk1.qs[6] & 0x0Fu) - 8, int(blk1.qs[7] & 0x0Fu) - 8), a1);
            a1 = fma(xl2, float4(int(blk1.qs[8] & 0x0Fu) - 8, int(blk1.qs[9] & 0x0Fu) - 8, int(blk1.qs[10] & 0x0Fu) - 8, int(blk1.qs[11] & 0x0Fu) - 8), a1);
            a1 = fma(xl3, float4(int(blk1.qs[12] & 0x0Fu) - 8, int(blk1.qs[13] & 0x0Fu) - 8, int(blk1.qs[14] & 0x0Fu) - 8, int(blk1.qs[15] & 0x0Fu) - 8), a1);
            a1 = fma(xh0, float4(int(blk1.qs[0] >> 4) - 8, int(blk1.qs[1] >> 4) - 8, int(blk1.qs[2] >> 4) - 8, int(blk1.qs[3] >> 4) - 8), a1);
            a1 = fma(xh1, float4(int(blk1.qs[4] >> 4) - 8, int(blk1.qs[5] >> 4) - 8, int(blk1.qs[6] >> 4) - 8, int(blk1.qs[7] >> 4) - 8), a1);
            a1 = fma(xh2, float4(int(blk1.qs[8] >> 4) - 8, int(blk1.qs[9] >> 4) - 8, int(blk1.qs[10] >> 4) - 8, int(blk1.qs[11] >> 4) - 8), a1);
            a1 = fma(xh3, float4(int(blk1.qs[12] >> 4) - 8, int(blk1.qs[13] >> 4) - 8, int(blk1.qs[14] >> 4) - 8, int(blk1.qs[15] >> 4) - 8), a1);
            sum1 = fma((a1.x + a1.y) + (a1.z + a1.w), s1, sum1);
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    if (lane == 0u) {
        out[r * p.out_features + o0] = sum0;
        if (has_o1) {
            out[r * p.out_features + o1] = sum1;
        }
    }
}

// -----------------------------------------------------------------------------
// 6. Fused Linear + Residual Add
//    Grid: (ceil(out_features / 16), rows, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_fused_linear_add_f32(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *residual [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant LinearParams &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint r = tgid.y;
    if (r >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o0 = (tgid.x * 8u + sg) * 2u;
    uint o1 = o0 + 1u;
    if (o0 >= p.out_features) {
        return;
    }
    bool has_o1 = (o1 < p.out_features);

    device const float *x_row = x + r * p.in_features;
    device const float *w0 = w + o0 * p.in_features;
    device const float *w1 = has_o1 ? (w + o1 * p.in_features) : w0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    if ((p.in_features & 3u) == 0u) {
        uint vec_n = p.in_features >> 2;
        device const float4 *x4 = (device const float4 *)x_row;
        device const float4 *w0_4 = (device const float4 *)w0;
        device const float4 *w1_4 = (device const float4 *)w1;

        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        uint i = lane;
        for (; i + 32u < vec_n; i += 64u) {
            float4 xv_a = x4[i];
            float4 xv_b = x4[i + 32u];
            acc0 = fma(xv_a, w0_4[i], acc0);
            acc0 = fma(xv_b, w0_4[i + 32u], acc0);
            if (has_o1) {
                acc1 = fma(xv_a, w1_4[i], acc1);
                acc1 = fma(xv_b, w1_4[i + 32u], acc1);
            }
        }
        for (; i < vec_n; i += 32u) {
            float4 xv = x4[i];
            acc0 = fma(xv, w0_4[i], acc0);
            if (has_o1) {
                acc1 = fma(xv, w1_4[i], acc1);
            }
        }
        sum0 = (acc0.x + acc0.y) + (acc0.z + acc0.w);
        sum1 = (acc1.x + acc1.y) + (acc1.z + acc1.w);
    } else {
        for (uint k = lane; k < p.in_features; k += 32u) {
            float xv = x_row[k];
            sum0 = fma(xv, w0[k], sum0);
            if (has_o1) {
                sum1 = fma(xv, w1[k], sum1);
            }
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    if (lane == 0u) {
        uint base = r * p.out_features;
        out[base + o0] = sum0 + residual[base + o0];
        if (has_o1) {
            out[base + o1] = sum1 + residual[base + o1];
        }
    }
}

// -----------------------------------------------------------------------------
// 7. Fused Gate + Up + SiLU*Mul (single pass over x per output neuron)
//    Grid: (ceil(intermediate_size / 8), rows, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_fused_gate_up_silu_f32(
    device const float *x [[buffer(0)]],
    device const float *gate_w [[buffer(1)]],
    device const float *up_w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant GateUpParams &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint r = tgid.y;
    if (r >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o = tgid.x * 8u + sg;
    if (o >= p.intermediate_size) {
        return;
    }

    device const float *x_row = x + r * p.in_features;
    device const float *gw = gate_w + o * p.in_features;
    device const float *uw = up_w + o * p.in_features;

    float g_sum = 0.0f;
    float u_sum = 0.0f;

    if ((p.in_features & 3u) == 0u) {
        uint vec_n = p.in_features >> 2;
        device const float4 *x4 = (device const float4 *)x_row;
        device const float4 *g4 = (device const float4 *)gw;
        device const float4 *u4 = (device const float4 *)uw;
        float4 g_acc = float4(0.0f);
        float4 u_acc = float4(0.0f);
        uint i = lane;
        for (; i + 32u < vec_n; i += 64u) {
            float4 xv_a = x4[i];
            float4 xv_b = x4[i + 32u];
            g_acc = fma(xv_a, g4[i], g_acc);
            g_acc = fma(xv_b, g4[i + 32u], g_acc);
            u_acc = fma(xv_a, u4[i], u_acc);
            u_acc = fma(xv_b, u4[i + 32u], u_acc);
        }
        for (; i < vec_n; i += 32u) {
            float4 xv = x4[i];
            g_acc = fma(xv, g4[i], g_acc);
            u_acc = fma(xv, u4[i], u_acc);
        }
        g_sum = (g_acc.x + g_acc.y) + (g_acc.z + g_acc.w);
        u_sum = (u_acc.x + u_acc.y) + (u_acc.z + u_acc.w);
    } else {
        for (uint k = lane; k < p.in_features; k += 32u) {
            float xv = x_row[k];
            g_sum = fma(xv, gw[k], g_sum);
            u_sum = fma(xv, uw[k], u_sum);
        }
    }

    g_sum = simd_sum(g_sum);
    u_sum = simd_sum(u_sum);

    if (lane == 0u) {
        out[r * p.intermediate_size + o] = silu_f32(g_sum) * u_sum;
    }
}

// -----------------------------------------------------------------------------
// 8. Elementwise Ops: SiluMul, Gelu, Add, Mul, Copy
// -----------------------------------------------------------------------------
kernel void siphon_silu_mul_f32(
    device const float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant ElementwiseParams &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < p.n) {
        out[idx] = silu_f32(gate[idx]) * up[idx];
    }
}

kernel void siphon_gelu_f32(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant ElementwiseParams &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < p.n) {
        out[idx] = gelu_tanh_f32(x[idx]);
    }
}

kernel void siphon_add_f32(
    device const float *lhs [[buffer(0)]],
    device const float *rhs [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant ElementwiseParams &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < p.n) {
        out[idx] = lhs[idx] + rhs[idx];
    }
}

kernel void siphon_mul_f32(
    device const float *lhs [[buffer(0)]],
    device const float *rhs [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant ElementwiseParams &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < p.n) {
        out[idx] = lhs[idx] * rhs[idx];
    }
}

kernel void siphon_copy_f32(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant ElementwiseParams &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < p.n) {
        out[idx] = x[idx];
    }
}

// -----------------------------------------------------------------------------
// 9. Rotary Position Embedding (RoPE, full or partial rotary dim)
//    Grid: (num_heads, batch * seq_len, 1), Threadgroup: (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void siphon_rope_f32(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant RopeParams &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint row = tgid.y;
    uint rows = p.batch * p.seq_len;
    if (h >= p.num_heads || row >= rows) {
        return;
    }
    uint pos = row % p.seq_len;
    uint half_rot = p.rot_dim >> 1;
    uint base = (row * p.num_heads + h) * p.head_dim;
    float log_theta = log(p.rope_theta);

    for (uint i = tid; i < half_rot; i += 128u) {
        float freq = exp(-log_theta * (2.0f * float(i)) / float(p.rot_dim));
        float angle = float(pos) * freq;
        float sin_a = sin(angle);
        float cos_a = cos(angle);
        float x0 = x[base + i];
        float x1 = x[base + i + half_rot];
        out[base + i] = x0 * cos_a - x1 * sin_a;
        out[base + i + half_rot] = x0 * sin_a + x1 * cos_a;
    }
    for (uint d = p.rot_dim + tid; d < p.head_dim; d += 128u) {
        out[base + d] = x[base + d];
    }
}

// -----------------------------------------------------------------------------
// 10. Scaled Dot-Product Attention (MHA/GQA, causal + sliding window, online softmax)
//     Grid: (num_q_heads, batch * seq_len, 1), Threadgroup: (32, 1, 1)
// -----------------------------------------------------------------------------
kernel void siphon_sdpa_f32(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant SdpaParams &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint row = tgid.y;
    uint rows = p.batch * p.seq_len;
    if (qh >= p.num_q_heads || row >= rows) {
        return;
    }
    uint b = row / p.seq_len;
    uint q_pos = row % p.seq_len;
    uint group_size = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / group_size;

    uint k_end = (p.causal != 0u) ? (q_pos + 1u) : p.seq_len;
    uint k_start = (p.sliding_window > 0u && k_end > p.sliding_window)
                       ? (k_end - p.sliding_window)
                       : 0u;

    float scale = rsqrt(float(p.head_dim));
    device const float *q_vec = q + (row * p.num_q_heads + qh) * p.head_dim;
    device float *o_vec = out + (row * p.num_q_heads + qh) * p.head_dim;

    // Register accumulator supports up to head_dim = 256 (8 floats per lane across 32 lanes).
    float acc[8];
    float q_reg[8];
    uint n_iters = (p.head_dim + 31u) / 32u;
    for (uint j = 0u; j < n_iters; j++) {
        uint d = lane + j * 32u;
        q_reg[j] = (d < p.head_dim) ? q_vec[d] : 0.0f;
        acc[j] = 0.0f;
    }

    float max_score = -FLT_MAX;
    float denom = 0.0f;

    for (uint k_pos = k_start; k_pos < k_end; k_pos++) {
        uint kv_base = ((b * p.seq_len + k_pos) * p.num_kv_heads + kvh) * p.head_dim;
        device const float *k_vec = k + kv_base;
        device const float *v_vec = v + kv_base;

        float dot = 0.0f;
        for (uint j = 0u; j < n_iters; j++) {
            uint d = lane + j * 32u;
            if (d < p.head_dim) {
                dot = fma(q_reg[j], k_vec[d], dot);
            }
        }
        float score = simd_sum(dot) * scale;

        float new_max = max(max_score, score);
        float alpha = (k_pos == k_start) ? 0.0f : exp(max_score - new_max);
        float prob = exp(score - new_max);
        denom = denom * alpha + prob;
        max_score = new_max;

        for (uint j = 0u; j < n_iters; j++) {
            uint d = lane + j * 32u;
            if (d < p.head_dim) {
                acc[j] = acc[j] * alpha + prob * v_vec[d];
            }
        }
    }

    float inv_denom = 1.0f / denom;
    for (uint j = 0u; j < n_iters; j++) {
        uint d = lane + j * 32u;
        if (d < p.head_dim) {
            o_vec[d] = acc[j] * inv_denom;
        }
    }
}

// -----------------------------------------------------------------------------
// 11. MoE Router + Top-K Selection (deterministic lowest-index tie-breaking)
//     Grid: (rows, 1, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_moe_route_topk_f32(
    device const float *x [[buffer(0)]],
    device const float *router_w [[buffer(1)]],
    device uint *out_indices [[buffer(2)]],
    device float *out_weights [[buffer(3)]],
    constant MoeRouteParams &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x;
    if (row >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    device const float *x_row = x + row * p.hidden_size;

    threadgroup float probs[512];

    for (uint e = sg; e < p.num_experts; e += 8u) {
        device const float *w_row = router_w + e * p.hidden_size;
        float acc = 0.0f;
        for (uint k = lane; k < p.hidden_size; k += 32u) {
            acc = fma(x_row[k], w_row[k], acc);
        }
        float logit = simd_sum(acc);
        if (lane == 0u) {
            probs[e] = logit;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        float max_v = -FLT_MAX;
        for (uint e = 0u; e < p.num_experts; e++) {
            max_v = max(max_v, probs[e]);
        }
        float sum = 0.0f;
        for (uint e = 0u; e < p.num_experts; e++) {
            float v = exp(probs[e] - max_v);
            probs[e] = v;
            sum += v;
        }
        float inv_sum = 1.0f / sum;
        for (uint e = 0u; e < p.num_experts; e++) {
            probs[e] *= inv_sum;
        }

        float topk_sum = 0.0f;
        uint base = row * p.top_k;
        for (uint k = 0u; k < p.top_k; k++) {
            uint best_idx = 0u;
            float best_val = -FLT_MAX;
            for (uint e = 0u; e < p.num_experts; e++) {
                float v = probs[e];
                if (v > best_val) {
                    best_val = v;
                    best_idx = e;
                }
            }
            out_indices[base + k] = best_idx;
            out_weights[base + k] = best_val;
            topk_sum += best_val;
            probs[best_idx] = -FLT_MAX;
        }

        if (p.norm_topk_prob != 0u) {
            float norm = max(topk_sum, 1e-12f);
            for (uint k = 0u; k < p.top_k; k++) {
                out_weights[base + k] /= norm;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 12. MoE Routed SwiGLU Expert FFN (tiled act_tile supports arbitrary intermediate_size)
//     Grid: (rows, 1, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_moe_expert_ffn_f32(
    device const float *x [[buffer(0)]],
    device const uint *indices [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device const float *experts_w [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant MoeFfnParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x;
    if (row >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint flat_tid = sg * 32u + lane;

    device const float *x_row = x + row * p.hidden_size;
    device float *o_row = out + row * p.hidden_size;

    for (uint o = flat_tid; o < p.hidden_size; o += 256u) {
        o_row[o] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_device);

    const uint mat_elems = p.intermediate_size * p.hidden_size;
    const uint expert_stride = 3u * mat_elems;
    const uint TILE = 2048u;
    threadgroup float act_tile[2048];

    for (uint slot = 0u; slot < p.top_k; slot++) {
        uint e = indices[row * p.top_k + slot];
        float w_scale = weights[row * p.top_k + slot];
        device const float *base = experts_w + e * expert_stride;
        device const float *gate_w = base;
        device const float *up_w = base + mat_elems;
        device const float *down_w = base + 2u * mat_elems;

        for (uint i_base = 0u; i_base < p.intermediate_size; i_base += TILE) {
            uint tile_len = min(TILE, p.intermediate_size - i_base);

            for (uint j = sg; j < tile_len; j += 8u) {
                uint i = i_base + j;
                device const float *gw = gate_w + i * p.hidden_size;
                device const float *uw = up_w + i * p.hidden_size;
                float g = 0.0f;
                float u = 0.0f;
                for (uint k = lane; k < p.hidden_size; k += 32u) {
                    float xv = x_row[k];
                    g = fma(xv, gw[k], g);
                    u = fma(xv, uw[k], u);
                }
                g = simd_sum(g);
                u = simd_sum(u);
                if (lane == 0u) {
                    act_tile[j] = silu_f32(g) * u;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint o = sg; o < p.hidden_size; o += 8u) {
                device const float *dw = down_w + o * p.intermediate_size + i_base;
                float acc = 0.0f;
                for (uint j = lane; j < tile_len; j += 32u) {
                    acc = fma(act_tile[j], dw[j], acc);
                }
                acc = simd_sum(acc);
                if (lane == 0u) {
                    o_row[o] += w_scale * acc;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// -----------------------------------------------------------------------------
// 13. LM Head Projection (2 output rows/simdgroup, float4 loads)
//     Grid: (ceil(vocab_size / 16), rows, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_lm_head_f32(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant LmHeadParams &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint r = tgid.y;
    if (r >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o0 = (tgid.x * 8u + sg) * 2u;
    uint o1 = o0 + 1u;
    if (o0 >= p.vocab_size) {
        return;
    }
    bool has_o1 = (o1 < p.vocab_size);

    device const float *x_row = x + r * p.hidden_size;
    device const float *w0 = w + o0 * p.hidden_size;
    device const float *w1 = has_o1 ? (w + o1 * p.hidden_size) : w0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    if ((p.hidden_size & 3u) == 0u) {
        uint vec_n = p.hidden_size >> 2;
        device const float4 *x4 = (device const float4 *)x_row;
        device const float4 *w0_4 = (device const float4 *)w0;
        device const float4 *w1_4 = (device const float4 *)w1;
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        uint i = lane;
        for (; i + 32u < vec_n; i += 64u) {
            float4 xv_a = x4[i];
            float4 xv_b = x4[i + 32u];
            acc0 = fma(xv_a, w0_4[i], acc0);
            acc0 = fma(xv_b, w0_4[i + 32u], acc0);
            if (has_o1) {
                acc1 = fma(xv_a, w1_4[i], acc1);
                acc1 = fma(xv_b, w1_4[i + 32u], acc1);
            }
        }
        for (; i < vec_n; i += 32u) {
            float4 xv = x4[i];
            acc0 = fma(xv, w0_4[i], acc0);
            if (has_o1) {
                acc1 = fma(xv, w1_4[i], acc1);
            }
        }
        sum0 = (acc0.x + acc0.y) + (acc0.z + acc0.w);
        sum1 = (acc1.x + acc1.y) + (acc1.z + acc1.w);
    } else {
        for (uint k = lane; k < p.hidden_size; k += 32u) {
            float xv = x_row[k];
            sum0 = fma(xv, w0[k], sum0);
            if (has_o1) {
                sum1 = fma(xv, w1[k], sum1);
            }
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    if (lane == 0u) {
        out[r * p.vocab_size + o0] = sum0;
        if (has_o1) {
            out[r * p.vocab_size + o1] = sum1;
        }
    }
}

// -----------------------------------------------------------------------------
// 14. Greedy Argmax Sampling
//     Grid: (rows, 1, 1), Threadgroup: (256, 1, 1)
// -----------------------------------------------------------------------------
kernel void siphon_sample_argmax_f32(
    device const float *logits [[buffer(0)]],
    device uint *out_tokens [[buffer(1)]],
    constant SampleParams &p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.rows) {
        return;
    }
    device const float *row_logits = logits + row * p.vocab_size;

    float best_v = -FLT_MAX;
    uint best_i = 0u;
    for (uint i = tid; i < p.vocab_size; i += 256u) {
        float v = row_logits[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    threadgroup float s_val[256];
    threadgroup uint s_idx[256];
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float ov = s_val[tid + stride];
            uint oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out_tokens[row] = s_idx[0];
    }
}

// =============================================================================
// Native Safetensors Transformer Decode / Prefill Kernels (F16 & Q4 + F16 KV)
// =============================================================================

struct EmbedF16Params {
    uint rows;
    uint vocab_size;
    uint hidden_size;
    float scale;
};

struct LinearF16Params {
    uint rows;
    uint in_features;
    uint out_features;
    uint flags; // bit 0: has_bias, bit 1: add_residual
};

struct Q4LinearExtParams {
    uint rows;
    uint in_features;
    uint out_features;
    uint blocks_per_row;
    uint flags; // bit 0: has_bias, bit 1: add_residual
    uint _p0;
    uint _p1;
    uint _p2;
};

struct GateUpQ4Params {
    uint rows;
    uint in_features;
    uint intermediate_size;
    uint blocks_per_row;
};

struct Q4G64LinearExtParams {
    uint rows;
    uint in_features;
    uint out_features;
    uint groups_per_row;
    uint flags; // bit 0: has_bias, bit 1: add_residual
    uint _p0;
    uint _p1;
    uint _p2;
};

struct GateUpQ4G64Params {
    uint rows;
    uint in_features;
    uint intermediate_size;
    uint groups_per_row;
};

struct GqaSplitKvParams {
    uint rows;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint num_layers;
    uint layer_idx;
    uint capacity;
    uint num_splits;
};

struct GqaPrefillParams {
    uint rows;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint num_layers;
    uint layer_idx;
    uint capacity;
    uint slot;
    uint pos0;
    uint _p0;
    uint _p1;
    uint _p2;
};

struct RopeKvParams {
    uint rows;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint num_layers;
    uint layer_idx;
    uint capacity;
    uint flags; // bit 0: has_qk_norm, bit 1: one_plus_weight
    float rope_theta;
    float rms_eps;
    uint _p0;
    uint _p1;
};

struct GqaDecodeParams {
    uint rows;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint num_layers;
    uint layer_idx;
    uint capacity;
    uint _pad;
};

// -----------------------------------------------------------------------------
// 15. F16 Token Embedding Lookup -> F32
//     Grid: (ceil(hidden_size / 256), rows, 1), Threadgroup: (256, 1, 1)
// -----------------------------------------------------------------------------
kernel void siphon_embed_f16_to_f32(
    device const uint *tokens [[buffer(0)]],
    device const half *weight [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant EmbedF16Params &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (r >= p.rows || c >= p.hidden_size) {
        return;
    }
    uint tok = tokens[r];
    float v = (tok < p.vocab_size)
                  ? (float(weight[ulong(tok) * ulong(p.hidden_size) + ulong(c)]) * p.scale)
                  : 0.0f;
    out[ulong(r) * ulong(p.hidden_size) + ulong(c)] = v;
}

// -----------------------------------------------------------------------------
// 16. Simdgroup-Cooperative F16 Weight x F32 Activation Linear (+ opt bias/residual)
//     Grid: (ceil(out_features / 16), rows, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_linear_f16_f32(
    device const float *x [[buffer(0)]],
    device const half *w [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device const float *residual [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant LinearF16Params &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint r = tgid.y;
    if (r >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o0 = (tgid.x * tgs.y + sg) * 2u;
    uint o1 = o0 + 1u;
    if (o0 >= p.out_features) {
        return;
    }
    bool has_o1 = (o1 < p.out_features);

    device const float *x_row = x + ulong(r) * ulong(p.in_features);
    device const half *w0 = w + ulong(o0) * ulong(p.in_features);
    device const half *w1 = has_o1 ? (w + ulong(o1) * ulong(p.in_features)) : w0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    if ((p.in_features & 3u) == 0u) {
        uint vec_n = p.in_features >> 2;
        device const float4 *x4 = (device const float4 *)x_row;
        device const half4 *w0_4 = (device const half4 *)w0;
        device const half4 *w1_4 = (device const half4 *)w1;

        float4 acc0_a = float4(0.0f);
        float4 acc0_b = float4(0.0f);
        float4 acc1_a = float4(0.0f);
        float4 acc1_b = float4(0.0f);
        uint i = lane;
        for (; i + 32u < vec_n; i += 64u) {
            float4 xv_a = x4[i];
            float4 xv_b = x4[i + 32u];
            half4 w0_a = w0_4[i];
            half4 w0_b = w0_4[i + 32u];
            half4 w1_a = has_o1 ? w1_4[i] : half4(0.0h);
            half4 w1_b = has_o1 ? w1_4[i + 32u] : half4(0.0h);
            acc0_a = fma(xv_a, float4(w0_a), acc0_a);
            acc0_b = fma(xv_b, float4(w0_b), acc0_b);
            if (has_o1) {
                acc1_a = fma(xv_a, float4(w1_a), acc1_a);
                acc1_b = fma(xv_b, float4(w1_b), acc1_b);
            }
        }
        for (; i < vec_n; i += 32u) {
            float4 xv = x4[i];
            acc0_a = fma(xv, float4(w0_4[i]), acc0_a);
            if (has_o1) {
                acc1_a = fma(xv, float4(w1_4[i]), acc1_a);
            }
        }
        float4 acc0 = acc0_a + acc0_b;
        float4 acc1 = acc1_a + acc1_b;
        sum0 = (acc0.x + acc0.y) + (acc0.z + acc0.w);
        sum1 = (acc1.x + acc1.y) + (acc1.z + acc1.w);
    } else {
        for (uint k = lane; k < p.in_features; k += 32u) {
            float xv = x_row[k];
            sum0 = fma(xv, float(w0[k]), sum0);
            if (has_o1) {
                sum1 = fma(xv, float(w1[k]), sum1);
            }
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    if (lane == 0u) {
        ulong out_base = ulong(r) * ulong(p.out_features);
        float b0 = ((p.flags & 1u) != 0u) ? bias[o0] : 0.0f;
        float res0 = ((p.flags & 2u) != 0u) ? residual[out_base + ulong(o0)] : 0.0f;
        out[out_base + ulong(o0)] = sum0 + b0 + res0;
        if (has_o1) {
            float b1 = ((p.flags & 1u) != 0u) ? bias[o1] : 0.0f;
            float res1 = ((p.flags & 2u) != 0u) ? residual[out_base + ulong(o1)] : 0.0f;
            out[out_base + ulong(o1)] = sum1 + b1 + res1;
        }
    }
}

// -----------------------------------------------------------------------------
// 17. Optimized Multi-Row Q4 GEMV (2 rows/simdgroup, 8 simdgroups/TG, 2 lanes/block,
//     2x software-pipelined unroll + ushort4 loads + x_sum bias elimination)
//     Grid: (ceil(out_features / 16), rows, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
static inline float q4_half_block_dot_unpacked(
    half scale_h,
    ushort p0,
    ushort p1,
    ushort p2,
    ushort p3,
    float4 xl0,
    float4 xl1,
    float4 xh0,
    float4 xh1,
    float x_sum_8
) {
    float4 ql0 = float4(
        float(p0 & 0x0Fu),
        float((p0 >> 8u) & 0x0Fu),
        float(p1 & 0x0Fu),
        float((p1 >> 8u) & 0x0Fu)
    );
    float4 ql1 = float4(
        float(p2 & 0x0Fu),
        float((p2 >> 8u) & 0x0Fu),
        float(p3 & 0x0Fu),
        float((p3 >> 8u) & 0x0Fu)
    );
    float4 qh0 = float4(
        float((p0 >> 4u) & 0x0Fu),
        float(p0 >> 12u),
        float((p1 >> 4u) & 0x0Fu),
        float(p1 >> 12u)
    );
    float4 qh1 = float4(
        float((p2 >> 4u) & 0x0Fu),
        float(p2 >> 12u),
        float((p3 >> 4u) & 0x0Fu),
        float(p3 >> 12u)
    );
    float d = dot(xl0, ql0) + dot(xl1, ql1) + dot(xh0, qh0) + dot(xh1, qh1);
    return (d - x_sum_8) * float(scale_h);
}

static inline float q4_u32_dot(uint w, float4 xa, float4 xb) {
    float4 qa = float4(
        float(w & 0x0Fu),
        float((w >> 4u) & 0x0Fu),
        float((w >> 8u) & 0x0Fu),
        float((w >> 12u) & 0x0Fu)
    );
    float4 qb = float4(
        float((w >> 16u) & 0x0Fu),
        float((w >> 20u) & 0x0Fu),
        float((w >> 24u) & 0x0Fu),
        float(w >> 28u)
    );
    return dot(xa, qa) + dot(xb, qb);
}

kernel void siphon_linear_q4_ext_f32(
    device const float *x [[buffer(0)]],
    device const Q4Block *w_q4 [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device const float *residual [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Q4LinearExtParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint r = tgid.y;
    if (r >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o0 = (tgid.x * tgs.y + sg) * 2u;
    if (o0 >= p.out_features) {
        return;
    }
    uint o1 = o0 + 1u;
    bool has1 = (o1 < p.out_features);

    device const float4 *x4 = (device const float4 *)(x + ulong(r) * ulong(p.in_features));
    device const Q4Block *row0 = w_q4 + ulong(o0) * ulong(p.blocks_per_row);
    device const Q4Block *row1 = has1 ? (w_q4 + ulong(o1) * ulong(p.blocks_per_row)) : row0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    uint blk_lane = lane >> 1;
    uint sub = lane & 1u;
    uint b = blk_lane;

    for (; b + 16u < p.blocks_per_row; b += 32u) {
        uint xb_a = b * 8u + sub * 2u;
        uint xb_b = (b + 16u) * 8u + sub * 2u;
        float4 xl0_a = x4[xb_a + 0u];
        float4 xl1_a = x4[xb_a + 1u];
        float4 xh0_a = x4[xb_a + 4u];
        float4 xh1_a = x4[xb_a + 5u];
        float4 xl0_b = x4[xb_b + 0u];
        float4 xl1_b = x4[xb_b + 1u];
        float4 xh0_b = x4[xb_b + 4u];
        float4 xh1_b = x4[xb_b + 5u];

        device const Q4Block *blk0_a = row0 + b;
        device const Q4Block *blk0_b = row0 + b + 16u;
        half s0_a = blk0_a->scale;
        half s0_b = blk0_b->scale;
        device const ushort *q0_a = ((device const ushort *)blk0_a->qs) + (sub * 4u);
        device const ushort *q0_b = ((device const ushort *)blk0_b->qs) + (sub * 4u);
        ushort a0 = q0_a[0], a1 = q0_a[1], a2 = q0_a[2], a3 = q0_a[3];
        ushort b0 = q0_b[0], b1 = q0_b[1], b2 = q0_b[2], b3 = q0_b[3];

        float4 xs_a = (xl0_a + xl1_a) + (xh0_a + xh1_a);
        float xsum8_a = 8.0f * ((xs_a.x + xs_a.y) + (xs_a.z + xs_a.w));
        float4 xs_b = (xl0_b + xl1_b) + (xh0_b + xh1_b);
        float xsum8_b = 8.0f * ((xs_b.x + xs_b.y) + (xs_b.z + xs_b.w));

        sum0 += q4_half_block_dot_unpacked(s0_a, a0, a1, a2, a3, xl0_a, xl1_a, xh0_a, xh1_a, xsum8_a);
        sum0 += q4_half_block_dot_unpacked(s0_b, b0, b1, b2, b3, xl0_b, xl1_b, xh0_b, xh1_b, xsum8_b);

        if (has1) {
            device const Q4Block *blk1_a = row1 + b;
            device const Q4Block *blk1_b = row1 + b + 16u;
            half s1_a = blk1_a->scale;
            half s1_b = blk1_b->scale;
            device const ushort *q1_a = ((device const ushort *)blk1_a->qs) + (sub * 4u);
            device const ushort *q1_b = ((device const ushort *)blk1_b->qs) + (sub * 4u);
            ushort c0 = q1_a[0], c1 = q1_a[1], c2 = q1_a[2], c3 = q1_a[3];
            ushort d0 = q1_b[0], d1 = q1_b[1], d2 = q1_b[2], d3 = q1_b[3];
            sum1 += q4_half_block_dot_unpacked(s1_a, c0, c1, c2, c3, xl0_a, xl1_a, xh0_a, xh1_a, xsum8_a);
            sum1 += q4_half_block_dot_unpacked(s1_b, d0, d1, d2, d3, xl0_b, xl1_b, xh0_b, xh1_b, xsum8_b);
        }
    }
    for (; b < p.blocks_per_row; b += 16u) {
        uint xbase = b * 8u + sub * 2u;
        float4 xl0 = x4[xbase + 0u];
        float4 xl1 = x4[xbase + 1u];
        float4 xh0 = x4[xbase + 4u];
        float4 xh1 = x4[xbase + 5u];
        float4 xs = (xl0 + xl1) + (xh0 + xh1);
        float x_sum_8 = 8.0f * ((xs.x + xs.y) + (xs.z + xs.w));

        device const Q4Block *blk0 = row0 + b;
        device const ushort *q0 = ((device const ushort *)blk0->qs) + (sub * 4u);
        sum0 += q4_half_block_dot_unpacked(
            blk0->scale, q0[0], q0[1], q0[2], q0[3], xl0, xl1, xh0, xh1, x_sum_8
        );
        if (has1) {
            device const Q4Block *blk1 = row1 + b;
            device const ushort *q1 = ((device const ushort *)blk1->qs) + (sub * 4u);
            sum1 += q4_half_block_dot_unpacked(
                blk1->scale, q1[0], q1[1], q1[2], q1[3], xl0, xl1, xh0, xh1, x_sum_8
            );
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    if (lane == 0u) {
        ulong out_base = ulong(r) * ulong(p.out_features);
        bool has_bias = (p.flags & 1u) != 0u;
        bool has_res = (p.flags & 2u) != 0u;
        out[out_base + ulong(o0)] =
            sum0 + (has_bias ? bias[o0] : 0.0f) + (has_res ? residual[out_base + ulong(o0)] : 0.0f);
        if (has1) {
            out[out_base + ulong(o1)] =
                sum1 + (has_bias ? bias[o1] : 0.0f) + (has_res ? residual[out_base + ulong(o1)] : 0.0f);
        }
    }
}

// -----------------------------------------------------------------------------
// 17b. Vectorized Multi-Row Affine Q4G64 GEMV (2 rows/simdgroup, 8 simdgroups/TG,
//      2x software-pipelined coalesced uint2 loads: 32 lanes cover 512 weights/step)
//      Grid: (ceil(out_features / (2 * sgs)), rows, 1), Threadgroup: (32, sgs, 1)
// -----------------------------------------------------------------------------
kernel void siphon_linear_q4_g64_ext_f32(
    device const float *x [[buffer(0)]],
    device const uint *w_qs [[buffer(1)]],
    device const half2 *w_sb [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device const float *residual [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant Q4G64LinearExtParams &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint r = tgid.y;
    if (r >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o0 = (tgid.x * tgs.y + sg) * 2u;
    if (o0 >= p.out_features) {
        return;
    }
    uint o1 = o0 + 1u;
    bool has1 = (o1 < p.out_features);

    uint u2_per_row = p.groups_per_row << 2;
    device const float4 *x4 = (device const float4 *)(x + ulong(r) * ulong(p.in_features));
    device const uint2 *qs_all = (device const uint2 *)w_qs;
    device const uint2 *qs0 = qs_all + ulong(o0) * ulong(u2_per_row);
    device const uint2 *qs1 = has1 ? (qs_all + ulong(o1) * ulong(u2_per_row)) : qs0;

    device const half2 *sb0 = w_sb + ulong(o0) * ulong(p.groups_per_row);
    device const half2 *sb1 = has1 ? (w_sb + ulong(o1) * ulong(p.groups_per_row)) : sb0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    uint v = lane;
    for (; v + 32u < u2_per_row; v += 64u) {
        uint v_b = v + 32u;
        uint xb_a = v << 2;
        uint xb_b = v_b << 2;

        float4 x0_a = x4[xb_a + 0u];
        float4 x1_a = x4[xb_a + 1u];
        float4 x2_a = x4[xb_a + 2u];
        float4 x3_a = x4[xb_a + 3u];
        float4 x0_b = x4[xb_b + 0u];
        float4 x1_b = x4[xb_b + 1u];
        float4 x2_b = x4[xb_b + 2u];
        float4 x3_b = x4[xb_b + 3u];

        uint g_a = v >> 2;
        uint g_b = v_b >> 2;

        uint2 qw0_a = qs0[v];
        uint2 qw0_b = qs0[v_b];
        half2 sb0_a = sb0[g_a];
        half2 sb0_b = sb0[g_b];
        uint2 qw1_a = has1 ? qs1[v] : uint2(0u);
        uint2 qw1_b = has1 ? qs1[v_b] : uint2(0u);
        half2 sb1_a = has1 ? sb1[g_a] : half2(0.0h);
        half2 sb1_b = has1 ? sb1[g_b] : half2(0.0h);

        float4 xs_a = (x0_a + x1_a) + (x2_a + x3_a);
        float xsum_a = (xs_a.x + xs_a.y) + (xs_a.z + xs_a.w);
        float4 xs_b = (x0_b + x1_b) + (x2_b + x3_b);
        float xsum_b = (xs_b.x + xs_b.y) + (xs_b.z + xs_b.w);

        float d0_a = q4_u32_dot(qw0_a.x, x0_a, x1_a) + q4_u32_dot(qw0_a.y, x2_a, x3_a);
        float d0_b = q4_u32_dot(qw0_b.x, x0_b, x1_b) + q4_u32_dot(qw0_b.y, x2_b, x3_b);
        sum0 = fma(d0_a, float(sb0_a.x), fma(xsum_a, float(sb0_a.y), sum0));
        sum0 = fma(d0_b, float(sb0_b.x), fma(xsum_b, float(sb0_b.y), sum0));

        if (has1) {
            float d1_a = q4_u32_dot(qw1_a.x, x0_a, x1_a) + q4_u32_dot(qw1_a.y, x2_a, x3_a);
            float d1_b = q4_u32_dot(qw1_b.x, x0_b, x1_b) + q4_u32_dot(qw1_b.y, x2_b, x3_b);
            sum1 = fma(d1_a, float(sb1_a.x), fma(xsum_a, float(sb1_a.y), sum1));
            sum1 = fma(d1_b, float(sb1_b.x), fma(xsum_b, float(sb1_b.y), sum1));
        }
    }
    for (; v < u2_per_row; v += 32u) {
        uint xbase = v << 2;
        float4 x0 = x4[xbase + 0u];
        float4 x1 = x4[xbase + 1u];
        float4 x2 = x4[xbase + 2u];
        float4 x3 = x4[xbase + 3u];
        uint g = v >> 2;

        uint2 qw0 = qs0[v];
        half2 sbi0 = sb0[g];
        uint2 qw1 = has1 ? qs1[v] : uint2(0u);
        half2 sbi1 = has1 ? sb1[g] : half2(0.0h);

        float4 xs = (x0 + x1) + (x2 + x3);
        float x_sum = (xs.x + xs.y) + (xs.z + xs.w);

        float d0 = q4_u32_dot(qw0.x, x0, x1) + q4_u32_dot(qw0.y, x2, x3);
        sum0 = fma(d0, float(sbi0.x), fma(x_sum, float(sbi0.y), sum0));

        if (has1) {
            float d1 = q4_u32_dot(qw1.x, x0, x1) + q4_u32_dot(qw1.y, x2, x3);
            sum1 = fma(d1, float(sbi1.x), fma(x_sum, float(sbi1.y), sum1));
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    if (lane == 0u) {
        ulong out_base = ulong(r) * ulong(p.out_features);
        bool has_bias = (p.flags & 1u) != 0u;
        bool has_res = (p.flags & 2u) != 0u;
        out[out_base + ulong(o0)] =
            sum0 + (has_bias ? bias[o0] : 0.0f) + (has_res ? residual[out_base + ulong(o0)] : 0.0f);
        if (has1) {
            out[out_base + ulong(o1)] =
                sum1 + (has_bias ? bias[o1] : 0.0f) + (has_res ? residual[out_base + ulong(o1)] : 0.0f);
        }
    }
}

// -----------------------------------------------------------------------------
// 17c. High-Occupancy 1-Row-Per-Simdgroup Affine Q4G64 GEMV (128-bit uint4 loads)
//      Eliminates 40-core M5 Max wave-tail quantization on M <= 2560 projections
//      (e.g., M=2048 -> 512 TGs at SG=4 = 98.5% wave eff vs 128 TGs = 80%!).
//      Grid: (ceil(out_features / sgs), rows, 1), Threadgroup: (32, sgs, 1)
// -----------------------------------------------------------------------------
kernel void siphon_linear_q4_g64_1row_f32(
    device const float *x [[buffer(0)]],
    device const uint *w_qs [[buffer(1)]],
    device const half2 *w_sb [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device const float *residual [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant Q4G64LinearExtParams &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint r = tgid.y;
    if (r >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o = tgid.x * tgs.y + sg;
    if (o >= p.out_features) {
        return;
    }

    uint u4_per_row = p.groups_per_row << 1;
    device const float4 *x4 = (device const float4 *)(x + ulong(r) * ulong(p.in_features));
    device const uint4 *qs = ((device const uint4 *)w_qs) + ulong(o) * ulong(u4_per_row);
    device const half2 *sb = w_sb + ulong(o) * ulong(p.groups_per_row);

    float sum = 0.0f;
    for (uint v = lane; v < u4_per_row; v += 32u) {
        uint xb = v << 3;
        uint4 qw = qs[v];
        half2 s = sb[v >> 1];

        float4 x0 = x4[xb + 0u];
        float4 x1 = x4[xb + 1u];
        float4 x2 = x4[xb + 2u];
        float4 x3 = x4[xb + 3u];
        float4 xs = (x0 + x1) + (x2 + x3);
        float d = q4_u32_dot(qw.x, x0, x1) + q4_u32_dot(qw.y, x2, x3);

        float4 x4v = x4[xb + 4u];
        float4 x5v = x4[xb + 5u];
        float4 x6v = x4[xb + 6u];
        float4 x7v = x4[xb + 7u];
        xs += (x4v + x5v) + (x6v + x7v);
        d += q4_u32_dot(qw.z, x4v, x5v) + q4_u32_dot(qw.w, x6v, x7v);

        float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        sum = fma(d, float(s.x), fma(xsum, float(s.y), sum));
    }

    sum = simd_sum(sum);
    if (lane == 0u) {
        ulong out_base = ulong(r) * ulong(p.out_features);
        bool has_bias = (p.flags & 1u) != 0u;
        bool has_res = (p.flags & 2u) != 0u;
        out[out_base + ulong(o)] =
            sum + (has_bias ? bias[o] : 0.0f) + (has_res ? residual[out_base + ulong(o)] : 0.0f);
    }
}

// -----------------------------------------------------------------------------
// 17d. High-Occupancy 2-Row-Per-Simdgroup Affine Q4G64 GEMV (128-bit uint4 loads)
//      Shares `x` loads across 2 rows per SG while launching 512 TGs on M=2048
//      (SG=2) or 640 TGs on M=2560 (SG=2) -> 98.5–100% 40-core M5 Max wave eff!
//      Grid: (ceil(out_features / (2 * sgs)), rows, 1), Threadgroup: (32, sgs, 1)
// -----------------------------------------------------------------------------
kernel void siphon_linear_q4_g64_2row_u4_f32(
    device const float *x [[buffer(0)]],
    device const uint *w_qs [[buffer(1)]],
    device const half2 *w_sb [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device const float *residual [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant Q4G64LinearExtParams &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint r = tgid.y;
    if (r >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o0 = (tgid.x * tgs.y + sg) * 2u;
    if (o0 >= p.out_features) {
        return;
    }
    uint o1 = o0 + 1u;
    bool has1 = (o1 < p.out_features);

    uint u4_per_row = p.groups_per_row << 1;
    device const float4 *x4 = (device const float4 *)(x + ulong(r) * ulong(p.in_features));
    device const uint4 *qs0 = ((device const uint4 *)w_qs) + ulong(o0) * ulong(u4_per_row);
    device const uint4 *qs1 = has1 ? (qs0 + ulong(u4_per_row)) : qs0;
    device const half2 *sb0 = w_sb + ulong(o0) * ulong(p.groups_per_row);
    device const half2 *sb1 = has1 ? (sb0 + ulong(p.groups_per_row)) : sb0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint v = lane; v < u4_per_row; v += 32u) {
        uint xb = v << 3;
        uint4 qw0 = qs0[v];
        half2 s0 = sb0[v >> 1];
        uint4 qw1 = has1 ? qs1[v] : uint4(0u);
        half2 s1 = has1 ? sb1[v >> 1] : half2(0.0h);

        float4 x0 = x4[xb + 0u];
        float4 x1 = x4[xb + 1u];
        float4 x2 = x4[xb + 2u];
        float4 x3 = x4[xb + 3u];
        float4 xs = (x0 + x1) + (x2 + x3);
        float d0 = q4_u32_dot(qw0.x, x0, x1) + q4_u32_dot(qw0.y, x2, x3);
        float d1 = has1 ? (q4_u32_dot(qw1.x, x0, x1) + q4_u32_dot(qw1.y, x2, x3)) : 0.0f;

        float4 x4v = x4[xb + 4u];
        float4 x5v = x4[xb + 5u];
        float4 x6v = x4[xb + 6u];
        float4 x7v = x4[xb + 7u];
        xs += (x4v + x5v) + (x6v + x7v);
        d0 += q4_u32_dot(qw0.z, x4v, x5v) + q4_u32_dot(qw0.w, x6v, x7v);
        if (has1) {
            d1 += q4_u32_dot(qw1.z, x4v, x5v) + q4_u32_dot(qw1.w, x6v, x7v);
        }

        float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        sum0 = fma(d0, float(s0.x), fma(xsum, float(s0.y), sum0));
        if (has1) {
            sum1 = fma(d1, float(s1.x), fma(xsum, float(s1.y), sum1));
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (lane == 0u) {
        ulong out_base = ulong(r) * ulong(p.out_features);
        bool has_bias = (p.flags & 1u) != 0u;
        bool has_res = (p.flags & 2u) != 0u;
        out[out_base + ulong(o0)] =
            sum0 + (has_bias ? bias[o0] : 0.0f) + (has_res ? residual[out_base + ulong(o0)] : 0.0f);
        if (has1) {
            out[out_base + ulong(o1)] =
                sum1 + (has_bias ? bias[o1] : 0.0f) + (has_res ? residual[out_base + ulong(o1)] : 0.0f);
        }
    }
}

// -----------------------------------------------------------------------------
// 18. Fused Gate + Up + SiLU*Mul (F16 weights)
//     Grid: (ceil(intermediate_size / 8), rows, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_fused_gate_up_silu_f16(
    device const float *x [[buffer(0)]],
    device const half *gate_w [[buffer(1)]],
    device const half *up_w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant GateUpParams &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint r = tgid.y;
    if (r >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o = tgid.x * tgs.y + sg;
    if (o >= p.intermediate_size) {
        return;
    }

    device const float *x_row = x + ulong(r) * ulong(p.in_features);
    device const half *gw = gate_w + ulong(o) * ulong(p.in_features);
    device const half *uw = up_w + ulong(o) * ulong(p.in_features);

    float g_sum = 0.0f;
    float u_sum = 0.0f;

    if ((p.in_features & 3u) == 0u) {
        uint vec_n = p.in_features >> 2;
        device const float4 *x4 = (device const float4 *)x_row;
        device const half4 *g4 = (device const half4 *)gw;
        device const half4 *u4 = (device const half4 *)uw;
        float4 g_acc = float4(0.0f);
        float4 u_acc = float4(0.0f);
        uint i = lane;
        for (; i + 32u < vec_n; i += 64u) {
            float4 xv_a = x4[i];
            float4 xv_b = x4[i + 32u];
            g_acc = fma(xv_a, float4(g4[i]), g_acc);
            g_acc = fma(xv_b, float4(g4[i + 32u]), g_acc);
            u_acc = fma(xv_a, float4(u4[i]), u_acc);
            u_acc = fma(xv_b, float4(u4[i + 32u]), u_acc);
        }
        for (; i < vec_n; i += 32u) {
            float4 xv = x4[i];
            g_acc = fma(xv, float4(g4[i]), g_acc);
            u_acc = fma(xv, float4(u4[i]), u_acc);
        }
        g_sum = (g_acc.x + g_acc.y) + (g_acc.z + g_acc.w);
        u_sum = (u_acc.x + u_acc.y) + (u_acc.z + u_acc.w);
    } else {
        for (uint k = lane; k < p.in_features; k += 32u) {
            float xv = x_row[k];
            g_sum = fma(xv, float(gw[k]), g_sum);
            u_sum = fma(xv, float(uw[k]), u_sum);
        }
    }

    g_sum = simd_sum(g_sum);
    u_sum = simd_sum(u_sum);

    if (lane == 0u) {
        out[ulong(r) * ulong(p.intermediate_size) + ulong(o)] = silu_f32(g_sum) * u_sum;
    }
}

// -----------------------------------------------------------------------------
// 19. Optimized Fused Gate + Up + SiLU*Mul (Q4 weights: 8 simdgroups/TG, 2 weight rows/SG,
//     2x software-pipelined unroll, 2 lanes/block = 512 weights/step)
//     Grid: (ceil(intermediate_size / 8), rows, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_fused_gate_up_silu_q4(
    device const float *x [[buffer(0)]],
    device const Q4Block *gate_w [[buffer(1)]],
    device const Q4Block *up_w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant GateUpQ4Params &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint r = tgid.y;
    if (r >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o = tgid.x * tgs.y + sg;
    if (o >= p.intermediate_size) {
        return;
    }

    device const float4 *x4 = (device const float4 *)(x + ulong(r) * ulong(p.in_features));
    device const Q4Block *g_row = gate_w + ulong(o) * ulong(p.blocks_per_row);
    device const Q4Block *u_row = up_w + ulong(o) * ulong(p.blocks_per_row);

    float g_sum = 0.0f;
    float u_sum = 0.0f;

    uint blk_lane = lane >> 1;
    uint sub = lane & 1u;
    uint b = blk_lane;

    for (; b + 16u < p.blocks_per_row; b += 32u) {
        uint xb_a = b * 8u + sub * 2u;
        uint xb_b = (b + 16u) * 8u + sub * 2u;
        float4 xl0_a = x4[xb_a + 0u];
        float4 xl1_a = x4[xb_a + 1u];
        float4 xh0_a = x4[xb_a + 4u];
        float4 xh1_a = x4[xb_a + 5u];
        float4 xl0_b = x4[xb_b + 0u];
        float4 xl1_b = x4[xb_b + 1u];
        float4 xh0_b = x4[xb_b + 4u];
        float4 xh1_b = x4[xb_b + 5u];

        device const Q4Block *bg_a = g_row + b;
        device const Q4Block *bg_b = g_row + b + 16u;
        device const Q4Block *bu_a = u_row + b;
        device const Q4Block *bu_b = u_row + b + 16u;
        half sg_a = bg_a->scale, sg_b = bg_b->scale;
        half su_a = bu_a->scale, su_b = bu_b->scale;
        device const ushort *qg_a = ((device const ushort *)bg_a->qs) + (sub * 4u);
        device const ushort *qg_b = ((device const ushort *)bg_b->qs) + (sub * 4u);
        device const ushort *qu_a = ((device const ushort *)bu_a->qs) + (sub * 4u);
        device const ushort *qu_b = ((device const ushort *)bu_b->qs) + (sub * 4u);

        float4 xs_a = (xl0_a + xl1_a) + (xh0_a + xh1_a);
        float xsum8_a = 8.0f * ((xs_a.x + xs_a.y) + (xs_a.z + xs_a.w));
        float4 xs_b = (xl0_b + xl1_b) + (xh0_b + xh1_b);
        float xsum8_b = 8.0f * ((xs_b.x + xs_b.y) + (xs_b.z + xs_b.w));

        g_sum += q4_half_block_dot_unpacked(sg_a, qg_a[0], qg_a[1], qg_a[2], qg_a[3], xl0_a, xl1_a, xh0_a, xh1_a, xsum8_a);
        g_sum += q4_half_block_dot_unpacked(sg_b, qg_b[0], qg_b[1], qg_b[2], qg_b[3], xl0_b, xl1_b, xh0_b, xh1_b, xsum8_b);
        u_sum += q4_half_block_dot_unpacked(su_a, qu_a[0], qu_a[1], qu_a[2], qu_a[3], xl0_a, xl1_a, xh0_a, xh1_a, xsum8_a);
        u_sum += q4_half_block_dot_unpacked(su_b, qu_b[0], qu_b[1], qu_b[2], qu_b[3], xl0_b, xl1_b, xh0_b, xh1_b, xsum8_b);
    }
    for (; b < p.blocks_per_row; b += 16u) {
        uint xbase = b * 8u + sub * 2u;
        float4 xl0 = x4[xbase + 0u];
        float4 xl1 = x4[xbase + 1u];
        float4 xh0 = x4[xbase + 4u];
        float4 xh1 = x4[xbase + 5u];
        float4 xs = (xl0 + xl1) + (xh0 + xh1);
        float x_sum_8 = 8.0f * ((xs.x + xs.y) + (xs.z + xs.w));

        device const Q4Block *bg = g_row + b;
        device const Q4Block *bu = u_row + b;
        device const ushort *qg = ((device const ushort *)bg->qs) + (sub * 4u);
        device const ushort *qu = ((device const ushort *)bu->qs) + (sub * 4u);
        g_sum += q4_half_block_dot_unpacked(bg->scale, qg[0], qg[1], qg[2], qg[3], xl0, xl1, xh0, xh1, x_sum_8);
        u_sum += q4_half_block_dot_unpacked(bu->scale, qu[0], qu[1], qu[2], qu[3], xl0, xl1, xh0, xh1, x_sum_8);
    }

    g_sum = simd_sum(g_sum);
    u_sum = simd_sum(u_sum);

    if (lane == 0u) {
        out[ulong(r) * ulong(p.intermediate_size) + ulong(o)] = silu_f32(g_sum) * u_sum;
    }
}

// -----------------------------------------------------------------------------
// 19b. Vectorized Fused Gate + Up + SiLU*Mul (Q4G64 weights: 8 simdgroups/TG,
//      2x software-pipelined coalesced uint2 loads)
//      Grid: (ceil(intermediate_size / 8), rows, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_fused_gate_up_silu_q4_g64(
    device const float *x [[buffer(0)]],
    device const uint *gate_qs [[buffer(1)]],
    device const half2 *gate_sb [[buffer(2)]],
    device const uint *up_qs [[buffer(3)]],
    device const half2 *up_sb [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant GateUpQ4G64Params &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint r = tgid.y;
    if (r >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o = tgid.x * tgs.y + sg;
    if (o >= p.intermediate_size) {
        return;
    }

    uint u2_per_row = p.groups_per_row << 2;
    device const float4 *x4 = (device const float4 *)(x + ulong(r) * ulong(p.in_features));
    device const uint2 *gqs = ((device const uint2 *)gate_qs) + ulong(o) * ulong(u2_per_row);
    device const uint2 *uqs = ((device const uint2 *)up_qs) + ulong(o) * ulong(u2_per_row);
    device const half2 *gsb = gate_sb + ulong(o) * ulong(p.groups_per_row);
    device const half2 *usb = up_sb + ulong(o) * ulong(p.groups_per_row);

    float g_sum = 0.0f;
    float u_sum = 0.0f;

    uint v = lane;
    for (; v + 32u < u2_per_row; v += 64u) {
        uint v_b = v + 32u;
        uint xb_a = v << 2;
        uint xb_b = v_b << 2;
        float4 x0_a = x4[xb_a + 0u];
        float4 x1_a = x4[xb_a + 1u];
        float4 x2_a = x4[xb_a + 2u];
        float4 x3_a = x4[xb_a + 3u];
        float4 x0_b = x4[xb_b + 0u];
        float4 x1_b = x4[xb_b + 1u];
        float4 x2_b = x4[xb_b + 2u];
        float4 x3_b = x4[xb_b + 3u];

        uint g_a = v >> 2;
        uint g_b = v_b >> 2;
        uint2 gqw_a = gqs[v];
        uint2 gqw_b = gqs[v_b];
        uint2 uqw_a = uqs[v];
        uint2 uqw_b = uqs[v_b];
        half2 gsb_a = gsb[g_a];
        half2 gsb_b = gsb[g_b];
        half2 usb_a = usb[g_a];
        half2 usb_b = usb[g_b];

        float4 xs_a = (x0_a + x1_a) + (x2_a + x3_a);
        float xsum_a = (xs_a.x + xs_a.y) + (xs_a.z + xs_a.w);
        float4 xs_b = (x0_b + x1_b) + (x2_b + x3_b);
        float xsum_b = (xs_b.x + xs_b.y) + (xs_b.z + xs_b.w);

        float gd_a = q4_u32_dot(gqw_a.x, x0_a, x1_a) + q4_u32_dot(gqw_a.y, x2_a, x3_a);
        float gd_b = q4_u32_dot(gqw_b.x, x0_b, x1_b) + q4_u32_dot(gqw_b.y, x2_b, x3_b);
        g_sum = fma(gd_a, float(gsb_a.x), fma(xsum_a, float(gsb_a.y), g_sum));
        g_sum = fma(gd_b, float(gsb_b.x), fma(xsum_b, float(gsb_b.y), g_sum));

        float ud_a = q4_u32_dot(uqw_a.x, x0_a, x1_a) + q4_u32_dot(uqw_a.y, x2_a, x3_a);
        float ud_b = q4_u32_dot(uqw_b.x, x0_b, x1_b) + q4_u32_dot(uqw_b.y, x2_b, x3_b);
        u_sum = fma(ud_a, float(usb_a.x), fma(xsum_a, float(usb_a.y), u_sum));
        u_sum = fma(ud_b, float(usb_b.x), fma(xsum_b, float(usb_b.y), u_sum));
    }
    for (; v < u2_per_row; v += 32u) {
        uint xbase = v << 2;
        float4 x0 = x4[xbase + 0u];
        float4 x1 = x4[xbase + 1u];
        float4 x2 = x4[xbase + 2u];
        float4 x3 = x4[xbase + 3u];
        uint g = v >> 2;

        uint2 gqw = gqs[v];
        uint2 uqw = uqs[v];
        half2 gsbi = gsb[g];
        half2 usbi = usb[g];

        float4 xs = (x0 + x1) + (x2 + x3);
        float x_sum = (xs.x + xs.y) + (xs.z + xs.w);

        float gd = q4_u32_dot(gqw.x, x0, x1) + q4_u32_dot(gqw.y, x2, x3);
        g_sum = fma(gd, float(gsbi.x), fma(x_sum, float(gsbi.y), g_sum));

        float ud = q4_u32_dot(uqw.x, x0, x1) + q4_u32_dot(uqw.y, x2, x3);
        u_sum = fma(ud, float(usbi.x), fma(x_sum, float(usbi.y), u_sum));
    }

    g_sum = simd_sum(g_sum);
    u_sum = simd_sum(u_sum);

    if (lane == 0u) {
        out[ulong(r) * ulong(p.intermediate_size) + ulong(o)] = silu_f32(g_sum) * u_sum;
    }
}

// -----------------------------------------------------------------------------
// 20. Optional QK-RMSNorm + NeoX RoPE + F16 KV Cache Write
//     Grid: (num_q_heads + num_kv_heads, rows, 1), Threadgroup: (32, 1, 1)
// -----------------------------------------------------------------------------
kernel void siphon_rope_kv_write_f16(
    device float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *q_norm [[buffer(3)]],
    device const float *k_norm [[buffer(4)]],
    device half *k_cache [[buffer(5)]],
    device half *v_cache [[buffer(6)]],
    device const uint *slot_pos [[buffer(7)]],
    constant RopeKvParams &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint row = tgid.y;
    if (row >= p.rows || h >= p.num_q_heads + p.num_kv_heads) {
        return;
    }
    uint slot = slot_pos[row * 2u];
    uint pos = slot_pos[row * 2u + 1u];
    uint half_dim = p.head_dim >> 1;
    float log_theta = log(p.rope_theta);
    bool has_qk_norm = (p.flags & 1u) != 0u;
    float norm_bias = ((p.flags & 2u) != 0u) ? 1.0f : 0.0f;

    threadgroup float buf[256];

    if (h < p.num_q_heads) {
        ulong q_base = (ulong(row) * ulong(p.num_q_heads) + ulong(h)) * ulong(p.head_dim);
        float sum_sq = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float val = q[q_base + ulong(d)];
            buf[d] = val;
            sum_sq = fma(val, val, sum_sq);
        }
        if (has_qk_norm) {
            float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.head_dim) + p.rms_eps);
            for (uint d = lane; d < p.head_dim; d += 32u) {
                buf[d] = buf[d] * inv_rms * (norm_bias + q_norm[d]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = lane; i < half_dim; i += 32u) {
            float freq = exp(-log_theta * (2.0f * float(i)) / float(p.head_dim));
            float angle = float(pos) * freq;
            float sin_a = sin(angle);
            float cos_a = cos(angle);
            float x0 = buf[i];
            float x1 = buf[i + half_dim];
            q[q_base + ulong(i)] = x0 * cos_a - x1 * sin_a;
            q[q_base + ulong(i + half_dim)] = x0 * sin_a + x1 * cos_a;
        }
    } else {
        uint kvh = h - p.num_q_heads;
        ulong kv_in_base = (ulong(row) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim);
        float sum_sq = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float val = k[kv_in_base + ulong(d)];
            buf[d] = val;
            sum_sq = fma(val, val, sum_sq);
        }
        if (has_qk_norm) {
            float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.head_dim) + p.rms_eps);
            for (uint d = lane; d < p.head_dim; d += 32u) {
                buf[d] = buf[d] * inv_rms * (norm_bias + k_norm[d]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        ulong cache_base =
            (((ulong(slot) * ulong(p.num_layers) + ulong(p.layer_idx)) * ulong(p.num_kv_heads) +
              ulong(kvh)) *
                 ulong(p.capacity) +
             ulong(pos)) *
            ulong(p.head_dim);

        for (uint i = lane; i < half_dim; i += 32u) {
            float freq = exp(-log_theta * (2.0f * float(i)) / float(p.head_dim));
            float angle = float(pos) * freq;
            float sin_a = sin(angle);
            float cos_a = cos(angle);
            float x0 = buf[i];
            float x1 = buf[i + half_dim];
            k_cache[cache_base + ulong(i)] = half(x0 * cos_a - x1 * sin_a);
            k_cache[cache_base + ulong(i + half_dim)] = half(x0 * sin_a + x1 * cos_a);
        }
        for (uint d = lane; d < p.head_dim; d += 32u) {
            v_cache[cache_base + ulong(d)] = half(v[kv_in_base + ulong(d)]);
        }
    }
}

// -----------------------------------------------------------------------------
// 21. Single-Pass Online-Softmax GQA Attention over F16 KV Cache (8 simdgroups/head)
//     Grid: (num_q_heads, rows, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_gqa_decode_attn_f16(
    device const float *q [[buffer(0)]],
    device const half *k_cache [[buffer(1)]],
    device const half *v_cache [[buffer(2)]],
    device const uint *slot_pos [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant GqaDecodeParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint qh = tgid.x;
    uint row = tgid.y;
    if (qh >= p.num_q_heads || row >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;

    uint slot = slot_pos[row * 2u];
    uint pos = slot_pos[row * 2u + 1u];
    uint kv_len = pos + 1u;
    uint group_size = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / group_size;
    float scale = rsqrt(float(p.head_dim));

    device const float *q_vec = q + (ulong(row) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim);
    device float *o_vec = out + (ulong(row) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim);

    ulong kv_head_base =
        ((ulong(slot) * ulong(p.num_layers) + ulong(p.layer_idx)) * ulong(p.num_kv_heads) +
         ulong(kvh)) *
        ulong(p.capacity) * ulong(p.head_dim);

    threadgroup float tg_max[8];
    threadgroup float tg_denom[8];
    threadgroup float tg_acc[8][256];

    float max_score = -FLT_MAX;
    float denom = 0.0f;

    if ((p.head_dim & 3u) == 0u && p.head_dim <= 128u) {
        // Specialized zero-spill register fast path for head_dim <= 128 (covers 64, 96, 128).
        uint vec_n = p.head_dim >> 2;
        bool active_lane = (lane < vec_n);
        device const float4 *q4 = (device const float4 *)q_vec;
        float4 q0 = active_lane ? q4[lane] : float4(0.0f);
        float4 a0 = float4(0.0f);

        for (uint k_pos = sg; k_pos < kv_len; k_pos += 8u) {
            ulong kv_off = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
            device const half4 *k4 = (device const half4 *)(k_cache + kv_off);
            device const half4 *v4 = (device const half4 *)(v_cache + kv_off);

            float4 kv = active_lane ? float4(k4[lane]) : float4(0.0f);
            float4 vv = active_lane ? float4(v4[lane]) : float4(0.0f);
            float score = simd_sum(dot(q0, kv)) * scale;

            float new_max = max(max_score, score);
            float alpha = (denom == 0.0f) ? 0.0f : exp(max_score - new_max);
            float prob = exp(score - new_max);
            denom = denom * alpha + prob;
            max_score = new_max;
            a0 = a0 * alpha + prob * vv;
        }

        if (active_lane) {
            uint d0 = lane << 2;
            tg_acc[sg][d0 + 0u] = a0.x;
            tg_acc[sg][d0 + 1u] = a0.y;
            tg_acc[sg][d0 + 2u] = a0.z;
            tg_acc[sg][d0 + 3u] = a0.w;
        }
    } else if ((p.head_dim & 3u) == 0u) {
        // Zero-spill register fast path for 128 < head_dim <= 256 (e.g. Gemma head_dim=256).
        uint vec_n = p.head_dim >> 2;
        bool lane1_active = (lane + 32u < vec_n);
        device const float4 *q4 = (device const float4 *)q_vec;
        float4 q0 = q4[lane];
        float4 q1 = lane1_active ? q4[lane + 32u] : float4(0.0f);
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);

        for (uint k_pos = sg; k_pos < kv_len; k_pos += 8u) {
            ulong kv_off = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
            device const half4 *k4 = (device const half4 *)(k_cache + kv_off);
            device const half4 *v4 = (device const half4 *)(v_cache + kv_off);

            float4 kv0 = float4(k4[lane]);
            float4 kv1 = lane1_active ? float4(k4[lane + 32u]) : float4(0.0f);
            float4 vv0 = float4(v4[lane]);
            float4 vv1 = lane1_active ? float4(v4[lane + 32u]) : float4(0.0f);
            float score = simd_sum(dot(q0, kv0) + dot(q1, kv1)) * scale;

            float new_max = max(max_score, score);
            float alpha = (denom == 0.0f) ? 0.0f : exp(max_score - new_max);
            float prob = exp(score - new_max);
            denom = denom * alpha + prob;
            max_score = new_max;
            a0 = a0 * alpha + prob * vv0;
            a1 = a1 * alpha + prob * vv1;
        }

        uint d0 = lane << 2;
        tg_acc[sg][d0 + 0u] = a0.x;
        tg_acc[sg][d0 + 1u] = a0.y;
        tg_acc[sg][d0 + 2u] = a0.z;
        tg_acc[sg][d0 + 3u] = a0.w;
        if (lane1_active) {
            uint d1 = (lane + 32u) << 2;
            tg_acc[sg][d1 + 0u] = a1.x;
            tg_acc[sg][d1 + 1u] = a1.y;
            tg_acc[sg][d1 + 2u] = a1.z;
            tg_acc[sg][d1 + 3u] = a1.w;
        }
    } else {
        uint n_iters = (p.head_dim + 31u) >> 5;
        float q_reg[8];
        float acc[8];
        for (uint j = 0u; j < n_iters; j++) {
            uint d = lane + j * 32u;
            q_reg[j] = (d < p.head_dim) ? q_vec[d] : 0.0f;
            acc[j] = 0.0f;
        }

        for (uint k_pos = sg; k_pos < kv_len; k_pos += 8u) {
            ulong kv_off = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
            device const half *k_vec = k_cache + kv_off;
            device const half *v_vec = v_cache + kv_off;

            float dot_val = 0.0f;
            for (uint j = 0u; j < n_iters; j++) {
                uint d = lane + j * 32u;
                if (d < p.head_dim) {
                    dot_val = fma(q_reg[j], float(k_vec[d]), dot_val);
                }
            }
            float score = simd_sum(dot_val) * scale;
            float new_max = max(max_score, score);
            float alpha = (denom == 0.0f) ? 0.0f : exp(max_score - new_max);
            float prob = exp(score - new_max);
            denom = denom * alpha + prob;
            max_score = new_max;

            for (uint j = 0u; j < n_iters; j++) {
                uint d = lane + j * 32u;
                if (d < p.head_dim) {
                    acc[j] = acc[j] * alpha + prob * float(v_vec[d]);
                }
            }
        }

        for (uint j = 0u; j < n_iters; j++) {
            uint d = lane + j * 32u;
            if (d < p.head_dim) {
                tg_acc[sg][d] = acc[j];
            }
        }
    }

    if (lane == 0u) {
        tg_max[sg] = max_score;
        tg_denom[sg] = denom;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        float g_max = -FLT_MAX;
        for (uint s = 0u; s < 8u; s++) {
            if (tg_denom[s] > 0.0f) {
                g_max = max(g_max, tg_max[s]);
            }
        }
        float g_denom = 0.0f;
        for (uint s = 0u; s < 8u; s++) {
            float w_s = (tg_denom[s] > 0.0f) ? exp(tg_max[s] - g_max) : 0.0f;
            g_denom += tg_denom[s] * w_s;
            tg_max[s] = w_s;
        }
        tg_denom[0] = (g_denom > 0.0f) ? (1.0f / g_denom) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_denom = tg_denom[0];
    uint flat_tid = sg * 32u + lane;
    for (uint d = flat_tid; d < p.head_dim; d += 256u) {
        float sum = 0.0f;
        for (uint s = 0u; s < 8u; s++) {
            sum = fma(tg_acc[s][d], tg_max[s], sum);
        }
        o_vec[d] = sum * inv_denom;
    }
}

// =============================================================================
// 22. 2-Stage FlashDecoding Split-KV Decode Attention (Long-Context ctx >= 256)
// =============================================================================
// Stage 1: Grid = (num_q_heads, num_splits, rows), Threadgroup = (32, 1, 1)
// Zero threadgroup memory / zero barriers in Stage 1 for maximum M5 Max occupancy.
kernel void siphon_gqa_decode_splitkv_part_f16(
    device const float *q [[buffer(0)]],
    device const half *k_cache [[buffer(1)]],
    device const half *v_cache [[buffer(2)]],
    device const uint *slot_pos [[buffer(3)]],
    device float *partial_out [[buffer(4)]],
    device float2 *partial_lse [[buffer(5)]],
    constant GqaSplitKvParams &p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint split_idx = tgid.y;
    uint row = tgid.z;
    if (qh >= p.num_q_heads || split_idx >= p.num_splits || row >= p.rows) {
        return;
    }

    uint slot = slot_pos[row * 2u];
    uint pos = slot_pos[row * 2u + 1u];
    uint kv_len = pos + 1u;

    uint chunk = (kv_len + p.num_splits - 1u) / p.num_splits;
    uint k_start = split_idx * chunk;
    uint k_end = min(k_start + chunk, kv_len);

    ulong split_flat =
        (ulong(row) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.num_splits) + ulong(split_idx);
    device float *p_out = partial_out + split_flat * ulong(p.head_dim);

    if (k_start >= k_end) {
        if (lane == 0u) {
            partial_lse[split_flat] = float2(-FLT_MAX, 0.0f);
        }
        return;
    }

    uint group_size = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / group_size;
    float scale = rsqrt(float(p.head_dim));

    device const float *q_vec =
        q + (ulong(row) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim);
    ulong kv_head_base =
        ((ulong(slot) * ulong(p.num_layers) + ulong(p.layer_idx)) * ulong(p.num_kv_heads) +
         ulong(kvh)) *
        ulong(p.capacity) * ulong(p.head_dim);

    float max_score = -FLT_MAX;
    float denom = 0.0f;

    if ((p.head_dim & 3u) == 0u && p.head_dim <= 128u) {
        uint vec_n = p.head_dim >> 2;
        bool active_lane = (lane < vec_n);
        device const float4 *q4 = (device const float4 *)q_vec;
        float4 q0 = active_lane ? q4[lane] : float4(0.0f);
        float4 a0 = float4(0.0f);

        uint k_pos = k_start;
        for (; k_pos + 1u < k_end; k_pos += 2u) {
            ulong off0 = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
            ulong off1 = off0 + ulong(p.head_dim);
            float4 kv0 = active_lane ? float4(((device const half4 *)(k_cache + off0))[lane]) : float4(0.0f);
            float4 kv1 = active_lane ? float4(((device const half4 *)(k_cache + off1))[lane]) : float4(0.0f);
            float4 vv0 = active_lane ? float4(((device const half4 *)(v_cache + off0))[lane]) : float4(0.0f);
            float4 vv1 = active_lane ? float4(((device const half4 *)(v_cache + off1))[lane]) : float4(0.0f);

            float s0 = simd_sum(dot(q0, kv0)) * scale;
            float s1 = simd_sum(dot(q0, kv1)) * scale;

            float pair_max = max(s0, s1);
            float new_max = max(max_score, pair_max);
            float alpha = (denom == 0.0f) ? 0.0f : exp(max_score - new_max);
            float prob0 = exp(s0 - new_max);
            float prob1 = exp(s1 - new_max);
            denom = denom * alpha + prob0 + prob1;
            max_score = new_max;
            a0 = a0 * alpha + prob0 * vv0 + prob1 * vv1;
        }
        if (k_pos < k_end) {
            ulong off0 = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
            float4 kv0 = active_lane ? float4(((device const half4 *)(k_cache + off0))[lane]) : float4(0.0f);
            float4 vv0 = active_lane ? float4(((device const half4 *)(v_cache + off0))[lane]) : float4(0.0f);
            float s0 = simd_sum(dot(q0, kv0)) * scale;
            float new_max = max(max_score, s0);
            float alpha = (denom == 0.0f) ? 0.0f : exp(max_score - new_max);
            float prob0 = exp(s0 - new_max);
            denom = denom * alpha + prob0;
            max_score = new_max;
            a0 = a0 * alpha + prob0 * vv0;
        }

        if (active_lane) {
            ((device float4 *)p_out)[lane] = a0;
        }
    } else if ((p.head_dim & 3u) == 0u) {
        uint vec_n = p.head_dim >> 2;
        bool lane1_active = (lane + 32u < vec_n);
        device const float4 *q4 = (device const float4 *)q_vec;
        float4 q0 = q4[lane];
        float4 q1 = lane1_active ? q4[lane + 32u] : float4(0.0f);
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);

        for (uint k_pos = k_start; k_pos < k_end; k_pos++) {
            ulong kv_off = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
            device const half4 *k4 = (device const half4 *)(k_cache + kv_off);
            device const half4 *v4 = (device const half4 *)(v_cache + kv_off);
            float4 kv0 = float4(k4[lane]);
            float4 kv1 = lane1_active ? float4(k4[lane + 32u]) : float4(0.0f);
            float4 vv0 = float4(v4[lane]);
            float4 vv1 = lane1_active ? float4(v4[lane + 32u]) : float4(0.0f);
            float s = simd_sum(dot(q0, kv0) + dot(q1, kv1)) * scale;

            float new_max = max(max_score, s);
            float alpha = (denom == 0.0f) ? 0.0f : exp(max_score - new_max);
            float prob = exp(s - new_max);
            denom = denom * alpha + prob;
            max_score = new_max;
            a0 = a0 * alpha + prob * vv0;
            a1 = a1 * alpha + prob * vv1;
        }

        device float4 *p_out4 = (device float4 *)p_out;
        p_out4[lane] = a0;
        if (lane1_active) {
            p_out4[lane + 32u] = a1;
        }
    } else {
        uint n_iters = (p.head_dim + 31u) >> 5;
        float q_reg[8];
        float acc[8];
        for (uint j = 0u; j < n_iters; j++) {
            uint d = lane + j * 32u;
            q_reg[j] = (d < p.head_dim) ? q_vec[d] : 0.0f;
            acc[j] = 0.0f;
        }
        for (uint k_pos = k_start; k_pos < k_end; k_pos++) {
            ulong kv_off = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
            device const half *k_vec = k_cache + kv_off;
            device const half *v_vec = v_cache + kv_off;
            float dot_val = 0.0f;
            for (uint j = 0u; j < n_iters; j++) {
                uint d = lane + j * 32u;
                if (d < p.head_dim) {
                    dot_val = fma(q_reg[j], float(k_vec[d]), dot_val);
                }
            }
            float s = simd_sum(dot_val) * scale;
            float new_max = max(max_score, s);
            float alpha = (denom == 0.0f) ? 0.0f : exp(max_score - new_max);
            float prob = exp(s - new_max);
            denom = denom * alpha + prob;
            max_score = new_max;
            for (uint j = 0u; j < n_iters; j++) {
                uint d = lane + j * 32u;
                if (d < p.head_dim) {
                    acc[j] = acc[j] * alpha + prob * float(v_vec[d]);
                }
            }
        }
        for (uint j = 0u; j < n_iters; j++) {
            uint d = lane + j * 32u;
            if (d < p.head_dim) {
                p_out[d] = acc[j];
            }
        }
    }

    if (lane == 0u) {
        partial_lse[split_flat] = float2(max_score, denom);
    }
}

// Stage 1 (GQA-4 Fast Path): 1 simdgroup handles ALL 4 Q heads sharing 1 KV head!
// Reads K and V cache lines ONCE from DRAM into registers (4x less KV traffic, zero L2 thrash!).
// Grid = (num_kv_heads, num_splits, rows), Threadgroup = (32, 1, 1)
kernel void siphon_gqa_decode_splitkv_gqa4_part_f16(
    device const float *q [[buffer(0)]],
    device const half *k_cache [[buffer(1)]],
    device const half *v_cache [[buffer(2)]],
    device const uint *slot_pos [[buffer(3)]],
    device float *partial_out [[buffer(4)]],
    device float2 *partial_lse [[buffer(5)]],
    constant GqaSplitKvParams &p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint kvh = tgid.x;
    uint split_idx = tgid.y;
    uint row = tgid.z;
    if (kvh >= p.num_kv_heads || split_idx >= p.num_splits || row >= p.rows) {
        return;
    }

    uint slot = slot_pos[row * 2u];
    uint pos = slot_pos[row * 2u + 1u];
    uint kv_len = pos + 1u;

    uint chunk = (kv_len + p.num_splits - 1u) / p.num_splits;
    uint k_start = split_idx * chunk;
    uint k_end = min(k_start + chunk, kv_len);

    uint qh0 = kvh * 4u;
    ulong sf0 = (ulong(row) * ulong(p.num_q_heads) + ulong(qh0 + 0u)) * ulong(p.num_splits) + ulong(split_idx);
    ulong sf1 = (ulong(row) * ulong(p.num_q_heads) + ulong(qh0 + 1u)) * ulong(p.num_splits) + ulong(split_idx);
    ulong sf2 = (ulong(row) * ulong(p.num_q_heads) + ulong(qh0 + 2u)) * ulong(p.num_splits) + ulong(split_idx);
    ulong sf3 = (ulong(row) * ulong(p.num_q_heads) + ulong(qh0 + 3u)) * ulong(p.num_splits) + ulong(split_idx);

    if (k_start >= k_end) {
        if (lane == 0u) {
            partial_lse[sf0] = float2(-FLT_MAX, 0.0f);
            partial_lse[sf1] = float2(-FLT_MAX, 0.0f);
            partial_lse[sf2] = float2(-FLT_MAX, 0.0f);
            partial_lse[sf3] = float2(-FLT_MAX, 0.0f);
        }
        return;
    }

    uint vec_n = p.head_dim >> 2;
    bool active_lane = (lane < vec_n);
    float scale = rsqrt(float(p.head_dim));

    ulong q_base = (ulong(row) * ulong(p.num_q_heads) + ulong(qh0)) * ulong(p.head_dim);
    float4 q0 = active_lane ? ((device const float4 *)(q + q_base + 0u * ulong(p.head_dim)))[lane] : float4(0.0f);
    float4 q1 = active_lane ? ((device const float4 *)(q + q_base + 1u * ulong(p.head_dim)))[lane] : float4(0.0f);
    float4 q2 = active_lane ? ((device const float4 *)(q + q_base + 2u * ulong(p.head_dim)))[lane] : float4(0.0f);
    float4 q3 = active_lane ? ((device const float4 *)(q + q_base + 3u * ulong(p.head_dim)))[lane] : float4(0.0f);

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float m0 = -FLT_MAX, m1 = -FLT_MAX, m2 = -FLT_MAX, m3 = -FLT_MAX;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    ulong kv_head_base =
        ((ulong(slot) * ulong(p.num_layers) + ulong(p.layer_idx)) * ulong(p.num_kv_heads) +
         ulong(kvh)) *
        ulong(p.capacity) * ulong(p.head_dim);

    uint k_pos = k_start;
    for (; k_pos + 1u < k_end; k_pos += 2u) {
        ulong off_a = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
        ulong off_b = off_a + ulong(p.head_dim);
        float4 kv_a = active_lane ? float4(((device const half4 *)(k_cache + off_a))[lane]) : float4(0.0f);
        float4 kv_b = active_lane ? float4(((device const half4 *)(k_cache + off_b))[lane]) : float4(0.0f);
        float4 vv_a = active_lane ? float4(((device const half4 *)(v_cache + off_a))[lane]) : float4(0.0f);
        float4 vv_b = active_lane ? float4(((device const half4 *)(v_cache + off_b))[lane]) : float4(0.0f);

        // Head 0
        {
            float sa = simd_sum(dot(q0, kv_a)) * scale;
            float sb = simd_sum(dot(q0, kv_b)) * scale;
            float nm = max(m0, max(sa, sb));
            float al = (d0 == 0.0f) ? 0.0f : exp(m0 - nm);
            float pa = exp(sa - nm);
            float pb = exp(sb - nm);
            d0 = d0 * al + pa + pb;
            m0 = nm;
            a0 = a0 * al + pa * vv_a + pb * vv_b;
        }
        // Head 1
        {
            float sa = simd_sum(dot(q1, kv_a)) * scale;
            float sb = simd_sum(dot(q1, kv_b)) * scale;
            float nm = max(m1, max(sa, sb));
            float al = (d1 == 0.0f) ? 0.0f : exp(m1 - nm);
            float pa = exp(sa - nm);
            float pb = exp(sb - nm);
            d1 = d1 * al + pa + pb;
            m1 = nm;
            a1 = a1 * al + pa * vv_a + pb * vv_b;
        }
        // Head 2
        {
            float sa = simd_sum(dot(q2, kv_a)) * scale;
            float sb = simd_sum(dot(q2, kv_b)) * scale;
            float nm = max(m2, max(sa, sb));
            float al = (d2 == 0.0f) ? 0.0f : exp(m2 - nm);
            float pa = exp(sa - nm);
            float pb = exp(sb - nm);
            d2 = d2 * al + pa + pb;
            m2 = nm;
            a2 = a2 * al + pa * vv_a + pb * vv_b;
        }
        // Head 3
        {
            float sa = simd_sum(dot(q3, kv_a)) * scale;
            float sb = simd_sum(dot(q3, kv_b)) * scale;
            float nm = max(m3, max(sa, sb));
            float al = (d3 == 0.0f) ? 0.0f : exp(m3 - nm);
            float pa = exp(sa - nm);
            float pb = exp(sb - nm);
            d3 = d3 * al + pa + pb;
            m3 = nm;
            a3 = a3 * al + pa * vv_a + pb * vv_b;
        }
    }
    if (k_pos < k_end) {
        ulong off_a = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
        float4 kv_a = active_lane ? float4(((device const half4 *)(k_cache + off_a))[lane]) : float4(0.0f);
        float4 vv_a = active_lane ? float4(((device const half4 *)(v_cache + off_a))[lane]) : float4(0.0f);

        {
            float sa = simd_sum(dot(q0, kv_a)) * scale;
            float nm = max(m0, sa);
            float al = (d0 == 0.0f) ? 0.0f : exp(m0 - nm);
            float pa = exp(sa - nm);
            d0 = d0 * al + pa;
            m0 = nm;
            a0 = a0 * al + pa * vv_a;
        }
        {
            float sa = simd_sum(dot(q1, kv_a)) * scale;
            float nm = max(m1, sa);
            float al = (d1 == 0.0f) ? 0.0f : exp(m1 - nm);
            float pa = exp(sa - nm);
            d1 = d1 * al + pa;
            m1 = nm;
            a1 = a1 * al + pa * vv_a;
        }
        {
            float sa = simd_sum(dot(q2, kv_a)) * scale;
            float nm = max(m2, sa);
            float al = (d2 == 0.0f) ? 0.0f : exp(m2 - nm);
            float pa = exp(sa - nm);
            d2 = d2 * al + pa;
            m2 = nm;
            a2 = a2 * al + pa * vv_a;
        }
        {
            float sa = simd_sum(dot(q3, kv_a)) * scale;
            float nm = max(m3, sa);
            float al = (d3 == 0.0f) ? 0.0f : exp(m3 - nm);
            float pa = exp(sa - nm);
            d3 = d3 * al + pa;
            m3 = nm;
            a3 = a3 * al + pa * vv_a;
        }
    }

    if (active_lane) {
        ((device float4 *)(partial_out + sf0 * ulong(p.head_dim)))[lane] = a0;
        ((device float4 *)(partial_out + sf1 * ulong(p.head_dim)))[lane] = a1;
        ((device float4 *)(partial_out + sf2 * ulong(p.head_dim)))[lane] = a2;
        ((device float4 *)(partial_out + sf3 * ulong(p.head_dim)))[lane] = a3;
    }
    if (lane == 0u) {
        partial_lse[sf0] = float2(m0, d0);
        partial_lse[sf1] = float2(m1, d1);
        partial_lse[sf2] = float2(m2, d2);
        partial_lse[sf3] = float2(m3, d3);
    }
}

// Stage 2: Log-Sum-Exp reduction across `num_splits` (up to 64 splits)
// Grid = (num_q_heads, rows, 1), Threadgroup = (32, 1, 1)
kernel void siphon_gqa_decode_splitkv_reduce_f32(
    device const float *partial_out [[buffer(0)]],
    device const float2 *partial_lse [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant GqaSplitKvParams &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint row = tgid.y;
    if (qh >= p.num_q_heads || row >= p.rows) {
        return;
    }

    ulong head_flat = ulong(row) * ulong(p.num_q_heads) + ulong(qh);
    device const float2 *lse = partial_lse + head_flat * ulong(p.num_splits);
    device const float *p_base = partial_out + head_flat * ulong(p.num_splits) * ulong(p.head_dim);
    device float *o_vec = out + head_flat * ulong(p.head_dim);

    float local_max = -FLT_MAX;
    for (uint s = lane; s < p.num_splits; s += 32u) {
        float2 md = lse[s];
        if (md.y > 0.0f) {
            local_max = max(local_max, md.x);
        }
    }
    float g_max = simd_max(local_max);

    threadgroup float tg_w[64];
    float local_denom = 0.0f;
    for (uint s = lane; s < p.num_splits; s += 32u) {
        float2 md = lse[s];
        float w = (md.y > 0.0f) ? exp(md.x - g_max) : 0.0f;
        tg_w[s] = w;
        local_denom += md.y * w;
    }
    float g_denom = simd_sum(local_denom);
    float inv_denom = (g_denom > 0.0f) ? (1.0f / g_denom) : 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if ((p.head_dim & 3u) == 0u && p.head_dim <= 128u) {
        uint vec_n = p.head_dim >> 2;
        if (lane < vec_n) {
            float4 acc = float4(0.0f);
            device const float4 *p4 = (device const float4 *)p_base;
            for (uint s = 0u; s < p.num_splits; s++) {
                float w = tg_w[s];
                if (w > 0.0f) {
                    acc = fma(p4[s * vec_n + lane], w, acc);
                }
            }
            ((device float4 *)o_vec)[lane] = acc * inv_denom;
        }
    } else if ((p.head_dim & 3u) == 0u) {
        uint vec_n = p.head_dim >> 2;
        device const float4 *p4 = (device const float4 *)p_base;
        device float4 *o4 = (device float4 *)o_vec;
        for (uint d4 = lane; d4 < vec_n; d4 += 32u) {
            float4 acc = float4(0.0f);
            for (uint s = 0u; s < p.num_splits; s++) {
                float w = tg_w[s];
                if (w > 0.0f) {
                    acc = fma(p4[s * vec_n + d4], w, acc);
                }
            }
            o4[d4] = acc * inv_denom;
        }
    } else {
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float acc = 0.0f;
            for (uint s = 0u; s < p.num_splits; s++) {
                float w = tg_w[s];
                if (w > 0.0f) {
                    acc = fma(p_base[ulong(s) * ulong(p.head_dim) + ulong(d)], w, acc);
                }
            }
            o_vec[d] = acc * inv_denom;
        }
    }
}

// =============================================================================
// 23. Batched Prefill Kernels (Embed, RMSNorm, RoPE+KV, Causal GQA, Tiled GEMM)
// =============================================================================

// 23a. Vectorized Batched F16 Token Embedding Lookup -> F32
//      Grid: (ceil(hidden_size / 256), rows, 1), Threadgroup: (256, 1, 1)
kernel void siphon_embed_batch_f16_to_f32(
    device const uint *tokens [[buffer(0)]],
    device const half *weight [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant EmbedF16Params &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint r = tgid.y;
    if (r >= p.rows) {
        return;
    }
    uint tok = tokens[r];
    if ((p.hidden_size & 3u) == 0u) {
        uint vec_n = p.hidden_size >> 2;
        uint v_idx = tgid.x * 256u + tid;
        if (v_idx < vec_n) {
            device float4 *o4 = (device float4 *)(out + ulong(r) * ulong(p.hidden_size));
            if (tok < p.vocab_size) {
                device const half4 *w4 =
                    (device const half4 *)(weight + ulong(tok) * ulong(p.hidden_size));
                o4[v_idx] = float4(w4[v_idx]) * p.scale;
            } else {
                o4[v_idx] = float4(0.0f);
            }
        }
    } else {
        uint c = tgid.x * 256u + tid;
        if (c < p.hidden_size) {
            float v = (tok < p.vocab_size)
                          ? (float(weight[ulong(tok) * ulong(p.hidden_size) + ulong(c)]) * p.scale)
                          : 0.0f;
            out[ulong(r) * ulong(p.hidden_size) + ulong(c)] = v;
        }
    }
}

// 23b. Batched RMSNorm (Grid: (rows, 1, 1), Threadgroup: (256, 1, 1))
kernel void siphon_rmsnorm_batch_f32(
    device const float *x [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant RmsNormParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) {
        return;
    }
    device const float *x_row = x + ulong(row) * ulong(p.cols);
    device float *o_row = out + ulong(row) * ulong(p.cols);

    threadgroup float sg_sums[8];
    float sum_sq = 0.0f;
    if ((p.cols & 3u) == 0u && p.cols <= 6144u) {
        uint vec_n = p.cols >> 2;
        device const float4 *x4 = (device const float4 *)x_row;
        float4 x_reg[6];
        float4 acc = float4(0.0f);
        uint count = 0u;
        for (uint i = tid; i < vec_n; i += 256u) {
            float4 v = x4[i];
            x_reg[count++] = v;
            acc = fma(v, v, acc);
        }
        sum_sq = (acc.x + acc.y) + (acc.z + acc.w);

        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) {
            sg_sums[sg] = sum_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float total_sq = (lane < 8u) ? sg_sums[lane] : 0.0f;
            total_sq = simd_sum(total_sq);
            if (lane == 0u) {
                sg_sums[0] = rsqrt(total_sq / float(p.cols) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = sg_sums[0];

        device const float4 *w4 = (device const float4 *)weight;
        device float4 *o4 = (device float4 *)o_row;
        float4 bias = (p.one_plus_weight != 0u) ? float4(1.0f) : float4(0.0f);
        uint j = 0u;
        for (uint i = tid; i < vec_n; i += 256u) {
            o4[i] = x_reg[j++] * inv_rms * (bias + w4[i]);
        }
        return;
    }
    if ((p.cols & 3u) == 0u) {
        uint vec_n = p.cols >> 2;
        device const float4 *x4 = (device const float4 *)x_row;
        float4 acc = float4(0.0f);
        for (uint i = tid; i < vec_n; i += 256u) {
            float4 v = x4[i];
            acc += v * v;
        }
        sum_sq = (acc.x + acc.y) + (acc.z + acc.w);
    } else {
        for (uint c = tid; c < p.cols; c += 256u) {
            float v = x_row[c];
            sum_sq += v * v;
        }
    }

    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) {
        sg_sums[sg] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float total_sq = (lane < 8u) ? sg_sums[lane] : 0.0f;
        total_sq = simd_sum(total_sq);
        if (lane == 0u) {
            sg_sums[0] = rsqrt(total_sq / float(p.cols) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    if ((p.cols & 3u) == 0u) {
        uint vec_n = p.cols >> 2;
        device const float4 *x4 = (device const float4 *)x_row;
        device const float4 *w4 = (device const float4 *)weight;
        device float4 *o4 = (device float4 *)o_row;
        float4 bias = (p.one_plus_weight != 0u) ? float4(1.0f) : float4(0.0f);
        for (uint i = tid; i < vec_n; i += 256u) {
            o4[i] = x4[i] * inv_rms * (bias + w4[i]);
        }
    } else {
        float bias = (p.one_plus_weight != 0u) ? 1.0f : 0.0f;
        for (uint c = tid; c < p.cols; c += 256u) {
            o_row[c] = x_row[c] * inv_rms * (bias + weight[c]);
        }
    }
}

// 23c. Batched Fused Residual Add + RMSNorm (updates residual in-place & writes normalized out)
//      Grid: (rows, 1, 1), Threadgroup: (256, 1, 1)
kernel void siphon_fused_add_rmsnorm_batch_f32(
    device float *h [[buffer(0)]],
    device const float *delta [[buffer(1)]],
    device const float *weight [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant RmsNormParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) {
        return;
    }
    device float *h_row = h + ulong(row) * ulong(p.cols);
    device const float *d_row = delta + ulong(row) * ulong(p.cols);
    device float *o_row = out + ulong(row) * ulong(p.cols);

    float sum_sq = 0.0f;
    if ((p.cols & 3u) == 0u) {
        uint vec_n = p.cols >> 2;
        device float4 *h4 = (device float4 *)h_row;
        device const float4 *d4 = (device const float4 *)d_row;
        float4 acc = float4(0.0f);
        for (uint i = tid; i < vec_n; i += 256u) {
            float4 s = h4[i] + d4[i];
            h4[i] = s;
            acc += s * s;
        }
        sum_sq = (acc.x + acc.y) + (acc.z + acc.w);
    } else {
        for (uint c = tid; c < p.cols; c += 256u) {
            float s = h_row[c] + d_row[c];
            h_row[c] = s;
            sum_sq += s * s;
        }
    }

    sum_sq = simd_sum(sum_sq);
    threadgroup float sg_sums[8];
    if (lane == 0u) {
        sg_sums[sg] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float total_sq = (lane < 8u) ? sg_sums[lane] : 0.0f;
        total_sq = simd_sum(total_sq);
        if (lane == 0u) {
            sg_sums[0] = rsqrt(total_sq / float(p.cols) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    if ((p.cols & 3u) == 0u) {
        uint vec_n = p.cols >> 2;
        device const float4 *h4 = (device const float4 *)h_row;
        device const float4 *w4 = (device const float4 *)weight;
        device float4 *o4 = (device float4 *)o_row;
        float4 bias = (p.one_plus_weight != 0u) ? float4(1.0f) : float4(0.0f);
        for (uint i = tid; i < vec_n; i += 256u) {
            o4[i] = h4[i] * inv_rms * (bias + w4[i]);
        }
    } else {
        float bias = (p.one_plus_weight != 0u) ? 1.0f : 0.0f;
        for (uint c = tid; c < p.cols; c += 256u) {
            o_row[c] = h_row[c] * inv_rms * (bias + weight[c]);
        }
    }
}

// 23d. Batched QK-RMSNorm + NeoX RoPE + F16 KV Cache Write (using sincos)
//      Grid: (num_q_heads + num_kv_heads, rows, 1), Threadgroup: (32, 1, 1)
kernel void siphon_rope_kv_write_batch_f16(
    device float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *q_norm [[buffer(3)]],
    device const float *k_norm [[buffer(4)]],
    device half *k_cache [[buffer(5)]],
    device half *v_cache [[buffer(6)]],
    device const uint *slot_pos [[buffer(7)]],
    constant RopeKvParams &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint row = tgid.y;
    if (row >= p.rows || h >= p.num_q_heads + p.num_kv_heads) {
        return;
    }
    uint slot = slot_pos[row * 2u];
    uint pos = slot_pos[row * 2u + 1u];
    uint half_dim = p.head_dim >> 1;
    float log_theta = log(p.rope_theta);
    bool has_qk_norm = (p.flags & 1u) != 0u;
    float norm_bias = ((p.flags & 2u) != 0u) ? 1.0f : 0.0f;

    threadgroup float buf[256];

    if (h < p.num_q_heads) {
        ulong q_base = (ulong(row) * ulong(p.num_q_heads) + ulong(h)) * ulong(p.head_dim);
        float sum_sq = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float val = q[q_base + ulong(d)];
            buf[d] = val;
            sum_sq = fma(val, val, sum_sq);
        }
        if (has_qk_norm) {
            float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.head_dim) + p.rms_eps);
            for (uint d = lane; d < p.head_dim; d += 32u) {
                buf[d] = buf[d] * inv_rms * (norm_bias + q_norm[d]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = lane; i < half_dim; i += 32u) {
            float freq = exp(-log_theta * (2.0f * float(i)) / float(p.head_dim));
            float angle = float(pos) * freq;
            float cos_a;
            float sin_a = sincos(angle, cos_a);
            float x0 = buf[i];
            float x1 = buf[i + half_dim];
            q[q_base + ulong(i)] = x0 * cos_a - x1 * sin_a;
            q[q_base + ulong(i + half_dim)] = x0 * sin_a + x1 * cos_a;
        }
    } else {
        uint kvh = h - p.num_q_heads;
        ulong kv_in_base = (ulong(row) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim);
        float sum_sq = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float val = k[kv_in_base + ulong(d)];
            buf[d] = val;
            sum_sq = fma(val, val, sum_sq);
        }
        if (has_qk_norm) {
            float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.head_dim) + p.rms_eps);
            for (uint d = lane; d < p.head_dim; d += 32u) {
                buf[d] = buf[d] * inv_rms * (norm_bias + k_norm[d]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        ulong cache_base =
            (((ulong(slot) * ulong(p.num_layers) + ulong(p.layer_idx)) * ulong(p.num_kv_heads) +
              ulong(kvh)) *
                 ulong(p.capacity) +
             ulong(pos)) *
            ulong(p.head_dim);

        for (uint i = lane; i < half_dim; i += 32u) {
            float freq = exp(-log_theta * (2.0f * float(i)) / float(p.head_dim));
            float angle = float(pos) * freq;
            float cos_a;
            float sin_a = sincos(angle, cos_a);
            float x0 = buf[i];
            float x1 = buf[i + half_dim];
            k_cache[cache_base + ulong(i)] = half(x0 * cos_a - x1 * sin_a);
            k_cache[cache_base + ulong(i + half_dim)] = half(x0 * sin_a + x1 * cos_a);
        }
        for (uint d = lane; d < p.head_dim; d += 32u) {
            v_cache[cache_base + ulong(d)] = half(v[kv_in_base + ulong(d)]);
        }
    }
}

// 23e. Causal Batched GQA Prefill Attention (4 query rows share K/V tiles in TG memory)
//      Grid: (num_q_heads, ceil(rows / 4), 1), Threadgroup: (32, 4, 1)
kernel void siphon_gqa_prefill_attn_f16(
    device const float *q [[buffer(0)]],
    device const half *k_cache [[buffer(1)]],
    device const half *v_cache [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant GqaPrefillParams &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint qh = tgid.x;
    uint r_base = tgid.y * 4u;
    if (qh >= p.num_q_heads || r_base >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint my_r = r_base + sg;
    bool valid_q = (my_r < p.rows);
    uint my_pos = p.pos0 + my_r;

    uint group_size = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / group_size;
    float scale = rsqrt(float(p.head_dim));

    ulong kv_head_base =
        ((ulong(p.slot) * ulong(p.num_layers) + ulong(p.layer_idx)) * ulong(p.num_kv_heads) +
         ulong(kvh)) *
        ulong(p.capacity) * ulong(p.head_dim);

    uint max_r_in_tg = min(r_base + 4u, p.rows);
    uint max_kv_len = min(p.pos0 + max_r_in_tg, p.capacity);

    if ((p.head_dim & 3u) == 0u && p.head_dim <= 128u) {
        uint vec_n = p.head_dim >> 2;
        bool active_lane = (lane < vec_n);

        device const float *q_vec =
            valid_q ? (q + (ulong(my_r) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim)) : q;
        float4 q0 = (valid_q && active_lane) ? ((device const float4 *)q_vec)[lane] : float4(0.0f);
        float4 a0 = float4(0.0f);
        float max_score = -FLT_MAX;
        float denom = 0.0f;

        threadgroup half sK[16][128];
        threadgroup half sV[16][128];

        for (uint k_tile = 0u; k_tile < max_kv_len; k_tile += 16u) {
            uint tile_len = min(16u, max_kv_len - k_tile);
            for (uint j = sg; j < tile_len; j += 4u) {
                if (active_lane) {
                    ulong kv_off = kv_head_base + ulong(k_tile + j) * ulong(p.head_dim);
                    ((threadgroup half4 *)&sK[j][0])[lane] =
                        ((device const half4 *)(k_cache + kv_off))[lane];
                    ((threadgroup half4 *)&sV[j][0])[lane] =
                        ((device const half4 *)(v_cache + kv_off))[lane];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid_q) {
                uint my_end = min(my_pos + 1u, k_tile + tile_len);
                for (uint k_pos = k_tile; k_pos < my_end; k_pos++) {
                    uint j = k_pos - k_tile;
                    float4 kv = active_lane ? float4(((threadgroup half4 *)&sK[j][0])[lane]) : float4(0.0f);
                    float4 vv = active_lane ? float4(((threadgroup half4 *)&sV[j][0])[lane]) : float4(0.0f);
                    float score = simd_sum(dot(q0, kv)) * scale;
                    float new_max = max(max_score, score);
                    float alpha = (denom == 0.0f) ? 0.0f : exp(max_score - new_max);
                    float prob = exp(score - new_max);
                    denom = denom * alpha + prob;
                    max_score = new_max;
                    a0 = a0 * alpha + prob * vv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (valid_q && active_lane) {
            device float *o_vec =
                out + (ulong(my_r) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim);
            ((device float4 *)o_vec)[lane] = a0 * (1.0f / denom);
        }
    } else if (valid_q) {
        uint kv_len = min(my_pos + 1u, p.capacity);
        device const float *q_vec =
            q + (ulong(my_r) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim);
        device float *o_vec =
            out + (ulong(my_r) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim);

        uint n_iters = (p.head_dim + 31u) >> 5;
        float q_reg[8];
        float acc[8];
        for (uint j = 0u; j < n_iters; j++) {
            uint d = lane + j * 32u;
            q_reg[j] = (d < p.head_dim) ? q_vec[d] : 0.0f;
            acc[j] = 0.0f;
        }
        float max_score = -FLT_MAX;
        float denom = 0.0f;
        for (uint k_pos = 0u; k_pos < kv_len; k_pos++) {
            ulong kv_off = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
            device const half *k_vec = k_cache + kv_off;
            device const half *v_vec = v_cache + kv_off;
            float dot_val = 0.0f;
            for (uint j = 0u; j < n_iters; j++) {
                uint d = lane + j * 32u;
                if (d < p.head_dim) {
                    dot_val = fma(q_reg[j], float(k_vec[d]), dot_val);
                }
            }
            float score = simd_sum(dot_val) * scale;
            float new_max = max(max_score, score);
            float alpha = (denom == 0.0f) ? 0.0f : exp(max_score - new_max);
            float prob = exp(score - new_max);
            denom = denom * alpha + prob;
            max_score = new_max;
            for (uint j = 0u; j < n_iters; j++) {
                uint d = lane + j * 32u;
                if (d < p.head_dim) {
                    acc[j] = acc[j] * alpha + prob * float(v_vec[d]);
                }
            }
        }
        float inv_denom = 1.0f / denom;
        for (uint j = 0u; j < n_iters; j++) {
            uint d = lane + j * 32u;
            if (d < p.head_dim) {
                o_vec[d] = acc[j] * inv_denom;
            }
        }
    }
}

// =============================================================================
// 24. Tiled Simdgroup-Matrix Prefill GEMM Kernels (BM=64, BN=64, BK=32)
//     4 simdgroups (128 threads/TG), 2x2 simdgroup layout, each SG owns 32x32 (4x4 8x8 tiles).
//     11.2 KB TG memory (1 KB per-SG staging epilogue + bank-conflict-free stride 40).
// =============================================================================

static inline void load_tile_a_64x32_f32_to_half(
    threadgroup half (&sA)[64][40],
    device const float *x,
    uint m0,
    uint k0,
    uint rows,
    uint in_features,
    uint tid
) {
    uint m_base = tid >> 2;       // 0..32
    uint k_sub = (tid & 3u) << 3; // 0, 8, 16, 24
    bool aligned_k = ((in_features & 3u) == 0u) && (k0 + k_sub + 8u <= in_features);

    for (uint pass = 0u; pass < 2u; pass++) {
        uint m = m_base + pass * 32u;
        uint gm = m0 + m;
        if (gm < rows && aligned_k) {
            device const float4 *x4 =
                (device const float4 *)(x + ulong(gm) * ulong(in_features) + ulong(k0 + k_sub));
            threadgroup half4 *dst4 = (threadgroup half4 *)(&sA[m][k_sub]);
            dst4[0] = half4(x4[0]);
            dst4[1] = half4(x4[1]);
        } else {
            for (uint j = 0u; j < 8u; j++) {
                uint gk = k0 + k_sub + j;
                sA[m][k_sub + j] = (gm < rows && gk < in_features)
                                       ? half(x[ulong(gm) * ulong(in_features) + ulong(gk)])
                                       : half(0.0h);
            }
        }
    }
}

static inline void gemm_epilogue_64x64_staged(
    threadgroup float (&sC)[4][64],
    thread simdgroup_float8x8 (&acc)[4][4],
    device const float *bias,
    device const float *residual,
    device float *out,
    uint m0,
    uint n0,
    uint rows,
    uint out_features,
    uint flags,
    uint sg,
    uint lane,
    uint sg_m,
    uint sg_n
) {
    bool has_bias = (flags & 1u) != 0u;
    bool has_res = (flags & 2u) != 0u;
    uint r0 = lane >> 3; // 0..4
    uint c = lane & 7u;  // 0..8
    uint base_m = m0 + sg_m * 32u;
    uint base_n = n0 + sg_n * 32u;

    for (uint mi = 0u; mi < 4u; mi++) {
        uint gm0 = base_m + mi * 8u + r0;
        uint gm1 = gm0 + 4u;
        for (uint ni = 0u; ni < 4u; ni++) {
            simdgroup_store(acc[mi][ni], &sC[sg][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint gn = base_n + ni * 8u + c;
            if (gn < out_features) {
                float b = has_bias ? bias[gn] : 0.0f;
                if (gm0 < rows) {
                    ulong idx = ulong(gm0) * ulong(out_features) + ulong(gn);
                    out[idx] = sC[sg][r0 * 8u + c] + b + (has_res ? residual[idx] : 0.0f);
                }
                if (gm1 < rows) {
                    ulong idx = ulong(gm1) * ulong(out_features) + ulong(gn);
                    out[idx] = sC[sg][(r0 + 4u) * 8u + c] + b + (has_res ? residual[idx] : 0.0f);
                }
            }
        }
    }
}

// 24a. Tiled FP16 GEMM (BM=64, BN=64, BK=32, + optional bias & residual)
//      Grid: (ceil(out_features / 64), ceil(rows / 64), 1), Threadgroup: (128, 1, 1)
kernel void siphon_gemm_f16_f32(
    device const float *x [[buffer(0)]],
    device const half *w [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device const float *residual [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant LinearF16Params &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 64u;
    if (m0 >= p.rows || n0 >= p.out_features) {
        return;
    }

    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;

    threadgroup half sA[64][40];
    threadgroup half sB[64][40];
    threadgroup float sC[4][64];

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint mi = 0u; mi < 4u; mi++) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ni++) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint bn = tid >> 1;          // 0..64
    uint bsub = (tid & 1u) << 4; // 0 or 16
    uint gn = n0 + bn;

    for (uint k0 = 0u; k0 < p.in_features; k0 += 32u) {
        load_tile_a_64x32_f32_to_half(sA, x, m0, k0, p.rows, p.in_features, tid);

        if (gn < p.out_features && k0 + bsub + 16u <= p.in_features && ((p.in_features & 3u) == 0u)) {
            device const half4 *w4 =
                (device const half4 *)(w + ulong(gn) * ulong(p.in_features) + ulong(k0 + bsub));
            threadgroup half4 *dst4 = (threadgroup half4 *)(&sB[bn][bsub]);
            dst4[0] = w4[0];
            dst4[1] = w4[1];
            dst4[2] = w4[2];
            dst4[3] = w4[3];
        } else {
            for (uint j = 0u; j < 16u; j++) {
                uint gk = k0 + bsub + j;
                sB[bn][bsub + j] = (gn < p.out_features && gk < p.in_features)
                                       ? w[ulong(gn) * ulong(p.in_features) + ulong(gk)]
                                       : half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a_frag[4];
            simdgroup_half8x8 b_frag[4];
            #pragma unroll
            for (uint mi = 0u; mi < 4u; mi++) {
                simdgroup_load(a_frag[mi], &sA[sg_m * 32u + mi * 8u][kk], 40u);
            }
            #pragma unroll
            for (uint ni = 0u; ni < 4u; ni++) {
                simdgroup_load(b_frag[ni], &sB[sg_n * 32u + ni * 8u][kk], 40u, ulong2(0u, 0u), true);
            }
            #pragma unroll
            for (uint mi = 0u; mi < 4u; mi++) {
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ni++) {
                    simdgroup_multiply_accumulate(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue_64x64_staged(
        sC, acc, bias, residual, out, m0, n0, p.rows, p.out_features, p.flags, sg, lane, sg_m, sg_n
    );
}

static inline void unpack_q4_block_half_to_tg(
    threadgroup half *dst_row,
    device const Q4Block *w_q4,
    uint gn,
    uint out_features,
    uint blocks_per_row,
    uint blk_idx,
    uint sub
) {
    uint lo_off = sub * 8u;
    uint hi_off = 16u + sub * 8u;
    threadgroup half4 *lo4 = (threadgroup half4 *)(dst_row + lo_off);
    threadgroup half4 *hi4 = (threadgroup half4 *)(dst_row + hi_off);
    if (gn < out_features && blk_idx < blocks_per_row) {
        device const Q4Block *blk = w_q4 + ulong(gn) * ulong(blocks_per_row) + ulong(blk_idx);
        half s = blk->scale;
        device const ushort *q16 = ((device const ushort *)blk->qs) + (sub * 4u);
        ushort p0 = q16[0], p1 = q16[1], p2 = q16[2], p3 = q16[3];
        lo4[0] = half4(int(p0 & 0x0Fu) - 8, int((p0 >> 8u) & 0x0Fu) - 8, int(p1 & 0x0Fu) - 8, int((p1 >> 8u) & 0x0Fu) - 8) * s;
        lo4[1] = half4(int(p2 & 0x0Fu) - 8, int((p2 >> 8u) & 0x0Fu) - 8, int(p3 & 0x0Fu) - 8, int((p3 >> 8u) & 0x0Fu) - 8) * s;
        hi4[0] = half4(int((p0 >> 4u) & 0x0Fu) - 8, int(p0 >> 12u) - 8, int((p1 >> 4u) & 0x0Fu) - 8, int(p1 >> 12u) - 8) * s;
        hi4[1] = half4(int((p2 >> 4u) & 0x0Fu) - 8, int(p2 >> 12u) - 8, int((p3 >> 4u) & 0x0Fu) - 8, int(p3 >> 12u) - 8) * s;
    } else {
        lo4[0] = half4(0.0h);
        lo4[1] = half4(0.0h);
        hi4[0] = half4(0.0h);
        hi4[1] = half4(0.0h);
    }
}

static inline void unpack_q4_g64_u2_to_tg(
    threadgroup half *dst_row,
    device const uint2 *qs_u2,
    device const half2 *w_sb,
    uint gn,
    uint out_features,
    uint groups_per_row,
    uint k0,
    uint sub
) {
    threadgroup half4 *dst4 = (threadgroup half4 *)(dst_row + (sub << 4));
    if (gn < out_features) {
        uint u2_per_row = groups_per_row << 2;
        uint g = k0 >> 6;
        uint u2_idx = (k0 >> 4) + sub;
        uint2 qw = qs_u2[ulong(gn) * ulong(u2_per_row) + ulong(u2_idx)];
        half2 sb = w_sb[ulong(gn) * ulong(groups_per_row) + ulong(g)];
        half4 s = half4(sb.x);
        half4 b = half4(sb.y);
        uint w0 = qw.x;
        uint w1 = qw.y;
        dst4[0] = fma(half4(w0 & 0x0Fu, (w0 >> 4u) & 0x0Fu, (w0 >> 8u) & 0x0Fu, (w0 >> 12u) & 0x0Fu), s, b);
        dst4[1] = fma(half4((w0 >> 16u) & 0x0Fu, (w0 >> 20u) & 0x0Fu, (w0 >> 24u) & 0x0Fu, w0 >> 28u), s, b);
        dst4[2] = fma(half4(w1 & 0x0Fu, (w1 >> 4u) & 0x0Fu, (w1 >> 8u) & 0x0Fu, (w1 >> 12u) & 0x0Fu), s, b);
        dst4[3] = fma(half4((w1 >> 16u) & 0x0Fu, (w1 >> 20u) & 0x0Fu, (w1 >> 24u) & 0x0Fu, w1 >> 28u), s, b);
    } else {
        dst4[0] = half4(0.0h);
        dst4[1] = half4(0.0h);
        dst4[2] = half4(0.0h);
        dst4[3] = half4(0.0h);
    }
}

// 24b. Tiled Q4 GEMM (BM=64, BN=64, BK=32)
//      Grid: (ceil(out_features / 64), ceil(rows / 64), 1), Threadgroup: (128, 1, 1)
kernel void siphon_gemm_q4_f32(
    device const float *x [[buffer(0)]],
    device const Q4Block *w_q4 [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device const float *residual [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Q4LinearExtParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 64u;
    if (m0 >= p.rows || n0 >= p.out_features) {
        return;
    }

    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;

    threadgroup half sA[64][40];
    threadgroup half sB[64][40];
    threadgroup float sC[4][64];

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint mi = 0u; mi < 4u; mi++) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ni++) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint bn = tid >> 1;
    uint sub = tid & 1u;
    uint gn = n0 + bn;

    for (uint k0 = 0u; k0 < p.in_features; k0 += 32u) {
        load_tile_a_64x32_f32_to_half(sA, x, m0, k0, p.rows, p.in_features, tid);
        unpack_q4_block_half_to_tg(sB[bn], w_q4, gn, p.out_features, p.blocks_per_row, k0 >> 5, sub);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a_frag[4];
            simdgroup_half8x8 b_frag[4];
            #pragma unroll
            for (uint mi = 0u; mi < 4u; mi++) {
                simdgroup_load(a_frag[mi], &sA[sg_m * 32u + mi * 8u][kk], 40u);
            }
            #pragma unroll
            for (uint ni = 0u; ni < 4u; ni++) {
                simdgroup_load(b_frag[ni], &sB[sg_n * 32u + ni * 8u][kk], 40u, ulong2(0u, 0u), true);
            }
            #pragma unroll
            for (uint mi = 0u; mi < 4u; mi++) {
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ni++) {
                    simdgroup_multiply_accumulate(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue_64x64_staged(
        sC, acc, bias, residual, out, m0, n0, p.rows, p.out_features, p.flags, sg, lane, sg_m, sg_n
    );
}

// 24c. Tiled Affine Q4G64 GEMM (BM=64, BN=64, BK=32)
//      Grid: (ceil(out_features / 64), ceil(rows / 64), 1), Threadgroup: (128, 1, 1)
kernel void siphon_gemm_q4_g64_f32(
    device const float *x [[buffer(0)]],
    device const uint *w_qs [[buffer(1)]],
    device const half2 *w_sb [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device const float *residual [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant Q4G64LinearExtParams &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 64u;
    if (m0 >= p.rows || n0 >= p.out_features) {
        return;
    }

    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;

    threadgroup half sA[64][40];
    threadgroup half sB[64][40];
    threadgroup float sC[4][64];

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint mi = 0u; mi < 4u; mi++) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ni++) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    device const uint2 *qs_u2 = (device const uint2 *)w_qs;
    uint bn = tid >> 1;
    uint sub = tid & 1u;
    uint gn = n0 + bn;

    for (uint k0 = 0u; k0 < p.in_features; k0 += 32u) {
        load_tile_a_64x32_f32_to_half(sA, x, m0, k0, p.rows, p.in_features, tid);
        unpack_q4_g64_u2_to_tg(sB[bn], qs_u2, w_sb, gn, p.out_features, p.groups_per_row, k0, sub);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a_frag[4];
            simdgroup_half8x8 b_frag[4];
            #pragma unroll
            for (uint mi = 0u; mi < 4u; mi++) {
                simdgroup_load(a_frag[mi], &sA[sg_m * 32u + mi * 8u][kk], 40u);
            }
            #pragma unroll
            for (uint ni = 0u; ni < 4u; ni++) {
                simdgroup_load(b_frag[ni], &sB[sg_n * 32u + ni * 8u][kk], 40u, ulong2(0u, 0u), true);
            }
            #pragma unroll
            for (uint mi = 0u; mi < 4u; mi++) {
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ni++) {
                    simdgroup_multiply_accumulate(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue_64x64_staged(
        sC, acc, bias, residual, out, m0, n0, p.rows, p.out_features, p.flags, sg, lane, sg_m, sg_n
    );
}

// =============================================================================
// 25. Tiled Fused Gate + Up + SiLU*Mul Prefill GEMM (BM=64, BN=32, BK=32)
//     Grid: (ceil(intermediate_size / 32), ceil(rows / 64), 1), TG: (128, 1, 1)
//     12.2 KB TG memory -> 2x weight reuse & 2x fewer dequantizations!
// =============================================================================

static inline void gate_up_epilogue_64x32_staged(
    threadgroup float (&sCg)[4][64],
    threadgroup float (&sCu)[4][64],
    thread simdgroup_float8x8 (&acc_g)[4][2],
    thread simdgroup_float8x8 (&acc_u)[4][2],
    device float *out,
    uint m0,
    uint n0,
    uint rows,
    uint intermediate_size,
    uint sg,
    uint lane,
    uint sg_m,
    uint sg_n
) {
    uint r0 = lane >> 3;
    uint c = lane & 7u;
    uint base_m = m0 + sg_m * 32u;
    uint base_n = n0 + sg_n * 16u;

    for (uint mi = 0u; mi < 4u; mi++) {
        uint gm0 = base_m + mi * 8u + r0;
        uint gm1 = gm0 + 4u;
        for (uint ni = 0u; ni < 2u; ni++) {
            simdgroup_store(acc_g[mi][ni], &sCg[sg][0], 8u);
            simdgroup_store(acc_u[mi][ni], &sCu[sg][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint gn = base_n + ni * 8u + c;
            if (gn < intermediate_size) {
                if (gm0 < rows) {
                    out[ulong(gm0) * ulong(intermediate_size) + ulong(gn)] =
                        silu_f32(sCg[sg][r0 * 8u + c]) * sCu[sg][r0 * 8u + c];
                }
                if (gm1 < rows) {
                    out[ulong(gm1) * ulong(intermediate_size) + ulong(gn)] =
                        silu_f32(sCg[sg][(r0 + 4u) * 8u + c]) * sCu[sg][(r0 + 4u) * 8u + c];
                }
            }
        }
    }
}

// 25a. Tiled Fused Gate+Up+SiLU (FP16, BM=64, BN=32, BK=32)
kernel void siphon_fused_gate_up_silu_batch_f16(
    device const float *x [[buffer(0)]],
    device const half *gate_w [[buffer(1)]],
    device const half *up_w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant GateUpParams &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * 64u;
    if (m0 >= p.rows || n0 >= p.intermediate_size) {
        return;
    }

    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;

    threadgroup half sA[64][40];
    threadgroup half sBg[32][40];
    threadgroup half sBu[32][40];
    threadgroup float sCg[4][64];
    threadgroup float sCu[4][64];

    simdgroup_float8x8 acc_g[4][2];
    simdgroup_float8x8 acc_u[4][2];
    #pragma unroll
    for (uint mi = 0u; mi < 4u; mi++) {
        #pragma unroll
        for (uint ni = 0u; ni < 2u; ni++) {
            acc_g[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    bool load_up = (tid >= 64u);
    uint local_t = tid & 63u;
    uint bn = local_t >> 1;
    uint bsub = (local_t & 1u) << 4;
    uint gn = n0 + bn;

    for (uint k0 = 0u; k0 < p.in_features; k0 += 32u) {
        load_tile_a_64x32_f32_to_half(sA, x, m0, k0, p.rows, p.in_features, tid);

        device const half *src_w = load_up ? up_w : gate_w;
        threadgroup half *dst_row = load_up ? sBu[bn] : sBg[bn];
        if (gn < p.intermediate_size && k0 + bsub + 16u <= p.in_features && ((p.in_features & 3u) == 0u)) {
            device const half4 *w4 =
                (device const half4 *)(src_w + ulong(gn) * ulong(p.in_features) + ulong(k0 + bsub));
            threadgroup half4 *dst4 = (threadgroup half4 *)(dst_row + bsub);
            dst4[0] = w4[0];
            dst4[1] = w4[1];
            dst4[2] = w4[2];
            dst4[3] = w4[3];
        } else {
            for (uint j = 0u; j < 16u; j++) {
                uint gk = k0 + bsub + j;
                dst_row[bsub + j] = (gn < p.intermediate_size && gk < p.in_features)
                                        ? src_w[ulong(gn) * ulong(p.in_features) + ulong(gk)]
                                        : half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a_frag[4];
            simdgroup_half8x8 bg[2];
            simdgroup_half8x8 bu[2];
            #pragma unroll
            for (uint mi = 0u; mi < 4u; mi++) {
                simdgroup_load(a_frag[mi], &sA[sg_m * 32u + mi * 8u][kk], 40u);
            }
            simdgroup_load(bg[0], &sBg[sg_n * 16u + 0u][kk], 40u, ulong2(0u, 0u), true);
            simdgroup_load(bg[1], &sBg[sg_n * 16u + 8u][kk], 40u, ulong2(0u, 0u), true);
            simdgroup_load(bu[0], &sBu[sg_n * 16u + 0u][kk], 40u, ulong2(0u, 0u), true);
            simdgroup_load(bu[1], &sBu[sg_n * 16u + 8u][kk], 40u, ulong2(0u, 0u), true);
            #pragma unroll
            for (uint mi = 0u; mi < 4u; mi++) {
                #pragma unroll
                for (uint ni = 0u; ni < 2u; ni++) {
                    simdgroup_multiply_accumulate(acc_g[mi][ni], a_frag[mi], bg[ni], acc_g[mi][ni]);
                    simdgroup_multiply_accumulate(acc_u[mi][ni], a_frag[mi], bu[ni], acc_u[mi][ni]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gate_up_epilogue_64x32_staged(
        sCg, sCu, acc_g, acc_u, out, m0, n0, p.rows, p.intermediate_size, sg, lane, sg_m, sg_n
    );
}

// 25b. Tiled Fused Gate+Up+SiLU (Q4, BM=64, BN=32, BK=32)
kernel void siphon_fused_gate_up_silu_batch_q4(
    device const float *x [[buffer(0)]],
    device const Q4Block *gate_w [[buffer(1)]],
    device const Q4Block *up_w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant GateUpQ4Params &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * 64u;
    if (m0 >= p.rows || n0 >= p.intermediate_size) {
        return;
    }

    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;

    threadgroup half sA[64][40];
    threadgroup half sBg[32][40];
    threadgroup half sBu[32][40];
    threadgroup float sCg[4][64];
    threadgroup float sCu[4][64];

    simdgroup_float8x8 acc_g[4][2];
    simdgroup_float8x8 acc_u[4][2];
    #pragma unroll
    for (uint mi = 0u; mi < 4u; mi++) {
        #pragma unroll
        for (uint ni = 0u; ni < 2u; ni++) {
            acc_g[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    bool load_up = (tid >= 64u);
    uint local_t = tid & 63u;
    uint bn = local_t >> 1;
    uint sub = local_t & 1u;
    uint gn = n0 + bn;

    for (uint k0 = 0u; k0 < p.in_features; k0 += 32u) {
        load_tile_a_64x32_f32_to_half(sA, x, m0, k0, p.rows, p.in_features, tid);

        if (load_up) {
            unpack_q4_block_half_to_tg(sBu[bn], up_w, gn, p.intermediate_size, p.blocks_per_row, k0 >> 5, sub);
        } else {
            unpack_q4_block_half_to_tg(sBg[bn], gate_w, gn, p.intermediate_size, p.blocks_per_row, k0 >> 5, sub);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a_frag[4];
            simdgroup_half8x8 bg[2];
            simdgroup_half8x8 bu[2];
            #pragma unroll
            for (uint mi = 0u; mi < 4u; mi++) {
                simdgroup_load(a_frag[mi], &sA[sg_m * 32u + mi * 8u][kk], 40u);
            }
            simdgroup_load(bg[0], &sBg[sg_n * 16u + 0u][kk], 40u, ulong2(0u, 0u), true);
            simdgroup_load(bg[1], &sBg[sg_n * 16u + 8u][kk], 40u, ulong2(0u, 0u), true);
            simdgroup_load(bu[0], &sBu[sg_n * 16u + 0u][kk], 40u, ulong2(0u, 0u), true);
            simdgroup_load(bu[1], &sBu[sg_n * 16u + 8u][kk], 40u, ulong2(0u, 0u), true);
            #pragma unroll
            for (uint mi = 0u; mi < 4u; mi++) {
                #pragma unroll
                for (uint ni = 0u; ni < 2u; ni++) {
                    simdgroup_multiply_accumulate(acc_g[mi][ni], a_frag[mi], bg[ni], acc_g[mi][ni]);
                    simdgroup_multiply_accumulate(acc_u[mi][ni], a_frag[mi], bu[ni], acc_u[mi][ni]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gate_up_epilogue_64x32_staged(
        sCg, sCu, acc_g, acc_u, out, m0, n0, p.rows, p.intermediate_size, sg, lane, sg_m, sg_n
    );
}

// 25c. Tiled Fused Gate+Up+SiLU (Q4G64, BM=64, BN=32, BK=32)
kernel void siphon_fused_gate_up_silu_batch_q4_g64(
    device const float *x [[buffer(0)]],
    device const uint *gate_qs [[buffer(1)]],
    device const half2 *gate_sb [[buffer(2)]],
    device const uint *up_qs [[buffer(3)]],
    device const half2 *up_sb [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant GateUpQ4G64Params &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * 64u;
    if (m0 >= p.rows || n0 >= p.intermediate_size) {
        return;
    }

    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;

    threadgroup half sA[64][40];
    threadgroup half sBg[32][40];
    threadgroup half sBu[32][40];
    threadgroup float sCg[4][64];
    threadgroup float sCu[4][64];

    simdgroup_float8x8 acc_g[4][2];
    simdgroup_float8x8 acc_u[4][2];
    #pragma unroll
    for (uint mi = 0u; mi < 4u; mi++) {
        #pragma unroll
        for (uint ni = 0u; ni < 2u; ni++) {
            acc_g[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    bool load_up = (tid >= 64u);
    uint local_t = tid & 63u;
    uint bn = local_t >> 1;
    uint sub = local_t & 1u;
    uint gn = n0 + bn;

    device const uint2 *gqs_u2 = (device const uint2 *)gate_qs;
    device const uint2 *uqs_u2 = (device const uint2 *)up_qs;

    for (uint k0 = 0u; k0 < p.in_features; k0 += 32u) {
        load_tile_a_64x32_f32_to_half(sA, x, m0, k0, p.rows, p.in_features, tid);

        if (load_up) {
            unpack_q4_g64_u2_to_tg(sBu[bn], uqs_u2, up_sb, gn, p.intermediate_size, p.groups_per_row, k0, sub);
        } else {
            unpack_q4_g64_u2_to_tg(sBg[bn], gqs_u2, gate_sb, gn, p.intermediate_size, p.groups_per_row, k0, sub);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a_frag[4];
            simdgroup_half8x8 bg[2];
            simdgroup_half8x8 bu[2];
            #pragma unroll
            for (uint mi = 0u; mi < 4u; mi++) {
                simdgroup_load(a_frag[mi], &sA[sg_m * 32u + mi * 8u][kk], 40u);
            }
            simdgroup_load(bg[0], &sBg[sg_n * 16u + 0u][kk], 40u, ulong2(0u, 0u), true);
            simdgroup_load(bg[1], &sBg[sg_n * 16u + 8u][kk], 40u, ulong2(0u, 0u), true);
            simdgroup_load(bu[0], &sBu[sg_n * 16u + 0u][kk], 40u, ulong2(0u, 0u), true);
            simdgroup_load(bu[1], &sBu[sg_n * 16u + 8u][kk], 40u, ulong2(0u, 0u), true);
            #pragma unroll
            for (uint mi = 0u; mi < 4u; mi++) {
                #pragma unroll
                for (uint ni = 0u; ni < 2u; ni++) {
                    simdgroup_multiply_accumulate(acc_g[mi][ni], a_frag[mi], bg[ni], acc_g[mi][ni]);
                    simdgroup_multiply_accumulate(acc_u[mi][ni], a_frag[mi], bu[ni], acc_u[mi][ni]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gate_up_epilogue_64x32_staged(
        sCg, sCu, acc_g, acc_u, out, m0, n0, p.rows, p.intermediate_size, sg, lane, sg_m, sg_n
    );
}

// =============================================================================
// 26. Qwen 4 35B-A3B Hybrid GDN + QSA FullAttn + 256-Expert MoE Kernels
// =============================================================================

struct Qwen4Conv1dParams {
    uint conv_dim;
    uint _p0;
    uint _p1;
    uint _p2;
};

struct Qwen4GdnStepParams {
    uint num_k_heads;
    uint num_v_heads;
    uint head_k_dim;
    uint head_v_dim;
    float eps;
    uint gate_is_sigmoid;
    uint _p0;
    uint _p1;
};

struct Qwen4RopeKvParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint rot_dim;
    uint num_full_layers;
    uint full_layer_idx;
    uint capacity;
    uint pos;
    float rope_theta;
    float rms_eps;
    uint has_q_gate;
    uint slot;
};

struct Qwen4MoeRouterParams {
    uint num_experts;
    uint top_k;
    uint norm_topk_prob;
    uint _pad;
};

struct Qwen4MoeGateUpParams {
    uint in_features;
    uint intermediate_size;
    uint groups_per_row;
    uint top_k;
    uint expert_stride_u32;
    uint up_qs_off;
    uint gate_sb_off;
    uint up_sb_off;
};

struct Qwen4MoeDownParams {
    uint intermediate_size;
    uint hidden_size;
    uint groups_per_row;
    uint top_k;
    uint has_add;
    uint expert_stride_u32;
    uint down_qs_off;
    uint down_sb_off;
};

struct Qwen4SharedDownParams {
    uint intermediate_size;
    uint hidden_size;
    uint groups_per_row;
    uint _pad;
};

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// -----------------------------------------------------------------------------
// 26a. Qwen4 1+weight RMSNorm: y = x * rsqrt(mean(x^2) + eps) * (1.0 + w)
//      Grid: (rows, 1, 1), Threadgroup: (256, 1, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_rmsnorm_1p_f32(
    device const float *x [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant RmsNormParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) {
        return;
    }
    device const float *x_row = x + ulong(row) * ulong(p.cols);
    device float *o_row = out + ulong(row) * ulong(p.cols);

    threadgroup float sg_sums[8];
    float sum_sq = 0.0f;
    if ((p.cols & 3u) == 0u && p.cols <= 6144u) {
        uint vec_n = p.cols >> 2;
        device const float4 *x4 = (device const float4 *)x_row;
        float4 x_reg[6];
        float4 acc = float4(0.0f);
        uint count = 0u;
        for (uint i = tid; i < vec_n; i += 256u) {
            float4 v = x4[i];
            x_reg[count++] = v;
            acc = fma(v, v, acc);
        }
        sum_sq = (acc.x + acc.y) + (acc.z + acc.w);

        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) {
            sg_sums[sg] = sum_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float total_sq = (lane < 8u) ? sg_sums[lane] : 0.0f;
            total_sq = simd_sum(total_sq);
            if (lane == 0u) {
                sg_sums[0] = rsqrt(total_sq / float(p.cols) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = sg_sums[0];

        device const float4 *w4 = (device const float4 *)weight;
        device float4 *o4 = (device float4 *)o_row;
        uint j = 0u;
        for (uint i = tid; i < vec_n; i += 256u) {
            o4[i] = x_reg[j++] * inv_rms * (float4(1.0f) + w4[i]);
        }
        return;
    }
    if ((p.cols & 3u) == 0u) {
        uint vec_n = p.cols >> 2;
        device const float4 *x4 = (device const float4 *)x_row;
        float4 acc = float4(0.0f);
        for (uint i = tid; i < vec_n; i += 256u) {
            float4 v = x4[i];
            acc = fma(v, v, acc);
        }
        sum_sq = (acc.x + acc.y) + (acc.z + acc.w);
    } else {
        for (uint c = tid; c < p.cols; c += 256u) {
            float v = x_row[c];
            sum_sq = fma(v, v, sum_sq);
        }
    }

    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) {
        sg_sums[sg] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float total_sq = (lane < 8u) ? sg_sums[lane] : 0.0f;
        total_sq = simd_sum(total_sq);
        if (lane == 0u) {
            sg_sums[0] = rsqrt(total_sq / float(p.cols) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    if ((p.cols & 3u) == 0u) {
        uint vec_n = p.cols >> 2;
        device const float4 *x4 = (device const float4 *)x_row;
        device const float4 *w4 = (device const float4 *)weight;
        device float4 *o4 = (device float4 *)o_row;
        for (uint i = tid; i < vec_n; i += 256u) {
            o4[i] = x4[i] * inv_rms * (float4(1.0f) + w4[i]);
        }
    } else {
        for (uint c = tid; c < p.cols; c += 256u) {
            o_row[c] = x_row[c] * inv_rms * (1.0f + weight[c]);
        }
    }
}

// -----------------------------------------------------------------------------
// 26b. Qwen4 Fused Residual Add + 1+weight RMSNorm (updates h in-place)
//      Grid: (rows, 1, 1), Threadgroup: (256, 1, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_fused_add_rmsnorm_1p_f32(
    device float *h [[buffer(0)]],
    device const float *delta [[buffer(1)]],
    device const float *weight [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant RmsNormParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) {
        return;
    }
    device float *h_row = h + ulong(row) * ulong(p.cols);
    device const float *d_row = delta + ulong(row) * ulong(p.cols);
    device float *o_row = out + ulong(row) * ulong(p.cols);

    threadgroup float sg_sums[8];
    float sum_sq = 0.0f;
    if ((p.cols & 3u) == 0u && p.cols <= 6144u) {
        uint vec_n = p.cols >> 2;
        device float4 *h4 = (device float4 *)h_row;
        device const float4 *d4 = (device const float4 *)d_row;
        float4 s_reg[6];
        float4 acc = float4(0.0f);
        uint count = 0u;
        for (uint i = tid; i < vec_n; i += 256u) {
            float4 s = h4[i] + d4[i];
            h4[i] = s;
            s_reg[count++] = s;
            acc = fma(s, s, acc);
        }
        sum_sq = (acc.x + acc.y) + (acc.z + acc.w);

        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) {
            sg_sums[sg] = sum_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float total_sq = (lane < 8u) ? sg_sums[lane] : 0.0f;
            total_sq = simd_sum(total_sq);
            if (lane == 0u) {
                sg_sums[0] = rsqrt(total_sq / float(p.cols) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = sg_sums[0];

        device const float4 *w4 = (device const float4 *)weight;
        device float4 *o4 = (device float4 *)o_row;
        uint j = 0u;
        for (uint i = tid; i < vec_n; i += 256u) {
            o4[i] = s_reg[j++] * inv_rms * (float4(1.0f) + w4[i]);
        }
        return;
    }
    if ((p.cols & 3u) == 0u) {
        uint vec_n = p.cols >> 2;
        device float4 *h4 = (device float4 *)h_row;
        device const float4 *d4 = (device const float4 *)d_row;
        float4 acc = float4(0.0f);
        for (uint i = tid; i < vec_n; i += 256u) {
            float4 s = h4[i] + d4[i];
            h4[i] = s;
            acc = fma(s, s, acc);
        }
        sum_sq = (acc.x + acc.y) + (acc.z + acc.w);
    } else {
        for (uint c = tid; c < p.cols; c += 256u) {
            float s = h_row[c] + d_row[c];
            h_row[c] = s;
            sum_sq = fma(s, s, sum_sq);
        }
    }

    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) {
        sg_sums[sg] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float total_sq = (lane < 8u) ? sg_sums[lane] : 0.0f;
        total_sq = simd_sum(total_sq);
        if (lane == 0u) {
            sg_sums[0] = rsqrt(total_sq / float(p.cols) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    if ((p.cols & 3u) == 0u) {
        uint vec_n = p.cols >> 2;
        device const float4 *h4 = (device const float4 *)h_row;
        device const float4 *w4 = (device const float4 *)weight;
        device float4 *o4 = (device float4 *)o_row;
        for (uint i = tid; i < vec_n; i += 256u) {
            o4[i] = h4[i] * inv_rms * (float4(1.0f) + w4[i]);
        }
    } else {
        for (uint c = tid; c < p.cols; c += 256u) {
            o_row[c] = h_row[c] * inv_rms * (1.0f + weight[c]);
        }
    }
}

// -----------------------------------------------------------------------------
// 26c. Qwen4 GDN Causal Depthwise Conv1d (k=4, state_len=3) + SiLU
//      conv_weight: [conv_dim, 4] f32, conv_state: [3, conv_dim] f32 (shifted in-place)
//      Grid: (ceil(conv_dim / 256), 1, 1), Threadgroup: (256, 1, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_conv1d_silu_f32(
    device const float *x [[buffer(0)]],
    device const float *conv_w [[buffer(1)]],
    device float *conv_state [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Qwen4Conv1dParams &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint c = gid;
    if (c >= p.conv_dim) {
        return;
    }
    uint stride = p.conv_dim;
    float4 w = ((device const float4 *)conv_w)[c];
    float s0 = conv_state[0u * stride + c];
    float s1 = conv_state[1u * stride + c];
    float s2 = conv_state[2u * stride + c];
    float xc = x[c];
    float acc = fma(w.x, s0, fma(w.y, s1, fma(w.z, s2, w.w * xc)));
    out[c] = silu_f32(acc);
    conv_state[0u * stride + c] = s1;
    conv_state[1u * stride + c] = s2;
    conv_state[2u * stride + c] = xc;
}

// -----------------------------------------------------------------------------
// 26d. Qwen4 Gated DeltaNet Single-Token Recurrence + Gated RMSNorm (F16 State)
//      1 threadgroup per V-head (32 TGs for Qwen4 35B-A3B), 8 simdgroups/TG = 256 threads.
//      State layout: [num_v_heads, head_v_dim, head_k_dim] in FP16 for 100% coalesced
//      256-byte half4 loads/stores across the 32 lanes of each simdgroup.
//      Grid: (num_v_heads, 1, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_gdn_step_f16(
    device const float *conv_qkv [[buffer(0)]],
    device const float *z_in [[buffer(1)]],
    device const float *a_in [[buffer(2)]],
    device const float *b_in [[buffer(3)]],
    device const float *a_log [[buffer(4)]],
    device const float *dt_bias [[buffer(5)]],
    device const float *norm_w [[buffer(6)]],
    device half *state [[buffer(7)]],
    device float *out [[buffer(8)]],
    constant Qwen4GdnStepParams &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint h = tgid.x;
    if (h >= p.num_v_heads) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint group = p.num_v_heads / p.num_k_heads;
    uint kh = h / group;
    uint key_dim = p.num_k_heads * p.head_k_dim;

    float beta = sigmoid_f32(b_in[h]);
    float decay = exp(-exp(a_log[h]) * softplus_f32(a_in[h] + dt_bias[h]));
    float q_scale = rsqrt(float(p.head_k_dim));

    threadgroup float tg_o[128];

    if ((p.head_k_dim & 3u) == 0u && p.head_k_dim <= 128u) {
        uint vec_k = p.head_k_dim >> 2;
        bool active_k = (lane < vec_k);
        device const float4 *q_ptr = (device const float4 *)(conv_qkv + ulong(kh) * ulong(p.head_k_dim));
        device const float4 *k_ptr =
            (device const float4 *)(conv_qkv + ulong(key_dim) + ulong(kh) * ulong(p.head_k_dim));

        float4 q_raw = active_k ? q_ptr[lane] : float4(0.0f);
        float4 k_raw = active_k ? k_ptr[lane] : float4(0.0f);
        float q_sq = simd_sum(dot(q_raw, q_raw));
        float k_sq = simd_sum(dot(k_raw, k_raw));
        float4 q4 = q_raw * (rsqrt(q_sq + 1e-6f) * q_scale);
        float4 k4 = k_raw * rsqrt(k_sq + 1e-6f);

        device half4 *s_head4 =
            (device half4 *)(state + ulong(h) * ulong(p.head_v_dim) * ulong(p.head_k_dim));
        device const float *v_head = conv_qkv + ulong(2u * key_dim) + ulong(h) * ulong(p.head_v_dim);

        for (uint vc = sg; vc < p.head_v_dim; vc += 16u) {
            uint vc1 = vc + 8u;
            bool has_vc1 = (vc1 < p.head_v_dim);
            ulong row_off0 = ulong(vc) * ulong(vec_k) + ulong(lane);
            ulong row_off1 = ulong(vc1) * ulong(vec_k) + ulong(lane);

            float4 s4_0 = active_k ? float4(s_head4[row_off0]) : float4(0.0f);
            float4 s4_1 = (has_vc1 && active_k) ? float4(s_head4[row_off1]) : float4(0.0f);

            s4_0 *= decay;
            float kv_mem0 = simd_sum(dot(s4_0, k4));
            float delta0 = (v_head[vc] - kv_mem0) * beta;
            s4_0 = fma(k4, delta0, s4_0);
            if (active_k) {
                s_head4[row_off0] = half4(s4_0);
            }
            float o_val0 = simd_sum(dot(s4_0, q4));
            if (lane == 0u) {
                tg_o[vc] = o_val0;
            }

            if (has_vc1) {
                s4_1 *= decay;
                float kv_mem1 = simd_sum(dot(s4_1, k4));
                float delta1 = (v_head[vc1] - kv_mem1) * beta;
                s4_1 = fma(k4, delta1, s4_1);
                if (active_k) {
                    s_head4[row_off1] = half4(s4_1);
                }
                float o_val1 = simd_sum(dot(s4_1, q4));
                if (lane == 0u) {
                    tg_o[vc1] = o_val1;
                }
            }
        }
    } else {
        device const float *q_ptr = conv_qkv + ulong(kh) * ulong(p.head_k_dim);
        device const float *k_ptr = conv_qkv + ulong(key_dim) + ulong(kh) * ulong(p.head_k_dim);
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (uint d = lane; d < p.head_k_dim; d += 32u) {
            float qv = q_ptr[d];
            float kv = k_ptr[d];
            q_sq = fma(qv, qv, q_sq);
            k_sq = fma(kv, kv, k_sq);
        }
        float q_inv = rsqrt(simd_sum(q_sq) + 1e-6f) * q_scale;
        float k_inv = rsqrt(simd_sum(k_sq) + 1e-6f);

        device half *s_head = state + ulong(h) * ulong(p.head_v_dim) * ulong(p.head_k_dim);
        device const float *v_head = conv_qkv + ulong(2u * key_dim) + ulong(h) * ulong(p.head_v_dim);
        for (uint vc = sg; vc < p.head_v_dim; vc += 8u) {
            device half *s_row = s_head + ulong(vc) * ulong(p.head_k_dim);
            float kv_part = 0.0f;
            for (uint d = lane; d < p.head_k_dim; d += 32u) {
                float sv = float(s_row[d]) * decay;
                kv_part = fma(sv, k_ptr[d] * k_inv, kv_part);
            }
            float delta = (v_head[vc] - simd_sum(kv_part)) * beta;
            float o_part = 0.0f;
            for (uint d = lane; d < p.head_k_dim; d += 32u) {
                float sv = fma(k_ptr[d] * k_inv, delta, float(s_row[d]) * decay);
                s_row[d] = half(sv);
                o_part = fma(sv, q_ptr[d] * q_inv, o_part);
            }
            float o_val = simd_sum(o_part);
            if (lane == 0u) {
                tg_o[vc] = o_val;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fused per-head Gated RMSNorm: out = (o * inv_rms * norm_w) * act(z)
    if (sg == 0u) {
        float sum_sq = 0.0f;
        for (uint d = lane; d < p.head_v_dim; d += 32u) {
            float v = tg_o[d];
            sum_sq = fma(v, v, sum_sq);
        }
        float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.head_v_dim) + p.eps);
        ulong out_base = ulong(h) * ulong(p.head_v_dim);
        for (uint d = lane; d < p.head_v_dim; d += 32u) {
            float zv = z_in[out_base + ulong(d)];
            float gate = (p.gate_is_sigmoid != 0u) ? sigmoid_f32(zv) : silu_f32(zv);
            out[out_base + ulong(d)] = tg_o[d] * inv_rms * norm_w[d] * gate;
        }
    }
}

// -----------------------------------------------------------------------------
// 26e. Qwen4 FullAttention Q/Gate Split + 1+w QK-RMSNorm + Partial NeoX RoPE + F16 KV Write
//      Grid: (num_q_heads + num_kv_heads, 1, 1), Threadgroup: (32, 1, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_rope_kv_write_f16(
    device const float *q_proj_out [[buffer(0)]],
    device const float *k_in [[buffer(1)]],
    device const float *v_in [[buffer(2)]],
    device const float *q_norm [[buffer(3)]],
    device const float *k_norm [[buffer(4)]],
    device float *q_out [[buffer(5)]],
    device float *gate_out [[buffer(6)]],
    device half *k_cache [[buffer(7)]],
    device half *v_cache [[buffer(8)]],
    constant Qwen4RopeKvParams &p [[buffer(9)]],
    uint h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (h >= p.num_q_heads + p.num_kv_heads) {
        return;
    }
    uint rot_half = p.rot_dim >> 1;
    float log_theta = log(p.rope_theta);

    // Zero-TG-memory, zero-barrier register-only fast path for Qwen4 head_dim==256, rot_dim==64!
    if (p.head_dim == 256u && rot_half == 32u) {
        float freq = exp(-log_theta * (2.0f * float(lane)) / float(p.rot_dim));
        float angle = float(p.pos) * freq;
        float cos_a;
        float sin_a = sincos(angle, cos_a);

        if (h < p.num_q_heads) {
            ulong in_base = ulong(h) * ulong(p.has_q_gate != 0u ? 512u : 256u);
            ulong out_base = ulong(h) * 256ul;
            float r[8];
            float sum_sq = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; j++) {
                uint d = lane + j * 32u;
                float qv = q_proj_out[in_base + ulong(d)];
                r[j] = qv;
                sum_sq = fma(qv, qv, sum_sq);
                if (p.has_q_gate == 1u) {
                    gate_out[out_base + ulong(d)] = q_proj_out[in_base + 256ul + ulong(d)];
                }
            }
            float inv_rms = rsqrt(simd_sum(sum_sq) * (1.0f / 256.0f) + p.rms_eps);
            #pragma unroll
            for (uint j = 0u; j < 8u; j++) {
                uint d = lane + j * 32u;
                r[j] *= inv_rms * (1.0f + q_norm[d]);
            }
            float x0 = r[0];
            float x1 = r[1];
            q_out[out_base + ulong(lane)] = x0 * cos_a - x1 * sin_a;
            q_out[out_base + 32ul + ulong(lane)] = x0 * sin_a + x1 * cos_a;
            #pragma unroll
            for (uint j = 2u; j < 8u; j++) {
                q_out[out_base + ulong(lane + j * 32u)] = r[j];
            }
        } else {
            uint kvh = h - p.num_q_heads;
            ulong in_base = ulong(kvh) * 256ul;
            float r[8];
            float sum_sq = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; j++) {
                uint d = lane + j * 32u;
                float kv = k_in[in_base + ulong(d)];
                r[j] = kv;
                sum_sq = fma(kv, kv, sum_sq);
            }
            float inv_rms = rsqrt(simd_sum(sum_sq) * (1.0f / 256.0f) + p.rms_eps);
            #pragma unroll
            for (uint j = 0u; j < 8u; j++) {
                uint d = lane + j * 32u;
                r[j] *= inv_rms * (1.0f + k_norm[d]);
            }
            ulong cache_base =
                (((ulong(p.slot) * ulong(p.num_full_layers) + ulong(p.full_layer_idx)) *
                      ulong(p.num_kv_heads) +
                  ulong(kvh)) *
                     ulong(p.capacity) +
                 ulong(p.pos)) *
                256ul;
            float x0 = r[0];
            float x1 = r[1];
            k_cache[cache_base + ulong(lane)] = half(x0 * cos_a - x1 * sin_a);
            k_cache[cache_base + 32ul + ulong(lane)] = half(x0 * sin_a + x1 * cos_a);
            #pragma unroll
            for (uint j = 2u; j < 8u; j++) {
                k_cache[cache_base + ulong(lane + j * 32u)] = half(r[j]);
            }
            device const float4 *v4 = (device const float4 *)(v_in + in_base);
            device half4 *vc4 = (device half4 *)(v_cache + cache_base);
            vc4[lane] = half4(v4[lane]);
            vc4[lane + 32u] = half4(v4[lane + 32u]);
        }
        return;
    }

    threadgroup float buf[256];

    if (h < p.num_q_heads) {
        ulong in_base = ulong(h) * ulong(p.has_q_gate != 0u ? (p.head_dim * 2u) : p.head_dim);
        ulong out_base = ulong(h) * ulong(p.head_dim);
        float sum_sq = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float qv = q_proj_out[in_base + ulong(d)];
            buf[d] = qv;
            sum_sq = fma(qv, qv, sum_sq);
            if (p.has_q_gate == 1u) {
                gate_out[out_base + ulong(d)] = q_proj_out[in_base + ulong(p.head_dim) + ulong(d)];
            }
        }
        float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.head_dim) + p.rms_eps);
        for (uint d = lane; d < p.head_dim; d += 32u) {
            buf[d] = buf[d] * inv_rms * (1.0f + q_norm[d]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = lane; i < rot_half; i += 32u) {
            float freq = exp(-log_theta * (2.0f * float(i)) / float(p.rot_dim));
            float angle = float(p.pos) * freq;
            float cos_a;
            float sin_a = sincos(angle, cos_a);
            float x0 = buf[i];
            float x1 = buf[i + rot_half];
            q_out[out_base + ulong(i)] = x0 * cos_a - x1 * sin_a;
            q_out[out_base + ulong(i + rot_half)] = x0 * sin_a + x1 * cos_a;
        }
        for (uint d = p.rot_dim + lane; d < p.head_dim; d += 32u) {
            q_out[out_base + ulong(d)] = buf[d];
        }
    } else {
        uint kvh = h - p.num_q_heads;
        ulong in_base = ulong(kvh) * ulong(p.head_dim);
        float sum_sq = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float kv = k_in[in_base + ulong(d)];
            buf[d] = kv;
            sum_sq = fma(kv, kv, sum_sq);
        }
        float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.head_dim) + p.rms_eps);
        for (uint d = lane; d < p.head_dim; d += 32u) {
            buf[d] = buf[d] * inv_rms * (1.0f + k_norm[d]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        ulong cache_base =
            (((ulong(p.slot) * ulong(p.num_full_layers) + ulong(p.full_layer_idx)) *
                  ulong(p.num_kv_heads) +
              ulong(kvh)) *
                 ulong(p.capacity) +
             ulong(p.pos)) *
            ulong(p.head_dim);

        for (uint i = lane; i < rot_half; i += 32u) {
            float freq = exp(-log_theta * (2.0f * float(i)) / float(p.rot_dim));
            float angle = float(p.pos) * freq;
            float cos_a;
            float sin_a = sincos(angle, cos_a);
            float x0 = buf[i];
            float x1 = buf[i + rot_half];
            k_cache[cache_base + ulong(i)] = half(x0 * cos_a - x1 * sin_a);
            k_cache[cache_base + ulong(i + rot_half)] = half(x0 * sin_a + x1 * cos_a);
        }
        for (uint d = p.rot_dim + lane; d < p.head_dim; d += 32u) {
            k_cache[cache_base + ulong(d)] = half(buf[d]);
        }
        for (uint d = lane; d < p.head_dim; d += 32u) {
            v_cache[cache_base + ulong(d)] = half(v_in[in_base + ulong(d)]);
        }
    }
}

// -----------------------------------------------------------------------------
// 26f. In-place Sigmoid Output Gate: x[i] *= sigmoid(gate[i])
//      Grid: (ceil(n / 256), 1, 1), Threadgroup: (256, 1, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_mul_sigmoid_f32(
    device float *x [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    constant ElementwiseParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.n) {
        x[gid] *= sigmoid_f32(gate[gid]);
    }
}

// -----------------------------------------------------------------------------
// 26g. Qwen4 MoE Router Softmax + Top-K Selection + Optional Renormalization
//      Supports num_experts <= 1024, top_k <= 16 (covers 256 experts top-8 and mini tests).
//      Grid: (1, 1, 1), Threadgroup: (32, 1, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_moe_router_top8_f32(
    device const float *logits [[buffer(0)]],
    device uint *topk_ids [[buffer(1)]],
    device float *topk_weights [[buffer(2)]],
    constant Qwen4MoeRouterParams &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_probs[1024];

    float local_max = -FLT_MAX;
    for (uint e = lane; e < p.num_experts; e += 32u) {
        local_max = max(local_max, logits[e]);
    }
    float g_max = simd_max(local_max);

    float local_sum = 0.0f;
    for (uint e = lane; e < p.num_experts; e += 32u) {
        float pr = exp(logits[e] - g_max);
        tg_probs[e] = pr;
        local_sum += pr;
    }
    float inv_sum = 1.0f / simd_sum(local_sum);
    for (uint e = lane; e < p.num_experts; e += 32u) {
        tg_probs[e] *= inv_sum;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float w_sum = 0.0f;
    for (uint k = 0u; k < p.top_k; k++) {
        float best_v = -1.0f;
        uint best_e = 0xFFFFFFFFu;
        for (uint e = lane; e < p.num_experts; e += 32u) {
            float v = tg_probs[e];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        float g_v = simd_max(best_v);
        uint cand_e = (best_v == g_v) ? best_e : 0xFFFFFFFFu;
        uint win_e = simd_min(cand_e);
        if (lane == 0u) {
            topk_ids[k] = win_e;
            topk_weights[k] = g_v;
            tg_probs[win_e] = -2.0f;
            w_sum += g_v;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u && p.norm_topk_prob != 0u && w_sum > 0.0f) {
        float inv_w = 1.0f / w_sum;
        for (uint k = 0u; k < p.top_k; k++) {
            topk_weights[k] *= inv_w;
        }
    }
}

// -----------------------------------------------------------------------------
// 26h. Qwen4 MoE Active Top-K Fused Gate + Up + SwiGLU (Q4G64 weights)
//      1 simdgroup handles 1 output row (both gate & up = 2 weight rows/SG), 8 SGs/TG,
//      2x software-pipelined coalesced uint2 loads.
//      Grid: (ceil(intermediate_size / 8), top_k, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_moe_gate_up_swiglu_q4g64(
    device const float *x [[buffer(0)]],
    device const uint *experts_packed [[buffer(1)]],
    device const uint *topk_ids [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Qwen4MoeGateUpParams &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint k_slot = tgid.y;
    if (k_slot >= p.top_k) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o = tgid.x * 8u + sg;
    if (o >= p.intermediate_size) {
        return;
    }

    uint eid = topk_ids[k_slot];
    uint u2_per_row = p.groups_per_row << 2;
    device const uint *e_base = experts_packed + ulong(eid) * ulong(p.expert_stride_u32);

    device const float4 *x4 = (device const float4 *)x;
    device const uint2 *gqs = ((device const uint2 *)e_base) + ulong(o) * ulong(u2_per_row);
    device const uint2 *uqs =
        ((device const uint2 *)(e_base + p.up_qs_off)) + ulong(o) * ulong(u2_per_row);
    device const half2 *gsb =
        ((device const half2 *)(e_base + p.gate_sb_off)) + ulong(o) * ulong(p.groups_per_row);
    device const half2 *usb =
        ((device const half2 *)(e_base + p.up_sb_off)) + ulong(o) * ulong(p.groups_per_row);

    float g_sum = 0.0f;
    float u_sum = 0.0f;

    uint v = lane;
    for (; v + 32u < u2_per_row; v += 64u) {
        uint v_b = v + 32u;
        uint xb_a = v << 2;
        uint xb_b = v_b << 2;
        float4 x0_a = x4[xb_a + 0u];
        float4 x1_a = x4[xb_a + 1u];
        float4 x2_a = x4[xb_a + 2u];
        float4 x3_a = x4[xb_a + 3u];
        float4 x0_b = x4[xb_b + 0u];
        float4 x1_b = x4[xb_b + 1u];
        float4 x2_b = x4[xb_b + 2u];
        float4 x3_b = x4[xb_b + 3u];

        uint g_a = v >> 2;
        uint g_b = v_b >> 2;
        uint2 gqw_a = gqs[v];
        uint2 gqw_b = gqs[v_b];
        uint2 uqw_a = uqs[v];
        uint2 uqw_b = uqs[v_b];
        half2 gsb_a = gsb[g_a];
        half2 gsb_b = gsb[g_b];
        half2 usb_a = usb[g_a];
        half2 usb_b = usb[g_b];

        float4 xs_a = (x0_a + x1_a) + (x2_a + x3_a);
        float xsum_a = (xs_a.x + xs_a.y) + (xs_a.z + xs_a.w);
        float4 xs_b = (x0_b + x1_b) + (x2_b + x3_b);
        float xsum_b = (xs_b.x + xs_b.y) + (xs_b.z + xs_b.w);

        float gd_a = q4_u32_dot(gqw_a.x, x0_a, x1_a) + q4_u32_dot(gqw_a.y, x2_a, x3_a);
        float gd_b = q4_u32_dot(gqw_b.x, x0_b, x1_b) + q4_u32_dot(gqw_b.y, x2_b, x3_b);
        g_sum = fma(gd_a, float(gsb_a.x), fma(xsum_a, float(gsb_a.y), g_sum));
        g_sum = fma(gd_b, float(gsb_b.x), fma(xsum_b, float(gsb_b.y), g_sum));

        float ud_a = q4_u32_dot(uqw_a.x, x0_a, x1_a) + q4_u32_dot(uqw_a.y, x2_a, x3_a);
        float ud_b = q4_u32_dot(uqw_b.x, x0_b, x1_b) + q4_u32_dot(uqw_b.y, x2_b, x3_b);
        u_sum = fma(ud_a, float(usb_a.x), fma(xsum_a, float(usb_a.y), u_sum));
        u_sum = fma(ud_b, float(usb_b.x), fma(xsum_b, float(usb_b.y), u_sum));
    }
    for (; v < u2_per_row; v += 32u) {
        uint xbase = v << 2;
        float4 x0 = x4[xbase + 0u];
        float4 x1 = x4[xbase + 1u];
        float4 x2 = x4[xbase + 2u];
        float4 x3 = x4[xbase + 3u];
        uint g = v >> 2;

        uint2 gqw = gqs[v];
        uint2 uqw = uqs[v];
        half2 gsbi = gsb[g];
        half2 usbi = usb[g];

        float4 xs = (x0 + x1) + (x2 + x3);
        float x_sum = (xs.x + xs.y) + (xs.z + xs.w);

        float gd = q4_u32_dot(gqw.x, x0, x1) + q4_u32_dot(gqw.y, x2, x3);
        g_sum = fma(gd, float(gsbi.x), fma(x_sum, float(gsbi.y), g_sum));

        float ud = q4_u32_dot(uqw.x, x0, x1) + q4_u32_dot(uqw.y, x2, x3);
        u_sum = fma(ud, float(usbi.x), fma(x_sum, float(usbi.y), u_sum));
    }

    g_sum = simd_sum(g_sum);
    u_sum = simd_sum(u_sum);

    if (lane == 0u) {
        out[ulong(k_slot) * ulong(p.intermediate_size) + ulong(o)] = silu_f32(g_sum) * u_sum;
    }
}

// -----------------------------------------------------------------------------
// 26i. Qwen4 MoE Active Top-K Fused Gate + Up + SwiGLU (FP16 weights)
//      Grid: (ceil(intermediate_size / 8), top_k, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_moe_gate_up_swiglu_f16(
    device const float *x [[buffer(0)]],
    device const half *gate_w [[buffer(1)]],
    device const half *up_w [[buffer(2)]],
    device const uint *topk_ids [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Qwen4MoeGateUpParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint k_slot = tgid.y;
    if (k_slot >= p.top_k) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o = tgid.x * 8u + sg;
    if (o >= p.intermediate_size) {
        return;
    }

    uint eid = topk_ids[k_slot];
    ulong row_off = (ulong(eid) * ulong(p.intermediate_size) + ulong(o)) * ulong(p.in_features);
    device const half *gw = gate_w + row_off;
    device const half *uw = up_w + row_off;

    float g_sum = 0.0f;
    float u_sum = 0.0f;

    if ((p.in_features & 3u) == 0u) {
        uint vec_n = p.in_features >> 2;
        device const float4 *x4 = (device const float4 *)x;
        device const half4 *g4 = (device const half4 *)gw;
        device const half4 *u4 = (device const half4 *)uw;
        float4 g_acc = float4(0.0f);
        float4 u_acc = float4(0.0f);
        uint i = lane;
        for (; i + 32u < vec_n; i += 64u) {
            float4 xa = x4[i];
            float4 xb = x4[i + 32u];
            g_acc = fma(xa, float4(g4[i]), g_acc);
            g_acc = fma(xb, float4(g4[i + 32u]), g_acc);
            u_acc = fma(xa, float4(u4[i]), u_acc);
            u_acc = fma(xb, float4(u4[i + 32u]), u_acc);
        }
        for (; i < vec_n; i += 32u) {
            float4 xv = x4[i];
            g_acc = fma(xv, float4(g4[i]), g_acc);
            u_acc = fma(xv, float4(u4[i]), u_acc);
        }
        g_sum = (g_acc.x + g_acc.y) + (g_acc.z + g_acc.w);
        u_sum = (u_acc.x + u_acc.y) + (u_acc.z + u_acc.w);
    } else {
        for (uint k = lane; k < p.in_features; k += 32u) {
            float xv = x[k];
            g_sum = fma(xv, float(gw[k]), g_sum);
            u_sum = fma(xv, float(uw[k]), u_sum);
        }
    }

    g_sum = simd_sum(g_sum);
    u_sum = simd_sum(u_sum);

    if (lane == 0u) {
        out[ulong(k_slot) * ulong(p.intermediate_size) + ulong(o)] = silu_f32(g_sum) * u_sum;
    }
}

// -----------------------------------------------------------------------------
// 26j. Qwen4 MoE Active Top-K Down Projection + Weighted Combine (+ optional add_buf)
//      Q4G64 weights: ROWS_PER_SG=2, SG_PER_TG=8 (16 output rows/TG), 2x unrolled over
//      active experts on the inter=512 fast path (u2_per_row == 32), single simd_sum per row!
//      Grid: (ceil(hidden_size / 16), 1, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_moe_down_combine_q4g64(
    device const float *expert_act [[buffer(0)]],
    device const uint *experts_packed [[buffer(1)]],
    device const uint *topk_ids [[buffer(2)]],
    device const float *topk_weights [[buffer(3)]],
    device const float *add_buf [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant Qwen4MoeDownParams &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint lane = tid.x;
    uint sg = tid.y;
    uint o0 = (tgid.x * 8u + sg) * 2u;
    if (o0 >= p.hidden_size) {
        return;
    }
    uint o1 = o0 + 1u;
    bool has1 = (o1 < p.hidden_size);

    uint u2_per_row = p.groups_per_row << 2;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    if (u2_per_row == 32u) {
        // Exact fast path for Qwen4 moe_intermediate_size == 512 (32 lanes cover 100% of row).
        // 2x unrolled across active experts to keep 2 independent expert fetches in flight.
        uint g = lane >> 2;
        uint xb = lane << 2;
        uint k = 0u;
        for (; k + 1u < p.top_k; k += 2u) {
            uint eid_a = topk_ids[k];
            uint eid_b = topk_ids[k + 1u];
            float rw_a = topk_weights[k];
            float rw_b = topk_weights[k + 1u];

            device const float4 *xa =
                (device const float4 *)(expert_act + ulong(k) * ulong(p.intermediate_size));
            device const float4 *xb_ptr =
                (device const float4 *)(expert_act + ulong(k + 1u) * ulong(p.intermediate_size));

            float4 x0_a = xa[xb + 0u];
            float4 x1_a = xa[xb + 1u];
            float4 x2_a = xa[xb + 2u];
            float4 x3_a = xa[xb + 3u];
            float4 x0_b = xb_ptr[xb + 0u];
            float4 x1_b = xb_ptr[xb + 1u];
            float4 x2_b = xb_ptr[xb + 2u];
            float4 x3_b = xb_ptr[xb + 3u];

            device const uint *ea = experts_packed + ulong(eid_a) * ulong(p.expert_stride_u32);
            device const uint *eb = experts_packed + ulong(eid_b) * ulong(p.expert_stride_u32);
            device const uint2 *qs_a = ((device const uint2 *)(ea + p.down_qs_off)) + ulong(o0) * 32ul;
            device const half2 *sb_a = ((device const half2 *)(ea + p.down_sb_off)) + ulong(o0) * 8ul;
            device const uint2 *qs_b = ((device const uint2 *)(eb + p.down_qs_off)) + ulong(o0) * 32ul;
            device const half2 *sb_b = ((device const half2 *)(eb + p.down_sb_off)) + ulong(o0) * 8ul;

            uint2 qw0_a = qs_a[lane];
            half2 sb0_a = sb_a[g];
            uint2 qw0_b = qs_b[lane];
            half2 sb0_b = sb_b[g];
            uint2 qw1_a = has1 ? qs_a[32u + lane] : uint2(0u);
            half2 sb1_a = has1 ? sb_a[8u + g] : half2(0.0h);
            uint2 qw1_b = has1 ? qs_b[32u + lane] : uint2(0u);
            half2 sb1_b = has1 ? sb_b[8u + g] : half2(0.0h);

            float4 xs_a = (x0_a + x1_a) + (x2_a + x3_a);
            float xsum_a = (xs_a.x + xs_a.y) + (xs_a.z + xs_a.w);
            float4 xs_b = (x0_b + x1_b) + (x2_b + x3_b);
            float xsum_b = (xs_b.x + xs_b.y) + (xs_b.z + xs_b.w);

            float d0_a = q4_u32_dot(qw0_a.x, x0_a, x1_a) + q4_u32_dot(qw0_a.y, x2_a, x3_a);
            float d0_b = q4_u32_dot(qw0_b.x, x0_b, x1_b) + q4_u32_dot(qw0_b.y, x2_b, x3_b);
            sum0 = fma(rw_a, fma(d0_a, float(sb0_a.x), xsum_a * float(sb0_a.y)), sum0);
            sum0 = fma(rw_b, fma(d0_b, float(sb0_b.x), xsum_b * float(sb0_b.y)), sum0);

            if (has1) {
                float d1_a = q4_u32_dot(qw1_a.x, x0_a, x1_a) + q4_u32_dot(qw1_a.y, x2_a, x3_a);
                float d1_b = q4_u32_dot(qw1_b.x, x0_b, x1_b) + q4_u32_dot(qw1_b.y, x2_b, x3_b);
                sum1 = fma(rw_a, fma(d1_a, float(sb1_a.x), xsum_a * float(sb1_a.y)), sum1);
                sum1 = fma(rw_b, fma(d1_b, float(sb1_b.x), xsum_b * float(sb1_b.y)), sum1);
            }
        }
        if (k < p.top_k) {
            uint eid = topk_ids[k];
            float rw = topk_weights[k];
            device const float4 *x4 =
                (device const float4 *)(expert_act + ulong(k) * ulong(p.intermediate_size));
            float4 x0 = x4[xb + 0u];
            float4 x1 = x4[xb + 1u];
            float4 x2 = x4[xb + 2u];
            float4 x3 = x4[xb + 3u];
            device const uint *eb = experts_packed + ulong(eid) * ulong(p.expert_stride_u32);
            device const uint2 *qs0 = ((device const uint2 *)(eb + p.down_qs_off)) + ulong(o0) * 32ul;
            device const half2 *sb0 = ((device const half2 *)(eb + p.down_sb_off)) + ulong(o0) * 8ul;
            uint2 qw0 = qs0[lane];
            half2 s0 = sb0[g];
            float4 xs = (x0 + x1) + (x2 + x3);
            float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            float d0 = q4_u32_dot(qw0.x, x0, x1) + q4_u32_dot(qw0.y, x2, x3);
            sum0 = fma(rw, fma(d0, float(s0.x), xsum * float(s0.y)), sum0);
            if (has1) {
                uint2 qw1 = qs0[32u + lane];
                half2 s1 = sb0[8u + g];
                float d1 = q4_u32_dot(qw1.x, x0, x1) + q4_u32_dot(qw1.y, x2, x3);
                sum1 = fma(rw, fma(d1, float(s1.x), xsum * float(s1.y)), sum1);
            }
        }
    } else {
        for (uint k = 0u; k < p.top_k; k++) {
            uint eid = topk_ids[k];
            float rw = topk_weights[k];
            device const float4 *x4 =
                (device const float4 *)(expert_act + ulong(k) * ulong(p.intermediate_size));
            device const uint *eb = experts_packed + ulong(eid) * ulong(p.expert_stride_u32);
            device const uint2 *qs0 =
                ((device const uint2 *)(eb + p.down_qs_off)) + ulong(o0) * ulong(u2_per_row);
            device const uint2 *qs1 = has1 ? (qs0 + ulong(u2_per_row)) : qs0;
            device const half2 *sb0 =
                ((device const half2 *)(eb + p.down_sb_off)) + ulong(o0) * ulong(p.groups_per_row);
            device const half2 *sb1 = has1 ? (sb0 + ulong(p.groups_per_row)) : sb0;

            for (uint v = lane; v < u2_per_row; v += 32u) {
                uint xb = v << 2;
                float4 x0 = x4[xb + 0u];
                float4 x1 = x4[xb + 1u];
                float4 x2 = x4[xb + 2u];
                float4 x3 = x4[xb + 3u];
                uint g = v >> 2;
                uint2 qw0 = qs0[v];
                half2 s0 = sb0[g];
                float4 xs = (x0 + x1) + (x2 + x3);
                float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                float d0 = q4_u32_dot(qw0.x, x0, x1) + q4_u32_dot(qw0.y, x2, x3);
                sum0 = fma(rw, fma(d0, float(s0.x), xsum * float(s0.y)), sum0);
                if (has1) {
                    uint2 qw1 = qs1[v];
                    half2 s1 = sb1[g];
                    float d1 = q4_u32_dot(qw1.x, x0, x1) + q4_u32_dot(qw1.y, x2, x3);
                    sum1 = fma(rw, fma(d1, float(s1.x), xsum * float(s1.y)), sum1);
                }
            }
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    if (lane == 0u) {
        out[o0] = sum0 + ((p.has_add != 0u) ? add_buf[o0] : 0.0f);
        if (has1) {
            out[o1] = sum1 + ((p.has_add != 0u) ? add_buf[o1] : 0.0f);
        }
    }
}

// -----------------------------------------------------------------------------
// 26k. Qwen4 MoE Active Top-K Down Projection + Weighted Combine (FP16 weights)
//      Grid: (ceil(hidden_size / 16), 1, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_moe_down_combine_f16(
    device const float *expert_act [[buffer(0)]],
    device const half *down_w [[buffer(1)]],
    device const uint *topk_ids [[buffer(2)]],
    device const float *topk_weights [[buffer(3)]],
    device const float *add_buf [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant Qwen4MoeDownParams &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint lane = tid.x;
    uint sg = tid.y;
    uint o0 = (tgid.x * 8u + sg) * 2u;
    if (o0 >= p.hidden_size) {
        return;
    }
    uint o1 = o0 + 1u;
    bool has1 = (o1 < p.hidden_size);

    ulong expert_stride = ulong(p.hidden_size) * ulong(p.intermediate_size);
    float sum0 = 0.0f;
    float sum1 = 0.0f;

    if ((p.intermediate_size & 3u) == 0u) {
        uint vec_n = p.intermediate_size >> 2;
        for (uint k = 0u; k < p.top_k; k++) {
            uint eid = topk_ids[k];
            float rw = topk_weights[k];
            device const float4 *x4 =
                (device const float4 *)(expert_act + ulong(k) * ulong(p.intermediate_size));
            device const half4 *w0 =
                (device const half4 *)(down_w + ulong(eid) * expert_stride +
                                       ulong(o0) * ulong(p.intermediate_size));
            device const half4 *w1 = has1 ? (w0 + ulong(vec_n)) : w0;
            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);
            for (uint i = lane; i < vec_n; i += 32u) {
                float4 xv = x4[i];
                acc0 = fma(xv, float4(w0[i]), acc0);
                if (has1) {
                    acc1 = fma(xv, float4(w1[i]), acc1);
                }
            }
            sum0 = fma(rw, (acc0.x + acc0.y) + (acc0.z + acc0.w), sum0);
            if (has1) {
                sum1 = fma(rw, (acc1.x + acc1.y) + (acc1.z + acc1.w), sum1);
            }
        }
    } else {
        for (uint k = 0u; k < p.top_k; k++) {
            uint eid = topk_ids[k];
            float rw = topk_weights[k];
            device const float *xk = expert_act + ulong(k) * ulong(p.intermediate_size);
            device const half *w0 =
                down_w + ulong(eid) * expert_stride + ulong(o0) * ulong(p.intermediate_size);
            device const half *w1 = has1 ? (w0 + ulong(p.intermediate_size)) : w0;
            float p0 = 0.0f;
            float p1 = 0.0f;
            for (uint i = lane; i < p.intermediate_size; i += 32u) {
                float xv = xk[i];
                p0 = fma(xv, float(w0[i]), p0);
                if (has1) {
                    p1 = fma(xv, float(w1[i]), p1);
                }
            }
            sum0 = fma(rw, p0, sum0);
            if (has1) {
                sum1 = fma(rw, p1, sum1);
            }
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    if (lane == 0u) {
        out[o0] = sum0 + ((p.has_add != 0u) ? add_buf[o0] : 0.0f);
        if (has1) {
            out[o1] = sum1 + ((p.has_add != 0u) ? add_buf[o1] : 0.0f);
        }
    }
}

// -----------------------------------------------------------------------------
// 26l. Qwen4 Shared Expert Down Projection * sigmoid(shared_gate_logit[0]) (Q4G64)
//      Grid: (ceil(hidden_size / 16), 1, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_shared_down_gated_q4g64(
    device const float *x [[buffer(0)]],
    device const uint *w_qs [[buffer(1)]],
    device const half2 *w_sb [[buffer(2)]],
    device const float *gate_logit [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Qwen4SharedDownParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint lane = tid.x;
    uint sg = tid.y;
    uint o0 = (tgid.x * 8u + sg) * 2u;
    if (o0 >= p.hidden_size) {
        return;
    }
    uint o1 = o0 + 1u;
    bool has1 = (o1 < p.hidden_size);

    uint u2_per_row = p.groups_per_row << 2;
    device const float4 *x4 = (device const float4 *)x;
    device const uint2 *qs_all = (device const uint2 *)w_qs;
    device const uint2 *qs0 = qs_all + ulong(o0) * ulong(u2_per_row);
    device const uint2 *qs1 = has1 ? (qs_all + ulong(o1) * ulong(u2_per_row)) : qs0;
    device const half2 *sb0 = w_sb + ulong(o0) * ulong(p.groups_per_row);
    device const half2 *sb1 = has1 ? (w_sb + ulong(o1) * ulong(p.groups_per_row)) : sb0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (uint v = lane; v < u2_per_row; v += 32u) {
        uint xb = v << 2;
        float4 x0 = x4[xb + 0u];
        float4 x1 = x4[xb + 1u];
        float4 x2 = x4[xb + 2u];
        float4 x3 = x4[xb + 3u];
        uint g = v >> 2;
        uint2 qw0 = qs0[v];
        half2 s0 = sb0[g];
        float4 xs = (x0 + x1) + (x2 + x3);
        float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        float d0 = q4_u32_dot(qw0.x, x0, x1) + q4_u32_dot(qw0.y, x2, x3);
        sum0 = fma(d0, float(s0.x), fma(xsum, float(s0.y), sum0));
        if (has1) {
            uint2 qw1 = qs1[v];
            half2 s1 = sb1[g];
            float d1 = q4_u32_dot(qw1.x, x0, x1) + q4_u32_dot(qw1.y, x2, x3);
            sum1 = fma(d1, float(s1.x), fma(xsum, float(s1.y), sum1));
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    if (lane == 0u) {
        float g_scale = sigmoid_f32(gate_logit[0]);
        out[o0] = sum0 * g_scale;
        if (has1) {
            out[o1] = sum1 * g_scale;
        }
    }
}

// -----------------------------------------------------------------------------
// 26m. Qwen4 Shared Expert Down Projection * sigmoid(shared_gate_logit[0]) (FP16)
//      Grid: (ceil(hidden_size / 16), 1, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_shared_down_gated_f16(
    device const float *x [[buffer(0)]],
    device const half *w [[buffer(1)]],
    device const float *gate_logit [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Qwen4SharedDownParams &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint lane = tid.x;
    uint sg = tid.y;
    uint o0 = (tgid.x * 8u + sg) * 2u;
    if (o0 >= p.hidden_size) {
        return;
    }
    uint o1 = o0 + 1u;
    bool has1 = (o1 < p.hidden_size);

    device const half *w0 = w + ulong(o0) * ulong(p.intermediate_size);
    device const half *w1 = has1 ? (w + ulong(o1) * ulong(p.intermediate_size)) : w0;
    float sum0 = 0.0f;
    float sum1 = 0.0f;

    if ((p.intermediate_size & 3u) == 0u) {
        uint vec_n = p.intermediate_size >> 2;
        device const float4 *x4 = (device const float4 *)x;
        device const half4 *w0_4 = (device const half4 *)w0;
        device const half4 *w1_4 = (device const half4 *)w1;
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        for (uint i = lane; i < vec_n; i += 32u) {
            float4 xv = x4[i];
            acc0 = fma(xv, float4(w0_4[i]), acc0);
            if (has1) {
                acc1 = fma(xv, float4(w1_4[i]), acc1);
            }
        }
        sum0 = (acc0.x + acc0.y) + (acc0.z + acc0.w);
        sum1 = (acc1.x + acc1.y) + (acc1.z + acc1.w);
    } else {
        for (uint i = lane; i < p.intermediate_size; i += 32u) {
            float xv = x[i];
            sum0 = fma(xv, float(w0[i]), sum0);
            if (has1) {
                sum1 = fma(xv, float(w1[i]), sum1);
            }
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    if (lane == 0u) {
        float g_scale = sigmoid_f32(gate_logit[0]);
        out[o0] = sum0 * g_scale;
        if (has1) {
            out[o1] = sum1 * g_scale;
        }
    }
}

// -----------------------------------------------------------------------------
// 26n. High-Occupancy 1-Row-Per-Simdgroup FP16 GEMV (4 SGs/TG = 4 rows/TG)
//      Ideal for small-N projections like MoE router+shared_gate ([257, 2048] -> 65 TGs)
//      and GDN in_proj_ab ([64, 2048] -> 16 TGs) to saturate all 40 M5 Max cores.
//      Grid: (ceil(out_features / 4), 1, 1), Threadgroup: (32, 4, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_linear_f16_1row_f32(
    device const float *x [[buffer(0)]],
    device const half *w [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant LinearF16Params &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint lane = tid.x;
    uint sg = tid.y;
    uint o = tgid.x * tgs.y + sg;
    if (o >= p.out_features) {
        return;
    }

    device const half *w_row = w + ulong(o) * ulong(p.in_features);
    float sum = 0.0f;

    if ((p.in_features & 3u) == 0u) {
        uint vec_n = p.in_features >> 2;
        device const float4 *x4 = (device const float4 *)x;
        device const half4 *w4 = (device const half4 *)w_row;
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        uint i = lane;
        for (; i + 32u < vec_n; i += 64u) {
            acc0 = fma(x4[i], float4(w4[i]), acc0);
            acc1 = fma(x4[i + 32u], float4(w4[i + 32u]), acc1);
        }
        for (; i < vec_n; i += 32u) {
            acc0 = fma(x4[i], float4(w4[i]), acc0);
        }
        float4 tot = acc0 + acc1;
        sum = (tot.x + tot.y) + (tot.z + tot.w);
    } else {
        for (uint k = lane; k < p.in_features; k += 32u) {
            sum = fma(x[k], float(w_row[k]), sum);
        }
    }

    sum = simd_sum(sum);
    if (lane == 0u) {
        out[o] = sum;
    }
}

// -----------------------------------------------------------------------------
// 26o. GQA-4-Per-Simdgroup Split-KV Stage 1 for head_dim == 256 (Qwen4 16Q / 2KV)
//      1 simdgroup handles 4 Q heads sharing the same KV head, reading each FP16 K and V
//      vector ONCE from unified memory (4x less KV DRAM traffic at ctx=2048..8192!).
//      Grid: (num_q_heads / 4, num_splits, 1), Threadgroup: (32, 1, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_gqa4_hd256_splitkv_part_f16(
    device const float *q [[buffer(0)]],
    device const half *k_cache [[buffer(1)]],
    device const half *v_cache [[buffer(2)]],
    device const uint *slot_pos [[buffer(3)]],
    device float *partial_out [[buffer(4)]],
    device float2 *partial_lse [[buffer(5)]],
    constant GqaSplitKvParams &p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint q_blk = tgid.x;
    uint split_idx = tgid.y;
    uint row = tgid.z;
    uint qh0 = q_blk * 4u;
    if (qh0 + 3u >= p.num_q_heads || split_idx >= p.num_splits || row >= p.rows) {
        return;
    }

    uint slot = slot_pos[row * 2u];
    uint pos = slot_pos[row * 2u + 1u];
    uint kv_len = pos + 1u;

    uint chunk = (kv_len + p.num_splits - 1u) / p.num_splits;
    uint k_start = split_idx * chunk;
    uint k_end = min(k_start + chunk, kv_len);

    ulong sf0 = (ulong(row) * ulong(p.num_q_heads) + ulong(qh0 + 0u)) * ulong(p.num_splits) + ulong(split_idx);
    ulong sf1 = (ulong(row) * ulong(p.num_q_heads) + ulong(qh0 + 1u)) * ulong(p.num_splits) + ulong(split_idx);
    ulong sf2 = (ulong(row) * ulong(p.num_q_heads) + ulong(qh0 + 2u)) * ulong(p.num_splits) + ulong(split_idx);
    ulong sf3 = (ulong(row) * ulong(p.num_q_heads) + ulong(qh0 + 3u)) * ulong(p.num_splits) + ulong(split_idx);

    if (k_start >= k_end) {
        if (lane == 0u) {
            partial_lse[sf0] = float2(-FLT_MAX, 0.0f);
            partial_lse[sf1] = float2(-FLT_MAX, 0.0f);
            partial_lse[sf2] = float2(-FLT_MAX, 0.0f);
            partial_lse[sf3] = float2(-FLT_MAX, 0.0f);
        }
        return;
    }

    uint group_size = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh0 / group_size;
    float scale = rsqrt(256.0f);

    ulong q_base = (ulong(row) * ulong(p.num_q_heads) + ulong(qh0)) * 256ul;
    device const float4 *q0p = (device const float4 *)(q + q_base + 0ul);
    device const float4 *q1p = (device const float4 *)(q + q_base + 256ul);
    device const float4 *q2p = (device const float4 *)(q + q_base + 512ul);
    device const float4 *q3p = (device const float4 *)(q + q_base + 768ul);

    float4 q0_lo = q0p[lane], q0_hi = q0p[lane + 32u];
    float4 q1_lo = q1p[lane], q1_hi = q1p[lane + 32u];
    float4 q2_lo = q2p[lane], q2_hi = q2p[lane + 32u];
    float4 q3_lo = q3p[lane], q3_hi = q3p[lane + 32u];

    float4 a0_lo = float4(0.0f), a0_hi = float4(0.0f);
    float4 a1_lo = float4(0.0f), a1_hi = float4(0.0f);
    float4 a2_lo = float4(0.0f), a2_hi = float4(0.0f);
    float4 a3_lo = float4(0.0f), a3_hi = float4(0.0f);

    float m0 = -FLT_MAX, m1 = -FLT_MAX, m2 = -FLT_MAX, m3 = -FLT_MAX;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    ulong kv_head_base =
        ((ulong(slot) * ulong(p.num_layers) + ulong(p.layer_idx)) * ulong(p.num_kv_heads) +
         ulong(kvh)) *
        ulong(p.capacity) * 256ul;

    for (uint k_pos = k_start; k_pos < k_end; k_pos++) {
        ulong kv_off = kv_head_base + ulong(k_pos) * 256ul;
        device const half4 *k4 = (device const half4 *)(k_cache + kv_off);
        device const half4 *v4 = (device const half4 *)(v_cache + kv_off);
        float4 kv_lo = float4(k4[lane]);
        float4 kv_hi = float4(k4[lane + 32u]);
        float4 vv_lo = float4(v4[lane]);
        float4 vv_hi = float4(v4[lane + 32u]);

        {
            float s = simd_sum(dot(q0_lo, kv_lo) + dot(q0_hi, kv_hi)) * scale;
            float nm = max(m0, s);
            float al = (d0 == 0.0f) ? 0.0f : exp(m0 - nm);
            float pr = exp(s - nm);
            d0 = d0 * al + pr;
            m0 = nm;
            a0_lo = a0_lo * al + pr * vv_lo;
            a0_hi = a0_hi * al + pr * vv_hi;
        }
        {
            float s = simd_sum(dot(q1_lo, kv_lo) + dot(q1_hi, kv_hi)) * scale;
            float nm = max(m1, s);
            float al = (d1 == 0.0f) ? 0.0f : exp(m1 - nm);
            float pr = exp(s - nm);
            d1 = d1 * al + pr;
            m1 = nm;
            a1_lo = a1_lo * al + pr * vv_lo;
            a1_hi = a1_hi * al + pr * vv_hi;
        }
        {
            float s = simd_sum(dot(q2_lo, kv_lo) + dot(q2_hi, kv_hi)) * scale;
            float nm = max(m2, s);
            float al = (d2 == 0.0f) ? 0.0f : exp(m2 - nm);
            float pr = exp(s - nm);
            d2 = d2 * al + pr;
            m2 = nm;
            a2_lo = a2_lo * al + pr * vv_lo;
            a2_hi = a2_hi * al + pr * vv_hi;
        }
        {
            float s = simd_sum(dot(q3_lo, kv_lo) + dot(q3_hi, kv_hi)) * scale;
            float nm = max(m3, s);
            float al = (d3 == 0.0f) ? 0.0f : exp(m3 - nm);
            float pr = exp(s - nm);
            d3 = d3 * al + pr;
            m3 = nm;
            a3_lo = a3_lo * al + pr * vv_lo;
            a3_hi = a3_hi * al + pr * vv_hi;
        }
    }

    device float4 *po0 = (device float4 *)(partial_out + sf0 * 256ul);
    device float4 *po1 = (device float4 *)(partial_out + sf1 * 256ul);
    device float4 *po2 = (device float4 *)(partial_out + sf2 * 256ul);
    device float4 *po3 = (device float4 *)(partial_out + sf3 * 256ul);
    po0[lane] = a0_lo; po0[lane + 32u] = a0_hi;
    po1[lane] = a1_lo; po1[lane + 32u] = a1_hi;
    po2[lane] = a2_lo; po2[lane + 32u] = a2_hi;
    po3[lane] = a3_lo; po3[lane + 32u] = a3_hi;

    if (lane == 0u) {
        partial_lse[sf0] = float2(m0, d0);
        partial_lse[sf1] = float2(m1, d1);
        partial_lse[sf2] = float2(m2, d2);
        partial_lse[sf3] = float2(m3, d3);
    }
}

// -----------------------------------------------------------------------------
// 26p. Generalized Multi-Simdgroup GQA Split-KV Stage 1 for head_dim == 256
//      Handles arbitrary GQA ratios (e.g. GQA-6 for Qwen 27B 24Q/4KV: 2 simdgroups/TG
//      each holding 3 Q heads in registers with zero threadgroup memory and zero spills,
//      sharing the same KV head in L1 on the same GPU core -> 6x less KV DRAM traffic!).
//      Grid: (num_kv_heads * chunks_per_kv, num_splits, rows), Threadgroup: (32, sgs_per_tg, 1)
// -----------------------------------------------------------------------------
template <uint G>
inline void qwen4_gqa_hd256_splitkv_core(
    device const float *q,
    device const half *k_cache,
    device const half *v_cache,
    device float *partial_out,
    device float2 *partial_lse,
    constant GqaSplitKvParams &p,
    uint row,
    uint slot,
    uint kvh,
    uint qh_start,
    uint split_idx,
    uint k_start,
    uint k_end,
    uint lane
) {
    if (k_start >= k_end) {
        if (lane == 0u) {
            #pragma unroll
            for (uint g = 0u; g < G; g++) {
                ulong sf = (ulong(row) * ulong(p.num_q_heads) + ulong(qh_start + g)) *
                               ulong(p.num_splits) +
                           ulong(split_idx);
                partial_lse[sf] = float2(-FLT_MAX, 0.0f);
            }
        }
        return;
    }

    float scale = rsqrt(256.0f);

    float4 q_lo[G];
    float4 q_hi[G];
    float4 a_lo[G];
    float4 a_hi[G];
    float m[G];
    float d[G];
    #pragma unroll
    for (uint g = 0u; g < G; g++) {
        ulong q_base = (ulong(row) * ulong(p.num_q_heads) + ulong(qh_start + g)) * 256ul;
        device const float4 *qp = (device const float4 *)(q + q_base);
        q_lo[g] = qp[lane];
        q_hi[g] = qp[lane + 32u];
        a_lo[g] = float4(0.0f);
        a_hi[g] = float4(0.0f);
        m[g] = -FLT_MAX;
        d[g] = 0.0f;
    }

    ulong kv_head_base =
        ((ulong(slot) * ulong(p.num_layers) + ulong(p.layer_idx)) * ulong(p.num_kv_heads) +
         ulong(kvh)) *
        ulong(p.capacity) * 256ul;

    for (uint k_pos = k_start; k_pos < k_end; k_pos++) {
        ulong kv_off = kv_head_base + ulong(k_pos) * 256ul;
        device const half4 *k4 = (device const half4 *)(k_cache + kv_off);
        device const half4 *v4 = (device const half4 *)(v_cache + kv_off);
        float4 kv_lo = float4(k4[lane]);
        float4 kv_hi = float4(k4[lane + 32u]);
        float4 vv_lo = float4(v4[lane]);
        float4 vv_hi = float4(v4[lane + 32u]);

        #pragma unroll
        for (uint g = 0u; g < G; g++) {
            float s = simd_sum(dot(q_lo[g], kv_lo) + dot(q_hi[g], kv_hi)) * scale;
            float nm = max(m[g], s);
            float al = (d[g] == 0.0f) ? 0.0f : exp(m[g] - nm);
            float pr = exp(s - nm);
            d[g] = d[g] * al + pr;
            m[g] = nm;
            a_lo[g] = a_lo[g] * al + pr * vv_lo;
            a_hi[g] = a_hi[g] * al + pr * vv_hi;
        }
    }

    #pragma unroll
    for (uint g = 0u; g < G; g++) {
        ulong sf = (ulong(row) * ulong(p.num_q_heads) + ulong(qh_start + g)) *
                       ulong(p.num_splits) +
                   ulong(split_idx);
        device float4 *po = (device float4 *)(partial_out + sf * 256ul);
        po[lane] = a_lo[g];
        po[lane + 32u] = a_hi[g];
        if (lane == 0u) {
            partial_lse[sf] = float2(m[g], d[g]);
        }
    }
}

kernel void siphon_qwen4_gqa_hd256_splitkv_part_f16(
    device const float *q [[buffer(0)]],
    device const half *k_cache [[buffer(1)]],
    device const half *v_cache [[buffer(2)]],
    device const uint *slot_pos [[buffer(3)]],
    device float *partial_out [[buffer(4)]],
    device float2 *partial_lse [[buffer(5)]],
    constant GqaSplitKvParams &p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgs [[threads_per_threadgroup]]
) {
    uint split_idx = tgid.y;
    uint row = tgid.z;
    if (split_idx >= p.num_splits || row >= p.rows) {
        return;
    }

    uint lane = tid.x;
    uint sg = tid.y;
    uint sgs_per_tg = tgs.y;
    uint group_size = p.num_q_heads / p.num_kv_heads;
    uint q_per_sg = ((group_size % 3u) == 0u && (group_size & 3u) != 0u) ? 3u : min(group_size, 4u);
    uint total_sgs_per_kv = (group_size + q_per_sg - 1u) / q_per_sg;
    uint chunks_per_kv = (total_sgs_per_kv + sgs_per_tg - 1u) / sgs_per_tg;
    uint kvh = tgid.x / chunks_per_kv;
    if (kvh >= p.num_kv_heads) {
        return;
    }
    uint chunk_idx = tgid.x - kvh * chunks_per_kv;
    uint sg_in_kv = chunk_idx * sgs_per_tg + sg;
    uint qh_start = kvh * group_size + sg_in_kv * q_per_sg;
    uint kv_q_end = (kvh + 1u) * group_size;
    if (qh_start >= kv_q_end) {
        return;
    }
    uint qh_end = min(qh_start + q_per_sg, kv_q_end);
    uint qh_count = qh_end - qh_start;

    uint slot = slot_pos[row * 2u];
    uint pos = slot_pos[row * 2u + 1u];
    uint kv_len = pos + 1u;

    uint chunk = (kv_len + p.num_splits - 1u) / p.num_splits;
    uint k_start = split_idx * chunk;
    uint k_end = min(k_start + chunk, kv_len);

    switch (qh_count) {
        case 3u:
            qwen4_gqa_hd256_splitkv_core<3u>(
                q, k_cache, v_cache, partial_out, partial_lse, p, row, slot,
                kvh, qh_start, split_idx, k_start, k_end, lane);
            break;
        case 4u:
            qwen4_gqa_hd256_splitkv_core<4u>(
                q, k_cache, v_cache, partial_out, partial_lse, p, row, slot,
                kvh, qh_start, split_idx, k_start, k_end, lane);
            break;
        case 2u:
            qwen4_gqa_hd256_splitkv_core<2u>(
                q, k_cache, v_cache, partial_out, partial_lse, p, row, slot,
                kvh, qh_start, split_idx, k_start, k_end, lane);
            break;
        default:
            qwen4_gqa_hd256_splitkv_core<1u>(
                q, k_cache, v_cache, partial_out, partial_lse, p, row, slot,
                kvh, qh_start, split_idx, k_start, k_end, lane);
            break;
    }
}


// =============================================================================
// 27. High-Throughput Bandwidth Optimizations (2-Stage Argmax, Fused QKV RoPE,
//     1-SG Short-Ctx GQA, Fused Ring-Conv+Split-GDN+RMSNorm-OutProj,
//     Fused Gated GQA, Inline-Router MoE GateUp, Fused-Shared MoE Down)
// =============================================================================

struct ArgmaxPartParams {
    uint rows;
    uint vocab_size;
    uint num_parts;
    uint _pad;
};

struct Qwen4GdnSplitParams {
    uint num_k_heads;
    uint num_v_heads;
    uint head_k_dim;
    uint head_v_dim;
    float eps;
    uint gate_is_sigmoid;
    uint conv_ring;
    uint splits_per_head;
};

struct Qwen4GdnOutProjParams {
    uint in_features;
    uint out_features;
    uint groups_per_row;
    uint head_v_dim;
    uint num_v_heads;
    uint splits_per_head;
    float eps;
    uint u2_head_shift;
};

struct Qwen4GdnInProjFusedParams {
    uint in_features;
    uint qkvz_out;
    uint ab_out;
    uint qkvz_groups_per_row;
    uint ab_tgs;
    uint _p0;
    uint _p1;
    uint _p2;
};

struct Qwen4MoeRoutedGateUpParams {
    uint in_features;
    uint intermediate_size;
    uint groups_per_row;
    uint num_experts;
    uint top_k;
    uint norm_topk_prob;
    uint expert_stride_u32;
    uint up_qs_off;
    uint gate_sb_off;
    uint up_sb_off;
    uint _p0;
    uint _p1;
};

struct Qwen4MoeDownFusedParams {
    uint intermediate_size;
    uint shared_intermediate_size;
    uint hidden_size;
    uint groups_per_row;
    uint shared_groups_per_row;
    uint top_k;
    uint expert_stride_u32;
    uint down_qs_off;
    uint down_sb_off;
    uint _p0;
    uint _p1;
    uint _p2;
};

// -----------------------------------------------------------------------------
// 27a. 2-Stage Parallel Vectorized GPU Argmax (saturates all 40 M5 Max cores!)
//      Stage 1 Grid: (num_parts, rows, 1), TG: (256, 1, 1)
//      Stage 2 Grid: (rows, 1, 1), TG: (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void siphon_argmax_part_f32(
    device const float *logits [[buffer(0)]],
    device float *part_vals [[buffer(1)]],
    device uint *part_idxs [[buffer(2)]],
    constant ArgmaxPartParams &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint part = tgid.x;
    uint row = tgid.y;
    if (part >= p.num_parts || row >= p.rows) {
        return;
    }

    uint chunk4 = (((p.vocab_size + p.num_parts - 1u) / p.num_parts) + 3u) & ~3u;
    uint start = part * chunk4;
    uint end = min(start + chunk4, p.vocab_size);
    device const float *row_logits = logits + ulong(row) * ulong(p.vocab_size);

    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;

    if (start < end) {
        uint end4 = end & ~3u;
        uint start4 = start >> 2;
        uint end4_vec = end4 >> 2;
        device const float4 *l4 = (device const float4 *)row_logits;
        for (uint vi = start4 + tid; vi < end4_vec; vi += 256u) {
            float4 v = l4[vi];
            uint base_i = vi << 2;
            if (v.x > best_v || (v.x == best_v && base_i < best_i)) {
                best_v = v.x;
                best_i = base_i;
            }
            if (v.y > best_v || (v.y == best_v && (base_i + 1u) < best_i)) {
                best_v = v.y;
                best_i = base_i + 1u;
            }
            if (v.z > best_v || (v.z == best_v && (base_i + 2u) < best_i)) {
                best_v = v.z;
                best_i = base_i + 2u;
            }
            if (v.w > best_v || (v.w == best_v && (base_i + 3u) < best_i)) {
                best_v = v.w;
                best_i = base_i + 3u;
            }
        }
        uint tail_start = max(start, end4);
        for (uint i = tail_start + tid; i < end; i += 256u) {
            float v = row_logits[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }

    float sg_max = simd_max(best_v);
    uint cand_i = (best_v == sg_max) ? best_i : 0xFFFFFFFFu;
    uint sg_idx = simd_min(cand_i);

    threadgroup float tg_val[8];
    threadgroup uint tg_idx[8];
    if (lane == 0u) {
        tg_val[sg] = sg_max;
        tg_idx[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float v = (lane < 8u) ? tg_val[lane] : -INFINITY;
        uint idx = (lane < 8u) ? tg_idx[lane] : 0xFFFFFFFFu;
        float g_max = simd_max(v);
        uint g_cand = (v == g_max) ? idx : 0xFFFFFFFFu;
        uint g_idx = simd_min(g_cand);
        if (lane == 0u) {
            ulong out_off = ulong(row) * ulong(p.num_parts) + ulong(part);
            part_vals[out_off] = g_max;
            part_idxs[out_off] = g_idx;
        }
    }
}

kernel void siphon_argmax_reduce_f32(
    device const float *part_vals [[buffer(0)]],
    device const uint *part_idxs [[buffer(1)]],
    device uint *out_tokens [[buffer(2)]],
    constant ArgmaxPartParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) {
        return;
    }
    ulong base = ulong(row) * ulong(p.num_parts);
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < p.num_parts; i += 128u) {
        float v = part_vals[base + ulong(i)];
        uint idx = part_idxs[base + ulong(i)];
        if (idx != 0xFFFFFFFFu && (v > best_v || (v == best_v && idx < best_i))) {
            best_v = v;
            best_i = idx;
        }
    }

    float sg_max = simd_max(best_v);
    uint cand_i = (best_v == sg_max) ? best_i : 0xFFFFFFFFu;
    uint sg_idx = simd_min(cand_i);

    threadgroup float tg_val[4];
    threadgroup uint tg_idx[4];
    if (lane == 0u) {
        tg_val[sg] = sg_max;
        tg_idx[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float v = (lane < 4u) ? tg_val[lane] : -INFINITY;
        uint idx = (lane < 4u) ? tg_idx[lane] : 0xFFFFFFFFu;
        float g_max = simd_max(v);
        uint g_cand = (v == g_max) ? idx : 0xFFFFFFFFu;
        uint g_idx = simd_min(g_cand);
        if (lane == 0u) {
            out_tokens[row] = (g_idx == 0xFFFFFFFFu) ? 0u : g_idx;
        }
    }
}

// -----------------------------------------------------------------------------
// 27b. Fused Packed-QKV QK-RMSNorm + NeoX RoPE + F16 KV Cache Write
//      Reads packed qkv [rows, q_dim + 2*kv_dim], writes q_out [rows, q_dim] + KV cache.
//      Grid: (num_q_heads + num_kv_heads, rows, 1), Threadgroup: (32, 1, 1)
// -----------------------------------------------------------------------------
kernel void siphon_rope_kv_write_qkv_f16(
    device const float *qkv [[buffer(0)]],
    device float *q_out [[buffer(1)]],
    device const float *q_norm [[buffer(2)]],
    device const float *k_norm [[buffer(3)]],
    device half *k_cache [[buffer(4)]],
    device half *v_cache [[buffer(5)]],
    device const uint *slot_pos [[buffer(6)]],
    constant RopeKvParams &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint row = tgid.y;
    if (row >= p.rows || h >= p.num_q_heads + p.num_kv_heads) {
        return;
    }
    uint slot = slot_pos[row * 2u];
    uint pos = slot_pos[row * 2u + 1u];
    uint half_dim = p.head_dim >> 1;
    float log_theta = log(p.rope_theta);
    bool has_qk_norm = (p.flags & 1u) != 0u;
    float norm_bias = ((p.flags & 2u) != 0u) ? 1.0f : 0.0f;

    uint q_dim = p.num_q_heads * p.head_dim;
    uint kv_dim = p.num_kv_heads * p.head_dim;
    ulong row_in_base = ulong(row) * ulong(q_dim + 2u * kv_dim);

    threadgroup float buf[256];

    if (h < p.num_q_heads) {
        ulong q_in = row_in_base + ulong(h) * ulong(p.head_dim);
        ulong q_dst = (ulong(row) * ulong(p.num_q_heads) + ulong(h)) * ulong(p.head_dim);
        float sum_sq = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float val = qkv[q_in + ulong(d)];
            buf[d] = val;
            sum_sq = fma(val, val, sum_sq);
        }
        if (has_qk_norm) {
            float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.head_dim) + p.rms_eps);
            for (uint d = lane; d < p.head_dim; d += 32u) {
                buf[d] = buf[d] * inv_rms * (norm_bias + q_norm[d]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = lane; i < half_dim; i += 32u) {
            float freq = exp(-log_theta * (2.0f * float(i)) / float(p.head_dim));
            float angle = float(pos) * freq;
            float cos_a;
            float sin_a = sincos(angle, cos_a);
            float x0 = buf[i];
            float x1 = buf[i + half_dim];
            q_out[q_dst + ulong(i)] = x0 * cos_a - x1 * sin_a;
            q_out[q_dst + ulong(i + half_dim)] = x0 * sin_a + x1 * cos_a;
        }
    } else {
        uint kvh = h - p.num_q_heads;
        ulong k_in = row_in_base + ulong(q_dim) + ulong(kvh) * ulong(p.head_dim);
        ulong v_in = row_in_base + ulong(q_dim + kv_dim) + ulong(kvh) * ulong(p.head_dim);
        float sum_sq = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float val = qkv[k_in + ulong(d)];
            buf[d] = val;
            sum_sq = fma(val, val, sum_sq);
        }
        if (has_qk_norm) {
            float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.head_dim) + p.rms_eps);
            for (uint d = lane; d < p.head_dim; d += 32u) {
                buf[d] = buf[d] * inv_rms * (norm_bias + k_norm[d]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        ulong cache_base =
            (((ulong(slot) * ulong(p.num_layers) + ulong(p.layer_idx)) * ulong(p.num_kv_heads) +
              ulong(kvh)) *
                 ulong(p.capacity) +
             ulong(pos)) *
            ulong(p.head_dim);

        for (uint i = lane; i < half_dim; i += 32u) {
            float freq = exp(-log_theta * (2.0f * float(i)) / float(p.head_dim));
            float angle = float(pos) * freq;
            float cos_a;
            float sin_a = sincos(angle, cos_a);
            float x0 = buf[i];
            float x1 = buf[i + half_dim];
            k_cache[cache_base + ulong(i)] = half(x0 * cos_a - x1 * sin_a);
            k_cache[cache_base + ulong(i + half_dim)] = half(x0 * sin_a + x1 * cos_a);
        }
        for (uint d = lane; d < p.head_dim; d += 32u) {
            v_cache[cache_base + ulong(d)] = half(qkv[v_in + ulong(d)]);
        }
    }
}

// -----------------------------------------------------------------------------
// 27b2. Zero-TG-Mem Register-Only Packed-QKV QK-RMSNorm + NeoX RoPE + F16 KV Write
//       Specialized for `head_dim == 128` (Qwen3-4B, Llama-3-8B): ZERO threadgroup
//       memory, ZERO barriers, 4 registers/lane, vectorized float4->half4 V write!
//       Grid: (num_q_heads + num_kv_heads, rows, 1), Threadgroup: (32, 1, 1)
// -----------------------------------------------------------------------------
kernel void siphon_rope_kv_write_qkv_128_f16(
    device const float *qkv [[buffer(0)]],
    device float *q_out [[buffer(1)]],
    device const float *q_norm [[buffer(2)]],
    device const float *k_norm [[buffer(3)]],
    device half *k_cache [[buffer(4)]],
    device half *v_cache [[buffer(5)]],
    device const uint *slot_pos [[buffer(6)]],
    constant RopeKvParams &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint row = tgid.y;
    if (row >= p.rows || h >= p.num_q_heads + p.num_kv_heads) {
        return;
    }
    uint slot = slot_pos[row * 2u];
    uint pos = slot_pos[row * 2u + 1u];
    float log_theta = log(p.rope_theta);
    bool has_qk_norm = (p.flags & 1u) != 0u;
    float norm_bias = ((p.flags & 2u) != 0u) ? 1.0f : 0.0f;

    uint q_dim = p.num_q_heads * 128u;
    uint kv_dim = p.num_kv_heads * 128u;
    ulong row_in_base = ulong(row) * ulong(q_dim + 2u * kv_dim);

    uint i0 = lane;
    uint i1 = lane + 32u;
    float f0 = exp(-log_theta * (2.0f * float(i0)) * (1.0f / 128.0f));
    float f1 = exp(-log_theta * (2.0f * float(i1)) * (1.0f / 128.0f));
    float cos0, cos1;
    float sin0 = sincos(float(pos) * f0, cos0);
    float sin1 = sincos(float(pos) * f1, cos1);

    if (h < p.num_q_heads) {
        ulong q_in = row_in_base + ulong(h) * 128ul;
        ulong q_dst = (ulong(row) * ulong(p.num_q_heads) + ulong(h)) * 128ul;
        float x0a = qkv[q_in + ulong(i0)];
        float x1a = qkv[q_in + ulong(i0 + 64u)];
        float x0b = qkv[q_in + ulong(i1)];
        float x1b = qkv[q_in + ulong(i1 + 64u)];
        if (has_qk_norm) {
            float sum_sq = fma(x0a, x0a, fma(x1a, x1a, fma(x0b, x0b, x1b * x1b)));
            float inv_rms = rsqrt(simd_sum(sum_sq) * (1.0f / 128.0f) + p.rms_eps);
            x0a *= inv_rms * (norm_bias + q_norm[i0]);
            x1a *= inv_rms * (norm_bias + q_norm[i0 + 64u]);
            x0b *= inv_rms * (norm_bias + q_norm[i1]);
            x1b *= inv_rms * (norm_bias + q_norm[i1 + 64u]);
        }
        q_out[q_dst + ulong(i0)] = x0a * cos0 - x1a * sin0;
        q_out[q_dst + ulong(i0 + 64u)] = x0a * sin0 + x1a * cos0;
        q_out[q_dst + ulong(i1)] = x0b * cos1 - x1b * sin1;
        q_out[q_dst + ulong(i1 + 64u)] = x0b * sin1 + x1b * cos1;
    } else {
        uint kvh = h - p.num_q_heads;
        ulong k_in = row_in_base + ulong(q_dim) + ulong(kvh) * 128ul;
        ulong v_in = row_in_base + ulong(q_dim + kv_dim) + ulong(kvh) * 128ul;
        float x0a = qkv[k_in + ulong(i0)];
        float x1a = qkv[k_in + ulong(i0 + 64u)];
        float x0b = qkv[k_in + ulong(i1)];
        float x1b = qkv[k_in + ulong(i1 + 64u)];
        if (has_qk_norm) {
            float sum_sq = fma(x0a, x0a, fma(x1a, x1a, fma(x0b, x0b, x1b * x1b)));
            float inv_rms = rsqrt(simd_sum(sum_sq) * (1.0f / 128.0f) + p.rms_eps);
            x0a *= inv_rms * (norm_bias + k_norm[i0]);
            x1a *= inv_rms * (norm_bias + k_norm[i0 + 64u]);
            x0b *= inv_rms * (norm_bias + k_norm[i1]);
            x1b *= inv_rms * (norm_bias + k_norm[i1 + 64u]);
        }
        ulong cache_base =
            (((ulong(slot) * ulong(p.num_layers) + ulong(p.layer_idx)) * ulong(p.num_kv_heads) +
              ulong(kvh)) *
                 ulong(p.capacity) +
             ulong(pos)) *
            128ul;
        k_cache[cache_base + ulong(i0)] = half(x0a * cos0 - x1a * sin0);
        k_cache[cache_base + ulong(i0 + 64u)] = half(x0a * sin0 + x1a * cos0);
        k_cache[cache_base + ulong(i1)] = half(x0b * cos1 - x1b * sin1);
        k_cache[cache_base + ulong(i1 + 64u)] = half(x0b * sin1 + x1b * cos1);

        device const float4 *v4 = (device const float4 *)(qkv + v_in);
        device half4 *vc4 = (device half4 *)(v_cache + cache_base);
        vc4[lane] = half4(v4[lane]);
    }
}

// -----------------------------------------------------------------------------
// 27c. Ultra-Light 1-Simdgroup Short-Context GQA Decode (kv_len < 32)
//      Zero threadgroup memory, zero threadgroup barriers!
//      Grid: (num_q_heads, rows, 1), Threadgroup: (32, 1, 1)
// -----------------------------------------------------------------------------
kernel void siphon_gqa_decode_attn_1sg_f16(
    device const float *q [[buffer(0)]],
    device const half *k_cache [[buffer(1)]],
    device const half *v_cache [[buffer(2)]],
    device const uint *slot_pos [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant GqaDecodeParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint row = tgid.y;
    if (qh >= p.num_q_heads || row >= p.rows) {
        return;
    }

    uint slot = slot_pos[row * 2u];
    uint pos = slot_pos[row * 2u + 1u];
    uint kv_len = pos + 1u;
    uint group_size = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / group_size;
    float scale = rsqrt(float(p.head_dim));

    device const float *q_vec = q + (ulong(row) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim);
    device float *o_vec = out + (ulong(row) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim);
    ulong kv_head_base =
        ((ulong(slot) * ulong(p.num_layers) + ulong(p.layer_idx)) * ulong(p.num_kv_heads) +
         ulong(kvh)) *
        ulong(p.capacity) * ulong(p.head_dim);

    float max_score = -FLT_MAX;
    float denom = 0.0f;

    if ((p.head_dim & 3u) == 0u && p.head_dim <= 128u) {
        uint vec_n = p.head_dim >> 2;
        bool active_lane = (lane < vec_n);
        float4 q0 = active_lane ? ((device const float4 *)q_vec)[lane] : float4(0.0f);
        float4 a0 = float4(0.0f);
        for (uint k_pos = 0u; k_pos < kv_len; k_pos++) {
            ulong kv_off = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
            float4 kv = active_lane ? float4(((device const half4 *)(k_cache + kv_off))[lane]) : float4(0.0f);
            float4 vv = active_lane ? float4(((device const half4 *)(v_cache + kv_off))[lane]) : float4(0.0f);
            float score = simd_sum(dot(q0, kv)) * scale;
            float new_max = max(max_score, score);
            float alpha = (denom == 0.0f) ? 0.0f : exp(max_score - new_max);
            float prob = exp(score - new_max);
            denom = denom * alpha + prob;
            max_score = new_max;
            a0 = a0 * alpha + prob * vv;
        }
        if (active_lane) {
            ((device float4 *)o_vec)[lane] = a0 * (1.0f / denom);
        }
    } else if ((p.head_dim & 3u) == 0u) {
        uint vec_n = p.head_dim >> 2;
        bool lane1_active = (lane + 32u < vec_n);
        device const float4 *q4 = (device const float4 *)q_vec;
        float4 q0 = q4[lane];
        float4 q1 = lane1_active ? q4[lane + 32u] : float4(0.0f);
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);
        for (uint k_pos = 0u; k_pos < kv_len; k_pos++) {
            ulong kv_off = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
            device const half4 *k4 = (device const half4 *)(k_cache + kv_off);
            device const half4 *v4 = (device const half4 *)(v_cache + kv_off);
            float4 kv0 = float4(k4[lane]);
            float4 kv1 = lane1_active ? float4(k4[lane + 32u]) : float4(0.0f);
            float4 vv0 = float4(v4[lane]);
            float4 vv1 = lane1_active ? float4(v4[lane + 32u]) : float4(0.0f);
            float score = simd_sum(dot(q0, kv0) + dot(q1, kv1)) * scale;
            float new_max = max(max_score, score);
            float alpha = (denom == 0.0f) ? 0.0f : exp(max_score - new_max);
            float prob = exp(score - new_max);
            denom = denom * alpha + prob;
            max_score = new_max;
            a0 = a0 * alpha + prob * vv0;
            a1 = a1 * alpha + prob * vv1;
        }
        float inv_d = 1.0f / denom;
        device float4 *o4 = (device float4 *)o_vec;
        o4[lane] = a0 * inv_d;
        if (lane1_active) {
            o4[lane + 32u] = a1 * inv_d;
        }
    } else {
        uint n_iters = (p.head_dim + 31u) >> 5;
        float q_reg[8];
        float acc[8];
        for (uint j = 0u; j < n_iters; j++) {
            uint d = lane + j * 32u;
            q_reg[j] = (d < p.head_dim) ? q_vec[d] : 0.0f;
            acc[j] = 0.0f;
        }
        for (uint k_pos = 0u; k_pos < kv_len; k_pos++) {
            ulong kv_off = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
            float dot_val = 0.0f;
            for (uint j = 0u; j < n_iters; j++) {
                uint d = lane + j * 32u;
                if (d < p.head_dim) {
                    dot_val = fma(q_reg[j], float(k_cache[kv_off + ulong(d)]), dot_val);
                }
            }
            float score = simd_sum(dot_val) * scale;
            float new_max = max(max_score, score);
            float alpha = (denom == 0.0f) ? 0.0f : exp(max_score - new_max);
            float prob = exp(score - new_max);
            denom = denom * alpha + prob;
            max_score = new_max;
            for (uint j = 0u; j < n_iters; j++) {
                uint d = lane + j * 32u;
                if (d < p.head_dim) {
                    acc[j] = acc[j] * alpha + prob * float(v_cache[kv_off + ulong(d)]);
                }
            }
        }
        float inv_d = 1.0f / denom;
        for (uint j = 0u; j < n_iters; j++) {
            uint d = lane + j * 32u;
            if (d < p.head_dim) {
                o_vec[d] = acc[j] * inv_d;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 27d. Qwen4 Fused Ring-Buffered Conv1d + Split-V-Head GDN Recurrence (F16 State)
//      Saturates all 40 M5 Max cores with `num_v_heads * splits_per_head` TGs (128 TGs
//      for 35B-A3B, 192 TGs for Qwen 27B), eliminates the separate conv1d_silu dispatch
//      and barrier, cuts conv_state writes by 3x (ring buffer), and emits pre-gated
//      `o * norm_w * act(z)` + per-split `sum_sq` for fused `inv_rms` inside `out_proj`!
//      Grid: (num_v_heads * splits_per_head, 1, 1), Threadgroup: (32, 4, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_gdn_conv_step_split_f16(
    device const float *raw_qkvz [[buffer(0)]],
    device const float *conv_w [[buffer(1)]],
    device float *conv_state [[buffer(2)]],
    device const float *a_in [[buffer(3)]],
    device const float *b_in [[buffer(4)]],
    device const float *a_log [[buffer(5)]],
    device const float *dt_bias [[buffer(6)]],
    device const float *norm_w [[buffer(7)]],
    device half *state [[buffer(8)]],
    device float *pre_out [[buffer(9)]],
    device float *part_sq [[buffer(10)]],
    constant Qwen4GdnSplitParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint splits = p.splits_per_head;
    uint h = tgid.x / splits;
    uint split = tgid.x - h * splits;
    if (h >= p.num_v_heads) {
        return;
    }

    uint lane = tid.x;
    uint sg = tid.y;
    uint sgs = tgs.y;
    uint group = p.num_v_heads / p.num_k_heads;
    uint kh = h / group;
    uint key_dim = p.num_k_heads * p.head_k_dim;
    uint conv_dim = 2u * key_dim + p.num_v_heads * p.head_v_dim;
    bool is_qk_writer = ((h - kh * group) == 0u) && (split == 0u) && (sg == 0u);

    uint s0_slot = p.conv_ring & 3u;
    uint s1_slot = (p.conv_ring + 1u) & 3u;
    uint s2_slot = (p.conv_ring + 2u) & 3u;
    uint wr_slot = (p.conv_ring + 3u) & 3u;

    device const float *cs0 = conv_state + ulong(s0_slot) * ulong(conv_dim);
    device const float *cs1 = conv_state + ulong(s1_slot) * ulong(conv_dim);
    device const float *cs2 = conv_state + ulong(s2_slot) * ulong(conv_dim);
    device float *cs_wr = conv_state + ulong(wr_slot) * ulong(conv_dim);
    device const float4 *cw4 = (device const float4 *)conv_w;

    device const float *z_head = raw_qkvz + ulong(conv_dim) + ulong(h) * ulong(p.head_v_dim);
    device float *out_head = pre_out + ulong(h) * ulong(p.head_v_dim);

    float beta = sigmoid_f32(b_in[h]);
    float decay = exp(-exp(a_log[h]) * softplus_f32(a_in[h] + dt_bias[h]));
    float q_scale = rsqrt(float(p.head_k_dim));

    uint rows_per_split = (p.head_v_dim + splits - 1u) / splits;
    uint vc_start = split * rows_per_split;
    uint vc_end = min(vc_start + rows_per_split, p.head_v_dim);

    float sg_sq = 0.0f;

    if ((p.head_k_dim & 3u) == 0u && p.head_k_dim <= 128u) {
        uint vec_k = p.head_k_dim >> 2;
        bool active_k = (lane < vec_k);

        // Compute Q and K conv1d + L2 norm ONCE in sg == 0 and broadcast via 1 KB TG memory
        // (4x less conv1d work and 4x fewer silu exp()s than computing in every SG!).
        threadgroup float4 tg_q[32];
        threadgroup float4 tg_k[32];
        if (sg == 0u) {
            uint q_base = kh * p.head_k_dim;
            uint k_base = key_dim + kh * p.head_k_dim;
            float4 q_raw = float4(0.0f);
            float4 k_raw = float4(0.0f);

            if (active_k) {
                uint qc = q_base + (lane << 2);
                float4 qx = ((device const float4 *)(raw_qkvz + ulong(q_base)))[lane];
                float4 qs0 = ((device const float4 *)(cs0 + ulong(q_base)))[lane];
                float4 qs1 = ((device const float4 *)(cs1 + ulong(q_base)))[lane];
                float4 qs2 = ((device const float4 *)(cs2 + ulong(q_base)))[lane];
                float4 qw0 = cw4[qc + 0u];
                float4 qw1 = cw4[qc + 1u];
                float4 qw2 = cw4[qc + 2u];
                float4 qw3 = cw4[qc + 3u];
                q_raw = float4(
                    silu_f32(fma(qw0.x, qs0.x, fma(qw0.y, qs1.x, fma(qw0.z, qs2.x, qw0.w * qx.x)))),
                    silu_f32(fma(qw1.x, qs0.y, fma(qw1.y, qs1.y, fma(qw1.z, qs2.y, qw1.w * qx.y)))),
                    silu_f32(fma(qw2.x, qs0.z, fma(qw2.y, qs1.z, fma(qw2.z, qs2.z, qw2.w * qx.z)))),
                    silu_f32(fma(qw3.x, qs0.w, fma(qw3.y, qs1.w, fma(qw3.z, qs2.w, qw3.w * qx.w))))
                );

                uint kc = k_base + (lane << 2);
                float4 kx = ((device const float4 *)(raw_qkvz + ulong(k_base)))[lane];
                float4 ks0 = ((device const float4 *)(cs0 + ulong(k_base)))[lane];
                float4 ks1 = ((device const float4 *)(cs1 + ulong(k_base)))[lane];
                float4 ks2 = ((device const float4 *)(cs2 + ulong(k_base)))[lane];
                float4 kw0 = cw4[kc + 0u];
                float4 kw1 = cw4[kc + 1u];
                float4 kw2 = cw4[kc + 2u];
                float4 kw3 = cw4[kc + 3u];
                k_raw = float4(
                    silu_f32(fma(kw0.x, ks0.x, fma(kw0.y, ks1.x, fma(kw0.z, ks2.x, kw0.w * kx.x)))),
                    silu_f32(fma(kw1.x, ks0.y, fma(kw1.y, ks1.y, fma(kw1.z, ks2.y, kw1.w * kx.y)))),
                    silu_f32(fma(kw2.x, ks0.z, fma(kw2.y, ks1.z, fma(kw2.z, ks2.z, kw2.w * kx.z)))),
                    silu_f32(fma(kw3.x, ks0.w, fma(kw3.y, ks1.w, fma(kw3.z, ks2.w, kw3.w * kx.w))))
                );

                if (is_qk_writer) {
                    ((device float4 *)(cs_wr + ulong(q_base)))[lane] = qx;
                    ((device float4 *)(cs_wr + ulong(k_base)))[lane] = kx;
                }
            }

            float q_sq = simd_sum(dot(q_raw, q_raw));
            float k_sq = simd_sum(dot(k_raw, k_raw));
            tg_q[lane] = q_raw * (rsqrt(q_sq + 1e-6f) * q_scale);
            tg_k[lane] = k_raw * rsqrt(k_sq + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 q4 = tg_q[lane];
        float4 k4 = tg_k[lane];

        device half4 *s_head4 =
            (device half4 *)(state + ulong(h) * ulong(p.head_v_dim) * ulong(p.head_k_dim));
        uint v_base = 2u * key_dim + h * p.head_v_dim;
        uint stride_vc = sgs * 2u;

        for (uint vc = vc_start + sg; vc < vc_end; vc += stride_vc) {
            uint vc1 = vc + sgs;
            bool has_vc1 = (vc1 < vc_end);
            ulong row_off0 = ulong(vc) * ulong(vec_k) + ulong(lane);
            ulong row_off1 = ulong(vc1) * ulong(vec_k) + ulong(lane);

            float4 s4_0 = active_k ? float4(s_head4[row_off0]) : float4(0.0f);
            float4 s4_1 = (has_vc1 && active_k) ? float4(s_head4[row_off1]) : float4(0.0f);

            uint cv0 = v_base + vc;
            float xv0 = raw_qkvz[cv0];
            float4 wv0 = cw4[cv0];
            float v_val0 = silu_f32(fma(wv0.x, cs0[cv0], fma(wv0.y, cs1[cv0], fma(wv0.z, cs2[cv0], wv0.w * xv0))));
            if (lane == 0u) {
                cs_wr[cv0] = xv0;
            }

            float v_val1 = 0.0f;
            if (has_vc1) {
                uint cv1 = v_base + vc1;
                float xv1 = raw_qkvz[cv1];
                float4 wv1 = cw4[cv1];
                v_val1 = silu_f32(fma(wv1.x, cs0[cv1], fma(wv1.y, cs1[cv1], fma(wv1.z, cs2[cv1], wv1.w * xv1))));
                if (lane == 0u) {
                    cs_wr[cv1] = xv1;
                }
            }

            s4_0 *= decay;
            s4_1 *= decay;

            float kv_mem0 = simd_sum(dot(s4_0, k4));
            float delta0 = (v_val0 - kv_mem0) * beta;
            s4_0 = fma(k4, delta0, s4_0);
            if (active_k) {
                s_head4[row_off0] = half4(s4_0);
            }
            float o_val0 = simd_sum(dot(s4_0, q4));
            if (lane == 0u) {
                sg_sq = fma(o_val0, o_val0, sg_sq);
                float zv0 = z_head[vc];
                float g0 = (p.gate_is_sigmoid != 0u) ? sigmoid_f32(zv0) : silu_f32(zv0);
                out_head[vc] = o_val0 * norm_w[vc] * g0;
            }

            if (has_vc1) {
                float kv_mem1 = simd_sum(dot(s4_1, k4));
                float delta1 = (v_val1 - kv_mem1) * beta;
                s4_1 = fma(k4, delta1, s4_1);
                if (active_k) {
                    s_head4[row_off1] = half4(s4_1);
                }
                float o_val1 = simd_sum(dot(s4_1, q4));
                if (lane == 0u) {
                    sg_sq = fma(o_val1, o_val1, sg_sq);
                    float zv1 = z_head[vc1];
                    float g1 = (p.gate_is_sigmoid != 0u) ? sigmoid_f32(zv1) : silu_f32(zv1);
                    out_head[vc1] = o_val1 * norm_w[vc1] * g1;
                }
            }
        }
    } else {
        uint q_base = kh * p.head_k_dim;
        uint k_base = key_dim + kh * p.head_k_dim;
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        float q_loc[4];
        float k_loc[4];
        uint n_it = (p.head_k_dim + 31u) >> 5;
        for (uint j = 0u; j < n_it; j++) {
            uint d = lane + j * 32u;
            if (d < p.head_k_dim) {
                uint qc = q_base + d;
                float qx = raw_qkvz[qc];
                float4 qw = cw4[qc];
                float qv = silu_f32(fma(qw.x, cs0[qc], fma(qw.y, cs1[qc], fma(qw.z, cs2[qc], qw.w * qx))));
                q_loc[j] = qv;
                q_sq = fma(qv, qv, q_sq);

                uint kc = k_base + d;
                float kx = raw_qkvz[kc];
                float4 kw = cw4[kc];
                float kv = silu_f32(fma(kw.x, cs0[kc], fma(kw.y, cs1[kc], fma(kw.z, cs2[kc], kw.w * kx))));
                k_loc[j] = kv;
                k_sq = fma(kv, kv, k_sq);

                if (is_qk_writer) {
                    cs_wr[qc] = qx;
                    cs_wr[kc] = kx;
                }
            }
        }
        float q_inv = rsqrt(simd_sum(q_sq) + 1e-6f) * q_scale;
        float k_inv = rsqrt(simd_sum(k_sq) + 1e-6f);
        for (uint j = 0u; j < n_it; j++) {
            q_loc[j] *= q_inv;
            k_loc[j] *= k_inv;
        }

        device half *s_head = state + ulong(h) * ulong(p.head_v_dim) * ulong(p.head_k_dim);
        uint v_base = 2u * key_dim + h * p.head_v_dim;
        for (uint vc = vc_start + sg; vc < vc_end; vc += sgs) {
            uint cv = v_base + vc;
            float xv = raw_qkvz[cv];
            float4 wv = cw4[cv];
            float v_val = silu_f32(fma(wv.x, cs0[cv], fma(wv.y, cs1[cv], fma(wv.z, cs2[cv], wv.w * xv))));
            if (lane == 0u) {
                cs_wr[cv] = xv;
            }
            device half *s_row = s_head + ulong(vc) * ulong(p.head_k_dim);
            float kv_part = 0.0f;
            for (uint j = 0u; j < n_it; j++) {
                uint d = lane + j * 32u;
                if (d < p.head_k_dim) {
                    kv_part = fma(float(s_row[d]) * decay, k_loc[j], kv_part);
                }
            }
            float delta = (v_val - simd_sum(kv_part)) * beta;
            float o_part = 0.0f;
            for (uint j = 0u; j < n_it; j++) {
                uint d = lane + j * 32u;
                if (d < p.head_k_dim) {
                    float sv = fma(k_loc[j], delta, float(s_row[d]) * decay);
                    s_row[d] = half(sv);
                    o_part = fma(sv, q_loc[j], o_part);
                }
            }
            float o_val = simd_sum(o_part);
            if (lane == 0u) {
                sg_sq = fma(o_val, o_val, sg_sq);
                float zv = z_head[vc];
                float g = (p.gate_is_sigmoid != 0u) ? sigmoid_f32(zv) : silu_f32(zv);
                out_head[vc] = o_val * norm_w[vc] * g;
            }
        }
    }

    threadgroup float tg_sq[8];
    if (lane == 0u) {
        tg_sq[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        float tot = 0.0f;
        for (uint s = 0u; s < sgs; s++) {
            tot += tg_sq[s];
        }
        part_sq[h * splits + split] = tot;
    }
}

// -----------------------------------------------------------------------------
// 27e. Qwen4 GDN Out-Proj with Fused Per-Head RMSNorm Scale (Q4G64 & FP16)
//      Q4G64 uses ZERO threadgroup memory, ZERO barriers, 128-bit uint4 loads, and
//      1-row/SG high-occupancy tiling (512 TGs on M=2048 = 98.5% 40-core wave eff!).
//      Grid (Q4G64): (ceil(out_features / sgs), 1, 1), Threadgroup: (32, sgs, 1)
//      Grid (FP16) : (ceil(out_features / (2 * sgs)), 1, 1), Threadgroup: (32, sgs, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_gdn_out_proj_rmsnorm_q4g64(
    device const float *x [[buffer(0)]],
    device const uint *w_qs [[buffer(1)]],
    device const half2 *w_sb [[buffer(2)]],
    device const float *part_sq [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Qwen4GdnOutProjParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint lane = tid.x;
    uint sg = tid.y;
    uint o = tgid.x * tgs.y + sg;
    if (o >= p.out_features) {
        return;
    }

    uint u4_per_row = p.groups_per_row << 1;
    uint u4_per_head = p.head_v_dim >> 5; // 32 elements per uint4
    uint sh = p.u2_head_shift;            // log2(u4_per_head) when power-of-2
    float inv_dv = 1.0f / float(p.head_v_dim);
    uint splits = p.splits_per_head;

    device const float4 *x4 = (device const float4 *)x;
    device const half2 *sb = w_sb + ulong(o) * ulong(p.groups_per_row);

    float sum = 0.0f;
    if (u4_per_row == 128u && splits == 4u && p.head_v_dim == 128u) {
        // Exact hoisted 4-inv_r zero-branch fast path for Qwen4 35B-A3B (dv=128, nv=32, splits=4):
        // Each lane touches only 4 V-heads (vh0 + {0, 8, 16, 24}), so all 4 rsqrt()s are hoisted
        // completely outside the 4-iteration unrolled uint4 GEMV loop!
        device const float4 *ps4 = (device const float4 *)part_sq;
        uint vh0 = lane >> 2;
        float4 p0 = ps4[vh0 + 0u];
        float4 p1 = ps4[vh0 + 8u];
        float4 p2 = ps4[vh0 + 16u];
        float4 p3 = ps4[vh0 + 24u];
        float inv[4];
        inv[0] = rsqrt(((p0.x + p0.y) + (p0.z + p0.w)) * (1.0f / 128.0f) + p.eps);
        inv[1] = rsqrt(((p1.x + p1.y) + (p1.z + p1.w)) * (1.0f / 128.0f) + p.eps);
        inv[2] = rsqrt(((p2.x + p2.y) + (p2.z + p2.w)) * (1.0f / 128.0f) + p.eps);
        inv[3] = rsqrt(((p3.x + p3.y) + (p3.z + p3.w)) * (1.0f / 128.0f) + p.eps);

        device const uint4 *qs = ((device const uint4 *)w_qs) + ulong(o) * 128ul;
        #pragma unroll
        for (uint it = 0u; it < 4u; it++) {
            uint v = lane + it * 32u;
            uint xb = v << 3;
            uint4 qw = qs[v];
            half2 s = sb[v >> 1];

            float4 x0 = x4[xb + 0u];
            float4 x1 = x4[xb + 1u];
            float4 x2 = x4[xb + 2u];
            float4 x3 = x4[xb + 3u];
            float4 xs = (x0 + x1) + (x2 + x3);
            float d = q4_u32_dot(qw.x, x0, x1) + q4_u32_dot(qw.y, x2, x3);

            float4 x4v = x4[xb + 4u];
            float4 x5v = x4[xb + 5u];
            float4 x6v = x4[xb + 6u];
            float4 x7v = x4[xb + 7u];
            xs += (x4v + x5v) + (x6v + x7v);
            d += q4_u32_dot(qw.z, x4v, x5v) + q4_u32_dot(qw.w, x6v, x7v);

            float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            sum = fma(fma(d, float(s.x), xsum * float(s.y)), inv[it], sum);
        }
    } else if (p.head_v_dim >= 32u && (p.head_v_dim & 31u) == 0u) {
        device const uint4 *qs = ((device const uint4 *)w_qs) + ulong(o) * ulong(u4_per_row);
        for (uint v = lane; v < u4_per_row; v += 32u) {
            uint xb = v << 3;
            uint4 qw = qs[v];
            half2 s = sb[v >> 1];

            uint vh = (sh != 0u) ? (v >> sh) : (v / u4_per_head);
            float sq;
            if (splits == 4u) {
                float4 ps = ((device const float4 *)part_sq)[vh];
                sq = (ps.x + ps.y) + (ps.z + ps.w);
            } else if (splits == 2u) {
                float2 ps = ((device const float2 *)part_sq)[vh];
                sq = ps.x + ps.y;
            } else {
                sq = 0.0f;
                uint base = vh * splits;
                for (uint sp = 0u; sp < splits; sp++) {
                    sq += part_sq[base + sp];
                }
            }
            float inv_r = rsqrt(sq * inv_dv + p.eps);

            float4 x0 = x4[xb + 0u];
            float4 x1 = x4[xb + 1u];
            float4 x2 = x4[xb + 2u];
            float4 x3 = x4[xb + 3u];
            float4 xs = (x0 + x1) + (x2 + x3);
            float d = q4_u32_dot(qw.x, x0, x1) + q4_u32_dot(qw.y, x2, x3);

            float4 x4v = x4[xb + 4u];
            float4 x5v = x4[xb + 5u];
            float4 x6v = x4[xb + 6u];
            float4 x7v = x4[xb + 7u];
            xs += (x4v + x5v) + (x6v + x7v);
            d += q4_u32_dot(qw.z, x4v, x5v) + q4_u32_dot(qw.w, x6v, x7v);

            float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            sum = fma(fma(d, float(s.x), xsum * float(s.y)), inv_r, sum);
        }
    } else {
        uint u2_per_row = p.groups_per_row << 2;
        uint u2_per_head = max(p.head_v_dim >> 4, 1u);
        device const uint2 *qs2 = ((device const uint2 *)w_qs) + ulong(o) * ulong(u2_per_row);
        for (uint v = lane; v < u2_per_row; v += 32u) {
            uint xb = v << 2;
            uint2 qw = qs2[v];
            half2 s = sb[v >> 2];
            uint vh = v / u2_per_head;
            float sq = 0.0f;
            uint base = vh * splits;
            for (uint sp = 0u; sp < splits; sp++) {
                sq += part_sq[base + sp];
            }
            float inv_r = rsqrt(sq * inv_dv + p.eps);
            float4 x0 = x4[xb + 0u];
            float4 x1 = x4[xb + 1u];
            float4 x2 = x4[xb + 2u];
            float4 x3 = x4[xb + 3u];
            float4 xs = (x0 + x1) + (x2 + x3);
            float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            float d = q4_u32_dot(qw.x, x0, x1) + q4_u32_dot(qw.y, x2, x3);
            sum = fma(fma(d, float(s.x), xsum * float(s.y)), inv_r, sum);
        }
    }

    sum = simd_sum(sum);
    if (lane == 0u) {
        out[o] = sum;
    }
}

// -----------------------------------------------------------------------------
// 27e2. Dedicated Zero-Branch 2-Row/SG uint4 GDN Out-Proj + Fused RMSNorm Scale
//       Specialized for Qwen4 35B-A3B (`dv=128, nv=32, splits=4, groups_per_row=64`):
//       NO dead branches, NO `#pragma unroll`, hoisted 4x `inv_rms`, 2 rows share `x`!
//       Grid: (ceil(out_features / (2 * sgs)), 1, 1), Threadgroup: (32, sgs, 1) [SG=2 -> 512 TGs]
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_gdn_out_proj_rmsnorm_128_q4g64(
    device const float *x [[buffer(0)]],
    device const uint *w_qs [[buffer(1)]],
    device const half2 *w_sb [[buffer(2)]],
    device const float *part_sq [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Qwen4GdnOutProjParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint lane = tid.x;
    uint sg = tid.y;
    uint o0 = (tgid.x * tgs.y + sg) * 2u;
    if (o0 >= p.out_features) {
        return;
    }
    uint o1 = o0 + 1u;
    bool has1 = (o1 < p.out_features);

    // 32 lanes compute ALL 32 V-heads' inv_rms in parallel (1 float4 load + 1 rsqrt per lane =
    // 4x less SFU traffic, 1 register instead of 4, zero stack spill, 1-cycle simd_shuffle lookup!).
    // Runtime loop bound `u4_per_row` prevents LLVM from 4x auto-unrolling and spilling registers!
    float4 ps = ((device const float4 *)part_sq)[lane];
    float my_inv = rsqrt(((ps.x + ps.y) + (ps.z + ps.w)) * (1.0f / 128.0f) + p.eps);
    uint u4_per_row = p.groups_per_row << 1;
    device const float4 *x4 = (device const float4 *)x;
    device const uint4 *qs0 = ((device const uint4 *)w_qs) + ulong(o0) * ulong(u4_per_row);
    device const uint4 *qs1 = has1 ? (qs0 + ulong(u4_per_row)) : qs0;
    device const half2 *sb0 = w_sb + ulong(o0) * ulong(p.groups_per_row);
    device const half2 *sb1 = has1 ? (sb0 + ulong(p.groups_per_row)) : sb0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint v = lane; v < u4_per_row; v += 32u) {
        uint xb = v << 3;
        uint4 qw0 = qs0[v];
        half2 s0 = sb0[v >> 1];
        uint4 qw1 = has1 ? qs1[v] : uint4(0u);
        half2 s1 = has1 ? sb1[v >> 1] : half2(0.0h);

        float iv = simd_shuffle(my_inv, v >> 2);

        float4 x0 = x4[xb + 0u];
        float4 x1 = x4[xb + 1u];
        float4 x2 = x4[xb + 2u];
        float4 x3 = x4[xb + 3u];
        float4 xs = (x0 + x1) + (x2 + x3);
        float d0 = q4_u32_dot(qw0.x, x0, x1) + q4_u32_dot(qw0.y, x2, x3);
        float d1 = has1 ? (q4_u32_dot(qw1.x, x0, x1) + q4_u32_dot(qw1.y, x2, x3)) : 0.0f;

        float4 x4v = x4[xb + 4u];
        float4 x5v = x4[xb + 5u];
        float4 x6v = x4[xb + 6u];
        float4 x7v = x4[xb + 7u];
        xs += (x4v + x5v) + (x6v + x7v);
        d0 += q4_u32_dot(qw0.z, x4v, x5v) + q4_u32_dot(qw0.w, x6v, x7v);
        if (has1) {
            d1 += q4_u32_dot(qw1.z, x4v, x5v) + q4_u32_dot(qw1.w, x6v, x7v);
        }

        float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        sum0 = fma(fma(d0, float(s0.x), xsum * float(s0.y)), iv, sum0);
        if (has1) {
            sum1 = fma(fma(d1, float(s1.x), xsum * float(s1.y)), iv, sum1);
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (lane == 0u) {
        out[o0] = sum0;
        if (has1) {
            out[o1] = sum1;
        }
    }
}

kernel void siphon_qwen4_gdn_out_proj_rmsnorm_f16(
    device const float *x [[buffer(0)]],
    device const half *w [[buffer(1)]],
    device const float *part_sq [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Qwen4GdnOutProjParams &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint lane = tid.x;
    uint sg = tid.y;
    uint flat_tid = sg * 32u + lane;
    uint total_threads = tgs.y * 32u;

    threadgroup float tg_inv_rms[128];
    for (uint vh = flat_tid; vh < p.num_v_heads; vh += total_threads) {
        float sq = 0.0f;
        uint base = vh * p.splits_per_head;
        for (uint s = 0u; s < p.splits_per_head; s++) {
            sq += part_sq[base + s];
        }
        tg_inv_rms[vh] = rsqrt(sq / float(p.head_v_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint o0 = (tgid.x * tgs.y + sg) * 2u;
    if (o0 >= p.out_features) {
        return;
    }
    uint o1 = o0 + 1u;
    bool has1 = (o1 < p.out_features);

    device const half *w0 = w + ulong(o0) * ulong(p.in_features);
    device const half *w1 = has1 ? (w + ulong(o1) * ulong(p.in_features)) : w0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    if ((p.in_features & 3u) == 0u && (p.head_v_dim & 3u) == 0u) {
        uint vec_n = p.in_features >> 2;
        uint vec_per_head = p.head_v_dim >> 2;
        device const float4 *x4 = (device const float4 *)x;
        device const half4 *w0_4 = (device const half4 *)w0;
        device const half4 *w1_4 = (device const half4 *)w1;
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        for (uint i = lane; i < vec_n; i += 32u) {
            float4 xv = x4[i] * tg_inv_rms[i / vec_per_head];
            acc0 = fma(xv, float4(w0_4[i]), acc0);
            if (has1) {
                acc1 = fma(xv, float4(w1_4[i]), acc1);
            }
        }
        sum0 = (acc0.x + acc0.y) + (acc0.z + acc0.w);
        sum1 = (acc1.x + acc1.y) + (acc1.z + acc1.w);
    } else {
        for (uint k = lane; k < p.in_features; k += 32u) {
            float xv = x[k] * tg_inv_rms[k / p.head_v_dim];
            sum0 = fma(xv, float(w0[k]), sum0);
            if (has1) {
                sum1 = fma(xv, float(w1[k]), sum1);
            }
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    if (lane == 0u) {
        out[o0] = sum0;
        if (has1) {
            out[o1] = sum1;
        }
    }
}

// -----------------------------------------------------------------------------
// 27f. Qwen4 FullAttn Gated GQA Decode & Split-KV Reduce (fuses `* sigmoid(q_gate)`
//      directly reading gate from interleaved `full_qkv`, eliminating `mul_sigmoid`!)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_gqa_decode_attn_gated_f16(
    device const float *q [[buffer(0)]],
    device const half *k_cache [[buffer(1)]],
    device const half *v_cache [[buffer(2)]],
    device const uint *slot_pos [[buffer(3)]],
    device const float *q_proj_out [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant GqaDecodeParams &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint qh = tgid.x;
    uint row = tgid.y;
    if (qh >= p.num_q_heads || row >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint sgs = tgs.y;

    uint slot = slot_pos[row * 2u];
    uint pos = slot_pos[row * 2u + 1u];
    uint kv_len = pos + 1u;
    uint group_size = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / group_size;
    float scale = rsqrt(float(p.head_dim));

    device const float *q_vec = q + (ulong(row) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim);
    device const float *g_vec = q_proj_out + ulong(qh) * ulong(p.head_dim * 2u) + ulong(p.head_dim);
    device float *o_vec = out + (ulong(row) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim);
    ulong kv_head_base =
        ((ulong(slot) * ulong(p.num_layers) + ulong(p.layer_idx)) * ulong(p.num_kv_heads) +
         ulong(kvh)) *
        ulong(p.capacity) * ulong(p.head_dim);

    // Zero-TG-barrier 1-SG fast path for short context (`tgs.y == 1`)!
    if (sgs == 1u) {
        float max_score = -FLT_MAX;
        float denom = 0.0f;
        if ((p.head_dim & 3u) == 0u && p.head_dim <= 128u) {
            uint vec_n = p.head_dim >> 2;
            bool active_lane = (lane < vec_n);
            float4 q0 = active_lane ? ((device const float4 *)q_vec)[lane] : float4(0.0f);
            float4 a0 = float4(0.0f);
            for (uint k_pos = 0u; k_pos < kv_len; k_pos++) {
                ulong kv_off = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
                float4 kv = active_lane ? float4(((device const half4 *)(k_cache + kv_off))[lane]) : float4(0.0f);
                float4 vv = active_lane ? float4(((device const half4 *)(v_cache + kv_off))[lane]) : float4(0.0f);
                float score = simd_sum(dot(q0, kv)) * scale;
                float new_max = max(max_score, score);
                float alpha = (denom == 0.0f) ? 0.0f : exp(max_score - new_max);
                float prob = exp(score - new_max);
                denom = denom * alpha + prob;
                max_score = new_max;
                a0 = a0 * alpha + prob * vv;
            }
            if (active_lane) {
                float4 gv = ((device const float4 *)g_vec)[lane];
                float4 sig = float4(sigmoid_f32(gv.x), sigmoid_f32(gv.y), sigmoid_f32(gv.z), sigmoid_f32(gv.w));
                ((device float4 *)o_vec)[lane] = (a0 * (1.0f / denom)) * sig;
            }
        } else if ((p.head_dim & 3u) == 0u) {
            uint vec_n = p.head_dim >> 2;
            bool lane1_active = (lane + 32u < vec_n);
            device const float4 *q4 = (device const float4 *)q_vec;
            float4 q0 = q4[lane];
            float4 q1 = lane1_active ? q4[lane + 32u] : float4(0.0f);
            float4 a0 = float4(0.0f);
            float4 a1 = float4(0.0f);
            for (uint k_pos = 0u; k_pos < kv_len; k_pos++) {
                ulong kv_off = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
                device const half4 *k4 = (device const half4 *)(k_cache + kv_off);
                device const half4 *v4 = (device const half4 *)(v_cache + kv_off);
                float4 kv0 = float4(k4[lane]);
                float4 kv1 = lane1_active ? float4(k4[lane + 32u]) : float4(0.0f);
                float4 vv0 = float4(v4[lane]);
                float4 vv1 = lane1_active ? float4(v4[lane + 32u]) : float4(0.0f);
                float score = simd_sum(dot(q0, kv0) + dot(q1, kv1)) * scale;
                float new_max = max(max_score, score);
                float alpha = (denom == 0.0f) ? 0.0f : exp(max_score - new_max);
                float prob = exp(score - new_max);
                denom = denom * alpha + prob;
                max_score = new_max;
                a0 = a0 * alpha + prob * vv0;
                a1 = a1 * alpha + prob * vv1;
            }
            float inv_d = 1.0f / denom;
            device const float4 *g4 = (device const float4 *)g_vec;
            device float4 *o4 = (device float4 *)o_vec;
            float4 gv0 = g4[lane];
            float4 sig0 = float4(sigmoid_f32(gv0.x), sigmoid_f32(gv0.y), sigmoid_f32(gv0.z), sigmoid_f32(gv0.w));
            o4[lane] = (a0 * inv_d) * sig0;
            if (lane1_active) {
                float4 gv1 = g4[lane + 32u];
                float4 sig1 = float4(sigmoid_f32(gv1.x), sigmoid_f32(gv1.y), sigmoid_f32(gv1.z), sigmoid_f32(gv1.w));
                o4[lane + 32u] = (a1 * inv_d) * sig1;
            }
        } else {
            uint n_iters = (p.head_dim + 31u) >> 5;
            float q_reg[8];
            float acc[8];
            for (uint j = 0u; j < n_iters; j++) {
                uint d = lane + j * 32u;
                q_reg[j] = (d < p.head_dim) ? q_vec[d] : 0.0f;
                acc[j] = 0.0f;
            }
            for (uint k_pos = 0u; k_pos < kv_len; k_pos++) {
                ulong kv_off = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
                float dot_val = 0.0f;
                for (uint j = 0u; j < n_iters; j++) {
                    uint d = lane + j * 32u;
                    if (d < p.head_dim) {
                        dot_val = fma(q_reg[j], float(k_cache[kv_off + ulong(d)]), dot_val);
                    }
                }
                float score = simd_sum(dot_val) * scale;
                float new_max = max(max_score, score);
                float alpha = (denom == 0.0f) ? 0.0f : exp(max_score - new_max);
                float prob = exp(score - new_max);
                denom = denom * alpha + prob;
                max_score = new_max;
                for (uint j = 0u; j < n_iters; j++) {
                    uint d = lane + j * 32u;
                    if (d < p.head_dim) {
                        acc[j] = acc[j] * alpha + prob * float(v_cache[kv_off + ulong(d)]);
                    }
                }
            }
            float inv_d = 1.0f / denom;
            for (uint j = 0u; j < n_iters; j++) {
                uint d = lane + j * 32u;
                if (d < p.head_dim) {
                    o_vec[d] = acc[j] * inv_d * sigmoid_f32(g_vec[d]);
                }
            }
        }
        return;
    }

    // Multi-SG path (sgs == 8) for medium context (32 <= kv_len < 256)
    threadgroup float tg_max[8];
    threadgroup float tg_denom[8];
    threadgroup float tg_acc[8][256];

    float max_score = -FLT_MAX;
    float denom = 0.0f;

    if ((p.head_dim & 3u) == 0u && p.head_dim <= 128u) {
        uint vec_n = p.head_dim >> 2;
        bool active_lane = (lane < vec_n);
        float4 q0 = active_lane ? ((device const float4 *)q_vec)[lane] : float4(0.0f);
        float4 a0 = float4(0.0f);
        for (uint k_pos = sg; k_pos < kv_len; k_pos += 8u) {
            ulong kv_off = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
            float4 kv = active_lane ? float4(((device const half4 *)(k_cache + kv_off))[lane]) : float4(0.0f);
            float4 vv = active_lane ? float4(((device const half4 *)(v_cache + kv_off))[lane]) : float4(0.0f);
            float score = simd_sum(dot(q0, kv)) * scale;
            float new_max = max(max_score, score);
            float alpha = (denom == 0.0f) ? 0.0f : exp(max_score - new_max);
            float prob = exp(score - new_max);
            denom = denom * alpha + prob;
            max_score = new_max;
            a0 = a0 * alpha + prob * vv;
        }
        if (active_lane) {
            uint d0 = lane << 2;
            tg_acc[sg][d0 + 0u] = a0.x;
            tg_acc[sg][d0 + 1u] = a0.y;
            tg_acc[sg][d0 + 2u] = a0.z;
            tg_acc[sg][d0 + 3u] = a0.w;
        }
    } else if ((p.head_dim & 3u) == 0u) {
        uint vec_n = p.head_dim >> 2;
        bool lane1_active = (lane + 32u < vec_n);
        device const float4 *q4 = (device const float4 *)q_vec;
        float4 q0 = q4[lane];
        float4 q1 = lane1_active ? q4[lane + 32u] : float4(0.0f);
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);
        for (uint k_pos = sg; k_pos < kv_len; k_pos += 8u) {
            ulong kv_off = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
            device const half4 *k4 = (device const half4 *)(k_cache + kv_off);
            device const half4 *v4 = (device const half4 *)(v_cache + kv_off);
            float4 kv0 = float4(k4[lane]);
            float4 kv1 = lane1_active ? float4(k4[lane + 32u]) : float4(0.0f);
            float4 vv0 = float4(v4[lane]);
            float4 vv1 = lane1_active ? float4(v4[lane + 32u]) : float4(0.0f);
            float score = simd_sum(dot(q0, kv0) + dot(q1, kv1)) * scale;
            float new_max = max(max_score, score);
            float alpha = (denom == 0.0f) ? 0.0f : exp(max_score - new_max);
            float prob = exp(score - new_max);
            denom = denom * alpha + prob;
            max_score = new_max;
            a0 = a0 * alpha + prob * vv0;
            a1 = a1 * alpha + prob * vv1;
        }
        uint d0 = lane << 2;
        tg_acc[sg][d0 + 0u] = a0.x;
        tg_acc[sg][d0 + 1u] = a0.y;
        tg_acc[sg][d0 + 2u] = a0.z;
        tg_acc[sg][d0 + 3u] = a0.w;
        if (lane1_active) {
            uint d1 = (lane + 32u) << 2;
            tg_acc[sg][d1 + 0u] = a1.x;
            tg_acc[sg][d1 + 1u] = a1.y;
            tg_acc[sg][d1 + 2u] = a1.z;
            tg_acc[sg][d1 + 3u] = a1.w;
        }
    } else {
        uint n_iters = (p.head_dim + 31u) >> 5;
        float q_reg[8];
        float acc[8];
        for (uint j = 0u; j < n_iters; j++) {
            uint d = lane + j * 32u;
            q_reg[j] = (d < p.head_dim) ? q_vec[d] : 0.0f;
            acc[j] = 0.0f;
        }
        for (uint k_pos = sg; k_pos < kv_len; k_pos += 8u) {
            ulong kv_off = kv_head_base + ulong(k_pos) * ulong(p.head_dim);
            float dot_val = 0.0f;
            for (uint j = 0u; j < n_iters; j++) {
                uint d = lane + j * 32u;
                if (d < p.head_dim) {
                    dot_val = fma(q_reg[j], float(k_cache[kv_off + ulong(d)]), dot_val);
                }
            }
            float score = simd_sum(dot_val) * scale;
            float new_max = max(max_score, score);
            float alpha = (denom == 0.0f) ? 0.0f : exp(max_score - new_max);
            float prob = exp(score - new_max);
            denom = denom * alpha + prob;
            max_score = new_max;
            for (uint j = 0u; j < n_iters; j++) {
                uint d = lane + j * 32u;
                if (d < p.head_dim) {
                    acc[j] = acc[j] * alpha + prob * float(v_cache[kv_off + ulong(d)]);
                }
            }
        }
        for (uint j = 0u; j < n_iters; j++) {
            uint d = lane + j * 32u;
            if (d < p.head_dim) {
                tg_acc[sg][d] = acc[j];
            }
        }
    }

    if (lane == 0u) {
        tg_max[sg] = max_score;
        tg_denom[sg] = denom;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        float g_max = -FLT_MAX;
        for (uint s = 0u; s < 8u; s++) {
            if (tg_denom[s] > 0.0f) {
                g_max = max(g_max, tg_max[s]);
            }
        }
        float g_denom = 0.0f;
        for (uint s = 0u; s < 8u; s++) {
            float w_s = (tg_denom[s] > 0.0f) ? exp(tg_max[s] - g_max) : 0.0f;
            g_denom += tg_denom[s] * w_s;
            tg_max[s] = w_s;
        }
        tg_denom[0] = (g_denom > 0.0f) ? (1.0f / g_denom) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_denom = tg_denom[0];
    uint flat_tid = sg * 32u + lane;
    for (uint d = flat_tid; d < p.head_dim; d += 256u) {
        float sum = 0.0f;
        for (uint s = 0u; s < 8u; s++) {
            sum = fma(tg_acc[s][d], tg_max[s], sum);
        }
        o_vec[d] = sum * inv_denom * sigmoid_f32(g_vec[d]);
    }
}

kernel void siphon_qwen4_gqa_splitkv_reduce_gated_f32(
    device const float *partial_out [[buffer(0)]],
    device const float2 *partial_lse [[buffer(1)]],
    device const float *q_proj_out [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant GqaSplitKvParams &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint row = tgid.y;
    if (qh >= p.num_q_heads || row >= p.rows) {
        return;
    }

    ulong head_flat = ulong(row) * ulong(p.num_q_heads) + ulong(qh);
    device const float2 *lse = partial_lse + head_flat * ulong(p.num_splits);
    device const float *p_base = partial_out + head_flat * ulong(p.num_splits) * ulong(p.head_dim);
    device const float *g_vec = q_proj_out + ulong(qh) * ulong(p.head_dim * 2u) + ulong(p.head_dim);
    device float *o_vec = out + head_flat * ulong(p.head_dim);

    float local_max = -FLT_MAX;
    for (uint s = lane; s < p.num_splits; s += 32u) {
        float2 md = lse[s];
        if (md.y > 0.0f) {
            local_max = max(local_max, md.x);
        }
    }
    float g_max = simd_max(local_max);

    threadgroup float tg_w[64];
    float local_denom = 0.0f;
    for (uint s = lane; s < p.num_splits; s += 32u) {
        float2 md = lse[s];
        float w = (md.y > 0.0f) ? exp(md.x - g_max) : 0.0f;
        tg_w[s] = w;
        local_denom += md.y * w;
    }
    float g_denom = simd_sum(local_denom);
    float inv_denom = (g_denom > 0.0f) ? (1.0f / g_denom) : 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if ((p.head_dim & 3u) == 0u) {
        uint vec_n = p.head_dim >> 2;
        device const float4 *p4 = (device const float4 *)p_base;
        device const float4 *g4 = (device const float4 *)g_vec;
        device float4 *o4 = (device float4 *)o_vec;
        for (uint d4 = lane; d4 < vec_n; d4 += 32u) {
            float4 acc = float4(0.0f);
            for (uint s = 0u; s < p.num_splits; s++) {
                float w = tg_w[s];
                if (w > 0.0f) {
                    acc = fma(p4[s * vec_n + d4], w, acc);
                }
            }
            float4 gv = g4[d4];
            float4 sig = float4(sigmoid_f32(gv.x), sigmoid_f32(gv.y), sigmoid_f32(gv.z), sigmoid_f32(gv.w));
            o4[d4] = (acc * inv_denom) * sig;
        }
    } else {
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float acc = 0.0f;
            for (uint s = 0u; s < p.num_splits; s++) {
                float w = tg_w[s];
                if (w > 0.0f) {
                    acc = fma(p_base[ulong(s) * ulong(p.head_dim) + ulong(d)], w, acc);
                }
            }
            o_vec[d] = acc * inv_denom * sigmoid_f32(g_vec[d]);
        }
    }
}

// -----------------------------------------------------------------------------
// 27g. Qwen4 Fused GDN `in_proj_ab` (FP16) + `in_proj_qkvz` (Q4G64/FP16) Mega-Kernel
//      First `ab_tgs` TGs compute FP16 `in_proj_ab` (zero tail, runs on Wave 1 alongside
//      `in_proj_qkvz`!); remaining TGs compute `in_proj_qkvz`. Eliminates 30 dispatches
//      and runs at 100% overlap inside a single tracked `MTLDispatchTypeSerial` encoder!
//      Grid: (ab_tgs + ceil(qkvz_out / (2 * sgs)), 1, 1), Threadgroup: (32, sgs, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_gdn_in_proj_qkvz_ab_q4g64(
    device const float *x [[buffer(0)]],
    device const uint *qkvz_qs [[buffer(1)]],
    device const half2 *qkvz_sb [[buffer(2)]],
    device const half *ab_w [[buffer(3)]],
    device float *qkvz_out [[buffer(4)]],
    device float *ab_out [[buffer(5)]],
    constant Qwen4GdnInProjFusedParams &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint lane = tid.x;
    uint sg = tid.y;
    device const float4 *x4 = (device const float4 *)x;

    if (tgid.x < p.ab_tgs) {
        uint o = tgid.x * tgs.y + sg;
        if (o >= p.ab_out) {
            return;
        }
        device const half *w_row = ab_w + ulong(o) * ulong(p.in_features);
        float sum = 0.0f;
        if ((p.in_features & 3u) == 0u) {
            uint vec_n = p.in_features >> 2;
            device const half4 *w4 = (device const half4 *)w_row;
            float4 acc = float4(0.0f);
            for (uint i = lane; i < vec_n; i += 32u) {
                acc = fma(x4[i], float4(w4[i]), acc);
            }
            sum = (acc.x + acc.y) + (acc.z + acc.w);
        } else {
            for (uint k = lane; k < p.in_features; k += 32u) {
                sum = fma(x[k], float(w_row[k]), sum);
            }
        }
        sum = simd_sum(sum);
        if (lane == 0u) {
            ab_out[o] = sum;
        }
        return;
    }

    uint qtg = tgid.x - p.ab_tgs;
    uint o0 = (qtg * tgs.y + sg) * 2u;
    if (o0 >= p.qkvz_out) {
        return;
    }
    uint o1 = o0 + 1u;
    bool has1 = (o1 < p.qkvz_out);

    uint u4_per_row = p.qkvz_groups_per_row << 1;
    device const uint4 *qs0 = ((device const uint4 *)qkvz_qs) + ulong(o0) * ulong(u4_per_row);
    device const uint4 *qs1 = has1 ? (qs0 + ulong(u4_per_row)) : qs0;
    device const half2 *sb0 = qkvz_sb + ulong(o0) * ulong(p.qkvz_groups_per_row);
    device const half2 *sb1 = has1 ? (sb0 + ulong(p.qkvz_groups_per_row)) : sb0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint v = lane; v < u4_per_row; v += 32u) {
        uint xb = v << 3;
        uint4 qw0 = qs0[v];
        half2 s0 = sb0[v >> 1];
        uint4 qw1 = has1 ? qs1[v] : uint4(0u);
        half2 s1 = has1 ? sb1[v >> 1] : half2(0.0h);

        float4 x0 = x4[xb + 0u];
        float4 x1 = x4[xb + 1u];
        float4 x2 = x4[xb + 2u];
        float4 x3 = x4[xb + 3u];
        float4 xs = (x0 + x1) + (x2 + x3);
        float d0 = q4_u32_dot(qw0.x, x0, x1) + q4_u32_dot(qw0.y, x2, x3);
        float d1 = has1 ? (q4_u32_dot(qw1.x, x0, x1) + q4_u32_dot(qw1.y, x2, x3)) : 0.0f;

        float4 x4v = x4[xb + 4u];
        float4 x5v = x4[xb + 5u];
        float4 x6v = x4[xb + 6u];
        float4 x7v = x4[xb + 7u];
        xs += (x4v + x5v) + (x6v + x7v);
        d0 += q4_u32_dot(qw0.z, x4v, x5v) + q4_u32_dot(qw0.w, x6v, x7v);
        if (has1) {
            d1 += q4_u32_dot(qw1.z, x4v, x5v) + q4_u32_dot(qw1.w, x6v, x7v);
        }

        float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        sum0 = fma(d0, float(s0.x), fma(xsum, float(s0.y), sum0));
        if (has1) {
            sum1 = fma(d1, float(s1.x), fma(xsum, float(s1.y), sum1));
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (lane == 0u) {
        qkvz_out[o0] = sum0;
        if (has1) {
            qkvz_out[o1] = sum1;
        }
    }
}

kernel void siphon_qwen4_gdn_in_proj_qkvz_ab_f16(
    device const float *x [[buffer(0)]],
    device const half *qkvz_w [[buffer(1)]],
    device const half *ab_w [[buffer(2)]],
    device float *qkvz_out [[buffer(3)]],
    device float *ab_out [[buffer(4)]],
    constant Qwen4GdnInProjFusedParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint lane = tid.x;
    uint sg = tid.y;
    device const float4 *x4 = (device const float4 *)x;

    if (tgid.x < p.ab_tgs) {
        uint o = tgid.x * tgs.y + sg;
        if (o >= p.ab_out) {
            return;
        }
        device const half *w_row = ab_w + ulong(o) * ulong(p.in_features);
        float sum = 0.0f;
        if ((p.in_features & 3u) == 0u) {
            uint vec_n = p.in_features >> 2;
            device const half4 *w4 = (device const half4 *)w_row;
            float4 acc = float4(0.0f);
            for (uint i = lane; i < vec_n; i += 32u) {
                acc = fma(x4[i], float4(w4[i]), acc);
            }
            sum = (acc.x + acc.y) + (acc.z + acc.w);
        } else {
            for (uint k = lane; k < p.in_features; k += 32u) {
                sum = fma(x[k], float(w_row[k]), sum);
            }
        }
        sum = simd_sum(sum);
        if (lane == 0u) {
            ab_out[o] = sum;
        }
        return;
    }

    uint qtg = tgid.x - p.ab_tgs;
    uint o0 = (qtg * tgs.y + sg) * 2u;
    if (o0 >= p.qkvz_out) {
        return;
    }
    uint o1 = o0 + 1u;
    bool has1 = (o1 < p.qkvz_out);
    device const half *w0 = qkvz_w + ulong(o0) * ulong(p.in_features);
    device const half *w1 = has1 ? (w0 + ulong(p.in_features)) : w0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    if ((p.in_features & 3u) == 0u) {
        uint vec_n = p.in_features >> 2;
        device const half4 *w0_4 = (device const half4 *)w0;
        device const half4 *w1_4 = (device const half4 *)w1;
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        for (uint i = lane; i < vec_n; i += 32u) {
            float4 xv = x4[i];
            acc0 = fma(xv, float4(w0_4[i]), acc0);
            if (has1) {
                acc1 = fma(xv, float4(w1_4[i]), acc1);
            }
        }
        sum0 = (acc0.x + acc0.y) + (acc0.z + acc0.w);
        sum1 = (acc1.x + acc1.y) + (acc1.z + acc1.w);
    } else {
        for (uint k = lane; k < p.in_features; k += 32u) {
            float xv = x[k];
            sum0 = fma(xv, float(w0[k]), sum0);
            if (has1) {
                sum1 = fma(xv, float(w1[k]), sum1);
            }
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (lane == 0u) {
        qkvz_out[o0] = sum0;
        if (has1) {
            qkvz_out[o1] = sum1;
        }
    }
}

// -----------------------------------------------------------------------------
// 27g2. Qwen4 MoE ZERO-TG-MEM Mega-Kernel: Inline Register-Only Router + Active Top-K
//       Gate+Up+SwiGLU + Shared Expert Gate+Up+SwiGLU (`tgid.y == top_k`)!
//       - ZERO threadgroup memory & ZERO threadgroup_barrier for 100% M5 Max occupancy!
//       - Non-writer SGs find `eid = topk_ids[k_slot]` directly on raw monotonic logits
//         with ZERO exp() / ZERO softmax (~15ns register scan over L1-cached 1 KB logits)!
//       - Single writer SG (tgid.x==0, k_slot==0, sg==0) computes exact softmax weights
//         and persists `topk_ids` & `topk_weights` for `down_combine`.
//       - Eliminates BOTH 40 `router_top8` AND 40 `shared_gate_up` dispatches (80 total!)
//       Grid: (ceil(inter / sgs), top_k + 1, 1), Threadgroup: (32, sgs, 1)
// -----------------------------------------------------------------------------
static inline uint qwen4_find_kth_256_no_exp(
    device const float *router_logits,
    uint k_slot,
    uint lane
) {
    float r_val[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; j++) {
        r_val[j] = router_logits[j * 32u + lane];
    }
    uint win_e = 0u;
    for (uint k = 0u; k <= k_slot; k++) {
        float best_v = -FLT_MAX;
        uint best_e = 0xFFFFFFFFu;
        uint best_j = 0u;
        #pragma unroll
        for (uint j = 0u; j < 8u; j++) {
            float v = r_val[j];
            uint e = j * 32u + lane;
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
                best_j = j;
            }
        }
        float g_v = simd_max(best_v);
        uint cand_e = (best_v == g_v) ? best_e : 0xFFFFFFFFu;
        win_e = simd_min(cand_e);
        if (best_e == win_e) {
            r_val[best_j] = -INFINITY;
        }
    }
    return win_e;
}

static inline uint qwen4_router_softmax_write_256(
    device const float *router_logits,
    uint top_k,
    uint norm_topk_prob,
    uint lane,
    device uint *topk_ids,
    device float *topk_weights
) {
    float r_val[8];
    float local_max = -FLT_MAX;
    #pragma unroll
    for (uint j = 0u; j < 8u; j++) {
        float v = router_logits[j * 32u + lane];
        r_val[j] = v;
        local_max = max(local_max, v);
    }
    float g_max = simd_max(local_max);
    float local_sum = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 8u; j++) {
        float pr = exp(r_val[j] - g_max);
        r_val[j] = pr;
        local_sum += pr;
    }
    float inv_sum = 1.0f / simd_sum(local_sum);
    #pragma unroll
    for (uint j = 0u; j < 8u; j++) {
        r_val[j] *= inv_sum;
    }

    float w_sum = 0.0f;
    uint first_eid = 0u;
    for (uint k = 0u; k < top_k; k++) {
        float best_v = -1.0f;
        uint best_e = 0xFFFFFFFFu;
        uint best_j = 0u;
        #pragma unroll
        for (uint j = 0u; j < 8u; j++) {
            float v = r_val[j];
            uint e = j * 32u + lane;
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
                best_j = j;
            }
        }
        float g_v = simd_max(best_v);
        uint cand_e = (best_v == g_v) ? best_e : 0xFFFFFFFFu;
        uint win_e = simd_min(cand_e);
        if (k == 0u) {
            first_eid = win_e;
        }
        if (best_e == win_e) {
            r_val[best_j] = -2.0f;
        }
        if (lane == 0u) {
            topk_ids[k] = win_e;
            topk_weights[k] = g_v;
            w_sum += g_v;
        }
    }
    if (lane == 0u && norm_topk_prob != 0u && w_sum > 0.0f) {
        float inv_w = 1.0f / w_sum;
        for (uint k = 0u; k < top_k; k++) {
            topk_weights[k] *= inv_w;
        }
    }
    return first_eid;
}

kernel void siphon_qwen4_moe_routed_and_shared_gu_256_q4g64(
    device const float *x [[buffer(0)]],
    device const uint *experts_packed [[buffer(1)]],
    device const uint *shared_gate_qs [[buffer(2)]],
    device const half2 *shared_gate_sb [[buffer(3)]],
    device const uint *shared_up_qs [[buffer(4)]],
    device const half2 *shared_up_sb [[buffer(5)]],
    device const float *router_logits [[buffer(6)]],
    device uint *topk_ids [[buffer(7)]],
    device float *topk_weights [[buffer(8)]],
    device float *expert_act [[buffer(9)]],
    device float *shared_act [[buffer(10)]],
    constant Qwen4MoeRoutedGateUpParams &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint k_slot = tgid.y;
    if (k_slot > p.top_k) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o = tgid.x * tgs.y + sg;
    if (o >= p.intermediate_size) {
        return;
    }

    uint u2_per_row = p.groups_per_row << 2;
    device const float4 *x4 = (device const float4 *)x;
    device const uint2 *gqs;
    device const uint2 *uqs;
    device const half2 *gsb;
    device const half2 *usb;
    device float *dst;

    if (k_slot == p.top_k) {
        ulong row = ulong(o);
        gqs = ((device const uint2 *)shared_gate_qs) + row * ulong(u2_per_row);
        uqs = ((device const uint2 *)shared_up_qs) + row * ulong(u2_per_row);
        gsb = shared_gate_sb + row * ulong(p.groups_per_row);
        usb = shared_up_sb + row * ulong(p.groups_per_row);
        dst = shared_act + row;
    } else {
        uint eid;
        if (tgid.x == 0u && k_slot == 0u && sg == 0u) {
            eid = qwen4_router_softmax_write_256(
                router_logits, p.top_k, p.norm_topk_prob, lane, topk_ids, topk_weights
            );
        } else {
            eid = qwen4_find_kth_256_no_exp(router_logits, k_slot, lane);
        }
        device const uint *e_base = experts_packed + ulong(eid) * ulong(p.expert_stride_u32);
        gqs = ((device const uint2 *)e_base) + ulong(o) * ulong(u2_per_row);
        uqs = ((device const uint2 *)(e_base + p.up_qs_off)) + ulong(o) * ulong(u2_per_row);
        gsb = ((device const half2 *)(e_base + p.gate_sb_off)) + ulong(o) * ulong(p.groups_per_row);
        usb = ((device const half2 *)(e_base + p.up_sb_off)) + ulong(o) * ulong(p.groups_per_row);
        dst = expert_act + ulong(k_slot) * ulong(p.intermediate_size) + ulong(o);
    }

    float g_sum = 0.0f;
    float u_sum = 0.0f;
    uint v = lane;
    for (; v + 32u < u2_per_row; v += 64u) {
        uint v_b = v + 32u;
        uint xb_a = v << 2;
        uint xb_b = v_b << 2;
        float4 x0_a = x4[xb_a + 0u];
        float4 x1_a = x4[xb_a + 1u];
        float4 x2_a = x4[xb_a + 2u];
        float4 x3_a = x4[xb_a + 3u];
        float4 x0_b = x4[xb_b + 0u];
        float4 x1_b = x4[xb_b + 1u];
        float4 x2_b = x4[xb_b + 2u];
        float4 x3_b = x4[xb_b + 3u];

        uint g_a = v >> 2;
        uint g_b = v_b >> 2;
        uint2 gqw_a = gqs[v];
        uint2 gqw_b = gqs[v_b];
        uint2 uqw_a = uqs[v];
        uint2 uqw_b = uqs[v_b];
        half2 gsb_a = gsb[g_a];
        half2 gsb_b = gsb[g_b];
        half2 usb_a = usb[g_a];
        half2 usb_b = usb[g_b];

        float4 xs_a = (x0_a + x1_a) + (x2_a + x3_a);
        float xsum_a = (xs_a.x + xs_a.y) + (xs_a.z + xs_a.w);
        float4 xs_b = (x0_b + x1_b) + (x2_b + x3_b);
        float xsum_b = (xs_b.x + xs_b.y) + (xs_b.z + xs_b.w);

        float gd_a = q4_u32_dot(gqw_a.x, x0_a, x1_a) + q4_u32_dot(gqw_a.y, x2_a, x3_a);
        float gd_b = q4_u32_dot(gqw_b.x, x0_b, x1_b) + q4_u32_dot(gqw_b.y, x2_b, x3_b);
        g_sum = fma(gd_a, float(gsb_a.x), fma(xsum_a, float(gsb_a.y), g_sum));
        g_sum = fma(gd_b, float(gsb_b.x), fma(xsum_b, float(gsb_b.y), g_sum));

        float ud_a = q4_u32_dot(uqw_a.x, x0_a, x1_a) + q4_u32_dot(uqw_a.y, x2_a, x3_a);
        float ud_b = q4_u32_dot(uqw_b.x, x0_b, x1_b) + q4_u32_dot(uqw_b.y, x2_b, x3_b);
        u_sum = fma(ud_a, float(usb_a.x), fma(xsum_a, float(usb_a.y), u_sum));
        u_sum = fma(ud_b, float(usb_b.x), fma(xsum_b, float(usb_b.y), u_sum));
    }
    for (; v < u2_per_row; v += 32u) {
        uint xbase = v << 2;
        float4 x0 = x4[xbase + 0u];
        float4 x1 = x4[xbase + 1u];
        float4 x2 = x4[xbase + 2u];
        float4 x3 = x4[xbase + 3u];
        uint g = v >> 2;
        uint2 gqw = gqs[v];
        uint2 uqw = uqs[v];
        half2 gsbi = gsb[g];
        half2 usbi = usb[g];
        float4 xs = (x0 + x1) + (x2 + x3);
        float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
        float gd = q4_u32_dot(gqw.x, x0, x1) + q4_u32_dot(gqw.y, x2, x3);
        g_sum = fma(gd, float(gsbi.x), fma(x_sum, float(gsbi.y), g_sum));
        float ud = q4_u32_dot(uqw.x, x0, x1) + q4_u32_dot(uqw.y, x2, x3);
        u_sum = fma(ud, float(usbi.x), fma(x_sum, float(usbi.y), u_sum));
    }

    g_sum = simd_sum(g_sum);
    u_sum = simd_sum(u_sum);
    if (lane == 0u) {
        *dst = silu_f32(g_sum) * u_sum;
    }
}

kernel void siphon_qwen4_moe_routed_and_shared_gu_256_f16(
    device const float *x [[buffer(0)]],
    device const half *gate_w [[buffer(1)]],
    device const half *up_w [[buffer(2)]],
    device const half *shared_gate_w [[buffer(3)]],
    device const half *shared_up_w [[buffer(4)]],
    device const float *router_logits [[buffer(5)]],
    device uint *topk_ids [[buffer(6)]],
    device float *topk_weights [[buffer(7)]],
    device float *expert_act [[buffer(8)]],
    device float *shared_act [[buffer(9)]],
    constant Qwen4MoeRoutedGateUpParams &p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint k_slot = tgid.y;
    if (k_slot > p.top_k) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o = tgid.x * tgs.y + sg;
    if (o >= p.intermediate_size) {
        return;
    }

    device const half *gw;
    device const half *uw;
    device float *dst;

    if (k_slot == p.top_k) {
        ulong off = ulong(o) * ulong(p.in_features);
        gw = shared_gate_w + off;
        uw = shared_up_w + off;
        dst = shared_act + ulong(o);
    } else {
        uint eid;
        if (tgid.x == 0u && k_slot == 0u && sg == 0u) {
            eid = qwen4_router_softmax_write_256(
                router_logits, p.top_k, p.norm_topk_prob, lane, topk_ids, topk_weights
            );
        } else {
            eid = qwen4_find_kth_256_no_exp(router_logits, k_slot, lane);
        }
        ulong off = (ulong(eid) * ulong(p.intermediate_size) + ulong(o)) * ulong(p.in_features);
        gw = gate_w + off;
        uw = up_w + off;
        dst = expert_act + ulong(k_slot) * ulong(p.intermediate_size) + ulong(o);
    }

    float g_sum = 0.0f;
    float u_sum = 0.0f;
    if ((p.in_features & 3u) == 0u) {
        uint vec_n = p.in_features >> 2;
        device const float4 *x4 = (device const float4 *)x;
        device const half4 *g4 = (device const half4 *)gw;
        device const half4 *u4 = (device const half4 *)uw;
        float4 g_acc = float4(0.0f);
        float4 u_acc = float4(0.0f);
        for (uint i = lane; i < vec_n; i += 32u) {
            float4 xv = x4[i];
            g_acc = fma(xv, float4(g4[i]), g_acc);
            u_acc = fma(xv, float4(u4[i]), u_acc);
        }
        g_sum = (g_acc.x + g_acc.y) + (g_acc.z + g_acc.w);
        u_sum = (u_acc.x + u_acc.y) + (u_acc.z + u_acc.w);
    } else {
        for (uint k = lane; k < p.in_features; k += 32u) {
            float xv = x[k];
            g_sum = fma(xv, float(gw[k]), g_sum);
            u_sum = fma(xv, float(uw[k]), u_sum);
        }
    }

    g_sum = simd_sum(g_sum);
    u_sum = simd_sum(u_sum);
    if (lane == 0u) {
        *dst = silu_f32(g_sum) * u_sum;
    }
}

// -----------------------------------------------------------------------------
// 27h. Qwen4 MoE Down Combine + Fused Gated Shared-Expert Down (Q4G64 & FP16)
//      Eliminates all 40 standalone `shared_down_gated` dispatches + `shared_out`
//      DRAM roundtrips! Computes all `top_k` routed experts + shared expert in one
//      pass with a single `simd_sum` per output row!
//      Grid: (ceil(hidden_size / (2 * sgs)), 1, 1), Threadgroup: (32, sgs, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_moe_down_combine_fused_shared_q4g64(
    device const float *expert_act [[buffer(0)]],
    device const uint *experts_packed [[buffer(1)]],
    device const uint *topk_ids [[buffer(2)]],
    device const float *topk_weights [[buffer(3)]],
    device const float *shared_act [[buffer(4)]],
    device const uint *shared_down_qs [[buffer(5)]],
    device const half2 *shared_down_sb [[buffer(6)]],
    device const float *sg_logit [[buffer(7)]],
    device float *out [[buffer(8)]],
    constant Qwen4MoeDownFusedParams &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint lane = tid.x;
    uint sg = tid.y;
    uint o0 = (tgid.x * tgs.y + sg) * 2u;
    if (o0 >= p.hidden_size) {
        return;
    }
    uint o1 = o0 + 1u;
    bool has1 = (o1 < p.hidden_size);

    uint u2_per_row = p.groups_per_row << 2;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (uint k = 0u; k < p.top_k; k++) {
        uint eid = topk_ids[k];
        float rw = topk_weights[k];
        device const float4 *x4 =
            (device const float4 *)(expert_act + ulong(k) * ulong(p.intermediate_size));
        device const uint *eb = experts_packed + ulong(eid) * ulong(p.expert_stride_u32);
        device const uint2 *qs0 =
            ((device const uint2 *)(eb + p.down_qs_off)) + ulong(o0) * ulong(u2_per_row);
        device const uint2 *qs1 = has1 ? (qs0 + ulong(u2_per_row)) : qs0;
        device const half2 *sb0 =
            ((device const half2 *)(eb + p.down_sb_off)) + ulong(o0) * ulong(p.groups_per_row);
        device const half2 *sb1 = has1 ? (sb0 + ulong(p.groups_per_row)) : sb0;

        for (uint v = lane; v < u2_per_row; v += 32u) {
            uint xb = v << 2;
            float4 x0 = x4[xb + 0u];
            float4 x1 = x4[xb + 1u];
            float4 x2 = x4[xb + 2u];
            float4 x3 = x4[xb + 3u];
            uint g = v >> 2;
            uint2 qw0 = qs0[v];
            half2 s0 = sb0[g];
            float4 xs = (x0 + x1) + (x2 + x3);
            float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            float d0 = q4_u32_dot(qw0.x, x0, x1) + q4_u32_dot(qw0.y, x2, x3);
            sum0 = fma(rw, fma(d0, float(s0.x), xsum * float(s0.y)), sum0);
            if (has1) {
                uint2 qw1 = qs1[v];
                half2 s1 = sb1[g];
                float d1 = q4_u32_dot(qw1.x, x0, x1) + q4_u32_dot(qw1.y, x2, x3);
                sum1 = fma(rw, fma(d1, float(s1.x), xsum * float(s1.y)), sum1);
            }
        }
    }

    // Fused shared expert down projection * sigmoid(sg_logit[0])
    float g_scale = sigmoid_f32(sg_logit[0]);
    uint s_u2_per_row = p.shared_groups_per_row << 2;
    device const float4 *sx4 = (device const float4 *)shared_act;
    device const uint2 *sqs_all = (device const uint2 *)shared_down_qs;
    device const uint2 *sqs0 = sqs_all + ulong(o0) * ulong(s_u2_per_row);
    device const uint2 *sqs1 = has1 ? (sqs0 + ulong(s_u2_per_row)) : sqs0;
    device const half2 *ssb0 = shared_down_sb + ulong(o0) * ulong(p.shared_groups_per_row);
    device const half2 *ssb1 = has1 ? (ssb0 + ulong(p.shared_groups_per_row)) : ssb0;

    for (uint v = lane; v < s_u2_per_row; v += 32u) {
        uint xb = v << 2;
        float4 x0 = sx4[xb + 0u];
        float4 x1 = sx4[xb + 1u];
        float4 x2 = sx4[xb + 2u];
        float4 x3 = sx4[xb + 3u];
        uint g = v >> 2;
        uint2 qw0 = sqs0[v];
        half2 s0 = ssb0[g];
        uint2 qw1 = has1 ? sqs1[v] : uint2(0u);
        half2 s1 = has1 ? ssb1[g] : half2(0.0h);
        float4 xs = (x0 + x1) + (x2 + x3);
        float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        float d0 = q4_u32_dot(qw0.x, x0, x1) + q4_u32_dot(qw0.y, x2, x3);
        sum0 = fma(g_scale, fma(d0, float(s0.x), xsum * float(s0.y)), sum0);
        if (has1) {
            float d1 = q4_u32_dot(qw1.x, x0, x1) + q4_u32_dot(qw1.y, x2, x3);
            sum1 = fma(g_scale, fma(d1, float(s1.x), xsum * float(s1.y)), sum1);
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    if (lane == 0u) {
        out[o0] = sum0;
        if (has1) {
            out[o1] = sum1;
        }
    }
}

// -----------------------------------------------------------------------------
// 27h2. Dedicated Zero-Branch 512-Inter Half-SG uint4 Packed-Expert MoE Down Combine
//       Specialized for Qwen4 35B-A3B (`inter==512, s_inter==512, even top_k`):
//       NO fallback branch -> minimal registers, 128-bit uint4 loads from per-expert
//       1-superpage packed slab (hits TLB warmed by `routed_and_shared_gu_256`!).
//       Grid: (ceil(hidden_size / (2 * sgs)), 1, 1), Threadgroup: (32, sgs, 1) [SG=2 -> 512 TGs]
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_moe_down_combine_fused_shared_512_q4g64(
    device const float *expert_act [[buffer(0)]],
    device const uint *experts_packed [[buffer(1)]],
    device const uint *topk_ids [[buffer(2)]],
    device const float *topk_weights [[buffer(3)]],
    device const float *shared_act [[buffer(4)]],
    device const uint *shared_down_qs [[buffer(5)]],
    device const half2 *shared_down_sb [[buffer(6)]],
    device const float *sg_logit [[buffer(7)]],
    device float *out [[buffer(8)]],
    constant Qwen4MoeDownFusedParams &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint lane = tid.x;
    uint sg = tid.y;
    uint o0 = (tgid.x * tgs.y + sg) * 2u;
    if (o0 >= p.hidden_size) {
        return;
    }
    uint o1 = o0 + 1u;
    bool has1 = (o1 < p.hidden_size);

    uint sub = lane & 15u;
    uint half_id = lane >> 4;
    uint g = sub >> 1;
    uint xb = sub << 3;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (uint k = 0u; k < p.top_k; k += 2u) {
        uint ks = k + half_id;
        uint eid = topk_ids[ks];
        float rw = topk_weights[ks];
        device const float4 *x4 = (device const float4 *)(expert_act + ulong(ks) * 512ul);
        device const uint *eb = experts_packed + ulong(eid) * ulong(p.expert_stride_u32);
        device const uint4 *dqs = ((device const uint4 *)(eb + p.down_qs_off)) + ulong(o0) * 16ul;
        device const half2 *dsb = ((device const half2 *)(eb + p.down_sb_off)) + ulong(o0) * 8ul;

        uint4 qw0 = dqs[sub];
        half2 s0 = dsb[g];
        uint4 qw1 = has1 ? dqs[16u + sub] : uint4(0u);
        half2 s1 = has1 ? dsb[8u + g] : half2(0.0h);

        float4 x0 = x4[xb + 0u];
        float4 x1 = x4[xb + 1u];
        float4 x2 = x4[xb + 2u];
        float4 x3 = x4[xb + 3u];
        float4 xs = (x0 + x1) + (x2 + x3);
        float d0 = q4_u32_dot(qw0.x, x0, x1) + q4_u32_dot(qw0.y, x2, x3);
        float d1 = has1 ? (q4_u32_dot(qw1.x, x0, x1) + q4_u32_dot(qw1.y, x2, x3)) : 0.0f;

        float4 x4v = x4[xb + 4u];
        float4 x5v = x4[xb + 5u];
        float4 x6v = x4[xb + 6u];
        float4 x7v = x4[xb + 7u];
        xs += (x4v + x5v) + (x6v + x7v);
        d0 += q4_u32_dot(qw0.z, x4v, x5v) + q4_u32_dot(qw0.w, x6v, x7v);
        if (has1) {
            d1 += q4_u32_dot(qw1.z, x4v, x5v) + q4_u32_dot(qw1.w, x6v, x7v);
        }

        float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        sum0 = fma(rw, fma(d0, float(s0.x), xsum * float(s0.y)), sum0);
        if (has1) {
            sum1 = fma(rw, fma(d1, float(s1.x), xsum * float(s1.y)), sum1);
        }
    }

    // Fused shared expert down projection * sigmoid(sg_logit[0]) (all 32 lanes x uint2 = zero divergence!)
    {
        float g_scale = sigmoid_f32(sg_logit[0]);
        device const float4 *sx4 = (device const float4 *)shared_act;
        device const uint2 *sqs0 = ((device const uint2 *)shared_down_qs) + ulong(o0) * 32ul;
        device const uint2 *sqs1 = has1 ? (sqs0 + 32ul) : sqs0;
        device const half2 *ssb0 = shared_down_sb + ulong(o0) * 8ul;
        device const half2 *ssb1 = has1 ? (ssb0 + 8ul) : ssb0;

        uint sxb = lane << 2;
        uint sg_idx = lane >> 2;
        uint2 qw0 = sqs0[lane];
        half2 s0 = ssb0[sg_idx];
        uint2 qw1 = has1 ? sqs1[lane] : uint2(0u);
        half2 s1 = has1 ? ssb1[sg_idx] : half2(0.0h);

        float4 x0 = sx4[sxb + 0u];
        float4 x1 = sx4[sxb + 1u];
        float4 x2 = sx4[sxb + 2u];
        float4 x3 = sx4[sxb + 3u];
        float4 xs = (x0 + x1) + (x2 + x3);
        float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        float d0 = q4_u32_dot(qw0.x, x0, x1) + q4_u32_dot(qw0.y, x2, x3);
        sum0 = fma(g_scale, fma(d0, float(s0.x), xsum * float(s0.y)), sum0);
        if (has1) {
            float d1 = q4_u32_dot(qw1.x, x0, x1) + q4_u32_dot(qw1.y, x2, x3);
            sum1 = fma(g_scale, fma(d1, float(s1.x), xsum * float(s1.y)), sum1);
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    if (lane == 0u) {
        out[o0] = sum0;
        if (has1) {
            out[o1] = sum1;
        }
    }
}

kernel void siphon_qwen4_moe_down_combine_fused_shared_f16(
    device const float *expert_act [[buffer(0)]],
    device const half *down_w [[buffer(1)]],
    device const uint *topk_ids [[buffer(2)]],
    device const float *topk_weights [[buffer(3)]],
    device const float *shared_act [[buffer(4)]],
    device const half *shared_down_w [[buffer(5)]],
    device const float *sg_logit [[buffer(6)]],
    device float *out [[buffer(7)]],
    constant Qwen4MoeDownFusedParams &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    uint lane = tid.x;
    uint sg = tid.y;
    uint o0 = (tgid.x * tgs.y + sg) * 2u;
    if (o0 >= p.hidden_size) {
        return;
    }
    uint o1 = o0 + 1u;
    bool has1 = (o1 < p.hidden_size);

    ulong expert_stride = ulong(p.hidden_size) * ulong(p.intermediate_size);
    float sum0 = 0.0f;
    float sum1 = 0.0f;

    if ((p.intermediate_size & 3u) == 0u) {
        uint vec_n = p.intermediate_size >> 2;
        for (uint k = 0u; k < p.top_k; k++) {
            uint eid = topk_ids[k];
            float rw = topk_weights[k];
            device const float4 *x4 =
                (device const float4 *)(expert_act + ulong(k) * ulong(p.intermediate_size));
            device const half4 *w0 =
                (device const half4 *)(down_w + ulong(eid) * expert_stride +
                                       ulong(o0) * ulong(p.intermediate_size));
            device const half4 *w1 = has1 ? (w0 + ulong(vec_n)) : w0;
            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);
            for (uint i = lane; i < vec_n; i += 32u) {
                float4 xv = x4[i];
                acc0 = fma(xv, float4(w0[i]), acc0);
                if (has1) {
                    acc1 = fma(xv, float4(w1[i]), acc1);
                }
            }
            sum0 = fma(rw, (acc0.x + acc0.y) + (acc0.z + acc0.w), sum0);
            if (has1) {
                sum1 = fma(rw, (acc1.x + acc1.y) + (acc1.z + acc1.w), sum1);
            }
        }
    } else {
        for (uint k = 0u; k < p.top_k; k++) {
            uint eid = topk_ids[k];
            float rw = topk_weights[k];
            device const float *xk = expert_act + ulong(k) * ulong(p.intermediate_size);
            device const half *w0 =
                down_w + ulong(eid) * expert_stride + ulong(o0) * ulong(p.intermediate_size);
            device const half *w1 = has1 ? (w0 + ulong(p.intermediate_size)) : w0;
            float p0 = 0.0f;
            float p1 = 0.0f;
            for (uint i = lane; i < p.intermediate_size; i += 32u) {
                float xv = xk[i];
                p0 = fma(xv, float(w0[i]), p0);
                if (has1) {
                    p1 = fma(xv, float(w1[i]), p1);
                }
            }
            sum0 = fma(rw, p0, sum0);
            if (has1) {
                sum1 = fma(rw, p1, sum1);
            }
        }
    }

    float g_scale = sigmoid_f32(sg_logit[0]);
    device const half *sw0 = shared_down_w + ulong(o0) * ulong(p.shared_intermediate_size);
    device const half *sw1 = has1 ? (sw0 + ulong(p.shared_intermediate_size)) : sw0;
    if ((p.shared_intermediate_size & 3u) == 0u) {
        uint s_vec_n = p.shared_intermediate_size >> 2;
        device const float4 *sx4 = (device const float4 *)shared_act;
        device const half4 *sw0_4 = (device const half4 *)sw0;
        device const half4 *sw1_4 = (device const half4 *)sw1;
        float4 sacc0 = float4(0.0f);
        float4 sacc1 = float4(0.0f);
        for (uint i = lane; i < s_vec_n; i += 32u) {
            float4 xv = sx4[i];
            sacc0 = fma(xv, float4(sw0_4[i]), sacc0);
            if (has1) {
                sacc1 = fma(xv, float4(sw1_4[i]), sacc1);
            }
        }
        sum0 = fma(g_scale, (sacc0.x + sacc0.y) + (sacc0.z + sacc0.w), sum0);
        if (has1) {
            sum1 = fma(g_scale, (sacc1.x + sacc1.y) + (sacc1.z + sacc1.w), sum1);
        }
    } else {
        float sp0 = 0.0f;
        float sp1 = 0.0f;
        for (uint i = lane; i < p.shared_intermediate_size; i += 32u) {
            float xv = shared_act[i];
            sp0 = fma(xv, float(sw0[i]), sp0);
            if (has1) {
                sp1 = fma(xv, float(sw1[i]), sp1);
            }
        }
        sum0 = fma(g_scale, sp0, sum0);
        if (has1) {
            sum1 = fma(g_scale, sp1, sum1);
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);

    if (lane == 0u) {
        out[o0] = sum0;
        if (has1) {
            out[o1] = sum1;
        }
    }
}

// -----------------------------------------------------------------------------
// 27i. Zero-TG-Memory Register-Only MoE Router Top-K for num_experts == 256
//      Grid: (1, 1, 1), Threadgroup: (32, 1, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_moe_router_top8_256_f32(
    device const float *logits [[buffer(0)]],
    device uint *topk_ids [[buffer(1)]],
    device float *topk_weights [[buffer(2)]],
    constant Qwen4MoeRouterParams &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float r_val[8];
    uint r_idx[8];
    float local_max = -FLT_MAX;
    #pragma unroll
    for (uint j = 0u; j < 8u; j++) {
        uint e = j * 32u + lane;
        float v = logits[e];
        r_val[j] = v;
        r_idx[j] = e;
        local_max = max(local_max, v);
    }
    float g_max = simd_max(local_max);
    float local_sum = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 8u; j++) {
        float pr = exp(r_val[j] - g_max);
        r_val[j] = pr;
        local_sum += pr;
    }
    float inv_sum = 1.0f / simd_sum(local_sum);
    #pragma unroll
    for (uint j = 0u; j < 8u; j++) {
        r_val[j] *= inv_sum;
    }

    float w_sum = 0.0f;
    for (uint k = 0u; k < p.top_k; k++) {
        float best_v = -1.0f;
        uint best_e = 0xFFFFFFFFu;
        uint best_j = 0u;
        #pragma unroll
        for (uint j = 0u; j < 8u; j++) {
            float v = r_val[j];
            uint e = r_idx[j];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
                best_j = j;
            }
        }
        float g_v = simd_max(best_v);
        uint cand_e = (best_v == g_v) ? best_e : 0xFFFFFFFFu;
        uint win_e = simd_min(cand_e);
        if (best_e == win_e) {
            r_val[best_j] = -2.0f;
        }
        if (lane == 0u) {
            topk_ids[k] = win_e;
            topk_weights[k] = g_v;
            w_sum += g_v;
        }
    }

    if (lane == 0u && p.norm_topk_prob != 0u && w_sum > 0.0f) {
        float inv_w = 1.0f / w_sum;
        for (uint k = 0u; k < p.top_k; k++) {
            topk_weights[k] *= inv_w;
        }
    }
}

// -----------------------------------------------------------------------------
// 27i. Dedicated Zero-TG-Mem Qwen4 Partial RoPE + F16 KV Write (head_dim=256, rot_dim=64)
//      NO threadgroup memory declared anywhere -> max occupancy across all 40 cores!
//      Grid: (num_q_heads + num_kv_heads, 1, 1), Threadgroup: (32, 1, 1)
// -----------------------------------------------------------------------------
kernel void siphon_qwen4_rope_kv_write_256_f16(
    device const float *q_proj_out [[buffer(0)]],
    device const float *k_in [[buffer(1)]],
    device const float *v_in [[buffer(2)]],
    device const float *q_norm [[buffer(3)]],
    device const float *k_norm [[buffer(4)]],
    device float *q_out [[buffer(5)]],
    device float *gate_out [[buffer(6)]],
    device half *k_cache [[buffer(7)]],
    device half *v_cache [[buffer(8)]],
    constant Qwen4RopeKvParams &p [[buffer(9)]],
    uint h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (h >= p.num_q_heads + p.num_kv_heads) {
        return;
    }
    float log_theta = log(p.rope_theta);
    float freq = exp(-log_theta * (2.0f * float(lane)) * (1.0f / 64.0f));
    float angle = float(p.pos) * freq;
    float cos_a;
    float sin_a = sincos(angle, cos_a);

    if (h < p.num_q_heads) {
        ulong in_base = ulong(h) * ulong(p.has_q_gate != 0u ? 512u : 256u);
        ulong out_base = ulong(h) * 256ul;
        float r[8];
        float sum_sq = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; j++) {
            uint d = lane + j * 32u;
            float qv = q_proj_out[in_base + ulong(d)];
            r[j] = qv;
            sum_sq = fma(qv, qv, sum_sq);
            if (p.has_q_gate == 1u) {
                gate_out[out_base + ulong(d)] = q_proj_out[in_base + 256ul + ulong(d)];
            }
        }
        float inv_rms = rsqrt(simd_sum(sum_sq) * (1.0f / 256.0f) + p.rms_eps);
        #pragma unroll
        for (uint j = 0u; j < 8u; j++) {
            uint d = lane + j * 32u;
            r[j] *= inv_rms * (1.0f + q_norm[d]);
        }
        float x0 = r[0];
        float x1 = r[1];
        q_out[out_base + ulong(lane)] = x0 * cos_a - x1 * sin_a;
        q_out[out_base + 32ul + ulong(lane)] = x0 * sin_a + x1 * cos_a;
        #pragma unroll
        for (uint j = 2u; j < 8u; j++) {
            q_out[out_base + ulong(lane + j * 32u)] = r[j];
        }
    } else {
        uint kvh = h - p.num_q_heads;
        ulong in_base = ulong(kvh) * 256ul;
        float r[8];
        float sum_sq = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; j++) {
            uint d = lane + j * 32u;
            float kv = k_in[in_base + ulong(d)];
            r[j] = kv;
            sum_sq = fma(kv, kv, sum_sq);
        }
        float inv_rms = rsqrt(simd_sum(sum_sq) * (1.0f / 256.0f) + p.rms_eps);
        #pragma unroll
        for (uint j = 0u; j < 8u; j++) {
            uint d = lane + j * 32u;
            r[j] *= inv_rms * (1.0f + k_norm[d]);
        }
        ulong cache_base =
            (((ulong(p.slot) * ulong(p.num_full_layers) + ulong(p.full_layer_idx)) *
                  ulong(p.num_kv_heads) +
              ulong(kvh)) *
                 ulong(p.capacity) +
             ulong(p.pos)) *
            256ul;
        float x0 = r[0];
        float x1 = r[1];
        k_cache[cache_base + ulong(lane)] = half(x0 * cos_a - x1 * sin_a);
        k_cache[cache_base + 32ul + ulong(lane)] = half(x0 * sin_a + x1 * cos_a);
        #pragma unroll
        for (uint j = 2u; j < 8u; j++) {
            k_cache[cache_base + ulong(lane + j * 32u)] = half(r[j]);
        }
        device const float4 *v4 = (device const float4 *)(v_in + in_base);
        device half4 *vc4 = (device half4 *)(v_cache + cache_base);
        vc4[lane] = half4(v4[lane]);
        vc4[lane + 32u] = half4(v4[lane + 32u]);
    }
}
