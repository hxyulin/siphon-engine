#include <metal_stdlib>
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

    float sum_sq = 0.0f;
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
    threadgroup float sg_sums[8];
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
