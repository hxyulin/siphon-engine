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

        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        uint i = lane;
        for (; i + 32u < vec_n; i += 64u) {
            float4 xv_a = x4[i];
            float4 xv_b = x4[i + 32u];
            acc0 = fma(xv_a, float4(w0_4[i]), acc0);
            acc0 = fma(xv_b, float4(w0_4[i + 32u]), acc0);
            if (has_o1) {
                acc1 = fma(xv_a, float4(w1_4[i]), acc1);
                acc1 = fma(xv_b, float4(w1_4[i + 32u]), acc1);
            }
        }
        for (; i < vec_n; i += 32u) {
            float4 xv = x4[i];
            acc0 = fma(xv, float4(w0_4[i]), acc0);
            if (has_o1) {
                acc1 = fma(xv, float4(w1_4[i]), acc1);
            }
        }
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
// 17. Simdgroup-Cooperative Q4 GEMV (+ optional bias and residual add)
//     Grid: (ceil(out_features / 16), rows, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_linear_q4_ext_f32(
    device const float *x [[buffer(0)]],
    device const Q4Block *w_q4 [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device const float *residual [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Q4LinearExtParams &p [[buffer(5)]],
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

    device const float4 *x4 = (device const float4 *)(x + ulong(r) * ulong(p.in_features));
    device const Q4Block *row0 = w_q4 + ulong(o0) * ulong(p.blocks_per_row);
    device const Q4Block *row1 = has_o1 ? (w_q4 + ulong(o1) * ulong(p.blocks_per_row)) : row0;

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
// 19. Fused Gate + Up + SiLU*Mul (Q4 weights, single pass over x)
//     Grid: (ceil(intermediate_size / 8), rows, 1), Threadgroup: (32, 8, 1)
// -----------------------------------------------------------------------------
kernel void siphon_fused_gate_up_silu_q4(
    device const float *x [[buffer(0)]],
    device const Q4Block *gate_w [[buffer(1)]],
    device const Q4Block *up_w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant GateUpQ4Params &p [[buffer(4)]],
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

    device const float4 *x4 = (device const float4 *)(x + ulong(r) * ulong(p.in_features));
    device const Q4Block *g_row = gate_w + ulong(o) * ulong(p.blocks_per_row);
    device const Q4Block *u_row = up_w + ulong(o) * ulong(p.blocks_per_row);

    float g_sum = 0.0f;
    float u_sum = 0.0f;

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

        Q4Block bg = g_row[b];
        float sg_scale = float(bg.scale);
        float4 ag = float4(0.0f);
        ag = fma(xl0, float4(int(bg.qs[0] & 0x0Fu) - 8, int(bg.qs[1] & 0x0Fu) - 8, int(bg.qs[2] & 0x0Fu) - 8, int(bg.qs[3] & 0x0Fu) - 8), ag);
        ag = fma(xl1, float4(int(bg.qs[4] & 0x0Fu) - 8, int(bg.qs[5] & 0x0Fu) - 8, int(bg.qs[6] & 0x0Fu) - 8, int(bg.qs[7] & 0x0Fu) - 8), ag);
        ag = fma(xl2, float4(int(bg.qs[8] & 0x0Fu) - 8, int(bg.qs[9] & 0x0Fu) - 8, int(bg.qs[10] & 0x0Fu) - 8, int(bg.qs[11] & 0x0Fu) - 8), ag);
        ag = fma(xl3, float4(int(bg.qs[12] & 0x0Fu) - 8, int(bg.qs[13] & 0x0Fu) - 8, int(bg.qs[14] & 0x0Fu) - 8, int(bg.qs[15] & 0x0Fu) - 8), ag);
        ag = fma(xh0, float4(int(bg.qs[0] >> 4) - 8, int(bg.qs[1] >> 4) - 8, int(bg.qs[2] >> 4) - 8, int(bg.qs[3] >> 4) - 8), ag);
        ag = fma(xh1, float4(int(bg.qs[4] >> 4) - 8, int(bg.qs[5] >> 4) - 8, int(bg.qs[6] >> 4) - 8, int(bg.qs[7] >> 4) - 8), ag);
        ag = fma(xh2, float4(int(bg.qs[8] >> 4) - 8, int(bg.qs[9] >> 4) - 8, int(bg.qs[10] >> 4) - 8, int(bg.qs[11] >> 4) - 8), ag);
        ag = fma(xh3, float4(int(bg.qs[12] >> 4) - 8, int(bg.qs[13] >> 4) - 8, int(bg.qs[14] >> 4) - 8, int(bg.qs[15] >> 4) - 8), ag);
        g_sum = fma((ag.x + ag.y) + (ag.z + ag.w), sg_scale, g_sum);

        Q4Block bu = u_row[b];
        float su_scale = float(bu.scale);
        float4 au = float4(0.0f);
        au = fma(xl0, float4(int(bu.qs[0] & 0x0Fu) - 8, int(bu.qs[1] & 0x0Fu) - 8, int(bu.qs[2] & 0x0Fu) - 8, int(bu.qs[3] & 0x0Fu) - 8), au);
        au = fma(xl1, float4(int(bu.qs[4] & 0x0Fu) - 8, int(bu.qs[5] & 0x0Fu) - 8, int(bu.qs[6] & 0x0Fu) - 8, int(bu.qs[7] & 0x0Fu) - 8), au);
        au = fma(xl2, float4(int(bu.qs[8] & 0x0Fu) - 8, int(bu.qs[9] & 0x0Fu) - 8, int(bu.qs[10] & 0x0Fu) - 8, int(bu.qs[11] & 0x0Fu) - 8), au);
        au = fma(xl3, float4(int(bu.qs[12] & 0x0Fu) - 8, int(bu.qs[13] & 0x0Fu) - 8, int(bu.qs[14] & 0x0Fu) - 8, int(bu.qs[15] & 0x0Fu) - 8), au);
        au = fma(xh0, float4(int(bu.qs[0] >> 4) - 8, int(bu.qs[1] >> 4) - 8, int(bu.qs[2] >> 4) - 8, int(bu.qs[3] >> 4) - 8), au);
        au = fma(xh1, float4(int(bu.qs[4] >> 4) - 8, int(bu.qs[5] >> 4) - 8, int(bu.qs[6] >> 4) - 8, int(bu.qs[7] >> 4) - 8), au);
        au = fma(xh2, float4(int(bu.qs[8] >> 4) - 8, int(bu.qs[9] >> 4) - 8, int(bu.qs[10] >> 4) - 8, int(bu.qs[11] >> 4) - 8), au);
        au = fma(xh3, float4(int(bu.qs[12] >> 4) - 8, int(bu.qs[13] >> 4) - 8, int(bu.qs[14] >> 4) - 8, int(bu.qs[15] >> 4) - 8), au);
        u_sum = fma((au.x + au.y) + (au.z + au.w), su_scale, u_sum);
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
