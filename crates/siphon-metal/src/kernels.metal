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
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint r = tgid.y;
    if (r >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o0 = (tgid.x * 8u + sg) * 2u;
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
//      Grid: (ceil(out_features / 16), rows, 1), Threadgroup: (32, 8, 1)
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
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint r = tgid.y;
    if (r >= p.rows) {
        return;
    }
    uint lane = tid.x;
    uint sg = tid.y;
    uint o0 = (tgid.x * 8u + sg) * 2u;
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

        // Issue all weight and scale/bias loads together to hide unified-memory latency.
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
