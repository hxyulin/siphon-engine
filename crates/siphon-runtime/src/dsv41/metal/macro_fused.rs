//! Safe Apple Silicon Metal macro-fused kernels for DeepSeek-V4.1 (`B=1` decode, `T=5` verify,
//! batched decode, and prefill):
//! 1. **`dsv41_mhc_post_and_pre_rmsnorm_bf16`**: Fuses `mhc_post` (`1`-branch Attn->FFN or
//!    `2`-branch FFN->Next-Attn/Final-Norm) + `mhc_pre` collapse + `RMSNorm` in a single pass
//!    over `h`, eliminating 79 full-GPU barriers, 79 dispatches, and ~3.2 MB of intermediate
//!    residual reads/writes per forward pass while allowing `mhc_proj` to overlap with the
//!    following GEMM wave (`wq_a`/`wkv`/`comp` or `router_gemm`/`fwht_x`).
//! 2. **`dsv41_wkv_norm_rope_swa_nvfp4_bf16`**: Fuses `kv_norm` (`RMSNorm`) + interleaved partial
//!    `RoPE` + block-16 `NVFP4` quantization + SWA ring/stage/undo write in a single 256-thread
//!    threadgroup per token (`hd == 512`), eliminating 80 dispatches per forward pass (`rope_wkv` +
//!    `swa_quant_write`) and running concurrently with `q_norm`.

use anyhow::{Context as _, Result};

use crate::metal::device::{
    MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
};

const DSV41_MACRO_FUSED_MSL: &str = r"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

static inline float mf_e4m3_to_f32(uchar bits) {
    uint b = uint(bits);
    uint sign = (b & 0x80u) << 24u;
    uint em = b & 0x7fu;
    float norm = as_type<float>(sign | ((em + 960u) << 20u));
    float sub = as_type<float>(sign | as_type<uint>(float(em) * 0.001953125f));
    return select(select(norm, sub, em < 8u), 0.0f, em == 127u);
}

static inline uchar mf_f32_to_fp8_e4m3_bits(float v) {
    uint sign = (v < 0.0f) ? 0x80u : 0u;
    float a = clamp(abs(v), 0.0f, 448.0f);
    if (a < 0.015625f) {
        int sm = int(rint(a * 512.0f));
        if (sm <= 0) return uchar(sign);
        if (sm >= 8) return uchar(sign | (1u << 3u));
        return uchar(sign | uint(sm));
    }
    int e;
    float m = frexp(a, e);
    int exp_biased = e + 6;
    int mant = int(rint((m * 2.0f - 1.0f) * 8.0f));
    if (mant >= 8) { mant = 0; exp_biased += 1; }
    if (exp_biased >= 15) { exp_biased = 15; if (mant > 6) mant = 6; }
    return uchar(sign | (uint(exp_biased) << 3u) | uint(mant));
}

static inline uchar mf_f32_to_e2m1_nibble(float v) {
    uchar sign = (v < 0.0f) ? 8u : 0u;
    float a = min(abs(v), 6.0f);
    uchar code = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :
                 (a < 1.75f) ? 3u : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u :
                 (a < 5.00f) ? 6u : 7u;
    return uchar(sign | code);
}

// ---------------------------------------------------------------------------
// 1. Fused mHC Post (1 or 2 branch adds) + mHC Pre-Collapse + RMSNorm (hc == 4, dim % 4 == 0)
//    1 TG (256 threads = 8 SGs) per token: reads `h_in` + `branch_a` [+ `branch_b`] ONCE,
//    writes updated `h_out[t, 0..3, d]`, keeps collapsed `pre[t, d]` in registers, reduces
//    `sumsq(pre)` in TG SRAM, and writes `x_out[t, d] = rmsnorm(pre) * norm_w[d]`.
// ---------------------------------------------------------------------------
struct MhcPostPreRmsParams {
    uint n_tokens;
    uint dim;
    uint has_branch_b;
    float eps;
};

kernel void dsv41_mhc_post_and_pre_rmsnorm_hc4_bf16(
    device const bfloat* h_in [[buffer(0)]],
    device const bfloat* branch_a [[buffer(1)]],
    device const bfloat* branch_b [[buffer(2)]],
    device const float* post [[buffer(3)]],
    device const float* comb [[buffer(4)]],
    device const float* pre_mix [[buffer(5)]],
    device const bfloat* norm_w [[buffer(6)]],
    device bfloat* h_out [[buffer(7)]],
    device bfloat* x_out [[buffer(8)]],
    constant MhcPostPreRmsParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    if (t >= p.n_tokens) return;

    ulong dim_u64 = ulong(p.dim);
    ulong h_t_base = ulong(t) * 4ul * dim_u64;
    ulong br_t_base = ulong(t) * dim_u64;

    float p0 = post[ulong(t) * 4ul + 0ul];
    float p1 = post[ulong(t) * 4ul + 1ul];
    float p2 = post[ulong(t) * 4ul + 2ul];
    float p3 = post[ulong(t) * 4ul + 3ul];

    ulong cb = ulong(t) * 16ul;
    float c00 = comb[cb + 0ul],  c01 = comb[cb + 1ul],  c02 = comb[cb + 2ul],  c03 = comb[cb + 3ul];
    float c10 = comb[cb + 4ul],  c11 = comb[cb + 5ul],  c12 = comb[cb + 6ul],  c13 = comb[cb + 7ul];
    float c20 = comb[cb + 8ul],  c21 = comb[cb + 9ul],  c22 = comb[cb + 10ul], c23 = comb[cb + 11ul];
    float c30 = comb[cb + 12ul], c31 = comb[cb + 13ul], c32 = comb[cb + 14ul], c33 = comb[cb + 15ul];

    float m0 = pre_mix[ulong(t) * 4ul + 0ul];
    float m1 = pre_mix[ulong(t) * 4ul + 1ul];
    float m2 = pre_mix[ulong(t) * 4ul + 2ul];
    float m3 = pre_mix[ulong(t) * 4ul + 3ul];

    // Up to 8 vec4s/thread covers dim <= 8192 (DeepSeek-V4.1 dim=5120 => 5 vec4s/thread).
    float4 pre_reg[8];
    uint n_vec4 = p.dim >> 2u;
    float ss = 0.0f;
    uint k_it = 0u;
    for (uint v = tid; v < n_vec4; v += 256u) {
        ulong d4 = ulong(v) << 2ul;
        float4 br = float4(*(device const bfloat4*)(branch_a + br_t_base + d4));
        if (p.has_branch_b != 0u) {
            br += float4(*(device const bfloat4*)(branch_b + br_t_base + d4));
        }
        float4 r0 = float4(*(device const bfloat4*)(h_in + h_t_base + 0ul * dim_u64 + d4));
        float4 r1 = float4(*(device const bfloat4*)(h_in + h_t_base + 1ul * dim_u64 + d4));
        float4 r2 = float4(*(device const bfloat4*)(h_in + h_t_base + 2ul * dim_u64 + d4));
        float4 r3 = float4(*(device const bfloat4*)(h_in + h_t_base + 3ul * dim_u64 + d4));

        bfloat4 o0 = bfloat4(fma(r3, float4(c30), fma(r2, float4(c20), fma(r1, float4(c10), fma(r0, float4(c00), br * p0)))));
        bfloat4 o1 = bfloat4(fma(r3, float4(c31), fma(r2, float4(c21), fma(r1, float4(c11), fma(r0, float4(c01), br * p1)))));
        bfloat4 o2 = bfloat4(fma(r3, float4(c32), fma(r2, float4(c22), fma(r1, float4(c12), fma(r0, float4(c02), br * p2)))));
        bfloat4 o3 = bfloat4(fma(r3, float4(c33), fma(r2, float4(c23), fma(r1, float4(c13), fma(r0, float4(c03), br * p3)))));

        *(device bfloat4*)(h_out + h_t_base + 0ul * dim_u64 + d4) = o0;
        *(device bfloat4*)(h_out + h_t_base + 1ul * dim_u64 + d4) = o1;
        *(device bfloat4*)(h_out + h_t_base + 2ul * dim_u64 + d4) = o2;
        *(device bfloat4*)(h_out + h_t_base + 3ul * dim_u64 + d4) = o3;

        float4 pv = float4(bfloat4(fma(float4(o3), float4(m3), fma(float4(o2), float4(m2), fma(float4(o1), float4(m1), float4(o0) * m0)))));
        ss += dot(pv, pv);
        if (k_it < 8u) {
            pre_reg[k_it] = pv;
        }
        k_it += 1u;
    }

    threadgroup float s_red[8];
    float sg_s = simd_sum(ss);
    if (lane == 0u) s_red[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? s_red[lane] : 0.0f);
        if (lane == 0u) s_red[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_red[0];

    k_it = 0u;
    for (uint v = tid; v < n_vec4; v += 256u) {
        ulong d4 = ulong(v) << 2ul;
        float4 pv;
        if (k_it < 8u) {
            pv = pre_reg[k_it];
        } else {
            float4 o0 = float4(*(device const bfloat4*)(h_out + h_t_base + 0ul * dim_u64 + d4));
            float4 o1 = float4(*(device const bfloat4*)(h_out + h_t_base + 1ul * dim_u64 + d4));
            float4 o2 = float4(*(device const bfloat4*)(h_out + h_t_base + 2ul * dim_u64 + d4));
            float4 o3 = float4(*(device const bfloat4*)(h_out + h_t_base + 3ul * dim_u64 + d4));
            pv = float4(bfloat4(fma(o3, float4(m3), fma(o2, float4(m2), fma(o1, float4(m1), o0 * m0)))));
        }
        float4 w = float4(*(device const bfloat4*)(norm_w + d4));
        *(device bfloat4*)(x_out + br_t_base + d4) = bfloat4((pv * inv) * w);
        k_it += 1u;
    }
}

// ---------------------------------------------------------------------------
// 2. Fused WKV RMSNorm + Interleaved Partial RoPE + Block-16 NVFP4 Quant + SWA Write
//    1 TG (256 threads) per token for head_dim == 512:
//    Replaces 3 separate kernels (`kv_norm` + `rope_wkv` + `swa_quant_write_nvfp4` / `quant_pack`)!
// ---------------------------------------------------------------------------
struct WkvNormRopeSwaNvfp4Params {
    uint n_rows;
    uint head_dim;
    uint rope_dim;
    uint start_pos;
    uint win_size;
    uint write_ring;
    uint record_undo;
    uint do_stage;
    uint stage_row_offset;
    float eps;
};

kernel void dsv41_wkv_norm_rope_swa_nvfp4_hd512(
    device const bfloat* wkv_raw [[buffer(0)]],
    device const bfloat* kv_norm_w [[buffer(1)]],
    device const float* cos_tbl [[buffer(2)]],
    device const float* sin_tbl [[buffer(3)]],
    device const uint* pos_ids [[buffer(4)]],
    device uchar* ring_q [[buffer(5)]],
    device uchar* ring_s [[buffer(6)]],
    device uchar* undo_q [[buffer(7)]],
    device uchar* undo_s [[buffer(8)]],
    device uchar* stage_q [[buffer(9)]],
    device uchar* stage_s [[buffer(10)]],
    constant WkvNormRopeSwaNvfp4Params& p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    if (t >= p.n_rows) return;

    threadgroup float s_v[512];
    threadgroup float s_red[8];

    ulong row_off = ulong(t) * 512ul;
    uint i0 = tid;
    uint i1 = tid + 256u;
    float x0 = float(wkv_raw[row_off + ulong(i0)]);
    float x1 = float(wkv_raw[row_off + ulong(i1)]);
    float ss = fma(x0, x0, x1 * x1);
    float sg_s = simd_sum(ss);
    if (lane == 0u) s_red[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? s_red[lane] : 0.0f);
        if (lane == 0u) s_red[0] = rsqrt(tot * (1.0f / 512.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_red[0];

    s_v[i0] = float(bfloat((x0 * inv) * float(kv_norm_w[i0])));
    s_v[i1] = float(bfloat((x1 * inv) * float(kv_norm_w[i1])));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Interleaved partial RoPE on tail [512 - rope_dim .. 512) in TG SRAM.
    uint half_rope = p.rope_dim >> 1u;
    if (tid < half_rope) {
        uint rope_start = 512u - p.rope_dim;
        uint pos = pos_ids[t];
        ulong cs_idx = ulong(pos) * ulong(half_rope) + ulong(tid);
        float c = cos_tbl[cs_idx];
        float s = sin_tbl[cs_idx];
        uint idx0 = rope_start + tid * 2u;
        float a = s_v[idx0];
        float b = s_v[idx0 + 1u];
        s_v[idx0]      = float(bfloat(fma(a, c, -b * s)));
        s_v[idx0 + 1u] = float(bfloat(fma(a, s,  b * c)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Quantize 32 blocks of 16 -> NVFP4 + E4M3 scale (1 full simdgroup, tid < 32).
    if (tid < 32u) {
        uint b = tid;
        float blk[16];
        float bmax = 0.01171875f;
        uint b_off = b << 4u;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            float v = s_v[b_off + j];
            blk[j] = v;
            bmax = max(bmax, fabs(v));
        }
        uchar sc_u8 = mf_f32_to_fp8_e4m3_bits(min(bmax / 6.0f, 448.0f));
        float sc = mf_e4m3_to_f32(sc_u8);
        float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

        uchar qbytes[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            uchar q0 = mf_f32_to_e2m1_nibble(blk[j << 1u] * inv_sc);
            uchar q1 = mf_f32_to_e2m1_nibble(blk[(j << 1u) + 1u] * inv_sc);
            qbytes[j] = uchar(uint(q0) | (uint(q1) << 4u));
        }

        ulong q_off = ulong(b << 3u);
        if (p.write_ring != 0u) {
            uint slot = (p.start_pos + t) % p.win_size;
            ulong rq_base = ulong(slot) * 256ul;
            ulong rs_base = ulong(slot) * 32ul;
            if (p.record_undo != 0u) {
                ulong uq_base = ulong(t) * 256ul;
                ulong us_base = ulong(t) * 32ul;
                undo_s[us_base + ulong(b)] = ring_s[rs_base + ulong(b)];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    undo_q[uq_base + q_off + ulong(j)] = ring_q[rq_base + q_off + ulong(j)];
                }
            }
            ring_s[rs_base + ulong(b)] = sc_u8;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                ring_q[rq_base + q_off + ulong(j)] = qbytes[j];
            }
        }
        if (p.do_stage != 0u) {
            ulong sq_base = ulong(p.stage_row_offset + t) * 256ul;
            ulong ss_base = ulong(p.stage_row_offset + t) * 32ul;
            stage_s[ss_base + ulong(b)] = sc_u8;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                stage_q[sq_base + q_off + ulong(j)] = qbytes[j];
            }
        }
    }
}
";

#[repr(C)]
#[derive(Clone, Copy)]
struct MhcPostPreRmsParams {
    n_tokens: u32,
    dim: u32,
    has_branch_b: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WkvNormRopeSwaNvfp4Params {
    n_rows: u32,
    head_dim: u32,
    rope_dim: u32,
    start_pos: u32,
    win_size: u32,
    write_ring: u32,
    record_undo: u32,
    do_stage: u32,
    stage_row_offset: u32,
    eps: f32,
}

pub(super) struct Dsv41MetalMacroFused {
    _lib: MetalLibrary,
    mhc_post_and_pre_rmsnorm_hc4_bf16: MetalPipeline,
    wkv_norm_rope_swa_nvfp4_hd512: MetalPipeline,
}

impl Dsv41MetalMacroFused {
    pub(super) fn compile(dev: &MetalDevice) -> Result<Self> {
        let lib = dev
            .compile_source(DSV41_MACRO_FUSED_MSL)
            .context("compiling DeepSeek-V4.1 Metal macro-fused kernels")?;
        Ok(Self {
            mhc_post_and_pre_rmsnorm_hc4_bf16: dev
                .create_pipeline(&lib, "dsv41_mhc_post_and_pre_rmsnorm_hc4_bf16")?,
            wkv_norm_rope_swa_nvfp4_hd512: dev
                .create_pipeline(&lib, "dsv41_wkv_norm_rope_swa_nvfp4_hd512")?,
            _lib: lib,
        })
    }

    #[expect(clippy::too_many_arguments, reason = "fused mHC post+pre+RMSNorm ABI")]
    pub(super) fn mhc_post_and_pre_rmsnorm_hc4_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        h_in: (&MetalBuffer, u64),
        branch_a: (&MetalBuffer, u64),
        branch_b: (&MetalBuffer, u64),
        post: (&MetalBuffer, u64),
        comb: (&MetalBuffer, u64),
        pre_mix: (&MetalBuffer, u64),
        norm_w: (&MetalBuffer, u64),
        h_out: (&MetalBuffer, u64),
        x_out: (&MetalBuffer, u64),
        n_tokens: usize,
        dim: usize,
        has_branch_b: bool,
        eps: f32,
    ) {
        if n_tokens == 0 || dim == 0 {
            return;
        }
        cmd.dispatch(
            &self.mhc_post_and_pre_rmsnorm_hc4_bf16,
            (n_tokens as u32, 1, 1),
            (256, 1, 1),
            &[
                h_in, branch_a, branch_b, post, comb, pre_mix, norm_w, h_out, x_out,
            ],
            Some(&MhcPostPreRmsParams {
                n_tokens: n_tokens as u32,
                dim: dim as u32,
                has_branch_b: u32::from(has_branch_b),
                eps,
            }),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "fused WKV norm+RoPE+NVFP4 SWA ABI"
    )]
    pub(super) fn wkv_norm_rope_swa_nvfp4_hd512(
        &self,
        cmd: &mut MetalCmdEncoder,
        wkv_raw: (&MetalBuffer, u64),
        kv_norm_w: (&MetalBuffer, u64),
        cos_tbl: (&MetalBuffer, u64),
        sin_tbl: (&MetalBuffer, u64),
        pos_ids: (&MetalBuffer, u64),
        ring_q: (&MetalBuffer, u64),
        ring_s: (&MetalBuffer, u64),
        undo_q: (&MetalBuffer, u64),
        undo_s: (&MetalBuffer, u64),
        stage_q: (&MetalBuffer, u64),
        stage_s: (&MetalBuffer, u64),
        n_rows: usize,
        head_dim: usize,
        rope_dim: usize,
        start_pos: usize,
        win_size: usize,
        write_ring: bool,
        record_undo: bool,
        do_stage: bool,
        stage_row_offset: usize,
        eps: f32,
    ) {
        if n_rows == 0 {
            return;
        }
        cmd.dispatch(
            &self.wkv_norm_rope_swa_nvfp4_hd512,
            (n_rows as u32, 1, 1),
            (256, 1, 1),
            &[
                wkv_raw, kv_norm_w, cos_tbl, sin_tbl, pos_ids, ring_q, ring_s, undo_q, undo_s,
                stage_q, stage_s,
            ],
            Some(&WkvNormRopeSwaNvfp4Params {
                n_rows: n_rows as u32,
                head_dim: head_dim as u32,
                rope_dim: rope_dim as u32,
                start_pos: start_pos as u32,
                win_size: win_size as u32,
                write_ring: u32::from(write_ring),
                record_undo: u32::from(record_undo),
                do_stage: u32::from(do_stage),
                stage_row_offset: stage_row_offset as u32,
                eps,
            }),
        );
    }
}
