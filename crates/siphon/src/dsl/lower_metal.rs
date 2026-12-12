//! Apple Silicon Metal Shading Language (MSL 3.x) lowerer.
//!
//! Emits complete, self-contained MSL 3.x source ready for `MTLDevice::newLibraryWithSource`
//! using `simd_sum`, `float4`/`half4` vectorized loads, E2M1/Int4/FP8 decoders,
//! `simdgroup_float8x8` cooperative matrix multiply-accumulate for `TiledGemm`, and fused
//! epilogues.

use std::fmt::Write as _;

use crate::dsl::{
    EmittedKernelSource,
    epilogue::{EpilogueContext, EpilogueRequirements, emit_metal_epilogue},
    ext::{CustomKernelOp, InlineTarget},
    schedule::{MmaInst, TargetArch},
    spec::{ArgRole, KernelBody, KernelProgram, QuantEncoding},
};

/// Lowers `program` into Apple Silicon MSL 3.x source code.
#[expect(
    clippy::too_many_lines,
    reason = "Dispatches all 7 KernelBody variants into MSL codegen."
)]
pub fn emit_metal(program: &KernelProgram) -> anyhow::Result<EmittedKernelSource> {
    let sched = &program.schedule;
    let req = EpilogueRequirements::analyze(&program.epilogue);
    let smem_bytes = sched.estimate_smem_bytes(&program.body);
    let entry_symbol = match &program.body {
        KernelBody::Custom(custom) if !custom.op_name.trim().is_empty() => {
            sanitize_ident(&custom.op_name)
        }
        _ => sanitize_ident(&program.name),
    };

    let mut src = String::with_capacity(6144);
    emit_header(&mut src, program);

    let launch_grid = match &program.body {
        KernelBody::QuantGemv {
            m,
            k,
            weight_enc,
            act_enc,
            out_enc,
            grouped_experts,
        } => emit_quant_gemv(
            &mut src,
            &entry_symbol,
            *m,
            *k,
            *weight_enc,
            *act_enc,
            *out_enc,
            *grouped_experts,
            program,
            req,
        ),
        KernelBody::TiledGemm {
            m,
            n,
            k,
            weight_enc,
            act_enc,
            out_enc,
        } => emit_tiled_gemm(
            &mut src,
            &entry_symbol,
            *m,
            *n,
            *k,
            *weight_enc,
            *act_enc,
            *out_enc,
            program,
            req,
        ),
        KernelBody::RmsNorm {
            hidden,
            eps,
            one_plus_weight,
            residual_add,
        } => emit_rms_norm(
            &mut src,
            &entry_symbol,
            *hidden,
            *eps,
            *one_plus_weight,
            *residual_add,
            program,
            req,
        ),
        KernelBody::SwiGluFused {
            hidden,
            intermediate,
            weight_enc,
            act_enc,
            out_enc,
            ..
        } => emit_swiglu_fused(
            &mut src,
            &entry_symbol,
            *hidden,
            *intermediate,
            *weight_enc,
            *act_enc,
            *out_enc,
            program,
            req,
        ),
        KernelBody::MoeCombine {
            hidden,
            top_k,
            weight_enc,
        } => emit_moe_combine(
            &mut src,
            &entry_symbol,
            *hidden,
            *top_k,
            *weight_enc,
            program,
            req,
        ),
        KernelBody::AttentionDecode {
            head_dim,
            num_q_heads,
            num_kv_heads,
            kv_enc,
            split_kv,
        } => emit_attention_decode(
            &mut src,
            &entry_symbol,
            *head_dim,
            *num_q_heads,
            *num_kv_heads,
            *kv_enc,
            *split_kv,
            program,
            req,
        ),
        KernelBody::RecurrentGdnStep {
            head_dim,
            num_heads,
            state_enc,
        } => emit_recurrent_gdn(
            &mut src,
            &entry_symbol,
            *head_dim,
            *num_heads,
            *state_enc,
            program,
            req,
        ),
        KernelBody::Custom(custom) => {
            emit_custom_metal(&mut src, &entry_symbol, custom, program, req)?
        }
    };

    Ok(EmittedKernelSource {
        program_name: program.name.clone(),
        arch: TargetArch::Metal,
        file_ext: TargetArch::Metal.file_ext().to_owned(),
        entry_symbol,
        source: src,
        compile_flags: vec!["-std=metal3.1".to_owned(), "-ffast-math".to_owned()],
        launch_grid,
        launch_block: [sched.block_threads, 1, 1],
        dynamic_smem_bytes: smem_bytes,
        pdl_safe: true,
    })
}

fn sanitize_ident(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for (idx, ch) in name.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if idx == 0 && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "siphon_metal_kernel".to_owned()
    } else {
        out
    }
}

fn emit_header(out: &mut String, program: &KernelProgram) {
    let _ = writeln!(
        out,
        "// Auto-generated by Siphon Tile-Schedule Kernel DSL (Apple Silicon MSL 3.x)\n\
         // Program: {} ({})\n\
         // Description: {}\n\
         \n\
         #include <metal_stdlib>\n\
         #include <metal_simdgroup_matrix>\n\
         using namespace metal;\n\
         \n\
         constant float kE2m1Lut[16] = {{\n\
              0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,\n\
             -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f\n\
         }};\n\
         \n\
         static inline float e2m1_decode(uchar nibble) {{\n\
             return kE2m1Lut[nibble & 0xfu];\n\
         }}\n\
         \n\
         static inline float e4m3_to_f32(uchar bits) {{\n\
             uint sign = (bits >> 7) & 1u;\n\
             uint exp  = (bits >> 3) & 0xfu;\n\
             uint mant = bits & 0x7u;\n\
             float val;\n\
             if (exp == 0u) {{\n\
                 val = ldexp(float(mant), -9);\n\
             }} else if (exp == 15u && mant == 7u) {{\n\
                 val = 0.0f;\n\
             }} else {{\n\
                 val = ldexp(1.0f + float(mant) * 0.125f, int(exp) - 7);\n\
             }}\n\
             return sign ? -val : val;\n\
         }}\n\
         \n\
         static inline float ue8m0_to_f32(uchar bits) {{\n\
             return as_type<float>(bits == 0u ? 0x00400000u : (uint(bits) << 23));\n\
         }}\n\
         \n\
         static inline uchar amax_to_ue8m0(float amax) {{\n\
             float scaled = max(amax / 448.0f, 1.17549435e-38f);\n\
             uint bits = as_type<uint>(scaled);\n\
             uint exp_u = (bits >> 23) & 0xffu;\n\
             if ((bits & 0x7fffffu) != 0u && exp_u < 254u) {{\n\
                 exp_u += 1u;\n\
             }}\n\
             return uchar(exp_u);\n\
         }}\n\
         \n\
         static inline uchar f32_to_fp8_e4m3_bits(float v) {{\n\
             uint sign = (v < 0.0f) ? 0x80u : 0u;\n\
             float a = clamp(abs(v), 0.0f, 448.0f);\n\
             if (a < 1.953125e-3f) return uchar(sign);\n\
             int e;\n\
             float m = frexp(a, e);\n\
             int exp_biased = clamp(e + 6, 0, 15);\n\
             uint mant = uint(clamp(rint((m * 2.0f - 1.0f) * 8.0f), 0.0f, 7.0f));\n\
             if (exp_biased == 15 && mant == 7u) mant = 6u;\n\
             return uchar(sign | (uint(exp_biased) << 3) | mant);\n\
         }}\n\
         \n\
         static inline uchar f32_to_e2m1_nibble(float v) {{\n\
             uchar sign = v < 0.0f ? 8u : 0u;\n\
             float a = min(abs(v), 6.0f);\n\
             uchar code = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :\n\
                          (a < 1.75f) ? 3u : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u :\n\
                          (a < 5.00f) ? 6u : 7u;\n\
             return uchar(sign | code);\n\
         }}\n",
        program.name,
        program.body.kind_name(),
        program.description,
    );
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::QuantGemv fields directly for MSL codegen."
)]
fn emit_quant_gemv(
    out: &mut String,
    sym: &str,
    m: usize,
    k: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    grouped_experts: Option<usize>,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let sg_count = (sched.block_threads / 32).max(1);
    let rows_per_tg = sg_count * sched.rows_per_warp;
    let grid_x = (m as u32).div_ceil(rows_per_tg);
    let grid_y = grouped_experts.unwrap_or(1) as u32;

    let w_ty = weight_enc.metal_storage_type();
    let act_ty = act_enc.metal_storage_type();
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add || req.weighted_scatter_add {
        "float"
    } else {
        effective_out.metal_storage_type()
    };

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint M;\n\
             uint K;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {w_ty}* w [[buffer(0)]],\n\
             device const uchar* w_scales [[buffer(1)]],\n\
             device const float* w_outer [[buffer(2)]],\n\
             device const {act_ty}* x [[buffer(3)]],\n\
             device {out_ty}* out [[buffer(4)]],\n\
             device const {act_ty}* residual [[buffer(5)]],\n\
             device const float* bias [[buffer(6)]],\n\
             constant {sym}_params& p [[buffer(7)]],\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kRowsPerSg = {};\n\
             constexpr uint kDefaultM = {m}u;\n\
             constexpr uint kDefaultK = {k}u;\n\
             (void)kDefaultM; (void)kDefaultK;\n\
             uint row0 = (tgid.x * {sg_count}u + sg) * kRowsPerSg;\n\
             for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                 uint row = row0 + r;\n\
                 if (row >= p.M) continue;\n\
                 float acc = 0.0f;",
        sched.rows_per_warp
    );

    match weight_enc {
        QuantEncoding::Nvfp4 => {
            let _ = writeln!(
                out,
                "        uint row_bytes = p.K >> 1;\n\
                 uint scale_stride = p.K >> 4;\n\
                 device const uchar* w_row = w + size_t(row) * size_t(row_bytes);\n\
                 device const uchar* s_row = w_scales + size_t(row) * size_t(scale_stride);\n\
                 for (uint g = lane; g < scale_stride; g += 32u) {{\n\
                     float sc = e4m3_to_f32(s_row[g]);\n\
                     float gsum = 0.0f;\n\
                     uint b0 = g * 8u;\n\
                     uint c0 = g * 16u;\n\
                     for (uint bi = 0u; bi < 8u; ++bi) {{\n\
                         uchar packed = w_row[b0 + bi];\n\
                         gsum = fma(e2m1_decode(packed & 0xfu), float(x[c0 + bi * 2u]), gsum);\n\
                         gsum = fma(e2m1_decode(packed >> 4), float(x[c0 + bi * 2u + 1u]), gsum);\n\
                     }}\n\
                     acc = fma(sc, gsum, acc);\n\
                 }}"
            );
        }
        QuantEncoding::Int4G32 | QuantEncoding::Int4G64 => {
            let _ = writeln!(
                out,
                "        uint blocks = p.K >> 5;\n\
                 device const uchar* w_row = w + size_t(row) * size_t(p.K >> 1);\n\
                 device const half* s_row = (device const half*)w_scales + size_t(row) * size_t(blocks);\n\
                 for (uint g = lane; g < blocks; g += 32u) {{\n\
                     float sc = float(s_row[g]);\n\
                     float gsum = 0.0f;\n\
                     for (uint bi = 0u; bi < 16u; ++bi) {{\n\
                         uchar packed = w_row[g * 16u + bi];\n\
                         gsum = fma(float(int(packed & 0xfu) - 8), float(x[g * 32u + bi * 2u]), gsum);\n\
                         gsum = fma(float(int(packed >> 4) - 8), float(x[g * 32u + bi * 2u + 1u]), gsum);\n\
                     }}\n\
                     acc = fma(sc, gsum, acc);\n\
                 }}"
            );
        }
        QuantEncoding::Mxfp8 | QuantEncoding::Fp8E4m3 => {
            let sc_expr = if weight_enc == QuantEncoding::Mxfp8 {
                "ue8m0_to_f32(w_scales[size_t(row) * size_t(p.K >> 5) + (c >> 5)])"
            } else {
                "1.0f"
            };
            let _ = writeln!(
                out,
                "        device const uchar* w_row = w + size_t(row) * size_t(p.K);\n\
                 for (uint c = lane; c < p.K; c += 32u) {{\n\
                     acc = fma(e4m3_to_f32(w_row[c]) * {sc_expr}, float(x[c]), acc);\n\
                 }}"
            );
        }
        QuantEncoding::F32
        | QuantEncoding::Bf16
        | QuantEncoding::F16
        | QuantEncoding::I32
        | QuantEncoding::U32 => {
            let _ = writeln!(
                out,
                "        device const {w_ty}* w_row = w + size_t(row) * size_t(p.K);\n\
                 for (uint c = lane * 4u; c + 3u < p.K; c += 128u) {{\n\
                     float4 wv = float4(float(w_row[c]), float(w_row[c + 1u]), float(w_row[c + 2u]), float(w_row[c + 3u]));\n\
                     float4 xv = float4(float(x[c]), float(x[c + 1u]), float(x[c + 2u]), float(x[c + 3u]));\n\
                     acc += dot(wv, xv);\n\
                 }}"
            );
        }
    }

    let _ = writeln!(
        out,
        "        float val = simd_sum(acc);\n\
         float outer_scale = w_outer[row];\n\
         if (lane == 0u) {{"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "outer_scale",
        residual_expr: "float(residual[row])",
        bias_expr: "bias[row]",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "w_scales",
        out_idx: "row",
        default_out_enc: effective_out,
        indent: "            ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [grid_x, grid_y, sched.split_k]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::TiledGemm fields directly for MSL simdgroup_matrix codegen."
)]
fn emit_tiled_gemm(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let tm = sched.tile_m.clamp(8, 32);
    let tn = sched.tile_n.clamp(8, 32);
    let tk = sched.tile_k.clamp(8, 32);
    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);

    let act_ty = act_enc.metal_storage_type();
    let w_ty = weight_enc.metal_storage_type();
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out.metal_storage_type();
    let use_simdgroup = sched.mma == MmaInst::MetalSimdgroup8x8;

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint M;\n\
             uint N;\n\
             uint K;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {act_ty}* a [[buffer(0)]],\n\
             device const {w_ty}* b [[buffer(1)]],\n\
             device {out_ty}* out [[buffer(2)]],\n\
             device const {act_ty}* residual [[buffer(3)]],\n\
             constant {sym}_params& p [[buffer(4)]],\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]]\n\
         ) {{\n\
             constexpr uint kTileM = {tm}u;\n\
             constexpr uint kTileN = {tn}u;\n\
             constexpr uint kTileK = {tk}u;\n\
             constexpr uint kDefaultM = {m}u;\n\
             constexpr uint kDefaultN = {n}u;\n\
             constexpr uint kDefaultK = {k}u;\n\
             (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
             threadgroup float a_tile[kTileM * kTileK];\n\
             threadgroup float b_tile[kTileK * kTileN];\n\
             threadgroup float c_tile[kTileM * kTileN];\n\
             uint m0 = tgid.y * kTileM;\n\
             uint n0 = tgid.x * kTileN;"
    );

    if use_simdgroup {
        let _ = writeln!(
            out,
            "    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
             uint sg_r = (sg / 2u) * 8u;\n\
             uint sg_c = (sg % 2u) * 8u;\n\
             for (uint k0 = 0u; k0 < p.K; k0 += kTileK) {{\n\
                 for (uint i = tid; i < kTileM * kTileK; i += {}u) {{\n\
                     uint r = i / kTileK;\n\
                     uint c = i % kTileK;\n\
                     a_tile[i] = (m0 + r < p.M && k0 + c < p.K) ? float(a[(m0 + r) * p.K + k0 + c]) : 0.0f;\n\
                 }}\n\
                 for (uint i = tid; i < kTileK * kTileN; i += {}u) {{\n\
                     uint r = i / kTileN;\n\
                     uint c = i % kTileN;\n\
                     b_tile[i] = (n0 + c < p.N && k0 + r < p.K) ? float(b[(n0 + c) * p.K + k0 + r]) : 0.0f;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 for (uint kk = 0u; kk < kTileK; kk += 8u) {{\n\
                     simdgroup_float8x8 ma;\n\
                     simdgroup_float8x8 mb;\n\
                     simdgroup_load(ma, a_tile + (sg_r % kTileM) * kTileK + kk, kTileK);\n\
                     simdgroup_load(mb, b_tile + kk * kTileN + (sg_c % kTileN), kTileN);\n\
                     simdgroup_multiply_accumulate(acc, ma, mb, acc);\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}\n\
             simdgroup_store(acc, c_tile + (sg_r % kTileM) * kTileN + (sg_c % kTileN), kTileN);\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);",
            sched.block_threads, sched.block_threads
        );
    } else {
        let _ = writeln!(
            out,
            "    for (uint i = tid; i < kTileM * kTileN; i += {}u) {{\n\
                 uint r = m0 + i / kTileN;\n\
                 uint c = n0 + i % kTileN;\n\
                 float s = 0.0f;\n\
                 if (r < p.M && c < p.N) {{\n\
                     for (uint kk = 0u; kk < p.K; ++kk) {{\n\
                         s = fma(float(a[r * p.K + kk]), float(b[c * p.K + kk]), s);\n\
                     }}\n\
                 }}\n\
                 c_tile[i] = s;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);",
            sched.block_threads
        );
    }

    let _ = writeln!(
        out,
        "    for (uint i = tid; i < kTileM * kTileN; i += {}u) {{\n\
             uint r = m0 + i / kTileN;\n\
             uint c = n0 + i % kTileN;\n\
             if (r < p.M && c < p.N) {{\n\
                 uint out_idx = r * p.N + c;\n\
                 float val = c_tile[i];",
        sched.block_threads
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "float(residual[out_idx])",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: effective_out,
        indent: "            ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [grid_x, grid_y, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::RmsNorm fields directly for MSL codegen."
)]
fn emit_rms_norm(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    residual_add: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let effective_out = req.quantize_out.unwrap_or(QuantEncoding::Bf16);
    let out_ty = effective_out.metal_storage_type();
    let weight_expr = if one_plus_weight {
        "1.0f + float(weight[c])"
    } else {
        "float(weight[c])"
    };

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint rows;\n\
             uint hidden;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device bfloat* x [[buffer(0)]],\n\
             device const bfloat* weight [[buffer(1)]],\n\
             device {out_ty}* out [[buffer(2)]],\n\
             device const bfloat* residual [[buffer(3)]],\n\
             device uchar* out_scales [[buffer(4)]],\n\
             constant {sym}_params& p [[buffer(5)]],\n\
             uint row [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kBlockThreads = {}u;\n\
             constexpr uint kSgs = kBlockThreads / 32u;\n\
             constexpr uint kDefaultHidden = {hidden}u;\n\
             constexpr float kEps = {eps:.8e}f;\n\
             (void)kDefaultHidden;\n\
             if (row >= p.rows) return;\n\
             threadgroup float sg_sum[kSgs];\n\
             uint base = row * p.hidden;\n\
             float sum_sq = 0.0f;\n\
             for (uint c = tid; c < p.hidden; c += kBlockThreads) {{\n\
                 float xv = float(x[base + c]);",
        sched.block_threads
    );
    if residual_add {
        let _ = writeln!(
            out,
            "        xv += float(residual[base + c]);\n\
             x[base + c] = bfloat(xv);"
        );
    }
    let _ = writeln!(
        out,
        "        sum_sq = fma(xv, xv, sum_sq);\n\
         }}\n\
         float ss = simd_sum(sum_sq);\n\
         if (lane == 0u) sg_sum[sg] = ss;\n\
         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         float total_sq = (lane < kSgs) ? sg_sum[lane] : 0.0f;\n\
         total_sq = simd_sum(total_sq);\n\
         float inv_rms = rsqrt(total_sq / float(p.hidden) + kEps);\n\
         for (uint c = tid; c < p.hidden; c += kBlockThreads) {{\n\
             uint out_idx = base + c;\n\
             float val = float(x[out_idx]) * inv_rms * ({weight_expr});"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "out_scales",
        out_idx: "out_idx",
        default_out_enc: effective_out,
        indent: "        ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::SwiGluFused fields directly for MSL codegen."
)]
fn emit_swiglu_fused(
    out: &mut String,
    sym: &str,
    hidden: usize,
    intermediate: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let sg_count = (sched.block_threads / 32).max(1);
    let grid_x = (intermediate as u32).div_ceil(sg_count * sched.rows_per_warp);
    let w_ty = weight_enc.metal_storage_type();
    let act_ty = act_enc.metal_storage_type();
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out.metal_storage_type();

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint intermediate;\n\
             uint hidden;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {w_ty}* w_gate [[buffer(0)]],\n\
             device const uchar* gate_scales [[buffer(1)]],\n\
             device const float* gate_outer [[buffer(2)]],\n\
             device const {w_ty}* w_up [[buffer(3)]],\n\
             device const uchar* up_scales [[buffer(4)]],\n\
             device const float* up_outer [[buffer(5)]],\n\
             device const {act_ty}* x [[buffer(6)]],\n\
             device {out_ty}* out [[buffer(7)]],\n\
             constant {sym}_params& p [[buffer(8)]],\n\
             uint tgid [[threadgroup_position_in_grid]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kRowsPerSg = {};\n\
             constexpr uint kDefaultHidden = {hidden}u;\n\
             constexpr uint kDefaultInter = {intermediate}u;\n\
             (void)kDefaultHidden; (void)kDefaultInter;\n\
             uint row0 = (tgid * {sg_count}u + sg) * kRowsPerSg;\n\
             uint scale_stride = p.hidden >> 4;\n\
             for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                 uint row = row0 + r;\n\
                 if (row >= p.intermediate) continue;\n\
                 float acc_g = 0.0f;\n\
                 float acc_u = 0.0f;\n\
                 device const uchar* wg = (device const uchar*)w_gate + size_t(row) * size_t(p.hidden >> 1);\n\
                 device const uchar* wu = (device const uchar*)w_up + size_t(row) * size_t(p.hidden >> 1);\n\
                 for (uint g = lane; g < scale_stride; g += 32u) {{\n\
                     float sg_val = e4m3_to_f32(gate_scales[size_t(row) * size_t(scale_stride) + g]);\n\
                     float su_val = e4m3_to_f32(up_scales[size_t(row) * size_t(scale_stride) + g]);\n\
                     float gg = 0.0f;\n\
                     float uu = 0.0f;\n\
                     for (uint bi = 0u; bi < 8u; ++bi) {{\n\
                         uchar pg = wg[g * 8u + bi];\n\
                         uchar pu = wu[g * 8u + bi];\n\
                         float x0 = float(x[g * 16u + bi * 2u]);\n\
                         float x1 = float(x[g * 16u + bi * 2u + 1u]);\n\
                         gg = fma(e2m1_decode(pg & 0xfu), x0, gg);\n\
                         gg = fma(e2m1_decode(pg >> 4), x1, gg);\n\
                         uu = fma(e2m1_decode(pu & 0xfu), x0, uu);\n\
                         uu = fma(e2m1_decode(pu >> 4), x1, uu);\n\
                     }}\n\
                     acc_g = fma(sg_val, gg, acc_g);\n\
                     acc_u = fma(su_val, uu, acc_u);\n\
                 }}\n\
                 float gate_val = simd_sum(acc_g) * gate_outer[row];\n\
                 float val = simd_sum(acc_u);\n\
                 float outer_scale = up_outer[row];\n\
                 if (lane == 0u) {{",
        sched.rows_per_warp
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "gate_val",
        outer_scale: "outer_scale",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "row",
        default_out_enc: effective_out,
        indent: "            ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [grid_x, 1, 1]
}

fn emit_moe_combine(
    out: &mut String,
    sym: &str,
    hidden: usize,
    top_k: usize,
    weight_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let sg_count = (sched.block_threads / 32).max(1);
    let grid_x = (hidden as u32).div_ceil(sg_count * sched.rows_per_warp);
    let w_ty = weight_enc.metal_storage_type();

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint hidden;\n\
             uint intermediate;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {w_ty}* w_down [[buffer(0)]],\n\
             device const uchar* w_scales [[buffer(1)]],\n\
             device const float* w_outer [[buffer(2)]],\n\
             device const bfloat* expert_in [[buffer(3)]],\n\
             device const uint* expert_ids [[buffer(4)]],\n\
             device const float* expert_weights [[buffer(5)]],\n\
             device float* out [[buffer(6)]],\n\
             constant {sym}_params& p [[buffer(7)]],\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kRowsPerSg = {};\n\
             constexpr uint kDefaultHidden = {hidden}u;\n\
             constexpr uint kTopK = {top_k}u;\n\
             (void)kDefaultHidden; (void)kTopK;\n\
             uint row0 = (tgid.x * {sg_count}u + sg) * kRowsPerSg;\n\
             uint slot = tgid.y;\n\
             uint expert_id = expert_ids[slot];\n\
             float expert_weight = expert_weights[slot];\n\
             device const bfloat* x_slot = expert_in + size_t(slot) * size_t(p.intermediate);\n\
             uint scale_stride = p.intermediate >> 4;\n\
             for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                 uint row = row0 + r;\n\
                 if (row >= p.hidden) continue;\n\
                 size_t grow = size_t(expert_id) * size_t(p.hidden) + size_t(row);\n\
                 device const uchar* w_row = (device const uchar*)w_down + grow * size_t(p.intermediate >> 1);\n\
                 float acc = 0.0f;\n\
                 for (uint g = lane; g < scale_stride; g += 32u) {{\n\
                     float sc = e4m3_to_f32(w_scales[grow * size_t(scale_stride) + g]);\n\
                     float gsum = 0.0f;\n\
                     for (uint bi = 0u; bi < 8u; ++bi) {{\n\
                         uchar pk = w_row[g * 8u + bi];\n\
                         gsum = fma(e2m1_decode(pk & 0xfu), float(x_slot[g * 16u + bi * 2u]), gsum);\n\
                         gsum = fma(e2m1_decode(pk >> 4), float(x_slot[g * 16u + bi * 2u + 1u]), gsum);\n\
                     }}\n\
                     acc = fma(sc, gsum, acc);\n\
                 }}\n\
                 float val = simd_sum(acc);\n\
                 float outer_scale = w_outer[grow];\n\
                 if (lane == 0u) {{",
        sched.rows_per_warp
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "outer_scale",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "expert_weight",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "row",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "            ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [grid_x, top_k as u32, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::AttentionDecode fields directly for MSL codegen."
)]
fn emit_attention_decode(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    kv_enc: QuantEncoding,
    split_kv: usize,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let kv_ty = kv_enc.metal_storage_type();
    let kv_load = if matches!(kv_enc, QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8) {
        "e4m3_to_f32"
    } else {
        "float"
    };

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint seq_len;\n\
             float inv_sqrt_d;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const bfloat* q [[buffer(0)]],\n\
             device const {kv_ty}* k_cache [[buffer(1)]],\n\
             device const {kv_ty}* v_cache [[buffer(2)]],\n\
             device const float* kv_scales [[buffer(3)]],\n\
             device float* out_partial [[buffer(4)]],\n\
             device float* lse_partial [[buffer(5)]],\n\
             constant {sym}_params& p [[buffer(6)]],\n\
             uint3 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kNumQHeads = {num_q_heads}u;\n\
             constexpr uint kNumKvHeads = {num_kv_heads}u;\n\
             constexpr uint kGqaRatio = kNumQHeads / kNumKvHeads;\n\
             constexpr uint kSplitKv = {split_kv}u;\n\
             uint q_head = tgid.x;\n\
             uint split_id = tgid.z;\n\
             uint kv_head = q_head / kGqaRatio;\n\
             threadgroup float q_smem[kHeadDim];\n\
             for (uint d = tid; d < kHeadDim; d += {}u) {{\n\
                 q_smem[d] = float(q[q_head * kHeadDim + d]);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             uint tok_begin = (p.seq_len * split_id) / kSplitKv;\n\
             uint tok_end = (p.seq_len * (split_id + 1u)) / kSplitKv;\n\
             float m_i = -1.0e30f;\n\
             float l_i = 0.0f;\n\
             float acc_o = 0.0f;\n\
             for (uint t = tok_begin; t < tok_end; ++t) {{\n\
                 size_t kv_base = (size_t(t) * kNumKvHeads + size_t(kv_head)) * kHeadDim;\n\
                 float k_sc = kv_scales[t * kNumKvHeads + kv_head];\n\
                 float qk = 0.0f;\n\
                 for (uint d = lane; d < kHeadDim; d += 32u) {{\n\
                     qk = fma(q_smem[d], {kv_load}(k_cache[kv_base + d]) * k_sc, qk);\n\
                 }}\n\
                 qk = simd_sum(qk) * p.inv_sqrt_d;\n\
                 float m_new = max(m_i, qk);\n\
                 float alpha = exp(m_i - m_new);\n\
                 float pv = exp(qk - m_new);\n\
                 l_i = l_i * alpha + pv;\n\
                 if (tid < kHeadDim) {{\n\
                     acc_o = acc_o * alpha + pv * ({kv_load}(v_cache[kv_base + tid]) * k_sc);\n\
                 }}\n\
                 m_i = m_new;\n\
             }}\n\
             if (tid < kHeadDim) {{\n\
                 uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + tid;\n\
                 float val = (l_i > 0.0f) ? (acc_o / l_i) : 0.0f;",
        program.schedule.block_threads
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out_partial",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "        ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(
        out,
        "    }}\n\
         if (tid == 0u) {{\n\
             lse_partial[split_id * kNumQHeads + q_head] = m_i + log(max(l_i, 1.0e-30f));\n\
         }}\n\
         }}"
    );
    [num_q_heads as u32, 1, split_kv as u32]
}

fn emit_recurrent_gdn(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_heads: usize,
    state_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let st_ty = state_enc.metal_storage_type();
    let _ = writeln!(
        out,
        "kernel void {sym}(\n\
             device const bfloat* q [[buffer(0)]],\n\
             device const bfloat* k [[buffer(1)]],\n\
             device const bfloat* v [[buffer(2)]],\n\
             device const float* alpha_gate [[buffer(3)]],\n\
             device const float* beta_gate [[buffer(4)]],\n\
             device {st_ty}* state [[buffer(5)]],\n\
             device float* out [[buffer(6)]],\n\
             uint h [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kNumHeads = {num_heads}u;\n\
             if (h >= kNumHeads) return;\n\
             threadgroup float k_smem[kHeadDim];\n\
             threadgroup float q_smem[kHeadDim];\n\
             for (uint d = tid; d < kHeadDim; d += {}u) {{\n\
                 k_smem[d] = float(k[h * kHeadDim + d]);\n\
                 q_smem[d] = float(q[h * kHeadDim + d]);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float alpha = alpha_gate[h];\n\
             float beta = beta_gate[h];\n\
             for (uint row = tid; row < kHeadDim; row += {}u) {{\n\
                 uint s_base = (h * kHeadDim + row) * kHeadDim;\n\
                 float pred = 0.0f;\n\
                 for (uint col = 0u; col < kHeadDim; ++col) {{\n\
                     pred = fma(float(state[s_base + col]), k_smem[col], pred);\n\
                 }}\n\
                 float delta = beta * (float(v[h * kHeadDim + row]) - pred);\n\
                 float val = 0.0f;\n\
                 for (uint col = 0u; col < kHeadDim; ++col) {{\n\
                     float s_new = fma(delta, k_smem[col], alpha * float(state[s_base + col]));\n\
                     state[s_base + col] = {st_ty}(s_new);\n\
                     val = fma(s_new, q_smem[col], val);\n\
                 }}\n\
                 uint out_idx = h * kHeadDim + row;",
        program.schedule.block_threads, program.schedule.block_threads
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "        ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [num_heads as u32, 1, 1]
}

fn msl_scalar_type(ty: &str) -> &str {
    match ty.trim() {
        "int32_t" | "int" => "int",
        "uint32_t" | "uint" | "unsigned int" => "uint",
        "size_t" | "uint64_t" => "ulong",
        "int64_t" => "long",
        "float" => "float",
        other => other,
    }
}

fn emit_custom_metal(
    out: &mut String,
    sym: &str,
    custom: &CustomKernelOp,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> anyhow::Result<[u32; 3]> {
    let Some(InlineTarget::MetalMsl {
        helper_code,
        body_code,
    }) = custom.resolve_target(TargetArch::Metal)
    else {
        anyhow::bail!(
            "CustomKernelOp {} missing MetalMsl target for metal",
            custom.op_name
        );
    };

    if !custom.doc.is_empty() {
        let _ = writeln!(out, "\n// CustomKernelOp: {}", custom.op_name);
        for line in custom.doc.lines() {
            let _ = writeln!(out, "// {line}");
        }
    }

    if !custom.scalar_params.is_empty() {
        let _ = writeln!(out, "\nstruct {sym}_params {{");
        for (ty, name) in &custom.scalar_params {
            let _ = writeln!(out, "    {} {name};", msl_scalar_type(ty));
        }
        let _ = writeln!(out, "}};");
    }

    if !helper_code.trim().is_empty() {
        let _ = writeln!(out, "\n{helper_code}");
    }

    let mut params = Vec::new();
    for (idx, arg) in custom.args.iter().enumerate() {
        let cv = if arg.read_only { "const " } else { "" };
        let ty = arg.encoding.metal_storage_type();
        params.push(format!("device {cv}{ty}* {} [[buffer({idx})]]", arg.name));
    }
    if !custom.scalar_params.is_empty() {
        let buf_idx = custom.args.len();
        params.push(format!("constant {sym}_params& p [[buffer({buf_idx})]]"));
    }
    params.push("uint3 tgid [[threadgroup_position_in_grid]]".to_owned());
    params.push("uint tid [[thread_index_in_threadgroup]]".to_owned());
    params.push("uint sg [[simdgroup_index_in_threadgroup]]".to_owned());
    params.push("uint lane [[thread_index_in_simdgroup]]".to_owned());

    let _ = writeln!(
        out,
        "\nkernel void {sym}(\n    {}\n) {{",
        params.join(",\n    ")
    );
    let _ = writeln!(out, "    (void)tgid; (void)tid; (void)sg; (void)lane;");

    let default_out_enc = req
        .quantize_out
        .or_else(|| {
            custom
                .args
                .iter()
                .find(|a| a.role == ArgRole::Output)
                .map(|a| a.encoding)
        })
        .unwrap_or(QuantEncoding::F32);
    let out_buf_name = custom
        .args
        .iter()
        .find(|a| a.role == ArgRole::Output)
        .map_or("out", |a| a.name.as_str());

    if body_code.contains("// @EPILOGUE") && !program.epilogue.is_empty() {
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "gate_val",
            outer_scale: "outer_scale",
            residual_expr: "residual_val",
            bias_expr: "bias_val",
            scatter_weight: "scatter_weight",
            out_buf: out_buf_name,
            out_scale_buf: "out_scales",
            out_idx: "out_idx",
            default_out_enc,
            indent: "    ",
        };
        let epilogue_code = emit_metal_epilogue(&program.epilogue, &epilogue_ctx);
        let spliced = body_code.replace("// @EPILOGUE", epilogue_code.trim_end());
        let _ = writeln!(out, "{spliced}");
    } else {
        let _ = writeln!(out, "{body_code}");
    }
    let _ = writeln!(out, "}}");
    Ok(custom.grid_expr)
}
