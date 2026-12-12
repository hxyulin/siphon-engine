//! C++20 CPU SIMD lowerer targeting x86-64 AVX-512, x86-64 AVX2+FMA, and AArch64 ARM NEON.
//!
//! Emits standalone C++20 kernels with target-specific SIMD attributes/intrinsics, block-quant
//! unpackers (NVFP4 E2M1, MXFP8/FP8 E4M3, Int4G32, BF16/F16), and fused inline epilogues.

use std::fmt::Write as _;

use crate::dsl::{
    EmittedKernelSource,
    epilogue::{EpilogueContext, EpilogueRequirements, emit_cpu_epilogue},
    ext::{CustomKernelOp, InlineTarget},
    schedule::TargetArch,
    spec::{ArgRole, KernelBody, KernelProgram, QuantEncoding},
};

/// Lowers `program` into C++20 SIMD source for `arch` (`CpuAvx512`, `CpuAvx2`, or `CpuNeon`).
#[expect(
    clippy::too_many_lines,
    reason = "Dispatches all 7 KernelBody variants into C++20 SIMD codegen."
)]
pub fn emit_cpu(program: &KernelProgram, arch: TargetArch) -> anyhow::Result<EmittedKernelSource> {
    let req = EpilogueRequirements::analyze(&program.epilogue);
    let entry_symbol = match &program.body {
        KernelBody::Custom(custom) if !custom.op_name.trim().is_empty() => {
            sanitize_ident(&custom.op_name)
        }
        _ => sanitize_ident(&program.name),
    };

    let mut src = String::with_capacity(6144);
    emit_header(&mut src, program, arch);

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
            arch,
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
            arch,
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
            arch,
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
            arch,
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
            arch,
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
            arch,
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
            arch,
            req,
        ),
        KernelBody::Custom(custom) => {
            emit_custom_cpu(&mut src, &entry_symbol, custom, program, arch, req)?
        }
    };

    let compile_flags = match arch {
        TargetArch::CpuAvx512 => vec![
            "-std=c++20".to_owned(),
            "-O3".to_owned(),
            "-mavx512f".to_owned(),
            "-mavx512vl".to_owned(),
            "-mfma".to_owned(),
        ],
        TargetArch::CpuAvx2 => vec![
            "-std=c++20".to_owned(),
            "-O3".to_owned(),
            "-mavx2".to_owned(),
            "-mfma".to_owned(),
        ],
        _ => vec!["-std=c++20".to_owned(), "-O3".to_owned()],
    };

    Ok(EmittedKernelSource {
        program_name: program.name.clone(),
        arch,
        file_ext: arch.file_ext().to_owned(),
        entry_symbol,
        source: src,
        compile_flags,
        launch_grid,
        launch_block: [1, 1, 1],
        dynamic_smem_bytes: 0,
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
        "siphon_cpu_kernel".to_owned()
    } else {
        out
    }
}

const fn target_attr(arch: TargetArch) -> &'static str {
    match arch {
        TargetArch::CpuAvx512 => "__attribute__((target(\"avx512f,avx512vl,fma\"))) ",
        TargetArch::CpuAvx2 => "__attribute__((target(\"avx2,fma\"))) ",
        _ => "",
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits self-contained C++20 SIMD dot-product and quantization helpers."
)]
fn emit_header(out: &mut String, program: &KernelProgram, arch: TargetArch) {
    let simd_inc = match arch {
        TargetArch::CpuAvx512 | TargetArch::CpuAvx2 => "#include <immintrin.h>",
        TargetArch::CpuNeon => "#include <arm_neon.h>",
        _ => "",
    };
    let simd_dot_impl = match arch {
        TargetArch::CpuAvx512 => {
            "__attribute__((target(\"avx512f,avx512vl,fma\")))\n\
             static inline float simd_dot_f32(const float* a, const float* b, int n) {\n\
                 __m512 acc = _mm512_setzero_ps();\n\
                 int i = 0;\n\
                 for (; i + 16 <= n; i += 16) {\n\
                     acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);\n\
                 }\n\
                 float sum = _mm512_reduce_add_ps(acc);\n\
                 for (; i < n; ++i) sum += a[i] * b[i];\n\
                 return sum;\n\
             }"
        }
        TargetArch::CpuAvx2 => {
            "__attribute__((target(\"avx2,fma\")))\n\
             static inline float simd_dot_f32(const float* a, const float* b, int n) {\n\
                 __m256 acc = _mm256_setzero_ps();\n\
                 int i = 0;\n\
                 for (; i + 8 <= n; i += 8) {\n\
                     acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);\n\
                 }\n\
                 __m128 lo = _mm256_castps256_ps128(acc);\n\
                 __m128 hi = _mm256_extractf128_ps(acc, 1);\n\
                 __m128 s = _mm_add_ps(lo, hi);\n\
                 s = _mm_hadd_ps(s, s);\n\
                 s = _mm_hadd_ps(s, s);\n\
                 float sum = _mm_cvtss_f32(s);\n\
                 for (; i < n; ++i) sum += a[i] * b[i];\n\
                 return sum;\n\
             }"
        }
        _ => {
            "static inline float simd_dot_f32(const float* a, const float* b, int n) {\n\
                 float32x4_t acc = vdupq_n_f32(0.0f);\n\
                 int i = 0;\n\
                 for (; i + 4 <= n; i += 4) {\n\
                     acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));\n\
                 }\n\
                 float sum = vaddvq_f32(acc);\n\
                 for (; i < n; ++i) sum += a[i] * b[i];\n\
                 return sum;\n\
             }"
        }
    };

    let _ = writeln!(
        out,
        "// Auto-generated by Siphon Tile-Schedule Kernel DSL (C++20 CPU SIMD: {arch})\n\
         // Program: {} ({})\n\
         // Description: {}\n\
         \n\
         #include <algorithm>\n\
         #include <cmath>\n\
         #include <cstddef>\n\
         #include <cstdint>\n\
         #include <cstring>\n\
         #include <vector>\n\
         {simd_inc}\n\
         \n\
         namespace {{\n\
         \n\
         constexpr float kE2m1Lut[16] = {{\n\
              0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,\n\
             -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f\n\
         }};\n\
         \n\
         static inline float bf16_to_f32(uint16_t bits) {{\n\
             uint32_t u = static_cast<uint32_t>(bits) << 16;\n\
             float f;\n\
             std::memcpy(&f, &u, sizeof(f));\n\
             return f;\n\
         }}\n\
         \n\
         static inline uint16_t f32_to_bf16_bits(float v) {{\n\
             uint32_t u;\n\
             std::memcpy(&u, &v, sizeof(u));\n\
             return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);\n\
         }}\n\
         \n\
         static inline uint16_t f32_to_f16_bits(float v) {{\n\
             return f32_to_bf16_bits(v);\n\
         }}\n\
         \n\
         static inline float e4m3_to_f32(uint8_t bits) {{\n\
             uint32_t sign = (bits >> 7) & 1u;\n\
             uint32_t exp_v = (bits >> 3) & 0xfu;\n\
             uint32_t mant = bits & 0x7u;\n\
             float val = (exp_v == 0u)\n\
                 ? std::ldexp(static_cast<float>(mant), -9)\n\
                 : ((exp_v == 15u && mant == 7u) ? 0.0f : std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp_v) - 7));\n\
             return sign ? -val : val;\n\
         }}\n\
         \n\
         static inline float ue8m0_to_f32(uint8_t bits) {{\n\
             uint32_t u = bits == 0u ? 0x00400000u : (static_cast<uint32_t>(bits) << 23);\n\
             float f;\n\
             std::memcpy(&f, &u, sizeof(f));\n\
             return f;\n\
         }}\n\
         \n\
         static inline uint8_t amax_to_ue8m0(float amax) {{\n\
             float scaled = std::max(amax / 448.0f, 1.17549435e-38f);\n\
             uint32_t bits;\n\
             std::memcpy(&bits, &scaled, sizeof(bits));\n\
             uint32_t exp_u = (bits >> 23) & 0xffu;\n\
             if ((bits & 0x7fffffu) != 0u && exp_u < 254u) exp_u += 1u;\n\
             return static_cast<uint8_t>(exp_u);\n\
         }}\n\
         \n\
         static inline uint8_t f32_to_fp8_e4m3_bits(float v) {{\n\
             uint32_t sign = (v < 0.0f) ? 0x80u : 0u;\n\
             float a = std::clamp(std::fabs(v), 0.0f, 448.0f);\n\
             if (a < 1.953125e-3f) return static_cast<uint8_t>(sign);\n\
             int e;\n\
             float m = std::frexp(a, &e);\n\
             int exp_biased = std::clamp(e + 6, 0, 15);\n\
             uint32_t mant = static_cast<uint32_t>(std::clamp(std::nearbyint((m * 2.0f - 1.0f) * 8.0f), 0.0f, 7.0f));\n\
             if (exp_biased == 15 && mant == 7u) mant = 6u;\n\
             return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp_biased) << 3) | mant);\n\
         }}\n\
         \n\
         static inline uint8_t f32_to_e2m1_nibble(float v) {{\n\
             uint8_t sign = v < 0.0f ? 8u : 0u;\n\
             float a = std::min(std::fabs(v), 6.0f);\n\
             uint8_t code = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :\n\
                            (a < 1.75f) ? 3u : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u :\n\
                            (a < 5.00f) ? 6u : 7u;\n\
             return static_cast<uint8_t>(sign | code);\n\
         }}\n\
         \n\
         {simd_dot_impl}\n\
         \n\
         }}  // namespace\n",
        program.name,
        program.body.kind_name(),
        program.description,
    );
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::QuantGemv fields directly for C++ SIMD codegen."
)]
fn emit_quant_gemv(
    out: &mut String,
    sym: &str,
    m: usize,
    k: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    _grouped_experts: Option<usize>,
    program: &KernelProgram,
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let w_ty = weight_enc.cpp_storage_type();
    let act_ty = act_enc.cpp_storage_type();
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add || req.weighted_scatter_add {
        "float"
    } else {
        effective_out.cpp_storage_type()
    };
    let act_load = match act_enc {
        QuantEncoding::Bf16 | QuantEncoding::F16 => "bf16_to_f32(x[c])",
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => "e4m3_to_f32(x[c])",
        _ => "static_cast<float>(x[c])",
    };
    let res_load = match act_enc {
        QuantEncoding::Bf16 | QuantEncoding::F16 => "bf16_to_f32(residual[row])",
        _ => "static_cast<float>(residual[row])",
    };

    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n\
             const {w_ty}* w,\n\
             const uint8_t* w_scales,\n\
             const float* w_outer,\n\
             const {act_ty}* x,\n\
             {out_ty}* out,\n\
             const {act_ty}* residual,\n\
             const float* bias,\n\
             uint8_t* out_scales,\n\
             int M,\n\
             int K\n\
         ) {{\n\
             (void)w_scales; (void)bias; (void)out_scales;\n\
             constexpr int kDefaultM = {m};\n\
             constexpr int kDefaultK = {k};\n\
             (void)kDefaultM; (void)kDefaultK;\n\
             std::vector<float> x_f32(static_cast<size_t>(K));\n\
             for (int c = 0; c < K; ++c) x_f32[c] = {act_load};\n\
             std::vector<float> w_row_f32(static_cast<size_t>(K));\n\
             const float inv_block_scale = 1.0f;\n\
             const uint8_t block_ue8m0 = 127u;\n\
             (void)inv_block_scale; (void)block_ue8m0;\n\
             for (int row = 0; row < M; ++row) {{",
        target_attr(arch)
    );

    match weight_enc {
        QuantEncoding::Nvfp4 => {
            let _ = writeln!(
                out,
                "        const uint8_t* wr = w + static_cast<size_t>(row) * static_cast<size_t>(K / 2);\n\
                 const uint8_t* sr = w_scales + static_cast<size_t>(row) * static_cast<size_t>(K / 16);\n\
                 for (int g = 0; g < K / 16; ++g) {{\n\
                     const float sc = w_scales ? e4m3_to_f32(sr[g]) : 1.0f;\n\
                     for (int bi = 0; bi < 8; ++bi) {{\n\
                         const uint8_t pk = wr[g * 8 + bi];\n\
                         w_row_f32[g * 16 + bi * 2] = kE2m1Lut[pk & 0xfu] * sc;\n\
                         w_row_f32[g * 16 + bi * 2 + 1] = kE2m1Lut[pk >> 4] * sc;\n\
                     }}\n\
                 }}"
            );
        }
        QuantEncoding::Int4G32 | QuantEncoding::Int4G64 => {
            let _ = writeln!(
                out,
                "        const uint8_t* wr = w + static_cast<size_t>(row) * static_cast<size_t>(K / 2);\n\
                 for (int i = 0; i < K / 2; ++i) {{\n\
                     w_row_f32[i * 2] = static_cast<float>(static_cast<int>(wr[i] & 0xfu) - 8);\n\
                     w_row_f32[i * 2 + 1] = static_cast<float>(static_cast<int>(wr[i] >> 4) - 8);\n\
                 }}"
            );
        }
        QuantEncoding::Mxfp8 | QuantEncoding::Fp8E4m3 => {
            let _ = writeln!(
                out,
                "        const uint8_t* wr = w + static_cast<size_t>(row) * static_cast<size_t>(K);\n\
                 for (int c = 0; c < K; ++c) w_row_f32[c] = e4m3_to_f32(wr[c]);"
            );
        }
        QuantEncoding::Bf16 | QuantEncoding::F16 => {
            let _ = writeln!(
                out,
                "        const uint16_t* wr = w + static_cast<size_t>(row) * static_cast<size_t>(K);\n\
                 for (int c = 0; c < K; ++c) w_row_f32[c] = bf16_to_f32(wr[c]);"
            );
        }
        QuantEncoding::F32 | QuantEncoding::I32 | QuantEncoding::U32 => {
            let _ = writeln!(
                out,
                "        const float* wr = w + static_cast<size_t>(row) * static_cast<size_t>(K);\n\
                 std::memcpy(w_row_f32.data(), wr, static_cast<size_t>(K) * sizeof(float));"
            );
        }
    }

    let _ = writeln!(
        out,
        "        float val = simd_dot_f32(w_row_f32.data(), x_f32.data(), K);\n\
         const float outer_scale = w_outer ? w_outer[row] : 1.0f;"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "outer_scale",
        residual_expr: res_load,
        bias_expr: "bias[row]",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "out_scales",
        out_idx: "row",
        default_out_enc: effective_out,
        indent: "        ",
    };
    out.push_str(&emit_cpu_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::TiledGemm fields directly for C++ SIMD codegen."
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
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let act_ty = act_enc.cpp_storage_type();
    let w_ty = weight_enc.cpp_storage_type();
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out.cpp_storage_type();
    let a_load = if matches!(act_enc, QuantEncoding::Bf16 | QuantEncoding::F16) {
        "bf16_to_f32(a[static_cast<size_t>(r) * K + kk])"
    } else {
        "static_cast<float>(a[static_cast<size_t>(r) * K + kk])"
    };
    let b_load = if matches!(weight_enc, QuantEncoding::Bf16 | QuantEncoding::F16) {
        "bf16_to_f32(b[static_cast<size_t>(c) * K + kk])"
    } else {
        "static_cast<float>(b[static_cast<size_t>(c) * K + kk])"
    };
    let res_load = if matches!(act_enc, QuantEncoding::Bf16 | QuantEncoding::F16) {
        "bf16_to_f32(residual[out_idx])"
    } else {
        "static_cast<float>(residual[out_idx])"
    };

    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n\
             const {act_ty}* a,\n\
             const {w_ty}* b,\n\
             {out_ty}* out,\n\
             const {act_ty}* residual,\n\
             int M,\n\
             int N,\n\
             int K\n\
         ) {{\n\
             (void)residual;\n\
             constexpr int kDefaultM = {m};\n\
             constexpr int kDefaultN = {n};\n\
             constexpr int kDefaultK = {k};\n\
             (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
             std::vector<float> row_a(static_cast<size_t>(K));\n\
             std::vector<float> row_b(static_cast<size_t>(K));\n\
             const float inv_block_scale = 1.0f;\n\
             const uint8_t block_ue8m0 = 127u;\n\
             (void)inv_block_scale; (void)block_ue8m0;\n\
             for (int r = 0; r < M; ++r) {{\n\
                 for (int kk = 0; kk < K; ++kk) row_a[kk] = {a_load};\n\
                 for (int c = 0; c < N; ++c) {{\n\
                     for (int kk = 0; kk < K; ++kk) row_b[kk] = {b_load};\n\
                     float val = simd_dot_f32(row_a.data(), row_b.data(), K);\n\
                     const size_t out_idx = static_cast<size_t>(r) * static_cast<size_t>(N) + static_cast<size_t>(c);",
        target_attr(arch)
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: res_load,
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: effective_out,
        indent: "            ",
    };
    out.push_str(&emit_cpu_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::RmsNorm fields directly for C++ SIMD codegen."
)]
fn emit_rms_norm(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    residual_add: bool,
    program: &KernelProgram,
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let effective_out = req.quantize_out.unwrap_or(QuantEncoding::Bf16);
    let out_ty = effective_out.cpp_storage_type();
    let weight_expr = if one_plus_weight {
        "1.0f + bf16_to_f32(weight[c])"
    } else {
        "bf16_to_f32(weight[c])"
    };

    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n\
             uint16_t* x,\n\
             const uint16_t* weight,\n\
             {out_ty}* out,\n\
             const uint16_t* residual,\n\
             uint8_t* out_scales,\n\
             int rows,\n\
             int hidden\n\
         ) {{\n\
             (void)residual; (void)out_scales;\n\
             constexpr int kDefaultHidden = {hidden};\n\
             constexpr float kEps = {eps:.8e}f;\n\
             (void)kDefaultHidden;\n\
             std::vector<float> buf(static_cast<size_t>(hidden));\n\
             for (int row = 0; row < rows; ++row) {{\n\
                 const size_t base = static_cast<size_t>(row) * static_cast<size_t>(hidden);\n\
                 for (int c = 0; c < hidden; ++c) {{\n\
                     float xv = bf16_to_f32(x[base + c]);",
        target_attr(arch)
    );
    if residual_add {
        let _ = writeln!(
            out,
            "            xv += bf16_to_f32(residual[base + c]);\n\
             x[base + c] = f32_to_bf16_bits(xv);"
        );
    }
    let _ = writeln!(
        out,
        "            buf[c] = xv;\n\
         }}\n\
         const float sum_sq = simd_dot_f32(buf.data(), buf.data(), hidden);\n\
         const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(hidden) + kEps);\n\
         for (int blk = 0; blk < hidden; blk += 32) {{\n\
             const int end = std::min(blk + 32, hidden);\n\
             float amax = 0.0f;\n\
             for (int c = blk; c < end; ++c) {{\n\
                 buf[c] = buf[c] * inv_rms * ({weight_expr});\n\
                 amax = std::max(amax, std::fabs(buf[c]));\n\
             }}\n\
             const uint8_t block_ue8m0 = amax_to_ue8m0(amax);\n\
             const float inv_block_scale = 1.0f / ue8m0_to_f32(block_ue8m0);\n\
             (void)block_ue8m0; (void)inv_block_scale;\n\
             for (int c = blk; c < end; ++c) {{\n\
                 const size_t out_idx = base + static_cast<size_t>(c);\n\
                 float val = buf[c];"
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
        indent: "                ",
    };
    out.push_str(&emit_cpu_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "            }}\n        }}\n    }}\n}}");
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::SwiGluFused fields directly for C++ SIMD codegen."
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
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let w_ty = weight_enc.cpp_storage_type();
    let act_ty = act_enc.cpp_storage_type();
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out.cpp_storage_type();

    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n\
             const {w_ty}* w_gate,\n\
             const uint8_t* gate_scales,\n\
             const float* gate_outer,\n\
             const {w_ty}* w_up,\n\
             const uint8_t* up_scales,\n\
             const float* up_outer,\n\
             const {act_ty}* x,\n\
             {out_ty}* out,\n\
             int intermediate,\n\
             int hidden\n\
         ) {{\n\
             constexpr int kDefaultHidden = {hidden};\n\
             constexpr int kDefaultInter = {intermediate};\n\
             (void)kDefaultHidden; (void)kDefaultInter;\n\
             std::vector<float> xf(static_cast<size_t>(hidden));\n\
             std::vector<float> wg_f(static_cast<size_t>(hidden));\n\
             std::vector<float> wu_f(static_cast<size_t>(hidden));\n\
             for (int c = 0; c < hidden; ++c) xf[c] = bf16_to_f32(static_cast<uint16_t>(x[c]));\n\
             const float inv_block_scale = 1.0f;\n\
             const uint8_t block_ue8m0 = 127u;\n\
             (void)inv_block_scale; (void)block_ue8m0;\n\
             for (int row = 0; row < intermediate; ++row) {{\n\
                 const uint8_t* wg = reinterpret_cast<const uint8_t*>(w_gate) + static_cast<size_t>(row) * static_cast<size_t>(hidden / 2);\n\
                 const uint8_t* wu = reinterpret_cast<const uint8_t*>(w_up) + static_cast<size_t>(row) * static_cast<size_t>(hidden / 2);\n\
                 for (int g = 0; g < hidden / 16; ++g) {{\n\
                     const float sg = gate_scales ? e4m3_to_f32(gate_scales[static_cast<size_t>(row) * static_cast<size_t>(hidden / 16) + g]) : 1.0f;\n\
                     const float su = up_scales ? e4m3_to_f32(up_scales[static_cast<size_t>(row) * static_cast<size_t>(hidden / 16) + g]) : 1.0f;\n\
                     for (int bi = 0; bi < 8; ++bi) {{\n\
                         const uint8_t pg = wg[g * 8 + bi];\n\
                         const uint8_t pu = wu[g * 8 + bi];\n\
                         wg_f[g * 16 + bi * 2] = kE2m1Lut[pg & 0xfu] * sg;\n\
                         wg_f[g * 16 + bi * 2 + 1] = kE2m1Lut[pg >> 4] * sg;\n\
                         wu_f[g * 16 + bi * 2] = kE2m1Lut[pu & 0xfu] * su;\n\
                         wu_f[g * 16 + bi * 2 + 1] = kE2m1Lut[pu >> 4] * su;\n\
                     }}\n\
                 }}\n\
                 float gate_val = simd_dot_f32(wg_f.data(), xf.data(), hidden) * (gate_outer ? gate_outer[row] : 1.0f);\n\
                 float val = simd_dot_f32(wu_f.data(), xf.data(), hidden);\n\
                 const float outer_scale = up_outer ? up_outer[row] : 1.0f;",
        target_attr(arch)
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
        indent: "        ",
    };
    out.push_str(&emit_cpu_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::MoeCombine fields directly for C++ SIMD codegen."
)]
fn emit_moe_combine(
    out: &mut String,
    sym: &str,
    hidden: usize,
    top_k: usize,
    weight_enc: QuantEncoding,
    program: &KernelProgram,
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let w_ty = weight_enc.cpp_storage_type();
    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n\
             const {w_ty}* w_down,\n\
             const uint8_t* w_scales,\n\
             const float* w_outer,\n\
             const uint16_t* expert_in,\n\
             const int32_t* expert_ids,\n\
             const float* expert_weights,\n\
             float* out,\n\
             int hidden,\n\
             int intermediate\n\
         ) {{\n\
             constexpr int kDefaultHidden = {hidden};\n\
             constexpr int kTopK = {top_k};\n\
             (void)kDefaultHidden;\n\
             std::vector<float> xf(static_cast<size_t>(intermediate));\n\
             std::vector<float> wf(static_cast<size_t>(intermediate));\n\
             const float inv_block_scale = 1.0f;\n\
             const uint8_t block_ue8m0 = 127u;\n\
             (void)inv_block_scale; (void)block_ue8m0;\n\
             for (int slot = 0; slot < kTopK; ++slot) {{\n\
                 const int expert_id = expert_ids[slot];\n\
                 const float expert_weight = expert_weights[slot];\n\
                 for (int c = 0; c < intermediate; ++c) xf[c] = bf16_to_f32(expert_in[static_cast<size_t>(slot) * intermediate + c]);\n\
                 for (int row = 0; row < hidden; ++row) {{\n\
                     const size_t grow = static_cast<size_t>(expert_id) * static_cast<size_t>(hidden) + static_cast<size_t>(row);\n\
                     const uint8_t* wr = reinterpret_cast<const uint8_t*>(w_down) + grow * static_cast<size_t>(intermediate / 2);\n\
                     for (int g = 0; g < intermediate / 16; ++g) {{\n\
                         const float sc = w_scales ? e4m3_to_f32(w_scales[grow * static_cast<size_t>(intermediate / 16) + g]) : 1.0f;\n\
                         for (int bi = 0; bi < 8; ++bi) {{\n\
                             const uint8_t pk = wr[g * 8 + bi];\n\
                             wf[g * 16 + bi * 2] = kE2m1Lut[pk & 0xfu] * sc;\n\
                             wf[g * 16 + bi * 2 + 1] = kE2m1Lut[pk >> 4] * sc;\n\
                         }}\n\
                     }}\n\
                     float val = simd_dot_f32(wf.data(), xf.data(), intermediate);\n\
                     const float outer_scale = w_outer ? w_outer[grow] : 1.0f;",
        target_attr(arch)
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
    out.push_str(&emit_cpu_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::AttentionDecode fields directly for C++ SIMD codegen."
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
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let kv_ty = kv_enc.cpp_storage_type();
    let kv_load = if matches!(kv_enc, QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8) {
        "e4m3_to_f32"
    } else {
        "static_cast<float>"
    };

    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n\
             const uint16_t* q,\n\
             const {kv_ty}* k_cache,\n\
             const {kv_ty}* v_cache,\n\
             const float* kv_scales,\n\
             float* out_partial,\n\
             float* lse_partial,\n\
             int seq_len,\n\
             float inv_sqrt_d\n\
         ) {{\n\
             constexpr int kHeadDim = {head_dim};\n\
             constexpr int kNumQHeads = {num_q_heads};\n\
             constexpr int kNumKvHeads = {num_kv_heads};\n\
             constexpr int kSplitKv = {split_kv};\n\
             std::vector<float> qf(kHeadDim);\n\
             std::vector<float> kf(kHeadDim);\n\
             std::vector<float> acc_o(kHeadDim);\n\
             const float inv_block_scale = 1.0f;\n\
             const uint8_t block_ue8m0 = 127u;\n\
             (void)inv_block_scale; (void)block_ue8m0;\n\
             for (int qh = 0; qh < kNumQHeads; ++qh) {{\n\
                 const int kvh = qh / (kNumQHeads / kNumKvHeads);\n\
                 for (int d = 0; d < kHeadDim; ++d) qf[d] = bf16_to_f32(q[qh * kHeadDim + d]);\n\
                 for (int sp = 0; sp < kSplitKv; ++sp) {{\n\
                     const int t0 = (seq_len * sp) / kSplitKv;\n\
                     const int t1 = (seq_len * (sp + 1)) / kSplitKv;\n\
                     float m_i = -1.0e30f;\n\
                     float l_i = 0.0f;\n\
                     std::fill(acc_o.begin(), acc_o.end(), 0.0f);\n\
                     for (int t = t0; t < t1; ++t) {{\n\
                         const size_t base = (static_cast<size_t>(t) * kNumKvHeads + kvh) * kHeadDim;\n\
                         const float sc = kv_scales ? kv_scales[t * kNumKvHeads + kvh] : 1.0f;\n\
                         for (int d = 0; d < kHeadDim; ++d) kf[d] = {kv_load}(k_cache[base + d]) * sc;\n\
                         const float qk = simd_dot_f32(qf.data(), kf.data(), kHeadDim) * inv_sqrt_d;\n\
                         const float m_new = std::max(m_i, qk);\n\
                         const float alpha = std::exp(m_i - m_new);\n\
                         const float pv = std::exp(qk - m_new);\n\
                         l_i = l_i * alpha + pv;\n\
                         for (int d = 0; d < kHeadDim; ++d) {{\n\
                             acc_o[d] = acc_o[d] * alpha + pv * ({kv_load}(v_cache[base + d]) * sc);\n\
                         }}\n\
                         m_i = m_new;\n\
                     }}\n\
                     for (int d = 0; d < kHeadDim; ++d) {{\n\
                         const size_t out_idx = static_cast<size_t>((sp * kNumQHeads + qh) * kHeadDim + d);\n\
                         float val = (l_i > 0.0f) ? (acc_o[d] / l_i) : 0.0f;",
        target_attr(arch)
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
        indent: "                ",
    };
    out.push_str(&emit_cpu_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(
        out,
        "            }}\n\
             lse_partial[sp * kNumQHeads + qh] = m_i + std::log(std::max(l_i, 1.0e-30f));\n\
         }}\n\
     }}\n\
 }}"
    );
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::RecurrentGdnStep fields directly for C++ SIMD codegen."
)]
fn emit_recurrent_gdn(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_heads: usize,
    state_enc: QuantEncoding,
    program: &KernelProgram,
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let st_ty = state_enc.cpp_storage_type();
    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n\
             const uint16_t* q,\n\
             const uint16_t* k,\n\
             const uint16_t* v,\n\
             const float* alpha_gate,\n\
             const float* beta_gate,\n\
             {st_ty}* state,\n\
             float* out\n\
         ) {{\n\
             constexpr int kHeadDim = {head_dim};\n\
             constexpr int kNumHeads = {num_heads};\n\
             std::vector<float> kf(kHeadDim), qf(kHeadDim), sf(kHeadDim);\n\
             const float inv_block_scale = 1.0f;\n\
             const uint8_t block_ue8m0 = 127u;\n\
             (void)inv_block_scale; (void)block_ue8m0;\n\
             for (int h = 0; h < kNumHeads; ++h) {{\n\
                 for (int d = 0; d < kHeadDim; ++d) {{\n\
                     kf[d] = bf16_to_f32(k[h * kHeadDim + d]);\n\
                     qf[d] = bf16_to_f32(q[h * kHeadDim + d]);\n\
                 }}\n\
                 const float alpha = alpha_gate[h];\n\
                 const float beta = beta_gate[h];\n\
                 for (int row = 0; row < kHeadDim; ++row) {{\n\
                     const size_t s_base = static_cast<size_t>((h * kHeadDim + row) * kHeadDim);\n\
                     for (int col = 0; col < kHeadDim; ++col) sf[col] = static_cast<float>(state[s_base + col]);\n\
                     const float pred = simd_dot_f32(sf.data(), kf.data(), kHeadDim);\n\
                     const float delta = beta * (bf16_to_f32(v[h * kHeadDim + row]) - pred);\n\
                     for (int col = 0; col < kHeadDim; ++col) {{\n\
                         sf[col] = alpha * sf[col] + delta * kf[col];\n\
                         state[s_base + col] = static_cast<{st_ty}>(sf[col]);\n\
                     }}\n\
                     float val = simd_dot_f32(sf.data(), qf.data(), kHeadDim);\n\
                     const size_t out_idx = static_cast<size_t>(h * kHeadDim + row);",
        target_attr(arch)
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
        indent: "            ",
    };
    out.push_str(&emit_cpu_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [1, 1, 1]
}

fn emit_custom_cpu(
    out: &mut String,
    sym: &str,
    custom: &CustomKernelOp,
    program: &KernelProgram,
    arch: TargetArch,
    req: EpilogueRequirements,
) -> anyhow::Result<[u32; 3]> {
    let Some(InlineTarget::CpuSimd {
        target_attr: attr_override,
        includes,
        helper_code,
        body_code,
    }) = custom.resolve_target(arch)
    else {
        anyhow::bail!(
            "CustomKernelOp {} missing CpuSimd target for {arch}",
            custom.op_name
        );
    };

    for inc in includes {
        let trimmed = inc.trim();
        if trimmed.starts_with('<') || trimmed.starts_with('"') {
            let _ = writeln!(out, "#include {trimmed}");
        } else {
            let _ = writeln!(out, "#include \"{trimmed}\"");
        }
    }

    if !custom.doc.is_empty() {
        let _ = writeln!(out, "\n// CustomKernelOp: {}", custom.op_name);
        for line in custom.doc.lines() {
            let _ = writeln!(out, "// {line}");
        }
    }

    if !helper_code.trim().is_empty() {
        let _ = writeln!(out, "\n{helper_code}");
    }

    let attr_str = match attr_override {
        Some(spec) if !spec.trim().is_empty() => {
            if spec.trim().starts_with("__attribute__") {
                format!("{spec} ")
            } else {
                format!("__attribute__((target(\"{spec}\"))) ")
            }
        }
        _ => target_attr(arch).to_owned(),
    };

    let mut params: Vec<String> = custom
        .args
        .iter()
        .map(|arg| {
            let cv = if arg.read_only { "const " } else { "" };
            let ty = arg.encoding.cpp_storage_type();
            format!("{cv}{ty}* {}", arg.name)
        })
        .collect();
    for (ty, name) in &custom.scalar_params {
        params.push(format!("{ty} {name}"));
    }

    let _ = writeln!(
        out,
        "\nextern \"C\" {attr_str}void {sym}(\n    {}\n) {{",
        params.join(",\n    ")
    );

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
        let epilogue_code = emit_cpu_epilogue(&program.epilogue, &epilogue_ctx);
        let spliced = body_code.replace("// @EPILOGUE", epilogue_code.trim_end());
        let _ = writeln!(out, "{spliced}");
    } else {
        let _ = writeln!(out, "{body_code}");
    }
    let _ = writeln!(out, "}}");
    Ok([1, 1, 1])
}
