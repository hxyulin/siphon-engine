//! CUDA C++ lowerer targeting NVIDIA Ada (`sm_89`) and Blackwell (`sm_120a`).
//!
//! Emits standalone, NVRTC/nvcc-compilable CUDA C++ matching Siphon's real hardware idioms:
//! - Ada `e2m1x2_to_f16x2_sm89` (`prmt.b32`) + `__hfma2` and Blackwell `cvt.rn.f16x2.e2m1x2`
//! - `createpolicy.fractional.L2::evict_first.b64` + `ld.global.L1::no_allocate.L2::cache_hint.v4.u32`
//!   (never `.nc` when PDL is active)
//! - Multi-stage `cp.async.cg.shared.global` SMEM pipelines and `mma.sync.aligned.m16n8k16` loops
//! - Branch-guarded `pdl_wait()` after read-only weight preloads, `pdl_trigger()` placement, and
//!   strict omission of `__restrict__` on all `ActivationIn`/`Scratch`/`State`/`Metadata` pointers
//!   whenever PDL is enabled.

use std::fmt::Write as _;

use crate::dsl::{
    EmittedKernelSource,
    epilogue::{EpilogueContext, EpilogueRequirements, emit_cuda_epilogue},
    ext::{CustomKernelOp, InlineTarget},
    schedule::{LoadPolicy, MmaInst, PdlTrigger, ReduceScope, TargetArch, TileSchedule},
    spec::{ArgRole, KernelBody, KernelProgram, QuantEncoding},
};

/// Lowers `program` into CUDA C++ for `arch` (`CudaSm89` or `CudaSm120a`).
#[expect(
    clippy::too_many_lines,
    reason = "Dispatches all 7 KernelBody variants into CUDA codegen."
)]
pub fn emit_cuda(program: &KernelProgram, arch: TargetArch) -> anyhow::Result<EmittedKernelSource> {
    let sched = &program.schedule;
    let is_sm89 = arch == TargetArch::CudaSm89;
    let pdl_enabled = sched.pdl.enabled && !is_sm89;
    let req = EpilogueRequirements::analyze(&program.epilogue);
    let smem_bytes = sched.estimate_smem_bytes(&program.body);
    let entry_symbol = match &program.body {
        KernelBody::Custom(custom) if !custom.op_name.trim().is_empty() => {
            sanitize_ident(&custom.op_name)
        }
        _ => sanitize_ident(&program.name),
    };

    let mut src = String::with_capacity(8192);
    emit_header(&mut src, program, arch, pdl_enabled);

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
            is_sm89,
            pdl_enabled,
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
            is_sm89,
            pdl_enabled,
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
            pdl_enabled,
            req,
        ),
        KernelBody::SwiGluFused {
            hidden,
            intermediate,
            weight_enc,
            act_enc,
            out_enc,
            grouped_experts,
        } => emit_swiglu_fused(
            &mut src,
            &entry_symbol,
            *hidden,
            *intermediate,
            *weight_enc,
            *act_enc,
            *out_enc,
            *grouped_experts,
            program,
            is_sm89,
            pdl_enabled,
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
            is_sm89,
            pdl_enabled,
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
            is_sm89,
            pdl_enabled,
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
            is_sm89,
            pdl_enabled,
            req,
        ),
        KernelBody::Custom(custom) => emit_custom_cuda(
            &mut src,
            &entry_symbol,
            custom,
            program,
            arch,
            is_sm89,
            pdl_enabled,
            req,
        )?,
    };

    emit_standalone_harness(&mut src, &entry_symbol);

    let mut compile_flags = vec![
        format!(
            "--gpu-architecture={}",
            if is_sm89 { "sm_89" } else { "sm_120a" }
        ),
        "--std=c++20".to_owned(),
        format!("-DSIPHON_SM89={}", u8::from(is_sm89)),
        "-Xptxas=-v".to_owned(),
    ];
    if let Some(max_reg) = sched.occupancy.max_registers {
        compile_flags.push(format!("--maxrregcount={max_reg}"));
    }

    Ok(EmittedKernelSource {
        program_name: program.name.clone(),
        arch,
        file_ext: arch.file_ext().to_owned(),
        entry_symbol,
        source: src,
        compile_flags,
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
        "siphon_kernel".to_owned()
    } else {
        out
    }
}

/// Formats a CUDA pointer parameter with strict PDL `__restrict__` hygiene.
fn ptr_param(ty: &str, name: &str, role: ArgRole, read_only: bool, pdl_enabled: bool) -> String {
    let cv = if read_only { "const " } else { "" };
    let restrict = if role.allows_cuda_restrict(pdl_enabled) {
        " __restrict__"
    } else {
        ""
    };
    format!("{cv}{ty}*{restrict} {name}")
}

fn cluster_attr(sched: &TileSchedule, is_sm89: bool) -> String {
    if is_sm89 {
        String::new()
    } else if let ReduceScope::Cluster { size } = sched.reduce_scope {
        if size > 8 {
            format!("SIPHON_CLUSTER16_DIMS({size}) ")
        } else {
            format!("SIPHON_CLUSTER_DIMS({size}) ")
        }
    } else {
        String::new()
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits self-contained CUDA PTX helper prologue matching Siphon headers."
)]
fn emit_header(out: &mut String, program: &KernelProgram, arch: TargetArch, pdl_enabled: bool) {
    let is_sm89 = arch == TargetArch::CudaSm89;
    let _ = writeln!(
        out,
        "// Auto-generated by Siphon Tile-Schedule Kernel DSL\n\
         // Program: {} ({})\n\
         // Target:  {} | PDL: {} | LoadPolicy: {:?} | MMA: {:?}\n\
         // Description: {}\n\
         \n\
         #if !defined(SIPHON_SM89)\n\
         #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900\n\
         #define SIPHON_SM89 1\n\
         #else\n\
         #define SIPHON_SM89 {}\n\
         #endif\n\
         #endif\n\
         \n\
         #if SIPHON_SM89\n\
         #undef SIPHON_CLUSTER16\n\
         #define SIPHON_CLUSTER16 0\n\
         #elif !defined(SIPHON_CLUSTER16)\n\
         #define SIPHON_CLUSTER16 1\n\
         #endif\n\
         \n\
         #if SIPHON_SM89\n\
         #define SIPHON_CLUSTER_DIMS(x)\n\
         #else\n\
         #define SIPHON_CLUSTER_DIMS(x) __cluster_dims__(x, 1, 1)\n\
         #endif\n\
         \n\
         #if SIPHON_CLUSTER16\n\
         #define SIPHON_CLUSTER16_DIMS(x) __cluster_dims__(x, 1, 1)\n\
         #else\n\
         #define SIPHON_CLUSTER16_DIMS(x)\n\
         #endif\n\
         \n\
         #include <cuda_bf16.h>\n\
         #include <cuda_fp16.h>\n\
         #include <cuda_fp8.h>\n\
         #if !defined(__CUDACC_RTC__)\n\
         #include <cmath>\n\
         #include <cstdint>\n\
         #else\n\
         #if !defined(UINT8_MAX)\n\
         typedef signed char int8_t;\n\
         typedef unsigned char uint8_t;\n\
         typedef short int16_t;\n\
         typedef unsigned short uint16_t;\n\
         typedef int int32_t;\n\
         typedef unsigned int uint32_t;\n\
         typedef long long int64_t;\n\
         typedef unsigned long long uint64_t;\n\
         #endif\n\
         #endif\n\
         \n\
         namespace siphon_dsl {{\n\
         \n\
         __device__ __forceinline__ uint32_t smem_addr(const void* p) {{\n\
             return static_cast<uint32_t>(__cvta_generic_to_shared(p));\n\
         }}\n\
         \n\
         __device__ __forceinline__ void pdl_wait() {{\n\
         #if !SIPHON_SM89\n\
             asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void pdl_trigger() {{\n\
         #if !SIPHON_SM89\n\
             asm volatile(\"griddepcontrol.launch_dependents;\" ::: \"memory\");\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t cluster_cta_rank() {{\n\
         #if !SIPHON_SM89\n\
             uint32_t r;\n\
             asm volatile(\"mov.u32 %0, %%cluster_ctarank;\" : \"=r\"(r));\n\
             return r;\n\
         #else\n\
             return 0u;\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ float ld_cluster_f32(uint32_t addr, uint32_t rank) {{\n\
         #if !SIPHON_SM89\n\
             uint32_t remote;\n\
             float v;\n\
             asm volatile(\"mapa.shared::cluster.u32 %0, %1, %2;\" : \"=r\"(remote) : \"r\"(addr), \"r\"(rank));\n\
             asm volatile(\"ld.shared::cluster.f32 %0, [%1];\" : \"=f\"(v) : \"r\"(remote) : \"memory\");\n\
             return v;\n\
         #else\n\
             (void)addr;\n\
             (void)rank;\n\
             return 0.0f;\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cluster_barrier_arrive() {{\n\
         #if !SIPHON_SM89\n\
             asm volatile(\"barrier.cluster.arrive.release.aligned;\" ::: \"memory\");\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cluster_barrier_wait() {{\n\
         #if !SIPHON_SM89\n\
             asm volatile(\"barrier.cluster.wait.acquire.aligned;\" ::: \"memory\");\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint64_t evict_first_policy() {{\n\
             uint64_t policy;\n\
             asm volatile(\"createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\" : \"=l\"(policy));\n\
             return policy;\n\
         }}\n\
         \n\
         // Coherent L1-bypass + L2 evict-first vector load (never .nc when PDL is active).\n\
         __device__ __forceinline__ uint4 load_weight_evict(const uint4* p, uint64_t policy) {{\n\
             uint4 v;\n\
             asm volatile(\"ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {{%0, %1, %2, %3}}, [%4], %5;\"\n\
                          : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w)\n\
                          : \"l\"(p), \"l\"(policy));\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint4 load_weight_evict_256b(const void* p, uint64_t policy) {{\n\
             uint4 v;\n\
             asm volatile(\n\
                 \"ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {{%0, %1, %2, %3}}, [%4], %5;\"\n\
                 : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w)\n\
                 : \"l\"(p), \"l\"(policy));\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint2 load_weight_u2(const void* p) {{\n\
             uint2 v;\n\
             asm volatile(\"ld.global.L1::no_allocate.v2.u32 {{%0, %1}}, [%2];\"\n\
                          : \"=r\"(v.x), \"=r\"(v.y)\n\
                          : \"l\"(p));\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint2 load_weight_u2_evict(const void* p, uint64_t policy) {{\n\
             uint2 v;\n\
             asm volatile(\n\
                 \"ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {{%0, %1}}, [%2], %3;\"\n\
                 : \"=r\"(v.x), \"=r\"(v.y)\n\
                 : \"l\"(p), \"l\"(policy));\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint4 load_weight_stream(const uint4* p) {{\n\
             uint4 v;\n\
             asm volatile(\"ld.global.L1::no_allocate.v4.u32 {{%0, %1, %2, %3}}, [%4];\"\n\
                          : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w)\n\
                          : \"l\"(p));\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint4 load_weight_ca(const uint4* p) {{\n\
             uint4 v;\n\
             asm volatile(\"ld.global.ca.v4.u32 {{%0, %1, %2, %3}}, [%4];\"\n\
                          : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w)\n\
                          : \"l\"(p));\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {{\n\
             asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\" ::\"r\"(smem_addr(dst)), \"l\"(src)\n\
                          : \"memory\");\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cp_async_commit() {{\n\
             asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n\
         }}\n\
         \n\
         template <int kPending>\n\
         __device__ __forceinline__ void cp_async_wait() {{\n\
             asm volatile(\"cp.async.wait_group %0;\" ::\"n\"(kPending) : \"memory\");\n\
         }}\n\
         \n\
         // Ada sm_89 exact 1-instruction E2M1x2 -> F16x2 byte permute decoder (matches arch.cuh).\n\
         __device__ __forceinline__ uint32_t e2m1x2_to_f16x2_sm89(uint32_t byte) {{\n\
             const uint32_t select = ((byte & 0x7u) << 4) | ((byte & 0x70u) << 8);\n\
             uint32_t h;\n\
             asm(\"prmt.b32 %0, %1, %2, %3;\" : \"=r\"(h) : \"r\"(0x3e3c3800u), \"r\"(0x46444240u), \"r\"(select));\n\
             return h | ((byte & 0x8u) << 12) | ((byte & 0x80u) << 24);\n\
         }}\n\
         \n\
         __device__ __forceinline__ __half2 e2m1x2_to_half2(uint32_t byte) {{\n\
         #if SIPHON_SM89\n\
             const uint32_t bits = e2m1x2_to_f16x2_sm89(byte);\n\
         #else\n\
             uint32_t bits;\n\
             asm(\"{{ .reg .b8 b0, b1, b2, b3; mov.b32 {{b0, b1, b2, b3}}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }}\" : \"=r\"(bits) : \"r\"(byte));\n\
         #endif\n\
             __half2_raw raw;\n\
             raw.x = static_cast<uint16_t>(bits & 0xffffu);\n\
             raw.y = static_cast<uint16_t>(bits >> 16);\n\
             return __half2(raw);\n\
         }}\n\
         \n\
         __device__ __forceinline__ float2 e2m1x2_to_float2(uint32_t byte) {{\n\
             return __half22float2(e2m1x2_to_half2(byte));\n\
         }}\n\
         \n\
         __device__ __forceinline__ float bf16_lo(uint32_t pair) {{ return __uint_as_float(pair << 16); }}\n\
         __device__ __forceinline__ float bf16_hi(uint32_t pair) {{ return __uint_as_float(pair & 0xffff0000u); }}\n\
         __device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {{ return __bfloat162float(x); }}\n\
         __device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {{ return __float2bfloat16_rn(x); }}\n\
         __device__ __forceinline__ float sigmoidf_fast(float x) {{ return 1.0f / (1.0f + expf(-x)); }}\n\
         __device__ __forceinline__ float siluf(float x) {{ return x * sigmoidf_fast(x); }}\n\
         \n\
         // Exact 4-way ILP 16-element E2M1 x BF16 dot product matching qwen4.cu bit-for-bit.\n\
         __device__ __forceinline__ float dot16_e2m1_bf16(\n\
             const uint32_t* x_bf16x2, const uint32_t w0, const uint32_t w1) {{\n\
             const uint4 x0 = reinterpret_cast<const uint4*>(x_bf16x2)[0];\n\
             const uint4 x1 = reinterpret_cast<const uint4*>(x_bf16x2)[1];\n\
             const float2 w00 = e2m1x2_to_float2(w0 & 0xffu);\n\
             const float2 w01 = e2m1x2_to_float2((w0 >> 8) & 0xffu);\n\
             const float2 w02 = e2m1x2_to_float2((w0 >> 16) & 0xffu);\n\
             const float2 w03 = e2m1x2_to_float2(w0 >> 24);\n\
             const float2 w10 = e2m1x2_to_float2(w1 & 0xffu);\n\
             const float2 w11 = e2m1x2_to_float2((w1 >> 8) & 0xffu);\n\
             const float2 w12 = e2m1x2_to_float2((w1 >> 16) & 0xffu);\n\
             const float2 w13 = e2m1x2_to_float2(w1 >> 24);\n\
             float a0 = fmaf(bf16_lo(x0.x), w00.x, 0.0f);\n\
             float a1 = fmaf(bf16_hi(x0.x), w00.y, 0.0f);\n\
             float a2 = fmaf(bf16_lo(x0.y), w01.x, 0.0f);\n\
             float a3 = fmaf(bf16_hi(x0.y), w01.y, 0.0f);\n\
             a0 = fmaf(bf16_lo(x0.z), w02.x, a0);\n\
             a1 = fmaf(bf16_hi(x0.z), w02.y, a1);\n\
             a2 = fmaf(bf16_lo(x0.w), w03.x, a2);\n\
             a3 = fmaf(bf16_hi(x0.w), w03.y, a3);\n\
             a0 = fmaf(bf16_lo(x1.x), w10.x, a0);\n\
             a1 = fmaf(bf16_hi(x1.x), w10.y, a1);\n\
             a2 = fmaf(bf16_lo(x1.y), w11.x, a2);\n\
             a3 = fmaf(bf16_hi(x1.y), w11.y, a3);\n\
             a0 = fmaf(bf16_lo(x1.z), w12.x, a0);\n\
             a1 = fmaf(bf16_hi(x1.z), w12.y, a1);\n\
             a2 = fmaf(bf16_lo(x1.w), w13.x, a2);\n\
             a3 = fmaf(bf16_hi(x1.w), w13.y, a3);\n\
             return (a0 + a1) + (a2 + a3);\n\
         }}\n\
         \n\
         __device__ __forceinline__ float e4m3_to_f32(uint8_t bits) {{\n\
             const __half_raw h = __nv_cvt_fp8_to_halfraw(bits, __NV_E4M3);\n\
             return __half2float(__half(h));\n\
         }}\n\
         \n\
         __device__ __forceinline__ float ue8m0_to_f32(uint8_t bits) {{\n\
             return __uint_as_float(bits == 0u ? 0x00400000u : (static_cast<uint32_t>(bits) << 23));\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint8_t amax_to_ue8m0(float amax) {{\n\
             float scaled = fmaxf(amax / 448.0f, 1.17549435e-38f);\n\
             uint32_t bits = __float_as_uint(scaled);\n\
             uint32_t exp_u = (bits >> 23) & 0xffu;\n\
             if ((bits & 0x7fffffu) != 0u && exp_u < 254u) {{\n\
                 exp_u += 1u;\n\
             }}\n\
             return static_cast<uint8_t>(exp_u);\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint8_t f32_to_fp8_e4m3_bits(float v) {{\n\
             return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint8_t f32_to_e2m1_nibble(float v) {{\n\
             uint8_t sign = v < 0.0f ? 8u : 0u;\n\
             float a = fminf(fabsf(v), 6.0f);\n\
             uint8_t code = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :\n\
                            (a < 1.75f) ? 3u : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u :\n\
                            (a < 5.00f) ? 6u : 7u;\n\
             return static_cast<uint8_t>(sign | code);\n\
         }}\n\
         \n\
         __device__ __forceinline__ void mma_bf16_m16n8k16(\n\
             float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {{\n\
             asm volatile(\n\
                 \"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%0, %1, %2, %3}}, \"\n\
                 \"{{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\"\n\
                 : \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3])\n\
                 : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n\
         }}\n\
         \n\
         __device__ __forceinline__ void mma_f16_m16n8k16(\n\
             float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {{\n\
             asm volatile(\n\
                 \"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%0, %1, %2, %3}}, \"\n\
                 \"{{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\"\n\
                 : \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3])\n\
                 : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n\
         }}\n\
         \n\
         // Blackwell sm_120a block-scaled NVFP4 MMA (M=16, N=8, K=64, 4x UE4M3 scales) with Ada sm_89 fallback.\n\
         __device__ __forceinline__ void mma_mxf4nvf4_m16n8k64(\n\
             float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,\n\
             uint32_t scale_a, uint32_t scale_b) {{\n\
         #if !SIPHON_SM89\n\
             asm volatile(\n\
                 \"mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.\"\n\
                 \"e2m1.f32.ue4m3 {{%0,%1,%2,%3}}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{%0,%1,%2,%3}}, {{%10}}, {{%11,%12}}, \"\n\
                 \"{{%13}}, {{%14,%15}};\"\n\
                 : \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3])\n\
                 : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"r\"(b0), \"r\"(b1),\n\
                   \"r\"(scale_a), \"h\"(static_cast<uint16_t>(0)), \"h\"(static_cast<uint16_t>(0)),\n\
                   \"r\"(scale_b), \"h\"(static_cast<uint16_t>(0)), \"h\"(static_cast<uint16_t>(0)));\n\
         #else\n\
             const float sa = e4m3_to_f32(static_cast<uint8_t>(scale_a & 0xffu));\n\
             const float sb = e4m3_to_f32(static_cast<uint8_t>(scale_b & 0xffu));\n\
             const float sc = sa * sb;\n\
             const uint32_t bw[2] = {{b0, b1}};\n\
             #pragma unroll\n\
             for (int ri = 0; ri < 2; ++ri) {{\n\
                 const uint32_t aw0 = a[ri * 2];\n\
                 const uint32_t aw1 = a[ri * 2 + 1];\n\
                 #pragma unroll\n\
                 for (int ci = 0; ci < 2; ++ci) {{\n\
                     __half2 acc_h = __float2half2_rn(0.0f);\n\
                     const uint32_t bword = bw[ci];\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < 4; ++bi) {{\n\
                         const __half2 ah0 = e2m1x2_to_half2((aw0 >> (bi * 8)) & 0xffu);\n\
                         const __half2 ah1 = e2m1x2_to_half2((aw1 >> (bi * 8)) & 0xffu);\n\
                         const __half2 bh = e2m1x2_to_half2((bword >> (bi * 8)) & 0xffu);\n\
                         acc_h = __hfma2(ah0, bh, acc_h);\n\
                         acc_h = __hfma2(ah1, bh, acc_h);\n\
                     }}\n\
                     c[ri * 2 + ci] = fmaf(sc, __low2float(acc_h) + __high2float(acc_h), c[ri * 2 + ci]);\n\
                 }}\n\
             }}\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ float warp_reduce_sum(float v) {{\n\
         #pragma unroll\n\
             for (int offset = 16; offset >= 1; offset >>= 1) {{\n\
                 v += __shfl_xor_sync(0xffffffffu, v, offset);\n\
             }}\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ float load_act_f32(const __nv_bfloat16* p, int i) {{ return __bfloat162float(p[i]); }}\n\
         __device__ __forceinline__ float load_act_f32(const __half* p, int i) {{ return __half2float(p[i]); }}\n\
         __device__ __forceinline__ float load_act_f32(const float* p, int i) {{ return p[i]; }}\n\
         __device__ __forceinline__ float load_act_f32(const uint8_t* p, int i) {{ return e4m3_to_f32(p[i]); }}\n\
         \n\
         }}  // namespace siphon_dsl\n",
        program.name,
        program.body.kind_name(),
        arch,
        pdl_enabled,
        program.schedule.load_policy,
        program.schedule.mma,
        program.description,
        u8::from(is_sm89),
    );
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::QuantGemv fields directly for clear CUDA codegen."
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
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let warps = sched.block_threads / 32;
    let rows_per_block = warps * sched.rows_per_warp;
    let cluster_size = match sched.reduce_scope {
        ReduceScope::Cluster { size } if !is_sm89 => Some(size),
        _ => None,
    };
    let grid_x = (m as u32).div_ceil(rows_per_block) * u32::from(cluster_size.unwrap_or(1));
    let grid_y = grouped_experts.unwrap_or(1) as u32;
    let grid_z = sched.split_k;

    let w_ty = weight_enc.cuda_storage_type();
    let act_ty = act_enc.cuda_storage_type();
    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add || req.weighted_scatter_add {
        "float"
    } else {
        effective_out_enc.cuda_storage_type()
    };

    let mut params = vec![
        ptr_param(w_ty, "w", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "w_scales",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "w_outer",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(act_ty, "x", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if req.needs_residual {
        params.push(ptr_param(
            act_ty,
            "residual",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
    }
    if req.needs_bias {
        params.push(ptr_param(
            "float",
            "bias",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    if req.quantize_out == Some(QuantEncoding::Mxfp8) {
        params.push(ptr_param(
            "uint8_t",
            "out_scales",
            ArgRole::Output,
            false,
            pdl_enabled,
        ));
    }
    if grouped_experts.is_some() {
        params.push(ptr_param(
            "int32_t",
            "expert_ids",
            ArgRole::Metadata,
            true,
            pdl_enabled,
        ));
    }
    if req.weighted_scatter_add {
        params.push(ptr_param(
            "float",
            "expert_weights",
            ArgRole::Metadata,
            true,
            pdl_enabled,
        ));
    }
    params.push("int M".to_owned());
    params.push("int K".to_owned());
    params.push("int pdl_active".to_owned());

    let preload = sched.preload_stages.max(1);
    let load_call = match sched.load_policy {
        LoadPolicy::EvictFirstL2 => "siphon_dsl::load_weight_evict(w_vec + idx, l2_policy)",
        LoadPolicy::StreamingCs => "siphon_dsl::load_weight_stream(w_vec + idx)",
        LoadPolicy::CachedCa | LoadPolicy::CpAsync | LoadPolicy::TmaBulk => {
            "siphon_dsl::load_weight_ca(w_vec + idx)"
        }
    };

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}__launch_bounds__({}, {})\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        sched.block_threads,
        sched.occupancy.min_blocks_per_sm,
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kBlockThreads = {};\n\
         constexpr int kWarps = kBlockThreads / 32;\n\
         constexpr int kRowsPerWarp = {};\n\
         constexpr int kPreloadStages = {preload};\n\
         constexpr int kDefaultM = {m};\n\
         constexpr int kDefaultK = {k};\n\
         (void)kWarps;\n\
         (void)kDefaultM;\n\
         (void)kDefaultK;\n\
         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
         const int warp = static_cast<int>(threadIdx.x) >> 5;",
        sched.block_threads, sched.rows_per_warp
    );

    let cluster_guard = cluster_size.map(|sz| {
        if sz > 8 {
            "!SIPHON_SM89 && SIPHON_CLUSTER16"
        } else {
            "!SIPHON_SM89"
        }
    });

    if let (Some(csize), Some(cguard)) = (cluster_size, cluster_guard) {
        let _ = writeln!(
            out,
            "#if {cguard}\n\
             constexpr int kClusterSize = {csize};\n\
             const int cluster_rank = static_cast<int>(siphon_dsl::cluster_cta_rank());\n\
             const int cluster_id = static_cast<int>(blockIdx.x) / kClusterSize;\n\
             const int row_base = (cluster_id * kWarps + warp) * kRowsPerWarp;\n\
             const int k_split_id = cluster_rank;\n\
             const int k_splits = kClusterSize;\n\
             __shared__ float cluster_partials[kWarps * kRowsPerWarp];\n\
             #else\n\
             const int row_base = (static_cast<int>(blockIdx.x) * kWarps + warp) * kRowsPerWarp;\n\
             const int k_split_id = static_cast<int>(blockIdx.z);\n\
             const int k_splits = static_cast<int>(gridDim.z);\n\
             #endif"
        );
    } else {
        let _ = writeln!(
            out,
            "    const int row_base = (static_cast<int>(blockIdx.x) * kWarps + warp) * kRowsPerWarp;\n\
             const int k_split_id = static_cast<int>(blockIdx.z);\n\
             const int k_splits = static_cast<int>(gridDim.z);"
        );
    }

    if grouped_experts.is_some() {
        let _ = writeln!(
            out,
            "    const int expert_slot = static_cast<int>(blockIdx.y);\n\
             const int expert_id = expert_ids ? expert_ids[expert_slot] : expert_slot;\n\
             const size_t expert_row_offset = static_cast<size_t>(expert_id) * static_cast<size_t>(M);"
        );
    } else {
        let _ = writeln!(out, "    const size_t expert_row_offset = 0;");
    }

    if sched.load_policy == LoadPolicy::EvictFirstL2 {
        let _ = writeln!(
            out,
            "    const uint64_t l2_policy = siphon_dsl::evict_first_policy();"
        );
    }

    let row_bytes_expr = match weight_enc {
        QuantEncoding::Nvfp4 | QuantEncoding::Int4G32 | QuantEncoding::Int4G64 => {
            "static_cast<size_t>(K) / 2"
        }
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => "static_cast<size_t>(K)",
        QuantEncoding::Bf16 | QuantEncoding::F16 => "static_cast<size_t>(K) * 2",
        QuantEncoding::F32 | QuantEncoding::I32 | QuantEncoding::U32 => {
            "static_cast<size_t>(K) * 4"
        }
    };

    let _ = writeln!(
        out,
        "    const size_t row_bytes = {row_bytes_expr};\n\
         const int vecs_per_row = static_cast<int>(row_bytes / 16);\n\
         const int vec_begin = (vecs_per_row * k_split_id) / k_splits;\n\
         const int vec_end = (vecs_per_row * (k_split_id + 1)) / k_splits;\n\
         \n\
         // Stage 1: Preload read-only weight vectors & outer scale BEFORE pdl_wait().\n\
         uint4 w_preload[kRowsPerWarp][kPreloadStages];\n\
         float outer_preload[kRowsPerWarp];\n\
         #pragma unroll\n\
         for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
             const int row = row_base + r;\n\
             const bool live = row < M;\n\
             const uint8_t* w_row_bytes = reinterpret_cast<const uint8_t*>(w) + (expert_row_offset + static_cast<size_t>(live ? row : 0)) * row_bytes;\n\
             const uint4* w_vec = reinterpret_cast<const uint4*>(w_row_bytes);\n\
             outer_preload[r] = (live && w_outer != nullptr) ? w_outer[expert_row_offset + static_cast<size_t>(row)] : 1.0f;\n\
             #pragma unroll\n\
             for (int s = 0; s < kPreloadStages; ++s) {{\n\
                 const int idx = vec_begin + s * 32 + lane;\n\
                 w_preload[r][s] = (live && idx < vec_end) ? {load_call} : make_uint4(0, 0, 0, 0);\n\
             }}\n\
         }}"
    );

    if pdl_enabled && sched.pdl.wait_after_preload {
        let _ = writeln!(
            out,
            "\n    // Branch-guarded pdl_wait() prevents ptxas from hoisting wait ahead of weight preloads.\n\
             if (pdl_active) {{\n\
                 siphon_dsl::pdl_wait();\n\
             }}"
        );
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }

    // Stage activation x into shared memory AFTER pdl_wait() (plain loads, no __restrict__!).
    let _ = writeln!(
        out,
        "\n    // Stage 2: Load activation vector x into shared memory (only after pdl_wait).\n\
         extern __shared__ float x_smem[];\n\
         for (int i = static_cast<int>(threadIdx.x); i < K; i += kBlockThreads) {{\n\
             x_smem[i] = siphon_dsl::load_act_f32(x, i);\n\
         }}\n\
         __syncthreads();\n\
         \n\
         // Stage 3: Accumulate preloaded + streaming weight chunks.\n\
         #pragma unroll\n\
         for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
             const int row = row_base + r;\n\
             if (row >= M) continue;\n\
             const uint8_t* w_row_bytes = reinterpret_cast<const uint8_t*>(w) + (expert_row_offset + static_cast<size_t>(row)) * row_bytes;\n\
             const uint4* w_vec = reinterpret_cast<const uint4*>(w_row_bytes);\n\
             float acc = 0.0f;"
    );

    // Inner dot product for preloaded chunks + remaining chunks
    emit_cuda_gemv_chunk_body(out, weight_enc, load_call);

    let _ = writeln!(out, "        float val = siphon_dsl::warp_reduce_sum(acc);");

    let scatter_w = if req.weighted_scatter_add {
        "expert_weights[static_cast<int>(blockIdx.y)]"
    } else {
        "1.0f"
    };
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "outer_scale",
        residual_expr: "siphon_dsl::load_act_f32(residual, out_idx)",
        bias_expr: "bias[out_idx]",
        scatter_weight: scatter_w,
        out_buf: "out",
        out_scale_buf: "out_scales",
        out_idx: "out_idx",
        default_out_enc: effective_out_enc,
        indent: "            ",
    };
    let epilogue_code = emit_cuda_epilogue(&program.epilogue, &epilogue_ctx);

    if let Some(cguard) = cluster_guard {
        let _ = writeln!(
            out,
            "#if {cguard}\n\
             if (lane == 0) {{\n\
                 cluster_partials[warp * kRowsPerWarp + r] = val;\n\
             }}\n\
             #else\n\
             const float outer_scale = outer_preload[r];"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
            let _ = writeln!(out, "        siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(
            out,
            "        if (lane == 0) {{\n\
                 const int out_idx = static_cast<int>(expert_row_offset) + row;"
        );
        out.push_str(&epilogue_code);
        let _ = writeln!(out, "        }}\n#endif\n    }}");

        let _ = writeln!(
            out,
            "#if {cguard}\n\
             // Stage 4: Cross-CTA DSMEM cluster split-K reduction via mapa.shared::cluster.u32.\n\
             __syncthreads();\n\
             siphon_dsl::cluster_barrier_arrive();\n\
             siphon_dsl::cluster_barrier_wait();\n\
             if (cluster_rank == 0) {{\n\
                 #pragma unroll\n\
                 for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     const int row = row_base + r;\n\
                     if (row >= M) continue;\n\
                     const uint32_t partial_addr = siphon_dsl::smem_addr(&cluster_partials[warp * kRowsPerWarp + r]);\n\
                     const float peer_val = (lane < kClusterSize)\n\
                         ? siphon_dsl::ld_cluster_f32(partial_addr, static_cast<uint32_t>(lane))\n\
                         : 0.0f;\n\
                     float val = siphon_dsl::warp_reduce_sum(peer_val);\n\
                     const float outer_scale = outer_preload[r];"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
            let _ = writeln!(out, "            siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(
            out,
            "            if (lane == 0) {{\n\
                 const int out_idx = static_cast<int>(expert_row_offset) + row;"
        );
        out.push_str(&epilogue_code);
        let _ = writeln!(
            out,
            "            }}\n\
                 }}\n\
             }}\n\
             siphon_dsl::cluster_barrier_arrive();\n\
             siphon_dsl::cluster_barrier_wait();\n\
             #endif"
        );
    } else {
        let _ = writeln!(out, "        const float outer_scale = outer_preload[r];");
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
            let _ = writeln!(out, "        siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "        if (lane == 0) {{");
        let _ = writeln!(
            out,
            "            const int out_idx = static_cast<int>(expert_row_offset) + row;"
        );
        out.push_str(&epilogue_code);
        let _ = writeln!(out, "        }}");
        let _ = writeln!(out, "    }}");
    }

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }

    let _ = writeln!(out, "}}");
    [grid_x, grid_y, grid_z]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits quantized dot-product CUDA templates for each QuantEncoding."
)]
fn emit_cuda_gemv_chunk_body(out: &mut String, weight_enc: QuantEncoding, load_call: &str) {
    let dot_lambda = match weight_enc {
        QuantEncoding::Nvfp4 => {
            "        auto accumulate_chunk = [&](uint4 wv, int vec_idx) {\n\
                 const int col0 = vec_idx * 32;\n\
                 const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};\n\
                 const size_t sc_base = (expert_row_offset + static_cast<size_t>(row)) * static_cast<size_t>(K / 16) + static_cast<size_t>(vec_idx * 2);\n\
                 const float sc0 = (w_scales != nullptr) ? siphon_dsl::e4m3_to_f32(w_scales[sc_base]) : 1.0f;\n\
                 const float sc1 = (w_scales != nullptr) ? siphon_dsl::e4m3_to_f32(w_scales[sc_base + 1]) : 1.0f;\n\
                 __half2 g0 = __float2half2_rn(0.0f);\n\
                 __half2 g1 = __float2half2_rn(0.0f);\n\
                 #pragma unroll\n\
                 for (int wi = 0; wi < 4; ++wi) {\n\
                     const uint32_t wd = words[wi];\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < 4; ++bi) {\n\
                         const int c = col0 + wi * 8 + bi * 2;\n\
                         const __half2 wh = siphon_dsl::e2m1x2_to_half2((wd >> (bi * 8)) & 0xffu);\n\
                         const __half2 xh = __floats2half2_rn(x_smem[c], x_smem[c + 1]);\n\
                         if (wi < 2) {\n\
                             g0 = __hfma2(wh, xh, g0);\n\
                         } else {\n\
                             g1 = __hfma2(wh, xh, g1);\n\
                         }\n\
                     }\n\
                 }\n\
                 acc = fmaf(sc0, __low2float(g0) + __high2float(g0), acc);\n\
                 acc = fmaf(sc1, __low2float(g1) + __high2float(g1), acc);\n\
             };"
        }
        QuantEncoding::Int4G32 | QuantEncoding::Int4G64 => {
            "        auto accumulate_chunk = [&](uint4 wv, int vec_idx) {\n\
                 const int col0 = vec_idx * 32;\n\
                 const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};\n\
                 const size_t sc_idx = (expert_row_offset + static_cast<size_t>(row)) * static_cast<size_t>(K / 32) + static_cast<size_t>(vec_idx);\n\
                 const float sc = (w_scales != nullptr) ? __half2float(reinterpret_cast<const __half*>(w_scales)[sc_idx]) : 1.0f;\n\
                 float local_sum = 0.0f;\n\
                 #pragma unroll\n\
                 for (int wi = 0; wi < 4; ++wi) {\n\
                     const uint32_t wd = words[wi];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < 8; ++ni) {\n\
                         const int q = static_cast<int>((wd >> (ni * 4)) & 0xfu) - 8;\n\
                         local_sum = fmaf(static_cast<float>(q), x_smem[col0 + wi * 8 + ni], local_sum);\n\
                     }\n\
                 }\n\
                 acc = fmaf(sc, local_sum, acc);\n\
             };"
        }
        QuantEncoding::Mxfp8 | QuantEncoding::Fp8E4m3 => {
            let scale_expr = if weight_enc == QuantEncoding::Mxfp8 {
                "const size_t sc_idx = (expert_row_offset + static_cast<size_t>(row)) * static_cast<size_t>(K / 32) + static_cast<size_t>(vec_idx >> 1);\n\
                 const float sc = (w_scales != nullptr) ? siphon_dsl::ue8m0_to_f32(w_scales[sc_idx]) : 1.0f;"
            } else {
                "const float sc = 1.0f;"
            };
            let _ = writeln!(
                out,
                "        auto accumulate_chunk = [&](uint4 wv, int vec_idx) {{\n\
                     const int col0 = vec_idx * 16;\n\
                     const uint32_t words[4] = {{wv.x, wv.y, wv.z, wv.w}};\n\
                     {scale_expr}\n\
                     float local_sum = 0.0f;\n\
                     #pragma unroll\n\
                     for (int wi = 0; wi < 4; ++wi) {{\n\
                         const uint32_t wd = words[wi];\n\
                         #pragma unroll\n\
                         for (int bi = 0; bi < 4; ++bi) {{\n\
                             const float wf = siphon_dsl::e4m3_to_f32(static_cast<uint8_t>((wd >> (bi * 8)) & 0xffu));\n\
                             local_sum = fmaf(wf, x_smem[col0 + wi * 4 + bi], local_sum);\n\
                         }}\n\
                     }}\n\
                     acc = fmaf(sc, local_sum, acc);\n\
                 }};"
            );
            ""
        }
        QuantEncoding::Bf16 | QuantEncoding::F16 => {
            let pair_conv = if weight_enc == QuantEncoding::Bf16 {
                "const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[wi]));"
            } else {
                "const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&words[wi]));"
            };
            let _ = writeln!(
                out,
                "        auto accumulate_chunk = [&](uint4 wv, int vec_idx) {{\n\
                     const int col0 = vec_idx * 8;\n\
                     const uint32_t words[4] = {{wv.x, wv.y, wv.z, wv.w}};\n\
                     #pragma unroll\n\
                     for (int wi = 0; wi < 4; ++wi) {{\n\
                         {pair_conv}\n\
                         acc = fmaf(wf.x, x_smem[col0 + wi * 2], acc);\n\
                         acc = fmaf(wf.y, x_smem[col0 + wi * 2 + 1], acc);\n\
                     }}\n\
                 }};"
            );
            ""
        }
        QuantEncoding::F32 | QuantEncoding::I32 | QuantEncoding::U32 => {
            "        auto accumulate_chunk = [&](uint4 wv, int vec_idx) {\n\
                 const int col0 = vec_idx * 4;\n\
                 const float4 wf = *reinterpret_cast<const float4*>(&wv);\n\
                 acc = fmaf(wf.x, x_smem[col0 + 0], acc);\n\
                 acc = fmaf(wf.y, x_smem[col0 + 1], acc);\n\
                 acc = fmaf(wf.z, x_smem[col0 + 2], acc);\n\
                 acc = fmaf(wf.w, x_smem[col0 + 3], acc);\n\
             };"
        }
    };

    if !dot_lambda.is_empty() {
        let _ = writeln!(out, "{dot_lambda}");
    }

    let _ = writeln!(
        out,
        "        #pragma unroll\n\
         for (int s = 0; s < kPreloadStages; ++s) {{\n\
             const int idx = vec_begin + s * 32 + lane;\n\
             if (idx < vec_end) {{\n\
                 accumulate_chunk(w_preload[r][s], idx);\n\
             }}\n\
         }}\n\
         for (int idx = vec_begin + kPreloadStages * 32 + lane; idx < vec_end; idx += 32) {{\n\
             uint4 wv = {load_call};\n\
             accumulate_chunk(wv, idx);\n\
         }}"
    );
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::TiledGemm fields directly for CUDA MMA codegen."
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
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let use_mxf4 = sched.mma == MmaInst::CudaMxf4Nvf4Sm120
        || (weight_enc == QuantEncoding::Nvfp4 && act_enc == QuantEncoding::Nvfp4);
    if use_mxf4 {
        return emit_tiled_gemm_mxf4nvf4(
            out,
            sym,
            m,
            n,
            k,
            out_enc,
            program,
            is_sm89,
            pdl_enabled,
            req,
        );
    }
    let tm = sched.tile_m.max(16);
    let tn = sched.tile_n.max(16);
    let tk = sched.tile_k.max(16);
    let stages = sched.stages.max(1);
    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    let grid_z = sched.split_k;

    let act_ty = act_enc.cuda_storage_type();
    let w_ty = weight_enc.cuda_storage_type();
    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add {
        "float"
    } else {
        effective_out_enc.cuda_storage_type()
    };

    let mut params = vec![
        ptr_param(act_ty, "a", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(w_ty, "b", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if req.needs_residual {
        params.push(ptr_param(
            act_ty,
            "residual",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
    }
    if req.needs_bias {
        params.push(ptr_param(
            "float",
            "bias",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    params.push("int M".to_owned());
    params.push("int N".to_owned());
    params.push("int K".to_owned());
    params.push("int pdl_active".to_owned());

    let use_cp_async = sched.load_policy == LoadPolicy::CpAsync && stages >= 2;
    let mma_call = match sched.mma {
        MmaInst::CudaM16n8k16F16 => "siphon_dsl::mma_f16_m16n8k16",
        _ => "siphon_dsl::mma_bf16_m16n8k16",
    };

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}__launch_bounds__({}, {})\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        sched.block_threads,
        sched.occupancy.min_blocks_per_sm,
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kTileM = {tm};\n\
         constexpr int kTileN = {tn};\n\
         constexpr int kTileK = {tk};\n\
         constexpr int kStages = {stages};\n\
         constexpr int kBlockThreads = {};\n\
         constexpr int kDefaultM = {m};\n\
         constexpr int kDefaultN = {n};\n\
         constexpr int kDefaultK = {k};\n\
         (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
         const int tile_m0 = static_cast<int>(blockIdx.y) * kTileM;\n\
         const int tile_n0 = static_cast<int>(blockIdx.x) * kTileN;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int warp = tid >> 5;\n\
         const int lane = tid & 31;\n\
         __shared__ alignas(16) uint16_t smem_a[kStages][kTileM * kTileK];\n\
         __shared__ alignas(16) uint16_t smem_b[kStages][kTileN * kTileK];",
        sched.block_threads
    );

    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    if use_cp_async {
        let _ = writeln!(
            out,
            "\n    // Multi-stage cp.async.cg.shared.global software pipeline ({stages} stages).\n\
             auto issue_stage = [&](int stage, int k0) {{\n\
                 const int total_a_vecs = (kTileM * kTileK) / 8;\n\
                 for (int v = tid; v < total_a_vecs; v += kBlockThreads) {{\n\
                     const int r = (v * 8) / kTileK;\n\
                     const int c = (v * 8) % kTileK;\n\
                     if (tile_m0 + r < M && k0 + c + 8 <= K) {{\n\
                         const uint16_t* src = reinterpret_cast<const uint16_t*>(a) + (tile_m0 + r) * K + (k0 + c);\n\
                         siphon_dsl::cp_async16_cg(&smem_a[stage][r * kTileK + c], src);\n\
                     }}\n\
                 }}\n\
                 const int total_b_vecs = (kTileN * kTileK) / 8;\n\
                 for (int v = tid; v < total_b_vecs; v += kBlockThreads) {{\n\
                     const int r = (v * 8) / kTileK;\n\
                     const int c = (v * 8) % kTileK;\n\
                     if (tile_n0 + r < N && k0 + c + 8 <= K) {{\n\
                         const uint16_t* src = reinterpret_cast<const uint16_t*>(b) + (tile_n0 + r) * K + (k0 + c);\n\
                         siphon_dsl::cp_async16_cg(&smem_b[stage][r * kTileK + c], src);\n\
                     }}\n\
                 }}\n\
                 siphon_dsl::cp_async_commit();\n\
             }};\n\
             const int num_k_tiles = (K + kTileK - 1) / kTileK;\n\
             #pragma unroll\n\
             for (int s = 0; s < kStages - 1; ++s) {{\n\
                 if (s < num_k_tiles) {{\n\
                     issue_stage(s, s * kTileK);\n\
                 }}\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "\n    auto load_stage_sync = [&](int stage, int k0) {{\n\
                 for (int idx = tid; idx < kTileM * kTileK; idx += kBlockThreads) {{\n\
                     const int r = idx / kTileK;\n\
                     const int c = idx % kTileK;\n\
                     smem_a[stage][idx] = (tile_m0 + r < M && k0 + c < K)\n\
                         ? reinterpret_cast<const uint16_t*>(a)[(tile_m0 + r) * K + (k0 + c)] : 0u;\n\
                 }}\n\
                 for (int idx = tid; idx < kTileN * kTileK; idx += kBlockThreads) {{\n\
                     const int r = idx / kTileK;\n\
                     const int c = idx % kTileK;\n\
                     smem_b[stage][idx] = (tile_n0 + r < N && k0 + c < K)\n\
                         ? reinterpret_cast<const uint16_t*>(b)[(tile_n0 + r) * K + (k0 + c)] : 0u;\n\
                 }}\n\
                 __syncthreads();\n\
             }};\n\
             const int num_k_tiles = (K + kTileK - 1) / kTileK;"
        );
    }

    let _ = writeln!(
        out,
        "\n    float acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
         const int warp_m = (warp / 2) * 16;\n\
         const int warp_n = (warp % 2) * 8;\n\
         for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
             const int stage = kt % kStages;"
    );

    if use_cp_async {
        let pending = stages.saturating_sub(2);
        let _ = writeln!(
            out,
            "        const int next_kt = kt + kStages - 1;\n\
             if (next_kt < num_k_tiles) {{\n\
                 issue_stage(next_kt % kStages, next_kt * kTileK);\n\
             }}\n\
             siphon_dsl::cp_async_wait<{pending}>();\n\
             __syncthreads();"
        );
    } else {
        let _ = writeln!(out, "        load_stage_sync(stage, kt * kTileK);");
    }

    if matches!(
        sched.mma,
        MmaInst::CudaM16n8k16Bf16
            | MmaInst::CudaM16n8k16F16
            | MmaInst::CudaMxf4Nvf4Sm120
            | MmaInst::CudaMxf8Sm120
    ) {
        let _ = writeln!(
            out,
            "        #pragma unroll\n\
             for (int kk = 0; kk < kTileK; kk += 16) {{\n\
                 const int a_row0 = (warp_m + (lane >> 2)) % kTileM;\n\
                 const int a_row1 = (warp_m + (lane >> 2) + 8) % kTileM;\n\
                 const int a_col0 = kk + (lane & 3) * 2;\n\
                 const int a_col1 = a_col0 + 8;\n\
                 const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_a[stage][a_row0 * kTileK + a_col0]);\n\
                 const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_a[stage][a_row1 * kTileK + a_col0]);\n\
                 const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_a[stage][a_row0 * kTileK + a_col1]);\n\
                 const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_a[stage][a_row1 * kTileK + a_col1]);\n\
                 const int b_row = (warp_n + (lane >> 2)) % kTileN;\n\
                 const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_b[stage][b_row * kTileK + a_col0]);\n\
                 const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_b[stage][b_row * kTileK + a_col1]);\n\
                 {mma_call}(acc, a0, a1, a2, a3, b0, b1);\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "        for (int kk = 0; kk < kTileK; ++kk) {{\n\
                 const int r0 = (warp_m + (lane >> 2)) % kTileM;\n\
                 const int c0 = (warp_n + (lane & 3) * 2) % kTileN;\n\
                 const float av = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&smem_a[stage][r0 * kTileK + kk]));\n\
                 const float bv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&smem_b[stage][c0 * kTileK + kk]));\n\
                 acc[0] = fmaf(av, bv, acc[0]);\n\
             }}"
        );
    }

    let _ = writeln!(out, "        __syncthreads();\n    }}");

    let _ = writeln!(
        out,
        "\n    // Store 16x8 MMA fragment accumulators with fused epilogue.\n\
         const int out_rows[2] = {{tile_m0 + warp_m + (lane >> 2), tile_m0 + warp_m + (lane >> 2) + 8}};\n\
         const int out_cols[2] = {{tile_n0 + warp_n + (lane & 3) * 2, tile_n0 + warp_n + (lane & 3) * 2 + 1}};\n\
         #pragma unroll\n\
         for (int ri = 0; ri < 2; ++ri) {{\n\
             #pragma unroll\n\
             for (int ci = 0; ci < 2; ++ci) {{\n\
                 const int r = out_rows[ri];\n\
                 const int c = out_cols[ci];\n\
                 if (r < M && c < N) {{\n\
                     const int out_idx = r * N + c;\n\
                     float val = acc[ri * 2 + ci];"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "siphon_dsl::load_act_f32(residual, out_idx)",
        bias_expr: "bias[c]",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: effective_out_enc,
        indent: "                    ",
    };
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "                }}\n            }}\n        }}\n}}");

    [grid_x, grid_y, grid_z]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits Blackwell mxf4nvf4 block-scaled m16n8k64 Tensor Core GEMM with cp.async pipeline and sm_89 fallback."
)]
fn emit_tiled_gemm_mxf4nvf4(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let tm = sched.tile_m.max(16);
    let tn = sched.tile_n.max(16);
    let tk = sched.tile_k.max(64).div_ceil(64) * 64;
    let stages = sched.stages.max(1);
    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    let grid_z = sched.split_k;

    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add {
        "float"
    } else {
        effective_out_enc.cuda_storage_type()
    };

    let mut params = vec![
        ptr_param("uint8_t", "a", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "a_scales",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param("uint8_t", "b", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "b_scales",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "global_scale",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if req.needs_residual {
        params.push(ptr_param(
            "__nv_bfloat16",
            "residual",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
    }
    if req.needs_bias {
        params.push(ptr_param(
            "float",
            "bias",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    params.push("int M".to_owned());
    params.push("int N".to_owned());
    params.push("int K".to_owned());
    params.push("int pdl_active".to_owned());

    let use_cp_async = sched.load_policy == LoadPolicy::CpAsync && stages >= 2;
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}__launch_bounds__({}, {})\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        sched.block_threads,
        sched.occupancy.min_blocks_per_sm,
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kTileM = {tm};\n\
         constexpr int kTileN = {tn};\n\
         constexpr int kTileK = {tk};\n\
         constexpr int kTileKBytes = kTileK / 2;\n\
         constexpr int kTileKScales = kTileK / 16;\n\
         constexpr int kStages = {stages};\n\
         constexpr int kBlockThreads = {};\n\
         constexpr int kDefaultM = {m};\n\
         constexpr int kDefaultN = {n};\n\
         constexpr int kDefaultK = {k};\n\
         (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
         const int tile_m0 = static_cast<int>(blockIdx.y) * kTileM;\n\
         const int tile_n0 = static_cast<int>(blockIdx.x) * kTileN;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int warp = tid >> 5;\n\
         const int lane = tid & 31;\n\
         const int k_bytes = K >> 1;\n\
         const int k_scales = K >> 4;\n\
         __shared__ alignas(16) uint8_t smem_a[kStages][kTileM * kTileKBytes];\n\
         __shared__ alignas(16) uint8_t smem_b[kStages][kTileN * kTileKBytes];\n\
         __shared__ alignas(4) uint8_t smem_sa[kStages][kTileM * kTileKScales];\n\
         __shared__ alignas(4) uint8_t smem_sb[kStages][kTileN * kTileKScales];",
        sched.block_threads
    );

    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    if use_cp_async {
        let _ = writeln!(
            out,
            "\n    // Multi-stage cp.async.cg.shared.global NVFP4 tile + UE4M3 scale pipeline ({stages} stages).\n\
             auto issue_stage = [&](int stage, int k0) {{\n\
                 const int kb0 = k0 >> 1;\n\
                 const int ks0 = k0 >> 4;\n\
                 const int total_a_vecs = (kTileM * kTileKBytes) / 16;\n\
                 for (int v = tid; v < total_a_vecs; v += kBlockThreads) {{\n\
                     const int byte_off = v * 16;\n\
                     const int r = byte_off / kTileKBytes;\n\
                     const int c = byte_off % kTileKBytes;\n\
                     if (tile_m0 + r < M && kb0 + c + 16 <= k_bytes) {{\n\
                         const uint8_t* src = a + static_cast<size_t>(tile_m0 + r) * k_bytes + (kb0 + c);\n\
                         siphon_dsl::cp_async16_cg(&smem_a[stage][byte_off], src);\n\
                     }}\n\
                 }}\n\
                 const int total_b_vecs = (kTileN * kTileKBytes) / 16;\n\
                 for (int v = tid; v < total_b_vecs; v += kBlockThreads) {{\n\
                     const int byte_off = v * 16;\n\
                     const int r = byte_off / kTileKBytes;\n\
                     const int c = byte_off % kTileKBytes;\n\
                     if (tile_n0 + r < N && kb0 + c + 16 <= k_bytes) {{\n\
                         const uint8_t* src = b + static_cast<size_t>(tile_n0 + r) * k_bytes + (kb0 + c);\n\
                         siphon_dsl::cp_async16_cg(&smem_b[stage][byte_off], src);\n\
                     }}\n\
                 }}\n\
                 siphon_dsl::cp_async_commit();\n\
                 for (int idx = tid; idx < kTileM * kTileKScales; idx += kBlockThreads) {{\n\
                     const int r = idx / kTileKScales;\n\
                     const int c = idx % kTileKScales;\n\
                     smem_sa[stage][idx] = (a_scales != nullptr && tile_m0 + r < M && ks0 + c < k_scales)\n\
                         ? a_scales[static_cast<size_t>(tile_m0 + r) * k_scales + (ks0 + c)] : static_cast<uint8_t>(0x38u);\n\
                 }}\n\
                 for (int idx = tid; idx < kTileN * kTileKScales; idx += kBlockThreads) {{\n\
                     const int r = idx / kTileKScales;\n\
                     const int c = idx % kTileKScales;\n\
                     smem_sb[stage][idx] = (b_scales != nullptr && tile_n0 + r < N && ks0 + c < k_scales)\n\
                         ? b_scales[static_cast<size_t>(tile_n0 + r) * k_scales + (ks0 + c)] : static_cast<uint8_t>(0x38u);\n\
                 }}\n\
             }};\n\
             const int num_k_tiles = (K + kTileK - 1) / kTileK;\n\
             #pragma unroll\n\
             for (int s = 0; s < kStages - 1; ++s) {{\n\
                 if (s < num_k_tiles) {{\n\
                     issue_stage(s, s * kTileK);\n\
                 }}\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "\n    auto load_stage_sync = [&](int stage, int k0) {{\n\
                 const int kb0 = k0 >> 1;\n\
                 const int ks0 = k0 >> 4;\n\
                 for (int idx = tid; idx < kTileM * kTileKBytes; idx += kBlockThreads) {{\n\
                     const int r = idx / kTileKBytes;\n\
                     const int c = idx % kTileKBytes;\n\
                     smem_a[stage][idx] = (tile_m0 + r < M && kb0 + c < k_bytes)\n\
                         ? a[static_cast<size_t>(tile_m0 + r) * k_bytes + (kb0 + c)] : 0u;\n\
                 }}\n\
                 for (int idx = tid; idx < kTileN * kTileKBytes; idx += kBlockThreads) {{\n\
                     const int r = idx / kTileKBytes;\n\
                     const int c = idx % kTileKBytes;\n\
                     smem_b[stage][idx] = (tile_n0 + r < N && kb0 + c < k_bytes)\n\
                         ? b[static_cast<size_t>(tile_n0 + r) * k_bytes + (kb0 + c)] : 0u;\n\
                 }}\n\
                 for (int idx = tid; idx < kTileM * kTileKScales; idx += kBlockThreads) {{\n\
                     const int r = idx / kTileKScales;\n\
                     const int c = idx % kTileKScales;\n\
                     smem_sa[stage][idx] = (a_scales != nullptr && tile_m0 + r < M && ks0 + c < k_scales)\n\
                         ? a_scales[static_cast<size_t>(tile_m0 + r) * k_scales + (ks0 + c)] : static_cast<uint8_t>(0x38u);\n\
                 }}\n\
                 for (int idx = tid; idx < kTileN * kTileKScales; idx += kBlockThreads) {{\n\
                     const int r = idx / kTileKScales;\n\
                     const int c = idx % kTileKScales;\n\
                     smem_sb[stage][idx] = (b_scales != nullptr && tile_n0 + r < N && ks0 + c < k_scales)\n\
                         ? b_scales[static_cast<size_t>(tile_n0 + r) * k_scales + (ks0 + c)] : static_cast<uint8_t>(0x38u);\n\
                 }}\n\
                 __syncthreads();\n\
             }};\n\
             const int num_k_tiles = (K + kTileK - 1) / kTileK;"
        );
    }

    let _ = writeln!(
        out,
        "\n    float acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
         const int warp_m = (warp / 2) * 16;\n\
         const int warp_n = (warp % 2) * 8;\n\
         for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
             const int stage = kt % kStages;"
    );

    if use_cp_async {
        let pending = stages.saturating_sub(2);
        let _ = writeln!(
            out,
            "        const int next_kt = kt + kStages - 1;\n\
             if (next_kt < num_k_tiles) {{\n\
                 issue_stage(next_kt % kStages, next_kt * kTileK);\n\
             }}\n\
             siphon_dsl::cp_async_wait<{pending}>();\n\
             __syncthreads();"
        );
    } else {
        let _ = writeln!(out, "        load_stage_sync(stage, kt * kTileK);");
    }

    let _ = writeln!(
        out,
        "        #pragma unroll\n\
         for (int kk = 0; kk < kTileK; kk += 64) {{\n\
             const int a_row0 = (warp_m + (lane >> 2)) % kTileM;\n\
             const int a_row1 = (warp_m + (lane >> 2) + 8) % kTileM;\n\
             const int kb0 = (kk >> 1) + (lane & 3) * 4;\n\
             const int kb1 = kb0 + 16;\n\
             uint32_t a_frag[4];\n\
             a_frag[0] = *reinterpret_cast<const uint32_t*>(&smem_a[stage][a_row0 * kTileKBytes + kb0]);\n\
             a_frag[1] = *reinterpret_cast<const uint32_t*>(&smem_a[stage][a_row1 * kTileKBytes + kb0]);\n\
             a_frag[2] = *reinterpret_cast<const uint32_t*>(&smem_a[stage][a_row0 * kTileKBytes + kb1]);\n\
             a_frag[3] = *reinterpret_cast<const uint32_t*>(&smem_a[stage][a_row1 * kTileKBytes + kb1]);\n\
             const int b_row = (warp_n + (lane >> 2)) % kTileN;\n\
             const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_b[stage][b_row * kTileKBytes + kb0]);\n\
             const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_b[stage][b_row * kTileKBytes + kb1]);\n\
             const int ks0 = kk >> 4;\n\
             const uint32_t scale_a = *reinterpret_cast<const uint32_t*>(&smem_sa[stage][a_row0 * kTileKScales + ks0]);\n\
             const uint32_t scale_b = *reinterpret_cast<const uint32_t*>(&smem_sb[stage][b_row * kTileKScales + ks0]);\n\
             siphon_dsl::mma_mxf4nvf4_m16n8k64(acc, a_frag, b0, b1, scale_a, scale_b);\n\
         }}\n\
         __syncthreads();\n\
         }}\n\
         \n\
         // Store 16x8 block-scaled NVFP4 MMA accumulators with fused epilogue.\n\
         const float g_scale = (global_scale != nullptr) ? *global_scale : 1.0f;\n\
         const int out_rows[2] = {{tile_m0 + warp_m + (lane >> 2), tile_m0 + warp_m + (lane >> 2) + 8}};\n\
         const int out_cols[2] = {{tile_n0 + warp_n + (lane & 3) * 2, tile_n0 + warp_n + (lane & 3) * 2 + 1}};\n\
         #pragma unroll\n\
         for (int ri = 0; ri < 2; ++ri) {{\n\
             #pragma unroll\n\
             for (int ci = 0; ci < 2; ++ci) {{\n\
                 const int r = out_rows[ri];\n\
                 const int c = out_cols[ci];\n\
                 if (r < M && c < N) {{\n\
                     const int out_idx = r * N + c;\n\
                     float val = acc[ri * 2 + ci];"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "g_scale",
        residual_expr: "siphon_dsl::load_act_f32(residual, out_idx)",
        bias_expr: "bias[c]",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: effective_out_enc,
        indent: "                    ",
    };
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "                }}\n            }}\n        }}\n}}");

    [grid_x, grid_y, grid_z]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::RmsNorm fields directly for CUDA codegen."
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
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let is_sm89 = arch == TargetArch::CudaSm89;
    let effective_out_enc = req.quantize_out.unwrap_or(QuantEncoding::Bf16);
    let out_ty = effective_out_enc.cuda_storage_type();

    let mut params = vec![
        ptr_param(
            "__nv_bfloat16",
            "x",
            ArgRole::ActivationIn,
            !residual_add,
            pdl_enabled,
        ),
        ptr_param(
            "__nv_bfloat16",
            "weight",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if residual_add {
        params.push(ptr_param(
            "__nv_bfloat16",
            "residual",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
    }
    if req.quantize_out == Some(QuantEncoding::Mxfp8) {
        params.push(ptr_param(
            "uint8_t",
            "out_scales",
            ArgRole::Output,
            false,
            pdl_enabled,
        ));
    }
    params.push("int rows".to_owned());
    params.push("int hidden".to_owned());
    params.push("int pdl_active".to_owned());

    let weight_expr = if one_plus_weight {
        "1.0f + __bfloat162float(weight[c])"
    } else {
        "__bfloat162float(weight[c])"
    };

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}__launch_bounds__({}, {})\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        sched.block_threads,
        sched.occupancy.min_blocks_per_sm,
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kBlockThreads = {};\n\
         constexpr int kWarps = kBlockThreads / 32;\n\
         constexpr int kDefaultHidden = {hidden};\n\
         constexpr float kEps = {eps:.8e}f;\n\
         (void)kDefaultHidden;\n\
         const int row = static_cast<int>(blockIdx.x);\n\
         if (row >= rows) return;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int warp = tid >> 5;\n\
         const int lane = tid & 31;\n\
         __shared__ float warp_sum[kWarps];",
        sched.block_threads
    );

    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let _ = writeln!(
        out,
        "    const int base = row * hidden;\n\
         float sum_sq = 0.0f;\n\
         for (int c = tid; c < hidden; c += kBlockThreads) {{\n\
             float xv = __bfloat162float(x[base + c]);"
    );
    if residual_add {
        let _ = writeln!(
            out,
            "        xv += __bfloat162float(residual[base + c]);\n\
             x[base + c] = __float2bfloat16_rn(xv);"
        );
    }
    let _ = writeln!(
        out,
        "        sum_sq = fmaf(xv, xv, sum_sq);\n\
         }}\n\
         float wsum = siphon_dsl::warp_reduce_sum(sum_sq);\n\
         if (lane == 0) warp_sum[warp] = wsum;\n\
         __syncthreads();\n\
         float total_sq = (lane < kWarps) ? warp_sum[lane] : 0.0f;\n\
         total_sq = siphon_dsl::warp_reduce_sum(total_sq);\n\
         const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden) + kEps);"
    );

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }

    let _ = writeln!(
        out,
        "    for (int c = tid; c < hidden; c += kBlockThreads) {{\n\
             const int out_idx = base + c;\n\
             float val = __bfloat162float(x[out_idx]) * inv_rms * ({weight_expr});"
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
        default_out_enc: effective_out_enc,
        indent: "        ",
    };
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}");

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::SwiGluFused fields directly for CUDA codegen."
)]
fn emit_swiglu_fused(
    out: &mut String,
    sym: &str,
    hidden: usize,
    intermediate: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    grouped_experts: Option<usize>,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    if let Some(top_k) = grouped_experts {
        return emit_qwen4_experts_gate_up_nvfp4_decode(
            out,
            sym,
            top_k,
            hidden,
            intermediate,
            program,
            is_sm89,
            pdl_enabled,
        );
    }
    let sched = &program.schedule;
    let warps = sched.block_threads / 32;
    let rows_per_block = warps * sched.rows_per_warp;
    let grid_x = (intermediate as u32).div_ceil(rows_per_block);

    let w_ty = weight_enc.cuda_storage_type();
    let act_ty = act_enc.cuda_storage_type();
    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out_enc.cuda_storage_type();

    let params = [
        ptr_param(w_ty, "w_gate", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "gate_scales",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "gate_outer",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(w_ty, "w_up", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "up_scales",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "up_outer",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(act_ty, "x", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
        "int intermediate".to_owned(),
        "int hidden".to_owned(),
        "int pdl_active".to_owned(),
    ];

    let preload = sched.preload_stages.max(1);
    let load_gate = if sched.load_policy == LoadPolicy::EvictFirstL2 {
        "siphon_dsl::load_weight_evict(wg_vec + idx, l2_policy)"
    } else {
        "siphon_dsl::load_weight_stream(wg_vec + idx)"
    };
    let load_up = if sched.load_policy == LoadPolicy::EvictFirstL2 {
        "siphon_dsl::load_weight_evict(wu_vec + idx, l2_policy)"
    } else {
        "siphon_dsl::load_weight_stream(wu_vec + idx)"
    };
    let row_bytes_expr = match weight_enc {
        QuantEncoding::Nvfp4 | QuantEncoding::Int4G32 | QuantEncoding::Int4G64 => {
            "static_cast<size_t>(hidden) / 2"
        }
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => "static_cast<size_t>(hidden)",
        QuantEncoding::Bf16 | QuantEncoding::F16 => "static_cast<size_t>(hidden) * 2",
        QuantEncoding::F32 | QuantEncoding::I32 | QuantEncoding::U32 => {
            "static_cast<size_t>(hidden) * 4"
        }
    };

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}__launch_bounds__({}, {})\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        sched.block_threads,
        sched.occupancy.min_blocks_per_sm,
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kBlockThreads = {};\n\
         constexpr int kRowsPerWarp = {};\n\
         constexpr int kPreloadStages = {preload};\n\
         constexpr int kDefaultHidden = {hidden};\n\
         constexpr int kDefaultInter = {intermediate};\n\
         (void)kDefaultHidden; (void)kDefaultInter;\n\
         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
         const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
         const int row_base = (static_cast<int>(blockIdx.x) * (kBlockThreads / 32) + warp) * kRowsPerWarp;\n\
         const size_t row_bytes = {row_bytes_expr};\n\
         const int vecs_per_row = static_cast<int>(row_bytes / 16);",
        sched.block_threads, sched.rows_per_warp
    );
    if sched.load_policy == LoadPolicy::EvictFirstL2 {
        let _ = writeln!(
            out,
            "    const uint64_t l2_policy = siphon_dsl::evict_first_policy();"
        );
    }

    let _ = writeln!(
        out,
        "    uint4 wg_pre[kRowsPerWarp][kPreloadStages];\n\
         uint4 wu_pre[kRowsPerWarp][kPreloadStages];\n\
         #pragma unroll\n\
         for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
             const int row = row_base + r;\n\
             const bool live = row < intermediate;\n\
             const uint4* wg_vec = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_gate) + static_cast<size_t>(live ? row : 0) * row_bytes);\n\
             const uint4* wu_vec = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_up) + static_cast<size_t>(live ? row : 0) * row_bytes);\n\
             #pragma unroll\n\
             for (int s = 0; s < kPreloadStages; ++s) {{\n\
                 const int idx = s * 32 + lane;\n\
                 wg_pre[r][s] = (live && idx < vecs_per_row) ? {load_gate} : make_uint4(0, 0, 0, 0);\n\
                 wu_pre[r][s] = (live && idx < vecs_per_row) ? {load_up} : make_uint4(0, 0, 0, 0);\n\
             }}\n\
         }}"
    );

    if pdl_enabled && sched.pdl.wait_after_preload {
        let _ = writeln!(
            out,
            "    if (pdl_active) {{\n\
                 siphon_dsl::pdl_wait();\n\
             }}"
        );
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let _ = writeln!(
        out,
        "    extern __shared__ float x_smem[];\n\
         for (int i = static_cast<int>(threadIdx.x); i < hidden; i += kBlockThreads) {{\n\
             x_smem[i] = siphon_dsl::load_act_f32(x, i);\n\
         }}\n\
         __syncthreads();\n\
         #pragma unroll\n\
         for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
             const int row = row_base + r;\n\
             if (row >= intermediate) continue;\n\
             const uint4* wg_vec = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_gate) + static_cast<size_t>(row) * row_bytes);\n\
             const uint4* wu_vec = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_up) + static_cast<size_t>(row) * row_bytes);\n\
             float acc_g = 0.0f;\n\
             float acc_u = 0.0f;\n\
             auto dot_nvfp4 = [&](uint4 wv, const uint8_t* scales, int vec_idx) -> float {{\n\
                 const int col0 = vec_idx * 32;\n\
                 const uint32_t words[4] = {{wv.x, wv.y, wv.z, wv.w}};\n\
                 const size_t sb = static_cast<size_t>(row) * static_cast<size_t>(hidden / 16) + static_cast<size_t>(vec_idx * 2);\n\
                 const float sc0 = scales ? siphon_dsl::e4m3_to_f32(scales[sb]) : 1.0f;\n\
                 const float sc1 = scales ? siphon_dsl::e4m3_to_f32(scales[sb + 1]) : 1.0f;\n\
                 __half2 g0 = __float2half2_rn(0.0f);\n\
                 __half2 g1 = __float2half2_rn(0.0f);\n\
                 #pragma unroll\n\
                 for (int wi = 0; wi < 4; ++wi) {{\n\
                     const uint32_t wd = words[wi];\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < 4; ++bi) {{\n\
                         const int c = col0 + wi * 8 + bi * 2;\n\
                         const __half2 wh = siphon_dsl::e2m1x2_to_half2((wd >> (bi * 8)) & 0xffu);\n\
                         const __half2 xh = __floats2half2_rn(x_smem[c], x_smem[c + 1]);\n\
                         if (wi < 2) g0 = __hfma2(wh, xh, g0); else g1 = __hfma2(wh, xh, g1);\n\
                     }}\n\
                 }}\n\
                 return fmaf(sc1, __low2float(g1) + __high2float(g1), sc0 * (__low2float(g0) + __high2float(g0)));\n\
             }};\n\
             #pragma unroll\n\
             for (int s = 0; s < kPreloadStages; ++s) {{\n\
                 const int idx = s * 32 + lane;\n\
                 if (idx < vecs_per_row) {{\n\
                     acc_g += dot_nvfp4(wg_pre[r][s], gate_scales, idx);\n\
                     acc_u += dot_nvfp4(wu_pre[r][s], up_scales, idx);\n\
                 }}\n\
             }}\n\
             for (int idx = kPreloadStages * 32 + lane; idx < vecs_per_row; idx += 32) {{\n\
                 acc_g += dot_nvfp4({load_gate}, gate_scales, idx);\n\
                 acc_u += dot_nvfp4({load_up}, up_scales, idx);\n\
             }}\n\
             float gate_val = siphon_dsl::warp_reduce_sum(acc_g) * (gate_outer ? gate_outer[row] : 1.0f);\n\
             float val = siphon_dsl::warp_reduce_sum(acc_u);\n\
             const float outer_scale = up_outer ? up_outer[row] : 1.0f;"
    );

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
        let _ = writeln!(out, "        siphon_dsl::pdl_trigger();");
    }

    let _ = writeln!(out, "        if (lane == 0) {{");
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
        default_out_enc: effective_out_enc,
        indent: "            ",
    };
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [grid_x, 1, 1]
}

/// Emits a 100% standalone, drop-in ABI-compatible Qwen 4 `B=1` routed expert NVFP4 gate+up+SwiGLU
/// decode kernel (`qwen4_experts_gate_up_nvfp4_decode`) driven by `TileSchedule`:
/// - Exact 12-parameter ABI (`x`, `topk_ids` without `__restrict__`; read-only weights/scales with `__restrict__`)
/// - Zero SMEM, barrier-free direct-L1 `x` reads
/// - Schedule-driven `LoadPolicy` (`EvictFirstL2` -> `L2::evict_first` + `L2::256B`) and `PdlPolicy`
/// - Bit-exact 4-way ILP `dot16_e2m1_bf16` + BF16-rounded `siluf(g_bf) * u_bf` epilogue.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits exact drop-in ABI-compatible Qwen 4 grouped expert SwiGLU decode kernel."
)]
fn emit_qwen4_experts_gate_up_nvfp4_decode(
    out: &mut String,
    sym: &str,
    default_top_k: usize,
    default_hidden: usize,
    default_inter: usize,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let sched = &program.schedule;
    let warps = sched.block_threads / 32;
    let grid_x = ((default_top_k * default_inter) as u32).div_ceil(warps);

    let params = [
        ptr_param("__nv_bfloat16", "x", ArgRole::ActivationIn, true, true),
        ptr_param("int32_t", "topk_ids", ArgRole::Metadata, true, true),
        ptr_param("uint8_t", "gate_w", ArgRole::ReadOnlyWeight, true, true),
        ptr_param("uint8_t", "gate_s", ArgRole::ReadOnlyWeight, true, true),
        ptr_param("float", "gate_s2", ArgRole::ReadOnlyWeight, true, true),
        ptr_param("uint8_t", "up_w", ArgRole::ReadOnlyWeight, true, true),
        ptr_param("uint8_t", "up_s", ArgRole::ReadOnlyWeight, true, true),
        ptr_param("float", "up_s2", ArgRole::ReadOnlyWeight, true, true),
        "__nv_bfloat16* __restrict__ mid".to_owned(),
        "int top_k".to_owned(),
        "int inter".to_owned(),
        "int hidden".to_owned(),
    ];

    let load_u4 = match sched.load_policy {
        LoadPolicy::EvictFirstL2 => "siphon_dsl::load_weight_evict_256b",
        LoadPolicy::StreamingCs => "siphon_dsl::load_weight_stream",
        LoadPolicy::CachedCa | LoadPolicy::CpAsync | LoadPolicy::TmaBulk => {
            "siphon_dsl::load_weight_ca"
        }
    };
    let use_evict_pol = sched.load_policy == LoadPolicy::EvictFirstL2;

    let _ = writeln!(
        out,
        "\n// Drop-in ABI-compatible Qwen 4 routed expert NVFP4 gate+up+SwiGLU decode kernel\n\
         // (zero SMEM, barrier-free direct-L1 x, Grid: (top_k * ceil(inter / 4), 1, 1), Block: {}).\n\
         extern \"C\" __global__ {}__launch_bounds__({}, {})\nvoid {sym}(\n    {}\n) {{",
        sched.block_threads,
        cluster_attr(sched, is_sm89),
        sched.block_threads,
        sched.occupancy.min_blocks_per_sm,
        params.join(",\n    ")
    );

    if pdl_enabled {
        let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
        if matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
    }

    let _ = writeln!(
        out,
        "    constexpr int kDefaultTopK = {default_top_k};\n\
         constexpr int kDefaultInter = {default_inter};\n\
         constexpr int kDefaultHidden = {default_hidden};\n\
         (void)kDefaultTopK; (void)kDefaultInter; (void)kDefaultHidden;\n\
         const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
         const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;\n\
         const int w_idx = static_cast<int>(blockIdx.x) * warps_per_cta + warp;\n\
         if (w_idx >= top_k * inter) return;\n\
         \n\
         const int groups = hidden >> 4;\n\
         const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x);\n\
         \n\
         if (groups == 128 && inter == 512) {{"
    );

    if use_evict_pol {
        let _ = writeln!(
            out,
            "        const uint64_t pol = siphon_dsl::evict_first_policy();"
        );
    }

    let gw0_expr = if use_evict_pol {
        format!("{load_u4}(gw4 + lane, pol)")
    } else {
        format!("{load_u4}(gw4 + lane)")
    };
    let gw1_expr = if use_evict_pol {
        format!("{load_u4}(gw4 + lane + 32, pol)")
    } else {
        format!("{load_u4}(gw4 + lane + 32)")
    };
    let uw0_expr = if use_evict_pol {
        format!("{load_u4}(uw4 + lane, pol)")
    } else {
        format!("{load_u4}(uw4 + lane)")
    };
    let uw1_expr = if use_evict_pol {
        format!("{load_u4}(uw4 + lane + 32, pol)")
    } else {
        format!("{load_u4}(uw4 + lane + 32)")
    };

    let _ = writeln!(
        out,
        "        const int slot = w_idx >> 9;\n\
         const int n = w_idx & 511;\n\
         const int e = topk_ids[slot];\n\
         const uint64_t row_idx = static_cast<uint64_t>(e) * 512 + n;\n\
         const uint4* gw4 = reinterpret_cast<const uint4*>(gate_w + row_idx * 1024);\n\
         const uint4* uw4 = reinterpret_cast<const uint4*>(up_w + row_idx * 1024);\n\
         const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(gate_s + row_idx * 128);\n\
         const uint16_t* us2 = reinterpret_cast<const uint16_t*>(up_s + row_idx * 128);\n\
         \n\
         const uint4 gw0 = {gw0_expr};\n\
         const uint4 gw1 = {gw1_expr};\n\
         const uint4 uw0 = {uw0_expr};\n\
         const uint4 uw1 = {uw1_expr};\n\
         const uint16_t gsc0 = gs2[lane];\n\
         const uint16_t gsc1 = gs2[lane + 32];\n\
         const uint16_t usc0 = us2[lane];\n\
         const uint16_t usc1 = us2[lane + 32];\n\
         const float g_s2 = gate_s2[e];\n\
         const float u_s2 = up_s2[e];\n\
         \n\
         const int g0 = lane * 2;\n\
         const int g1 = (lane + 32) * 2;\n\
         float g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[g0 * 8], gw0.x, gw0.y),\n\
                            siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(gsc0 & 0xffu)), 0.0f);\n\
         g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[(g0 + 1) * 8], gw0.z, gw0.w),\n\
                      siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(gsc0 >> 8)), g_acc);\n\
         g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[g1 * 8], gw1.x, gw1.y),\n\
                      siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(gsc1 & 0xffu)), g_acc);\n\
         g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[(g1 + 1) * 8], gw1.z, gw1.w),\n\
                      siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(gsc1 >> 8)), g_acc);\n\
         \n\
         float u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[g0 * 8], uw0.x, uw0.y),\n\
                            siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(usc0 & 0xffu)), 0.0f);\n\
         u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[(g0 + 1) * 8], uw0.z, uw0.w),\n\
                      siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(usc0 >> 8)), u_acc);\n\
         u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[g1 * 8], uw1.x, uw1.y),\n\
                      siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(usc1 & 0xffu)), u_acc);\n\
         u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[(g1 + 1) * 8], uw1.z, uw1.w),\n\
                      siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(usc1 >> 8)), u_acc);\n\
         \n\
         g_acc = siphon_dsl::warp_reduce_sum(g_acc) * g_s2;\n\
         u_acc = siphon_dsl::warp_reduce_sum(u_acc) * u_s2;"
    );

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
        let _ = writeln!(out, "        siphon_dsl::pdl_trigger();");
    }

    let _ = writeln!(
        out,
        "        if (lane == 0) {{\n\
             const float g_bf = __bfloat162float(__float2bfloat16_rn(g_acc));\n\
             const float u_bf = __bfloat162float(__float2bfloat16_rn(u_acc));\n\
             mid[static_cast<uint64_t>(slot) * 512 + n] = __float2bfloat16_rn(siphon_dsl::siluf(g_bf) * u_bf);\n\
         }}"
    );
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "        siphon_dsl::pdl_trigger();");
    }

    let _ = writeln!(
        out,
        "        return;\n\
         }}\n\
         \n\
         const uint64_t w_row_bytes = static_cast<uint64_t>(hidden >> 1);\n\
         const uint64_t s_row_bytes = static_cast<uint64_t>(hidden >> 4);\n\
         const int slot = w_idx / inter;\n\
         const int n = w_idx - slot * inter;\n\
         const int e = topk_ids[slot];\n\
         const uint64_t row_idx = static_cast<uint64_t>(e) * inter + n;\n\
         const uint2* gw = reinterpret_cast<const uint2*>(gate_w + row_idx * w_row_bytes);\n\
         const uint8_t* gs = gate_s + row_idx * s_row_bytes;\n\
         const uint2* uw = reinterpret_cast<const uint2*>(up_w + row_idx * w_row_bytes);\n\
         const uint8_t* us = up_s + row_idx * s_row_bytes;\n\
         float g_acc = 0.0f;\n\
         float u_acc = 0.0f;\n\
         for (int grp = lane; grp < groups; grp += 32) {{\n\
             const uint32_t* xp = &x_u32[grp * 8];\n\
             const uint2 gv = siphon_dsl::load_weight_u2(gw + grp);\n\
             const uint2 uv = siphon_dsl::load_weight_u2(uw + grp);\n\
             g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(xp, gv.x, gv.y), siphon_dsl::e4m3_to_f32(gs[grp]), g_acc);\n\
             u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(xp, uv.x, uv.y), siphon_dsl::e4m3_to_f32(us[grp]), u_acc);\n\
         }}\n\
         g_acc = siphon_dsl::warp_reduce_sum(g_acc) * gate_s2[e];\n\
         u_acc = siphon_dsl::warp_reduce_sum(u_acc) * up_s2[e];"
    );
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(
        out,
        "    if (lane == 0) {{\n\
             const float g_bf = __bfloat162float(__float2bfloat16_rn(g_acc));\n\
             const float u_bf = __bfloat162float(__float2bfloat16_rn(u_acc));\n\
             mid[static_cast<uint64_t>(slot) * inter + n] = __float2bfloat16_rn(siphon_dsl::siluf(g_bf) * u_bf);\n\
         }}"
    );
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");

    [grid_x, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::MoeCombine fields directly for CUDA codegen."
)]
fn emit_moe_combine(
    out: &mut String,
    sym: &str,
    hidden: usize,
    top_k: usize,
    weight_enc: QuantEncoding,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let warps = sched.block_threads / 32;
    let rows_per_block = warps * sched.rows_per_warp;
    let grid_x = (hidden as u32).div_ceil(rows_per_block);
    let grid_y = top_k as u32;

    let w_ty = weight_enc.cuda_storage_type();
    let params = [
        ptr_param(w_ty, "w_down", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "w_scales",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "w_outer",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "__nv_bfloat16",
            "expert_in",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "int32_t",
            "expert_ids",
            ArgRole::Metadata,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "expert_weights",
            ArgRole::Metadata,
            true,
            pdl_enabled,
        ),
        ptr_param("float", "out", ArgRole::Output, false, pdl_enabled),
        "int hidden".to_owned(),
        "int intermediate".to_owned(),
        "int pdl_active".to_owned(),
    ];

    let preload = sched.preload_stages.max(1);
    let load_w = if sched.load_policy == LoadPolicy::EvictFirstL2 {
        "siphon_dsl::load_weight_evict(w_vec + idx, l2_policy)"
    } else {
        "siphon_dsl::load_weight_stream(w_vec + idx)"
    };

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}__launch_bounds__({}, {})\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        sched.block_threads,
        sched.occupancy.min_blocks_per_sm,
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kBlockThreads = {};\n\
         constexpr int kRowsPerWarp = {};\n\
         constexpr int kPreloadStages = {preload};\n\
         constexpr int kDefaultHidden = {hidden};\n\
         constexpr int kTopK = {top_k};\n\
         (void)kDefaultHidden; (void)kTopK; (void)kPreloadStages;\n\
         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
         const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
         const int row_base = (static_cast<int>(blockIdx.x) * (kBlockThreads / 32) + warp) * kRowsPerWarp;\n\
         const int slot = static_cast<int>(blockIdx.y);\n\
         const size_t row_bytes = static_cast<size_t>(intermediate) / 2;\n\
         const int vecs_per_row = static_cast<int>(row_bytes / 16);",
        sched.block_threads, sched.rows_per_warp
    );
    if sched.load_policy == LoadPolicy::EvictFirstL2 {
        let _ = writeln!(
            out,
            "    const uint64_t l2_policy = siphon_dsl::evict_first_policy();"
        );
    }
    if pdl_enabled && sched.pdl.wait_after_preload {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let _ = writeln!(
        out,
        "    const int expert_id = expert_ids[slot];\n\
         const float expert_weight = expert_weights[slot];\n\
         const __nv_bfloat16* x_slot = expert_in + static_cast<size_t>(slot) * static_cast<size_t>(intermediate);\n\
         #pragma unroll\n\
         for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
             const int row = row_base + r;\n\
             if (row >= hidden) continue;\n\
             const size_t global_row = static_cast<size_t>(expert_id) * static_cast<size_t>(hidden) + static_cast<size_t>(row);\n\
             const uint4* w_vec = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_down) + global_row * row_bytes);\n\
             float acc = 0.0f;\n\
             for (int idx = lane; idx < vecs_per_row; idx += 32) {{\n\
                 const uint4 wv = {load_w};\n\
                 const uint32_t words[4] = {{wv.x, wv.y, wv.z, wv.w}};\n\
                 const size_t sb = global_row * static_cast<size_t>(intermediate / 16) + static_cast<size_t>(idx * 2);\n\
                 const float sc0 = w_scales ? siphon_dsl::e4m3_to_f32(w_scales[sb]) : 1.0f;\n\
                 const float sc1 = w_scales ? siphon_dsl::e4m3_to_f32(w_scales[sb + 1]) : 1.0f;\n\
                 __half2 g0 = __float2half2_rn(0.0f);\n\
                 __half2 g1 = __float2half2_rn(0.0f);\n\
                 #pragma unroll\n\
                 for (int wi = 0; wi < 4; ++wi) {{\n\
                     const uint32_t wd = words[wi];\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < 4; ++bi) {{\n\
                         const int c = idx * 32 + wi * 8 + bi * 2;\n\
                         const __half2 wh = siphon_dsl::e2m1x2_to_half2((wd >> (bi * 8)) & 0xffu);\n\
                         const __half2 xh = __floats2half2_rn(__bfloat162float(x_slot[c]), __bfloat162float(x_slot[c + 1]));\n\
                         if (wi < 2) g0 = __hfma2(wh, xh, g0); else g1 = __hfma2(wh, xh, g1);\n\
                     }}\n\
                 }}\n\
                 acc = fmaf(sc0, __low2float(g0) + __high2float(g0), acc);\n\
                 acc = fmaf(sc1, __low2float(g1) + __high2float(g1), acc);\n\
             }}\n\
             float val = siphon_dsl::warp_reduce_sum(acc);\n\
             const float outer_scale = w_outer ? w_outer[global_row] : 1.0f;\n\
             if (lane == 0) {{"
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
        indent: "                ",
    };
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "            }}\n        }}");

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");
    [grid_x, grid_y, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::AttentionDecode fields directly for CUDA codegen."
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
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let kv_ty = kv_enc.cuda_storage_type();

    let params = [
        ptr_param(
            "__nv_bfloat16",
            "q",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(kv_ty, "k_cache", ArgRole::State, true, pdl_enabled),
        ptr_param(kv_ty, "v_cache", ArgRole::State, true, pdl_enabled),
        ptr_param("float", "kv_scales", ArgRole::State, true, pdl_enabled),
        ptr_param("float", "out_partial", ArgRole::Output, false, pdl_enabled),
        ptr_param("float", "lse_partial", ArgRole::Scratch, false, pdl_enabled),
        "int seq_len".to_owned(),
        "float inv_sqrt_d".to_owned(),
        "int pdl_active".to_owned(),
    ];

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}__launch_bounds__({}, {})\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        sched.block_threads,
        sched.occupancy.min_blocks_per_sm,
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kHeadDim = {head_dim};\n\
         constexpr int kNumQHeads = {num_q_heads};\n\
         constexpr int kNumKvHeads = {num_kv_heads};\n\
         constexpr int kGqaRatio = kNumQHeads / kNumKvHeads;\n\
         constexpr int kSplitKv = {split_kv};\n\
         const int q_head = static_cast<int>(blockIdx.x);\n\
         const int split_id = static_cast<int>(blockIdx.z);\n\
         const int kv_head = q_head / kGqaRatio;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int lane = tid & 31;\n\
         (void)kSplitKv;"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let _ = writeln!(
        out,
        "    extern __shared__ float q_smem[];\n\
         for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
             q_smem[d] = __bfloat162float(q[q_head * kHeadDim + d]);\n\
         }}\n\
         __syncthreads();\n\
         const int tok_begin = (seq_len * split_id) / static_cast<int>(gridDim.z);\n\
         const int tok_end = (seq_len * (split_id + 1)) / static_cast<int>(gridDim.z);\n\
         float m_i = -1.0e30f;\n\
         float l_i = 0.0f;\n\
         float acc_o = 0.0f;\n\
         const int my_d = tid;\n\
         for (int t = tok_begin; t < tok_end; ++t) {{\n\
             const size_t kv_base = (static_cast<size_t>(t) * kNumKvHeads + static_cast<size_t>(kv_head)) * kHeadDim;\n\
             const float k_sc = kv_scales ? kv_scales[t * kNumKvHeads + kv_head] : 1.0f;\n\
             float qk = 0.0f;\n\
             for (int d = lane; d < kHeadDim; d += 32) {{\n\
                 qk = fmaf(q_smem[d], siphon_dsl::load_act_f32(k_cache, static_cast<int>(kv_base) + d) * k_sc, qk);\n\
             }}\n\
             qk = siphon_dsl::warp_reduce_sum(qk) * inv_sqrt_d;\n\
             const float m_new = fmaxf(m_i, qk);\n\
             const float alpha = __expf(m_i - m_new);\n\
             const float p = __expf(qk - m_new);\n\
             l_i = l_i * alpha + p;\n\
             if (my_d < kHeadDim) {{\n\
                 const float vv = siphon_dsl::load_act_f32(v_cache, static_cast<int>(kv_base) + my_d) * k_sc;\n\
                 acc_o = acc_o * alpha + p * vv;\n\
             }}\n\
             m_i = m_new;\n\
         }}\n\
         if (my_d < kHeadDim) {{\n\
             const int out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + my_d;\n\
             float val = (l_i > 0.0f) ? (acc_o / l_i) : 0.0f;"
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
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(
        out,
        "    }}\n\
         if (tid == 0) {{\n\
             lse_partial[split_id * kNumQHeads + q_head] = m_i + logf(fmaxf(l_i, 1.0e-30f));\n\
         }}\n\
         }}"
    );

    [num_q_heads as u32, 1, split_kv as u32]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::RecurrentGdnStep fields directly for CUDA codegen."
)]
fn emit_recurrent_gdn(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_heads: usize,
    state_enc: QuantEncoding,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let st_ty = state_enc.cuda_storage_type();

    let params = [
        ptr_param(
            "__nv_bfloat16",
            "q",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "__nv_bfloat16",
            "k",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "__nv_bfloat16",
            "v",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "alpha_gate",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "beta_gate",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(st_ty, "state", ArgRole::State, false, pdl_enabled),
        ptr_param("float", "out", ArgRole::Output, false, pdl_enabled),
        "int pdl_active".to_owned(),
    ];

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}__launch_bounds__({}, {})\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        sched.block_threads,
        sched.occupancy.min_blocks_per_sm,
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kHeadDim = {head_dim};\n\
         constexpr int kNumHeads = {num_heads};\n\
         const int h = static_cast<int>(blockIdx.x);\n\
         if (h >= kNumHeads) return;\n\
         const int tid = static_cast<int>(threadIdx.x);"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let state_store = match state_enc {
        QuantEncoding::Bf16 => "__float2bfloat16_rn(s_new)",
        QuantEncoding::F16 => "__float2half_rn(s_new)",
        _ => "s_new",
    };

    let _ = writeln!(
        out,
        "    extern __shared__ float smem_kv[];\n\
         float* k_smem = smem_kv;\n\
         float* q_smem = smem_kv + kHeadDim;\n\
         for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
             k_smem[d] = __bfloat162float(k[h * kHeadDim + d]);\n\
             q_smem[d] = __bfloat162float(q[h * kHeadDim + d]);\n\
         }}\n\
         __syncthreads();\n\
         const float alpha = alpha_gate[h];\n\
         const float beta = beta_gate[h];\n\
         for (int row = tid; row < kHeadDim; row += static_cast<int>(blockDim.x)) {{\n\
             const int s_base = (h * kHeadDim + row) * kHeadDim;\n\
             float pred = 0.0f;\n\
             for (int col = 0; col < kHeadDim; ++col) {{\n\
                 pred = fmaf(siphon_dsl::load_act_f32(state, s_base + col), k_smem[col], pred);\n\
             }}\n\
             const float delta = beta * (__bfloat162float(v[h * kHeadDim + row]) - pred);\n\
             float val = 0.0f;\n\
             for (int col = 0; col < kHeadDim; ++col) {{\n\
                 const float s_old = siphon_dsl::load_act_f32(state, s_base + col);\n\
                 const float s_new = fmaf(delta, k_smem[col], alpha * s_old);\n\
                 state[s_base + col] = {state_store};\n\
                 val = fmaf(s_new, q_smem[col], val);\n\
             }}\n\
             const int out_idx = h * kHeadDim + row;"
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
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");

    [num_heads as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked CustomKernelOp context cleanly into CUDA codegen."
)]
fn emit_custom_cuda(
    out: &mut String,
    sym: &str,
    custom: &CustomKernelOp,
    program: &KernelProgram,
    arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> anyhow::Result<[u32; 3]> {
    let Some(InlineTarget::CudaPtx {
        min_sm,
        includes,
        helper_code,
        body_code,
        uses_pdl,
    }) = custom.resolve_target(arch)
    else {
        anyhow::bail!(
            "CustomKernelOp {} missing CudaPtx target for {arch}",
            custom.op_name
        );
    };

    let sched = &program.schedule;
    let effective_pdl = !is_sm89 && (pdl_enabled || *uses_pdl);

    for inc in includes {
        let trimmed = inc.trim();
        if trimmed.starts_with('<') || trimmed.starts_with('"') {
            let _ = writeln!(out, "#include {trimmed}");
        } else {
            let _ = writeln!(out, "#include \"{trimmed}\"");
        }
    }

    if !custom.doc.is_empty() {
        let _ = writeln!(
            out,
            "\n// CustomKernelOp: {} (min_sm={min_sm})",
            custom.op_name
        );
        for line in custom.doc.lines() {
            let _ = writeln!(out, "// {line}");
        }
    }

    if !helper_code.trim().is_empty() {
        let _ = writeln!(out, "\n{helper_code}");
    }

    let mut params: Vec<String> = custom
        .args
        .iter()
        .map(|arg| {
            ptr_param(
                arg.encoding.cuda_storage_type(),
                &arg.name,
                arg.role,
                arg.read_only,
                effective_pdl,
            )
        })
        .collect();
    for (ty, name) in &custom.scalar_params {
        params.push(format!("{ty} {name}"));
    }

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}__launch_bounds__({}, {})\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        sched.block_threads,
        sched.occupancy.min_blocks_per_sm,
        params.join(",\n    ")
    );

    let has_manual_pdl_wait = body_code.contains("pdl_wait");
    let has_pdl_active_param = custom.scalar_params.iter().any(|(_, n)| n == "pdl_active");
    if effective_pdl && !has_manual_pdl_wait {
        if has_pdl_active_param {
            let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
        } else {
            let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
        }
    }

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
        let epilogue_code = emit_cuda_epilogue(&program.epilogue, &epilogue_ctx);
        let spliced = body_code.replace("// @EPILOGUE", epilogue_code.trim_end());
        let _ = writeln!(out, "{spliced}");
    } else {
        let _ = writeln!(out, "{body_code}");
    }

    let has_manual_pdl_trigger = body_code.contains("pdl_trigger");
    if effective_pdl && !has_manual_pdl_trigger && !matches!(sched.pdl.trigger, PdlTrigger::None) {
        if has_pdl_active_param {
            let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_trigger(); }}");
        } else {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
    }

    let _ = writeln!(out, "}}");
    Ok(custom.grid_expr)
}

fn emit_standalone_harness(out: &mut String, sym: &str) {
    let _ = writeln!(
        out,
        "\n#ifdef SIPHON_DSL_STANDALONE\n\
         #include <cstdio>\n\
         int main() {{\n\
             std::printf(\"siphon-dsl kernel symbol: {sym}\\n\");\n\
             return 0;\n\
         }}\n\
         #endif"
    );
}
