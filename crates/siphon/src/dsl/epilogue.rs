//! Composable epilogue algebra lowered inline across CUDA, Metal, Vulkan, and CPU SIMD.
//!
//! Each [`EpilogueOp`] transforms a register accumulator (`val`) before the final store,
//! enabling arbitrary fusion of outer dequantization scales, residual adds, biases,
//! activations (`SiLU`, `SwiGLU`, `GELU`), output quantization (`MXFP8`, `FP8`, `BF16`,
//! `F16`, `NVFP4`), MoE weighted scatter-add, and split-K atomic accumulation.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::dsl::spec::QuantEncoding;

/// Post-accumulation epilogue operation lowered inline before storing results.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum EpilogueOp {
    /// Multiply accumulator by a per-row / per-tensor F32 outer scale (`val *= outer_scale`).
    ScaleOuter,
    /// Add residual tensor element (`val += residual[idx]`).
    AddResidual,
    /// Add per-channel bias (`val += bias[idx]`).
    BiasAdd,
    /// Apply SiLU activation (`val = val / (1 + exp(-val))`).
    Silu,
    /// Apply SwiGLU activation combining `gate_val` and `val` (`val = silu(gate_val) * val`).
    SiluMulGate,
    /// Apply approximate tanh GELU activation.
    Gelu,
    /// Quantize output value/block to the target [`QuantEncoding`] before storing.
    QuantizeOut(QuantEncoding),
    /// Multiply by routing weight and scatter-add into destination hidden tensor.
    WeightedScatterAdd,
    /// Accumulate partial split-K output atomically into the destination tensor.
    SplitKAtomicAdd,
    /// Clamp accumulator into `[min, max]`.
    Clamp {
        /// Lower bound.
        min: f32,
        /// Upper bound.
        max: f32,
    },
}

/// Inspects an epilogue slice to determine auxiliary buffers and store semantics needed by lowerers.
#[expect(
    clippy::struct_excessive_bools,
    reason = "Flat summary flags representing orthogonal epilogue buffer requirements."
)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EpilogueRequirements {
    /// Needs per-row/tensor F32 `outer_scale` pointer.
    pub needs_outer_scale: bool,
    /// Needs `residual` activation input pointer.
    pub needs_residual: bool,
    /// Needs `bias` read-only weight pointer.
    pub needs_bias: bool,
    /// Needs `gate_val` dual accumulator (`SwiGluFused`).
    pub needs_gate: bool,
    /// Uses weighted scatter-add store (`expert_weight`).
    pub weighted_scatter_add: bool,
    /// Uses split-K atomic accumulation store.
    pub split_k_atomic_add: bool,
    /// Explicit output quantization target, if present.
    pub quantize_out: Option<QuantEncoding>,
}

impl EpilogueRequirements {
    /// Summarizes all requirements of an ordered epilogue chain.
    #[must_use]
    pub fn analyze(ops: &[EpilogueOp]) -> Self {
        let mut req = Self::default();
        for op in ops {
            match *op {
                EpilogueOp::ScaleOuter => req.needs_outer_scale = true,
                EpilogueOp::AddResidual => req.needs_residual = true,
                EpilogueOp::BiasAdd => req.needs_bias = true,
                EpilogueOp::SiluMulGate => req.needs_gate = true,
                EpilogueOp::WeightedScatterAdd => req.weighted_scatter_add = true,
                EpilogueOp::SplitKAtomicAdd => req.split_k_atomic_add = true,
                EpilogueOp::QuantizeOut(enc) => req.quantize_out = Some(enc),
                EpilogueOp::Silu | EpilogueOp::Gelu | EpilogueOp::Clamp { .. } => {}
            }
        }
        req
    }
}

/// Naming context for inline epilogue code generation.
#[derive(Clone, Copy, Debug)]
pub struct EpilogueContext<'a> {
    /// Accumulator variable name (F32 scalar, e.g. `"val"`).
    pub acc: &'a str,
    /// Companion gate accumulator name when [`EpilogueOp::SiluMulGate`] is present.
    pub gate: &'a str,
    /// Outer scale expression (e.g. `"outer_scale"`).
    pub outer_scale: &'a str,
    /// Residual element load expression (e.g. `"load_f32(residual, out_idx)"`).
    pub residual_expr: &'a str,
    /// Bias element load expression (e.g. `"bias[out_idx]"`).
    pub bias_expr: &'a str,
    /// Expert routing weight expression (e.g. `"expert_weight"`).
    pub scatter_weight: &'a str,
    /// Output buffer identifier (e.g. `"out"`).
    pub out_buf: &'a str,
    /// Output scale buffer identifier for block-quantized [`EpilogueOp::QuantizeOut`].
    pub out_scale_buf: &'a str,
    /// Linear destination index expression (e.g. `"out_idx"`).
    pub out_idx: &'a str,
    /// Default output tensor encoding when no `QuantizeOut` overrides it.
    pub default_out_enc: QuantEncoding,
    /// Indentation prefix prepended to every emitted statement.
    pub indent: &'a str,
}

/// Lowers an ordered `&[EpilogueOp]` into inline CUDA C++ statements, including the final store.
#[must_use]
pub fn emit_cuda_epilogue(ops: &[EpilogueOp], ctx: &EpilogueContext<'_>) -> String {
    let mut out = String::new();
    let ind = ctx.indent;
    let acc = ctx.acc;
    let mut stored = false;
    let mut target_enc = ctx.default_out_enc;

    for op in ops {
        match *op {
            EpilogueOp::ScaleOuter => {
                let _ = writeln!(out, "{ind}{acc} *= {};", ctx.outer_scale);
            }
            EpilogueOp::AddResidual => {
                let _ = writeln!(out, "{ind}{acc} += {};", ctx.residual_expr);
            }
            EpilogueOp::BiasAdd => {
                let _ = writeln!(out, "{ind}{acc} += {};", ctx.bias_expr);
            }
            EpilogueOp::Silu => {
                let _ = writeln!(out, "{ind}{acc} = {acc} / (1.0f + __expf(-{acc}));");
            }
            EpilogueOp::SiluMulGate => {
                let g = ctx.gate;
                let _ = writeln!(out, "{ind}{acc} = ({g} / (1.0f + __expf(-{g}))) * {acc};");
            }
            EpilogueOp::Gelu => {
                let _ = writeln!(
                    out,
                    "{ind}{acc} = 0.5f * {acc} * (1.0f + tanhf(0.7978845608f * ({acc} + 0.044715f * {acc} * {acc} * {acc})));"
                );
            }
            EpilogueOp::Clamp { min, max } => {
                let _ = writeln!(
                    out,
                    "{ind}{acc} = fminf(fmaxf({acc}, {min:.8}f), {max:.8}f);"
                );
            }
            EpilogueOp::QuantizeOut(enc) => {
                target_enc = enc;
                emit_cuda_quantize_store(&mut out, enc, ctx);
                stored = true;
            }
            EpilogueOp::WeightedScatterAdd => {
                let _ = writeln!(
                    out,
                    "{ind}atomicAdd(&{}[{}], {acc} * {});",
                    ctx.out_buf, ctx.out_idx, ctx.scatter_weight
                );
                stored = true;
            }
            EpilogueOp::SplitKAtomicAdd => {
                let _ = writeln!(
                    out,
                    "{ind}atomicAdd(&{}[{}], {acc});",
                    ctx.out_buf, ctx.out_idx
                );
                stored = true;
            }
        }
    }

    if !stored {
        emit_cuda_plain_store(&mut out, target_enc, ctx);
    }
    out
}

fn emit_cuda_plain_store(out: &mut String, enc: QuantEncoding, ctx: &EpilogueContext<'_>) {
    let ind = ctx.indent;
    let buf = ctx.out_buf;
    let idx = ctx.out_idx;
    let acc = ctx.acc;
    match enc {
        QuantEncoding::F32 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = {acc};");
        }
        QuantEncoding::Bf16 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = __float2bfloat16_rn({acc});");
        }
        QuantEncoding::F16 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = __float2half_rn({acc});");
        }
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
            let _ = writeln!(
                out,
                "{ind}{buf}[{idx}] = siphon_dsl::f32_to_fp8_e4m3_bits({acc});"
            );
        }
        QuantEncoding::Nvfp4 | QuantEncoding::Int4G32 | QuantEncoding::Int4G64 => {
            let _ = writeln!(
                out,
                "{ind}{buf}[{idx}] = siphon_dsl::f32_to_e2m1_nibble({acc});"
            );
        }
        QuantEncoding::I32 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = static_cast<int32_t>({acc});");
        }
        QuantEncoding::U32 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = static_cast<uint32_t>({acc});");
        }
    }
}

fn emit_cuda_quantize_store(out: &mut String, enc: QuantEncoding, ctx: &EpilogueContext<'_>) {
    let ind = ctx.indent;
    let acc = ctx.acc;
    let buf = ctx.out_buf;
    let sbuf = ctx.out_scale_buf;
    let idx = ctx.out_idx;
    match enc {
        QuantEncoding::Mxfp8 => {
            // 32-lane warp block MXFP8 quantization (UE8M0 power-of-two scale per 32 elements + E4M3 payload).
            let _ = writeln!(out, "{ind}{{");
            let _ = writeln!(out, "{ind}    float blk_amax = fabsf({acc});");
            let _ = writeln!(out, "{ind}    #pragma unroll");
            let _ = writeln!(out, "{ind}    for (int off = 16; off >= 1; off >>= 1) {{");
            let _ = writeln!(
                out,
                "{ind}        blk_amax = fmaxf(blk_amax, __shfl_xor_sync(0xffffffffu, blk_amax, off));"
            );
            let _ = writeln!(out, "{ind}    }}");
            let _ = writeln!(
                out,
                "{ind}    uint8_t ue8m0 = siphon_dsl::amax_to_ue8m0(blk_amax);"
            );
            let _ = writeln!(
                out,
                "{ind}    float inv_scale = 1.0f / siphon_dsl::ue8m0_to_f32(ue8m0);"
            );
            let _ = writeln!(
                out,
                "{ind}    {buf}[{idx}] = siphon_dsl::f32_to_fp8_e4m3_bits({acc} * inv_scale);"
            );
            let _ = writeln!(out, "{ind}    if ((({idx}) & 31) == 0) {{");
            let _ = writeln!(out, "{ind}        {sbuf}[({idx}) >> 5] = ue8m0;");
            let _ = writeln!(out, "{ind}    }}");
            let _ = writeln!(out, "{ind}}}");
        }
        other => emit_cuda_plain_store(out, other, ctx),
    }
}

/// Lowers an ordered `&[EpilogueOp]` into inline Metal Shading Language (MSL 3.x) statements.
#[must_use]
pub fn emit_metal_epilogue(ops: &[EpilogueOp], ctx: &EpilogueContext<'_>) -> String {
    let mut out = String::new();
    let ind = ctx.indent;
    let acc = ctx.acc;
    let mut stored = false;
    let mut target_enc = ctx.default_out_enc;

    for op in ops {
        match *op {
            EpilogueOp::ScaleOuter => {
                let _ = writeln!(out, "{ind}{acc} *= {};", ctx.outer_scale);
            }
            EpilogueOp::AddResidual => {
                let _ = writeln!(out, "{ind}{acc} += {};", ctx.residual_expr);
            }
            EpilogueOp::BiasAdd => {
                let _ = writeln!(out, "{ind}{acc} += {};", ctx.bias_expr);
            }
            EpilogueOp::Silu => {
                let _ = writeln!(out, "{ind}{acc} = {acc} / (1.0f + exp(-{acc}));");
            }
            EpilogueOp::SiluMulGate => {
                let g = ctx.gate;
                let _ = writeln!(out, "{ind}{acc} = ({g} / (1.0f + exp(-{g}))) * {acc};");
            }
            EpilogueOp::Gelu => {
                let _ = writeln!(
                    out,
                    "{ind}{acc} = 0.5f * {acc} * (1.0f + tanh(0.7978845608f * ({acc} + 0.044715f * {acc} * {acc} * {acc})));"
                );
            }
            EpilogueOp::Clamp { min, max } => {
                let _ = writeln!(out, "{ind}{acc} = clamp({acc}, {min:.8}f, {max:.8}f);");
            }
            EpilogueOp::QuantizeOut(enc) => {
                target_enc = enc;
                emit_metal_quantize_store(&mut out, enc, ctx);
                stored = true;
            }
            EpilogueOp::WeightedScatterAdd => {
                let _ = writeln!(
                    out,
                    "{ind}{}[{}] += {acc} * {};",
                    ctx.out_buf, ctx.out_idx, ctx.scatter_weight
                );
                stored = true;
            }
            EpilogueOp::SplitKAtomicAdd => {
                let _ = writeln!(out, "{ind}{}[{}] += {acc};", ctx.out_buf, ctx.out_idx);
                stored = true;
            }
        }
    }

    if !stored {
        emit_metal_plain_store(&mut out, target_enc, ctx);
    }
    out
}

fn emit_metal_plain_store(out: &mut String, enc: QuantEncoding, ctx: &EpilogueContext<'_>) {
    let ind = ctx.indent;
    let buf = ctx.out_buf;
    let idx = ctx.out_idx;
    let acc = ctx.acc;
    match enc {
        QuantEncoding::F32 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = {acc};");
        }
        QuantEncoding::Bf16 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = bfloat({acc});");
        }
        QuantEncoding::F16 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = half({acc});");
        }
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = f32_to_fp8_e4m3_bits({acc});");
        }
        QuantEncoding::Nvfp4 | QuantEncoding::Int4G32 | QuantEncoding::Int4G64 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = f32_to_e2m1_nibble({acc});");
        }
        QuantEncoding::I32 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = int({acc});");
        }
        QuantEncoding::U32 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = uint({acc});");
        }
    }
}

fn emit_metal_quantize_store(out: &mut String, enc: QuantEncoding, ctx: &EpilogueContext<'_>) {
    let ind = ctx.indent;
    let acc = ctx.acc;
    let buf = ctx.out_buf;
    let sbuf = ctx.out_scale_buf;
    let idx = ctx.out_idx;
    match enc {
        QuantEncoding::Mxfp8 => {
            let _ = writeln!(out, "{ind}{{");
            let _ = writeln!(out, "{ind}    float blk_amax = simd_max(abs({acc}));");
            let _ = writeln!(out, "{ind}    uchar ue8m0 = amax_to_ue8m0(blk_amax);");
            let _ = writeln!(
                out,
                "{ind}    float inv_scale = 1.0f / ue8m0_to_f32(ue8m0);"
            );
            let _ = writeln!(
                out,
                "{ind}    {buf}[{idx}] = f32_to_fp8_e4m3_bits({acc} * inv_scale);"
            );
            let _ = writeln!(out, "{ind}    if ((({idx}) & 31u) == 0u) {{");
            let _ = writeln!(out, "{ind}        {sbuf}[({idx}) >> 5] = ue8m0;");
            let _ = writeln!(out, "{ind}    }}");
            let _ = writeln!(out, "{ind}}}");
        }
        other => emit_metal_plain_store(out, other, ctx),
    }
}

/// Lowers an ordered `&[EpilogueOp]` into inline Vulkan GLSL 4.60 statements.
#[must_use]
pub fn emit_vulkan_epilogue(ops: &[EpilogueOp], ctx: &EpilogueContext<'_>) -> String {
    let mut out = String::new();
    let ind = ctx.indent;
    let acc = ctx.acc;
    let mut stored = false;
    let mut target_enc = ctx.default_out_enc;

    for op in ops {
        match *op {
            EpilogueOp::ScaleOuter => {
                let _ = writeln!(out, "{ind}{acc} *= {};", ctx.outer_scale);
            }
            EpilogueOp::AddResidual => {
                let _ = writeln!(out, "{ind}{acc} += {};", ctx.residual_expr);
            }
            EpilogueOp::BiasAdd => {
                let _ = writeln!(out, "{ind}{acc} += {};", ctx.bias_expr);
            }
            EpilogueOp::Silu => {
                let _ = writeln!(out, "{ind}{acc} = {acc} / (1.0 + exp(-{acc}));");
            }
            EpilogueOp::SiluMulGate => {
                let g = ctx.gate;
                let _ = writeln!(out, "{ind}{acc} = ({g} / (1.0 + exp(-{g}))) * {acc};");
            }
            EpilogueOp::Gelu => {
                let _ = writeln!(
                    out,
                    "{ind}{acc} = 0.5 * {acc} * (1.0 + tanh(0.7978845608 * ({acc} + 0.044715 * {acc} * {acc} * {acc})));"
                );
            }
            EpilogueOp::Clamp { min, max } => {
                let _ = writeln!(out, "{ind}{acc} = clamp({acc}, {min:.8}, {max:.8});");
            }
            EpilogueOp::QuantizeOut(enc) => {
                target_enc = enc;
                emit_vulkan_quantize_store(&mut out, enc, ctx);
                stored = true;
            }
            EpilogueOp::WeightedScatterAdd => {
                let _ = writeln!(
                    out,
                    "{ind}{}[{}] = {}[{}] + {acc} * {};",
                    ctx.out_buf, ctx.out_idx, ctx.out_buf, ctx.out_idx, ctx.scatter_weight
                );
                stored = true;
            }
            EpilogueOp::SplitKAtomicAdd => {
                let _ = writeln!(
                    out,
                    "{ind}{}[{}] = {}[{}] + {acc};",
                    ctx.out_buf, ctx.out_idx, ctx.out_buf, ctx.out_idx
                );
                stored = true;
            }
        }
    }

    if !stored {
        emit_vulkan_plain_store(&mut out, target_enc, ctx);
    }
    out
}

fn emit_vulkan_plain_store(out: &mut String, enc: QuantEncoding, ctx: &EpilogueContext<'_>) {
    let ind = ctx.indent;
    let buf = ctx.out_buf;
    let idx = ctx.out_idx;
    let acc = ctx.acc;
    match enc {
        QuantEncoding::F32 | QuantEncoding::Bf16 | QuantEncoding::F16 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = {acc};");
        }
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = f32_to_fp8_e4m3_bits({acc});");
        }
        QuantEncoding::Nvfp4 | QuantEncoding::Int4G32 | QuantEncoding::Int4G64 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = f32_to_e2m1_nibble({acc});");
        }
        QuantEncoding::I32 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = int({acc});");
        }
        QuantEncoding::U32 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = uint({acc});");
        }
    }
}

fn emit_vulkan_quantize_store(out: &mut String, enc: QuantEncoding, ctx: &EpilogueContext<'_>) {
    let ind = ctx.indent;
    let acc = ctx.acc;
    let buf = ctx.out_buf;
    let sbuf = ctx.out_scale_buf;
    let idx = ctx.out_idx;
    match enc {
        QuantEncoding::Mxfp8 => {
            let _ = writeln!(out, "{ind}{{");
            let _ = writeln!(out, "{ind}    float blk_amax = subgroupMax(abs({acc}));");
            let _ = writeln!(out, "{ind}    uint ue8m0 = amax_to_ue8m0(blk_amax);");
            let _ = writeln!(out, "{ind}    float inv_scale = 1.0 / ue8m0_to_f32(ue8m0);");
            let _ = writeln!(
                out,
                "{ind}    {buf}[{idx}] = f32_to_fp8_e4m3_bits({acc} * inv_scale);"
            );
            let _ = writeln!(out, "{ind}    if ((({idx}) & 31u) == 0u) {{");
            let _ = writeln!(out, "{ind}        {sbuf}[({idx}) >> 5u] = ue8m0;");
            let _ = writeln!(out, "{ind}    }}");
            let _ = writeln!(out, "{ind}}}");
        }
        other => emit_vulkan_plain_store(out, other, ctx),
    }
}

/// Lowers an ordered `&[EpilogueOp]` into inline C++20 host SIMD scalar-tail statements.
#[must_use]
pub fn emit_cpu_epilogue(ops: &[EpilogueOp], ctx: &EpilogueContext<'_>) -> String {
    let mut out = String::new();
    let ind = ctx.indent;
    let acc = ctx.acc;
    let mut stored = false;
    let mut target_enc = ctx.default_out_enc;

    for op in ops {
        match *op {
            EpilogueOp::ScaleOuter => {
                let _ = writeln!(out, "{ind}{acc} *= {};", ctx.outer_scale);
            }
            EpilogueOp::AddResidual => {
                let _ = writeln!(out, "{ind}{acc} += {};", ctx.residual_expr);
            }
            EpilogueOp::BiasAdd => {
                let _ = writeln!(out, "{ind}{acc} += {};", ctx.bias_expr);
            }
            EpilogueOp::Silu => {
                let _ = writeln!(out, "{ind}{acc} = {acc} / (1.0f + std::exp(-{acc}));");
            }
            EpilogueOp::SiluMulGate => {
                let g = ctx.gate;
                let _ = writeln!(out, "{ind}{acc} = ({g} / (1.0f + std::exp(-{g}))) * {acc};");
            }
            EpilogueOp::Gelu => {
                let _ = writeln!(
                    out,
                    "{ind}{acc} = 0.5f * {acc} * (1.0f + std::tanh(0.7978845608f * ({acc} + 0.044715f * {acc} * {acc} * {acc})));"
                );
            }
            EpilogueOp::Clamp { min, max } => {
                let _ = writeln!(
                    out,
                    "{ind}{acc} = std::min(std::max({acc}, {min:.8}f), {max:.8}f);"
                );
            }
            EpilogueOp::QuantizeOut(enc) => {
                target_enc = enc;
                emit_cpu_quantize_store(&mut out, enc, ctx);
                stored = true;
            }
            EpilogueOp::WeightedScatterAdd => {
                let _ = writeln!(
                    out,
                    "{ind}{}[{}] += {acc} * {};",
                    ctx.out_buf, ctx.out_idx, ctx.scatter_weight
                );
                stored = true;
            }
            EpilogueOp::SplitKAtomicAdd => {
                let _ = writeln!(out, "{ind}{}[{}] += {acc};", ctx.out_buf, ctx.out_idx);
                stored = true;
            }
        }
    }

    if !stored {
        emit_cpu_plain_store(&mut out, target_enc, ctx);
    }
    out
}

fn emit_cpu_plain_store(out: &mut String, enc: QuantEncoding, ctx: &EpilogueContext<'_>) {
    let ind = ctx.indent;
    let buf = ctx.out_buf;
    let idx = ctx.out_idx;
    let acc = ctx.acc;
    match enc {
        QuantEncoding::F32 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = {acc};");
        }
        QuantEncoding::Bf16 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = f32_to_bf16_bits({acc});");
        }
        QuantEncoding::F16 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = f32_to_f16_bits({acc});");
        }
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = f32_to_fp8_e4m3_bits({acc});");
        }
        QuantEncoding::Nvfp4 | QuantEncoding::Int4G32 | QuantEncoding::Int4G64 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = f32_to_e2m1_nibble({acc});");
        }
        QuantEncoding::I32 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = static_cast<int32_t>({acc});");
        }
        QuantEncoding::U32 => {
            let _ = writeln!(out, "{ind}{buf}[{idx}] = static_cast<uint32_t>({acc});");
        }
    }
}

fn emit_cpu_quantize_store(out: &mut String, enc: QuantEncoding, ctx: &EpilogueContext<'_>) {
    let ind = ctx.indent;
    let acc = ctx.acc;
    let buf = ctx.out_buf;
    let sbuf = ctx.out_scale_buf;
    let idx = ctx.out_idx;
    match enc {
        QuantEncoding::Mxfp8 => {
            let _ = writeln!(
                out,
                "{ind}{buf}[{idx}] = f32_to_fp8_e4m3_bits({acc} * inv_block_scale);"
            );
            let _ = writeln!(out, "{ind}if ((({idx}) & 31u) == 0u) {{");
            let _ = writeln!(out, "{ind}    {sbuf}[({idx}) >> 5u] = block_ue8m0;");
            let _ = writeln!(out, "{ind}}}");
        }
        other => emit_cpu_plain_store(out, other, ctx),
    }
}
