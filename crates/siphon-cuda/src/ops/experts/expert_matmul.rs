//! Grouped expert products, activation quantization, and launches for `expert_matmul.cu`.

use std::sync::Arc;

use anyhow::{Context as _, bail, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr as _,
    LaunchConfig, PushKernelArg as _, sys::CUfunction_attribute,
};
use half::{bf16, f16};

use crate::{
    gpu::{Cubins, DeviceIn, DeviceOut, TensorMap, cubin, encode_tma_2d},
    ops::set_max_dynamic_smem,
};

use super::{
    ExpertFormat, ExpertScratch, ExpertWeights, Experts, FP8_GEMM_THREADS, GEMM_COLUMNS,
    GEMM_K_MULTIPLE, GEMM_PAIRS, GEMM_THREADS, GROUP_THREADS, Grouping, QUANTIZED_PAIRS, Quantized,
    QuantizedRows, RowFormat, SLOTS, Shape, max_tiles_for, stream_id,
};

#[derive(Debug)]
pub(super) struct ExpertMatmul {
    group: CudaFunction,
    /// `expert_gemm_*` for NVFP4, MXFP8, NVFP4-s4, and MXFP6, each plain and with SwiGLU.
    gemm: [[CudaFunction; 2]; 4],
    /// `expert_gemm_*_combine` for NVFP4, MXFP8, NVFP4-s4, and MXFP6: fused weighted combine.
    gemm_combine: [CudaFunction; 4],
    /// `expert_gemm_q_nvfp4[_swiglu]`: NVFP4 weights with quantized NVFP4 activations (`sm_120a`).
    #[cfg(not(sm89))]
    gemm_q_nvfp4: [CudaFunction; 2],
    /// `expert_gemm_q_mxfp8[_swiglu]`: MXFP8 weights with quantized FP8 activations.
    gemm_q_mxfp8: [CudaFunction; 2],
    /// `expert_gemm_q_nvfp4_combine`: NVFP4 quantized `w2` with fused F32 combine (`sm_120a`).
    #[cfg(not(sm89))]
    gemm_q_nvfp4_combine: CudaFunction,
    /// `expert_gemm_q_mxfp8_combine`: MXFP8 quantized `w2` with fused F32 combine.
    gemm_q_mxfp8_combine: CudaFunction,
    /// `expert_gemm_q_nvfp4_combine_f16`: NVFP4 quantized `w2` with fused FP16 combine (`sm_120a`).
    #[cfg(not(sm89))]
    gemm_q_nvfp4_combine_f16: CudaFunction,
    /// `expert_gemm_q_mxfp8_combine_f16`: MXFP8 quantized `w2` with fused FP16 combine.
    gemm_q_mxfp8_combine_f16: CudaFunction,
    /// `expert_gemm_q_mxfp6[_swiglu]`: MXFP6 weights with FP8 activations.
    gemm_q_mxfp6: [CudaFunction; 2],
    /// `expert_gemm_q_mxfp6_combine`: quantized MXFP6 `w2` with fused weighted combine.
    gemm_q_mxfp6_combine: CudaFunction,
    /// `expert_gemm_q_nvfp4_swiglu_q`: NVFP4 quantized SwiGLU output (`sm_120a`).
    #[cfg(not(sm89))]
    gemm_swiglu_quant_nvfp4: CudaFunction,
    /// `expert_gemm_q_mxfp8_swiglu_q`: MXFP8 quantized SwiGLU output.
    gemm_swiglu_quant_mxfp8: CudaFunction,
    /// `expert_gemm_q8_nvfp4` (0 = 8-bit scales, 1 = 4-bit scales), plain and SwiGLU epilogue.
    gemm_q8: [[CudaFunction; 2]; 2],
    /// `expert_gemm_q8_nvfp4[_s4]_combine`: FP8-activation NVFP4 `w2` with fused F32 combine.
    gemm_q8_combine: [CudaFunction; 2],
    /// `expert_gemm_q8_nvfp4[_s4]_combine_f16`: FP8-activation NVFP4 `w2` with fused FP16 combine.
    gemm_q8_combine_f16: [CudaFunction; 2],
    /// `expert_gemm_q8_nvfp4[_s4]_swiglu_q`: paired MXFP8 SwiGLU output directly for `w2`.
    fp8_swiglu_quant: [CudaFunction; 2],
    /// `quantize_rows_{nvfp4,mxfp8,fp8}` (block-scaled / reference quantizers).
    quantize_block: [CudaFunction; 3],
    /// `quantize_rows_fp8_per_row_{natural,paired}` (`sm_89` Ada per-row E4M3 quantizers).
    #[cfg(sm89)]
    quantize_per_row: [CudaFunction; 2],
    /// `nvfp4_scale_spread`.
    scale_spread: CudaFunction,
}

impl ExpertMatmul {
    #[expect(
        clippy::too_many_lines,
        reason = "loads the grouped expert GEMM variants"
    )]
    pub(super) fn load(ctx: &Arc<CudaContext>, cubins: &Cubins<'_>) -> anyhow::Result<Self> {
        let matmul = cubins.load(ctx, "expert_matmul", cubin!("expert_matmul"))?;
        let gemm = [
            [
                matmul.load_function("expert_gemm_nvfp4")?,
                matmul.load_function("expert_gemm_nvfp4_swiglu")?,
            ],
            [
                matmul.load_function("expert_gemm_mxfp8")?,
                matmul.load_function("expert_gemm_mxfp8_swiglu")?,
            ],
            [
                matmul.load_function("expert_gemm_nvfp4_s4")?,
                matmul.load_function("expert_gemm_nvfp4_s4_swiglu")?,
            ],
            [
                matmul.load_function("expert_gemm_mxfp6")?,
                matmul.load_function("expert_gemm_mxfp6_swiglu")?,
            ],
        ];
        let gemm_combine = [
            matmul.load_function("expert_gemm_nvfp4_combine")?,
            matmul.load_function("expert_gemm_mxfp8_combine")?,
            matmul.load_function("expert_gemm_nvfp4_s4_combine")?,
            matmul.load_function("expert_gemm_mxfp6_combine")?,
        ];
        let configure_shared = |function: &CudaFunction, shared: usize| -> anyhow::Result<()> {
            set_max_dynamic_smem(function, shared)?;
            if cfg!(sm89) {
                // On sm_89 (100 KiB SMEM/SM, 64 KiB default carveout), prefer 100% SMEM carveout
                // so 37-50 KiB/CTA expert GEMM kernels actually run 2 CTAs/SM instead of 1.
                function.set_attribute(
                    CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    100,
                )?;
            }
            Ok(())
        };
        #[cfg(not(sm89))]
        let gemm_q_nvfp4 = [
            matmul.load_function("expert_gemm_q_nvfp4")?,
            matmul.load_function("expert_gemm_q_nvfp4_swiglu")?,
        ];
        let gemm_q_mxfp8 = [
            matmul.load_function("expert_gemm_q_mxfp8")?,
            matmul.load_function("expert_gemm_q_mxfp8_swiglu")?,
        ];
        #[cfg(not(sm89))]
        let gemm_q_nvfp4_combine = matmul.load_function("expert_gemm_q_nvfp4_combine")?;
        let gemm_q_mxfp8_combine = matmul.load_function("expert_gemm_q_mxfp8_combine")?;
        #[cfg(not(sm89))]
        let gemm_q_nvfp4_combine_f16 = matmul.load_function("expert_gemm_q_nvfp4_combine_f16")?;
        let gemm_q_mxfp8_combine_f16 = matmul.load_function("expert_gemm_q_mxfp8_combine_f16")?;
        let gemm_q_mxfp6 = [
            matmul.load_function("expert_gemm_q_mxfp6")?,
            matmul.load_function("expert_gemm_q_mxfp6_swiglu")?,
        ];
        let gemm_q_mxfp6_combine = matmul.load_function("expert_gemm_q_mxfp6_combine")?;
        #[cfg(not(sm89))]
        let gemm_swiglu_quant_nvfp4 = matmul.load_function("expert_gemm_q_nvfp4_swiglu_q")?;
        let gemm_swiglu_quant_mxfp8 = matmul.load_function("expert_gemm_q_mxfp8_swiglu_q")?;
        let shared_bf16 = ExpertFormat::Mxfp8.gemm_shared_bytes();
        for function in gemm
            .iter()
            .flatten()
            .chain(&gemm_combine)
            .chain(&gemm_q_mxfp6)
            .chain(std::iter::once(&gemm_q_mxfp6_combine))
        {
            configure_shared(function, shared_bf16)?;
        }
        let shared_q = ExpertFormat::quantized_shared_bytes();
        for function in gemm_q_mxfp8.iter().chain([
            &gemm_q_mxfp8_combine,
            &gemm_q_mxfp8_combine_f16,
            &gemm_swiglu_quant_mxfp8,
        ]) {
            configure_shared(function, shared_q)?;
        }
        #[cfg(not(sm89))]
        for function in gemm_q_nvfp4.iter().chain([
            &gemm_q_nvfp4_combine,
            &gemm_q_nvfp4_combine_f16,
            &gemm_swiglu_quant_nvfp4,
        ]) {
            configure_shared(function, shared_q)?;
        }
        let gemm_q8 = [
            [
                matmul.load_function("expert_gemm_q8_nvfp4")?,
                matmul.load_function("expert_gemm_q8_nvfp4_swiglu")?,
            ],
            [
                matmul.load_function("expert_gemm_q8_nvfp4_s4")?,
                matmul.load_function("expert_gemm_q8_nvfp4_s4_swiglu")?,
            ],
        ];
        let fp8_combine = [
            matmul.load_function("expert_gemm_q8_nvfp4_combine")?,
            matmul.load_function("expert_gemm_q8_nvfp4_s4_combine")?,
        ];
        let fp8_combine_f16 = [
            matmul.load_function("expert_gemm_q8_nvfp4_combine_f16")?,
            matmul.load_function("expert_gemm_q8_nvfp4_s4_combine_f16")?,
        ];
        let fp8_swiglu_quant = [
            matmul.load_function("expert_gemm_q8_nvfp4_swiglu_q")?,
            matmul.load_function("expert_gemm_q8_nvfp4_s4_swiglu_q")?,
        ];
        let shared_fp8 = ExpertFormat::fp8_shared_bytes();
        for function in gemm_q8
            .iter()
            .flatten()
            .chain(&fp8_combine)
            .chain(&fp8_combine_f16)
            .chain(&fp8_swiglu_quant)
        {
            configure_shared(function, shared_fp8)?;
        }
        Ok(Self {
            group: matmul.load_function("expert_group")?,
            gemm,
            gemm_combine,
            #[cfg(not(sm89))]
            gemm_q_nvfp4,
            gemm_q_mxfp8,
            #[cfg(not(sm89))]
            gemm_q_nvfp4_combine,
            gemm_q_mxfp8_combine,
            #[cfg(not(sm89))]
            gemm_q_nvfp4_combine_f16,
            gemm_q_mxfp8_combine_f16,
            gemm_q_mxfp6,
            gemm_q_mxfp6_combine,
            #[cfg(not(sm89))]
            gemm_swiglu_quant_nvfp4,
            gemm_swiglu_quant_mxfp8,
            gemm_q8,
            gemm_q8_combine: fp8_combine,
            gemm_q8_combine_f16: fp8_combine_f16,
            fp8_swiglu_quant,
            quantize_block: [
                matmul.load_function("quantize_rows_nvfp4")?,
                matmul.load_function("quantize_rows_mxfp8")?,
                matmul.load_function("quantize_rows_fp8")?,
            ],
            #[cfg(sm89)]
            quantize_per_row: [
                matmul.load_function("quantize_rows_fp8_per_row_natural")?,
                matmul.load_function("quantize_rows_fp8_per_row_paired")?,
            ],
            scale_spread: matmul.load_function("nvfp4_scale_spread")?,
        })
    }

    #[cfg_attr(
        sm89,
        expect(
            clippy::unnecessary_wraps,
            reason = "non-sm_89 builds return Err for per-row FP8 quantization"
        )
    )]
    fn quantize_function(&self, format: RowFormat) -> anyhow::Result<&CudaFunction> {
        match format {
            RowFormat::Nvfp4 => Ok(&self.quantize_block[0]),
            RowFormat::Mxfp8 => Ok(&self.quantize_block[1]),
            RowFormat::Fp8Paired => Ok(&self.quantize_block[2]),
            #[cfg(sm89)]
            RowFormat::Fp8PerRowNatural => Ok(&self.quantize_per_row[0]),
            #[cfg(sm89)]
            RowFormat::Fp8PerRowPaired => Ok(&self.quantize_per_row[1]),
            #[cfg(not(sm89))]
            RowFormat::Fp8PerRowNatural | RowFormat::Fp8PerRowPaired => {
                anyhow::bail!("per-row FP8 expert quantization is sm_89-only")
            }
        }
    }

    #[cfg_attr(
        not(sm89),
        expect(
            clippy::unnecessary_wraps,
            reason = "sm_89 builds return Err for NVFP4-activation expert GEMM"
        )
    )]
    fn gemm_q_fn(&self, format: ExpertFormat<'_>, kind: GemmKind) -> anyhow::Result<&CudaFunction> {
        if matches!(format, ExpertFormat::Mxfp8) {
            return Ok(match kind {
                GemmKind::Plain => &self.gemm_q_mxfp8[0],
                GemmKind::Swiglu => &self.gemm_q_mxfp8[1],
                GemmKind::CombineF32 => &self.gemm_q_mxfp8_combine,
                GemmKind::CombineF16 => &self.gemm_q_mxfp8_combine_f16,
                GemmKind::SwigluQuant => &self.gemm_swiglu_quant_mxfp8,
            });
        }
        #[cfg(not(sm89))]
        {
            Ok(match kind {
                GemmKind::Plain => &self.gemm_q_nvfp4[0],
                GemmKind::Swiglu => &self.gemm_q_nvfp4[1],
                GemmKind::CombineF32 => &self.gemm_q_nvfp4_combine,
                GemmKind::CombineF16 => &self.gemm_q_nvfp4_combine_f16,
                GemmKind::SwigluQuant => &self.gemm_swiglu_quant_nvfp4,
            })
        }
        #[cfg(sm89)]
        {
            let _ = kind;
            bail!("NVFP4-activation expert GEMM requires block-scaled MMA (sm_120a)")
        }
    }
}

/// Epilogue / output variant of a grouped `expert_gemm_*` launch.
#[derive(Debug, Clone, Copy)]
enum GemmKind {
    Plain,
    Swiglu,
    CombineF32,
    CombineF16,
    SwigluQuant,
}

struct SelectedKernel<'a> {
    function: &'a CudaFunction,
    shared: usize,
    threads: u32,
    use_tma: bool,
}

struct GroupedShape {
    experts: usize,
    rows: usize,
    pairs: usize,
    inputs_per_row: i32,
    tile_pairs: usize,
}

enum GemmOutput<'a> {
    Bf16 {
        out: CudaViewMut<'a, bf16>,
        gate_softcap: f32,
        up_softcap: f32,
    },
    CombineF32 {
        out: CudaViewMut<'a, f32>,
        router_weights: CudaView<'a, f32>,
    },
    CombineF16 {
        out: CudaViewMut<'a, f16>,
        router_weights: CudaView<'a, f32>,
    },
    SwigluQuant {
        act_q: &'a mut QuantizedRows,
        gate_softcap: f32,
        up_softcap: f32,
    },
}

impl GemmOutput<'_> {
    fn softcaps(&self) -> Option<(f32, f32)> {
        match *self {
            Self::Bf16 {
                gate_softcap,
                up_softcap,
                ..
            }
            | Self::SwigluQuant {
                gate_softcap,
                up_softcap,
                ..
            } => Some((gate_softcap, up_softcap)),
            Self::CombineF32 { .. } | Self::CombineF16 { .. } => None,
        }
    }
}

/// The input of an `expert_gemm_*` kernel.
enum GemmInput<'a, 'b> {
    Bf16(CudaView<'b, bf16>),
    Quantized(&'a QuantizedRows),
}

impl GemmInput<'_, '_> {
    /// The number of input values, after checking that quantized inputs suit `weights`.
    fn len(&self, weights: &ExpertWeights<'_>, stream: &CudaStream) -> anyhow::Result<usize> {
        match self {
            Self::Bf16(x) => Ok(x.len()),
            Self::Quantized(xq) => {
                let contents = xq
                    .contents
                    .context("the quantized products need inputs from quantize_rows")?;
                let suits = if crate::BLOCK_SCALED_MMA {
                    contents.format == RowFormat::of(weights.format, false)
                        || contents.format == RowFormat::of(weights.format, true)
                } else {
                    contents.format == RowFormat::per_row(weights.format)
                };
                ensure!(
                    contents.k == weights.k && suits,
                    "the inputs were quantized for k = {} or another format than the weights' \
                     k = {}",
                    contents.k,
                    weights.k
                );
                ensure!(
                    contents.stream == stream_id(stream),
                    "the inputs were quantized on another stream"
                );
                Ok(contents.rows * contents.k)
            }
        }
    }
}

/// What an `expert_gemm_*` kernel writes.
#[derive(Debug, Clone, Copy)]
enum Epilogue {
    /// The BF16 products, `[pairs, n]`.
    Plain,
    /// The softcapped SwiGLU of each (gate, up) column pair, `[pairs, n / 2]`.
    Swiglu { gate_softcap: f32, up_softcap: f32 },
}

impl Experts {
    /// [`Self::expert_matvec`] for many rows: the same arguments, shapes and results, up to
    /// F32 summation order.
    ///
    /// Runs [`Self::expert_group`], then [`Self::expert_matmul_grouped`]. To multiply several
    /// projections with the same `indices`, group once and call the latter for each.
    pub fn expert_matmul(
        &self,
        stream: &CudaStream,
        x: &impl DeviceIn<bf16>,
        indices: &impl DeviceIn<i32>,
        weights: &ExpertWeights<'_>,
        out: &mut impl DeviceOut<bf16>,
        scratch: &mut ExpertScratch,
    ) -> anyhow::Result<()> {
        let Shape { experts, .. } =
            weights.check(x.view().len(), indices.view().len(), out.view_mut().len())?;
        self.expert_group(stream, indices, experts, scratch)?;
        self.expert_matmul_grouped(stream, x, weights, out, scratch)
    }

    /// Groups the (row, slot) pairs of `indices` (`[rows, 8]`) by expert into `scratch`, for
    /// [`Self::expert_matmul_grouped`] calls on the same stream. Ids at or above `experts`
    /// give NaN rows there. The grouping depends only on `indices`, so one serves every
    /// projection routed by them.
    ///
    /// `scratch` must have room for `rows` rows and `experts` experts. The call allocates
    /// nothing and does not wait for the GPU.
    pub fn expert_group(
        &self,
        stream: &CudaStream,
        indices: &impl DeviceIn<i32>,
        experts: usize,
        scratch: &mut ExpertScratch,
    ) -> anyhow::Result<()> {
        self.group(stream, indices, experts, GEMM_PAIRS, scratch)
    }

    /// [`Self::expert_group`] for the quantized products
    /// ([`Self::expert_matmul_quantized_grouped`] and
    /// [`Self::expert_matmul_quantized_swiglu_grouped`]), whose tiles take 128 pairs.
    pub fn expert_group_quantized(
        &self,
        stream: &CudaStream,
        indices: &impl DeviceIn<i32>,
        experts: usize,
        scratch: &mut ExpertScratch,
    ) -> anyhow::Result<()> {
        self.group(stream, indices, experts, QUANTIZED_PAIRS, scratch)
    }

    fn group(
        &self,
        stream: &CudaStream,
        indices: &impl DeviceIn<i32>,
        experts: usize,
        tile_pairs: usize,
        scratch: &mut ExpertScratch,
    ) -> anyhow::Result<()> {
        let indices = indices.view();
        ensure!(
            indices.len().is_multiple_of(SLOTS),
            "indices has {} elements, not a multiple of {SLOTS}",
            indices.len()
        );
        let rows = indices.len() / SLOTS;
        ensure!(experts > 0, "experts must be positive");
        ensure!(
            rows <= scratch.max_rows && experts <= scratch.max_experts,
            "scratch holds {} rows and {} experts, the call has {rows} and {experts}",
            scratch.max_rows,
            scratch.max_experts
        );
        scratch.grouping = None;
        if rows > 0 {
            let pairs_arg = i32::try_from(rows * SLOTS).context("too many rows")?;
            let experts_arg = i32::try_from(experts).context("too many experts")?;
            let tile_arg = i32::try_from(tile_pairs)?;
            let mut launch = stream.launch_builder(&self.matmul.group);
            launch
                .arg(&indices)
                .arg(&pairs_arg)
                .arg(&experts_arg)
                .arg(&tile_arg)
                .arg(&mut scratch.perm)
                .arg(&mut scratch.tiles)
                .arg(&mut scratch.group_counts);
            let config = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (GROUP_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: the arguments match `expert_group(const int*, int, int, int, int*,
            // int4*, int*)`. `indices` holds `pairs` ids. The scratch was sized for at least
            // `rows` rows and `experts` experts, at most 2048 and 1024 as the kernel needs, so
            // `perm` holds `pairs` entries, `tiles` every tile the kernel can write with tiles
            // of 64 pairs or more, and `group_counts` 3 values.
            unsafe { launch.launch(config) }?;
        }
        scratch.grouping = Some(Grouping {
            rows,
            experts,
            tile_pairs,
            stream: stream_id(stream),
        });
        Ok(())
    }

    /// [`Self::expert_matmul`] with the grouping that the last [`Self::expert_group`] call on
    /// `scratch` queued on this stream: `weights` must have that call's expert count, and `x`
    /// and `out` its row count.
    ///
    /// Multiplies each expert's pairs as one matrix product, so each expert's weights are read
    /// once per 64 pairs instead of once per pair. The call allocates nothing and does not
    /// wait for the GPU.
    ///
    /// Needs n a multiple of 16 and k a multiple of 128.
    pub fn expert_matmul_grouped(
        &self,
        stream: &CudaStream,
        x: &impl DeviceIn<bf16>,
        weights: &ExpertWeights<'_>,
        out: &mut impl DeviceOut<bf16>,
        scratch: &ExpertScratch,
    ) -> anyhow::Result<()> {
        let input = GemmInput::Bf16(x.view());
        self.gemm(stream, &input, weights, out, scratch, Epilogue::Plain)
    }

    /// [`Self::expert_matmul_grouped`] with a fused weighted-combine epilogue: multiplies
    /// each pair's BF16 output row by `router_weights[pair]` (`[rows, 8]`) and atomically
    /// accumulates into zero-initialized F32 `out_f32` (`[rows, n]`), eliminating the
    /// `[rows, 8, n]` BF16 intermediate write/read.
    pub fn expert_matmul_combine_grouped(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        router_weights: &impl DeviceIn<f32>,
        weights: &ExpertWeights<'_>,
        out_f32: &mut impl DeviceOut<f32>,
        scratch: &ExpertScratch,
    ) -> anyhow::Result<()> {
        let input = GemmInput::Bf16(x.view());
        self.gemm_combine(stream, &input, router_weights, weights, out_f32, scratch)
    }

    /// [`Self::expert_matmul_grouped`] on `w13` followed by `Elementwise::softcapped_swiglu`,
    /// in one kernel: `act` `[rows, 8, w13.n / 2]` from `x` `[rows, 1, k]`, where `w13`
    /// interleaves gate (even) and up (odd) rows.
    ///
    /// Equals the two calls bit for bit: the products round to BF16 before the SwiGLU, as
    /// the separate kernels store them.
    #[expect(
        clippy::too_many_arguments,
        reason = "the product's inputs and the two caps"
    )]
    pub fn expert_matmul_swiglu_grouped(
        &self,
        stream: &CudaStream,
        x: &impl DeviceIn<bf16>,
        w13: &ExpertWeights<'_>,
        act: &mut impl DeviceOut<bf16>,
        scratch: &ExpertScratch,
        gate_softcap: f32,
        up_softcap: f32,
    ) -> anyhow::Result<()> {
        let epilogue = Epilogue::Swiglu {
            gate_softcap,
            up_softcap,
        };
        self.gemm(
            stream,
            &GemmInput::Bf16(x.view()),
            w13,
            act,
            scratch,
            epilogue,
        )
    }

    /// Quantizes each row of `x` (BF16 `[rows, k]`) into `out` for the quantized products
    /// with weights of `format`: NVFP4 or MXFP8 as the checkpoint's activation quantization
    /// prescribes, following vLLM's Inkling kernels bit for bit (`src/ops/experts/expert_matmul.cu`
    /// describes the rules). k must be a multiple of 128.
    pub fn quantize_rows(
        &self,
        stream: &CudaStream,
        x: &impl DeviceIn<bf16>,
        k: usize,
        format: ExpertFormat<'_>,
        out: &mut QuantizedRows,
    ) -> anyhow::Result<()> {
        self.quantize(stream, x, k, RowFormat::of(format, false), out)
    }

    /// Quantizes each row of `x` (BF16 `[rows, k]`) to MXFP8 into `out` for the products
    /// with FP8 activations on weights of `format`: E4M3 values with a UE8M0 scale per 32, as
    /// [`Self::quantize_rows`] does for MXFP8 weights. For NVFP4 weights each block of 32
    /// values is stored in the order `expert_gemm_q8_*` loads it. k must be a multiple of
    /// 128.
    pub fn quantize_rows_fp8(
        &self,
        stream: &CudaStream,
        x: &impl DeviceIn<bf16>,
        k: usize,
        format: ExpertFormat<'_>,
        out: &mut QuantizedRows,
    ) -> anyhow::Result<()> {
        self.quantize(stream, x, k, RowFormat::of(format, true), out)
    }

    /// Quantizes each row of `x` (BF16 `[rows, k]`) to per-row E4M3 with one F32 scale
    /// (`amax / 448`) in `out.outer` for Ada `sm_89` FP8 tensor-core expert products
    /// (natural word order for MXFP8 weights, paired word order for NVFP4 weights).
    pub fn quantize_rows_fp8_per_row(
        &self,
        stream: &CudaStream,
        x: &impl DeviceIn<bf16>,
        k: usize,
        format: ExpertFormat<'_>,
        out: &mut QuantizedRows,
    ) -> anyhow::Result<()> {
        self.quantize(stream, x, k, RowFormat::per_row(format), out)
    }

    /// Counts the NVFP4 group scales in `scales` (E4M3 bytes, two per 32 weights) for which
    /// the products with FP8 activations would not be exact. They split each weight in two
    /// E4M3 values under one power-of-two scale per 32 weights, which is exact while the
    /// block's two scales are within a factor of 2^10 (`src/ops/experts/expert_matmul.cu` gives the
    /// exact rule). Waits for the GPU.
    pub fn fp8_inexact_scales(
        &self,
        stream: &Arc<CudaStream>,
        scales: &CudaSlice<u8>,
    ) -> anyhow::Result<u32> {
        ensure!(
            scales.len().is_multiple_of(2),
            "{} scale bytes, not whole blocks of two",
            scales.len()
        );
        let mut bad = stream.alloc_zeros::<u32>(1)?;
        let count = scales.len() / 2;
        if count > 0 {
            let count_arg = u64::try_from(count)?;
            let mut launch = stream.launch_builder(&self.matmul.scale_spread);
            launch.arg(scales).arg(&count_arg).arg(&mut bad);
            let config = LaunchConfig {
                grid_dim: (u32::try_from(count.div_ceil(256).min(4096))?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: the arguments match `nvfp4_scale_spread(const uint16_t*, size_t,
            // unsigned*)`; `scales` holds `count` pairs of bytes, which the kernel reads as
            // 16-bit values (device allocations are aligned), and `bad` one value.
            unsafe { launch.launch(config) }?;
        }
        Ok(stream.clone_dtoh(&bad)?[0])
    }

    fn quantize(
        &self,
        stream: &CudaStream,
        x: &impl DeviceIn<bf16>,
        k: usize,
        format: RowFormat,
        out: &mut QuantizedRows,
    ) -> anyhow::Result<()> {
        let x = x.view();
        ensure!(
            k > 0 && k.is_multiple_of(GEMM_K_MULTIPLE),
            "k = {k} is not a positive multiple of {GEMM_K_MULTIPLE}"
        );
        ensure!(
            x.len().is_multiple_of(k),
            "x has {} values, not whole rows of {k}",
            x.len()
        );
        let rows = x.len() / k;
        ensure!(
            x.len() <= out.values.len() && rows <= out.outer.len(),
            "{rows} rows of {k} do not fit in {} values and {} rows",
            out.values.len(),
            out.outer.len()
        );
        out.contents = None;
        if rows > 0 {
            let rows_arg = i32::try_from(rows).context("too many rows")?;
            let k_arg = i32::try_from(k).context("k is too large")?;
            let quant_fn = self.matmul.quantize_function(format)?;
            let mut launch = stream.launch_builder(quant_fn);
            launch
                .arg(&x)
                .arg(&rows_arg)
                .arg(&k_arg)
                .arg(&mut *out.values)
                .arg(&mut *out.scales)
                .arg(&mut *out.outer);
            let config = LaunchConfig {
                grid_dim: (u32::try_from(rows.div_ceil(8))?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: the arguments match `quantize_rows_*(const bf16*, int, int, u8*, u8*,
            // float*)`. `x` holds `rows` rows of k values; `values` holds at least rows * k
            // bytes, `scales` rows * k / 16 and `outer` `rows` values, as much as either
            // kernel writes or more.
            unsafe { launch.launch(config) }?;
        }
        out.contents = Some(Quantized {
            rows,
            k,
            format,
            stream: stream_id(stream),
        });
        Ok(())
    }

    /// [`Self::expert_matmul_grouped`] with inputs quantized by [`Self::quantize_rows`] or
    /// [`Self::quantize_rows_fp8`]: multiplies the E2M1 or E4M3 inputs with the raw weights
    /// on the block-scaled FP4 or FP8 tensor cores, sums in F32, and rounds to BF16. `xq` must
    /// hold the grouping's rows (one input per row) or 8 times as many (one per pair), of the
    /// weights' k and format, queued on this stream. The grouping must come from
    /// [`Self::expert_group_quantized`].
    pub fn expert_matmul_quantized_grouped(
        &self,
        stream: &CudaStream,
        xq: &QuantizedRows,
        weights: &ExpertWeights<'_>,
        out: &mut impl DeviceOut<bf16>,
        scratch: &ExpertScratch,
    ) -> anyhow::Result<()> {
        let input = GemmInput::Quantized(xq);
        self.gemm(stream, &input, weights, out, scratch, Epilogue::Plain)
    }

    /// [`Self::expert_matmul_quantized_grouped`] with a fused weighted-combine epilogue:
    /// multiplies each pair's BF16 output row by `router_weights[pair]` (`[rows, 8]`) and
    /// atomically accumulates into zero-initialized F32 `out_f32` (`[rows, n]`), eliminating
    /// the `[rows, 8, n]` BF16 intermediate write/read.
    pub fn expert_matmul_quantized_combine_grouped(
        &self,
        stream: &Arc<CudaStream>,
        xq: &QuantizedRows,
        router_weights: &impl DeviceIn<f32>,
        weights: &ExpertWeights<'_>,
        out_f32: &mut impl DeviceOut<f32>,
        scratch: &ExpertScratch,
    ) -> anyhow::Result<()> {
        let input = GemmInput::Quantized(xq);
        self.gemm_combine(stream, &input, router_weights, weights, out_f32, scratch)
    }

    /// [`Self::expert_matmul_quantized_combine_grouped`] reducing directly into FP16
    /// `[rows, n]` via Blackwell/Hopper `red.global.add.noftz.v4.f16x2`, halving L2 atomic
    /// RMW bandwidth (`94.4 MB` vs `188.7 MB` F32), memset size, and conv read size while
    /// keeping 10 mantissa bits (3 guard bits beyond BF16).
    pub fn expert_matmul_quantized_combine_f16_grouped(
        &self,
        stream: &Arc<CudaStream>,
        xq: &QuantizedRows,
        router_weights: &impl DeviceIn<f32>,
        weights: &ExpertWeights<'_>,
        out_f16: &mut impl DeviceOut<f16>,
        scratch: &ExpertScratch,
    ) -> anyhow::Result<()> {
        let router_weights = router_weights.view();
        let mut out_f16 = out_f16.view_mut();
        let input = GemmInput::Quantized(xq);
        let shape = check_grouped(
            stream,
            &input,
            weights,
            None,
            scratch,
            "expert_matmul_quantized_combine_f16_grouped",
        )?;
        check_combine_buffers(
            router_weights.len(),
            out_f16.len(),
            weights,
            &shape,
            "out_f16",
        )?;
        if shape.rows == 0 {
            return Ok(());
        }
        ensure!(
            !matches!(weights.format, ExpertFormat::Mxfp6 { .. }),
            "FP16 atomic combine does not support MXFP6 weights"
        );
        ensure!(
            weights.n.is_multiple_of(16) && weights.k.is_multiple_of(GEMM_K_MULTIPLE),
            "expert_matmul needs n a multiple of 16 and k of {GEMM_K_MULTIPLE}, got n = {}, k = {}",
            weights.n,
            weights.k
        );
        stream.memset_zeros(&mut out_f16)?;
        let mut output = GemmOutput::CombineF16 {
            out: out_f16,
            router_weights,
        };
        self.launch_grouped_gemm(
            stream,
            &input,
            weights,
            &mut output,
            scratch,
            &shape,
            GemmKind::CombineF16,
        )
    }

    /// [`Self::expert_matmul_swiglu_grouped`] with quantized inputs, as
    /// [`Self::expert_matmul_quantized_grouped`] multiplies them.
    #[expect(
        clippy::too_many_arguments,
        reason = "the product's inputs and the two caps"
    )]
    pub fn expert_matmul_quantized_swiglu_grouped(
        &self,
        stream: &CudaStream,
        xq: &QuantizedRows,
        w13: &ExpertWeights<'_>,
        act: &mut impl DeviceOut<bf16>,
        scratch: &ExpertScratch,
        gate_softcap: f32,
        up_softcap: f32,
    ) -> anyhow::Result<()> {
        let epilogue = Epilogue::Swiglu {
            gate_softcap,
            up_softcap,
        };
        self.gemm(
            stream,
            &GemmInput::Quantized(xq),
            w13,
            act,
            scratch,
            epilogue,
        )
    }

    /// [`Self::expert_matmul_quantized_swiglu_grouped`] with fused activation quantization
    /// directly into `act_q` (`QuantizedRows`) for `w2`, eliminating the BF16 intermediate
    /// round-trip and separate `quantize_rows_*` launch.
    ///
    /// - For MXFP8 (`expert_gemm_q_mxfp8_swiglu_q`) and paired MXFP8
    ///   (`expert_gemm_q8_nvfp4_swiglu_q`), the quantized output is bit-for-bit identical to
    ///   [`Self::expert_matmul_quantized_swiglu_grouped`] followed by [`Self::quantize_rows`]
    ///   / [`Self::quantize_rows_fp8`].
    /// - For NVFP4 (`expert_gemm_q_nvfp4_swiglu_q`), each 16-element block uses exact
    ///   `fouroversix_mae` under a fixed per-row outer scale `gate_softcap * up_softcap /
    ///   1536`, which is strictly guaranteed never to saturate because
    ///   `|softcapped_swiglu| <= gate_softcap * up_softcap`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the product's inputs, quantized output and two caps"
    )]
    pub fn expert_matmul_quantized_swiglu_quant_grouped(
        &self,
        stream: &CudaStream,
        xq: &QuantizedRows,
        w13: &ExpertWeights<'_>,
        act_q: &mut QuantizedRows,
        scratch: &ExpertScratch,
        gate_softcap: f32,
        up_softcap: f32,
    ) -> anyhow::Result<()> {
        let input = GemmInput::Quantized(xq);
        let shape = check_grouped(stream, &input, w13, None, scratch, "expert_matmul_grouped")?;
        ensure!(
            shape.inputs_per_row == 1,
            "the SwiGLU product takes one input per row"
        );
        let out_n = w13.n / 2;
        let out_format = xq
            .contents
            .context("the quantized products need inputs from quantize_rows")?
            .format;
        let n_mult = match out_format {
            RowFormat::Nvfp4 => 32,
            RowFormat::Mxfp8
            | RowFormat::Fp8Paired
            | RowFormat::Fp8PerRowNatural
            | RowFormat::Fp8PerRowPaired => 64,
        };
        ensure!(
            !matches!(w13.format, ExpertFormat::Mxfp6 { .. }),
            "fused SwiGLU-quant does not support MXFP6 weights"
        );
        ensure!(
            crate::BLOCK_SCALED_MMA
                || matches!(
                    out_format,
                    RowFormat::Fp8PerRowPaired | RowFormat::Fp8PerRowNatural
                ),
            "fused SwiGLU-quant for {out_format:?} needs block-scaled MMA, which this sm_89 build lacks"
        );
        ensure!(
            w13.n.is_multiple_of(n_mult) && w13.k.is_multiple_of(GEMM_K_MULTIPLE),
            "fused SwiGLU-quant needs n a multiple of {n_mult} and k of {GEMM_K_MULTIPLE}, got n = {}, k = {}",
            w13.n,
            w13.k
        );
        ensure!(
            gate_softcap > 0.0 && up_softcap > 0.0,
            "SwiGLU softcaps must be positive, got {gate_softcap} and {up_softcap}"
        );
        let (val_bytes, scl_bytes) = match out_format {
            RowFormat::Nvfp4 => (shape.pairs * (out_n / 2), shape.pairs * (out_n / 16)),
            RowFormat::Mxfp8
            | RowFormat::Fp8Paired
            | RowFormat::Fp8PerRowNatural
            | RowFormat::Fp8PerRowPaired => (shape.pairs * out_n, shape.pairs * (out_n / 32)),
        };
        ensure!(
            val_bytes <= act_q.values.len()
                && scl_bytes <= act_q.scales.len()
                && shape.pairs <= act_q.outer.len(),
            "{} rows of {out_n} ({out_format:?}) do not fit in QuantizedRows",
            shape.pairs
        );
        act_q.contents = None;
        if shape.rows > 0 {
            let mut output = GemmOutput::SwigluQuant {
                act_q,
                gate_softcap,
                up_softcap,
            };
            self.launch_grouped_gemm(
                stream,
                &input,
                w13,
                &mut output,
                scratch,
                &shape,
                GemmKind::SwigluQuant,
            )?;
        }
        act_q.contents = Some(Quantized {
            rows: shape.pairs,
            k: out_n,
            format: out_format,
            stream: stream_id(stream),
        });
        Ok(())
    }

    /// Launches an `expert_gemm_*` kernel for [`Self::expert_matmul_grouped`] and
    /// [`Self::expert_matmul_swiglu_grouped`].
    fn gemm(
        &self,
        stream: &CudaStream,
        input: &GemmInput<'_, '_>,
        weights: &ExpertWeights<'_>,
        out: &mut impl DeviceOut<bf16>,
        scratch: &ExpertScratch,
        epilogue: Epilogue,
    ) -> anyhow::Result<()> {
        let out = out.view_mut();
        // `check` takes the product's width; the SwiGLU halves it.
        let (out_per_value, kind, (gate_softcap, up_softcap)) = match epilogue {
            Epilogue::Plain => (1, GemmKind::Plain, (0.0, 0.0)),
            Epilogue::Swiglu {
                gate_softcap,
                up_softcap,
            } => (2, GemmKind::Swiglu, (gate_softcap, up_softcap)),
        };
        let shape = check_grouped(
            stream,
            input,
            weights,
            Some(out_per_value * out.len()),
            scratch,
            "expert_matmul_grouped",
        )?;
        ensure!(
            matches!(kind, GemmKind::Plain) || shape.inputs_per_row == 1,
            "the SwiGLU product takes one input per row"
        );
        if shape.rows == 0 {
            return Ok(());
        }
        ensure!(
            weights.n.is_multiple_of(16) && weights.k.is_multiple_of(GEMM_K_MULTIPLE),
            "expert_matmul needs n a multiple of 16 and k of {GEMM_K_MULTIPLE}, got n = {}, \
             k = {}",
            weights.n,
            weights.k
        );
        let mut output = GemmOutput::Bf16 {
            out,
            gate_softcap,
            up_softcap,
        };
        self.launch_grouped_gemm(stream, input, weights, &mut output, scratch, &shape, kind)
    }

    /// Launches an `expert_gemm_*_combine` kernel for [`Self::expert_matmul_combine_grouped`]
    /// and [`Self::expert_matmul_quantized_combine_grouped`], zeroing `out_f32` first.
    fn gemm_combine(
        &self,
        stream: &Arc<CudaStream>,
        input: &GemmInput<'_, '_>,
        router_weights: &impl DeviceIn<f32>,
        weights: &ExpertWeights<'_>,
        out_f32: &mut impl DeviceOut<f32>,
        scratch: &ExpertScratch,
    ) -> anyhow::Result<()> {
        let router_weights = router_weights.view();
        let mut out_f32 = out_f32.view_mut();
        let shape = check_grouped(
            stream,
            input,
            weights,
            None,
            scratch,
            "expert_matmul_combine_grouped",
        )?;
        check_combine_buffers(
            router_weights.len(),
            out_f32.len(),
            weights,
            &shape,
            "out_f32",
        )?;
        if shape.rows == 0 {
            return Ok(());
        }
        ensure!(
            weights.n.is_multiple_of(16) && weights.k.is_multiple_of(GEMM_K_MULTIPLE),
            "expert_matmul needs n a multiple of 16 and k of {GEMM_K_MULTIPLE}, got n = {}, \
             k = {}",
            weights.n,
            weights.k
        );
        stream.memset_zeros(&mut out_f32)?;
        let mut output = GemmOutput::CombineF32 {
            out: out_f32,
            router_weights,
        };
        self.launch_grouped_gemm(
            stream,
            input,
            weights,
            &mut output,
            scratch,
            &shape,
            GemmKind::CombineF32,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "stream, input, weights, output, scratch, validated shape and kernel kind"
    )]
    fn launch_grouped_gemm(
        &self,
        stream: &CudaStream,
        input: &GemmInput<'_, '_>,
        weights: &ExpertWeights<'_>,
        output: &mut GemmOutput<'_>,
        scratch: &ExpertScratch,
        shape: &GroupedShape,
        kind: GemmKind,
    ) -> anyhow::Result<()> {
        let &ExpertWeights {
            format,
            weight,
            scales,
            n,
            k,
        } = weights;
        let selected = self.select_gemm_kernel(input, format, kind)?;
        let n_arg = i32::try_from(n).context("n is too large")?;
        let k_arg = i32::try_from(k).context("k is too large")?;
        let inputs_per_row = shape.inputs_per_row;
        let null: u64 = 0;
        let softcaps = output.softcaps();
        let (config, w_tmap) = gemm_launch_config(stream, weights, shape, &selected)?;
        let mut launch = stream.launch_builder(selected.function);
        match input {
            GemmInput::Bf16(x) => {
                launch.arg(x);
            }
            GemmInput::Quantized(xq) => {
                launch.arg(&*xq.values).arg(&*xq.scales).arg(&*xq.outer);
            }
        }
        match format {
            ExpertFormat::Nvfp4 {
                global_scale,
                scale_base,
            } => {
                launch.arg(weight).arg(scales);
                if let Some(base) = scale_base {
                    launch.arg(base);
                }
                launch.arg(global_scale);
            }
            ExpertFormat::Mxfp8 => {
                launch.arg(weight).arg(scales).arg(&null);
            }
            ExpertFormat::Mxfp6 { hi2 } => {
                launch.arg(weight).arg(hi2).arg(scales);
            }
        }
        match output {
            GemmOutput::Bf16 { out, .. } => {
                launch.arg(out);
            }
            GemmOutput::CombineF32 {
                out,
                router_weights,
            } => {
                launch.arg(out).arg(&*router_weights);
            }
            GemmOutput::CombineF16 {
                out,
                router_weights,
            } => {
                launch.arg(out).arg(&*router_weights);
            }
            GemmOutput::SwigluQuant { act_q, .. } => {
                launch
                    .arg(&mut *act_q.values)
                    .arg(&mut *act_q.scales)
                    .arg(&mut *act_q.outer);
            }
        }
        launch
            .arg(&scratch.perm)
            .arg(&scratch.tiles)
            .arg(&scratch.group_counts);
        if let Some(tmap) = &w_tmap {
            launch.arg(tmap);
        }
        launch.arg(&n_arg).arg(&k_arg).arg(&inputs_per_row);
        if let Some((gate_softcap, up_softcap)) = &softcaps {
            launch.arg(gate_softcap).arg(up_softcap);
        }
        // SAFETY: arguments match the selected `expert_gemm_*` variant's ABI: input pointers,
        // weight/scale pointers (`null` global_scale for MXFP8, `hi2` before `scales` for MXFP6),
        // output pointers (+ `router_weights` for combine), grouping scratch (`perm`, `tiles`,
        // `group_counts`), optional 2D weight `TensorMap`, `(n, k, inputs_per_row)`, and
        // `(gate_softcap, up_softcap)` for plain/SwiGLU kernels. All buffer shapes, stream
        // grouping, alignment, and format invariants were validated by the caller.
        unsafe { launch.launch(config) }?;
        Ok(())
    }

    /// Selects the `expert_gemm_*` kernel for `input`, `format`, and `kind`, returning its
    /// dynamic shared memory, threads per block, and whether it takes a 2D weight TMA descriptor.
    fn select_gemm_kernel(
        &self,
        input: &GemmInput<'_, '_>,
        format: ExpertFormat<'_>,
        kind: GemmKind,
    ) -> anyhow::Result<SelectedKernel<'_>> {
        match *input {
            GemmInput::Bf16(_) => {
                let function = match kind {
                    GemmKind::Plain => &self.matmul.gemm[format.index()][0],
                    GemmKind::Swiglu => &self.matmul.gemm[format.index()][1],
                    GemmKind::CombineF32 => &self.matmul.gemm_combine[format.index()],
                    GemmKind::CombineF16 | GemmKind::SwigluQuant => {
                        bail!("BF16 activations do not support {kind:?}")
                    }
                };
                Ok(SelectedKernel {
                    function,
                    shared: format.gemm_shared_bytes(),
                    threads: GEMM_THREADS,
                    use_tma: false,
                })
            }
            GemmInput::Quantized(xq) => {
                if matches!(
                    xq.contents.map(|c| c.format),
                    Some(RowFormat::Fp8Paired | RowFormat::Fp8PerRowPaired)
                ) {
                    let s4 = usize::from(format.is_scale4());
                    let function = match kind {
                        GemmKind::Plain => &self.matmul.gemm_q8[s4][0],
                        GemmKind::Swiglu => &self.matmul.gemm_q8[s4][1],
                        GemmKind::CombineF32 => &self.matmul.gemm_q8_combine[s4],
                        GemmKind::CombineF16 => &self.matmul.gemm_q8_combine_f16[s4],
                        GemmKind::SwigluQuant => &self.matmul.fp8_swiglu_quant[s4],
                    };
                    Ok(SelectedKernel {
                        function,
                        shared: ExpertFormat::fp8_shared_bytes(),
                        threads: FP8_GEMM_THREADS,
                        use_tma: false,
                    })
                } else if matches!(format, ExpertFormat::Mxfp6 { .. }) {
                    let function = match kind {
                        GemmKind::Plain => &self.matmul.gemm_q_mxfp6[0],
                        GemmKind::Swiglu => &self.matmul.gemm_q_mxfp6[1],
                        GemmKind::CombineF32 => &self.matmul.gemm_q_mxfp6_combine,
                        GemmKind::CombineF16 => {
                            bail!("FP16 atomic combine does not support MXFP6 weights")
                        }
                        GemmKind::SwigluQuant => {
                            bail!("fused SwiGLU-quant does not support MXFP6 weights")
                        }
                    };
                    Ok(SelectedKernel {
                        function,
                        shared: ExpertFormat::mxfp6_quantized_shared_bytes(),
                        threads: GEMM_THREADS,
                        use_tma: false,
                    })
                } else {
                    ensure!(
                        !format.is_scale4(),
                        "4-bit NVFP4 scales require BF16 or FP8 expert activations, not quantized NVFP4 activations"
                    );
                    Ok(SelectedKernel {
                        function: self.matmul.gemm_q_fn(format, kind)?,
                        shared: ExpertFormat::quantized_shared_bytes(),
                        threads: GEMM_THREADS,
                        use_tma: true,
                    })
                }
            }
        }
    }
}

fn gemm_launch_config(
    stream: &CudaStream,
    weights: &ExpertWeights<'_>,
    shape: &GroupedShape,
    selected: &SelectedKernel<'_>,
) -> anyhow::Result<(LaunchConfig, Option<TensorMap>)> {
    let n_tiles = weights.n.div_ceil(GEMM_COLUMNS);
    let max_y = max_tiles_for(shape.pairs, shape.experts, shape.tile_pairs) + 1;
    // One more row of blocks than tiles: the row at `group_counts[0]` writes NaN rows.
    let config = LaunchConfig {
        grid_dim: (u32::try_from(n_tiles)?, u32::try_from(max_y)?, 1),
        block_dim: (selected.threads, 1, 1),
        shared_mem_bytes: u32::try_from(selected.shared)?,
    };
    let w_tmap = if selected.use_tma {
        Some(encode_tma_2d(
            weights.weight.device_ptr(stream).0,
            shape.experts * weights.n,
            weights.format.row_bytes(weights.k),
            u32::try_from(GEMM_COLUMNS)?,
        )?)
    } else {
        None
    };
    Ok((config, w_tmap))
}

fn check_grouped(
    stream: &CudaStream,
    input: &GemmInput<'_, '_>,
    weights: &ExpertWeights<'_>,
    out_elems_for_check: Option<usize>,
    scratch: &ExpertScratch,
    op_name: &str,
) -> anyhow::Result<GroupedShape> {
    let x_len = input.len(weights, stream)?;
    let grouping = scratch
        .grouping
        .with_context(|| format!("{op_name} needs a grouping from expert_group"))?;
    let pairs = grouping.rows * SLOTS;
    let check_out_len = out_elems_for_check.unwrap_or(pairs * weights.n);
    let Shape {
        experts,
        rows,
        inputs_per_row,
    } = weights.check(x_len, pairs, check_out_len)?;
    ensure!(
        experts == grouping.experts,
        "weights have {experts} experts, the grouping {}",
        grouping.experts
    );
    ensure!(
        grouping.stream == stream_id(stream),
        "the grouping was queued on another stream"
    );
    let tile_pairs = match input {
        GemmInput::Bf16(_) => GEMM_PAIRS,
        GemmInput::Quantized(_) => QUANTIZED_PAIRS,
    };
    ensure!(
        grouping.tile_pairs == tile_pairs,
        "the grouping has tiles of {} pairs, the product needs {tile_pairs}; group with \
         expert_group for BF16 inputs and expert_group_quantized for quantized ones",
        grouping.tile_pairs
    );
    Ok(GroupedShape {
        experts,
        rows,
        pairs,
        inputs_per_row,
        tile_pairs,
    })
}

fn check_combine_buffers(
    router_len: usize,
    out_len: usize,
    weights: &ExpertWeights<'_>,
    shape: &GroupedShape,
    out_name: &str,
) -> anyhow::Result<()> {
    ensure!(
        router_len == shape.pairs,
        "router_weights has {router_len} elements, expected {} x {SLOTS}",
        shape.rows
    );
    ensure!(
        out_len == shape.rows * weights.n,
        "{out_name} has {out_len} elements, expected {} x {}",
        shape.rows,
        weights.n
    );
    Ok(())
}
