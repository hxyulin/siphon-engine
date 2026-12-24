//! CUDA operators grouped alongside the device code they launch.
//!
//! These operators take device buffers and enqueue work on the supplied CUDA stream.
//! Their layouts use elements unless marked as bytes. Keep the buffers on the same
//! device as the stream. When a buffer stores device addresses, keep the allocations
//! it points to alive until the queued work has completed. For model-level inference,
//! start with [`crate::model::Model`].

#[cfg(feature = "inkling2")]
pub mod attention;
#[cfg(feature = "inkling2")]
pub mod conv;
pub mod cublaslt;
#[cfg(any(feature = "inkling2", feature = "legacy-qwen4"))]
pub mod draft;
#[cfg(feature = "inkling2")]
pub mod elementwise;
#[cfg(feature = "inkling2")]
pub mod experts;
#[cfg(feature = "inkling2")]
pub mod experts_rows;
#[cfg(feature = "legacy-qwen4")]
pub mod hint4;
pub mod linear;
#[cfg(any(feature = "inkling2", feature = "legacy-qwen4"))]
pub mod linear_fp8;
#[cfg(any(feature = "inkling2", feature = "legacy-qwen4"))]
pub mod linear_nvfp4;
#[cfg(any(feature = "inkling2", feature = "legacy-qwen4"))]
pub mod linear_rows;
#[cfg(feature = "inkling2")]
pub mod megakernel;
#[cfg(feature = "inkling2")]
pub mod misc;
#[cfg(feature = "inkling2")]
pub mod norm;
#[cfg(feature = "legacy-qwen4")]
pub mod qwen4;
#[cfg(feature = "inkling2")]
pub mod routing;
#[cfg(any(feature = "inkling2", feature = "legacy-qwen4"))]
pub mod sample;
#[cfg(feature = "inkling2")]
pub mod spec;
#[cfg(feature = "inkling2")]
pub mod vision;

#[cfg(any(feature = "inkling2", feature = "legacy-qwen4"))]
use std::{fmt, str::FromStr};

#[cfg(any(feature = "inkling2", feature = "legacy-qwen4"))]
use anyhow::{Context as _, ensure};
#[cfg(any(feature = "inkling2", feature = "legacy-qwen4"))]
use cudarc::driver::CudaViewMut;
use cudarc::driver::{CudaFunction, sys::CUfunction_attribute};

/// Checks that a device buffer has exact element/byte length `want`.
#[cfg(any(feature = "inkling2", feature = "legacy-qwen4"))]
pub(crate) fn check_len(name: &str, got: usize, want: usize) -> anyhow::Result<()> {
    ensure!(got == want, "{name} has {got} elements, expected {want}");
    Ok(())
}

/// Raises a kernel's dynamic shared memory limit to `bytes`.
pub(crate) fn set_max_dynamic_smem(func: &CudaFunction, bytes: usize) -> anyhow::Result<()> {
    func.set_attribute(
        CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        i32::try_from(bytes)?,
    )?;
    Ok(())
}

/// Quantized activation layout written by fused norm-quant epilogues
/// (`src/ops/include/quant_epilogue.cuh`).
#[cfg(any(feature = "inkling2", feature = "legacy-qwen4"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantFormat {
    /// Natural MXFP8: E4M3 values `[rows, k]` and UE8M0 block scales `[rows, k / 32]`.
    Mxfp8 = 1,
    /// Paired MXFP8: E4M3 values `[rows, k]` in `expert_gemm_q8_nvfp4` word order and
    /// UE8M0 block scales `[rows, k / 32]`.
    Mxfp8Paired = 2,
    /// NVFP4: E2M1 pairs `[rows, k / 2]`, E4M3 block scales `[rows, k / 16]`, and per-row
    /// F32 outer scales `[rows]` (`amax / 1536`).
    Nvfp4 = 3,
}

#[cfg(any(feature = "inkling2", feature = "legacy-qwen4"))]
impl QuantFormat {
    /// Mode constant passed to fused norm-quant kernels (`quant_epilogue::kQuant*`).
    #[must_use]
    pub const fn mode(self) -> i32 {
        self as i32
    }

    /// Quantized value bytes per row of `k` elements.
    #[must_use]
    pub const fn value_bytes(self, k: usize) -> usize {
        match self {
            Self::Mxfp8 | Self::Mxfp8Paired => k,
            Self::Nvfp4 => k / 2,
        }
    }

    /// Block-scale bytes per row of `k` elements.
    #[must_use]
    pub const fn scale_bytes(self, k: usize) -> usize {
        match self {
            Self::Mxfp8 | Self::Mxfp8Paired => k / 32,
            Self::Nvfp4 => k / 16,
        }
    }
}

/// Quantized activation destination for a fused norm-quant epilogue: `values` holds
/// `rows * format.value_bytes(2304)` bytes, `scales` holds `rows * format.scale_bytes(2304)`
/// bytes, and `outer` holds `rows` F32 outer scales (required for [`QuantFormat::Nvfp4`],
/// ignored for MXFP8 formats).
#[cfg(any(feature = "inkling2", feature = "legacy-qwen4"))]
pub struct QuantDest<'a> {
    /// Encoding and block scale layout to write.
    pub format: QuantFormat,
    /// Destination for the quantized activation bytes.
    pub values: CudaViewMut<'a, u8>,
    /// Destination for the per-block scale bytes.
    pub scales: CudaViewMut<'a, u8>,
    /// Destination for per-row F32 scales, required for NVFP4.
    pub outer: Option<CudaViewMut<'a, f32>>,
}

#[cfg(any(feature = "inkling2", feature = "legacy-qwen4"))]
impl QuantDest<'_> {
    pub(crate) fn check(&self, rows: usize, k: usize) -> anyhow::Result<()> {
        ensure!(
            crate::runtime_block_scaled_mma() || self.format != QuantFormat::Nvfp4,
            "NVFP4 activation quantization needs sm_120a, which this sm_89 build lacks"
        );
        let need_vals = rows * self.format.value_bytes(k);
        let need_scales = rows * self.format.scale_bytes(k);
        ensure!(
            self.values.len() == need_vals,
            "quantized values has {} bytes, expected {need_vals}",
            self.values.len()
        );
        ensure!(
            self.scales.len() == need_scales,
            "quantized scales has {} bytes, expected {need_scales}",
            self.scales.len()
        );
        if self.format == QuantFormat::Nvfp4 {
            let outer = self
                .outer
                .as_ref()
                .context("NVFP4 quantization requires an outer scale buffer")?;
            ensure!(
                outer.len() == rows,
                "quantized outer scales has {} elements, expected {rows}",
                outer.len()
            );
        } else if let Some(outer) = self.outer.as_ref() {
            ensure!(
                outer.len() == rows,
                "quantized outer scales has {} elements, expected {rows}",
                outer.len()
            );
        }
        Ok(())
    }

    pub(crate) fn check_strided(
        &self,
        rows: usize,
        k: usize,
        dst_stride: usize,
        col_offset: usize,
    ) -> anyhow::Result<()> {
        if dst_stride == k && col_offset == 0 {
            return self.check(rows, k);
        }
        ensure!(
            crate::runtime_block_scaled_mma(),
            "strided quantized destinations ({dst_stride}, offset {col_offset}) require block-scaled MXFP8"
        );
        ensure!(
            matches!(self.format, QuantFormat::Mxfp8 | QuantFormat::Mxfp8Paired),
            "strided quantized destinations ({dst_stride}, offset {col_offset}) are only supported for MXFP8"
        );
        ensure!(
            dst_stride >= k && dst_stride.is_multiple_of(32),
            "quantized dst_stride {dst_stride} must be >= {k} and a multiple of 32"
        );
        ensure!(
            col_offset + k <= dst_stride && col_offset.is_multiple_of(32),
            "quantized col_offset {col_offset} + {k} must be <= {dst_stride} and a multiple of 32"
        );
        let need_vals = (rows - 1) * dst_stride + col_offset + k;
        let need_scales = (rows - 1) * (dst_stride / 32) + (col_offset + k) / 32;
        ensure!(
            self.values.len() >= need_vals,
            "strided quantized values has {} bytes, need at least {need_vals}",
            self.values.len()
        );
        ensure!(
            self.scales.len() >= need_scales,
            "strided quantized scales has {} bytes, need at least {need_scales}",
            self.scales.len()
        );
        Ok(())
    }
}

/// How prefill multiplies its attention and dense products: in BF16 (F16 for attention's
/// weighted values), on the block-scaled FP8 tensor cores with activations quantized to E4M3,
/// or on Blackwell's native NVFP4 tensor cores for NVFP4 KV cache prefill attention
/// (`prefill_attention_fp4_mma`: NVFP4 `Q K^T` with FP8 `P V`). Lower-precision modes are
/// opt-in for prefill; decode never uses them.
#[cfg(any(feature = "inkling2", feature = "legacy-qwen4"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Products {
    /// BF16 products, with F16 for attention's weighted values.
    #[default]
    Bf16,
    /// FP8 tensor-core products, with activations quantized to E4M3.
    Fp8,
    /// Blackwell NVFP4 query-key products with FP8 weighted values in prefill attention.
    Fp4,
}

#[cfg(any(feature = "inkling2", feature = "legacy-qwen4"))]
impl FromStr for Products {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> anyhow::Result<Self> {
        match s {
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            "fp4" => Ok(Self::Fp4),
            _ => anyhow::bail!("unknown product format {s:?}; expected bf16, fp8 or fp4"),
        }
    }
}

#[cfg(any(feature = "inkling2", feature = "legacy-qwen4"))]
impl fmt::Display for Products {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Fp4 => "fp4",
        })
    }
}
