//! Optimized CUDA operators for HINT4L (`L4G16-H256-B256F`, 4.375 bpw) and
//! HINT4XL (`L4G16M8-H256-B256F`, 4.625 bpw), emitted from Laminar (`laminar_hint4.cubin`).
//!
//! Both formats store 4-bit lookup-table weight codes in one unified `m16n8k32`
//! paired-word buffer (produced once at load time via [`Hint4::repack_codes_paired`])
//! that serves both prefill Tensor Core MMA (`mma.sync.aligned.m16n8k32.s32.s8.s8.s32`)
//! and `B = 1` MoE decode GEMV (fused H256 BF16 prologue + W4A8 `dp4a` or W4A16 F32-accum)
//! with zero duplicate weight storage.

pub mod lut;

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, LaunchConfig,
    sys::CUfunction_attribute,
};
use half::{bf16, f16};

use crate::{
    gpu::{Cubins, DeviceIn, DeviceOut, KernelArgs, cubin},
    ops::check_len,
};

/// Block size of the H256 Walsh-Hadamard transform and `B256F` outer scales.
pub const BLOCK_K: usize = 256;
/// Fixed inner dimension of the `B = 1` MoE `gate_up_swiglu` decode kernels.
pub const DECODE_GATE_UP_K: usize = 2048;
/// Fixed inner dimension of the `B = 1` MoE `down_combine` decode kernels.
pub const DECODE_DOWN_K: usize = 512;
/// Maximum active experts per token supported by [`Hint4::moe_down_combine_decode`].
pub const MAX_DECODE_TOP_K: usize = 8;

/// Dynamic shared memory for `128x64` prefill tiles (GEMM and fused SwiGLU).
const PREFILL_128X64_SMEM_L: u32 = 3 * (128 * 32 + 64 * 64) + 2 * 128 * 8 + 256;
const PREFILL_128X64_SMEM_XL: u32 = 3 * (128 * 32 + 64 * 64) + 2 * 128 * 16 + 4096;
/// Dynamic shared memory for variable-length grouped MoE prefill/verify tiles
/// (includes `+ 512 B` double-buffered `xs_slots[2][64]` activation scales).
const GROUPED_GU_SMEM_L: u32 = PREFILL_128X64_SMEM_L + 64 * 8 + 512;
const GROUPED_GU_SMEM_XL: u32 = PREFILL_128X64_SMEM_XL + 64 * 8 + 512;
const GROUPED_DN_SMEM_L: u32 = PREFILL_128X64_SMEM_L + 64 * 4 + 512;
const GROUPED_DN_SMEM_XL: u32 = PREFILL_128X64_SMEM_XL + 64 * 4 + 512;
/// Dynamic shared memory for wide-K (`kTileK = 128`, 2-stage) grouped MoE prefill tiles.
const GROUPED_K128_GU_SMEM_XL: u32 = 2 * (128 * 64 + 64 * 128) + 2 * 128 * 32 + 4096 + 64 * 8 + 512;
const GROUPED_K128_DN_SMEM_XL: u32 = 2 * (128 * 64 + 64 * 128) + 2 * 128 * 32 + 4096 + 64 * 4 + 512;
/// Dynamic shared memory for `64x128` prefill tiles (GEMM and fused SwiGLU).
const PREFILL_64X128_SMEM_L: u32 = 3 * (64 * 32 + 128 * 64) + 2 * 64 * 8 + 256;
const PREFILL_64X128_SMEM_XL: u32 = 3 * (64 * 32 + 128 * 64) + 2 * 64 * 16 + 4096;

/// Dynamic shared memory for `B = 1` MoE decode kernels.
const DECODE_GU_SMEM_DP4A_L: u32 = 2048 + 64 + 256;
const DECODE_GU_SMEM_DP4A_XL: u32 = 2048 + 64 + 4096;
const DECODE_GU_SMEM_W4A16_L: u32 = 4096 + 256;
const DECODE_GU_SMEM_W4A16_XL: u32 = 4096 + 4096;

const DECODE_DN_SMEM_DP4A_L: u32 = 4096 + 64 + 256;
const DECODE_DN_SMEM_DP4A_XL: u32 = 4096 + 64 + 4096;
const DECODE_DN_SMEM_W4A16_L: u32 = 8192 + 256;
const DECODE_DN_SMEM_W4A16_XL: u32 = 8192 + 4096;

/// HINT4 quantization format variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hint4Variant {
    /// `L4G16-H256-B256F` (4.375 bpw): 16-row LUT, 4-bit selectors (`K / 32` bytes per row).
    Hint4L,
    /// `L4G16M8-H256-B256F` (4.625 bpw): 256-row LUT, 8-bit selectors (`K / 16` bytes per row).
    Hint4XL,
}

impl Hint4Variant {
    /// Selector bytes stored per weight row of inner dimension `k` (a multiple of [`BLOCK_K`]).
    #[must_use]
    pub const fn selector_bytes_per_row(self, k: usize) -> usize {
        match self {
            Self::Hint4L => k / 32,
            Self::Hint4XL => k / 16,
        }
    }

    /// Whether this variant uses the 256-row (`M8`) lookup table.
    #[must_use]
    pub const fn is_xl(self) -> bool {
        matches!(self, Self::Hint4XL)
    }
}

/// Activation precision mode for `B = 1` MoE decode kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hint4DecodeMode {
    /// Fused H256 rotation + symmetric `int8` quantization + `__dp4a` accumulation.
    Dp4a,
    /// Fused H256 rotation to exact FP16 + F32 accumulation (zero activation quant error).
    W4A16,
}

/// Prefill Tensor Core tile geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hint4PrefillTile {
    /// `128N x 64M` (256 threads, 8 warps): optimal for smaller token counts (`m_e < 256`).
    Tile128x64,
    /// `64N x 128M` (128 threads, 4 warps): 2x weight reuse, peak throughput for `m_e >= 256`.
    Tile64x128,
}

impl Hint4PrefillTile {
    /// Selects the highest-throughput tile for `m_e` tokens per expert.
    #[must_use]
    pub const fn for_tokens(m_e: usize) -> Self {
        if m_e >= 256 {
            Self::Tile64x128
        } else {
            Self::Tile128x64
        }
    }
}

/// Loaded HINT4L and HINT4XL CUDA kernels.
#[derive(Debug)]
pub struct Hint4 {
    h256_quant_b256f: CudaFunction,
    h256_quant_b256f_rm: CudaFunction,
    h256_rot_bf16_to_f16: CudaFunction,
    repack_codes_paired: CudaFunction,
    hint4l_gemm_128x64: CudaFunction,
    hint4l_gemm_64x128: CudaFunction,
    hint4xl_gemm_128x64: CudaFunction,
    hint4xl_gemm_64x128: CudaFunction,
    hint4l_swiglu_prefill_128x64: CudaFunction,
    hint4l_swiglu_prefill_64x128: CudaFunction,
    hint4xl_swiglu_prefill_128x64: CudaFunction,
    hint4xl_swiglu_prefill_64x128: CudaFunction,
    hint4l_gu_decode_dp4a: CudaFunction,
    hint4xl_gu_decode_dp4a: CudaFunction,
    hint4l_gu_decode_w4a16: CudaFunction,
    hint4xl_gu_decode_w4a16: CudaFunction,
    hint4l_dn_decode_dp4a: CudaFunction,
    hint4xl_dn_decode_dp4a: CudaFunction,
    hint4l_dn_decode_w4a16: CudaFunction,
    hint4xl_dn_decode_w4a16: CudaFunction,
    hint4l_gu_grouped: CudaFunction,
    hint4xl_gu_grouped: CudaFunction,
    hint4l_dn_grouped: CudaFunction,
    hint4xl_dn_grouped: CudaFunction,
    hint4xl_gu_grouped_k128: CudaFunction,
    hint4xl_dn_grouped_k128: CudaFunction,
    /// Resident 256-row (`4096 B`) `HINT4XL` LUT uploaded once for Laminar `stdlib_hint4xl_*` kernels.
    lut_xl: CudaSlice<i8>,
}

impl Hint4 {
    /// Loads the embedded Laminar HINT4 cubin on `ctx`.
    pub fn load(ctx: &Arc<CudaContext>) -> anyhow::Result<Self> {
        Self::load_with(ctx, &Cubins::default())
    }

    pub(crate) fn load_with(ctx: &Arc<CudaContext>, cubins: &Cubins<'_>) -> anyhow::Result<Self> {
        let module = cubins.load(ctx, "laminar_hint4", cubin!("laminar_hint4"))?;
        let init_stream = ctx.default_stream();
        let lut_host: Vec<i8> = lut::LUT_G16_M8.iter().flatten().copied().collect();
        let lut_xl = init_stream
            .clone_htod(&lut_host)
            .context("uploading HINT4XL 256-row LUT for Laminar kernels")?;
        init_stream.synchronize()?;
        let f = |name: &str| cubins.load_function(ctx, &module, name);
        let load_smem = |name: &str, shared: u32| -> anyhow::Result<CudaFunction> {
            let func = f(name)?;
            cubins.set_default_dynamic_smem(name, &func, usize::try_from(shared)?)?;
            if shared > 32_768 && shared <= 51_200 {
                // On sm_89 and sm_120a (100 KiB SMEM/SM, 64 KiB default carveout), prefer 100%
                // SMEM carveout so 33–47 KiB/CTA tiles achieve maximum CTAs/SM (2 CTAs/SM for
                // 45–46 KiB wide-K `128x64` prefill tiles).
                func.set_attribute(
                    CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    100,
                )?;
            }
            Ok(func)
        };
        Ok(Self {
            h256_quant_b256f: f("hint4_h256_quant_b256f")?,
            h256_quant_b256f_rm: f("hint4_h256_quant_b256f_rm")?,
            h256_rot_bf16_to_f16: f("hint4_h256_rot_bf16_to_f16")?,
            repack_codes_paired: f("hint4_repack_codes_paired")?,
            hint4l_gemm_128x64: load_smem("hint4l_gemm_b256f_128x64", PREFILL_128X64_SMEM_L)?,
            hint4l_gemm_64x128: load_smem("hint4l_gemm_b256f_64x128", PREFILL_64X128_SMEM_L)?,
            hint4xl_gemm_128x64: load_smem("hint4xl_gemm_b256f_128x64", PREFILL_128X64_SMEM_XL)?,
            hint4xl_gemm_64x128: load_smem("hint4xl_gemm_b256f_64x128", PREFILL_64X128_SMEM_XL)?,
            hint4l_swiglu_prefill_128x64: load_smem(
                "hint4l_moe_gate_up_swiglu_prefill_128x64",
                PREFILL_128X64_SMEM_L,
            )?,
            hint4l_swiglu_prefill_64x128: load_smem(
                "hint4l_moe_gate_up_swiglu_prefill_64x128",
                PREFILL_64X128_SMEM_L,
            )?,
            hint4xl_swiglu_prefill_128x64: load_smem(
                "hint4xl_moe_gate_up_swiglu_prefill_128x64",
                PREFILL_128X64_SMEM_XL,
            )?,
            hint4xl_swiglu_prefill_64x128: load_smem(
                "hint4xl_moe_gate_up_swiglu_prefill_64x128",
                PREFILL_64X128_SMEM_XL,
            )?,
            hint4l_gu_decode_dp4a: f("hint4l_moe_gate_up_swiglu_decode_dp4a")?,
            hint4xl_gu_decode_dp4a: f("stdlib_hint4xl_gate_up_dp4a")?,
            hint4l_gu_decode_w4a16: f("hint4l_moe_gate_up_swiglu_decode_w4a16")?,
            hint4xl_gu_decode_w4a16: f("hint4xl_moe_gate_up_swiglu_decode_w4a16")?,
            hint4l_dn_decode_dp4a: f("hint4l_moe_down_combine_decode_dp4a")?,
            hint4xl_dn_decode_dp4a: f("stdlib_hint4xl_down_combine_dp4a")?,
            hint4l_dn_decode_w4a16: f("hint4l_moe_down_combine_decode_w4a16")?,
            hint4xl_dn_decode_w4a16: f("hint4xl_moe_down_combine_decode_w4a16")?,
            hint4l_gu_grouped: load_smem("hint4l_moe_gate_up_swiglu_grouped", GROUPED_GU_SMEM_L)?,
            hint4xl_gu_grouped: load_smem(
                "hint4xl_moe_gate_up_swiglu_grouped",
                GROUPED_GU_SMEM_XL,
            )?,
            hint4l_dn_grouped: load_smem("hint4l_moe_down_grouped", GROUPED_DN_SMEM_L)?,
            hint4xl_dn_grouped: load_smem("hint4xl_moe_down_grouped", GROUPED_DN_SMEM_XL)?,
            hint4xl_gu_grouped_k128: load_smem(
                "hint4xl_moe_gate_up_swiglu_grouped_k128",
                GROUPED_K128_GU_SMEM_XL,
            )?,
            hint4xl_dn_grouped_k128: load_smem(
                "hint4xl_moe_down_grouped_k128",
                GROUPED_K128_DN_SMEM_XL,
            )?,
            lut_xl,
        })
    }

    /// Applies the H256 randomized Walsh-Hadamard transform and symmetric `int8` `B256F`
    /// quantization to `x` (`[m, k]` BF16), writing row-major codes `xq` (`[m, k]`) and
    /// block-major F32 scales `xs_bm` (`[k / 256, m]`).
    pub fn h256_quant_b256f(
        &self,
        stream: &CudaStream,
        x: &impl DeviceIn<bf16>,
        xq: &mut impl DeviceOut<i8>,
        xs_bm: &mut impl DeviceOut<f32>,
        m: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(m > 0, "h256_quant_b256f requires m > 0");
        ensure!(
            k > 0 && k.is_multiple_of(BLOCK_K),
            "h256_quant_b256f requires k multiple of {BLOCK_K}, got {k}"
        );
        let x = x.view();
        let mut xq = xq.view_mut();
        let mut xs_bm = xs_bm.view_mut();
        check_len("x", x.len(), m * k)?;
        check_len("xq", xq.len(), m * k)?;
        check_len("xs_bm", xs_bm.len(), m * (k / BLOCK_K))?;

        let warps = m * (k / BLOCK_K);
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(warps.div_ceil(4)).context("grid overflow")?,
                1,
                1,
            ),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr_mut(&mut xq, stream)
            .ptr_mut(&mut xs_bm, stream)
            .i32(i32::try_from(m)?)
            .i32(i32::try_from(k)?);
        // SAFETY: arguments match `hint4_h256_quant_b256f(const bf16*, int8_t*, float*, int, int)`
        // and all buffer lengths were verified above.
        unsafe { args.launch(stream, &self.h256_quant_b256f, cfg) }
    }

    /// Applies H256 rotation + symmetric `int8` quantization (`[m, k]` two's-complement bytes in
    /// `xq`) with row-major F32 scales `xs_rm` (`[m, k / 256]`) for variable-length grouped MoE.
    pub fn h256_quant_b256f_rm(
        &self,
        stream: &CudaStream,
        x: &impl DeviceIn<bf16>,
        xq: &mut impl DeviceOut<u8>,
        xs_rm: &mut impl DeviceOut<f32>,
        m: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(m > 0, "h256_quant_b256f_rm requires m > 0");
        ensure!(
            k > 0 && k.is_multiple_of(BLOCK_K),
            "h256_quant_b256f_rm requires k multiple of {BLOCK_K}, got {k}"
        );
        let x = x.view();
        let mut xq = xq.view_mut();
        let mut xs_rm = xs_rm.view_mut();
        ensure!(x.len() >= m * k, "x too short for {m}x{k}");
        ensure!(xq.len() >= m * k, "xq too short for {m}x{k}");
        ensure!(
            xs_rm.len() >= m * (k / BLOCK_K),
            "xs_rm too short for {m}x{}",
            k / BLOCK_K
        );

        let warps = m * (k / BLOCK_K);
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(warps.div_ceil(4)).context("grid overflow")?,
                1,
                1,
            ),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr_mut(&mut xq, stream)
            .ptr_mut(&mut xs_rm, stream)
            .i32(i32::try_from(m)?)
            .i32(i32::try_from(k)?);
        // SAFETY: arguments match `hint4_h256_quant_b256f_rm(const bf16*, int8_t*, float*, int, int)`
        // and all buffer bounds were verified above.
        unsafe { args.launch(stream, &self.h256_quant_b256f_rm, cfg) }
    }

    /// Applies the H256 randomized Walsh-Hadamard transform to `x` (`[m, k]` BF16) and writes
    /// exact FP16 rotated activations `out` (`[m, k]`).
    pub fn h256_rot_bf16_to_f16(
        &self,
        stream: &CudaStream,
        x: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<f16>,
        m: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(m > 0, "h256_rot_bf16_to_f16 requires m > 0");
        ensure!(
            k > 0 && k.is_multiple_of(BLOCK_K),
            "h256_rot_bf16_to_f16 requires k multiple of {BLOCK_K}, got {k}"
        );
        let x = x.view();
        let mut out = out.view_mut();
        check_len("x", x.len(), m * k)?;
        check_len("out", out.len(), m * k)?;

        let warps = m * (k / BLOCK_K);
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(warps.div_ceil(4)).context("grid overflow")?,
                1,
                1,
            ),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr_mut(&mut out, stream)
            .i32(i32::try_from(m)?)
            .i32(i32::try_from(k)?);
        // SAFETY: arguments match `hint4_h256_rot_bf16_to_f16(const bf16*, __half*, int, int)`
        // and all buffer lengths were verified above.
        unsafe { args.launch(stream, &self.h256_rot_bf16_to_f16, cfg) }
    }

    /// Repacks contiguous on-disk HINT4 4-bit weight codes (`[total_rows, k / 2]`) into the
    /// unified `m16n8k32` paired-word layout shared by prefill MMA and `B = 1` decode GEMV.
    pub fn repack_codes_paired(
        &self,
        stream: &CudaStream,
        src: &impl DeviceIn<u8>,
        dst: &mut impl DeviceOut<u8>,
        total_rows: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            total_rows > 0,
            "repack_codes_paired requires total_rows > 0"
        );
        ensure!(
            k > 0 && k.is_multiple_of(32),
            "repack_codes_paired requires k multiple of 32, got {k}"
        );
        let src = src.view();
        let mut dst = dst.view_mut();
        let want = total_rows
            .checked_mul(k / 2)
            .context("weight byte count overflow")?;
        check_len("src", src.len(), want)?;
        check_len("dst", dst.len(), want)?;

        let total_chunks = total_rows * (k / 32);
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(total_chunks.div_ceil(256)).context("grid overflow")?,
                1,
                1,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&src, stream)
            .ptr_mut(&mut dst, stream)
            .i32(i32::try_from(total_rows)?)
            .i32(i32::try_from(k)?);
        // SAFETY: arguments match `hint4_repack_codes_paired(const uint8_t*, uint8_t*, int, int)`
        // and `src`/`dst` lengths were verified above.
        unsafe { args.launch(stream, &self.repack_codes_paired, cfg) }
    }

    /// Grouped or dense (`experts = 1`) HINT4 prefill Tensor Core GEMM (`Out = X @ W^T`):
    /// - `x`: `[experts, m_e, k]` `i8` H256-quantized activations
    /// - `xs`: `[experts, k / 256, m_e]` block-major F32 activation scales
    /// - `w`: `[experts, n, k / 2]` paired-layout weight codes from [`Self::repack_codes_paired`]
    /// - `wsel`: `[experts, n, variant.selector_bytes_per_row(k)]` LUT selectors
    /// - `ws`: `[experts, k / 256, n]` block-major F32 weight scales
    /// - `out`: `[experts, m_e, n]` BF16 outputs
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the GEMM kernel signature"
    )]
    pub fn gemm_b256f(
        &self,
        stream: &CudaStream,
        variant: Hint4Variant,
        tile: Hint4PrefillTile,
        x: &impl DeviceIn<i8>,
        xs: &impl DeviceIn<f32>,
        w: &impl DeviceIn<u8>,
        wsel: &impl DeviceIn<u8>,
        ws: &impl DeviceIn<f32>,
        out: &mut impl DeviceOut<bf16>,
        experts: usize,
        m_e: usize,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(experts > 0 && m_e > 0 && n > 0, "empty GEMM dimensions");
        ensure!(
            k > 0 && k.is_multiple_of(BLOCK_K),
            "gemm_b256f requires k multiple of {BLOCK_K}, got {k}"
        );
        let blocks_k = k / BLOCK_K;
        let x = x.view();
        let xs = xs.view();
        let w = w.view();
        let wsel = wsel.view();
        let ws = ws.view();
        let mut out = out.view_mut();
        check_len("x", x.len(), experts * m_e * k)?;
        check_len("xs", xs.len(), experts * blocks_k * m_e)?;
        check_len("w", w.len(), experts * n * (k / 2))?;
        check_len(
            "wsel",
            wsel.len(),
            experts * n * variant.selector_bytes_per_row(k),
        )?;
        check_len("ws", ws.len(), experts * blocks_k * n)?;
        check_len("out", out.len(), experts * m_e * n)?;

        let (func, tile_n, tile_t, threads, smem) = match (variant, tile) {
            (Hint4Variant::Hint4L, Hint4PrefillTile::Tile128x64) => (
                &self.hint4l_gemm_128x64,
                128,
                64,
                256,
                PREFILL_128X64_SMEM_L,
            ),
            (Hint4Variant::Hint4L, Hint4PrefillTile::Tile64x128) => (
                &self.hint4l_gemm_64x128,
                64,
                128,
                128,
                PREFILL_64X128_SMEM_L,
            ),
            (Hint4Variant::Hint4XL, Hint4PrefillTile::Tile128x64) => (
                &self.hint4xl_gemm_128x64,
                128,
                64,
                256,
                PREFILL_128X64_SMEM_XL,
            ),
            (Hint4Variant::Hint4XL, Hint4PrefillTile::Tile64x128) => (
                &self.hint4xl_gemm_64x128,
                64,
                128,
                128,
                PREFILL_64X128_SMEM_XL,
            ),
        };
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(n.div_ceil(tile_n)).context("grid.x overflow")?,
                u32::try_from(m_e.div_ceil(tile_t)).context("grid.y overflow")?,
                u32::try_from(experts).context("grid.z overflow")?,
            ),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: smem,
        };
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(&xs, stream)
            .ptr(&w, stream)
            .ptr(&wsel, stream)
            .ptr(&ws, stream)
            .ptr_mut(&mut out, stream)
            .i32(i32::try_from(m_e)?)
            .i32(i32::try_from(n)?)
            .i32(i32::try_from(k)?);
        // SAFETY: arguments match `hint4{l,xl}_gemm_b256f_{128x64,64x128}` and all buffer sizes
        // were verified above.
        unsafe { args.launch(stream, func, cfg) }
    }

    /// Fused MoE `gate_up` + SwiGLU prefill grouped Tensor Core GEMM:
    /// computes `Mid = silu(bf16(X @ W_gate^T)) * bf16(X @ W_up^T)` while sharing one SMEM `X`
    /// tile across `gate` and `up` and writing vectorized `[experts, m_e, inter]` BF16 outputs.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the GEMM kernel signature"
    )]
    pub fn moe_gate_up_swiglu_prefill(
        &self,
        stream: &CudaStream,
        variant: Hint4Variant,
        tile: Hint4PrefillTile,
        x: &impl DeviceIn<i8>,
        xs: &impl DeviceIn<f32>,
        w_gu: &impl DeviceIn<u8>,
        sel_gu: &impl DeviceIn<u8>,
        sc_gu: &impl DeviceIn<f32>,
        mid: &mut impl DeviceOut<bf16>,
        experts: usize,
        m_e: usize,
        inter: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            experts > 0 && m_e > 0 && inter > 0,
            "empty SwiGLU GEMM dimensions"
        );
        ensure!(
            inter.is_multiple_of(8),
            "moe_gate_up_swiglu_prefill requires inter multiple of 8, got {inter}"
        );
        ensure!(
            k > 0 && k.is_multiple_of(BLOCK_K),
            "moe_gate_up_swiglu_prefill requires k multiple of {BLOCK_K}, got {k}"
        );
        let blocks_k = k / BLOCK_K;
        let total_n = 2 * inter;
        let x = x.view();
        let xs = xs.view();
        let w_gu = w_gu.view();
        let sel_gu = sel_gu.view();
        let sc_gu = sc_gu.view();
        let mut mid = mid.view_mut();
        check_len("x", x.len(), experts * m_e * k)?;
        check_len("xs", xs.len(), experts * blocks_k * m_e)?;
        check_len("w_gu", w_gu.len(), experts * total_n * (k / 2))?;
        check_len(
            "sel_gu",
            sel_gu.len(),
            experts * total_n * variant.selector_bytes_per_row(k),
        )?;
        check_len("sc_gu", sc_gu.len(), experts * blocks_k * total_n)?;
        check_len("mid", mid.len(), experts * m_e * inter)?;

        let (func, half_n, tile_t, threads, smem) = match (variant, tile) {
            (Hint4Variant::Hint4L, Hint4PrefillTile::Tile128x64) => (
                &self.hint4l_swiglu_prefill_128x64,
                64,
                64,
                256,
                PREFILL_128X64_SMEM_L,
            ),
            (Hint4Variant::Hint4L, Hint4PrefillTile::Tile64x128) => (
                &self.hint4l_swiglu_prefill_64x128,
                32,
                128,
                128,
                PREFILL_64X128_SMEM_L,
            ),
            (Hint4Variant::Hint4XL, Hint4PrefillTile::Tile128x64) => (
                &self.hint4xl_swiglu_prefill_128x64,
                64,
                64,
                256,
                PREFILL_128X64_SMEM_XL,
            ),
            (Hint4Variant::Hint4XL, Hint4PrefillTile::Tile64x128) => (
                &self.hint4xl_swiglu_prefill_64x128,
                32,
                128,
                128,
                PREFILL_64X128_SMEM_XL,
            ),
        };
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(inter.div_ceil(half_n)).context("grid.x overflow")?,
                u32::try_from(m_e.div_ceil(tile_t)).context("grid.y overflow")?,
                u32::try_from(experts).context("grid.z overflow")?,
            ),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: smem,
        };
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(&xs, stream)
            .ptr(&w_gu, stream)
            .ptr(&sel_gu, stream)
            .ptr(&sc_gu, stream)
            .ptr_mut(&mut mid, stream)
            .i32(i32::try_from(m_e)?)
            .i32(i32::try_from(inter)?)
            .i32(i32::try_from(k)?);
        // SAFETY: arguments match `hint4{l,xl}_moe_gate_up_swiglu_prefill_{128x64,64x128}` and
        // all buffer lengths were verified above.
        unsafe { args.launch(stream, func, cfg) }
    }

    /// `B = 1` MoE `gate_up_swiglu` decode GEMV with fused H256 BF16 prologue and pre-H256 DRAM
    /// prefetch (`K = 2048`):
    /// - `x_bf16`: `[2048]` unrotated BF16 activation
    /// - `topk_ids`: `[top_k]` active expert indices in `0..experts`
    /// - `w_gu`: `[experts, 2 * inter, 1024]` paired-layout weight codes
    /// - `sel_gu`: `[experts, 2 * inter, variant.selector_bytes_per_row(2048)]`
    /// - `sc_gu`: `[experts, 2 * inter, 8]` row-major F32 `B256F` scales
    /// - `mid`: `[top_k, inter]` BF16 SwiGLU outputs
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the decode kernel signature"
    )]
    pub fn moe_gate_up_swiglu_decode(
        &self,
        stream: &CudaStream,
        variant: Hint4Variant,
        mode: Hint4DecodeMode,
        x_bf16: &impl DeviceIn<bf16>,
        topk_ids: &impl DeviceIn<i32>,
        w_gu: &impl DeviceIn<u8>,
        sel_gu: &impl DeviceIn<u8>,
        sc_gu: &impl DeviceIn<f32>,
        mid: &mut impl DeviceOut<bf16>,
        experts: usize,
        inter: usize,
        top_k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            experts > 0 && inter > 0 && top_k > 0,
            "empty decode dimensions"
        );
        let x_bf16 = x_bf16.view();
        let topk_ids = topk_ids.view();
        let w_gu = w_gu.view();
        let sel_gu = sel_gu.view();
        let sc_gu = sc_gu.view();
        let mut mid = mid.view_mut();
        let total_rows = experts * 2 * inter;
        ensure!(
            x_bf16.len() >= DECODE_GATE_UP_K,
            "x_bf16 has {} elements, need at least {DECODE_GATE_UP_K}",
            x_bf16.len()
        );
        ensure!(
            topk_ids.len() >= top_k,
            "topk_ids has {} elements, need at least {top_k}",
            topk_ids.len()
        );
        check_len("w_gu", w_gu.len(), total_rows * (DECODE_GATE_UP_K / 2))?;
        check_len(
            "sel_gu",
            sel_gu.len(),
            total_rows * variant.selector_bytes_per_row(DECODE_GATE_UP_K),
        )?;
        check_len(
            "sc_gu",
            sc_gu.len(),
            total_rows * (DECODE_GATE_UP_K / BLOCK_K),
        )?;
        ensure!(
            mid.len() >= top_k * inter,
            "mid has {} elements, need at least {}",
            mid.len(),
            top_k * inter
        );

        let (func, smem) = match (variant, mode) {
            (Hint4Variant::Hint4L, Hint4DecodeMode::Dp4a) => {
                (&self.hint4l_gu_decode_dp4a, DECODE_GU_SMEM_DP4A_L)
            }
            (Hint4Variant::Hint4XL, Hint4DecodeMode::Dp4a) => {
                (&self.hint4xl_gu_decode_dp4a, DECODE_GU_SMEM_DP4A_XL)
            }
            (Hint4Variant::Hint4L, Hint4DecodeMode::W4A16) => {
                (&self.hint4l_gu_decode_w4a16, DECODE_GU_SMEM_W4A16_L)
            }
            (Hint4Variant::Hint4XL, Hint4DecodeMode::W4A16) => {
                (&self.hint4xl_gu_decode_w4a16, DECODE_GU_SMEM_W4A16_XL)
            }
        };
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(inter.div_ceil(16)).context("grid.x overflow")?,
                u32::try_from(top_k).context("grid.y overflow")?,
                1,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        let mut args = KernelArgs::default();
        if matches!(
            (variant, mode),
            (Hint4Variant::Hint4XL, Hint4DecodeMode::Dp4a)
        ) {
            let lut_xl = self.lut_xl.as_view();
            args.ptr(&x_bf16, stream)
                .ptr(&topk_ids, stream)
                .ptr(&w_gu, stream)
                .ptr(&sel_gu, stream)
                .ptr(&sc_gu, stream)
                .ptr(&lut_xl, stream)
                .ptr_mut(&mut mid, stream)
                .i32(i32::try_from(inter)?)
                .i32(i32::try_from(DECODE_GATE_UP_K)?);
        } else {
            args.ptr(&x_bf16, stream)
                .ptr(&topk_ids, stream)
                .ptr(&w_gu, stream)
                .ptr(&sel_gu, stream)
                .ptr(&sc_gu, stream)
                .ptr_mut(&mut mid, stream)
                .i32(i32::try_from(inter)?);
        }
        // SAFETY: arguments match `stdlib_hint4xl_gate_up_dp4a` (Laminar) or
        // `hint4{l,xl}_moe_gate_up_swiglu_decode_{dp4a,w4a16}`, all buffer lengths were verified
        // above, `topk_ids` indices lie in `0..experts`, and only read-only LUT data is preloaded
        // before `pdl_wait()`.
        unsafe { args.launch_pdl(stream, func, cfg) }
    }

    /// `B = 1` MoE `down_combine` decode GEMV with fused H256 BF16 prologue and pre-H256 expert-0
    /// DRAM prefetch (`K = 512`, `1 <= top_k <= 8`):
    /// - `mid_bf16`: `[top_k, 512]` unrotated BF16 expert intermediates
    /// - `topk_ids`: `[top_k]` active expert indices in `0..experts`
    /// - `topk_weights`: `[top_k]` F32 routing weights
    /// - `w_dn`: `[experts, hidden, 256]` paired-layout weight codes
    /// - `sel_dn`: `[experts, hidden, variant.selector_bytes_per_row(512)]`
    /// - `sc_dn`: `[experts, hidden, 2]` row-major F32 `B256F` scales
    /// - `out`: `[hidden]` BF16 combined MoE output
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the decode kernel signature"
    )]
    pub fn moe_down_combine_decode(
        &self,
        stream: &CudaStream,
        variant: Hint4Variant,
        mode: Hint4DecodeMode,
        mid_bf16: &impl DeviceIn<bf16>,
        topk_ids: &impl DeviceIn<i32>,
        topk_weights: &impl DeviceIn<f32>,
        w_dn: &impl DeviceIn<u8>,
        sel_dn: &impl DeviceIn<u8>,
        sc_dn: &impl DeviceIn<f32>,
        shared_out: Option<&CudaView<'_, bf16>>,
        shared_gate: Option<&CudaView<'_, bf16>>,
        out: &mut impl DeviceOut<bf16>,
        experts: usize,
        hidden: usize,
        top_k: usize,
    ) -> anyhow::Result<()> {
        ensure!(experts > 0 && hidden > 0, "empty down_combine dimensions");
        ensure!(
            (1..=MAX_DECODE_TOP_K).contains(&top_k),
            "moe_down_combine_decode requires top_k in 1..={MAX_DECODE_TOP_K}, got {top_k}"
        );
        let mid_bf16 = mid_bf16.view();
        let topk_ids = topk_ids.view();
        let topk_weights = topk_weights.view();
        let w_dn = w_dn.view();
        let sel_dn = sel_dn.view();
        let sc_dn = sc_dn.view();
        let mut out = out.view_mut();
        let total_rows = experts * hidden;
        ensure!(
            mid_bf16.len() >= top_k * DECODE_DOWN_K,
            "mid_bf16 too short for {top_k}x{DECODE_DOWN_K}"
        );
        ensure!(topk_ids.len() >= top_k, "topk_ids too short");
        ensure!(topk_weights.len() >= top_k, "topk_weights too short");
        check_len("w_dn", w_dn.len(), total_rows * (DECODE_DOWN_K / 2))?;
        check_len(
            "sel_dn",
            sel_dn.len(),
            total_rows * variant.selector_bytes_per_row(DECODE_DOWN_K),
        )?;
        check_len("sc_dn", sc_dn.len(), total_rows * (DECODE_DOWN_K / BLOCK_K))?;
        ensure!(
            out.len() >= hidden,
            "out has {} elements, need at least {hidden}",
            out.len()
        );
        if let Some(so) = shared_out {
            ensure!(so.len() >= hidden, "shared_out too short");
        }
        if let Some(sg) = shared_gate {
            ensure!(!sg.is_empty(), "shared_gate is empty");
        }

        let (func, smem) = match (variant, mode) {
            (Hint4Variant::Hint4L, Hint4DecodeMode::Dp4a) => {
                (&self.hint4l_dn_decode_dp4a, DECODE_DN_SMEM_DP4A_L)
            }
            (Hint4Variant::Hint4XL, Hint4DecodeMode::Dp4a) => {
                (&self.hint4xl_dn_decode_dp4a, DECODE_DN_SMEM_DP4A_XL)
            }
            (Hint4Variant::Hint4L, Hint4DecodeMode::W4A16) => {
                (&self.hint4l_dn_decode_w4a16, DECODE_DN_SMEM_W4A16_L)
            }
            (Hint4Variant::Hint4XL, Hint4DecodeMode::W4A16) => {
                (&self.hint4xl_dn_decode_w4a16, DECODE_DN_SMEM_W4A16_XL)
            }
        };
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(hidden.div_ceil(16)).context("grid.x overflow")?,
                1,
                1,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        let mut args = KernelArgs::default();
        if matches!(
            (variant, mode),
            (Hint4Variant::Hint4XL, Hint4DecodeMode::Dp4a)
        ) {
            let lut_xl = self.lut_xl.as_view();
            args.ptr(&mid_bf16, stream)
                .ptr(&topk_ids, stream)
                .ptr(&topk_weights, stream)
                .ptr(&w_dn, stream)
                .ptr(&sel_dn, stream)
                .ptr(&sc_dn, stream)
                .ptr(&lut_xl, stream)
                .opt(shared_out, stream)
                .opt(shared_gate, stream)
                .ptr_mut(&mut out, stream)
                .i32(i32::try_from(hidden)?)
                .i32(i32::try_from(top_k)?)
                .i32(i32::try_from(DECODE_DOWN_K)?);
        } else {
            args.ptr(&mid_bf16, stream)
                .ptr(&topk_ids, stream)
                .ptr(&topk_weights, stream)
                .ptr(&w_dn, stream)
                .ptr(&sel_dn, stream)
                .ptr(&sc_dn, stream)
                .opt(shared_out, stream)
                .opt(shared_gate, stream)
                .ptr_mut(&mut out, stream)
                .i32(i32::try_from(hidden)?)
                .i32(i32::try_from(top_k)?);
        }
        // SAFETY: arguments match `stdlib_hint4xl_down_combine_dp4a` (Laminar) or
        // `hint4{l,xl}_moe_down_combine_decode_{dp4a,w4a16}`, all buffer bounds were verified
        // above, `topk_ids` indices lie in `0..experts`, and `topk_ids`/`topk_weights` are written
        // strictly before `gate_up`'s `pdl_wait() -> pdl_trigger()`.
        unsafe { args.launch_pdl(stream, func, cfg) }
    }

    /// Variable-length expert-grouped MoE `gate_up + SwiGLU` prefill/verify kernel driven by
    /// `qwen4_expert_group`'s `perm`, `tiles`, and `group_counts`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the grouped MoE kernel signature"
    )]
    pub fn moe_gate_up_swiglu_grouped(
        &self,
        stream: &CudaStream,
        variant: Hint4Variant,
        x_i8: &impl DeviceIn<u8>,
        xs_rm: &impl DeviceIn<f32>,
        w_gu: &impl DeviceIn<u8>,
        sel_gu: &impl DeviceIn<u8>,
        sc_gu: &impl DeviceIn<f32>,
        mid: &mut impl DeviceOut<bf16>,
        perm: &impl DeviceIn<i32>,
        tiles: &impl DeviceIn<i32>,
        group_counts: &impl DeviceIn<i32>,
        max_tiles: usize,
        inter: usize,
        k: usize,
        top_k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            inter > 0 && inter.is_multiple_of(8) && k > 0 && k.is_multiple_of(BLOCK_K) && top_k > 0,
            "invalid grouped gate_up dims inter={inter}, k={k}, top_k={top_k}"
        );
        let x_i8 = x_i8.view();
        let xs_rm = xs_rm.view();
        let w_gu = w_gu.view();
        let sel_gu = sel_gu.view();
        let sc_gu = sc_gu.view();
        let mut mid = mid.view_mut();
        let perm = perm.view();
        let tiles = tiles.view();
        let group_counts = group_counts.view();
        let (func, smem) = match variant {
            Hint4Variant::Hint4L => (&self.hint4l_gu_grouped, GROUPED_GU_SMEM_L),
            Hint4Variant::Hint4XL if max_tiles >= 384 => {
                (&self.hint4xl_gu_grouped_k128, GROUPED_K128_GU_SMEM_XL)
            }
            Hint4Variant::Hint4XL => (&self.hint4xl_gu_grouped, GROUPED_GU_SMEM_XL),
        };
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(inter.div_ceil(64)).context("grid.x overflow")?,
                u32::try_from(max_tiles).context("grid.y overflow")?,
                1,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        let mut args = KernelArgs::default();
        args.ptr(&x_i8, stream)
            .ptr(&xs_rm, stream)
            .ptr(&w_gu, stream)
            .ptr(&sel_gu, stream)
            .ptr(&sc_gu, stream)
            .ptr_mut(&mut mid, stream)
            .ptr(&perm, stream)
            .ptr(&tiles, stream)
            .ptr(&group_counts, stream)
            .i32(i32::try_from(inter)?)
            .i32(i32::try_from(k)?)
            .i32(i32::try_from(top_k)?);
        // SAFETY: arguments match `hint4{l,xl}_moe_gate_up_swiglu_grouped`, `tiles`/`perm` are
        // finalized by `qwen4_expert_group` strictly before the non-PDL `h256_quant_b256f_rm`
        // issues `pdl_trigger()`, and only weights/selectors/LUT/tile metadata are read before
        // `pdl_wait()`.
        unsafe { args.launch_pdl(stream, func, cfg) }
    }

    /// Variable-length expert-grouped MoE `down` prefill/verify kernel driven by
    /// `qwen4_expert_group`'s `perm`, `tiles`, and `group_counts`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the grouped MoE kernel signature"
    )]
    pub fn moe_down_grouped(
        &self,
        stream: &CudaStream,
        variant: Hint4Variant,
        mid_i8: &impl DeviceIn<u8>,
        mid_s_rm: &impl DeviceIn<f32>,
        w_dn: &impl DeviceIn<u8>,
        sel_dn: &impl DeviceIn<u8>,
        sc_dn: &impl DeviceIn<f32>,
        down_pair: &mut impl DeviceOut<bf16>,
        perm: &impl DeviceIn<i32>,
        tiles: &impl DeviceIn<i32>,
        group_counts: &impl DeviceIn<i32>,
        max_tiles: usize,
        hidden: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            hidden > 0 && hidden.is_multiple_of(8) && k > 0 && k.is_multiple_of(BLOCK_K),
            "invalid grouped down dims hidden={hidden}, k={k}"
        );
        let mid_i8 = mid_i8.view();
        let mid_s_rm = mid_s_rm.view();
        let w_dn = w_dn.view();
        let sel_dn = sel_dn.view();
        let sc_dn = sc_dn.view();
        let mut down_pair = down_pair.view_mut();
        let perm = perm.view();
        let tiles = tiles.view();
        let group_counts = group_counts.view();
        let (func, smem) = match variant {
            Hint4Variant::Hint4L => (&self.hint4l_dn_grouped, GROUPED_DN_SMEM_L),
            Hint4Variant::Hint4XL if max_tiles >= 384 => {
                (&self.hint4xl_dn_grouped_k128, GROUPED_K128_DN_SMEM_XL)
            }
            Hint4Variant::Hint4XL => (&self.hint4xl_dn_grouped, GROUPED_DN_SMEM_XL),
        };
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(hidden.div_ceil(128)).context("grid.x overflow")?,
                u32::try_from(max_tiles).context("grid.y overflow")?,
                1,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        let mut args = KernelArgs::default();
        args.ptr(&mid_i8, stream)
            .ptr(&mid_s_rm, stream)
            .ptr(&w_dn, stream)
            .ptr(&sel_dn, stream)
            .ptr(&sc_dn, stream)
            .ptr_mut(&mut down_pair, stream)
            .ptr(&perm, stream)
            .ptr(&tiles, stream)
            .ptr(&group_counts, stream)
            .i32(i32::try_from(hidden)?)
            .i32(i32::try_from(k)?);
        // SAFETY: arguments match `hint4{l,xl}_moe_down_grouped`, `tiles`/`perm` are finalized by
        // `qwen4_expert_group` strictly before the non-PDL `h256_quant_b256f_rm` issues
        // `pdl_trigger()`, and only weights/selectors/LUT/tile metadata are read before
        // `pdl_wait()`.
        unsafe { args.launch_pdl(stream, func, cfg) }
    }
}

#[cfg(test)]
mod tests {
    use half::{bf16, f16};

    use super::lut::LUT_G16;
    use super::{
        BLOCK_K, DECODE_DOWN_K, DECODE_GATE_UP_K, Hint4, Hint4DecodeMode, Hint4PrefillTile,
        Hint4Variant,
    };
    use crate::Gpu;

    fn h256_sign(k: usize) -> f32 {
        let mut z = (k as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        if (z & 1) == 1 { -1.0 } else { 1.0 }
    }

    fn h256_fwht_cpu(input: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; input.len()];
        let (in_chunks, _) = input.as_chunks::<BLOCK_K>();
        let (out_chunks, _) = out.as_chunks_mut::<BLOCK_K>();
        for (blk_idx, (src, dst)) in in_chunks.iter().zip(out_chunks.iter_mut()).enumerate() {
            let base = blk_idx * BLOCK_K;
            for i in 0..BLOCK_K {
                dst[i] = src[i] * h256_sign(base + i);
            }
            let mut len = 1;
            while len < BLOCK_K {
                for i in (0..BLOCK_K).step_by(len * 2) {
                    for j in 0..len {
                        let a = dst[i + j];
                        let b = dst[i + j + len];
                        dst[i + j] = a + b;
                        dst[i + j + len] = a - b;
                    }
                }
                len *= 2;
            }
            for v in dst.iter_mut() {
                *v *= 0.0625;
            }
        }
        out
    }

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    fn lcg(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }

    fn decode_hint4l_weight(
        raw_codes: &[u8],
        selectors: &[u8],
        n_rows: usize,
        k: usize,
        expert: usize,
        row: usize,
        col: usize,
    ) -> i8 {
        let sel_row = Hint4Variant::Hint4L.selector_bytes_per_row(k);
        let byte = raw_codes[(expert * n_rows + row) * (k / 2) + (col >> 1)];
        let code = if (col & 1) == 1 {
            byte >> 4
        } else {
            byte & 0xF
        } as usize;
        let g16 = col >> 4;
        let sb = selectors[(expert * n_rows + row) * sel_row + (g16 >> 1)];
        let sel = if (g16 & 1) == 1 { sb >> 4 } else { sb & 0xF } as usize;
        LUT_G16[sel][code]
    }

    #[test]
    fn h256_quant_and_rot_parity() -> anyhow::Result<()> {
        let gpu = Gpu::new(0)?;
        let ops = Hint4::load(gpu.context())?;
        let stream = gpu.stream();
        let (m, k) = (9usize, 512usize);

        let mut rng = 0x1234_5678u32;
        let host_in: Vec<bf16> = (0..m * k)
            .map(|_| {
                let r = lcg(&mut rng).cast_signed() >> 8;
                bf16::from_f32((r as f32 / 8_388_608.0) * 1.5)
            })
            .collect();
        let input_dev = stream.clone_htod(&host_in)?;
        let mut quant_dev = stream.alloc_zeros::<i8>(m * k)?;
        let mut scale_dev = stream.alloc_zeros::<f32>(m * (k / BLOCK_K))?;
        let mut rot16_dev = stream.alloc_zeros::<f16>(m * k)?;

        ops.h256_quant_b256f(stream, &input_dev, &mut quant_dev, &mut scale_dev, m, k)?;
        ops.h256_rot_bf16_to_f16(stream, &input_dev, &mut rot16_dev, m, k)?;
        let got_quant = stream.clone_dtoh(&quant_dev)?;
        let got_scale = stream.clone_dtoh(&scale_dev)?;
        let got_rot16 = stream.clone_dtoh(&rot16_dev)?;

        for row in 0..m {
            let row_f: Vec<f32> = host_in[row * k..(row + 1) * k]
                .iter()
                .map(|v| v.to_f32())
                .collect();
            let rot = h256_fwht_cpu(&row_f);
            for b in 0..(k / BLOCK_K) {
                let slice = &rot[b * BLOCK_K..(b + 1) * BLOCK_K];
                let amax = slice.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                let sc = (amax / 127.0).max(1e-20);
                assert!((got_scale[b * m + row] - sc).abs() <= 1e-6);
                for (i, &val) in slice.iter().enumerate() {
                    let q_ref = (val / sc).round_ties_even().clamp(-127.0, 127.0) as i8;
                    let q_got = got_quant[row * k + b * BLOCK_K + i];
                    assert!((i16::from(q_ref) - i16::from(q_got)).abs() <= 1);
                    let f16_ref = f16::from_f32(val).to_f32();
                    assert!(
                        (f16_ref - got_rot16[row * k + b * BLOCK_K + i].to_f32()).abs() <= 1e-3
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "end-to-end GPU kernel parity test")]
    fn hint4l_prefill_parity() -> anyhow::Result<()> {
        let gpu = Gpu::new(0)?;
        let ops = Hint4::load(gpu.context())?;
        let stream = gpu.stream();

        let (experts, m_e, inter, k) = (2usize, 133usize, 128usize, DECODE_GATE_UP_K);
        let n = 2 * inter;
        let blocks_k = k / BLOCK_K;
        let sel_row = Hint4Variant::Hint4L.selector_bytes_per_row(k);

        let mut rng = 0xCAFE_BABEu32;
        let host_acts: Vec<i8> = (0..experts * m_e * k)
            .map(|_| ((lcg(&mut rng) >> 24).cast_signed() % 255 - 127) as i8)
            .collect();
        let host_act_scales: Vec<f32> = (0..experts * blocks_k * m_e)
            .map(|_| 0.004 + 0.01 * ((lcg(&mut rng) & 1023) as f32 / 1024.0))
            .collect();
        let host_codes_raw: Vec<u8> = (0..experts * n * (k / 2))
            .map(|_| (lcg(&mut rng) >> 24) as u8)
            .collect();
        let host_selectors: Vec<u8> = (0..experts * n * sel_row)
            .map(|_| (lcg(&mut rng) >> 24) as u8)
            .collect();
        let host_weight_scales: Vec<f32> = (0..experts * blocks_k * n)
            .map(|_| 0.004 + 0.01 * ((lcg(&mut rng) & 1023) as f32 / 1024.0))
            .collect();

        let acts_dev = stream.clone_htod(&host_acts)?;
        let act_scales_dev = stream.clone_htod(&host_act_scales)?;
        let raw_codes_dev = stream.clone_htod(&host_codes_raw)?;
        let mut paired_codes_dev = stream.alloc_zeros::<u8>(host_codes_raw.len())?;
        let selectors_dev = stream.clone_htod(&host_selectors)?;
        let weight_scales_dev = stream.clone_htod(&host_weight_scales)?;
        let mut gemm_out_dev = stream.alloc_zeros::<bf16>(experts * m_e * n)?;
        let mut swiglu_out_dev = stream.alloc_zeros::<bf16>(experts * m_e * inter)?;

        ops.repack_codes_paired(
            stream,
            &raw_codes_dev,
            &mut paired_codes_dev,
            experts * n,
            k,
        )?;

        for tile in [Hint4PrefillTile::Tile128x64, Hint4PrefillTile::Tile64x128] {
            ops.gemm_b256f(
                stream,
                Hint4Variant::Hint4L,
                tile,
                &acts_dev,
                &act_scales_dev,
                &paired_codes_dev,
                &selectors_dev,
                &weight_scales_dev,
                &mut gemm_out_dev,
                experts,
                m_e,
                n,
                k,
            )?;
            ops.moe_gate_up_swiglu_prefill(
                stream,
                Hint4Variant::Hint4L,
                tile,
                &acts_dev,
                &act_scales_dev,
                &paired_codes_dev,
                &selectors_dev,
                &weight_scales_dev,
                &mut swiglu_out_dev,
                experts,
                m_e,
                inter,
                k,
            )?;
            let got_gemm = stream.clone_dtoh(&gemm_out_dev)?;
            let got_swiglu = stream.clone_dtoh(&swiglu_out_dev)?;
            for e in 0..experts {
                for m in [0usize, 63, 127, m_e - 1] {
                    for row in (0..inter).step_by(23) {
                        let (mut gate_acc, mut up_acc) = (0.0f32, 0.0f32);
                        for b in 0..blocks_k {
                            let (mut gate_int, mut up_int) = (0i32, 0i32);
                            for col in b * BLOCK_K..(b + 1) * BLOCK_K {
                                let xv = i32::from(host_acts[(e * m_e + m) * k + col]);
                                let gw = decode_hint4l_weight(
                                    &host_codes_raw,
                                    &host_selectors,
                                    n,
                                    k,
                                    e,
                                    row,
                                    col,
                                );
                                let uw = decode_hint4l_weight(
                                    &host_codes_raw,
                                    &host_selectors,
                                    n,
                                    k,
                                    e,
                                    row + inter,
                                    col,
                                );
                                gate_int += i32::from(gw) * xv;
                                up_int += i32::from(uw) * xv;
                            }
                            let act_s = host_act_scales[(e * blocks_k + b) * m_e + m];
                            let gate_s = host_weight_scales[(e * blocks_k + b) * n + row];
                            let up_s = host_weight_scales[(e * blocks_k + b) * n + row + inter];
                            gate_acc += (gate_int as f32) * act_s * gate_s;
                            up_acc += (up_int as f32) * act_s * up_s;
                        }
                        let ref_gate = bf16::from_f32(gate_acc);
                        let ref_up = bf16::from_f32(up_acc);
                        let ref_swiglu = bf16::from_f32(silu(ref_gate.to_f32()) * ref_up.to_f32());
                        assert_eq!(
                            got_gemm[(e * m_e + m) * n + row].to_bits(),
                            ref_gate.to_bits()
                        );
                        assert_eq!(
                            got_swiglu[(e * m_e + m) * inter + row].to_bits(),
                            ref_swiglu.to_bits()
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "end-to-end GPU kernel parity test")]
    fn hint4l_decode_gate_up_parity() -> anyhow::Result<()> {
        let gpu = Gpu::new(0)?;
        let ops = Hint4::load(gpu.context())?;
        let stream = gpu.stream();

        let (experts, inter, k) = (2usize, 128usize, DECODE_GATE_UP_K);
        let n = 2 * inter;
        let blocks_k = k / BLOCK_K;
        let sel_row = Hint4Variant::Hint4L.selector_bytes_per_row(k);

        let mut rng = 0xDEAD_BEEFu32;
        let host_codes_raw: Vec<u8> = (0..experts * n * (k / 2))
            .map(|_| (lcg(&mut rng) >> 24) as u8)
            .collect();
        let host_selectors: Vec<u8> = (0..experts * n * sel_row)
            .map(|_| (lcg(&mut rng) >> 24) as u8)
            .collect();
        let host_scales_rm: Vec<f32> = (0..experts * n * blocks_k)
            .map(|_| 0.004 + 0.01 * ((lcg(&mut rng) & 1023) as f32 / 1024.0))
            .collect();
        let host_input_bf16: Vec<bf16> = (0..k)
            .map(|_| {
                bf16::from_f32(((lcg(&mut rng).cast_signed() >> 8) as f32 / 8_388_608.0) * 1.2)
            })
            .collect();

        let rotated = h256_fwht_cpu(
            &host_input_bf16
                .iter()
                .map(|v| v.to_f32())
                .collect::<Vec<_>>(),
        );
        let mut rot_int8 = vec![0i8; k];
        let mut rot_scales = vec![0.0f32; blocks_k];
        let mut rot_f16 = vec![0.0f32; k];
        for b in 0..blocks_k {
            let sl = &rotated[b * BLOCK_K..(b + 1) * BLOCK_K];
            let am = sl.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            rot_scales[b] = (am / 127.0).max(1e-20);
            for (i, &v) in sl.iter().enumerate() {
                rot_int8[b * BLOCK_K + i] =
                    (v / rot_scales[b]).round_ties_even().clamp(-127.0, 127.0) as i8;
                rot_f16[b * BLOCK_K + i] = f16::from_f32(v).to_f32();
            }
        }

        let topk_host = [1i32, 0i32];
        let raw_dev = stream.clone_htod(&host_codes_raw)?;
        let mut paired_dev = stream.alloc_zeros::<u8>(host_codes_raw.len())?;
        ops.repack_codes_paired(stream, &raw_dev, &mut paired_dev, experts * n, k)?;
        let sel_dev = stream.clone_htod(&host_selectors)?;
        let scale_dev = stream.clone_htod(&host_scales_rm)?;
        let input_dev = stream.clone_htod(&host_input_bf16)?;
        let topk_dev = stream.clone_htod(&topk_host)?;
        let mut dp4a_out_dev = stream.alloc_zeros::<bf16>(2 * inter)?;
        let mut w4a16_out_dev = stream.alloc_zeros::<bf16>(2 * inter)?;

        ops.moe_gate_up_swiglu_decode(
            stream,
            Hint4Variant::Hint4L,
            Hint4DecodeMode::Dp4a,
            &input_dev,
            &topk_dev,
            &paired_dev,
            &sel_dev,
            &scale_dev,
            &mut dp4a_out_dev,
            experts,
            inter,
            2,
        )?;
        ops.moe_gate_up_swiglu_decode(
            stream,
            Hint4Variant::Hint4L,
            Hint4DecodeMode::W4A16,
            &input_dev,
            &topk_dev,
            &paired_dev,
            &sel_dev,
            &scale_dev,
            &mut w4a16_out_dev,
            experts,
            inter,
            2,
        )?;
        let got_dp4a = stream.clone_dtoh(&dp4a_out_dev)?;
        let got_w4a16 = stream.clone_dtoh(&w4a16_out_dev)?;

        for (slot, &e_i32) in topk_host.iter().enumerate() {
            let e = usize::try_from(e_i32)?;
            for row in (0..inter).step_by(17) {
                let (mut gate_dp, mut up_dp) = (0.0f32, 0.0f32);
                let (mut gate_f16, mut up_f16) = (0.0f32, 0.0f32);
                for b in 0..blocks_k {
                    let (mut ig, mut iu) = (0i32, 0i32);
                    let (mut fg, mut fu) = (0.0f32, 0.0f32);
                    for col in b * BLOCK_K..(b + 1) * BLOCK_K {
                        let wg = decode_hint4l_weight(
                            &host_codes_raw,
                            &host_selectors,
                            n,
                            k,
                            e,
                            row,
                            col,
                        );
                        let wu = decode_hint4l_weight(
                            &host_codes_raw,
                            &host_selectors,
                            n,
                            k,
                            e,
                            row + inter,
                            col,
                        );
                        ig += i32::from(wg) * i32::from(rot_int8[col]);
                        iu += i32::from(wu) * i32::from(rot_int8[col]);
                        fg += f32::from(wg) * rot_f16[col];
                        fu += f32::from(wu) * rot_f16[col];
                    }
                    let sg = host_scales_rm[(e * n + row) * blocks_k + b];
                    let su = host_scales_rm[(e * n + row + inter) * blocks_k + b];
                    gate_dp += (ig as f32) * rot_scales[b] * sg;
                    up_dp += (iu as f32) * rot_scales[b] * su;
                    gate_f16 += fg * sg;
                    up_f16 += fu * su;
                }
                let ref_dp = bf16::from_f32(silu(gate_dp) * up_dp).to_f32();
                let ref_f16 = bf16::from_f32(silu(gate_f16) * up_f16).to_f32();
                assert!((ref_dp - got_dp4a[slot * inter + row].to_f32()).abs() <= 1e-2);
                assert!((ref_f16 - got_w4a16[slot * inter + row].to_f32()).abs() <= 1e-2);
            }
        }
        Ok(())
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "end-to-end GPU kernel parity test")]
    fn hint4l_decode_down_combine_parity() -> anyhow::Result<()> {
        let gpu = Gpu::new(0)?;
        let ops = Hint4::load(gpu.context())?;
        let stream = gpu.stream();

        let (experts, hidden, kd) = (2usize, 64usize, DECODE_DOWN_K);
        let mut rng = 0xA1B2_C3D4u32;
        let host_mid: Vec<bf16> = (0..2 * kd)
            .map(|_| {
                bf16::from_f32(((lcg(&mut rng).cast_signed() >> 8) as f32 / 8_388_608.0) * 1.2)
            })
            .collect();
        let topk_host = [1i32, 0i32];
        let route_weights = [0.65f32, 0.35f32];
        let host_raw_dn: Vec<u8> = (0..experts * hidden * (kd / 2))
            .map(|_| (lcg(&mut rng) >> 24) as u8)
            .collect();
        let host_sel_dn: Vec<u8> =
            (0..experts * hidden * Hint4Variant::Hint4L.selector_bytes_per_row(kd))
                .map(|_| (lcg(&mut rng) >> 24) as u8)
                .collect();
        let host_sc_dn: Vec<f32> = (0..experts * hidden * (kd / BLOCK_K))
            .map(|_| 0.004 + 0.01 * ((lcg(&mut rng) & 1023) as f32 / 1024.0))
            .collect();

        let mid_dev = stream.clone_htod(&host_mid)?;
        let topk_dev = stream.clone_htod(&topk_host)?;
        let weights_dev = stream.clone_htod(&route_weights)?;
        let raw_dn_dev = stream.clone_htod(&host_raw_dn)?;
        let mut paired_dn_dev = stream.alloc_zeros::<u8>(host_raw_dn.len())?;
        ops.repack_codes_paired(
            stream,
            &raw_dn_dev,
            &mut paired_dn_dev,
            experts * hidden,
            kd,
        )?;
        let sel_dn_dev = stream.clone_htod(&host_sel_dn)?;
        let sc_dn_dev = stream.clone_htod(&host_sc_dn)?;
        let mut dp4a_dev = stream.alloc_zeros::<bf16>(hidden)?;
        let mut w4a16_dev = stream.alloc_zeros::<bf16>(hidden)?;

        ops.moe_down_combine_decode(
            stream,
            Hint4Variant::Hint4L,
            Hint4DecodeMode::Dp4a,
            &mid_dev,
            &topk_dev,
            &weights_dev,
            &paired_dn_dev,
            &sel_dn_dev,
            &sc_dn_dev,
            None,
            None,
            &mut dp4a_dev,
            experts,
            hidden,
            2,
        )?;
        ops.moe_down_combine_decode(
            stream,
            Hint4Variant::Hint4L,
            Hint4DecodeMode::W4A16,
            &mid_dev,
            &topk_dev,
            &weights_dev,
            &paired_dn_dev,
            &sel_dn_dev,
            &sc_dn_dev,
            None,
            None,
            &mut w4a16_dev,
            experts,
            hidden,
            2,
        )?;
        let got_dp4a = stream.clone_dtoh(&dp4a_dev)?;
        let got_w4a16 = stream.clone_dtoh(&w4a16_dev)?;

        let mut mid_int8 = vec![0i8; 2 * kd];
        let mut mid_scales = [0.0f32; 4];
        let mut mid_f16 = vec![0.0f32; 2 * kd];
        for s in 0..2 {
            let rot = h256_fwht_cpu(
                &host_mid[s * kd..(s + 1) * kd]
                    .iter()
                    .map(|v| v.to_f32())
                    .collect::<Vec<_>>(),
            );
            for b in 0..2 {
                let sl = &rot[b * BLOCK_K..(b + 1) * BLOCK_K];
                let am = sl.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                mid_scales[s * 2 + b] = (am / 127.0).max(1e-20);
                for (i, &v) in sl.iter().enumerate() {
                    mid_int8[s * kd + b * BLOCK_K + i] = (v / mid_scales[s * 2 + b])
                        .round_ties_even()
                        .clamp(-127.0, 127.0)
                        as i8;
                    mid_f16[s * kd + b * BLOCK_K + i] = f16::from_f32(v).to_f32();
                }
            }
        }
        for r in 0..hidden {
            let (mut total_dp, mut total_f16) = (0.0f32, 0.0f32);
            for (slot, &e_i32) in topk_host.iter().enumerate() {
                let e = usize::try_from(e_i32)?;
                for b in 0..2 {
                    let mut id = 0i32;
                    let mut fd = 0.0f32;
                    for col in b * BLOCK_K..(b + 1) * BLOCK_K {
                        let wv =
                            decode_hint4l_weight(&host_raw_dn, &host_sel_dn, hidden, kd, e, r, col);
                        id += i32::from(wv) * i32::from(mid_int8[slot * kd + col]);
                        fd += f32::from(wv) * mid_f16[slot * kd + col];
                    }
                    let ws = host_sc_dn[(e * hidden + r) * 2 + b] * route_weights[slot];
                    total_dp += (id as f32) * mid_scales[slot * 2 + b] * ws;
                    total_f16 += fd * ws;
                }
            }
            assert!((bf16::from_f32(total_dp).to_f32() - got_dp4a[r].to_f32()).abs() <= 1e-2);
            assert!((bf16::from_f32(total_f16).to_f32() - got_w4a16[r].to_f32()).abs() <= 1e-2);
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end GPU smoke test for all XL kernels"
    )]
    fn hint4xl_all_entry_points_launch_and_finite() -> anyhow::Result<()> {
        let gpu = Gpu::new(0)?;
        let ops = Hint4::load(gpu.context())?;
        let stream = gpu.stream();
        let (experts, m_e, inter, k) = (2usize, 64usize, 64usize, DECODE_GATE_UP_K);
        let n = 2 * inter;
        let blocks_k = k / BLOCK_K;
        let sel_row = Hint4Variant::Hint4XL.selector_bytes_per_row(k);

        let acts_dev = stream.clone_htod(&vec![1i8; experts * m_e * k])?;
        let act_scales_dev = stream.clone_htod(&vec![0.01f32; experts * blocks_k * m_e])?;
        let codes_dev = stream.clone_htod(&vec![0x35u8; experts * n * (k / 2)])?;
        let sel_dev = stream.clone_htod(&vec![0x7au8; experts * n * sel_row])?;
        let block_scales_dev = stream.clone_htod(&vec![0.01f32; experts * blocks_k * n])?;
        let row_scales_dev = stream.clone_htod(&vec![0.01f32; experts * n * blocks_k])?;
        let mut prefill_out_dev = stream.alloc_zeros::<bf16>(experts * m_e * n)?;
        let mut prefill_mid_dev = stream.alloc_zeros::<bf16>(experts * m_e * inter)?;

        for tile in [Hint4PrefillTile::Tile128x64, Hint4PrefillTile::Tile64x128] {
            ops.gemm_b256f(
                stream,
                Hint4Variant::Hint4XL,
                tile,
                &acts_dev,
                &act_scales_dev,
                &codes_dev,
                &sel_dev,
                &block_scales_dev,
                &mut prefill_out_dev,
                experts,
                m_e,
                n,
                k,
            )?;
            ops.moe_gate_up_swiglu_prefill(
                stream,
                Hint4Variant::Hint4XL,
                tile,
                &acts_dev,
                &act_scales_dev,
                &codes_dev,
                &sel_dev,
                &block_scales_dev,
                &mut prefill_mid_dev,
                experts,
                m_e,
                inter,
                k,
            )?;
        }
        let dec_in_dev = stream.clone_htod(&vec![bf16::from_f32(0.5); k])?;
        let topk_dev = stream.clone_htod(&[0i32, 1i32])?;
        let route_w_dev = stream.clone_htod(&[0.5f32, 0.5f32])?;
        let mut dec_mid_dev = stream.alloc_zeros::<bf16>(2 * inter)?;
        for mode in [Hint4DecodeMode::Dp4a, Hint4DecodeMode::W4A16] {
            ops.moe_gate_up_swiglu_decode(
                stream,
                Hint4Variant::Hint4XL,
                mode,
                &dec_in_dev,
                &topk_dev,
                &codes_dev,
                &sel_dev,
                &row_scales_dev,
                &mut dec_mid_dev,
                experts,
                inter,
                2,
            )?;
        }
        let hidden = 32usize;
        let down_in_dev = stream.clone_htod(&vec![bf16::from_f32(0.25); 2 * DECODE_DOWN_K])?;
        let down_codes_dev =
            stream.clone_htod(&vec![0x35u8; experts * hidden * (DECODE_DOWN_K / 2)])?;
        let down_sel_dev =
            stream.clone_htod(&vec![
                0x7au8;
                experts
                    * hidden
                    * Hint4Variant::Hint4XL
                        .selector_bytes_per_row(DECODE_DOWN_K)
            ])?;
        let down_sc_dev = stream.clone_htod(&vec![0.01f32; experts * hidden * 2])?;
        let mut down_out_dev = stream.alloc_zeros::<bf16>(hidden)?;
        for mode in [Hint4DecodeMode::Dp4a, Hint4DecodeMode::W4A16] {
            ops.moe_down_combine_decode(
                stream,
                Hint4Variant::Hint4XL,
                mode,
                &down_in_dev,
                &topk_dev,
                &route_w_dev,
                &down_codes_dev,
                &down_sel_dev,
                &down_sc_dev,
                None,
                None,
                &mut down_out_dev,
                experts,
                hidden,
                2,
            )?;
        }
        let out_h = stream.clone_dtoh(&down_out_dev)?;
        assert!(out_h.iter().all(|v| v.to_f32().is_finite()));
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exact parity test for grouped MoE gate_up/down (HINT4L & HINT4XL) and fused shared_out decode"
    )]
    fn hint4_grouped_and_shared_decode_parity() -> anyhow::Result<()> {
        let gpu = Gpu::new(0)?;
        let ops = Hint4::load(gpu.context())?;
        let stream = gpu.stream();

        let (experts, rows, top_k, inter, hidden) = (4usize, 19usize, 2usize, 64usize, 256usize);
        let pairs = rows * top_k;
        let k_gu = 512usize;
        let k_dn = 256usize;
        let mut rng = 0x55AA_1234u32;

        // Non-uniform expert routing: expert 0 gets >64? Use small rows=19 -> 38 pairs across 4 experts
        // and verify partial tiles (`count < 64`) + multiple tiles.
        let mut topk_ids = vec![0i32; pairs];
        for (p, slot) in topk_ids.iter_mut().enumerate() {
            *slot = i32::try_from((p * 3 + (p / 5)) % experts)?;
        }
        // Build `perm`, `tiles`, `group_counts` matching `qwen4_expert_group` (tile size = 64).
        let mut buckets: Vec<Vec<i32>> = vec![Vec::new(); experts];
        for (p, &e) in topk_ids.iter().enumerate() {
            buckets[usize::try_from(e)?].push(i32::try_from(p)?);
        }
        let mut perm = Vec::with_capacity(pairs);
        let mut tiles = Vec::new();
        for (e, b) in buckets.iter().enumerate() {
            let start = perm.len();
            perm.extend_from_slice(b);
            for chunk_start in (0..b.len()).step_by(64) {
                let cnt = (b.len() - chunk_start).min(64);
                tiles.extend_from_slice(&[
                    i32::try_from(e)?,
                    i32::try_from(start + chunk_start)?,
                    i32::try_from(cnt)?,
                    0,
                ]);
            }
        }
        let num_tiles = tiles.len() / 4;
        let group_counts = [i32::try_from(num_tiles)?, i32::try_from(pairs)?];

        let host_x: Vec<bf16> = (0..rows * k_gu)
            .map(|_| {
                bf16::from_f32(((lcg(&mut rng).cast_signed() >> 8) as f32 / 8_388_608.0) * 1.1)
            })
            .collect();
        let x_dev = stream.clone_htod(&host_x)?;
        let mut x_q = stream.alloc_zeros::<u8>(rows * k_gu)?;
        let mut x_s_rm = stream.alloc_zeros::<f32>(rows * (k_gu / BLOCK_K))?;
        ops.h256_quant_b256f_rm(stream, &x_dev, &mut x_q, &mut x_s_rm, rows, k_gu)?;
        let x_q_h: Vec<i8> = stream
            .clone_dtoh(&x_q)?
            .into_iter()
            .map(u8::cast_signed)
            .collect();
        let x_scales_host = stream.clone_dtoh(&x_s_rm)?;

        let perm_dev = stream.clone_htod(&perm)?;
        let tiles_dev = stream.clone_htod(&tiles)?;
        let counts_dev = stream.clone_htod(&group_counts)?;

        for variant in [Hint4Variant::Hint4L, Hint4Variant::Hint4XL] {
            let n_gu = 2 * inter;
            let raw_gu: Vec<u8> = (0..experts * n_gu * (k_gu / 2))
                .map(|_| (lcg(&mut rng) >> 24) as u8)
                .collect();
            let mut paired_gu = vec![0u8; raw_gu.len()];
            super::lut::repack_hint4_codes_paired_into(&raw_gu, &mut paired_gu);
            let sel_gu: Vec<u8> = (0..experts * n_gu * variant.selector_bytes_per_row(k_gu))
                .map(|_| (lcg(&mut rng) >> 24) as u8)
                .collect();
            let sc_gu: Vec<f32> = (0..experts * n_gu * (k_gu / BLOCK_K))
                .map(|_| 0.005 + 0.01 * ((lcg(&mut rng) & 1023) as f32 / 1024.0))
                .collect();

            let w_gu_dev = stream.clone_htod(&paired_gu)?;
            let sel_gu_dev = stream.clone_htod(&sel_gu)?;
            let sc_gu_dev = stream.clone_htod(&sc_gu)?;
            let mut mid_dev = stream.alloc_zeros::<bf16>(pairs * inter)?;
            ops.moe_gate_up_swiglu_grouped(
                stream,
                variant,
                &x_q,
                &x_s_rm,
                &w_gu_dev,
                &sel_gu_dev,
                &sc_gu_dev,
                &mut mid_dev,
                &perm_dev,
                &tiles_dev,
                &counts_dev,
                num_tiles,
                inter,
                k_gu,
                top_k,
            )?;
            let mid_got = stream.clone_dtoh(&mid_dev)?;

            let decode_w =
                |raw: &[u8], sel: &[u8], n: usize, k: usize, e: usize, r: usize, c: usize| -> i8 {
                    let row = e * n + r;
                    let byte = raw[row * (k / 2) + (c / 2)];
                    let nib = usize::from(if c & 1 == 0 { byte & 0xF } else { byte >> 4 });
                    match variant {
                        Hint4Variant::Hint4L => {
                            let sb = sel[row * (k / 32) + (c / 32)];
                            let s = usize::from(if (c / 16) & 1 == 0 { sb & 0xF } else { sb >> 4 });
                            LUT_G16[s][nib]
                        }
                        Hint4Variant::Hint4XL => {
                            let s = usize::from(sel[row * (k / 16) + (c / 16)]);
                            super::lut::LUT_G16_M8[s][nib]
                        }
                    }
                };

            let blocks_gu = k_gu / BLOCK_K;
            for p in 0..pairs {
                let e = usize::try_from(topk_ids[p])?;
                let row = p / top_k;
                for i in 0..inter {
                    let (mut g_acc, mut u_acc) = (0.0f32, 0.0f32);
                    for b in 0..blocks_gu {
                        let (mut gi, mut ui) = (0i32, 0i32);
                        for c in b * BLOCK_K..(b + 1) * BLOCK_K {
                            let xv = i32::from(x_q_h[row * k_gu + c]);
                            gi += i32::from(decode_w(&raw_gu, &sel_gu, n_gu, k_gu, e, i, c)) * xv;
                            ui +=
                                i32::from(decode_w(&raw_gu, &sel_gu, n_gu, k_gu, e, inter + i, c))
                                    * xv;
                        }
                        let xs = x_scales_host[row * blocks_gu + b];
                        g_acc += (gi as f32) * xs * sc_gu[(e * n_gu + i) * blocks_gu + b];
                        u_acc += (ui as f32) * xs * sc_gu[(e * n_gu + inter + i) * blocks_gu + b];
                    }
                    let gf = bf16::from_f32(g_acc).to_f32();
                    let uf = bf16::from_f32(u_acc).to_f32();
                    let exp = bf16::from_f32(silu(gf) * uf).to_f32();
                    let diff = (exp - mid_got[p * inter + i].to_f32()).abs();
                    assert!(
                        diff <= 2e-2,
                        "{variant:?} grouped gate_up mismatch at pair={p} i={i}: exp={exp} got={} diff={diff}",
                        mid_got[p * inter + i].to_f32()
                    );
                }
            }

            // Now test grouped down projection using `k_dn = 256` inputs.
            let host_mid_dn: Vec<bf16> = (0..pairs * k_dn)
                .map(|_| {
                    bf16::from_f32(((lcg(&mut rng).cast_signed() >> 8) as f32 / 8_388_608.0) * 0.9)
                })
                .collect();
            let mid_dn_dev = stream.clone_htod(&host_mid_dn)?;
            let mut mid_q = stream.alloc_zeros::<u8>(pairs * k_dn)?;
            let mut mid_s = stream.alloc_zeros::<f32>(pairs * (k_dn / BLOCK_K))?;
            ops.h256_quant_b256f_rm(stream, &mid_dn_dev, &mut mid_q, &mut mid_s, pairs, k_dn)?;
            let mid_q_h: Vec<i8> = stream
                .clone_dtoh(&mid_q)?
                .into_iter()
                .map(u8::cast_signed)
                .collect();
            let mid_scales_host = stream.clone_dtoh(&mid_s)?;

            let raw_dn: Vec<u8> = (0..experts * hidden * (k_dn / 2))
                .map(|_| (lcg(&mut rng) >> 24) as u8)
                .collect();
            let mut paired_dn = vec![0u8; raw_dn.len()];
            super::lut::repack_hint4_codes_paired_into(&raw_dn, &mut paired_dn);
            let sel_dn: Vec<u8> = (0..experts * hidden * variant.selector_bytes_per_row(k_dn))
                .map(|_| (lcg(&mut rng) >> 24) as u8)
                .collect();
            let sc_dn: Vec<f32> = (0..experts * hidden * (k_dn / BLOCK_K))
                .map(|_| 0.004 + 0.01 * ((lcg(&mut rng) & 1023) as f32 / 1024.0))
                .collect();

            let w_dn_dev = stream.clone_htod(&paired_dn)?;
            let sel_dn_dev = stream.clone_htod(&sel_dn)?;
            let sc_dn_dev = stream.clone_htod(&sc_dn)?;
            let mut down_pair_dev = stream.alloc_zeros::<bf16>(pairs * hidden)?;
            ops.moe_down_grouped(
                stream,
                variant,
                &mid_q,
                &mid_s,
                &w_dn_dev,
                &sel_dn_dev,
                &sc_dn_dev,
                &mut down_pair_dev,
                &perm_dev,
                &tiles_dev,
                &counts_dev,
                num_tiles,
                hidden,
                k_dn,
            )?;
            let down_got = stream.clone_dtoh(&down_pair_dev)?;
            for p in 0..pairs {
                let e = usize::try_from(topk_ids[p])?;
                for h in 0..hidden {
                    let mut id = 0i32;
                    for c in 0..k_dn {
                        id += i32::from(decode_w(&raw_dn, &sel_dn, hidden, k_dn, e, h, c))
                            * i32::from(mid_q_h[p * k_dn + c]);
                    }
                    let exp =
                        bf16::from_f32((id as f32) * mid_scales_host[p] * sc_dn[e * hidden + h])
                            .to_f32();
                    let diff = (exp - down_got[p * hidden + h].to_f32()).abs();
                    assert!(
                        diff <= 1e-2,
                        "{variant:?} grouped down mismatch at pair={p} h={h}: exp={exp} got={} diff={diff}",
                        down_got[p * hidden + h].to_f32()
                    );
                }
            }
        }

        // Also verify `moe_down_combine_decode` with fused `shared_out` + `shared_gate`!
        let dec_h = 64usize;
        let dec_k = DECODE_DOWN_K;
        let host_mid_dec: Vec<bf16> = (0..2 * dec_k)
            .map(|_| {
                bf16::from_f32(((lcg(&mut rng).cast_signed() >> 8) as f32 / 8_388_608.0) * 0.8)
            })
            .collect();
        let host_shared_out: Vec<bf16> = (0..dec_h)
            .map(|_| {
                bf16::from_f32(((lcg(&mut rng).cast_signed() >> 8) as f32 / 8_388_608.0) * 1.5)
            })
            .collect();
        let shared_gate_val = 0.75f32;
        let host_shared_gate = [bf16::from_f32(shared_gate_val)];
        let mid_dec_dev = stream.clone_htod(&host_mid_dec)?;
        let shared_out_dev = stream.clone_htod(&host_shared_out)?;
        let shared_gate_dev = stream.clone_htod(&host_shared_gate)?;
        let topk_dec_dev = stream.clone_htod(&[0i32, 1i32])?;
        let wts_dec_dev = stream.clone_htod(&[0.6f32, 0.4f32])?;
        let dn_codes_dev = stream.clone_htod(&vec![0x42u8; 2 * dec_h * (dec_k / 2)])?;
        let dn_sel_dev = stream.clone_htod(&vec![
            0x33u8;
            2 * dec_h
                * Hint4Variant::Hint4XL
                    .selector_bytes_per_row(dec_k)
        ])?;
        let dn_sc_dev = stream.clone_htod(&vec![0.005f32; 2 * dec_h * 2])?;
        let mut out_no_shared = stream.alloc_zeros::<bf16>(dec_h)?;
        let mut out_with_shared = stream.alloc_zeros::<bf16>(dec_h)?;
        let shared_out_view = shared_out_dev.as_view();
        let shared_gate_view = shared_gate_dev.as_view();
        for mode in [Hint4DecodeMode::Dp4a, Hint4DecodeMode::W4A16] {
            ops.moe_down_combine_decode(
                stream,
                Hint4Variant::Hint4XL,
                mode,
                &mid_dec_dev,
                &topk_dec_dev,
                &wts_dec_dev,
                &dn_codes_dev,
                &dn_sel_dev,
                &dn_sc_dev,
                None,
                None,
                &mut out_no_shared,
                2,
                dec_h,
                2,
            )?;
            ops.moe_down_combine_decode(
                stream,
                Hint4Variant::Hint4XL,
                mode,
                &mid_dec_dev,
                &topk_dec_dev,
                &wts_dec_dev,
                &dn_codes_dev,
                &dn_sel_dev,
                &dn_sc_dev,
                Some(&shared_out_view),
                Some(&shared_gate_view),
                &mut out_with_shared,
                2,
                dec_h,
                2,
            )?;
            let a = stream.clone_dtoh(&out_no_shared)?;
            let b = stream.clone_dtoh(&out_with_shared)?;
            let gate = 1.0f32 / (1.0f32 + (-host_shared_gate[0].to_f32()).exp());
            for i in 0..dec_h {
                let exp =
                    bf16::from_f32(a[i].to_f32() + gate * host_shared_out[i].to_f32()).to_f32();
                assert!(
                    (exp - b[i].to_f32()).abs() <= 2e-2,
                    "shared_out fusion mismatch ({mode:?}) at {i}: exp={exp} got={}",
                    b[i].to_f32()
                );
            }
        }
        Ok(())
    }
}
