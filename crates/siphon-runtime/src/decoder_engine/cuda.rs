//! Thin NVIDIA CUDA [`DeviceDriver`] adapter for [`LaminarDecoderBackend`].
//!
//! Runs any dense GQA/MHA, Mamba-2, Mistral-5, or MoE [`DecoderArchSpec`] checkpoint (`Llama 3`,
//! `Qwen 2/3`, `Gemma 2/3`, `Mistral`, `Muse Glimmer 1.5`, `Nemotron-H`) in `W4A16_NVFP4`,
//! `W4A8_NVFP4`, `W4A4_NVFP4`, or `BF16` weights on NVIDIA GPUs (`sm_80`–`sm_121a`) via Laminar's
//! canonical `laminar_*` CUDA kernels, with:
//! - Persistent CUDA Graph capture (`B = 1..=16` decode + `M = 16` DFlash-2 verify, opt-out via
//!   `SIPHON_NO_CUDA_GRAPH=1`),
//! - Blackwell `sm_120a` W4A4 and Ada `sm_89+` W4A8 prefill/decode GEMM fast paths,
//! - Tensor-parallel BF16 AllReduce (`TpCudaComm`),
//! - Optional `DFlash-2` speculative drafter with `cuMemcpy2DAsync_v2` tap packing,
//! - Optional `MuseGlimmerVisionCuda` multimodal perception attachment and static VRAM verification.

use std::{path::Path, sync::Arc, time::Instant};

use anyhow::{Context as _, Result, bail, ensure};
use cudarc::driver::{CudaEvent, CudaSlice, DevicePtr as _, LaunchConfig, sys};
use siphon::{
    DecoderArchSpec, MuseGlimmerConfig, MuseGlimmerVramBudget, arch_spec::TpShard,
    vision::PreparedImage,
};
use siphon_kernels::{CanonicalAttentionKind, CanonicalWeightPrecision, KernelJitCache};

use crate::{
    decoder_engine::{
        DEFAULT_DECODER_PREFILL_CHUNK, DecoderLoadOptions, EncodedVisionBatch,
        GenericDecoderEngine, MAX_DECODER_LOGIT_ROWS,
    },
    gpu::{Gpu, GraphCache, KernelArgs as CudaKernelArgs, PinnedBuf, capture_graph, load_module},
    linear_weights::{LinearWeight, Nvfp4Linear},
    moe_cache::cuda::copy_bytes_streaming_nt,
    muse_glimmer_vision::MuseGlimmerVisionCuda,
};

use super::{
    common::{DeviceEmbedTable, load_and_validate_dense_gqa_spec},
    cuda_kernels::{
        GenericCudaKernels, choose_attn_splits, launch_nvfp4_gate_up_swiglu, launch_nvfp4_linear,
        launch_nvfp4_qkv, launch_nvfp4_qkvg, launch_nvfp4_qkvg_gemv,
        launch_nvfp4_w4a4_gate_up_swiglu, launch_nvfp4_w4a4_linear, launch_nvfp4_w4a4_qkvg,
        launch_nvfp4_w4a8_prefill_gate_up_swiglu, launch_nvfp4_w4a8_prefill_linear,
        launch_nvfp4_w4a8_prefill_qkvg, launch_quant_act_fp8_e4m3, launch_quant_act_nvfp4, lcfg,
    },
    dflash_unified::Dflash2UnifiedState,
    driver::{
        BufSlice, DecodeGraphKey, DeviceDriver, DriverCaps, DsaSliceArgs, GdpSliceArgs, GraphMode,
        KernelArgs, KernelId, LinearCtx, ScalarArg, WideResidualArgs,
    },
    mistral5_cuda::Mistral5CudaOps,
    tp_cuda::TpCudaComm,
    unified::{LaminarDecoderBackend, load_stage_checkpoint},
};

/// Maximum concurrent request slots supported by [`CudaDecoderBackend`].
pub const MAX_GENERIC_CUDA_BATCH: usize = MAX_DECODER_LOGIT_ROWS;

/// Prefill GEMM activation quantization path selected for `M >= 32` NVFP4 target layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefillPrecision {
    /// Unquantized BF16 activations (W4A16 MMA, universal fallback).
    W4a16,
    /// Ada `sm_89+` FP8 E4M3 activations (W4A8 FP16-accum MMA + FP32 outer accum).
    W4a8,
    /// Blackwell `sm_120a` NVFP4 block-scaled activations (W4A4 MMA).
    W4a4,
}

// ============================================================================
// Thin CUDA DeviceDriver
// ============================================================================

/// Number of pinned HtoD staging buffers overlapped with PCIe DMA for MoE expert streaming
/// (4 full experts × 4 sub-tensors in flight simultaneously over PCIe 5.0).
const HTOD_STAGE_SLOTS: usize = 16;
/// Byte capacity of each pinned HtoD staging buffer (`4 MiB`, fits any single Hy4.1 expert slab).
const HTOD_STAGE_BYTES: usize = 4 * 1024 * 1024;
/// Minimum transfer size (`16 KiB`) at which `CudaDriver::copy_htod` routes through the pinned
/// AVX-512 non-temporal staging ring for full PCIe 5.0 HtoD throughput.
const HTOD_STAGE_MIN_BYTES: usize = 16 * 1024;

/// Thin NVIDIA CUDA hardware driver backing [`CudaDecoderBackend`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent runtime dispatch switches for W4A4, LM head precision, GPU embed, and CUDA graphs"
)]
pub struct CudaDriver {
    pub(super) gpu: Gpu,
    mg_cfg: Option<MuseGlimmerConfig>,
    kernels: GenericCudaKernels,
    ml5: Option<Mistral5CudaOps>,
    dosa: Option<(
        crate::dosa_indexer::cuda::CudaDosaIndexerKernels,
        crate::dosa_indexer::cuda::CudaDosaScratch,
    )>,
    act_q_u8: CudaSlice<u8>,
    act_q_sc: CudaSlice<u8>,
    act_q_outer: CudaSlice<f32>,
    htod_stage: Vec<PinnedBuf<u8>>,
    htod_events: Vec<CudaEvent>,
    htod_ring_idx: usize,
    want_gpu_embed: bool,
    use_w4a4: bool,
    prefill_prec: PrefillPrecision,
    lm_head_w4a4: bool,
    no_cuda_graph: bool,
    decode_graphs: GraphCache<DecodeGraphKey>,
    tp_comm: Option<(usize, Arc<TpCudaComm>)>,
    pub(super) vision: Option<MuseGlimmerVisionCuda>,
}

impl CudaDriver {
    #[inline]
    fn ptr_of(&self, s: BufSlice<'_, CudaSlice<u8>>) -> u64 {
        s.buf.device_ptr(self.gpu.stream()).0 + s.offset as u64
    }

    #[inline]
    fn quant_flags(&self, m: usize, ctx: LinearCtx) -> (bool, bool, bool) {
        let w4a4_on = self.use_w4a4 && m > 1 && self.kernels.w4a4.is_some();
        let w4a4_prefill_on = !ctx.is_dflash
            && !ctx.in_graph
            && self.prefill_prec == PrefillPrecision::W4a4
            && m >= 32
            && self.kernels.w4a4.is_some();
        let w4a8_prefill_on = !ctx.is_dflash
            && !ctx.in_graph
            && !w4a4_prefill_on
            && self.prefill_prec == PrefillPrecision::W4a8
            && m >= 32
            && self.kernels.w4a8.is_some();
        (w4a4_on, w4a4_prefill_on, w4a8_prefill_on)
    }
}

impl DeviceDriver for CudaDriver {
    type Buf = CudaSlice<u8>;
    type VisionSpan = CudaSlice<u8>;

    fn caps(&self) -> DriverCaps {
        DriverCaps {
            backend_name: "generic-cuda",
            max_batch_limit: MAX_GENERIC_CUDA_BATCH,
            default_prefill_chunk: DEFAULT_DECODER_PREFILL_CHUNK,
            per_slot_kv: false,
            min_storage_offset_align: 0,
            allow_gpu_nvfp4_embed: self.want_gpu_embed,
            allow_nvfp4_kv: true,
            allow_none_global_nope_qk: false,
            max_gpu_attn_head_dim: 128,
            gpu_attn_exact_128: true,
            gpu_weighted_qk_norm: true,
            max_attn_splits: 64,
            graph_mode: GraphMode::BatchedDevicePos,
            max_graph_batch: MAX_DECODER_LOGIT_ROWS,
            dflash_attn_grid_nq: false,
            dflash_attn_block: 128,
            dflash_gpu_selector: false,
            dflash_deferred_pack: false,
            supports_mistral5: true,
            supports_lora: true,
            min_scratch_bytes: 16,
            supports_fused_nvfp4_residual_add: false,
            require_device_zero: false,
        }
    }

    fn device_name(&self) -> String {
        self.gpu
            .context()
            .name()
            .unwrap_or_else(|_| "CUDA GPU".to_owned())
    }

    fn free_device_memory_bytes(&self) -> Option<usize> {
        self.gpu.memory().ok().map(|m| m.free)
    }

    fn alloc_zeros(&self, bytes: usize) -> Result<Self::Buf> {
        Ok(self.gpu.stream().alloc_zeros::<u8>(bytes.max(16))?)
    }

    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buf> {
        if bytes.is_empty() {
            return self.alloc_zeros(16);
        }
        Ok(self.gpu.stream().clone_htod(bytes)?)
    }

    fn copy_htod(&mut self, src: &[u8], dst: &mut Self::Buf, dst_offset: usize) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        if src.len() >= HTOD_STAGE_MIN_BYTES && src.len() <= HTOD_STAGE_BYTES {
            let slot = self.htod_ring_idx;
            self.htod_ring_idx = (slot + 1) % HTOD_STAGE_SLOTS;
            self.htod_events[slot]
                .synchronize()
                .context("waiting for pinned HtoD staging slot")?;
            copy_bytes_streaming_nt(&mut self.htod_stage[slot].as_mut_slice()[..src.len()], src);
            let stream = self.gpu.stream();
            let dst_ptr = dst.device_ptr(stream).0 + dst_offset as u64;
            let src_ptr = self.htod_stage[slot].as_slice().as_ptr().cast();
            // SAFETY: `dst_ptr` covers `src.len()` bytes inside `dst`, `src_ptr` points into
            // page-locked `htod_stage[slot]` synchronized via `htod_events[slot]` before reuse.
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(dst_ptr, src_ptr, src.len(), stream.cu_stream())
                    .result()
                    .context("cuMemcpyHtoDAsync_v2 (pinned staging)")?;
            }
            self.htod_events[slot]
                .record(stream)
                .context("recording pinned HtoD staging event")?;
            return Ok(());
        }
        self.gpu
            .stream()
            .memcpy_htod(src, &mut dst.slice_mut(dst_offset..dst_offset + src.len()))?;
        Ok(())
    }

    fn copy_dtoh(&mut self, src: &Self::Buf, src_offset: usize, dst: &mut [u8]) -> Result<()> {
        self.copy_dtoh_sync(src, src_offset, dst)
    }

    fn copy_dtoh_sync(&self, src: &Self::Buf, src_offset: usize, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.gpu
            .stream()
            .memcpy_dtoh(&src.slice(src_offset..src_offset + dst.len()), dst)?;
        Ok(())
    }

    fn copy_dtod(
        &mut self,
        src: &Self::Buf,
        src_offset: usize,
        dst: &mut Self::Buf,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.gpu.stream().memcpy_dtod(
            &src.slice(src_offset..src_offset + bytes),
            &mut dst.slice_mut(dst_offset..dst_offset + bytes),
        )?;
        Ok(())
    }

    fn copy_dtod_2d(
        &mut self,
        src: &Self::Buf,
        src_offset: usize,
        src_pitch: usize,
        dst: &mut Self::Buf,
        dst_offset: usize,
        dst_pitch: usize,
        width: usize,
        height: usize,
    ) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let stream = self.gpu.stream();
        let copy = sys::CUDA_MEMCPY2D_v2 {
            srcXInBytes: 0,
            srcY: 0,
            srcMemoryType: sys::CUmemorytype_enum::CU_MEMORYTYPE_DEVICE,
            srcHost: std::ptr::null(),
            srcDevice: src.device_ptr(stream).0 + src_offset as u64,
            srcArray: std::ptr::null_mut(),
            srcPitch: src_pitch,
            dstXInBytes: 0,
            dstY: 0,
            dstMemoryType: sys::CUmemorytype_enum::CU_MEMORYTYPE_DEVICE,
            dstHost: std::ptr::null_mut(),
            dstDevice: dst.device_ptr(stream).0 + dst_offset as u64,
            dstArray: std::ptr::null_mut(),
            dstPitch: dst_pitch,
            WidthInBytes: width,
            Height: height,
        };
        // SAFETY: source and destination device ranges are valid for `height` pitched rows of `width` bytes.
        unsafe { sys::cuMemcpy2DAsync_v2(&raw const copy, stream.cu_stream()) }
            .result()
            .context("cuMemcpy2DAsync_v2")?;
        Ok(())
    }

    fn zero_range(&mut self, dst: &mut Self::Buf, offset: usize, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.gpu
            .stream()
            .memset_zeros(&mut dst.slice_mut(offset..offset + bytes))?;
        Ok(())
    }

    fn sync(&mut self) -> Result<()> {
        Ok(self.gpu.stream().synchronize()?)
    }

    fn extra_scratch_vram_bytes(&self) -> usize {
        self.act_q_u8.len() + self.act_q_sc.len() + self.act_q_outer.len() * 4
    }

    fn has_kernel(&self, id: KernelId) -> bool {
        self.kernels.resolve(id).is_some()
    }

    fn launch_kernel(
        &mut self,
        id: KernelId,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem: u32,
        args: &KernelArgs<'_, Self::Buf>,
    ) -> Result<()> {
        let func = self
            .kernels
            .resolve(id)
            .with_context(|| format!("CUDA kernel `{}` not loaded", id.name()))?;
        let stream = self.gpu.stream();
        let mut ka = CudaKernelArgs::default();
        for s in args.bufs() {
            ka.u64(s.buf.device_ptr(stream).0 + s.offset as u64);
        }
        for &sc in args.scalars() {
            match sc {
                ScalarArg::U32(v) => {
                    ka.u32(v);
                }
                ScalarArg::I32(v) => {
                    ka.i32(v);
                }
                ScalarArg::F32(v) => {
                    ka.f32(v);
                }
            }
        }
        let cfg = LaunchConfig {
            grid_dim: (grid[0], grid[1], grid[2]),
            block_dim: (block[0], block[1], block[2]),
            shared_mem_bytes: shared_mem,
        };
        // SAFETY: `KernelArgs` matches canonical Laminar `BlockIr` CUDA ABI for `id`.
        unsafe { ka.launch(stream, func, cfg) }
    }

    fn attn_launch_geometry(
        &self,
        id: KernelId,
        n_q: usize,
        n_kv: usize,
        rows: usize,
        n_splits: u32,
    ) -> ([u32; 3], [u32; 3]) {
        match id {
            KernelId::GqaAttnBf16 | KernelId::GqaAttnBf16Batched => {
                ([n_kv as u32, rows as u32, 1], [128, 1, 1])
            }
            KernelId::GqaAttnNvfp4Splitk | KernelId::GqaAttnNvfp4SplitkBatched => {
                ([n_kv as u32, rows as u32, n_splits], [128, 1, 1])
            }
            _ => ([n_q as u32, rows as u32, 1], [128, 1, 1]),
        }
    }

    fn choose_attn_splits(&self, eff_kv: usize, rows: usize) -> u32 {
        choose_attn_splits(eff_kv, rows)
    }

    fn linear(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &LinearWeight<Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        _add_residual: bool,
        ctx: LinearCtx,
    ) -> Result<bool> {
        match w {
            LinearWeight::Nvfp4(nv) => self.linear_nvfp4(x, nv, y, m, false, ctx),
            LinearWeight::Bf16 {
                w: wb,
                out_dim,
                in_dim,
            } => {
                self.gemm_bf16(x, BufSlice::full(wb), y, m, *out_dim, *in_dim)?;
                Ok(false)
            }
            LinearWeight::Fp8B128 {
                q,
                s,
                out_dim,
                in_dim,
            } => self.linear_fp8_b128(x, q, s, y, m, *out_dim, *in_dim),
            LinearWeight::Int4G128 {
                w_packed,
                scales,
                out_dim,
                in_dim,
            } => self.linear_int4_g128(x, w_packed, scales, y, m, *out_dim, *in_dim),
            other => bail!(
                "CudaDecoderBackend currently executes NVFP4, BF16, FP8-B128, and INT4-G128 linear weights, got {:?}",
                other.format()
            ),
        }
    }

    fn linear_nvfp4(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &Nvfp4Linear<Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        _add_residual: bool,
        ctx: LinearCtx,
    ) -> Result<bool> {
        let stream = self.gpu.stream();
        let x_ptr = self.ptr_of(x);
        let y_ptr = self.ptr_of(y);
        let (w4a4_on, w4a4_prefill_on, w4a8_prefill_on) = self.quant_flags(m, ctx);
        if (w4a4_on || w4a4_prefill_on)
            && w.in_dim.is_multiple_of(16)
            && let Some(w4a4) = self.kernels.w4a4.as_ref()
        {
            let aq_u8 = self.act_q_u8.device_ptr(stream).0;
            let aq_sc = self.act_q_sc.device_ptr(stream).0;
            let aq_out = self.act_q_outer.device_ptr(stream).0;
            launch_quant_act_nvfp4(
                stream,
                &w4a4.quant_act_nvfp4,
                x_ptr,
                aq_u8,
                aq_sc,
                aq_out,
                m,
                w.in_dim,
            )?;
            launch_nvfp4_w4a4_linear(stream, w4a4, aq_u8, aq_sc, aq_out, w, y_ptr, m)?;
            return Ok(false);
        }
        if w4a8_prefill_on
            && w.in_dim.is_multiple_of(64)
            && let Some(w4a8) = self.kernels.w4a8.as_ref()
        {
            let aq_u8 = self.act_q_u8.device_ptr(stream).0;
            let aq_out = self.act_q_outer.device_ptr(stream).0;
            launch_quant_act_fp8_e4m3(
                stream,
                &w4a8.quant_act_fp8_e4m3,
                x_ptr,
                aq_u8,
                aq_out,
                m,
                w.in_dim,
            )?;
            launch_nvfp4_w4a8_prefill_linear(stream, w4a8, aq_u8, aq_out, w, y_ptr, m)?;
            return Ok(false);
        }
        let nvfp4 = self
            .kernels
            .nvfp4
            .as_ref()
            .context("NVFP4 linear weight requires NVFP4 canonical kernels")?;
        launch_nvfp4_linear(stream, nvfp4, x_ptr, w, y_ptr, m)?;
        Ok(false)
    }

    fn linear_qkvg(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        wq: &LinearWeight<Self::Buf>,
        wk: &LinearWeight<Self::Buf>,
        wv: &LinearWeight<Self::Buf>,
        wg: Option<&LinearWeight<Self::Buf>>,
        q_out: BufSlice<'_, Self::Buf>,
        k_out: BufSlice<'_, Self::Buf>,
        v_out: BufSlice<'_, Self::Buf>,
        g_out: BufSlice<'_, Self::Buf>,
        m: usize,
        ctx: LinearCtx,
    ) -> Result<()> {
        if let (
            LinearWeight::Nvfp4(wq_nv),
            LinearWeight::Nvfp4(wk_nv),
            LinearWeight::Nvfp4(wv_nv),
            Some(LinearWeight::Nvfp4(wg_nv)),
            Some(nvfp4),
        ) = (wq, wk, wv, wg, self.kernels.nvfp4.as_ref())
        {
            let stream = self.gpu.stream();
            let x_ptr = self.ptr_of(x);
            let yq = self.ptr_of(q_out);
            let yk = self.ptr_of(k_out);
            let yv = self.ptr_of(v_out);
            let yg = self.ptr_of(g_out);
            let (w4a4_on, w4a4_prefill_on, w4a8_prefill_on) = self.quant_flags(m, ctx);
            if (w4a4_on || w4a4_prefill_on)
                && wq_nv.in_dim.is_multiple_of(16)
                && let Some(w4a4) = self.kernels.w4a4.as_ref()
            {
                let aq_u8 = self.act_q_u8.device_ptr(stream).0;
                let aq_sc = self.act_q_sc.device_ptr(stream).0;
                let aq_out = self.act_q_outer.device_ptr(stream).0;
                launch_quant_act_nvfp4(
                    stream,
                    &w4a4.quant_act_nvfp4,
                    x_ptr,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    m,
                    wq_nv.in_dim,
                )?;
                return launch_nvfp4_w4a4_qkvg(
                    stream, w4a4, aq_u8, aq_sc, aq_out, wq_nv, wk_nv, wv_nv, wg_nv, yq, yk, yv, yg,
                    m,
                );
            }
            if w4a8_prefill_on
                && wq_nv.in_dim.is_multiple_of(64)
                && let Some(w4a8) = self.kernels.w4a8.as_ref()
            {
                let aq_u8 = self.act_q_u8.device_ptr(stream).0;
                let aq_out = self.act_q_outer.device_ptr(stream).0;
                launch_quant_act_fp8_e4m3(
                    stream,
                    &w4a8.quant_act_fp8_e4m3,
                    x_ptr,
                    aq_u8,
                    aq_out,
                    m,
                    wq_nv.in_dim,
                )?;
                return launch_nvfp4_w4a8_prefill_qkvg(
                    stream, w4a8, aq_u8, aq_out, wq_nv, wk_nv, wv_nv, wg_nv, yq, yk, yv, yg, m,
                );
            }
            if m == 1 {
                return launch_nvfp4_qkvg_gemv(
                    stream, nvfp4, x_ptr, wq_nv, wk_nv, wv_nv, wg_nv, yq, yk, yv, yg,
                );
            }
            return launch_nvfp4_qkvg(
                stream, nvfp4, x_ptr, wq_nv, wk_nv, wv_nv, wg_nv, yq, yk, yv, yg, m,
            );
        }
        let _ = self.linear(x, wq, q_out, m, false, ctx)?;
        let _ = self.linear(x, wk, k_out, m, false, ctx)?;
        let _ = self.linear(x, wv, v_out, m, false, ctx)?;
        if let Some(w_gate) = wg {
            let _ = self.linear(x, w_gate, g_out, m, false, ctx)?;
        }
        Ok(())
    }

    fn linear_nvfp4_qkv(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        wq: &Nvfp4Linear<Self::Buf>,
        wk: &Nvfp4Linear<Self::Buf>,
        wv: &Nvfp4Linear<Self::Buf>,
        q_out: BufSlice<'_, Self::Buf>,
        k_out: BufSlice<'_, Self::Buf>,
        v_out: BufSlice<'_, Self::Buf>,
        m: usize,
        ctx: LinearCtx,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        let x_ptr = self.ptr_of(x);
        let yq = self.ptr_of(q_out);
        let yk = self.ptr_of(k_out);
        let yv = self.ptr_of(v_out);
        let (w4a4_on, _, _) = self.quant_flags(m, ctx);
        if w4a4_on
            && wq.in_dim.is_multiple_of(16)
            && let Some(w4a4) = self.kernels.w4a4.as_ref()
        {
            let aq_u8 = self.act_q_u8.device_ptr(stream).0;
            let aq_sc = self.act_q_sc.device_ptr(stream).0;
            let aq_out = self.act_q_outer.device_ptr(stream).0;
            launch_quant_act_nvfp4(
                stream,
                &w4a4.quant_act_nvfp4,
                x_ptr,
                aq_u8,
                aq_sc,
                aq_out,
                m,
                wq.in_dim,
            )?;
            launch_nvfp4_w4a4_linear(stream, w4a4, aq_u8, aq_sc, aq_out, wq, yq, m)?;
            launch_nvfp4_w4a4_linear(stream, w4a4, aq_u8, aq_sc, aq_out, wk, yk, m)?;
            launch_nvfp4_w4a4_linear(stream, w4a4, aq_u8, aq_sc, aq_out, wv, yv, m)?;
            return Ok(());
        }
        if m > 1
            && let Some(nvfp4) = self.kernels.nvfp4.as_ref()
        {
            return launch_nvfp4_qkv(stream, nvfp4, x_ptr, wq, wk, wv, yq, yk, yv, m);
        }
        let _ = self.linear_nvfp4(x, wq, q_out, m, false, ctx)?;
        let _ = self.linear_nvfp4(x, wk, k_out, m, false, ctx)?;
        let _ = self.linear_nvfp4(x, wv, v_out, m, false, ctx)?;
        Ok(())
    }

    fn linear_nvfp4_gate_up_swiglu(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w_gate: &Nvfp4Linear<Self::Buf>,
        w_up: &Nvfp4Linear<Self::Buf>,
        out: BufSlice<'_, Self::Buf>,
        m: usize,
        ctx: LinearCtx,
    ) -> Result<bool> {
        let Some(nvfp4) = self.kernels.nvfp4.as_ref() else {
            return Ok(false);
        };
        let stream = self.gpu.stream();
        let x_ptr = self.ptr_of(x);
        let y_ptr = self.ptr_of(out);
        let (w4a4_on, w4a4_prefill_on, w4a8_prefill_on) = self.quant_flags(m, ctx);
        if (w4a4_on || w4a4_prefill_on)
            && w_gate.in_dim.is_multiple_of(16)
            && let Some(w4a4) = self.kernels.w4a4.as_ref()
        {
            let aq_u8 = self.act_q_u8.device_ptr(stream).0;
            let aq_sc = self.act_q_sc.device_ptr(stream).0;
            let aq_out = self.act_q_outer.device_ptr(stream).0;
            launch_quant_act_nvfp4(
                stream,
                &w4a4.quant_act_nvfp4,
                x_ptr,
                aq_u8,
                aq_sc,
                aq_out,
                m,
                w_gate.in_dim,
            )?;
            launch_nvfp4_w4a4_gate_up_swiglu(
                stream, w4a4, aq_u8, aq_sc, aq_out, w_gate, w_up, y_ptr, m,
            )?;
            return Ok(true);
        }
        if w4a8_prefill_on
            && w_gate.in_dim.is_multiple_of(64)
            && let Some(w4a8) = self.kernels.w4a8.as_ref()
        {
            let aq_u8 = self.act_q_u8.device_ptr(stream).0;
            let aq_out = self.act_q_outer.device_ptr(stream).0;
            launch_quant_act_fp8_e4m3(
                stream,
                &w4a8.quant_act_fp8_e4m3,
                x_ptr,
                aq_u8,
                aq_out,
                m,
                w_gate.in_dim,
            )?;
            launch_nvfp4_w4a8_prefill_gate_up_swiglu(
                stream, w4a8, aq_u8, aq_out, w_gate, w_up, y_ptr, m,
            )?;
            return Ok(true);
        }
        launch_nvfp4_gate_up_swiglu(stream, nvfp4, x_ptr, w_gate, w_up, y_ptr, m)?;
        Ok(true)
    }

    fn lm_head_nvfp4_f32(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &Nvfp4Linear<Self::Buf>,
        logits_f32: BufSlice<'_, Self::Buf>,
        m: usize,
        vocab: usize,
        hidden: usize,
        out_mul: f32,
        softcap: f32,
        _ctx: LinearCtx,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        let x_ptr = self.ptr_of(x);
        let y_ptr = self.ptr_of(logits_f32);
        if m > 1
            && self.lm_head_w4a4
            && let Some(w4a4) = self.kernels.w4a4.as_ref()
        {
            let aq_u8 = self.act_q_u8.device_ptr(stream).0;
            let aq_sc = self.act_q_sc.device_ptr(stream).0;
            let aq_out = self.act_q_outer.device_ptr(stream).0;
            launch_quant_act_nvfp4(
                stream,
                &w4a4.quant_act_nvfp4,
                x_ptr,
                aq_u8,
                aq_sc,
                aq_out,
                m,
                hidden,
            )?;
            let mut a = CudaKernelArgs::default();
            a.arg(aq_u8)
                .arg(aq_sc)
                .arg(aq_out)
                .arg(w.w_u8.device_ptr(stream).0)
                .arg(w.sc_u8.device_ptr(stream).0)
                .arg(y_ptr)
                .arg(w.gs2)
                .arg(out_mul)
                .arg(softcap)
                .arg(m as u32)
                .arg(vocab as u32)
                .arg(hidden as u32);
            // SAFETY: matches `laminar_lm_head_nvfp4_w4a4_f32`.
            unsafe {
                return a.launch(
                    stream,
                    &w4a4.lm_head_nvfp4_w4a4,
                    lcfg(
                        ((vocab as u32).div_ceil(32), (m as u32).div_ceil(16), 1),
                        (128, 1, 1),
                    ),
                );
            }
        }
        let nvfp4 = self
            .kernels
            .nvfp4
            .as_ref()
            .context("NVFP4 lm_head requires NVFP4 canonical kernels")?;
        let (grid_x, grid_y, block_x) = if m == 1 {
            ((vocab as u32).div_ceil(8), 1, 128)
        } else {
            ((vocab as u32).div_ceil(16), (m as u32).div_ceil(16), 64)
        };
        let mut a = CudaKernelArgs::default();
        a.arg(x_ptr)
            .arg(w.w_u8.device_ptr(stream).0)
            .arg(w.sc_u8.device_ptr(stream).0)
            .arg(y_ptr)
            .arg(w.gs2)
            .arg(out_mul)
            .arg(softcap)
            .arg(m as u32)
            .arg(vocab as u32)
            .arg(hidden as u32);
        // SAFETY: matches `laminar_lm_head_nvfp4_f32`.
        unsafe {
            a.launch(
                stream,
                &nvfp4.lm_head_nvfp4,
                lcfg((grid_x, grid_y, 1), (block_x, 1, 1)),
            )
        }
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "standard BLAS GEMM dimensions (x, w, y, m, n, k)"
    )]
    fn gemm_bf16_small_n(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: BufSlice<'_, Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let Some(df) = self.kernels.dflash.as_ref() else {
            return self.gemm_bf16(x, w, y, m, n, k);
        };
        let stream = self.gpu.stream();
        let mut a = CudaKernelArgs::default();
        a.arg(self.ptr_of(x))
            .arg(self.ptr_of(w))
            .arg(self.ptr_of(y))
            .arg(m as u32)
            .arg(n as u32)
            .arg(k as u32);
        // SAFETY: matches `laminar_gemm_bf16_small_n`.
        unsafe {
            a.launch(
                stream,
                &df.gemm_bf16_small_n,
                lcfg(
                    ((n as u32).div_ceil(4), (m as u32).div_ceil(2), 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "standard BLAS GEMM dimensions (x, w, y, m, n, k)"
    )]
    fn gemm_bf16(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: BufSlice<'_, Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let func = self
            .kernels
            .gemm_bf16
            .as_ref()
            .context("BF16 linear weight requires laminar_gemm_bf16")?;
        let (grid_x, grid_y) = if m == 1 {
            ((n as u32).div_ceil(4), 1)
        } else {
            ((n as u32).div_ceil(16), (m as u32).div_ceil(16))
        };
        let stream = self.gpu.stream();
        let mut a = CudaKernelArgs::default();
        a.arg(self.ptr_of(x))
            .arg(self.ptr_of(w))
            .arg(self.ptr_of(y))
            .arg(m as u32)
            .arg(n as u32)
            .arg(k as u32);
        // SAFETY: matches `laminar_gemm_bf16`.
        unsafe { a.launch(stream, func, lcfg((grid_x, grid_y, 1), (128, 1, 1))) }
    }

    fn graphs_enabled(&self) -> bool {
        !self.no_cuda_graph
            && self
                .tp_comm
                .as_ref()
                .is_none_or(|(_, c)| c.is_gpu_graph_safe())
    }

    fn run_or_capture_decode_graph<F>(
        &mut self,
        key: DecodeGraphKey,
        _pos0: usize,
        record: F,
    ) -> Result<()>
    where
        F: FnOnce(&mut Self) -> Result<()>,
    {
        if !self.decode_graphs.contains_key(&key) {
            let stream = Arc::clone(self.gpu.stream());
            let label = format!(
                "generic_cuda_b{}_ss{}_s{}_sp{}_t{}_a{}",
                key.batch,
                usize::from(key.single_slot_kv),
                key.first_slot,
                key.n_splits_global,
                usize::from(key.capture_taps),
                usize::from(key.run_argmax),
            );
            let graph = capture_graph(&stream, &label, || record(self))?;
            self.decode_graphs.insert(key, graph);
        }
        self.decode_graphs.launch(&key)
    }

    fn tp_all_reduce_bf16(&mut self, buf: &mut Self::Buf, n_elems: usize) -> Result<()> {
        if let Some((rank, comm)) = &self.tp_comm {
            comm.all_reduce_bf16_in_place(*rank, self.gpu.stream(), buf, n_elems)?;
        }
        Ok(())
    }

    fn tp_all_reduce_res_rmsnorm_bf16(
        &mut self,
        partial: &Self::Buf,
        residual: &mut Self::Buf,
        norm_w: &Self::Buf,
        normed_out: &mut Self::Buf,
        n_toks: usize,
        hidden: usize,
        eps: f32,
        plus_one: bool,
    ) -> Result<bool> {
        if let Some((rank, comm)) = &self.tp_comm {
            return comm.all_reduce_res_rmsnorm_bf16(
                *rank,
                self.gpu.stream(),
                partial,
                residual,
                norm_w,
                normed_out,
                n_toks,
                hidden,
                eps,
                plus_one,
            );
        }
        Ok(false)
    }

    fn encode_vision_images(
        &mut self,
        images: &[(usize, &PreparedImage)],
        cached_tokens: usize,
    ) -> Result<EncodedVisionBatch<Self::VisionSpan>> {
        if images.is_empty() {
            return Ok(EncodedVisionBatch::default());
        }
        let need_any = images
            .iter()
            .any(|(off, img)| off.saturating_add(img.tokens()) > cached_tokens);
        let mut vision_cached = 0usize;
        for &(off, img) in images {
            if off.saturating_add(img.tokens()) <= cached_tokens {
                vision_cached += 1;
            }
        }
        let mut spans = Vec::new();
        let mut vision_seconds = 0.0_f64;
        if need_any {
            let t_vis = Instant::now();
            let vis = self.vision.as_mut().context(
                "prompt contains images, but Muse Glimmer vision encoder is not loaded (start with --vision)",
            )?;
            for &(off, img) in images {
                let n_vis = img.tokens();
                if off.saturating_add(n_vis) > cached_tokens {
                    let emb = vis.encode_prepared_image_bf16(img)?;
                    spans.push((off, emb, n_vis));
                }
            }
            vision_seconds = t_vis.elapsed().as_secs_f64();
        }
        Ok(EncodedVisionBatch {
            spans,
            vision_seconds,
            vision_cached,
        })
    }

    fn splice_vision_span(
        &mut self,
        span: &Self::VisionSpan,
        src_offset: usize,
        dst: &mut Self::Buf,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.gpu.stream().memcpy_dtod(
            &span.slice(src_offset..src_offset + bytes),
            &mut dst.slice_mut(dst_offset..dst_offset + bytes),
        )?;
        Ok(())
    }

    fn after_vision_prefill(&mut self) {
        let _ = self.gpu.trim_mem_pool();
    }

    fn mistral5_wide_residual(&mut self, args: WideResidualArgs<'_, Self::Buf>) -> Result<()> {
        let ml5 = self.ml5.as_ref().context("Mistral 5 CUDA ops not loaded")?;
        ml5.launch_wide_residual(
            self.gpu.stream(),
            args.streams,
            0,
            args.sub_out1,
            args.sub_out2,
            args.norm1_w,
            args.out1,
            args.norm2_w,
            args.out2,
            args.num_tokens,
            args.dim,
            args.num_streams,
            args.flags,
            args.eps,
            args.max_forget,
            args.write_logit,
            args.retention_logit,
            args.read1_logit,
            args.read2_logit,
        )
    }

    fn mistral5_clamped_relu2_inplace(
        &mut self,
        buf: &Self::Buf,
        n_elems: u32,
        clamp_scale: f32,
    ) -> Result<()> {
        let ml5 = self.ml5.as_ref().context("Mistral 5 CUDA ops not loaded")?;
        ml5.launch_clamped_relu2_inplace(self.gpu.stream(), buf, n_elems, clamp_scale)
    }

    fn mistral5_gdp_slice(&mut self, args: GdpSliceArgs<'_, Self::Buf>) -> Result<()> {
        let ml5 = self.ml5.as_ref().context("Mistral 5 CUDA ops not loaded")?;
        ml5.launch_gdp_slice(
            self.gpu.stream(),
            args.qkv_buf,
            args.qkv_off as u64,
            args.db_buf,
            args.db_off as u64,
            args.conv_w,
            args.a_log,
            args.dt_bias,
            args.o_norm_w,
            args.conv_state,
            args.conv_state_off as u64,
            args.ssm_state,
            args.ssm_state_off as u64,
            args.out_buf,
            args.out_off as u64,
            args.num_tokens,
            args.n_v_heads,
            args.qk_head_dim,
            args.v_head_dim,
            args.num_householder,
            args.conv_dim,
            args.qkv_stride,
            args.db_stride,
            args.eps,
        )
    }

    fn mistral5_layernorm(
        &mut self,
        x: &Self::Buf,
        w: &Self::Buf,
        b: &Self::Buf,
        y: &Self::Buf,
        num_tokens: u32,
        dim: u32,
        eps: f32,
    ) -> Result<()> {
        let ml5 = self.ml5.as_ref().context("Mistral 5 CUDA ops not loaded")?;
        ml5.launch_layernorm(self.gpu.stream(), x, 0, w, b, y, 0, num_tokens, dim, eps)
    }

    fn mistral5_dsa_slice(&mut self, args: DsaSliceArgs<'_, Self::Buf>) -> Result<()> {
        let ml5 = self.ml5.as_ref().context("Mistral 5 CUDA ops not loaded")?;
        let stream = self.gpu.stream();
        let kv_off = (args.kv_base * args.kv_w as usize * 2) as u64;
        ml5.launch_dsa_kv_append(
            stream,
            args.qkv_buf,
            args.qkv_off as u64,
            args.kv_k,
            kv_off,
            args.kv_v,
            kv_off,
            args.num_tokens,
            args.pos0,
            args.head_dim,
            args.qkv_stride,
            args.q_w,
            args.q_w + args.kv_w,
        )?;
        if let (
            Some((idx_q, idx_q_off)),
            Some((idx_kw, idx_kw_off)),
            Some(k_norm_w),
            Some(k_norm_b),
            Some((idx_k_cache, idx_k_off)),
            Some(idx_scores),
        ) = (
            args.idx_q,
            args.idx_kw,
            args.idx_k_norm_w,
            args.idx_k_norm_b,
            args.idx_k_cache,
            args.idx_scores,
        ) {
            ml5.launch_dsa_idx_k_append(
                stream,
                idx_kw,
                idx_kw_off as u64,
                k_norm_w,
                k_norm_b,
                idx_k_cache,
                idx_k_off as u64,
                args.num_tokens,
                args.pos0,
                args.idx_dim,
                args.kw_stride,
                1e-6,
            )?;
            ml5.launch_dsa_indexer_topk(
                stream,
                idx_q,
                idx_q_off as u64,
                idx_kw,
                idx_kw_off as u64,
                idx_k_cache,
                idx_k_off as u64,
                idx_scores,
                args.topk_buf,
                args.topk_off as u64,
                args.num_tokens,
                args.pos0,
                args.idx_heads,
                args.idx_dim,
                args.top_k,
                args.capacity,
            )?;
        }
        ml5.launch_dsa_mqa_attention(
            stream,
            args.qkv_buf,
            args.qkv_off as u64,
            args.kv_k,
            kv_off,
            args.kv_v,
            kv_off,
            args.topk_buf,
            args.topk_off as u64,
            args.out_buf,
            args.out_off as u64,
            args.num_tokens,
            args.pos0,
            args.n_q,
            args.head_dim,
            args.qkv_stride,
            args.eff_topk,
        )
    }

    fn mistral5_moe_nvfp4_w1_clamped(
        &mut self,
        x: &Self::Buf,
        topk_ids: &Self::Buf,
        w_u8: &Self::Buf,
        sc_u8: &Self::Buf,
        out: &Self::Buf,
        num_tokens: u32,
        topk: u32,
        latent_dim: u32,
        hidden_dim: u32,
        global_scale: f32,
        clamp_scale: f32,
    ) -> Result<()> {
        let ml5 = self.ml5.as_ref().context("Mistral 5 CUDA ops not loaded")?;
        ml5.launch_moe_nvfp4_w1_clamped(
            self.gpu.stream(),
            x,
            topk_ids,
            w_u8,
            sc_u8,
            out,
            num_tokens,
            topk,
            latent_dim,
            hidden_dim,
            global_scale,
            clamp_scale,
        )
    }

    fn supports_dosa_compressed_f32(&self) -> bool {
        true
    }

    fn dosa_compressed_indexer_f32(
        &mut self,
        q_f32: BufSlice<'_, Self::Buf>,
        k_grp_f32: BufSlice<'_, Self::Buf>,
        w_f32: BufSlice<'_, Self::Buf>,
        out_group_ids: BufSlice<'_, Self::Buf>,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        n_groups: usize,
        start_pos: usize,
        kpool: usize,
        prior_group_budget: usize,
        weights_scale: f32,
        cfg: &crate::dosa_indexer::DosaIndexerConfig,
    ) -> Result<()> {
        let q_ptr = self.ptr_of(q_f32);
        let k_ptr = self.ptr_of(k_grp_f32);
        let w_ptr = self.ptr_of(w_f32);
        let out_ptr = self.ptr_of(out_group_ids);
        if self.dosa.is_none() {
            let kernels = crate::dosa_indexer::cuda::CudaDosaIndexerKernels::compile_and_load(
                self.gpu.context(),
                &self.gpu.arch_caps(),
            )?;
            let scratch = crate::dosa_indexer::cuda::CudaDosaScratch::empty(self.gpu.stream())?;
            self.dosa = Some((kernels, scratch));
        }
        let (kernels, scratch) = self.dosa.as_mut().expect("dosa initialized");
        kernels.launch_compressed_f32(
            self.gpu.stream(),
            scratch,
            q_ptr,
            k_ptr,
            w_ptr,
            out_ptr,
            seq_len,
            n_heads,
            head_dim,
            n_groups,
            start_pos,
            kpool,
            prior_group_budget,
            weights_scale,
            cfg,
        )
    }
}

// ============================================================================
// Public Type Aliases, Loaders & VRAM Budget Verification (100% API-Compatible)
// ============================================================================

/// Live NVIDIA CUDA backend for [`GenericDecoderEngine`].
pub type CudaDecoderBackend = LaminarDecoderBackend<CudaDriver>;

/// Complete NVIDIA CUDA runtime for any dense, Mamba-2, Mistral-5, DeepSeek-V4.1, or MoE
/// [`DecoderArchSpec`] checkpoint.
pub type GenericCudaDecoderModel =
    GenericDecoderEngine<super::HybridDecoderBackend<CudaDecoderBackend>>;

impl GenericCudaDecoderModel {
    /// Auto-detects `config.json`, loads weights (`NVFP4` or `BF16`) with BF16 KV cache and no
    /// external drafter, and constructs a ready-to-run [`GenericCudaDecoderModel`].
    pub fn load(model_dir: impl AsRef<Path>, capacity: usize, max_batch: usize) -> Result<Self> {
        Self::load_with_options(model_dir, DecoderLoadOptions::bf16(capacity, max_batch))
    }

    /// Auto-detects `config.json`, loads weights, hybrid BF16/NVFP4 KV caches, and optional
    /// `DFlash-2` drafter according to `opts`, returning a ready-to-run [`GenericCudaDecoderModel`].
    pub fn load_with_options(
        model_dir: impl AsRef<Path>,
        opts: DecoderLoadOptions<'_>,
    ) -> Result<Self> {
        let dir = model_dir.as_ref();
        let max_batch = opts.max_batch.clamp(1, MAX_GENERIC_CUDA_BATCH);
        if let Ok(spec) = DecoderArchSpec::from_hf_config_json(dir)
            && super::Dsv41GenericBackend::is_deepseek_v41(&spec)
        {
            let dsv = super::Dsv41GenericBackend::load_cuda(dir, spec, opts)?;
            let cap = dsv.capacity();
            let max_chunk = dsv.max_chunk();
            return Self::from_backend(
                super::HybridDecoderBackend::DeepSeekV41(Box::new(dsv)),
                cap,
                max_batch,
                max_chunk,
            );
        }
        let backend = CudaDecoderBackend::load_with_options(dir, opts)?;
        let cap = backend.state.capacity;
        let model = Self::from_backend(
            super::HybridDecoderBackend::Native(backend),
            cap,
            max_batch,
            DEFAULT_DECODER_PREFILL_CHUNK,
        )?;
        model.verify_vram_budget()?;
        Ok(model)
    }

    /// Formal static VRAM budget for `muse_glimmer` deployments (`None` for other architectures).
    #[must_use]
    pub fn vram_budget(&self) -> Option<MuseGlimmerVramBudget> {
        let b = self.backend().as_native()?;
        let cfg = b.driver.mg_cfg.as_ref()?;
        Some(MuseGlimmerVramBudget::compute(
            cfg,
            b.state.dflash.as_ref().map(|d| &d.cfg),
            b.driver.vision.as_ref().map(MuseGlimmerVisionCuda::config),
            self.capacity(),
            self.max_batch(),
            self.kv_mode(),
        ))
    }

    /// Exact sum of currently allocated persistent GPU device bytes across weights, KV, and scratch.
    #[must_use]
    pub fn actual_allocated_vram_bytes(&self) -> usize {
        self.backend().as_native().map_or_else(
            || self.total_weight_bytes(),
            CudaDecoderBackend::actual_allocated_vram_bytes,
        )
    }

    /// Loads and attaches the Muse Glimmer 1.5 CUDA perception (vision) encoder from `model_dir`.
    pub fn attach_vision(&mut self, model_dir: impl AsRef<Path>) -> Result<()> {
        let b = self
            .backend_mut()
            .as_native_mut()
            .context("vision attachment is not supported on deepseek_v41 generic backend")?;
        let vis = MuseGlimmerVisionCuda::load(&b.driver.gpu, model_dir.as_ref())?;
        b.driver.vision = Some(vis);
        self.verify_vram_budget()?;
        Ok(())
    }

    /// Whether a CUDA vision encoder is attached.
    #[must_use]
    pub const fn has_vision(&self) -> bool {
        match self.backend().as_native() {
            Some(b) => b.driver.vision.is_some(),
            None => false,
        }
    }

    fn verify_vram_budget(&self) -> Result<()> {
        let Some(budget) = self.vram_budget() else {
            return Ok(());
        };
        let Some(b) = self.backend().as_native() else {
            return Ok(());
        };
        if !b.state.stage.is_full()
            || b.driver.tp_comm.is_some()
            || b.state
                .embed_tokens
                .as_ref()
                .is_some_and(DeviceEmbedTable::is_gpu_nvfp4)
        {
            return Ok(());
        }
        let actual_target_w = b.state.target_weight_bytes;
        let actual_df_w = b
            .state
            .dflash
            .as_ref()
            .map_or(0, Dflash2UnifiedState::total_bytes);
        let actual_vis_w = b
            .driver
            .vision
            .as_ref()
            .map_or(0, |v| v.weight_vram_bytes() + v.dequant_scratch_bytes());
        let actual_kv = b.actual_kv_vram_bytes();
        let actual_target_s = b.actual_target_scratch_vram_bytes();
        let actual_df_s = b
            .state
            .dflash
            .as_ref()
            .map_or(0, Dflash2UnifiedState::scratch_vram_bytes);
        let actual_total = b.actual_allocated_vram_bytes();

        ensure!(
            actual_target_w <= budget.target_weights_vram,
            "target weights VRAM ({actual_target_w}) exceeded static budget ({})",
            budget.target_weights_vram
        );
        ensure!(
            actual_df_w <= budget.dflash_weights_vram,
            "DFlash-2 weights VRAM ({actual_df_w}) exceeded static budget ({})",
            budget.dflash_weights_vram
        );
        ensure!(
            actual_vis_w <= budget.vision_weights_vram,
            "vision weights VRAM ({actual_vis_w}) exceeded static budget ({})",
            budget.vision_weights_vram
        );
        ensure!(
            actual_kv <= budget.kv_cache_vram,
            "KV cache VRAM ({actual_kv}) exceeded static budget ({})",
            budget.kv_cache_vram
        );
        ensure!(
            actual_target_s <= budget.target_scratch_vram,
            "target scratch VRAM ({actual_target_s}) exceeded static budget ({})",
            budget.target_scratch_vram
        );
        ensure!(
            actual_df_s <= budget.dflash_scratch_vram,
            "DFlash-2 scratch VRAM ({actual_df_s}) exceeded static budget ({})",
            budget.dflash_scratch_vram
        );
        ensure!(
            actual_total <= budget.allocated_idle_vram_bytes(),
            "total allocated idle VRAM ({actual_total}) exceeded static budget ({})",
            budget.allocated_idle_vram_bytes()
        );

        let gib = 1024.0 * 1024.0 * 1024.0;
        eprintln!(
            "[generic-cuda] VRAM budget verified: actual_idle={:.3} GiB <= static_alloc={:.3} GiB | idle_bound={:.3} GiB | worst_case_4k_peak_bound={:.3} GiB",
            actual_total as f64 / gib,
            budget.allocated_idle_vram_bytes() as f64 / gib,
            budget.idle_vram_bytes() as f64 / gib,
            budget.worst_case_peak_vram_bytes() as f64 / gib,
        );
        Ok(())
    }
}

impl CudaDecoderBackend {
    /// Loads a dense Hugging Face checkpoint onto NVIDIA CUDA with BF16 KV cache.
    pub fn load(model_dir: &Path, capacity: usize, max_batch: usize) -> Result<Self> {
        Self::load_with_options(model_dir, DecoderLoadOptions::bf16(capacity, max_batch))
    }

    /// Loads a dense Hugging Face checkpoint onto NVIDIA CUDA with explicit KV cache precision
    /// and optional `DFlash-2` speculative drafter.
    pub fn load_with_options(model_dir: &Path, opts: DecoderLoadOptions<'_>) -> Result<Self> {
        let gpu = Gpu::new(opts.device_ordinal)?;
        Self::load_with_gpu_and_tp(model_dir, opts, gpu, TpShard::NONE, None)
    }

    /// Loads one tensor-parallel shard onto a pre-opened CUDA `gpu` paired with shared
    /// communicator `tp_comm`.
    pub(crate) fn load_tp_rank(
        model_dir: &Path,
        opts: DecoderLoadOptions<'_>,
        gpu: Gpu,
        tp: TpShard,
        tp_comm: Arc<TpCudaComm>,
    ) -> Result<Self> {
        tp.validate()?;
        ensure!(
            tp.world_size == tp_comm.world_size(),
            "TpShard.world_size ({}) != TpCudaComm.world_size ({})",
            tp.world_size,
            tp_comm.world_size()
        );
        Self::load_with_gpu_and_tp(model_dir, opts, gpu, tp, Some((tp.rank, tp_comm)))
    }

    /// Synchronizes this backend's CUDA stream with the host.
    pub(super) fn synchronize_stream(&self) -> Result<()> {
        self.driver.gpu.stream().synchronize()?;
        Ok(())
    }

    fn actual_allocated_vram_bytes(&self) -> usize {
        self.state.total_weight_bytes
            + self
                .driver
                .vision
                .as_ref()
                .map_or(0, |v| v.weight_vram_bytes() + v.dequant_scratch_bytes())
            + self.actual_kv_vram_bytes()
            + self.actual_target_scratch_vram_bytes()
            + self
                .state
                .dflash
                .as_ref()
                .map_or(0, Dflash2UnifiedState::scratch_vram_bytes)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "configures W4A4/W4A8/W4A16 precision, compiles CUDA cubin bundle, and assembles unified backend"
    )]
    fn load_with_gpu_and_tp(
        model_dir: &Path,
        opts: DecoderLoadOptions<'_>,
        gpu: Gpu,
        tp: TpShard,
        tp_comm: Option<(usize, Arc<TpCudaComm>)>,
    ) -> Result<Self> {
        let t0 = Instant::now();
        tp.validate()?;
        gpu.context()
            .bind_to_thread()
            .with_context(|| format!("binding CUDA device {} context", gpu.ordinal()))?;
        let full_spec = load_and_validate_dense_gqa_spec(model_dir)?;
        ensure!(
            opts.dflash_dir.is_none() || !tp.is_sharded(),
            "DFlash-2 speculative drafter requires a full single-GPU model"
        );
        let mg_cfg = if full_spec.arch_name == "muse_glimmer" {
            MuseGlimmerConfig::load(model_dir).ok()
        } else {
            None
        };

        let want_gpu_embed = std::env::var("SIPHON_CUDA_GPU_EMBED").ok().as_deref() == Some("1");
        let mut loaded = load_stage_checkpoint(
            model_dir,
            opts,
            gpu.stream(),
            tp,
            want_gpu_embed,
            true,
            true,
            true,
            false,
            "CudaDecoderBackend",
            &[],
        )?;
        gpu.stream().synchronize()?;

        let has_nvfp4 = loaded
            .bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A16);
        let caps = gpu.arch_caps();
        let supports_fp8 = caps.supports_fp8();
        let use_w4a4 = has_nvfp4
            && caps.block_scaled_mma
            && std::env::var("SIPHON_MG_W4A4").ok().as_deref() == Some("1");
        let use_w4a4_mlp_prefill = has_nvfp4
            && caps.block_scaled_mma
            && std::env::var("SIPHON_MG_W4A4_PREFILL").ok().as_deref() != Some("0");
        let use_w4a8_prefill = has_nvfp4
            && supports_fp8
            && match std::env::var("SIPHON_MG_W4A8_PREFILL").ok().as_deref() {
                Some("1") => true,
                Some("0") => false,
                _ => !use_w4a4_mlp_prefill,
            };
        let prefill_prec = if use_w4a4_mlp_prefill {
            PrefillPrecision::W4a4
        } else if use_w4a8_prefill {
            PrefillPrecision::W4a8
        } else {
            PrefillPrecision::W4a16
        };
        let lm_head_w4a4 =
            use_w4a4 && std::env::var("SIPHON_MG_LMHEAD_W4A16").ok().as_deref() != Some("1");
        let no_cuda_graph = std::env::var("SIPHON_NO_CUDA_GRAPH").ok().as_deref() == Some("1");

        // CUDA only uses Split-K for GlobalNvfp4 KV cache.
        if !loaded.dims.has_nvfp4_kv {
            loaded
                .bundle_spec
                .attention_modes
                .retain(|m| *m != CanonicalAttentionKind::GqaSplitK);
        }
        if use_w4a4 || prefill_prec == PrefillPrecision::W4a4 {
            loaded
                .bundle_spec
                .weight_precisions
                .push(CanonicalWeightPrecision::Nvfp4W4A4);
        }
        if prefill_prec == PrefillPrecision::W4a8 {
            loaded
                .bundle_spec
                .weight_precisions
                .push(CanonicalWeightPrecision::Nvfp4W4A8);
        }

        let target = caps.to_engine_target();
        let stem = format!("laminar_decoder_{}", loaded.spec.arch_name);
        let cache = KernelJitCache::default_root();
        // `include_dflash` would add six drafter kernels and double the cold compile time.
        let mut extra_kernels = Vec::new();
        if loaded.dims.has_weighted_qk_rope_128 {
            extra_kernels.push("laminar_dflash_qk_norm_rope_kv_append");
        }
        if loaded.dims.has_plain_rope_128
            && siphon_kernels::CANONICAL_CORE_KERNEL_NAMES.contains(&"laminar_rope_kv_append_bf16")
        {
            extra_kernels.push("laminar_rope_kv_append_bf16");
        }
        let selected = loaded.bundle_spec.selected_kernel_names();
        extra_kernels.retain(|name| !selected.contains(name));
        let artifact = cache.compile_canonical_cuda_bundle_with(
            &target,
            &stem,
            &loaded.bundle_spec,
            &extra_kernels,
        )?;
        let cubin_bytes = std::fs::read(&artifact.artifact_path).with_context(|| {
            format!(
                "reading canonical CUDA cubin {}",
                artifact.artifact_path.display()
            )
        })?;
        let module = load_module(gpu.context(), &stem, &cubin_bytes)?;
        let kernels = GenericCudaKernels::load(module, &loaded.bundle_spec, &extra_kernels)?;
        let ml5 = if loaded.dims.has_mistral5_ops() {
            Some(Mistral5CudaOps::load(gpu.context(), &target)?)
        } else {
            None
        };

        let max_chunk = DEFAULT_DECODER_PREFILL_CHUNK;
        let h = loaded.spec.hidden;
        if let Some((_, comm)) = &tp_comm {
            ensure!(
                comm.max_elems() >= max_chunk * h,
                "TpCudaComm max_elems ({}) < required ({})",
                comm.max_elems(),
                max_chunk * h
            );
        }
        let (act_q_u8_len, act_q_sc_len, act_q_outer_len) = if use_w4a4 {
            let max_k = (5 * h).max(loaded.dims.max_inter).max(loaded.dims.max_q_w);
            (
                (max_chunk * (max_k / 2)).max(if prefill_prec == PrefillPrecision::W4a8 {
                    max_chunk * loaded.dims.max_inter.max(loaded.dims.max_q_w).max(h)
                } else {
                    0
                }),
                max_chunk * (max_k / 16),
                max_chunk,
            )
        } else {
            match prefill_prec {
                PrefillPrecision::W4a4 => {
                    let max_k = loaded.dims.max_inter.max(loaded.dims.max_q_w).max(h);
                    (max_chunk * (max_k / 2), max_chunk * (max_k / 16), max_chunk)
                }
                PrefillPrecision::W4a8 => (
                    max_chunk * loaded.dims.max_inter.max(loaded.dims.max_q_w).max(h),
                    1,
                    max_chunk,
                ),
                PrefillPrecision::W4a16 => (1, 1, 1),
            }
        };
        let stream = gpu.stream();
        let act_q_u8 = stream.alloc_zeros::<u8>(act_q_u8_len)?;
        let act_q_sc = stream.alloc_zeros::<u8>(act_q_sc_len)?;
        let act_q_outer = stream.alloc_zeros::<f32>(act_q_outer_len)?;
        let mut htod_stage = Vec::with_capacity(HTOD_STAGE_SLOTS);
        let mut htod_events = Vec::with_capacity(HTOD_STAGE_SLOTS);
        for _ in 0..HTOD_STAGE_SLOTS {
            htod_stage.push(PinnedBuf::zeros(stream, HTOD_STAGE_BYTES)?);
            htod_events.push(
                gpu.context()
                    .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))?,
            );
        }

        let driver = CudaDriver {
            gpu,
            mg_cfg,
            kernels,
            ml5,
            dosa: None,
            act_q_u8,
            act_q_sc,
            act_q_outer,
            htod_stage,
            htod_events,
            htod_ring_idx: 0,
            want_gpu_embed,
            use_w4a4,
            prefill_prec,
            lm_head_w4a4,
            no_cuda_graph,
            decode_graphs: GraphCache::default(),
            tp_comm,
            vision: None,
        };
        Self::assemble(driver, loaded, opts, t0)
    }
}

#[cfg(test)]
mod tests {
    use std::{path::PathBuf, time::Instant};

    use cudarc::driver::sys;
    use siphon::{Checkpoint, DecoderKvMode, MuseGlimmerConfig, SamplingParams};
    use siphon_kernels::canonical_bundle_spec_for_muse_glimmer;

    use crate::{
        host_sampling::sample_logits_host,
        nvfp4_host::HostNvfp4Table,
        weight_loader::{ShardIndex, load_nvfp4_linear},
    };

    use super::*;
    use crate::decoder_engine::{
        DecoderKvAddressing,
        common::AttnGeom,
        layer_plan::{GqaPath, plan_gqa_path},
    };

    fn cuda_mem_used_bytes() -> Result<(usize, usize)> {
        let mut free = 0usize;
        let mut total = 0usize;
        // SAFETY: valid mutable pointers for CUDA driver memory query.
        unsafe { sys::cuMemGetInfo_v2(&raw mut free, &raw mut total) }
            .result()
            .context("cuMemGetInfo_v2")?;
        Ok((total.saturating_sub(free), total))
    }

    #[test]
    fn qwen3_attention_runs_on_the_gpu_without_a_drafter() -> Result<()> {
        assert_gpu_attention("qwen3")
    }

    #[test]
    fn llama_attention_runs_on_the_gpu() -> Result<()> {
        assert_gpu_attention("llama")
    }

    /// Loads a synthetic model and checks that every layer selects the GPU attention kernels.
    fn assert_gpu_attention(model_type: &str) -> Result<()> {
        if !Path::new("/dev/nvidiactl").exists() {
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        crate::decoder_engine::cpu::tests::write_synthetic_qwen3_bf16_ckpt(dir.path());
        let config = dir.path().join("config.json");
        let text = std::fs::read_to_string(&config)?;
        std::fs::write(&config, text.replace("qwen3", model_type))?;
        let backend =
            CudaDecoderBackend::load_with_options(dir.path(), DecoderLoadOptions::bf16(64, 2))?;
        assert!(!backend.driver.has_kernel(KernelId::DflashConvApply));
        let single = DecoderKvAddressing::SingleSlot {
            slot: 0,
            pos0: 0,
            global_base: 0,
            global_limit: 64,
        };
        let batched = DecoderKvAddressing::BatchedSlots {
            slots: &[0, 1],
            positions: &[0, 3],
            global_bases: &[0, 64],
            global_limits: &[64, 64],
        };
        let has_rope = backend.driver.has_kernel(KernelId::RopeKvBf16);
        let expect_gpu_qk = model_type != "llama" || has_rope;
        for layer in &backend.state.spec.layers {
            let siphon::MixerSpec::GqaAttn { ref pos_enc, .. } = layer.mixer else {
                bail!("expected GQA");
            };
            let g = AttnGeom::from_mixer(&layer.mixer);
            let want_single = if expect_gpu_qk {
                GqaPath::GpuSingle
            } else {
                GqaPath::Host { gpu_attn: true }
            };
            let want_batched = if expect_gpu_qk {
                GqaPath::GpuBatched
            } else {
                GqaPath::Host { gpu_attn: true }
            };
            for (mode, want) in [(single, want_single), (batched, want_batched)] {
                let has = |id| backend.driver.has_kernel(id);
                let got = plan_gqa_path(&backend.driver.caps(), has, g, pos_enc, mode, false);
                assert_eq!(got, want);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA GPU and SIPHON_MODEL pointing to Muse-Glimmer-1.5-30B-NVFP4"]
    fn cuda_host_embed_bit_exact_vs_gpu_kernel() -> Result<()> {
        let model_dir = PathBuf::from(
            std::env::var("SIPHON_MODEL")
                .context("set SIPHON_MODEL to Muse-Glimmer-1.5-30B-NVFP4 directory")?,
        );
        let cfg = MuseGlimmerConfig::load(&model_dir)?;
        let gpu = Gpu::new(0)?;
        let target = gpu.arch_caps().to_engine_target();
        let bundle_spec = canonical_bundle_spec_for_muse_glimmer();
        let cache = KernelJitCache::default_root();
        let artifact =
            cache.compile_canonical_cuda_bundle(&target, "laminar_embed_parity", &bundle_spec)?;
        let cubin_bytes = std::fs::read(&artifact.artifact_path)?;
        let module = load_module(gpu.context(), "laminar_embed_parity", &cubin_bytes)?;
        let embed_fn = module.load_function("laminar_embed_nvfp4_bf16")?;

        let ckpt = Checkpoint::open(&model_dir)?;
        let index = ShardIndex::from_checkpoint(ckpt);
        let pfx = cfg.weight_prefix();
        let h = cfg.hidden_size;
        let host_tbl = HostNvfp4Table::load(
            index.checkpoint(),
            &format!("{pfx}embed_tokens"),
            cfg.vocab_size,
            h,
        )?;
        let gpu_tbl = load_nvfp4_linear(
            &index,
            gpu.stream(),
            &format!("{pfx}embed_tokens"),
            cfg.vocab_size,
            h,
        )?;

        let test_toks: Vec<u32> = vec![
            0, 1, 42, 1024, 50_000, 100_000, 199_999, 200_000, 200_001, 200_008, 200_092, 201_818,
            201_818, 201_818, 202_047,
        ];
        let n = test_toks.len();
        let stream = gpu.stream();
        let d_toks = stream.clone_htod(&test_toks)?;
        let d_out = stream.alloc_zeros::<u8>(n * h * 2)?;

        for apply_norm in [false, true] {
            let mut host_out = vec![0u8; n * h * 2];
            host_tbl.dequant_rows_to_bf16_bytes(
                &test_toks,
                apply_norm,
                cfg.rms_norm_eps,
                &mut host_out,
            )?;

            let mut a = CudaKernelArgs::default();
            a.arg(d_toks.device_ptr(stream).0)
                .arg(gpu_tbl.w_u8.device_ptr(stream).0)
                .arg(gpu_tbl.sc_u8.device_ptr(stream).0)
                .arg(d_out.device_ptr(stream).0)
                .arg(gpu_tbl.gs2)
                .arg(cfg.rms_norm_eps)
                .arg(h as u32)
                .arg(n as u32)
                .arg(u32::from(apply_norm));
            // SAFETY: matches `laminar_embed_nvfp4_bf16`.
            unsafe {
                a.launch(stream, &embed_fn, lcfg((n as u32, 1, 1), (256, 1, 1)))?;
            }
            let mut gpu_out = vec![0u8; n * h * 2];
            stream.memcpy_dtoh(&d_out, &mut gpu_out)?;

            let mut mismatches = 0usize;
            let mut max_ulp = 0u32;
            for (hc, gc) in host_out
                .as_chunks::<2>()
                .0
                .iter()
                .zip(gpu_out.as_chunks::<2>().0.iter())
            {
                let hb = u16::from_le_bytes(*hc);
                let gb = u16::from_le_bytes(*gc);
                if hb != gb {
                    mismatches += 1;
                    max_ulp = max_ulp.max(u32::from(hb.abs_diff(gb)));
                }
            }
            eprintln!(
                "[embed-parity] apply_norm={apply_norm}: mismatches={mismatches}/{}, max_bf16_ulp={max_ulp}",
                n * h
            );
            if apply_norm {
                assert!(
                    max_ulp <= 1,
                    "normed embed_tokens differed by >1 BF16 ULP ({max_ulp})"
                );
            } else {
                assert_eq!(mismatches, 0, "raw embed_tokens must be 100% bit-exact");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA GPU, SIPHON_MODEL, and SIPHON_DFLASH"]
    fn cuda_dflash2_4096_swa_wrap_64_token_greedy_parity() -> Result<()> {
        let model_dir = PathBuf::from(
            std::env::var("SIPHON_MODEL")
                .context("set SIPHON_MODEL to Muse-Glimmer-1.5-30B-NVFP4 directory")?,
        );
        let dflash_dir = PathBuf::from(
            std::env::var("SIPHON_DFLASH")
                .context("set SIPHON_DFLASH to Muse-Glimmer-1.5-30B-NVFP4-assistant directory")?,
        );
        let cfg = MuseGlimmerConfig::load(&model_dir)?;
        let mut model = GenericCudaDecoderModel::load_with_options(
            &model_dir,
            DecoderLoadOptions {
                capacity: 8192,
                max_batch: 1,
                kv_mode: DecoderKvMode::Nvfp4,
                dflash_dir: Some(&dflash_dir),
                device_ordinal: 0,
                stage: None,
                lora_dir: None,
                lora_scale: 1.0,
                ..DecoderLoadOptions::default()
            },
        )?;

        let base_prompt: Vec<u32> = vec![
            200_000, 128_000, 200_006, 9125, 200_007, 1500, 220, 330, 440, 550, 660, 770, 880, 990,
            1100, 1200,
        ];
        let mut prompt_ids = Vec::with_capacity(4096);
        prompt_ids.push(cfg.bos_token_id);
        while prompt_ids.len() < 4096 {
            let idx = prompt_ids.len();
            prompt_ids.push(base_prompt[idx % base_prompt.len()] % 50_000 + 100);
        }

        let greedy = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            seed: 42,
        };

        let mut rng_a = 42u64;
        let first_logits = model.prefill(&prompt_ids)?;
        let mut next = sample_logits_host(&first_logits, &greedy, &mut rng_a);
        let mut plain_toks = Vec::with_capacity(64);
        plain_toks.push(next);
        for _ in 1..64 {
            next = model.step_greedy(next)?;
            plain_toks.push(next);
        }

        model.reset();
        let mut rng_b = 42u64;
        let first_logits_s = model.prefill(&prompt_ids)?;
        let mut anchor = sample_logits_host(&first_logits_s, &greedy, &mut rng_b);
        let mut spec_toks = Vec::with_capacity(64);
        spec_toks.push(anchor);
        let mut total_acc = 0usize;
        let mut total_prop = 0usize;
        let mut rounds = 0usize;
        let t_dec = Instant::now();
        while spec_toks.len() < 64 {
            let res = model.step_dflash2(anchor, &greedy, &mut rng_b)?;
            total_acc += res.accepted_drafts;
            total_prop += res.proposed_drafts;
            rounds += 1;
            for &t in &res.emitted {
                if spec_toks.len() < 64 {
                    spec_toks.push(t);
                }
                anchor = t;
            }
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let matches = plain_toks
            .iter()
            .zip(&spec_toks)
            .filter(|(a, b)| a == b)
            .count();
        eprintln!(
            "[swa-wrap-4096-parity] matched={matches}/64 | rounds={rounds} | accept={total_acc}/{total_prop} ({:.2} tok/round) | speed={:.1} tok/s",
            63.0 / rounds.max(1) as f64,
            63.0 / dec_s.max(1e-9),
        );
        assert_eq!(
            plain_toks, spec_toks,
            "DFlash-2 diverged from plain M=1 decode after SWA-2048 wrap (matched {matches}/64)"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA GPU (>= 24 GiB), SIPHON_MODEL, and SIPHON_DFLASH"]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end 1M VRAM + 4K vision peak proof test"
    )]
    fn cuda_1m_dflash2_vision_vram_and_4k_peak_proof() -> Result<()> {
        let model_dir = PathBuf::from(
            std::env::var("SIPHON_MODEL")
                .context("set SIPHON_MODEL to Muse-Glimmer-1.5-30B-NVFP4 directory")?,
        );
        let dflash_dir = PathBuf::from(
            std::env::var("SIPHON_DFLASH")
                .context("set SIPHON_DFLASH to Muse-Glimmer-1.5-30B-NVFP4-assistant directory")?,
        );
        let mut model = GenericCudaDecoderModel::load_with_options(
            &model_dir,
            DecoderLoadOptions {
                capacity: 1_048_576,
                max_batch: 1,
                kv_mode: DecoderKvMode::Nvfp4,
                dflash_dir: Some(&dflash_dir),
                device_ordinal: 0,
                stage: None,
                lora_dir: None,
                lora_scale: 1.0,
                ..DecoderLoadOptions::default()
            },
        )?;
        model.attach_vision(&model_dir)?;

        let budget = model.vram_budget().expect("muse_glimmer vram budget");
        let idle_mem = model
            .backend()
            .as_native()
            .expect("native cuda backend")
            .driver
            .gpu
            .memory()?;
        let (idle_used, total_vram) = cuda_mem_used_bytes()?;
        let gib = 1024.0 * 1024.0 * 1024.0;
        let mib = 1024.0 * 1024.0;
        eprintln!(
            "[vram-1m-proof] IDLE: driver_used={:.3} GiB ({:.1} MiB) / {:.2} GiB | pool_used={:.3} GiB ({:.1} MiB) | actual_alloc={:.3} GiB | idle_bound={:.3} GiB | peak_4k_bound={:.3} GiB",
            idle_used as f64 / gib,
            idle_used as f64 / mib,
            total_vram as f64 / gib,
            idle_mem.pool_used as f64 / gib,
            idle_mem.pool_used as f64 / mib,
            model.actual_allocated_vram_bytes() as f64 / gib,
            budget.idle_vram_bytes() as f64 / gib,
            budget.worst_case_peak_vram_bytes() as f64 / gib,
        );

        let grid_h = 128usize;
        let grid_w = 128usize;
        let n_patches = grid_h * grid_w;
        let patches = vec![0.25_f32; n_patches * 1176];
        let img = siphon::muse_glimmer_vision::MuseGlimmerPreparedImage {
            grid_h,
            grid_w,
            merged_tokens: 4096,
            patches,
            hash: [7u8; 32],
        };

        let vis = model
            .backend_mut()
            .as_native_mut()
            .expect("native cuda backend")
            .driver
            .vision
            .as_mut()
            .expect("vision attached");
        vis.reserve(n_patches)?;
        let (reserved_used, _) = cuda_mem_used_bytes()?;
        let out_emb = vis.encode_image_bf16(&img)?;
        let (post_encode_with_out_used, _) = cuda_mem_used_bytes()?;
        let post_encode_mem = model
            .backend()
            .as_native()
            .expect("native cuda backend")
            .driver
            .gpu
            .memory()?;
        drop(out_emb);
        model
            .backend()
            .as_native()
            .expect("native cuda backend")
            .driver
            .gpu
            .trim_mem_pool()?;
        let (after_drop_used, _) = cuda_mem_used_bytes()?;
        let after_drop_mem = model
            .backend()
            .as_native()
            .expect("native cuda backend")
            .driver
            .gpu
            .memory()?;

        let observed_peak = reserved_used.max(post_encode_with_out_used).max(idle_used);
        eprintln!(
            "[vram-1m-proof] 4K ENCODE: reserved_used={:.3} GiB ({:.1} MiB), post_encode_with_out={:.3} GiB ({:.1} MiB, pool_used={:.1} MiB), after_drop={:.3} GiB ({:.1} MiB, pool_used={:.1} MiB), peak_delta={:.1} MiB",
            reserved_used as f64 / gib,
            reserved_used as f64 / mib,
            post_encode_with_out_used as f64 / gib,
            post_encode_with_out_used as f64 / mib,
            post_encode_mem.pool_used as f64 / mib,
            after_drop_used as f64 / gib,
            after_drop_used as f64 / mib,
            after_drop_mem.pool_used as f64 / mib,
            observed_peak.saturating_sub(idle_used) as f64 / mib,
        );
        assert_eq!(
            after_drop_mem.pool_used, idle_mem.pool_used,
            "VisionScratch + output must return pool_used to exact idle level after drop"
        );
        let max_allowed_bytes: usize = 23_347 * 1024 * 1024;
        assert!(
            observed_peak < max_allowed_bytes,
            "1M + DFlash-2 + 4K vision peak ({:.3} GiB) exceeded 22.8 GiB!",
            observed_peak as f64 / gib,
        );
        Ok(())
    }
}
