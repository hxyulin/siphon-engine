//! DeepSeek-V4.1 CUDA **`TurboQuant`** KV cache integration (`SIPHON_KV_TURBOQUANT=tq3|tq2qjl|tq3qjl`).
//!
//! Keeps all long-context `compress_kv` storage (`head_dim = 512`) in [`CudaTurboQuantKvBuffer`]
//! (`200 B/tok` for `Tq3`/`Tq2Qjl`, `264 B/tok` for `Tq3Qjl` vs `288 B/tok` NVFP4 and `1024 B/tok`
//! BF16) while executing attention directly in rotated space via Laminar's zero-spill
//! `laminar_turboquant_*` CUDA kernels.

use std::sync::Arc;

use anyhow::{Result, ensure};
use cudarc::driver::{CudaStream, DevicePtr as _};

use super::engine::Dsv41CudaEngine;
use super::kernels::Dsv41CudaKernels;
use super::launch_memcpy_dtod_bytes;
use super::state::{GpuLayerKvState, GpuScratchArena};
use super::weights::GpuAttentionWeights;
use crate::turboquant::TurboQuantFormat;
use crate::turboquant_cuda::{
    CudaTurboQuantKernels, CudaTurboQuantKvBuffer, TURBOQUANT_CUDA_HEAD_DIM,
};

/// Copies a single `TurboQuant` row (`src[src_row]` -> `dst[dst_row]`) asynchronously on `stream`.
pub(super) fn copy_tq_row_dtod(
    stream: &Arc<CudaStream>,
    src: &CudaTurboQuantKvBuffer,
    src_row: usize,
    dst: &CudaTurboQuantKvBuffer,
    dst_row: usize,
) -> Result<()> {
    let fmt = src.format();
    ensure!(fmt == dst.format(), "TurboQuant row copy format mismatch");
    let code_b = fmt.code_bytes(TURBOQUANT_CUDA_HEAD_DIM);
    launch_memcpy_dtod_bytes(
        stream,
        dst.codes_ptr(stream) + (dst_row * code_b) as u64,
        src.codes_ptr(stream) + (src_row * code_b) as u64,
        code_b,
    )?;
    if fmt.has_qjl() {
        let qjl_b = fmt.qjl_bytes(TURBOQUANT_CUDA_HEAD_DIM);
        launch_memcpy_dtod_bytes(
            stream,
            dst.qjl_ptr(stream) + (dst_row * qjl_b) as u64,
            src.qjl_ptr(stream) + (src_row * qjl_b) as u64,
            qjl_b,
        )?;
    }
    launch_memcpy_dtod_bytes(
        stream,
        dst.norms_ptr(stream) + (dst_row * 8) as u64,
        src.norms_ptr(stream) + (src_row * 8) as u64,
        8,
    )?;
    Ok(())
}

impl Dsv41CudaEngine {
    /// Lazily compiles & caches Laminar's canonical `TurboQuant` CUDA kernels on this engine.
    pub(super) fn get_or_compile_turboquant_kernels(&self) -> Result<Arc<CudaTurboQuantKernels>> {
        let mut guard = self
            .turboquant_kernels
            .lock()
            .expect("turboquant_kernels lock");
        if let Some(ref k) = *guard {
            return Ok(Arc::clone(k));
        }
        let compiled = Arc::new(CudaTurboQuantKernels::compile_and_load(
            self.gpu.context(),
            &self.gpu.arch_caps(),
        )?);
        *guard = Some(Arc::clone(&compiled));
        Ok(compiled)
    }

    /// Encodes `n_new` BF16 compressed KV rows from `src_bf16_ptr` into `layer.compress_kv_tq`
    /// starting at `old_len`.
    pub(super) fn encode_compress_kv_turboquant(
        &self,
        layer: &GpuLayerKvState,
        src_bf16_ptr: u64,
        old_len: usize,
        n_new: usize,
    ) -> Result<()> {
        if n_new == 0 {
            return Ok(());
        }
        let tq_buf = layer
            .compress_kv_tq
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing compress_kv_tq buffer for TurboQuant layer"))?;
        let tq_kernels = self.get_or_compile_turboquant_kernels()?;
        tq_buf.encode_rows_at(&tq_kernels, self.gpu.stream(), src_bf16_ptr, old_len, n_new)
    }

    /// Runs zero-host-sync `TurboQuant` sparse shared-KV attention over `[win_rows | extra_new_rows
    /// | gathered_comp_rows]` for `n_q_rows` queries starting at `q_row_offset` (`q_all` -> `o_all`).
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit GPU pointers and counts for TurboQuant SWA + gathered compressed KV attention"
    )]
    pub(super) fn run_turboquant_sparse_attn_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        attn: &GpuAttentionWeights,
        fmt: TurboQuantFormat,
        win_src_bf16_ptr: u64,
        win_rows: usize,
        extra_new_bf16_ptr: u64,
        extra_new_rows: usize,
        comp_kv_tq: Option<&CudaTurboQuantKvBuffer>,
        comp_topk_i32_ptr: u64,
        total_comp_gather: usize,
        comp_len: usize,
        q_row_offset: usize,
        n_q_rows: usize,
        max_k: usize,
        scratch: &mut GpuScratchArena,
    ) -> Result<()> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        ensure!(
            hd == TURBOQUANT_CUDA_HEAD_DIM,
            "TurboQuant CUDA requires head_dim == 512 (got {hd})"
        );
        let scale = 1.0 / (hd as f32).sqrt();
        let tq_kernels = self.get_or_compile_turboquant_kernels()?;

        let comp_dst_offset = win_rows + extra_new_rows;
        let total_kv_rows = (comp_dst_offset + total_comp_gather).max(1);
        scratch.ensure_kv_cat_tq(stream, fmt, total_kv_rows)?;
        let kv_cat = scratch
            .scratch_kv_cat_tq
            .as_ref()
            .expect("allocated by ensure_kv_cat_tq");

        if win_rows > 0 {
            kv_cat.encode_rows_at(&tq_kernels, stream, win_src_bf16_ptr, 0, win_rows)?;
        }
        if extra_new_rows > 0 {
            kv_cat.encode_rows_at(
                &tq_kernels,
                stream,
                extra_new_bf16_ptr,
                win_rows,
                extra_new_rows,
            )?;
        }
        if total_comp_gather > 0 {
            let src_tq = comp_kv_tq.ok_or_else(|| {
                anyhow::anyhow!("missing compress_kv_tq source for TurboQuant gather")
            })?;
            kernels.launch_gather_rows_i32_tq(
                stream,
                src_tq.codes_ptr(stream),
                src_tq.qjl_ptr(stream),
                src_tq.norms_ptr(stream),
                comp_topk_i32_ptr,
                kv_cat.codes_ptr(stream),
                kv_cat.qjl_ptr(stream),
                kv_cat.norms_ptr(stream),
                total_comp_gather,
                fmt.code_bytes(TURBOQUANT_CUDA_HEAD_DIM),
                fmt.qjl_bytes(TURBOQUANT_CUDA_HEAD_DIM),
                comp_dst_offset,
                comp_len,
            )?;
        }

        let q_base = scratch.scratch_q.device_ptr(stream).0;
        let o_base = scratch.scratch_o.device_ptr(stream).0;
        let idx_base = scratch.scratch_topk_idxs.device_ptr(stream).0;
        let sink_ptr = attn.attn_sink.device_ptr(stream).0;
        let codes_ptr = kv_cat.codes_ptr(stream);
        let qjl_ptr = kv_cat.qjl_ptr(stream);
        let norms_ptr = kv_cat.norms_ptr(stream);

        for t in 0..n_q_rows {
            let q_ptr = q_base + ((q_row_offset + t) * nh * hd * size_of::<u16>()) as u64;
            let o_ptr = o_base + ((q_row_offset + t) * nh * hd * size_of::<u16>()) as u64;
            let row_idxs_ptr = idx_base + (t * max_k * size_of::<i32>()) as u64;
            tq_kernels.launch_sparse_attn_hd512(
                stream,
                fmt,
                q_ptr,
                codes_ptr,
                qjl_ptr,
                norms_ptr,
                row_idxs_ptr,
                sink_ptr,
                o_ptr,
                nh,
                max_k,
                scale,
            )?;
        }
        Ok(())
    }
}
