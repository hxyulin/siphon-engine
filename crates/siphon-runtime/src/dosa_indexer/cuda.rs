//! NVIDIA CUDA dispatcher and persistent scratch buffers for Laminar's canonical
//! **DoSA++ (`flash-indexer`)** sparse-indexer kernels.

use std::sync::Arc;

use anyhow::{Context as _, Result};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig,
};
use siphon_kernels::KernelJitCache;

use super::DosaIndexerConfig;
use crate::gpu::{GpuArchCaps, KernelArgs, load_module};

#[inline]
const fn lcfg(grid: (u32, u32, u32), block: (u32, u32, u32)) -> LaunchConfig {
    LaunchConfig {
        grid_dim: grid,
        block_dim: block,
        shared_mem_bytes: 0,
    }
}

/// Loaded CUDA kernels for Laminar's canonical DoSA++ sparse-indexer family.
pub struct CudaDosaIndexerKernels {
    _module: Arc<CudaModule>,
    fold_q_f32w: CudaFunction,
    fold_q_bf16w: CudaFunction,
    fold_q_f32: CudaFunction,
    screen_keys_bf16: CudaFunction,
    screen_keys_f32: CudaFunction,
    screen_keys_fp8: CudaFunction,
    screen_keys_int4: CudaFunction,
    select_candidates_i32: CudaFunction,
    rerank_bf16: CudaFunction,
    rerank_f32: CudaFunction,
    rerank_bf16w_bf16: CudaFunction,
    rerank_bf16w_fp8: CudaFunction,
    rerank_bf16w_int4: CudaFunction,
    topk_remap_i32: CudaFunction,
    topk_remap_u32: CudaFunction,
}

impl CudaDosaIndexerKernels {
    /// Emits and compiles (or hits disk cache for) Laminar's canonical DoSA++ CUDA bundle on `ctx`.
    pub fn compile_and_load(ctx: &Arc<CudaContext>, arch_caps: &GpuArchCaps) -> Result<Self> {
        let target = arch_caps.to_engine_target();
        let cache = KernelJitCache::default_root();
        let artifact = cache
            .compile_dosa_indexer_cuda_bundle(&target)
            .context("compiling canonical DoSA++ CUDA bundle")?;
        let cubin = std::fs::read(&artifact.artifact_path).with_context(|| {
            format!(
                "reading compiled DoSA++ cubin {}",
                artifact.artifact_path.display()
            )
        })?;
        let module = load_module(ctx, "laminar_dosa_indexer", &cubin)?;
        let req = |name: &str| {
            module
                .load_function(name)
                .with_context(|| format!("loading DoSA++ CUDA kernel `{name}`"))
        };
        Ok(Self {
            fold_q_f32w: req("laminar_dosa_fold_q_f32w")?,
            fold_q_bf16w: req("laminar_dosa_fold_q_bf16w")?,
            fold_q_f32: req("laminar_dosa_fold_q_f32")?,
            screen_keys_bf16: req("laminar_dosa_screen_keys_bf16")?,
            screen_keys_f32: req("laminar_dosa_screen_keys_f32")?,
            screen_keys_fp8: req("laminar_dosa_screen_keys_fp8")?,
            screen_keys_int4: req("laminar_dosa_screen_keys_int4")?,
            select_candidates_i32: req("laminar_dosa_select_candidates_i32")?,
            rerank_bf16: req("laminar_dosa_rerank_bf16")?,
            rerank_f32: req("laminar_dosa_rerank_f32")?,
            rerank_bf16w_bf16: req("laminar_dosa_rerank_bf16w_bf16")?,
            rerank_bf16w_fp8: req("laminar_dosa_rerank_bf16w_fp8")?,
            rerank_bf16w_int4: req("laminar_dosa_rerank_bf16w_int4")?,
            topk_remap_i32: req("laminar_dosa_topk_remap_i32")?,
            topk_remap_u32: req("laminar_dosa_topk_remap_u32")?,
            _module: module,
        })
    }

    /// Runs the 5-stage DoSA++ sparse indexer for **DeepSeek-V4.1** (`bf16` keys, `f32` head
    /// weights, sorted ascending `i32` output with `-1` sentinel padding).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "explicit 5-stage CUDA DoSA++ dispatcher with device pointers & geometry"
    )]
    pub fn launch_dsv41_bf16(
        &self,
        stream: &Arc<CudaStream>,
        scratch: &mut CudaDosaScratch,
        q_ptr: u64,
        k_ptr: u64,
        weights_f32_ptr: u64,
        out_topk_ptr: u64,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        kv_len: usize,
        start_pos: usize,
        ratio: usize,
        topk: usize,
        cfg: &DosaIndexerConfig,
    ) -> Result<()> {
        let ratio = ratio.max(1);
        let tile_g = cfg.tile_g.clamp(1, super::MAX_DOSA_TILE_G);
        let n_tiles = seq_len.div_ceil(tile_g);
        let m_cand = cfg.m_cand(kv_len, topk);
        let local_window = cfg.local_window(topk, m_cand);

        scratch.ensure(stream, seq_len, head_dim, kv_len, topk, cfg)?;
        let q_fold_ptr = scratch.q_fold.device_ptr(stream).0;
        let screen_ptr = scratch.screen_scores.device_ptr(stream).0;
        let cand_ptr = scratch.cand_ids.device_ptr(stream).0;
        let rerank_ptr = scratch.rerank_scores.device_ptr(stream).0;

        {
            let mut a = KernelArgs::default();
            a.u64(q_ptr)
                .u64(weights_f32_ptr)
                .u64(q_fold_ptr)
                .u32(seq_len as u32)
                .u32(n_heads as u32)
                .u32(head_dim as u32);
            // SAFETY: exact ABI match for `laminar_dosa_fold_q_f32w`.
            unsafe {
                a.launch(
                    stream,
                    &self.fold_q_f32w,
                    lcfg((seq_len as u32, 1, 1), (128, 1, 1)),
                )?;
            }
        }
        {
            let mut a = KernelArgs::default();
            a.u64(q_fold_ptr)
                .u64(k_ptr)
                .u64(screen_ptr)
                .u32(seq_len as u32)
                .u32(head_dim as u32)
                .u32(kv_len as u32)
                .u32(start_pos as u32)
                .u32(ratio as u32)
                .u32(tile_g as u32)
                .u32(local_window as u32);
            // SAFETY: exact ABI match for `laminar_dosa_screen_keys_bf16`.
            unsafe {
                a.launch(
                    stream,
                    &self.screen_keys_bf16,
                    lcfg(
                        ((kv_len as u32).div_ceil(64), n_tiles as u32, 1),
                        (128, 1, 1),
                    ),
                )?;
            }
        }
        {
            let mut a = KernelArgs::default();
            a.u64(screen_ptr)
                .u64(cand_ptr)
                .u32(n_tiles as u32)
                .u32(seq_len as u32)
                .u32(kv_len as u32)
                .u32(start_pos as u32)
                .u32(ratio as u32)
                .u32(tile_g as u32)
                .u32(m_cand as u32);
            // SAFETY: exact ABI match for `laminar_dosa_select_candidates_i32`.
            unsafe {
                a.launch(
                    stream,
                    &self.select_candidates_i32,
                    lcfg((n_tiles as u32, 1, 1), (256, 1, 1)),
                )?;
            }
        }
        {
            let mut a = KernelArgs::default();
            a.u64(q_ptr)
                .u64(k_ptr)
                .u64(weights_f32_ptr)
                .u64(cand_ptr)
                .u64(rerank_ptr)
                .u32(seq_len as u32)
                .u32(n_heads as u32)
                .u32(head_dim as u32)
                .u32(kv_len as u32)
                .u32(start_pos as u32)
                .u32(ratio as u32)
                .u32(tile_g as u32)
                .u32(m_cand as u32);
            // SAFETY: exact ABI match for `laminar_dosa_rerank_bf16`.
            unsafe {
                a.launch(
                    stream,
                    &self.rerank_bf16,
                    lcfg(
                        ((m_cand as u32).div_ceil(4), seq_len as u32, 1),
                        (128, 1, 1),
                    ),
                )?;
            }
        }
        {
            let mut a = KernelArgs::default();
            a.u64(rerank_ptr)
                .u64(cand_ptr)
                .u64(out_topk_ptr)
                .u32(seq_len as u32)
                .u32(m_cand as u32)
                .u32(topk as u32)
                .u32(tile_g as u32)
                .u32(start_pos as u32);
            // SAFETY: exact ABI match for `laminar_dosa_topk_remap_i32`.
            unsafe {
                a.launch(
                    stream,
                    &self.topk_remap_i32,
                    lcfg((seq_len as u32, 1, 1), (256, 1, 1)),
                )?;
            }
        }
        Ok(())
    }

    /// Runs the 5-stage DoSA++ sparse indexer for **Mistral 5** (`DSA`, `bf16` head weights at
    /// `kw + head_dim`, supporting `Bf16`, `Fp8`, and `Int4` indexer K caches).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "explicit 5-stage CUDA DoSA++ dispatcher with device pointers & geometry"
    )]
    pub fn launch_mistral5(
        &self,
        stream: &Arc<CudaStream>,
        scratch: &mut CudaDosaScratch,
        q_ptr: u64,
        kw_ptr: u64,
        k_format: Mistral5CudaKeyPtrs,
        out_topk_u32_ptr: u64,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        kv_len: usize,
        start_pos: usize,
        kw_stride: usize,
        topk: usize,
        weights_scale: f32,
        cfg: &DosaIndexerConfig,
    ) -> Result<()> {
        let tile_g = cfg.tile_g.clamp(1, super::MAX_DOSA_TILE_G);
        let n_tiles = seq_len.div_ceil(tile_g);
        let m_cand = cfg.m_cand(kv_len, topk);
        let local_window = cfg.local_window(topk, m_cand);

        scratch.ensure(stream, seq_len, head_dim, kv_len, topk, cfg)?;
        let q_fold_ptr = scratch.q_fold.device_ptr(stream).0;
        let screen_ptr = scratch.screen_scores.device_ptr(stream).0;
        let cand_ptr = scratch.cand_ids.device_ptr(stream).0;
        let rerank_ptr = scratch.rerank_scores.device_ptr(stream).0;

        {
            let mut a = KernelArgs::default();
            a.u64(q_ptr)
                .u64(kw_ptr)
                .u64(q_fold_ptr)
                .u32(seq_len as u32)
                .u32(n_heads as u32)
                .u32(head_dim as u32)
                .u32(kw_stride as u32)
                .u32(head_dim as u32)
                .f32(weights_scale);
            // SAFETY: exact ABI match for `laminar_dosa_fold_q_bf16w`.
            unsafe {
                a.launch(
                    stream,
                    &self.fold_q_bf16w,
                    lcfg((seq_len as u32, 1, 1), (128, 1, 1)),
                )?;
            }
        }
        match k_format {
            Mistral5CudaKeyPtrs::Bf16 { k_ptr } => {
                let mut a = KernelArgs::default();
                a.u64(q_fold_ptr)
                    .u64(k_ptr)
                    .u64(screen_ptr)
                    .u32(seq_len as u32)
                    .u32(head_dim as u32)
                    .u32(kv_len as u32)
                    .u32(start_pos as u32)
                    .u32(1)
                    .u32(tile_g as u32)
                    .u32(local_window as u32);
                // SAFETY: exact ABI match for `laminar_dosa_screen_keys_bf16`.
                unsafe {
                    a.launch(
                        stream,
                        &self.screen_keys_bf16,
                        lcfg(
                            ((kv_len as u32).div_ceil(64), n_tiles as u32, 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            }
            Mistral5CudaKeyPtrs::Fp8 { k_q_ptr, k_s_ptr }
            | Mistral5CudaKeyPtrs::Int4 { k_q_ptr, k_s_ptr } => {
                let func = match k_format {
                    Mistral5CudaKeyPtrs::Fp8 { .. } => &self.screen_keys_fp8,
                    Mistral5CudaKeyPtrs::Int4 { .. } => &self.screen_keys_int4,
                    Mistral5CudaKeyPtrs::Bf16 { .. } => unreachable!(),
                };
                let mut a = KernelArgs::default();
                a.u64(q_fold_ptr)
                    .u64(k_q_ptr)
                    .u64(k_s_ptr)
                    .u64(screen_ptr)
                    .u32(seq_len as u32)
                    .u32(head_dim as u32)
                    .u32(kv_len as u32)
                    .u32(start_pos as u32)
                    .u32(1)
                    .u32(tile_g as u32)
                    .u32(local_window as u32);
                // SAFETY: exact ABI match for `laminar_dosa_screen_keys_{fp8,int4}`.
                unsafe {
                    a.launch(
                        stream,
                        func,
                        lcfg(
                            ((kv_len as u32).div_ceil(64), n_tiles as u32, 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            }
        }
        {
            let mut a = KernelArgs::default();
            a.u64(screen_ptr)
                .u64(cand_ptr)
                .u32(n_tiles as u32)
                .u32(seq_len as u32)
                .u32(kv_len as u32)
                .u32(start_pos as u32)
                .u32(1)
                .u32(tile_g as u32)
                .u32(m_cand as u32);
            // SAFETY: exact ABI match for `laminar_dosa_select_candidates_i32`.
            unsafe {
                a.launch(
                    stream,
                    &self.select_candidates_i32,
                    lcfg((n_tiles as u32, 1, 1), (256, 1, 1)),
                )?;
            }
        }
        match k_format {
            Mistral5CudaKeyPtrs::Bf16 { k_ptr } => {
                let mut a = KernelArgs::default();
                a.u64(q_ptr)
                    .u64(kw_ptr)
                    .u64(k_ptr)
                    .u64(cand_ptr)
                    .u64(rerank_ptr)
                    .u32(seq_len as u32)
                    .u32(n_heads as u32)
                    .u32(head_dim as u32)
                    .u32(kv_len as u32)
                    .u32(start_pos as u32)
                    .u32(kw_stride as u32)
                    .u32(head_dim as u32)
                    .u32(tile_g as u32)
                    .u32(m_cand as u32)
                    .f32(weights_scale);
                // SAFETY: exact ABI match for `laminar_dosa_rerank_bf16w_bf16`.
                unsafe {
                    a.launch(
                        stream,
                        &self.rerank_bf16w_bf16,
                        lcfg(
                            ((m_cand as u32).div_ceil(4), seq_len as u32, 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            }
            Mistral5CudaKeyPtrs::Fp8 { k_q_ptr, k_s_ptr }
            | Mistral5CudaKeyPtrs::Int4 { k_q_ptr, k_s_ptr } => {
                let func = match k_format {
                    Mistral5CudaKeyPtrs::Fp8 { .. } => &self.rerank_bf16w_fp8,
                    Mistral5CudaKeyPtrs::Int4 { .. } => &self.rerank_bf16w_int4,
                    Mistral5CudaKeyPtrs::Bf16 { .. } => unreachable!(),
                };
                let mut a = KernelArgs::default();
                a.u64(q_ptr)
                    .u64(kw_ptr)
                    .u64(k_q_ptr)
                    .u64(k_s_ptr)
                    .u64(cand_ptr)
                    .u64(rerank_ptr)
                    .u32(seq_len as u32)
                    .u32(n_heads as u32)
                    .u32(head_dim as u32)
                    .u32(kv_len as u32)
                    .u32(start_pos as u32)
                    .u32(kw_stride as u32)
                    .u32(head_dim as u32)
                    .u32(tile_g as u32)
                    .u32(m_cand as u32)
                    .f32(weights_scale);
                // SAFETY: exact ABI match for `laminar_dosa_rerank_bf16w_{fp8,int4}`.
                unsafe {
                    a.launch(
                        stream,
                        func,
                        lcfg(
                            ((m_cand as u32).div_ceil(4), seq_len as u32, 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            }
        }
        {
            let mut a = KernelArgs::default();
            a.u64(rerank_ptr)
                .u64(cand_ptr)
                .u64(out_topk_u32_ptr)
                .u32(seq_len as u32)
                .u32(m_cand as u32)
                .u32(topk as u32)
                .u32(tile_g as u32)
                .u32(start_pos as u32);
            // SAFETY: exact ABI match for `laminar_dosa_topk_remap_u32`.
            unsafe {
                a.launch(
                    stream,
                    &self.topk_remap_u32,
                    lcfg((seq_len as u32, 1, 1), (256, 1, 1)),
                )?;
            }
        }
        Ok(())
    }

    /// Runs the 5-stage DoSA++ sparse indexer for **Hy4.1** compressed FP32 group keys (`f32`
    /// roped queries, `f32` compressed group keys `idx_grp_k`, `f32` head weights), selecting up
    /// to `prior_group_budget` strict prior groups (`g < pos / kpool`) per query into
    /// `out_group_ids_ptr [seq_len, prior_group_budget]` padded with `-1`.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "explicit 5-stage CUDA DoSA++ dispatcher for Hy4.1 FP32 compressed groups"
    )]
    pub fn launch_compressed_f32(
        &self,
        stream: &Arc<CudaStream>,
        scratch: &mut CudaDosaScratch,
        q_f32_ptr: u64,
        k_grp_f32_ptr: u64,
        weights_f32_ptr: u64,
        out_group_ids_ptr: u64,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        n_groups: usize,
        start_pos: usize,
        kpool: usize,
        prior_group_budget: usize,
        weights_scale: f32,
        cfg: &DosaIndexerConfig,
    ) -> Result<()> {
        let ratio = kpool.max(1);
        let tile_g = cfg.tile_g.clamp(1, super::MAX_DOSA_TILE_G);
        let n_tiles = seq_len.div_ceil(tile_g);
        let m_cand = cfg.m_cand(n_groups, prior_group_budget);
        let local_window = cfg.local_window(prior_group_budget, m_cand);

        scratch.ensure(stream, seq_len, head_dim, n_groups, prior_group_budget, cfg)?;
        let q_fold_ptr = scratch.q_fold.device_ptr(stream).0;
        let screen_ptr = scratch.screen_scores.device_ptr(stream).0;
        let cand_ptr = scratch.cand_ids.device_ptr(stream).0;
        let rerank_ptr = scratch.rerank_scores.device_ptr(stream).0;

        {
            let mut a = KernelArgs::default();
            a.u64(q_f32_ptr)
                .u64(weights_f32_ptr)
                .u64(q_fold_ptr)
                .u32(seq_len as u32)
                .u32(n_heads as u32)
                .u32(head_dim as u32);
            // SAFETY: exact ABI match for `laminar_dosa_fold_q_f32`.
            unsafe {
                a.launch(
                    stream,
                    &self.fold_q_f32,
                    lcfg((seq_len as u32, 1, 1), (128, 1, 1)),
                )?;
            }
        }
        {
            let mut a = KernelArgs::default();
            a.u64(q_fold_ptr)
                .u64(k_grp_f32_ptr)
                .u64(screen_ptr)
                .u32(seq_len as u32)
                .u32(head_dim as u32)
                .u32(n_groups as u32)
                .u32(start_pos as u32)
                .u32(ratio as u32)
                .u32(tile_g as u32)
                .u32(local_window as u32)
                .u32(1);
            // SAFETY: exact ABI match for `laminar_dosa_screen_keys_f32`.
            unsafe {
                a.launch(
                    stream,
                    &self.screen_keys_f32,
                    lcfg(
                        ((n_groups as u32).div_ceil(64), n_tiles as u32, 1),
                        (128, 1, 1),
                    ),
                )?;
            }
        }
        {
            let mut a = KernelArgs::default();
            a.u64(screen_ptr)
                .u64(cand_ptr)
                .u32(n_tiles as u32)
                .u32(seq_len as u32)
                .u32(n_groups as u32)
                .u32(start_pos as u32)
                .u32(ratio as u32)
                .u32(tile_g as u32)
                .u32(m_cand as u32);
            // SAFETY: exact ABI match for `laminar_dosa_select_candidates_i32`.
            unsafe {
                a.launch(
                    stream,
                    &self.select_candidates_i32,
                    lcfg((n_tiles as u32, 1, 1), (256, 1, 1)),
                )?;
            }
        }
        {
            let mut a = KernelArgs::default();
            a.u64(q_f32_ptr)
                .u64(k_grp_f32_ptr)
                .u64(weights_f32_ptr)
                .u64(cand_ptr)
                .u64(rerank_ptr)
                .u32(seq_len as u32)
                .u32(n_heads as u32)
                .u32(head_dim as u32)
                .u32(n_groups as u32)
                .u32(start_pos as u32)
                .u32(ratio as u32)
                .u32(tile_g as u32)
                .u32(m_cand as u32)
                .u32(1)
                .f32(weights_scale);
            // SAFETY: exact ABI match for `laminar_dosa_rerank_f32`.
            unsafe {
                a.launch(
                    stream,
                    &self.rerank_f32,
                    lcfg(
                        ((m_cand as u32).div_ceil(4), seq_len as u32, 1),
                        (128, 1, 1),
                    ),
                )?;
            }
        }
        {
            let mut a = KernelArgs::default();
            a.u64(rerank_ptr)
                .u64(cand_ptr)
                .u64(out_group_ids_ptr)
                .u32(seq_len as u32)
                .u32(m_cand as u32)
                .u32(prior_group_budget as u32)
                .u32(tile_g as u32)
                .u32(start_pos as u32);
            // SAFETY: exact ABI match for `laminar_dosa_topk_remap_i32`.
            unsafe {
                a.launch(
                    stream,
                    &self.topk_remap_i32,
                    lcfg((seq_len as u32, 1, 1), (256, 1, 1)),
                )?;
            }
        }
        Ok(())
    }
}

/// Device pointers for Mistral 5's indexer K cache formats (`Bf16`, `Fp8`, `Int4`).
#[derive(Clone, Copy)]
pub enum Mistral5CudaKeyPtrs {
    /// Unquantized BF16 `[capacity, 128]` K cache.
    Bf16 { k_ptr: u64 },
    /// Per-row FP8 E4M3 `[capacity, 128]` + `f32[capacity]` scale (device or host-mapped).
    Fp8 { k_q_ptr: u64, k_s_ptr: u64 },
    /// Block-32 INT4 `[capacity, 64]` + `f16[capacity, 4]` scale.
    Int4 { k_q_ptr: u64, k_s_ptr: u64 },
}

/// Lazily grown CUDA scratch arena for DoSA++ sparse-indexer intermediate buffers.
pub struct CudaDosaScratch {
    pub(crate) q_fold: CudaSlice<u16>,
    pub(crate) screen_scores: CudaSlice<f32>,
    pub(crate) cand_ids: CudaSlice<i32>,
    pub(crate) rerank_scores: CudaSlice<f32>,
}

impl CudaDosaScratch {
    /// Allocates minimal placeholder buffers (1 element each) so `SIPHON_INDEXER_DOSA=0` uses ~0 VRAM.
    pub fn empty(stream: &Arc<CudaStream>) -> Result<Self> {
        Ok(Self {
            q_fold: stream.alloc_zeros::<u16>(1)?,
            screen_scores: stream.alloc_zeros::<f32>(1)?,
            cand_ids: stream.alloc_zeros::<i32>(1)?,
            rerank_scores: stream.alloc_zeros::<f32>(1)?,
        })
    }

    /// Ensures all intermediate DoSA++ scratch buffers fit `(seq_len, head_dim, kv_len, topk)`.
    pub fn ensure(
        &mut self,
        stream: &Arc<CudaStream>,
        seq_len: usize,
        head_dim: usize,
        kv_len: usize,
        topk: usize,
        cfg: &DosaIndexerConfig,
    ) -> Result<()> {
        let tile_g = cfg.tile_g.clamp(1, super::MAX_DOSA_TILE_G);
        let n_tiles = seq_len.div_ceil(tile_g).max(1);
        let m_cand = cfg.m_cand(kv_len, topk).max(1);

        let need_q_fold = (seq_len * 2 * head_dim).max(1);
        let need_screen = (n_tiles * kv_len).max(1);
        let need_cands = (n_tiles * m_cand).max(1);
        let need_rerank = (seq_len * m_cand).max(1);

        if need_q_fold > self.q_fold.len() {
            self.q_fold = stream.alloc_zeros::<u16>(need_q_fold.next_power_of_two())?;
        }
        if need_screen > self.screen_scores.len() {
            self.screen_scores = stream.alloc_zeros::<f32>(need_screen.next_power_of_two())?;
        }
        if need_cands > self.cand_ids.len() {
            self.cand_ids = stream.alloc_zeros::<i32>(need_cands.next_power_of_two())?;
        }
        if need_rerank > self.rerank_scores.len() {
            self.rerank_scores = stream.alloc_zeros::<f32>(need_rerank.next_power_of_two())?;
        }
        Ok(())
    }
}
