//! Apple Silicon Metal dispatcher and persistent scratch buffers for Laminar's canonical
//! **DoSA++ (`flash-indexer`)** sparse-indexer kernels.

use anyhow::{Context as _, Result};

use super::DosaIndexerConfig;
use crate::metal::device::{
    MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
};

#[repr(C)]
#[derive(Clone, Copy)]
struct DosaFoldF32WParams {
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DosaFoldBf16WParams {
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    kw_stride: u32,
    w_offset: u32,
    weights_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DosaScreenParams {
    n_tokens: u32,
    head_dim: u32,
    kv_len: u32,
    start_pos: u32,
    ratio: u32,
    tile_g: u32,
    local_window: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DosaScreenF32Params {
    n_tokens: u32,
    head_dim: u32,
    kv_len: u32,
    start_pos: u32,
    ratio: u32,
    tile_g: u32,
    local_window: u32,
    strict_prior: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DosaSelectCandParams {
    n_tiles: u32,
    n_tokens: u32,
    kv_len: u32,
    start_pos: u32,
    ratio: u32,
    tile_g: u32,
    m_cand: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DosaRerankF32WParams {
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    kv_len: u32,
    start_pos: u32,
    ratio: u32,
    tile_g: u32,
    m_cand: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DosaRerankF32Params {
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    kv_len: u32,
    start_pos: u32,
    ratio: u32,
    tile_g: u32,
    m_cand: u32,
    strict_prior: u32,
    weights_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DosaRerankBf16WParams {
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    kv_len: u32,
    start_pos: u32,
    kw_stride: u32,
    w_offset: u32,
    tile_g: u32,
    m_cand: u32,
    weights_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DosaTopkRemapParams {
    n_tokens: u32,
    m_cand: u32,
    topk: u32,
    tile_g: u32,
    start_pos: u32,
}

/// Compiled Apple Silicon Metal pipelines for Laminar's canonical DoSA++ sparse-indexer kernels.
pub struct MetalDosaIndexerKernels {
    _library: MetalLibrary,
    fold_q_f32w: MetalPipeline,
    fold_q_bf16w: MetalPipeline,
    fold_q_f32: MetalPipeline,
    screen_keys_bf16: MetalPipeline,
    screen_keys_f32: MetalPipeline,
    screen_keys_i8: MetalPipeline,
    select_candidates_i32: MetalPipeline,
    rerank_bf16: MetalPipeline,
    rerank_f32: MetalPipeline,
    rerank_i8: MetalPipeline,
    rerank_bf16w_bf16: MetalPipeline,
    topk_remap_i32: MetalPipeline,
    topk_remap_u32: MetalPipeline,
}

impl MetalDosaIndexerKernels {
    /// Emits and compiles Laminar's canonical DoSA++ MSL 3.1 shader bundle on `dev`.
    pub fn compile(dev: &MetalDevice) -> Result<Self> {
        let src = siphon_kernels::emit_dosa_indexer_metal_source()
            .context("emitting Laminar canonical DoSA++ Metal shader source")?;
        let lib = dev
            .compile_source(&src)
            .context("compiling Laminar canonical DoSA++ Metal shaders")?;
        let req = |name: &str| {
            dev.create_pipeline(&lib, name)
                .with_context(|| format!("creating Metal pipeline `{name}`"))
        };
        Ok(Self {
            fold_q_f32w: req("laminar_dosa_fold_q_f32w")?,
            fold_q_bf16w: req("laminar_dosa_fold_q_bf16w")?,
            fold_q_f32: req("laminar_dosa_fold_q_f32")?,
            screen_keys_bf16: req("laminar_dosa_screen_keys_bf16")?,
            screen_keys_f32: req("laminar_dosa_screen_keys_f32")?,
            screen_keys_i8: req("laminar_dosa_screen_keys_i8")?,
            select_candidates_i32: req("laminar_dosa_select_candidates_i32")?,
            rerank_bf16: req("laminar_dosa_rerank_bf16")?,
            rerank_f32: req("laminar_dosa_rerank_f32")?,
            rerank_i8: req("laminar_dosa_rerank_i8")?,
            rerank_bf16w_bf16: req("laminar_dosa_rerank_bf16w_bf16")?,
            topk_remap_i32: req("laminar_dosa_topk_remap_i32")?,
            topk_remap_u32: req("laminar_dosa_topk_remap_u32")?,
            _library: lib,
        })
    }

    /// Runs the full 5-stage DoSA++ sparse indexer for **DeepSeek-V4.1** (`bf16` keys, `f32`
    /// head weights) and writes sorted ascending `i32` indices (with `-1` padding) into `out_topk`.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit Metal buffer bindings & geometry"
    )]
    pub fn dispatch_dsv41_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        scratch: &MetalDosaScratch,
        q: (&MetalBuffer, u64),
        k: (&MetalBuffer, u64),
        weights_f32: (&MetalBuffer, u64),
        out_topk: (&MetalBuffer, u64),
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        kv_len: usize,
        start_pos: usize,
        ratio: usize,
        topk: usize,
        cfg: &DosaIndexerConfig,
    ) {
        let ratio = ratio.max(1);
        let tile_g = cfg.tile_g.clamp(1, super::MAX_DOSA_TILE_G);
        let n_tiles = seq_len.div_ceil(tile_g);
        let m_cand = cfg.m_cand(kv_len, topk);
        let local_window = cfg.local_window(topk, m_cand);

        let fold_p = DosaFoldF32WParams {
            n_tokens: seq_len as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
        };
        cmd.dispatch(
            &self.fold_q_f32w,
            (seq_len as u32, 1, 1),
            (128, 1, 1),
            &[q, weights_f32, (&scratch.q_fold, 0)],
            Some(&fold_p),
        );
        cmd.memory_barrier();

        let screen_p = DosaScreenParams {
            n_tokens: seq_len as u32,
            head_dim: head_dim as u32,
            kv_len: kv_len as u32,
            start_pos: start_pos as u32,
            ratio: ratio as u32,
            tile_g: tile_g as u32,
            local_window: local_window as u32,
        };
        cmd.dispatch(
            &self.screen_keys_bf16,
            ((kv_len as u32).div_ceil(64), n_tiles as u32, 1),
            (128, 1, 1),
            &[(&scratch.q_fold, 0), k, (&scratch.screen_scores, 0)],
            Some(&screen_p),
        );
        cmd.memory_barrier();

        let sel_p = DosaSelectCandParams {
            n_tiles: n_tiles as u32,
            n_tokens: seq_len as u32,
            kv_len: kv_len as u32,
            start_pos: start_pos as u32,
            ratio: ratio as u32,
            tile_g: tile_g as u32,
            m_cand: m_cand as u32,
        };
        cmd.dispatch(
            &self.select_candidates_i32,
            (n_tiles as u32, 1, 1),
            (256, 1, 1),
            &[(&scratch.screen_scores, 0), (&scratch.cand_ids, 0)],
            Some(&sel_p),
        );
        cmd.memory_barrier();

        let rr_p = DosaRerankF32WParams {
            n_tokens: seq_len as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            kv_len: kv_len as u32,
            start_pos: start_pos as u32,
            ratio: ratio as u32,
            tile_g: tile_g as u32,
            m_cand: m_cand as u32,
        };
        cmd.dispatch(
            &self.rerank_bf16,
            ((m_cand as u32).div_ceil(4), seq_len as u32, 1),
            (128, 1, 1),
            &[
                q,
                k,
                weights_f32,
                (&scratch.cand_ids, 0),
                (&scratch.rerank_scores, 0),
            ],
            Some(&rr_p),
        );
        cmd.memory_barrier();

        let tk_p = DosaTopkRemapParams {
            n_tokens: seq_len as u32,
            m_cand: m_cand as u32,
            topk: topk as u32,
            tile_g: tile_g as u32,
            start_pos: start_pos as u32,
        };
        cmd.dispatch(
            &self.topk_remap_i32,
            (seq_len as u32, 1, 1),
            (256, 1, 1),
            &[
                (&scratch.rerank_scores, 0),
                (&scratch.cand_ids, 0),
                out_topk,
            ],
            Some(&tk_p),
        );
    }

    /// Runs the full 5-stage DoSA++ sparse indexer for **DeepSeek-V4.1** symmetric `i8` + `f16`
    /// scale indexer keys (`head_dim == 128`).
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit Metal buffer bindings & geometry"
    )]
    pub fn dispatch_dsv41_i8(
        &self,
        cmd: &mut MetalCmdEncoder,
        scratch: &MetalDosaScratch,
        q: (&MetalBuffer, u64),
        k_i8: (&MetalBuffer, u64),
        k_s: (&MetalBuffer, u64),
        weights_f32: (&MetalBuffer, u64),
        out_topk: (&MetalBuffer, u64),
        seq_len: usize,
        n_heads: usize,
        kv_len: usize,
        start_pos: usize,
        ratio: usize,
        topk: usize,
        cfg: &DosaIndexerConfig,
    ) {
        let ratio = ratio.max(1);
        let head_dim = 128usize;
        let tile_g = cfg.tile_g.clamp(1, super::MAX_DOSA_TILE_G);
        let n_tiles = seq_len.div_ceil(tile_g);
        let m_cand = cfg.m_cand(kv_len, topk);
        let local_window = cfg.local_window(topk, m_cand);

        let fold_p = DosaFoldF32WParams {
            n_tokens: seq_len as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
        };
        cmd.dispatch(
            &self.fold_q_f32w,
            (seq_len as u32, 1, 1),
            (128, 1, 1),
            &[q, weights_f32, (&scratch.q_fold, 0)],
            Some(&fold_p),
        );
        cmd.memory_barrier();

        let screen_p = DosaScreenParams {
            n_tokens: seq_len as u32,
            head_dim: head_dim as u32,
            kv_len: kv_len as u32,
            start_pos: start_pos as u32,
            ratio: ratio as u32,
            tile_g: tile_g as u32,
            local_window: local_window as u32,
        };
        cmd.dispatch(
            &self.screen_keys_i8,
            ((kv_len as u32).div_ceil(64), n_tiles as u32, 1),
            (128, 1, 1),
            &[(&scratch.q_fold, 0), k_i8, k_s, (&scratch.screen_scores, 0)],
            Some(&screen_p),
        );
        cmd.memory_barrier();

        let sel_p = DosaSelectCandParams {
            n_tiles: n_tiles as u32,
            n_tokens: seq_len as u32,
            kv_len: kv_len as u32,
            start_pos: start_pos as u32,
            ratio: ratio as u32,
            tile_g: tile_g as u32,
            m_cand: m_cand as u32,
        };
        cmd.dispatch(
            &self.select_candidates_i32,
            (n_tiles as u32, 1, 1),
            (256, 1, 1),
            &[(&scratch.screen_scores, 0), (&scratch.cand_ids, 0)],
            Some(&sel_p),
        );
        cmd.memory_barrier();

        let rr_p = DosaRerankF32WParams {
            n_tokens: seq_len as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            kv_len: kv_len as u32,
            start_pos: start_pos as u32,
            ratio: ratio as u32,
            tile_g: tile_g as u32,
            m_cand: m_cand as u32,
        };
        cmd.dispatch(
            &self.rerank_i8,
            ((m_cand as u32).div_ceil(4), seq_len as u32, 1),
            (128, 1, 1),
            &[
                q,
                k_i8,
                k_s,
                weights_f32,
                (&scratch.cand_ids, 0),
                (&scratch.rerank_scores, 0),
            ],
            Some(&rr_p),
        );
        cmd.memory_barrier();

        let tk_p = DosaTopkRemapParams {
            n_tokens: seq_len as u32,
            m_cand: m_cand as u32,
            topk: topk as u32,
            tile_g: tile_g as u32,
            start_pos: start_pos as u32,
        };
        cmd.dispatch(
            &self.topk_remap_i32,
            (seq_len as u32, 1, 1),
            (256, 1, 1),
            &[
                (&scratch.rerank_scores, 0),
                (&scratch.cand_ids, 0),
                out_topk,
            ],
            Some(&tk_p),
        );
    }

    /// Runs the full 5-stage DoSA++ sparse indexer for **Mistral 5** (`DSA`, `bf16` keys, `bf16`
    /// head weights at `kw + idx_dim`, self-key pinned to `+FLT_MAX`, `u32` Top-K output).
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit Metal buffer bindings & geometry"
    )]
    pub fn dispatch_mistral5_bf16(
        &self,
        cmd: &mut MetalCmdEncoder,
        scratch: &MetalDosaScratch,
        q: (&MetalBuffer, u64),
        kw: (&MetalBuffer, u64),
        k: (&MetalBuffer, u64),
        out_topk_u32: (&MetalBuffer, u64),
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        kv_len: usize,
        start_pos: usize,
        kw_stride: usize,
        topk: usize,
        weights_scale: f32,
        cfg: &DosaIndexerConfig,
    ) {
        let tile_g = cfg.tile_g.clamp(1, super::MAX_DOSA_TILE_G);
        let n_tiles = seq_len.div_ceil(tile_g);
        let m_cand = cfg.m_cand(kv_len, topk);
        let local_window = cfg.local_window(topk, m_cand);

        let fold_p = DosaFoldBf16WParams {
            n_tokens: seq_len as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            kw_stride: kw_stride as u32,
            w_offset: head_dim as u32,
            weights_scale,
        };
        cmd.dispatch(
            &self.fold_q_bf16w,
            (seq_len as u32, 1, 1),
            (128, 1, 1),
            &[q, kw, (&scratch.q_fold, 0)],
            Some(&fold_p),
        );
        cmd.memory_barrier();

        let screen_p = DosaScreenParams {
            n_tokens: seq_len as u32,
            head_dim: head_dim as u32,
            kv_len: kv_len as u32,
            start_pos: start_pos as u32,
            ratio: 1,
            tile_g: tile_g as u32,
            local_window: local_window as u32,
        };
        cmd.dispatch(
            &self.screen_keys_bf16,
            ((kv_len as u32).div_ceil(64), n_tiles as u32, 1),
            (128, 1, 1),
            &[(&scratch.q_fold, 0), k, (&scratch.screen_scores, 0)],
            Some(&screen_p),
        );
        cmd.memory_barrier();

        let sel_p = DosaSelectCandParams {
            n_tiles: n_tiles as u32,
            n_tokens: seq_len as u32,
            kv_len: kv_len as u32,
            start_pos: start_pos as u32,
            ratio: 1,
            tile_g: tile_g as u32,
            m_cand: m_cand as u32,
        };
        cmd.dispatch(
            &self.select_candidates_i32,
            (n_tiles as u32, 1, 1),
            (256, 1, 1),
            &[(&scratch.screen_scores, 0), (&scratch.cand_ids, 0)],
            Some(&sel_p),
        );
        cmd.memory_barrier();

        let rr_p = DosaRerankBf16WParams {
            n_tokens: seq_len as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            kv_len: kv_len as u32,
            start_pos: start_pos as u32,
            kw_stride: kw_stride as u32,
            w_offset: head_dim as u32,
            tile_g: tile_g as u32,
            m_cand: m_cand as u32,
            weights_scale,
        };
        cmd.dispatch(
            &self.rerank_bf16w_bf16,
            ((m_cand as u32).div_ceil(4), seq_len as u32, 1),
            (128, 1, 1),
            &[
                q,
                kw,
                k,
                (&scratch.cand_ids, 0),
                (&scratch.rerank_scores, 0),
            ],
            Some(&rr_p),
        );
        cmd.memory_barrier();

        let tk_p = DosaTopkRemapParams {
            n_tokens: seq_len as u32,
            m_cand: m_cand as u32,
            topk: topk as u32,
            tile_g: tile_g as u32,
            start_pos: start_pos as u32,
        };
        cmd.dispatch(
            &self.topk_remap_u32,
            (seq_len as u32, 1, 1),
            (256, 1, 1),
            &[
                (&scratch.rerank_scores, 0),
                (&scratch.cand_ids, 0),
                out_topk_u32,
            ],
            Some(&tk_p),
        );
    }

    /// Runs the 5-stage DoSA++ sparse indexer for **Hy4.1** compressed FP32 group keys (`f32`
    /// roped queries, `f32` compressed group keys `idx_grp_k`, `f32` head weights), selecting up
    /// to `prior_group_budget` strict prior groups (`g < pos / kpool`) per query into
    /// `out_group_ids [seq_len, prior_group_budget]` padded with `-1`.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit Metal buffer bindings & geometry for Hy4.1 compressed DoSA++"
    )]
    pub fn dispatch_compressed_f32(
        &self,
        cmd: &mut MetalCmdEncoder,
        scratch: &MetalDosaScratch,
        q_f32: (&MetalBuffer, u64),
        k_grp_f32: (&MetalBuffer, u64),
        weights_f32: (&MetalBuffer, u64),
        out_group_ids: (&MetalBuffer, u64),
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        n_groups: usize,
        start_pos: usize,
        kpool: usize,
        prior_group_budget: usize,
        weights_scale: f32,
        cfg: &DosaIndexerConfig,
    ) {
        let ratio = kpool.max(1);
        let tile_g = cfg.tile_g.clamp(1, super::MAX_DOSA_TILE_G);
        let n_tiles = seq_len.div_ceil(tile_g);
        let m_cand = cfg.m_cand(n_groups, prior_group_budget);
        let local_window = cfg.local_window(prior_group_budget, m_cand);

        let fold_p = DosaFoldF32WParams {
            n_tokens: seq_len as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
        };
        cmd.dispatch(
            &self.fold_q_f32,
            (seq_len as u32, 1, 1),
            (128, 1, 1),
            &[q_f32, weights_f32, (&scratch.q_fold, 0)],
            Some(&fold_p),
        );
        cmd.memory_barrier();

        let screen_p = DosaScreenF32Params {
            n_tokens: seq_len as u32,
            head_dim: head_dim as u32,
            kv_len: n_groups as u32,
            start_pos: start_pos as u32,
            ratio: ratio as u32,
            tile_g: tile_g as u32,
            local_window: local_window as u32,
            strict_prior: 1,
        };
        cmd.dispatch(
            &self.screen_keys_f32,
            ((n_groups as u32).div_ceil(64), n_tiles as u32, 1),
            (128, 1, 1),
            &[(&scratch.q_fold, 0), k_grp_f32, (&scratch.screen_scores, 0)],
            Some(&screen_p),
        );
        cmd.memory_barrier();

        let sel_p = DosaSelectCandParams {
            n_tiles: n_tiles as u32,
            n_tokens: seq_len as u32,
            kv_len: n_groups as u32,
            start_pos: start_pos as u32,
            ratio: ratio as u32,
            tile_g: tile_g as u32,
            m_cand: m_cand as u32,
        };
        cmd.dispatch(
            &self.select_candidates_i32,
            (n_tiles as u32, 1, 1),
            (256, 1, 1),
            &[(&scratch.screen_scores, 0), (&scratch.cand_ids, 0)],
            Some(&sel_p),
        );
        cmd.memory_barrier();

        let rr_p = DosaRerankF32Params {
            n_tokens: seq_len as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            kv_len: n_groups as u32,
            start_pos: start_pos as u32,
            ratio: ratio as u32,
            tile_g: tile_g as u32,
            m_cand: m_cand as u32,
            strict_prior: 1,
            weights_scale,
        };
        cmd.dispatch(
            &self.rerank_f32,
            ((m_cand as u32).div_ceil(4), seq_len as u32, 1),
            (128, 1, 1),
            &[
                q_f32,
                k_grp_f32,
                weights_f32,
                (&scratch.cand_ids, 0),
                (&scratch.rerank_scores, 0),
            ],
            Some(&rr_p),
        );
        cmd.memory_barrier();

        let tk_p = DosaTopkRemapParams {
            n_tokens: seq_len as u32,
            m_cand: m_cand as u32,
            topk: prior_group_budget as u32,
            tile_g: tile_g as u32,
            start_pos: start_pos as u32,
        };
        cmd.dispatch(
            &self.topk_remap_i32,
            (seq_len as u32, 1, 1),
            (256, 1, 1),
            &[
                (&scratch.rerank_scores, 0),
                (&scratch.cand_ids, 0),
                out_group_ids,
            ],
            Some(&tk_p),
        );
    }
}

/// Lazily grown Metal scratch arena for DoSA++ sparse-indexer intermediate buffers.
pub struct MetalDosaScratch {
    pub(crate) q_fold: MetalBuffer,
    pub(crate) screen_scores: MetalBuffer,
    pub(crate) cand_ids: MetalBuffer,
    pub(crate) rerank_scores: MetalBuffer,
}

impl MetalDosaScratch {
    /// Allocates minimal placeholder buffers (16 B each) so `SIPHON_INDEXER_DOSA=0` uses ~0 RAM.
    pub fn empty(dev: &MetalDevice) -> Result<Self> {
        Ok(Self {
            q_fold: dev.alloc_buffer(16)?,
            screen_scores: dev.alloc_buffer(16)?,
            cand_ids: dev.alloc_buffer(16)?,
            rerank_scores: dev.alloc_buffer(16)?,
        })
    }

    /// Ensures all intermediate DoSA++ scratch buffers fit `(seq_len, head_dim, kv_len, topk)`.
    pub fn ensure(
        &mut self,
        dev: &MetalDevice,
        seq_len: usize,
        head_dim: usize,
        kv_len: usize,
        topk: usize,
        cfg: &DosaIndexerConfig,
    ) -> Result<()> {
        let tile_g = cfg.tile_g.clamp(1, super::MAX_DOSA_TILE_G);
        let n_tiles = seq_len.div_ceil(tile_g).max(1);
        let m_cand = cfg.m_cand(kv_len, topk).max(1);

        let need_q_fold = (seq_len * 2 * head_dim).max(1) * size_of::<u16>();
        let need_screen = (n_tiles * kv_len).max(1) * size_of::<f32>();
        let need_cands = (n_tiles * m_cand).max(1) * size_of::<i32>();
        let need_rerank = (seq_len * m_cand).max(1) * size_of::<f32>();

        if need_q_fold > self.q_fold.len() {
            self.q_fold = dev.alloc_buffer(need_q_fold.next_power_of_two())?;
        }
        if need_screen > self.screen_scores.len() {
            self.screen_scores = dev.alloc_buffer(need_screen.next_power_of_two())?;
        }
        if need_cands > self.cand_ids.len() {
            self.cand_ids = dev.alloc_buffer(need_cands.next_power_of_two())?;
        }
        if need_rerank > self.rerank_scores.len() {
            self.rerank_scores = dev.alloc_buffer(need_rerank.next_power_of_two())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dosa_indexer::{
        DosaIndexerMode, dense_indexer_topk_cpu, make_zipf_peaked_indexer_fixture, topk_recall,
    };
    use half::{bf16, f16};

    fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
        }
        out
    }

    fn quantize_k_i8(k: &[f32], kv_len: usize, head_dim: usize) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
        let mut k_i8 = vec![0u8; kv_len * head_dim];
        let mut k_s_bytes = Vec::with_capacity(kv_len * 2);
        let mut k_deq = vec![0.0f32; kv_len * head_dim];
        for s in 0..kv_len {
            let row = &k[s * head_dim..(s + 1) * head_dim];
            let amax = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let sc_h = if amax > 1e-7 {
                f16::from_f32(amax / 127.0)
            } else {
                f16::from_f32(0.0)
            };
            let sc_f = sc_h.to_f32();
            let inv_sc = if sc_f > 0.0 { sc_f.recip() } else { 0.0 };
            k_s_bytes.extend_from_slice(&sc_h.to_bits().to_le_bytes());
            for d in 0..head_dim {
                let q = (row[d] * inv_sc).round().clamp(-127.0, 127.0) as i8;
                k_i8[s * head_dim + d] = q.cast_unsigned();
                k_deq[s * head_dim + d] = f32::from(q) * sc_f;
            }
        }
        (k_i8, k_s_bytes, k_deq)
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies both BF16 and symmetric I8 Metal DoSA++ paths end-to-end"
    )]
    fn dosa_metal_dsv41_bf16_and_i8_recall_parity_and_causality() {
        let dev = MetalDevice::system_default().expect("Apple Silicon Metal device");
        let kernels = MetalDosaIndexerKernels::compile(&dev).expect("compile DoSA++ Metal");
        let mut scratch = MetalDosaScratch::empty(&dev).expect("scratch");

        let seq_len = 64usize;
        let kv_len = 4096usize;
        let start_pos = kv_len - seq_len;
        let n_heads = 32usize;
        let head_dim = 128usize;
        let topk = 128usize;

        let (q, k, weights) =
            make_zipf_peaked_indexer_fixture(seq_len, n_heads, head_dim, kv_len, 2026);
        let q_buf = dev.buffer_from_bytes(&f32_to_bf16_bytes(&q)).expect("q");
        let k_bf16_buf = dev.buffer_from_bytes(&f32_to_bf16_bytes(&k)).expect("k");
        let w_buf = dev.buffer_from_f32(&weights).expect("weights");
        let out_buf = dev
            .alloc_buffer(seq_len * topk * size_of::<i32>())
            .expect("out");

        let cfg = DosaIndexerConfig {
            mode: DosaIndexerMode::Force,
            cand_mult: 4,
            tile_g: 32,
            min_candidates: 512,
            ..DosaIndexerConfig::default()
        };
        scratch
            .ensure(&dev, seq_len, head_dim, kv_len, topk, &cfg)
            .expect("ensure");

        // 1. Live Metal BF16 DoSA++ vs exact dense BF16 reference.
        let dense_bf16 = dense_indexer_topk_cpu(
            &q, &k, &weights, seq_len, n_heads, head_dim, kv_len, start_pos, 1, topk, false,
        );
        let mut cmd = dev.begin_cmd().expect("cmd");
        kernels.dispatch_dsv41_bf16(
            &mut cmd,
            &scratch,
            (&q_buf, 0),
            (&k_bf16_buf, 0),
            (&w_buf, 0),
            (&out_buf, 0),
            seq_len,
            n_heads,
            head_dim,
            kv_len,
            start_pos,
            1,
            topk,
            &cfg,
        );
        cmd.commit_and_wait().expect("commit bf16");

        let gpu_bf16: Vec<i32> = out_buf
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        let rec_bf16 = topk_recall(&dense_bf16, &gpu_bf16, seq_len, topk);
        assert!(
            rec_bf16 > 0.98,
            "Metal DoSA++ BF16 recall {rec_bf16:.4} must exceed 0.98"
        );
        for t in 0..seq_len {
            let max_valid = i32::try_from(start_pos + t + 1).expect("pos fits i32");
            let row = &gpu_bf16[t * topk..(t + 1) * topk];
            for w in row.windows(2) {
                assert!(
                    w[0] >= 0 && w[0] < max_valid,
                    "BF16 causality fail at t={t}"
                );
                assert!(w[1] > w[0], "BF16 sort/unique fail at t={t}");
            }
        }
        // Check zero NaNs in rerank_scores.
        let m_cand = cfg.m_cand(kv_len, topk);
        assert!(
            scratch.rerank_scores.as_f32()[..seq_len * m_cand]
                .iter()
                .all(|v| !v.is_nan()),
            "BF16 rerank scores contained NaN"
        );

        // 2. Live Metal symmetric I8 DoSA++ vs exact dense I8 reference.
        let (k_i8_bytes, k_s_bytes, k_deq) = quantize_k_i8(&k, kv_len, head_dim);
        let k_i8_buf = dev.buffer_from_bytes(&k_i8_bytes).expect("k_i8");
        let k_s_buf = dev.buffer_from_bytes(&k_s_bytes).expect("k_s");
        let dense_i8 = dense_indexer_topk_cpu(
            &q, &k_deq, &weights, seq_len, n_heads, head_dim, kv_len, start_pos, 1, topk, false,
        );

        let mut cmd2 = dev.begin_cmd().expect("cmd2");
        kernels.dispatch_dsv41_i8(
            &mut cmd2,
            &scratch,
            (&q_buf, 0),
            (&k_i8_buf, 0),
            (&k_s_buf, 0),
            (&w_buf, 0),
            (&out_buf, 0),
            seq_len,
            n_heads,
            kv_len,
            start_pos,
            1,
            topk,
            &cfg,
        );
        cmd2.commit_and_wait().expect("commit i8");

        let gpu_i8: Vec<i32> = out_buf
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        let rec_i8 = topk_recall(&dense_i8, &gpu_i8, seq_len, topk);
        assert!(
            rec_i8 > 0.98,
            "Metal DoSA++ I8 recall {rec_i8:.4} must exceed 0.98"
        );
        for t in 0..seq_len {
            let max_valid = i32::try_from(start_pos + t + 1).expect("pos fits i32");
            let row = &gpu_i8[t * topk..(t + 1) * topk];
            for w in row.windows(2) {
                assert!(w[0] >= 0 && w[0] < max_valid, "I8 causality fail at t={t}");
                assert!(w[1] > w[0], "I8 sort/unique fail at t={t}");
            }
        }
        assert!(
            scratch.rerank_scores.as_f32()[..seq_len * m_cand]
                .iter()
                .all(|v| !v.is_nan()),
            "I8 rerank scores contained NaN"
        );
        eprintln!(
            "[dosa-metal-test] seq={seq_len} kv={kv_len} H={n_heads} D={head_dim} K={topk} M={m_cand}: BF16 recall={rec_bf16:.4}, I8 recall={rec_i8:.4}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies Mistral 5 BF16 Metal DoSA++ CPU/GPU parity, recall, causality, and self-key pinning"
    )]
    fn dosa_metal_mistral5_bf16_recall_and_self_key() {
        let dev = MetalDevice::system_default().expect("Apple Silicon Metal device");
        let kernels = MetalDosaIndexerKernels::compile(&dev).expect("compile DoSA++ Metal");
        let mut scratch = MetalDosaScratch::empty(&dev).expect("scratch");

        let seq_len = 64usize;
        let kv_len = 8192usize;
        let start_pos = kv_len - seq_len;
        let n_heads = 4usize;
        let head_dim = 128usize;
        let kw_stride = head_dim + n_heads;
        let topk = 256usize;
        let weights_scale = ((head_dim * n_heads) as f32).sqrt().recip();

        let (q, k, weights_scaled) =
            make_zipf_peaked_indexer_fixture(seq_len, n_heads, head_dim, kv_len, 777);
        // Pack unscaled bf16 head weights into `kw[t, head_dim..head_dim + n_heads]`.
        let mut kw_f32 = vec![0.0f32; seq_len * kw_stride];
        let mut weights_bf16_eff = vec![0.0f32; seq_len * n_heads];
        for t in 0..seq_len {
            for h in 0..n_heads {
                let raw_bf16 = bf16::from_f32(weights_scaled[t * n_heads + h] / weights_scale);
                kw_f32[t * kw_stride + head_dim + h] = raw_bf16.to_f32();
                weights_bf16_eff[t * n_heads + h] = raw_bf16.to_f32() * weights_scale;
            }
        }

        let q_buf = dev.buffer_from_bytes(&f32_to_bf16_bytes(&q)).expect("q");
        let kw_buf = dev
            .buffer_from_bytes(&f32_to_bf16_bytes(&kw_f32))
            .expect("kw");
        let key_buf = dev.buffer_from_bytes(&f32_to_bf16_bytes(&k)).expect("k");
        let out_buf = dev
            .alloc_buffer(seq_len * topk * size_of::<u32>())
            .expect("out");

        // Production shortlist floor (M_cand = max(4 * 256, 2048) = 2048 out of 8192 = 4x screen).
        let cfg = DosaIndexerConfig {
            mode: DosaIndexerMode::Force,
            ..DosaIndexerConfig::default()
        };
        scratch
            .ensure(&dev, seq_len, head_dim, kv_len, topk, &cfg)
            .expect("ensure");

        let dense = dense_indexer_topk_cpu(
            &q,
            &k,
            &weights_bf16_eff,
            seq_len,
            n_heads,
            head_dim,
            kv_len,
            start_pos,
            1,
            topk,
            true,
        );
        let cpu_dosa = crate::dosa_indexer::dosa_indexer_topk_cpu(
            &q,
            &k,
            &weights_bf16_eff,
            seq_len,
            n_heads,
            head_dim,
            kv_len,
            start_pos,
            1,
            topk,
            true,
            &cfg,
        );

        let mut cmd = dev.begin_cmd().expect("cmd");
        kernels.dispatch_mistral5_bf16(
            &mut cmd,
            &scratch,
            (&q_buf, 0),
            (&kw_buf, 0),
            (&key_buf, 0),
            (&out_buf, 0),
            seq_len,
            n_heads,
            head_dim,
            kv_len,
            start_pos,
            kw_stride,
            topk,
            weights_scale,
            &cfg,
        );
        cmd.commit_and_wait().expect("commit ml5");

        let gpu_i32: Vec<i32> = out_buf
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c).cast_signed())
            .collect();
        let cpu_gpu_parity = topk_recall(&cpu_dosa, &gpu_i32, seq_len, topk);
        let rec = topk_recall(&dense, &gpu_i32, seq_len, topk);
        eprintln!(
            "[dosa-metal-test] Mistral 5 BF16 (seq={seq_len} kv={kv_len} H={n_heads} K={topk} M={}): recall={rec:.4}, cpu_gpu_parity={cpu_gpu_parity:.4}",
            cfg.m_cand(kv_len, topk)
        );
        assert!(
            cpu_gpu_parity > 0.995,
            "Metal DoSA++ Mistral 5 CPU/GPU parity {cpu_gpu_parity:.4} must exceed 0.995"
        );
        assert!(
            rec > 0.98,
            "Metal DoSA++ Mistral 5 BF16 recall {rec:.4} must exceed 0.98"
        );
        for t in 0..seq_len {
            let self_key = i32::try_from(start_pos + t).expect("pos fits i32");
            let row = &gpu_i32[t * topk..(t + 1) * topk];
            assert!(
                row.contains(&self_key),
                "Mistral 5 self-key {self_key} missing at t={t}"
            );
            assert!(
                row.iter().all(|&id| id >= 0 && id <= self_key),
                "Mistral 5 causality violation at t={t}"
            );
        }
    }

    #[test]
    fn dosa_metal_dsv41_engine_ab_prefill_parity() {
        use crate::dsv41::metal::{Dsv41MetalEngine, Dsv41MetalOptions};
        use crate::dsv41::{Dsv41CaptureOpts, Dsv41Config, Dsv41ModelWeights};
        use std::sync::Arc;

        let mut cfg = Dsv41Config::synthetic_small();
        cfg.vocab_size = 32;
        cfg.image_token_id = 31;
        cfg.dspark_noise_token_id = 30;
        cfg.engram_compressed_vocab_size = 32;
        cfg.index_topk = 4;
        cfg.candidate_source_layer_id = None;
        cfg.candidate_block_size = 0;
        cfg.candidate_topk_blocks = 0;

        let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 9041));
        let mut opts = Dsv41MetalOptions::for_config(&cfg);
        opts.kv_nvfp4 = false;
        opts.int8_lm_head = false;
        opts.host_embed = false;

        let mut eng_dense =
            Dsv41MetalEngine::from_weights(Arc::clone(&weights), opts).expect("dense engine");
        eng_dense.set_dosa_indexer_config(DosaIndexerConfig {
            mode: DosaIndexerMode::Off,
            ..DosaIndexerConfig::default()
        });
        let mut st_dense = eng_dense.new_state().expect("dense state");

        let mut eng_dosa =
            Dsv41MetalEngine::from_weights(Arc::clone(&weights), opts).expect("dosa engine");
        eng_dosa.set_dosa_indexer_config(DosaIndexerConfig {
            mode: DosaIndexerMode::Force,
            cand_mult: 4,
            tile_g: 8,
            min_candidates: 16,
            ..DosaIndexerConfig::default()
        });
        let mut st_dosa = eng_dosa.new_state().expect("dosa state");

        // Warm up context > 2 * index_topk (= 8) so DoSA++ activates during the second chunk.
        let warmup: Vec<u32> = (0..16).map(|i| (i * 5 + 1) % 30).collect();
        let query: Vec<u32> = (0..8).map(|i| (i * 3 + 2) % 30).collect();
        let capture = Dsv41CaptureOpts {
            full_logits: true,
            ..Dsv41CaptureOpts::default()
        };

        let _ = eng_dense
            .forward_stage_metal(&mut st_dense, Some(&warmup), None, 0, &capture)
            .expect("dense warmup");
        let out_dense = eng_dense
            .forward_stage_metal(&mut st_dense, Some(&query), None, warmup.len(), &capture)
            .expect("dense query");

        let _ = eng_dosa
            .forward_stage_metal(&mut st_dosa, Some(&warmup), None, 0, &capture)
            .expect("dosa warmup");
        let out_dosa = eng_dosa
            .forward_stage_metal(&mut st_dosa, Some(&query), None, warmup.len(), &capture)
            .expect("dosa query");

        let ld = out_dense.logits.as_ref().expect("dense logits");
        let la = out_dosa.logits.as_ref().expect("dosa logits");
        assert_eq!(ld.len(), la.len());
        assert!(
            la.iter().all(|v| v.is_finite()),
            "DoSA++ logits contain NaN/Inf"
        );
        // Verify cosine similarity on final prefill token logits is high.
        let last_off = (query.len() - 1) * cfg.vocab_size;
        let a = &ld[last_off..last_off + cfg.vocab_size];
        let b = &la[last_off..last_off + cfg.vocab_size];
        let dot: f64 = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum();
        let na: f64 = a
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = b
            .iter()
            .map(|&y| f64::from(y) * f64::from(y))
            .sum::<f64>()
            .sqrt();
        let cos = if na > 0.0 && nb > 0.0 {
            dot / (na * nb)
        } else {
            1.0
        };
        assert!(
            cos > 0.99,
            "Dsv41MetalEngine dense vs DoSA++ A/B logit cosine {cos:.5} too low"
        );
        eprintln!("[dosa-metal-test] Dsv41MetalEngine A/B prefill cosine={cos:.6}");
    }
}
