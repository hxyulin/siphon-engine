//! Persistent GPU scratch arena, per-layer KV/SWA ring state, and rollback snapshots.

use super::graphs::{Dsv41CudaGraphCache, Dsv41CudaGraphStats};
use super::hybrid_moe::HybridHostScratch;
use super::kernels::GpuMoeCsrScratch;
use crate::dosa_indexer::cuda::CudaDosaScratch;
use crate::dsv41::Dsv41Config;
use crate::engram::NgramHashState;
use crate::prompt_lookup::PROMPT_LOOKUP_BURST_MAX_DRAFT;
use crate::turboquant::TurboQuantFormat;
use crate::turboquant_cuda::CudaTurboQuantKvBuffer;
use anyhow::{Result, ensure};
use cudarc::driver::{CudaSlice, CudaStream};
use std::collections::BTreeMap;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// 4. Persistent GPU Scratch Arena & Per-Sequence KV/Rollback State
// ---------------------------------------------------------------------------

/// Pre-allocated persistent GPU scratch arena owned by [`Dsv41CudaState`].
/// Grows monotonically on larger prefill chunks so steady-state decode & speculative verify
/// perform **zero** `cuMemAlloc` / `alloc_zeros` calls across all 40 layers!
pub(super) struct GpuScratchArena {
    pub(super) cap_seq: usize,
    pub(super) tok_ids_gpu: CudaSlice<u32>,
    pub(super) pos_ids_gpu: CudaSlice<u32>,
    pub(super) cpos_gpu: CudaSlice<u32>,
    pub(super) h_gpu: CudaSlice<u16>,
    pub(super) scratch_h_alt: CudaSlice<u16>,
    pub(super) h_normed_gpu: CudaSlice<u16>,
    pub(super) pre_mix_gpu: CudaSlice<f32>,
    pub(super) scratch_mixes_bf16: CudaSlice<u16>,
    pub(super) scratch_mixes: CudaSlice<f32>,
    pub(super) scratch_pre: CudaSlice<f32>,
    pub(super) scratch_post: CudaSlice<f32>,
    pub(super) scratch_comb: CudaSlice<f32>,
    pub(super) scratch_ffn_pre: CudaSlice<f32>,
    pub(super) scratch_ffn_post: CudaSlice<f32>,
    pub(super) scratch_ffn_comb: CudaSlice<f32>,
    pub(super) pre_collapsed_gpu: CudaSlice<u16>,
    pub(super) x_in_gpu: CudaSlice<u16>,
    pub(super) scratch_ffn_out: CudaSlice<u16>,
    pub(super) scratch_qr_raw: CudaSlice<u16>,
    pub(super) scratch_qr: CudaSlice<u16>,
    pub(super) scratch_q: CudaSlice<u16>,
    pub(super) wkv_raw_gpu: CudaSlice<u16>,
    pub(super) wkv_normed_gpu: CudaSlice<u16>,
    pub(super) scratch_o: CudaSlice<u16>,
    pub(super) wo_proj_gpu: CudaSlice<u16>,
    pub(super) wo_g_in_gpu: CudaSlice<u16>,
    pub(super) wo_g_out_gpu: CudaSlice<u16>,
    pub(super) comp_raw: CudaSlice<u16>,
    pub(super) comp_normed: CudaSlice<u16>,
    pub(super) comp_sc_all: CudaSlice<u16>,
    pub(super) idx_k_raw: CudaSlice<u16>,
    pub(super) idx_k_normed: CudaSlice<u16>,
    pub(super) idx_q: CudaSlice<u16>,
    pub(super) idx_w_bf16: CudaSlice<u16>,
    pub(super) idx_w_f32: CudaSlice<f32>,
    pub(super) scratch_scores: CudaSlice<f32>,
    pub(super) active_topk_gpu: CudaSlice<i32>,
    pub(super) cand_block_scores_gpu: CudaSlice<f32>,
    pub(super) cand_topk_blocks_gpu: CudaSlice<i32>,
    pub(super) cand_mask_gpu: CudaSlice<u8>,
    pub(super) scratch_kv_cat: CudaSlice<u16>,
    pub(super) scratch_kv_cat_q: CudaSlice<u8>,
    pub(super) scratch_kv_cat_s: CudaSlice<u8>,
    pub(super) scratch_kv_cat_tq: Option<CudaTurboQuantKvBuffer>,
    pub(super) scratch_topk_idxs: CudaSlice<i32>,
    pub(super) scratch_win_step: CudaSlice<u16>,
    pub(super) scratch_wkv_q: CudaSlice<u8>,
    pub(super) scratch_wkv_s: CudaSlice<u8>,
    pub(super) scratch_win_step_q: CudaSlice<u8>,
    pub(super) scratch_win_step_s: CudaSlice<u8>,
    pub(super) eng_in_gpu: CudaSlice<u16>,
    pub(super) eng_key_gpu: CudaSlice<u16>,
    pub(super) eng_val_gpu: CudaSlice<u16>,
    pub(super) router_logits_bf16: CudaSlice<u16>,
    pub(super) scratch_router_logits: CudaSlice<f32>,
    pub(super) topk_ids: CudaSlice<u32>,
    pub(super) topk_weights: CudaSlice<f32>,
    pub(super) prefetch_topk_ids: CudaSlice<u32>,
    pub(super) prefetch_topk_weights: CudaSlice<f32>,
    pub(super) csr: GpuMoeCsrScratch,
    pub(super) scratch_moe_hidden: CudaSlice<u16>,
    pub(super) sh_gate: CudaSlice<u16>,
    pub(super) sh_up: CudaSlice<u16>,
    pub(super) sh_act: CudaSlice<u16>,
    pub(super) sh_out: CudaSlice<u16>,
    pub(super) cpu_out_gpu: CudaSlice<u16>,
    pub(super) logits_bf16: CudaSlice<u16>,
    pub(super) logits_f32: CudaSlice<f32>,
    pub(super) argmax_ids: CudaSlice<u32>,
    pub(super) dspark_taps_gpu: CudaSlice<u16>,
    pub(super) final_norm_history_gpu: CudaSlice<u16>,
    /// 1-element device `u32` control buffer updated before graph replay with current `comp_len`.
    pub(super) graph_ctrl_comp_len_gpu: CudaSlice<u32>,
    pub(super) dosa: CudaDosaScratch,
    pub(super) max_engram_in: usize,
    pub(super) generation: u64,
}

impl GpuScratchArena {
    #[expect(
        clippy::too_many_lines,
        reason = "allocates all persistent GPU scratch buffers for DeepSeek-V4.1 in one arena constructor"
    )]
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        cfg: &Dsv41Config,
        max_engram_in: usize,
        initial_seq: usize,
    ) -> Result<Self> {
        let cap_seq = initial_seq.max(PROMPT_LOOKUP_BURST_MAX_DRAFT + 1);
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let mix_hc = (2 + hc) * hc;
        let inter = cfg.moe_intermediate_size;
        let max_exp = cfg.n_routed_experts.max(cfg.dspark_n_routed_experts).max(1);
        let max_topk = cfg
            .num_experts_per_tok
            .max(cfg.dspark_num_experts_per_tok)
            .max(1);
        let group_in = (nh / cfg.o_groups) * hd;
        let idx_hd = cfg.index_head_dim.max(1);
        let idx_nh = cfg.index_n_heads.max(1);
        let win = cfg.sliding_window.max(1);
        let n_dspark_targets = cfg.dspark_target_layer_ids.len();
        let init_kv_rows = win + cap_seq * cfg.index_topk.max(1);

        Ok(Self {
            cap_seq,
            tok_ids_gpu: stream.alloc_zeros::<u32>(cap_seq)?,
            pos_ids_gpu: stream.alloc_zeros::<u32>(cap_seq)?,
            cpos_gpu: stream.alloc_zeros::<u32>(cap_seq)?,
            h_gpu: stream.alloc_zeros::<u16>(cap_seq * hc * d)?,
            scratch_h_alt: stream.alloc_zeros::<u16>(cap_seq * hc * d)?,
            h_normed_gpu: stream.alloc_zeros::<u16>(cap_seq * hc * d)?,
            pre_mix_gpu: stream.alloc_zeros::<f32>(cap_seq * hc)?,
            scratch_mixes_bf16: stream.alloc_zeros::<u16>(cap_seq * mix_hc)?,
            scratch_mixes: stream.alloc_zeros::<f32>(cap_seq * mix_hc)?,
            scratch_pre: stream.alloc_zeros::<f32>(cap_seq * hc)?,
            scratch_post: stream.alloc_zeros::<f32>(cap_seq * hc)?,
            scratch_comb: stream.alloc_zeros::<f32>(cap_seq * hc * hc)?,
            scratch_ffn_pre: stream.alloc_zeros::<f32>(cap_seq * hc)?,
            scratch_ffn_post: stream.alloc_zeros::<f32>(cap_seq * hc)?,
            scratch_ffn_comb: stream.alloc_zeros::<f32>(cap_seq * hc * hc)?,
            pre_collapsed_gpu: stream.alloc_zeros::<u16>(cap_seq * d)?,
            x_in_gpu: stream.alloc_zeros::<u16>(cap_seq * d)?,
            scratch_ffn_out: stream.alloc_zeros::<u16>(cap_seq * d)?,
            scratch_qr_raw: stream.alloc_zeros::<u16>(cap_seq * cfg.q_lora_rank)?,
            scratch_qr: stream.alloc_zeros::<u16>(cap_seq * cfg.q_lora_rank)?,
            scratch_q: stream.alloc_zeros::<u16>(cap_seq * nh * hd)?,
            wkv_raw_gpu: stream.alloc_zeros::<u16>(cap_seq * hd)?,
            wkv_normed_gpu: stream.alloc_zeros::<u16>(cap_seq * hd)?,
            scratch_o: stream.alloc_zeros::<u16>(cap_seq * nh * hd)?,
            wo_proj_gpu: stream.alloc_zeros::<u16>(cap_seq * cfg.o_groups * cfg.o_lora_rank)?,
            wo_g_in_gpu: stream.alloc_zeros::<u16>(cap_seq * group_in)?,
            wo_g_out_gpu: stream.alloc_zeros::<u16>(cap_seq * cfg.o_lora_rank)?,
            comp_raw: stream.alloc_zeros::<u16>(cap_seq * hd)?,
            comp_normed: stream.alloc_zeros::<u16>(cap_seq * hd)?,
            comp_sc_all: stream.alloc_zeros::<u16>(cap_seq * hd)?,
            idx_k_raw: stream.alloc_zeros::<u16>(cap_seq * idx_hd)?,
            idx_k_normed: stream.alloc_zeros::<u16>(cap_seq * idx_hd)?,
            idx_q: stream.alloc_zeros::<u16>(cap_seq * idx_nh * idx_hd)?,
            idx_w_bf16: stream.alloc_zeros::<u16>(cap_seq * idx_nh)?,
            idx_w_f32: stream.alloc_zeros::<f32>(cap_seq * idx_nh)?,
            scratch_scores: stream.alloc_zeros::<f32>((cap_seq * 256).max(1))?,
            active_topk_gpu: stream.alloc_zeros::<i32>((cap_seq * cfg.index_topk).max(1))?,
            cand_block_scores_gpu: stream.alloc_zeros::<f32>((cap_seq * 64).max(1))?,
            cand_topk_blocks_gpu: stream.alloc_zeros::<i32>((cap_seq * 64).max(1))?,
            cand_mask_gpu: stream.alloc_zeros::<u8>((cap_seq * 64).max(1))?,
            scratch_kv_cat: stream.alloc_zeros::<u16>(init_kv_rows * hd)?,
            scratch_kv_cat_q: stream.alloc_zeros::<u8>((init_kv_rows * (hd / 2)).max(1))?,
            scratch_kv_cat_s: stream.alloc_zeros::<u8>((init_kv_rows * (hd / 16)).max(1))?,
            scratch_kv_cat_tq: None,
            scratch_topk_idxs: stream
                .alloc_zeros::<i32>(cap_seq * (win + cfg.index_topk).max(1))?,
            scratch_win_step: stream.alloc_zeros::<u16>(win * hd)?,
            scratch_wkv_q: stream.alloc_zeros::<u8>((cap_seq * (hd / 2)).max(1))?,
            scratch_wkv_s: stream.alloc_zeros::<u8>((cap_seq * (hd / 16)).max(1))?,
            scratch_win_step_q: stream.alloc_zeros::<u8>((win * (hd / 2)).max(1))?,
            scratch_win_step_s: stream.alloc_zeros::<u8>((win * (hd / 16)).max(1))?,
            eng_in_gpu: stream.alloc_zeros::<u16>((cap_seq * max_engram_in).max(1))?,
            eng_key_gpu: stream.alloc_zeros::<u16>(if max_engram_in > 0 {
                cap_seq * hc * d
            } else {
                1
            })?,
            eng_val_gpu: stream.alloc_zeros::<u16>(if max_engram_in > 0 {
                cap_seq * d
            } else {
                1
            })?,
            router_logits_bf16: stream.alloc_zeros::<u16>(cap_seq * max_exp)?,
            scratch_router_logits: stream.alloc_zeros::<f32>(cap_seq * max_exp)?,
            topk_ids: stream.alloc_zeros::<u32>(cap_seq * max_topk)?,
            topk_weights: stream.alloc_zeros::<f32>(cap_seq * max_topk)?,
            prefetch_topk_ids: stream.alloc_zeros::<u32>(max_topk)?,
            prefetch_topk_weights: stream.alloc_zeros::<f32>(max_topk)?,
            csr: GpuMoeCsrScratch::new(stream, cap_seq, max_topk, d, inter)?,
            scratch_moe_hidden: stream.alloc_zeros::<u16>(cap_seq * max_topk * inter)?,
            sh_gate: stream.alloc_zeros::<u16>(cap_seq * inter)?,
            sh_up: stream.alloc_zeros::<u16>(cap_seq * inter)?,
            sh_act: stream.alloc_zeros::<u16>(cap_seq * inter)?,
            sh_out: stream.alloc_zeros::<u16>(cap_seq * d)?,
            cpu_out_gpu: stream.alloc_zeros::<u16>(cap_seq * d)?,
            // Prefill only computes logits for the last row (`ensure_logits` grows on demand for
            // full-logits / multi-row verify); capping initial allocation at 16 rows saves ~385 MiB
            // of VRAM when `cap_seq = 512`.
            logits_bf16: stream.alloc_zeros::<u16>(cap_seq.min(16) * cfg.vocab_size)?,
            logits_f32: stream.alloc_zeros::<f32>(cap_seq.min(16) * cfg.vocab_size)?,
            argmax_ids: stream.alloc_zeros::<u32>(cap_seq)?,
            dspark_taps_gpu: stream.alloc_zeros::<u16>((cap_seq * n_dspark_targets * d).max(1))?,
            final_norm_history_gpu: stream.alloc_zeros::<u16>(cap_seq * d)?,
            graph_ctrl_comp_len_gpu: stream.alloc_zeros::<u32>(1)?,
            dosa: CudaDosaScratch::empty(stream)?,
            max_engram_in,
            generation: 0,
        })
    }

    pub(super) fn ensure_seq_len(
        &mut self,
        stream: &Arc<CudaStream>,
        cfg: &Dsv41Config,
        seq_len: usize,
    ) -> Result<()> {
        if seq_len <= self.cap_seq {
            return Ok(());
        }
        let next = seq_len.next_power_of_two().max(self.cap_seq * 2);
        let next_gen = self.generation.wrapping_add(1);
        *self = Self::new(stream, cfg, self.max_engram_in, next)?;
        self.generation = next_gen;
        Ok(())
    }

    pub(super) fn ensure_scores(&mut self, stream: &Arc<CudaStream>, needed: usize) -> Result<()> {
        if needed > self.scratch_scores.len() {
            let next = needed
                .next_power_of_two()
                .max(self.scratch_scores.len() * 2);
            self.scratch_scores = stream.alloc_zeros::<f32>(next)?;
            self.generation = self.generation.wrapping_add(1);
        }
        Ok(())
    }

    pub(super) fn ensure_cand_buffers(
        &mut self,
        stream: &Arc<CudaStream>,
        needed_blocks: usize,
        needed_topk: usize,
    ) -> Result<()> {
        let mut changed = false;
        if needed_blocks > self.cand_block_scores_gpu.len() {
            let next = needed_blocks
                .next_power_of_two()
                .max(self.cand_block_scores_gpu.len() * 2);
            self.cand_block_scores_gpu = stream.alloc_zeros::<f32>(next)?;
            changed = true;
        }
        if needed_blocks > self.cand_mask_gpu.len() {
            let next = needed_blocks
                .next_power_of_two()
                .max(self.cand_mask_gpu.len() * 2);
            self.cand_mask_gpu = stream.alloc_zeros::<u8>(next)?;
            changed = true;
        }
        if needed_topk > self.cand_topk_blocks_gpu.len() {
            let next = needed_topk
                .next_power_of_two()
                .max(self.cand_topk_blocks_gpu.len() * 2);
            self.cand_topk_blocks_gpu = stream.alloc_zeros::<i32>(next)?;
            changed = true;
        }
        if changed {
            self.generation = self.generation.wrapping_add(1);
        }
        Ok(())
    }

    pub(super) fn ensure_kv_cat(
        &mut self,
        stream: &Arc<CudaStream>,
        needed_elems: usize,
    ) -> Result<()> {
        if needed_elems > self.scratch_kv_cat.len() {
            let next = needed_elems
                .next_power_of_two()
                .max(self.scratch_kv_cat.len() * 2);
            self.scratch_kv_cat = stream.alloc_zeros::<u16>(next)?;
            self.generation = self.generation.wrapping_add(1);
        }
        Ok(())
    }

    pub(super) fn ensure_kv_cat_nvfp4(
        &mut self,
        stream: &Arc<CudaStream>,
        needed_rows: usize,
        head_dim: usize,
    ) -> Result<()> {
        let need_q = needed_rows * (head_dim / 2);
        let need_s = needed_rows * (head_dim / 16);
        let mut changed = false;
        if need_q > self.scratch_kv_cat_q.len() {
            let next = need_q
                .next_power_of_two()
                .max(self.scratch_kv_cat_q.len() * 2);
            self.scratch_kv_cat_q = stream.alloc_zeros::<u8>(next)?;
            changed = true;
        }
        if need_s > self.scratch_kv_cat_s.len() {
            let next = need_s
                .next_power_of_two()
                .max(self.scratch_kv_cat_s.len() * 2);
            self.scratch_kv_cat_s = stream.alloc_zeros::<u8>(next)?;
            changed = true;
        }
        if changed {
            self.generation = self.generation.wrapping_add(1);
        }
        Ok(())
    }

    pub(super) fn ensure_topk_idxs(
        &mut self,
        stream: &Arc<CudaStream>,
        needed: usize,
    ) -> Result<()> {
        if needed > self.scratch_topk_idxs.len() {
            let next = needed
                .next_power_of_two()
                .max(self.scratch_topk_idxs.len() * 2);
            self.scratch_topk_idxs = stream.alloc_zeros::<i32>(next)?;
            self.generation = self.generation.wrapping_add(1);
        }
        Ok(())
    }

    pub(super) fn ensure_logits(&mut self, stream: &Arc<CudaStream>, needed: usize) -> Result<()> {
        if needed > self.logits_bf16.len() {
            let next = needed.next_power_of_two().max(self.logits_bf16.len() * 2);
            self.logits_bf16 = stream.alloc_zeros::<u16>(next)?;
            self.logits_f32 = stream.alloc_zeros::<f32>(next)?;
            self.generation = self.generation.wrapping_add(1);
        }
        Ok(())
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        let u8_b = self.cand_mask_gpu.len()
            + self.scratch_kv_cat_q.len()
            + self.scratch_kv_cat_s.len()
            + self.scratch_wkv_q.len()
            + self.scratch_wkv_s.len()
            + self.scratch_win_step_q.len()
            + self.scratch_win_step_s.len();
        let u16_b = (self.h_gpu.len()
            + self.scratch_h_alt.len()
            + self.h_normed_gpu.len()
            + self.scratch_mixes_bf16.len()
            + self.pre_collapsed_gpu.len()
            + self.x_in_gpu.len()
            + self.scratch_ffn_out.len()
            + self.scratch_qr_raw.len()
            + self.scratch_qr.len()
            + self.scratch_q.len()
            + self.wkv_raw_gpu.len()
            + self.wkv_normed_gpu.len()
            + self.scratch_o.len()
            + self.wo_proj_gpu.len()
            + self.wo_g_in_gpu.len()
            + self.wo_g_out_gpu.len()
            + self.comp_raw.len()
            + self.comp_normed.len()
            + self.comp_sc_all.len()
            + self.idx_k_raw.len()
            + self.idx_k_normed.len()
            + self.idx_q.len()
            + self.idx_w_bf16.len()
            + self.scratch_kv_cat.len()
            + self.scratch_win_step.len()
            + self.eng_in_gpu.len()
            + self.eng_key_gpu.len()
            + self.eng_val_gpu.len()
            + self.router_logits_bf16.len()
            + self.scratch_moe_hidden.len()
            + self.sh_gate.len()
            + self.sh_up.len()
            + self.sh_act.len()
            + self.sh_out.len()
            + self.cpu_out_gpu.len()
            + self.logits_bf16.len()
            + self.dspark_taps_gpu.len()
            + self.final_norm_history_gpu.len())
            * size_of::<u16>();
        let u32_f32_b = (self.tok_ids_gpu.len()
            + self.pos_ids_gpu.len()
            + self.cpos_gpu.len()
            + self.pre_mix_gpu.len()
            + self.scratch_mixes.len()
            + self.scratch_pre.len()
            + self.scratch_post.len()
            + self.scratch_comb.len()
            + self.scratch_ffn_pre.len()
            + self.scratch_ffn_post.len()
            + self.scratch_ffn_comb.len()
            + self.idx_w_f32.len()
            + self.scratch_scores.len()
            + self.active_topk_gpu.len()
            + self.cand_block_scores_gpu.len()
            + self.cand_topk_blocks_gpu.len()
            + self.scratch_topk_idxs.len()
            + self.scratch_router_logits.len()
            + self.topk_ids.len()
            + self.topk_weights.len()
            + self.prefetch_topk_ids.len()
            + self.prefetch_topk_weights.len()
            + self.logits_f32.len()
            + self.argmax_ids.len())
            * size_of::<u32>();
        (u8_b + u16_b + u32_f32_b) as u64
            + self.csr.gpu_bytes()
            + self
                .scratch_kv_cat_tq
                .as_ref()
                .map_or(0, |b| b.vram_bytes() as u64)
    }

    pub(super) fn ensure_kv_cat_tq(
        &mut self,
        stream: &Arc<CudaStream>,
        fmt: TurboQuantFormat,
        needed_rows: usize,
    ) -> Result<()> {
        let need_alloc = match self.scratch_kv_cat_tq.as_ref() {
            Some(buf) => buf.format() != fmt || buf.capacity() < needed_rows,
            None => true,
        };
        if need_alloc {
            let cap = needed_rows.max(1).next_power_of_two();
            self.scratch_kv_cat_tq = Some(CudaTurboQuantKvBuffer::alloc(stream, fmt, cap)?);
            self.generation = self.generation.wrapping_add(1);
        }
        Ok(())
    }
}

pub(super) struct GpuLayerKvState {
    pub(super) compress_ratio: usize,
    pub(super) window_size: usize,
    pub(super) head_dim: usize,
    pub(super) index_head_dim: usize,
    pub(super) is_kv_source: bool,
    pub(super) kv_nvfp4: bool,
    pub(super) window_kv_gpu: CudaSlice<u16>,
    pub(super) window_kv_q_gpu: CudaSlice<u8>,
    pub(super) window_kv_s_gpu: CudaSlice<u8>,
    pub(super) compress_kv_gpu: CudaSlice<u16>,
    pub(super) compress_kv_q_gpu: CudaSlice<u8>,
    pub(super) compress_kv_s_gpu: CudaSlice<u8>,
    pub(super) compress_kv_tq: Option<CudaTurboQuantKvBuffer>,
    pub(super) compress_kv_cap: usize,
    pub(super) compress_len: usize,
    pub(super) index_k_gpu: CudaSlice<u16>,
    pub(super) index_k_cap: usize,
    pub(super) index_k_len: usize,
    pub(super) comp_kv_state: Vec<f32>,
    pub(super) comp_score_state: Vec<f32>,
    pub(super) generation: u64,
}

impl GpuLayerKvState {
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        cfg: &Dsv41Config,
        layer_id: usize,
        kv_nvfp4: bool,
        kv_turboquant: Option<TurboQuantFormat>,
    ) -> Result<Self> {
        let ratio = cfg.compress_ratio(layer_id);
        let is_kv_src = cfg.is_kv_source(layer_id);
        let win = cfg.sliding_window;
        let hd = cfg.head_dim;
        let idx_hd = cfg.index_head_dim;
        let init_comp_cap = if is_kv_src { 256 } else { 0 };
        let (comp_kv_state, comp_score_state) = if is_kv_src && ratio > 1 {
            (
                vec![0.0f32; ratio * hd],
                vec![f32::NEG_INFINITY; ratio * hd],
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let (compress_kv_gpu, compress_kv_nibbles, compress_kv_scales, compress_kv_tq) =
            if is_kv_src && let Some(tq_fmt) = kv_turboquant {
                (
                    stream.alloc_zeros::<u16>(1)?,
                    stream.alloc_zeros::<u8>(1)?,
                    stream.alloc_zeros::<u8>(1)?,
                    Some(CudaTurboQuantKvBuffer::alloc(
                        stream,
                        tq_fmt,
                        init_comp_cap.max(1),
                    )?),
                )
            } else if is_kv_src && kv_nvfp4 {
                (
                    stream.alloc_zeros::<u16>(1)?,
                    stream.alloc_zeros::<u8>((init_comp_cap * (hd / 2)).max(1))?,
                    stream.alloc_zeros::<u8>((init_comp_cap * (hd / 16)).max(1))?,
                    None,
                )
            } else {
                (
                    stream.alloc_zeros::<u16>((init_comp_cap * hd).max(1))?,
                    stream.alloc_zeros::<u8>(1)?,
                    stream.alloc_zeros::<u8>(1)?,
                    None,
                )
            };
        let (window_kv_nibbles, window_kv_scales) = if kv_nvfp4 && ratio > 0 {
            (
                stream.alloc_zeros::<u8>((win * (hd / 2)).max(1))?,
                stream.alloc_zeros::<u8>((win * (hd / 16)).max(1))?,
            )
        } else {
            (stream.alloc_zeros::<u8>(1)?, stream.alloc_zeros::<u8>(1)?)
        };
        Ok(Self {
            compress_ratio: ratio,
            window_size: win,
            head_dim: hd,
            index_head_dim: idx_hd,
            is_kv_source: is_kv_src,
            kv_nvfp4,
            window_kv_gpu: stream.alloc_zeros::<u16>(win * hd)?,
            window_kv_q_gpu: window_kv_nibbles,
            window_kv_s_gpu: window_kv_scales,
            compress_kv_gpu,
            compress_kv_q_gpu: compress_kv_nibbles,
            compress_kv_s_gpu: compress_kv_scales,
            compress_kv_tq,
            compress_kv_cap: init_comp_cap,
            compress_len: 0,
            index_k_gpu: stream.alloc_zeros::<u16>((init_comp_cap * idx_hd).max(1))?,
            index_k_cap: init_comp_cap,
            index_k_len: 0,
            comp_kv_state,
            comp_score_state,
            generation: 0,
        })
    }

    pub(super) fn reset(&mut self, stream: &Arc<CudaStream>) -> Result<()> {
        stream.memset_zeros(&mut self.window_kv_gpu)?;
        if self.kv_nvfp4 && self.compress_ratio > 0 {
            stream.memset_zeros(&mut self.window_kv_q_gpu)?;
            stream.memset_zeros(&mut self.window_kv_s_gpu)?;
        }
        self.compress_len = 0;
        self.index_k_len = 0;
        self.comp_kv_state.fill(0.0);
        self.comp_score_state.fill(f32::NEG_INFINITY);
        Ok(())
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        ((self.window_kv_gpu.len() + self.compress_kv_gpu.len() + self.index_k_gpu.len())
            * size_of::<u16>()
            + self.window_kv_q_gpu.len()
            + self.window_kv_s_gpu.len()
            + self.compress_kv_q_gpu.len()
            + self.compress_kv_s_gpu.len()
            + self
                .compress_kv_tq
                .as_ref()
                .map_or(0, CudaTurboQuantKvBuffer::vram_bytes)) as u64
    }

    pub(super) fn ensure_compress_cap(
        &mut self,
        stream: &Arc<CudaStream>,
        needed: usize,
    ) -> Result<()> {
        if needed <= self.compress_kv_cap {
            return Ok(());
        }
        let next_cap = needed
            .next_power_of_two()
            .max(self.compress_kv_cap * 2)
            .max(64);
        if let Some(ref mut tq) = self.compress_kv_tq {
            tq.ensure_capacity(stream, next_cap, self.compress_len)?;
        } else if self.kv_nvfp4 {
            let half_d = self.head_dim / 2;
            let n_blk = self.head_dim / 16;
            let mut new_q = stream.alloc_zeros::<u8>(next_cap * half_d)?;
            let mut new_s = stream.alloc_zeros::<u8>(next_cap * n_blk)?;
            if self.compress_len > 0 {
                let copy_q = self.compress_len * half_d;
                let copy_s = self.compress_len * n_blk;
                stream.memcpy_dtod(
                    &self.compress_kv_q_gpu.slice(0..copy_q),
                    &mut new_q.slice_mut(0..copy_q),
                )?;
                stream.memcpy_dtod(
                    &self.compress_kv_s_gpu.slice(0..copy_s),
                    &mut new_s.slice_mut(0..copy_s),
                )?;
            }
            self.compress_kv_q_gpu = new_q;
            self.compress_kv_s_gpu = new_s;
        } else {
            let mut new_buf = stream.alloc_zeros::<u16>(next_cap * self.head_dim)?;
            if self.compress_len > 0 {
                let copy_elems = self.compress_len * self.head_dim;
                stream.memcpy_dtod(
                    &self.compress_kv_gpu.slice(0..copy_elems),
                    &mut new_buf.slice_mut(0..copy_elems),
                )?;
            }
            self.compress_kv_gpu = new_buf;
        }
        self.compress_kv_cap = next_cap;
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    pub(super) fn ensure_index_k_cap(
        &mut self,
        stream: &Arc<CudaStream>,
        needed: usize,
    ) -> Result<()> {
        if needed <= self.index_k_cap {
            return Ok(());
        }
        let next_cap = needed.next_power_of_two().max(self.index_k_cap * 2).max(64);
        let mut new_buf = stream.alloc_zeros::<u16>(next_cap * self.index_head_dim)?;
        if self.index_k_len > 0 {
            let copy_elems = self.index_k_len * self.index_head_dim;
            stream.memcpy_dtod(
                &self.index_k_gpu.slice(0..copy_elems),
                &mut new_buf.slice_mut(0..copy_elems),
            )?;
        }
        self.index_k_gpu = new_buf;
        self.index_k_cap = next_cap;
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }
}

#[expect(
    clippy::struct_field_names,
    reason = "alt_ prefix distinguishes speculative alternate-branch KV state from primary"
)]
pub(super) struct GpuAltBranchLayerState {
    pub(super) alt_emits_comp: bool,
    pub(super) alt_comp_idx: usize,
    pub(super) alt_comp_kv_bf16: Option<CudaSlice<u16>>,
    pub(super) alt_comp_kv_q: Option<CudaSlice<u8>>,
    pub(super) alt_comp_kv_s: Option<CudaSlice<u8>>,
    pub(super) alt_comp_kv_tq: Option<CudaTurboQuantKvBuffer>,
    pub(super) alt_index_k_gpu: Option<CudaSlice<u16>>,
    pub(super) alt_comp_state: Option<(Vec<f32>, Vec<f32>)>,
}

impl GpuAltBranchLayerState {
    /// Zero-allocation placeholder for steady-state follower layers whose 1-row `alt` SWA KV
    /// vector is written directly into `Dsv41CudaState::alt_tree_wkv_*[li]` inside a CUDA graph.
    #[inline]
    pub(super) const fn follower() -> Self {
        Self {
            alt_emits_comp: false,
            alt_comp_idx: 0,
            alt_comp_kv_bf16: None,
            alt_comp_kv_q: None,
            alt_comp_kv_s: None,
            alt_comp_kv_tq: None,
            alt_index_k_gpu: None,
            alt_comp_state: None,
        }
    }
}

pub(super) struct GpuAltBranchSnapshot {
    pub(super) branch_pos: usize,
    pub(super) alt_tok: u32,
    pub(super) alt_idx: usize,
    pub(super) kv_nvfp4: bool,
    pub(super) layers: Vec<GpuAltBranchLayerState>,
}

pub(super) struct GpuCacheSnapshot {
    pub(super) start_pos: usize,
    pub(super) end_pos: usize,
    /// Per local stage layer: overwritten SWA slot index for each step `t in 0..steps`.
    /// The overwritten BF16 vectors live directly on GPU in `state.win_undo_gpu[li][t * hd..]`.
    pub(super) win_undo_slots: Vec<Vec<usize>>,
    /// Per local stage layer (`is_kv_source && ratio > 1`): `(kv_state, score_state)` at every
    /// `delta in 0..=steps`.
    pub(super) comp_states: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
    pub(super) prev_dfly2_topk_idxs: BTreeMap<usize, Vec<u32>>,
    pub(super) prev_final_norm_hidden: Vec<f32>,
    pub(super) dfly2_topk_history: BTreeMap<usize, Vec<Vec<u32>>>,
    pub(super) final_norm_history: Vec<Vec<f32>>,
    pub(super) has_gpu_final_norm: bool,
    pub(super) dfly2_gpu_layers: Vec<usize>,
    pub(super) alt_branch: Option<GpuAltBranchSnapshot>,
    /// When `true`, SWA undo vectors live in `state.prev_win_undo_gpu` (archived across a
    /// chained `PipeSpec` speculative prefetch so double rollback stays 100% lossless).
    pub(super) use_prev_undo: bool,
}

/// Mutable per-sequence GPU inference state for one DeepSeek-V4.1 CUDA stage (or full model).
pub struct Dsv41CudaState {
    pub(super) stream: Arc<CudaStream>,
    pub seq_len: usize,
    pub stage_start: usize,
    pub stage_end: usize,
    pub(super) hidden_size: usize,
    pub(super) layers: Vec<GpuLayerKvState>,
    pub(super) scratch: Box<GpuScratchArena>,
    pub(super) hybrid_host: Option<HybridHostScratch>,
    /// Persistent per-layer GPU rollback undo buffers (`[undo_cap * head_dim]` BF16, plus
    /// NVFP4 nibble/scale mirrors when `kv_nvfp4 && ratio > 0`).
    pub(super) win_undo_gpu: Vec<CudaSlice<u16>>,
    pub(super) win_undo_q_gpu: Vec<CudaSlice<u8>>,
    pub(super) win_undo_s_gpu: Vec<CudaSlice<u8>>,
    pub(super) win_undo_gen: u64,
    /// Persistent per-layer 1-row GPU staging buffers for `DSparkTree` alternate-branch SWA KV
    /// vectors (`[head_dim]` BF16 + optional NVFP4 nibbles/scales), eliminating 180+ `cuMemAlloc`
    /// stalls per verify round and enabling CUDA Graph capture of tree follower layers.
    pub(super) alt_tree_wkv_gpu: Vec<CudaSlice<u16>>,
    pub(super) alt_tree_wkv_q_gpu: Vec<CudaSlice<u8>>,
    pub(super) alt_tree_wkv_s_gpu: Vec<CudaSlice<u8>>,
    /// Secondary per-layer GPU rollback undo buffers preserving the immediately preceding
    /// speculative verify snapshot across a chained `PipeSpec` Stage-0 prefetch.
    pub(super) prev_win_undo_gpu: Vec<CudaSlice<u16>>,
    pub(super) prev_win_undo_q_gpu: Vec<CudaSlice<u8>>,
    pub(super) prev_win_undo_s_gpu: Vec<CudaSlice<u8>>,
    pub(super) cuda_graph_enabled: bool,
    pub(super) graph_cache: Dsv41CudaGraphCache,
    pub engram_hash: Option<NgramHashState>,
    pub dfly2_last_topk_idxs: BTreeMap<usize, Vec<u32>>,
    /// GPU-resident last top-K compressed KV indices per tracked index layer (`(i32_buf, valid_slots)`).
    /// Unused slots contain `-1` (output of `laminar_topk_f32_i32`, zero host sync!).
    pub(super) dfly2_last_topk_idxs_gpu: BTreeMap<usize, (CudaSlice<i32>, usize)>,
    /// Previous `dfly2_last_topk_idxs_gpu` saved before verify for `delta == 0` GPU-to-GPU rollback.
    pub(super) dfly2_prev_topk_gpu: BTreeMap<usize, (CudaSlice<i32>, usize)>,
    /// Per-step `[seq_len, k_slots]` top-K history on GPU for `delta > 0` GPU-to-GPU rollback.
    pub(super) dfly2_topk_history_gpu: BTreeMap<usize, (CudaSlice<i32>, usize)>,
    pub dfly2_last_final_norm_hidden: Vec<f32>,
    /// Last post-`final_norm` hidden state `[hidden_size]` BF16 kept resident on GPU for DFly-2.
    pub(super) last_final_norm_gpu: CudaSlice<u16>,
    /// Previous `last_final_norm_gpu` saved before speculative verify for `delta == 0` rollback.
    pub(super) prev_final_norm_gpu: CudaSlice<u16>,
    /// Last accepted DSpark target tap row `[n_dspark_targets * hidden_size]` BF16 kept on GPU.
    pub(super) last_dspark_tap_gpu: CudaSlice<u16>,
    pub(super) last_snapshot: Option<GpuCacheSnapshot>,
    pub(super) prev_snapshot: Option<GpuCacheSnapshot>,
}

impl Dsv41CudaState {
    /// Returns whether CUDA Graph capture & replay is enabled on this state.
    #[must_use]
    pub const fn cuda_graph_enabled(&self) -> bool {
        self.cuda_graph_enabled
    }

    /// Enables or disables CUDA Graph capture & replay on this state (overrides
    /// `SIPHON_DSV41_CUDA_GRAPH` for A/B verification).
    pub fn set_cuda_graph_enabled(&mut self, enabled: bool) {
        self.cuda_graph_enabled = enabled;
    }

    /// Immediately drops all cached CUDA graph executables on this state.
    pub fn clear_cuda_graphs(&mut self) {
        let kgen = self.graph_cache.kernel_generation;
        let bgen = self.graph_cache.buffers_gen;
        self.graph_cache.clear(kgen, bgen);
    }

    /// Returns cumulative CUDA Graph capture & replay statistics for this state.
    #[must_use]
    pub const fn cuda_graph_stats(&self) -> Dsv41CudaGraphStats {
        self.graph_cache.stats
    }

    pub(super) fn buffers_generation(&self, swa_rope_gen: u64, compress_rope_gen: u64) -> u64 {
        let mut h = self.scratch.generation.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ self.win_undo_gen.wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ swa_rope_gen.wrapping_mul(0x94d0_49bb_1331_11eb)
            ^ compress_rope_gen.wrapping_mul(0xd6e8_feb8_6659_fd93);
        for (i, layer) in self.layers.iter().enumerate() {
            h ^= layer
                .generation
                .wrapping_add(1)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15u64.wrapping_add(i as u64));
        }
        h
    }

    pub(super) fn ensure_win_undo_cap(&mut self, steps: usize) -> Result<()> {
        let mut changed = false;
        for (li, layer) in self.layers.iter().enumerate() {
            let needed = steps * layer.head_dim;
            if needed > self.win_undo_gpu[li].len() {
                let next = needed
                    .next_power_of_two()
                    .max(self.win_undo_gpu[li].len() * 2);
                self.win_undo_gpu[li] = self.stream.alloc_zeros::<u16>(next)?;
                changed = true;
            }
            if layer.kv_nvfp4 && layer.compress_ratio > 0 {
                let need_q = steps * (layer.head_dim / 2);
                let need_s = steps * (layer.head_dim / 16);
                if need_q > self.win_undo_q_gpu[li].len() {
                    let next = need_q
                        .next_power_of_two()
                        .max(self.win_undo_q_gpu[li].len() * 2);
                    self.win_undo_q_gpu[li] = self.stream.alloc_zeros::<u8>(next)?;
                    changed = true;
                }
                if need_s > self.win_undo_s_gpu[li].len() {
                    let next = need_s
                        .next_power_of_two()
                        .max(self.win_undo_s_gpu[li].len() * 2);
                    self.win_undo_s_gpu[li] = self.stream.alloc_zeros::<u8>(next)?;
                    changed = true;
                }
            }
        }
        if changed {
            self.win_undo_gen = self.win_undo_gen.wrapping_add(1);
        }
        Ok(())
    }

    pub(super) fn archive_last_snapshot_for_chained_rollback(
        &mut self,
        start_pos: usize,
    ) -> Result<()> {
        let should_archive = self
            .last_snapshot
            .as_ref()
            .is_some_and(|prev| prev.end_pos == start_pos && !prev.use_prev_undo);
        if !should_archive {
            self.prev_snapshot = None;
            return Ok(());
        }
        let mut prev = self.last_snapshot.take().expect("checked above");
        let prev_steps = prev.end_pos.saturating_sub(prev.start_pos);
        if self.prev_win_undo_gpu.len() != self.layers.len() {
            self.prev_win_undo_gpu = self
                .layers
                .iter()
                .map(|l| {
                    self.stream
                        .alloc_zeros::<u16>(prev_steps.max(1) * l.head_dim)
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            self.prev_win_undo_q_gpu = self
                .layers
                .iter()
                .map(|l| {
                    let cap = if l.kv_nvfp4 && l.compress_ratio > 0 {
                        (prev_steps.max(1) * (l.head_dim / 2)).max(1)
                    } else {
                        1
                    };
                    self.stream.alloc_zeros::<u8>(cap)
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            self.prev_win_undo_s_gpu = self
                .layers
                .iter()
                .map(|l| {
                    let cap = if l.kv_nvfp4 && l.compress_ratio > 0 {
                        (prev_steps.max(1) * (l.head_dim / 16)).max(1)
                    } else {
                        1
                    };
                    self.stream.alloc_zeros::<u8>(cap)
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
        }
        for (li, layer) in self.layers.iter().enumerate() {
            let needed = prev_steps * layer.head_dim;
            if needed > self.prev_win_undo_gpu[li].len() {
                let next = needed
                    .next_power_of_two()
                    .max(self.prev_win_undo_gpu[li].len() * 2);
                self.prev_win_undo_gpu[li] = self.stream.alloc_zeros::<u16>(next)?;
            }
            if needed > 0 {
                self.stream.memcpy_dtod(
                    &self.win_undo_gpu[li].slice(0..needed),
                    &mut self.prev_win_undo_gpu[li].slice_mut(0..needed),
                )?;
            }
            if layer.kv_nvfp4 && layer.compress_ratio > 0 {
                let need_q = prev_steps * (layer.head_dim / 2);
                let need_s = prev_steps * (layer.head_dim / 16);
                if need_q > self.prev_win_undo_q_gpu[li].len() {
                    let next = need_q
                        .next_power_of_two()
                        .max(self.prev_win_undo_q_gpu[li].len() * 2);
                    self.prev_win_undo_q_gpu[li] = self.stream.alloc_zeros::<u8>(next)?;
                }
                if need_s > self.prev_win_undo_s_gpu[li].len() {
                    let next = need_s
                        .next_power_of_two()
                        .max(self.prev_win_undo_s_gpu[li].len() * 2);
                    self.prev_win_undo_s_gpu[li] = self.stream.alloc_zeros::<u8>(next)?;
                }
                if need_q > 0 {
                    self.stream.memcpy_dtod(
                        &self.win_undo_q_gpu[li].slice(0..need_q),
                        &mut self.prev_win_undo_q_gpu[li].slice_mut(0..need_q),
                    )?;
                    self.stream.memcpy_dtod(
                        &self.win_undo_s_gpu[li].slice(0..need_s),
                        &mut self.prev_win_undo_s_gpu[li].slice_mut(0..need_s),
                    )?;
                }
            }
        }
        prev.use_prev_undo = true;
        self.prev_snapshot = Some(prev);
        Ok(())
    }

    pub(super) fn save_prev_dfly2_topk_gpu(&mut self, layer_ids: &[usize]) -> Result<()> {
        for &layer_id in layer_ids {
            let Some((cur_buf, cur_len)) = self.dfly2_last_topk_idxs_gpu.get(&layer_id) else {
                continue;
            };
            let len = *cur_len;
            let prev = self.dfly2_prev_topk_gpu.entry(layer_id).or_insert_with(|| {
                let cap = len.max(64).next_power_of_two();
                (
                    self.stream
                        .alloc_zeros::<i32>(cap)
                        .expect("alloc dfly2 prev topk gpu"),
                    0,
                )
            });
            if len > prev.0.len() {
                prev.0 = self.stream.alloc_zeros::<i32>(len.next_power_of_two())?;
            }
            if len > 0 {
                self.stream
                    .memcpy_dtod(&cur_buf.slice(0..len), &mut prev.0.slice_mut(0..len))?;
            }
            prev.1 = len;
        }
        Ok(())
    }

    /// Returns the GPU buffer holding BF16 DSpark tap rows captured during the last forward pass.
    #[must_use]
    pub const fn dspark_taps_gpu(&self) -> &CudaSlice<u16> {
        &self.scratch.dspark_taps_gpu
    }

    #[cfg(test)]
    pub(crate) const fn last_dspark_tap_gpu(&self) -> &CudaSlice<u16> {
        &self.last_dspark_tap_gpu
    }

    /// Clears all GPU KV, Compressor, Indexer, Engram, and DFly-2 caches for a fresh sequence.
    pub fn reset(&mut self) -> Result<()> {
        self.seq_len = 0;
        for l in &mut self.layers {
            l.reset(&self.stream)?;
        }
        if let Some(ref mut eh) = self.engram_hash {
            eh.reset();
        }
        self.dfly2_last_topk_idxs.clear();
        for (_, len) in self.dfly2_last_topk_idxs_gpu.values_mut() {
            *len = 0;
        }
        for (_, len) in self.dfly2_prev_topk_gpu.values_mut() {
            *len = 0;
        }
        for (_, len) in self.dfly2_topk_history_gpu.values_mut() {
            *len = 0;
        }
        self.dfly2_last_final_norm_hidden.clear();
        self.stream.memset_zeros(&mut self.last_final_norm_gpu)?;
        self.stream.memset_zeros(&mut self.prev_final_norm_gpu)?;
        self.stream.memset_zeros(&mut self.last_dspark_tap_gpu)?;
        self.last_snapshot = None;
        self.prev_snapshot = None;
        Ok(())
    }

    /// Rewinds GPU SWA rings, compressed KV lengths, indexer K lengths, `r=2` Compressor state,
    /// Engram n-gram cursor, and DFly-2 last-token state back to `new_len` — 100% lossless and
    /// GPU-to-GPU (`memcpy_dtod`, zero host SWA downloads/uploads).
    #[expect(
        clippy::too_many_lines,
        reason = "restores GPU SWA rings, compressed/indexer lengths, r=2 compressor state, Engram cursor, and GPU DFly-2 top-K state"
    )]
    pub fn rollback_to(&mut self, new_len: usize) -> Result<()> {
        if new_len == self.seq_len {
            return Ok(());
        }
        let snap = self
            .last_snapshot
            .take()
            .ok_or_else(|| anyhow::anyhow!("rollback_to({new_len}) called without snapshot"))?;
        if !snap.use_prev_undo
            && new_len < snap.start_pos
            && self
                .prev_snapshot
                .as_ref()
                .is_some_and(|ps| ps.end_pos == snap.start_pos && new_len >= ps.start_pos)
        {
            let mid = snap.start_pos;
            self.last_snapshot = Some(snap);
            self.rollback_to(mid)?;
            return self.rollback_to(new_len);
        }
        ensure!(
            new_len >= snap.start_pos && new_len <= snap.end_pos && self.seq_len == snap.end_pos,
            "rollback_to({new_len}) outside snapshot range [{}..={}] (seq_len={})",
            snap.start_pos,
            snap.end_pos,
            self.seq_len
        );
        let delta = new_len - snap.start_pos;
        let steps = snap.end_pos - snap.start_pos;
        let (undo_bufs, undo_nibbles, undo_scales) = if snap.use_prev_undo {
            (
                &self.prev_win_undo_gpu,
                &self.prev_win_undo_q_gpu,
                &self.prev_win_undo_s_gpu,
            )
        } else {
            (
                &self.win_undo_gpu,
                &self.win_undo_q_gpu,
                &self.win_undo_s_gpu,
            )
        };

        for (li, layer) in self.layers.iter_mut().enumerate() {
            let hd = layer.head_dim;
            let has_win_nvfp4 = layer.kv_nvfp4 && layer.compress_ratio > 0;
            let half_d = hd / 2;
            let n_blk = hd / 16;
            for t in (delta..steps).rev() {
                let slot = snap.win_undo_slots[li][t];
                self.stream.memcpy_dtod(
                    &undo_bufs[li].slice(t * hd..(t + 1) * hd),
                    &mut layer.window_kv_gpu.slice_mut(slot * hd..(slot + 1) * hd),
                )?;
                if has_win_nvfp4 {
                    self.stream.memcpy_dtod(
                        &undo_nibbles[li].slice(t * half_d..(t + 1) * half_d),
                        &mut layer
                            .window_kv_q_gpu
                            .slice_mut(slot * half_d..(slot + 1) * half_d),
                    )?;
                    self.stream.memcpy_dtod(
                        &undo_scales[li].slice(t * n_blk..(t + 1) * n_blk),
                        &mut layer
                            .window_kv_s_gpu
                            .slice_mut(slot * n_blk..(slot + 1) * n_blk),
                    )?;
                }
            }
            if let Some(target_comp) = new_len.checked_div(layer.compress_ratio) {
                if layer.compress_len > target_comp {
                    layer.compress_len = target_comp;
                }
                if layer.index_k_len > target_comp {
                    layer.index_k_len = target_comp;
                }
                if !snap.comp_states[li].is_empty() {
                    let (ref kvs, ref scs) = snap.comp_states[li][delta];
                    layer.comp_kv_state.copy_from_slice(kvs);
                    layer.comp_score_state.copy_from_slice(scs);
                }
            }
        }

        if let Some(ref mut eh) = self.engram_hash {
            eh.truncate(new_len);
        }

        let d = self.hidden_size;
        if delta == 0 {
            self.dfly2_last_topk_idxs = snap.prev_dfly2_topk_idxs;
            self.dfly2_last_final_norm_hidden = snap.prev_final_norm_hidden;
            if snap.has_gpu_final_norm {
                self.stream.memcpy_dtod(
                    &self.prev_final_norm_gpu.slice(0..d),
                    &mut self.last_final_norm_gpu.slice_mut(0..d),
                )?;
            }
            for &layer_id in &snap.dfly2_gpu_layers {
                if let Some((prev_buf, prev_len)) = self.dfly2_prev_topk_gpu.get(&layer_id) {
                    let len = *prev_len;
                    if let Some((dst_buf, dst_len)) =
                        self.dfly2_last_topk_idxs_gpu.get_mut(&layer_id)
                    {
                        if len > 0 {
                            self.stream.memcpy_dtod(
                                &prev_buf.slice(0..len),
                                &mut dst_buf.slice_mut(0..len),
                            )?;
                        }
                        *dst_len = len;
                    }
                } else if let Some((_, dst_len)) = self.dfly2_last_topk_idxs_gpu.get_mut(&layer_id)
                {
                    *dst_len = 0;
                }
            }
        } else {
            self.dfly2_last_topk_idxs.clear();
            for (&layer_id, hist) in &snap.dfly2_topk_history {
                self.dfly2_last_topk_idxs
                    .insert(layer_id, hist[delta - 1].clone());
            }
            if !snap.final_norm_history.is_empty() {
                self.dfly2_last_final_norm_hidden = snap.final_norm_history[delta - 1].clone();
            }
            if snap.has_gpu_final_norm {
                self.stream.memcpy_dtod(
                    &self
                        .scratch
                        .final_norm_history_gpu
                        .slice((delta - 1) * d..delta * d),
                    &mut self.last_final_norm_gpu.slice_mut(0..d),
                )?;
            }
            for &layer_id in &snap.dfly2_gpu_layers {
                if let Some((hist_buf, k_slots)) = self.dfly2_topk_history_gpu.get(&layer_id) {
                    let ks = *k_slots;
                    if let Some((dst_buf, dst_len)) =
                        self.dfly2_last_topk_idxs_gpu.get_mut(&layer_id)
                    {
                        if ks > 0 {
                            let off = (delta - 1) * ks;
                            self.stream.memcpy_dtod(
                                &hist_buf.slice(off..off + ks),
                                &mut dst_buf.slice_mut(0..ks),
                            )?;
                        }
                        *dst_len = ks;
                    }
                }
            }
        }

        self.seq_len = new_len;
        if !snap.use_prev_undo
            && new_len == snap.start_pos
            && self
                .prev_snapshot
                .as_ref()
                .is_some_and(|ps| ps.end_pos == new_len)
        {
            self.last_snapshot = self.prev_snapshot.take();
        } else {
            self.prev_snapshot = None;
        }
        Ok(())
    }

    /// Commits the alternate branch (`alt`) from the immediately preceding single-pass 2-branch
    /// tree verification: rewinds primary tokens `>= branch_pos` cleanly via [`Self::rollback_to`],
    /// patches `alt`'s exact 1-row SWA / Compressor / Indexer / Engram / `last_final_norm_gpu`
    /// state at `branch_pos`, and advances `seq_len` to `branch_pos + 1` with ZERO extra target
    /// forward passes!
    #[expect(
        clippy::too_many_lines,
        reason = "patches SWA BF16+NVFP4 rings, compressed KV, indexer K, Engram, and final_norm for committed alt tree branch"
    )]
    pub fn commit_alt_branch(&mut self) -> Result<()> {
        let alt = self
            .last_snapshot
            .as_mut()
            .and_then(|s| s.alt_branch.take())
            .ok_or_else(|| {
                anyhow::anyhow!("commit_alt_branch called without alt_branch snapshot")
            })?;
        let has_gpu_final_norm = self
            .last_snapshot
            .as_ref()
            .is_some_and(|s| s.has_gpu_final_norm);

        self.rollback_to(alt.branch_pos)?;

        for (li, layer) in self.layers.iter_mut().enumerate() {
            let hd = layer.head_dim;
            let al = &alt.layers[li];
            let slot = alt.branch_pos % layer.window_size;
            self.stream.memcpy_dtod(
                &self.alt_tree_wkv_gpu[li].slice(0..hd),
                &mut layer.window_kv_gpu.slice_mut(slot * hd..(slot + 1) * hd),
            )?;
            if layer.kv_nvfp4 && layer.compress_ratio > 0 {
                let half_d = hd / 2;
                let n_blk = hd / 16;
                self.stream.memcpy_dtod(
                    &self.alt_tree_wkv_q_gpu[li].slice(0..half_d),
                    &mut layer
                        .window_kv_q_gpu
                        .slice_mut(slot * half_d..(slot + 1) * half_d),
                )?;
                self.stream.memcpy_dtod(
                    &self.alt_tree_wkv_s_gpu[li].slice(0..n_blk),
                    &mut layer
                        .window_kv_s_gpu
                        .slice_mut(slot * n_blk..(slot + 1) * n_blk),
                )?;
            }

            if layer.is_kv_source && layer.compress_ratio > 0 {
                if let Some((ref kvs, ref scs)) = al.alt_comp_state {
                    layer.comp_kv_state.copy_from_slice(kvs);
                    layer.comp_score_state.copy_from_slice(scs);
                }
                if al.alt_emits_comp {
                    let c_idx = al.alt_comp_idx;
                    layer.ensure_compress_cap(&self.stream, c_idx + 1)?;
                    if let (Some(dst_tq), Some(src_tq)) =
                        (layer.compress_kv_tq.as_ref(), al.alt_comp_kv_tq.as_ref())
                    {
                        super::turboquant::copy_tq_row_dtod(
                            &self.stream,
                            src_tq,
                            0,
                            dst_tq,
                            c_idx,
                        )?;
                    } else if alt.kv_nvfp4 {
                        let half_d = hd / 2;
                        let n_blk = hd / 16;
                        if let (Some(q_row), Some(s_row)) = (&al.alt_comp_kv_q, &al.alt_comp_kv_s) {
                            self.stream.memcpy_dtod(
                                &q_row.slice(0..half_d),
                                &mut layer
                                    .compress_kv_q_gpu
                                    .slice_mut(c_idx * half_d..(c_idx + 1) * half_d),
                            )?;
                            self.stream.memcpy_dtod(
                                &s_row.slice(0..n_blk),
                                &mut layer
                                    .compress_kv_s_gpu
                                    .slice_mut(c_idx * n_blk..(c_idx + 1) * n_blk),
                            )?;
                        }
                    } else if let Some(ref kv_row) = al.alt_comp_kv_bf16 {
                        self.stream.memcpy_dtod(
                            &kv_row.slice(0..hd),
                            &mut layer
                                .compress_kv_gpu
                                .slice_mut(c_idx * hd..(c_idx + 1) * hd),
                        )?;
                    }
                    layer.compress_len = c_idx + 1;
                }
            }
            if al.alt_emits_comp
                && let Some(ref ik_row) = al.alt_index_k_gpu
            {
                let c_idx = al.alt_comp_idx;
                let idx_hd = layer.index_head_dim;
                layer.ensure_index_k_cap(&self.stream, c_idx + 1)?;
                self.stream.memcpy_dtod(
                    &ik_row.slice(0..idx_hd),
                    &mut layer
                        .index_k_gpu
                        .slice_mut(c_idx * idx_hd..(c_idx + 1) * idx_hd),
                )?;
                layer.index_k_len = c_idx + 1;
            }
        }

        if let Some(ref mut eh) = self.engram_hash {
            let _ = eh.hash_tokens(&[alt.alt_tok], alt.branch_pos, None)?;
        }

        if has_gpu_final_norm {
            let d = self.hidden_size;
            self.stream.memcpy_dtod(
                &self
                    .scratch
                    .final_norm_history_gpu
                    .slice(alt.alt_idx * d..(alt.alt_idx + 1) * d),
                &mut self.last_final_norm_gpu.slice_mut(0..d),
            )?;
        }

        self.seq_len = alt.branch_pos + 1;
        Ok(())
    }

    /// Bytes currently allocated on GPU for KV, Compressor, Indexer, and SWA undo buffers.
    #[must_use]
    pub fn gpu_kv_bytes(&self) -> u64 {
        let layer_kv: u64 = self.layers.iter().map(GpuLayerKvState::gpu_bytes).sum();
        let undo: u64 = self
            .win_undo_gpu
            .iter()
            .map(|b| (b.len() * size_of::<u16>()) as u64)
            .sum::<u64>()
            + self
                .win_undo_q_gpu
                .iter()
                .chain(&self.win_undo_s_gpu)
                .map(|b| b.len() as u64)
                .sum::<u64>();
        layer_kv + undo
    }

    /// Bytes currently allocated on GPU for persistent scratch & drafter-tap buffers.
    #[must_use]
    pub fn gpu_scratch_bytes(&self) -> u64 {
        let extra = ((self.last_final_norm_gpu.len()
            + self.prev_final_norm_gpu.len()
            + self.last_dspark_tap_gpu.len())
            * size_of::<u16>()) as u64;
        let topk_hist: u64 = self
            .dfly2_last_topk_idxs_gpu
            .values()
            .chain(self.dfly2_prev_topk_gpu.values())
            .chain(self.dfly2_topk_history_gpu.values())
            .map(|(b, _)| (b.len() * size_of::<i32>()) as u64)
            .sum();
        self.scratch.gpu_bytes() + extra + topk_hist
    }

    /// Returns `true` if `new_len` can be rolled back in place using the last-step GPU undo buffer.
    #[must_use]
    pub(crate) fn can_rollback_to(&self, new_len: usize) -> bool {
        new_len == self.seq_len
            || self.last_snapshot.as_ref().is_some_and(|s| {
                new_len >= s.start_pos && new_len <= s.end_pos && self.seq_len == s.end_pos
            })
    }

    /// Captures a complete host-RAM snapshot of all CUDA KV rings, compressed KV, indexer K,
    /// `r>1` compressor partial state, and Engram hash cursor for exact prefix-cache reuse.
    pub(crate) fn capture_host_snapshot(&self) -> Result<Dsv41CudaHostSnapshot> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            ensure!(
                l.compress_kv_tq.is_none(),
                "host prefix snapshots are not yet supported with TurboQuant KV compression"
            );
            let window_kv = self.stream.clone_dtoh(&l.window_kv_gpu)?;
            let (window_kv_q, window_kv_s) = if l.kv_nvfp4 && l.compress_ratio > 0 {
                (
                    self.stream.clone_dtoh(&l.window_kv_q_gpu)?,
                    self.stream.clone_dtoh(&l.window_kv_s_gpu)?,
                )
            } else {
                (Vec::new(), Vec::new())
            };
            let (compress_kv, compress_kv_q, compress_kv_s) = if l.compress_len == 0 {
                (Vec::new(), Vec::new(), Vec::new())
            } else if l.kv_nvfp4 {
                let qn = l.compress_len * (l.head_dim / 2);
                let sn = l.compress_len * (l.head_dim / 16);
                (
                    Vec::new(),
                    self.stream.clone_dtoh(&l.compress_kv_q_gpu.slice(0..qn))?,
                    self.stream.clone_dtoh(&l.compress_kv_s_gpu.slice(0..sn))?,
                )
            } else {
                let n = l.compress_len * l.head_dim;
                (
                    self.stream.clone_dtoh(&l.compress_kv_gpu.slice(0..n))?,
                    Vec::new(),
                    Vec::new(),
                )
            };
            let index_k = if l.index_k_len == 0 {
                Vec::new()
            } else {
                let n = l.index_k_len * l.index_head_dim;
                self.stream.clone_dtoh(&l.index_k_gpu.slice(0..n))?
            };
            layers.push(CudaLayerHostSnapshot {
                window_kv,
                window_kv_q,
                window_kv_s,
                compress_kv,
                compress_kv_q,
                compress_kv_s,
                compress_len: l.compress_len,
                index_k,
                index_k_len: l.index_k_len,
                comp_kv_state: l.comp_kv_state.clone(),
                comp_score_state: l.comp_score_state.clone(),
            });
        }
        Ok(Dsv41CudaHostSnapshot {
            seq_len: self.seq_len,
            layers,
            engram_hash: self.engram_hash.clone(),
        })
    }

    /// Restores a previously captured [`Dsv41CudaHostSnapshot`] bit-exactly onto CUDA VRAM.
    pub(crate) fn restore_host_snapshot(&mut self, snap: &Dsv41CudaHostSnapshot) -> Result<()> {
        ensure!(
            snap.layers.len() == self.layers.len(),
            "CUDA snapshot layer count {} != state layer count {}",
            snap.layers.len(),
            self.layers.len()
        );
        self.clear_cuda_graphs();
        for (l, sl) in self.layers.iter_mut().zip(&snap.layers) {
            self.stream
                .memcpy_htod(&sl.window_kv, &mut l.window_kv_gpu)?;
            if l.kv_nvfp4 && l.compress_ratio > 0 {
                self.stream
                    .memcpy_htod(&sl.window_kv_q, &mut l.window_kv_q_gpu)?;
                self.stream
                    .memcpy_htod(&sl.window_kv_s, &mut l.window_kv_s_gpu)?;
            }
            l.ensure_compress_cap(&self.stream, sl.compress_len)?;
            if sl.compress_len > 0 {
                if l.kv_nvfp4 {
                    self.stream.memcpy_htod(
                        &sl.compress_kv_q,
                        &mut l.compress_kv_q_gpu.slice_mut(0..sl.compress_kv_q.len()),
                    )?;
                    self.stream.memcpy_htod(
                        &sl.compress_kv_s,
                        &mut l.compress_kv_s_gpu.slice_mut(0..sl.compress_kv_s.len()),
                    )?;
                } else {
                    self.stream.memcpy_htod(
                        &sl.compress_kv,
                        &mut l.compress_kv_gpu.slice_mut(0..sl.compress_kv.len()),
                    )?;
                }
            }
            l.compress_len = sl.compress_len;
            l.ensure_index_k_cap(&self.stream, sl.index_k_len)?;
            if sl.index_k_len > 0 {
                self.stream.memcpy_htod(
                    &sl.index_k,
                    &mut l.index_k_gpu.slice_mut(0..sl.index_k.len()),
                )?;
            }
            l.index_k_len = sl.index_k_len;
            l.comp_kv_state.clone_from(&sl.comp_kv_state);
            l.comp_score_state.clone_from(&sl.comp_score_state);
        }
        self.engram_hash.clone_from(&snap.engram_hash);
        self.seq_len = snap.seq_len;
        self.last_snapshot = None;
        self.prev_snapshot = None;
        Ok(())
    }
}

/// Host-RAM prefix snapshot for [`Dsv41CudaState`] (SWA rings, compressed KV, indexer K,
/// `r>1` compressor partial state, and Engram cursor).
#[derive(Clone)]
pub(crate) struct Dsv41CudaHostSnapshot {
    pub(crate) seq_len: usize,
    layers: Vec<CudaLayerHostSnapshot>,
    engram_hash: Option<NgramHashState>,
}

#[derive(Clone)]
struct CudaLayerHostSnapshot {
    window_kv: Vec<u16>,
    window_kv_q: Vec<u8>,
    window_kv_s: Vec<u8>,
    compress_kv: Vec<u16>,
    compress_kv_q: Vec<u8>,
    compress_kv_s: Vec<u8>,
    compress_len: usize,
    index_k: Vec<u16>,
    index_k_len: usize,
    comp_kv_state: Vec<f32>,
    comp_score_state: Vec<f32>,
}
