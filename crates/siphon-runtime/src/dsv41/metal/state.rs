//! Persistent Metal scratch arena, per-layer KV/SWA ring state, and lossless rollback snapshots.

use anyhow::{Result, ensure};

use super::kernels::MetalMoeCsrScratch;
use crate::dosa_indexer::metal::MetalDosaScratch;
use crate::dsv41::Dsv41Config;
use crate::engram::NgramHashState;
use crate::metal::device::{MetalBuffer, MetalDevice};

/// Grows a long-context Metal cache capacity exponentially up to `65_536` entries and then in
/// linear `65_536`-entry chunks so crossing `512K -> 512K+1` never doubles into a `1M` cliff.
#[inline]
pub(super) fn grow_cap_chunked(cur_cap: usize, needed: usize) -> usize {
    const LINEAR_CHUNK: usize = 65_536;
    if needed <= cur_cap {
        return cur_cap;
    }
    if needed <= LINEAR_CHUNK {
        needed.next_power_of_two().max(cur_cap * 2).max(256)
    } else {
        needed.div_ceil(LINEAR_CHUNK) * LINEAR_CHUNK
    }
}

/// Per-layer Metal KV, SWA ring, Compressor, and Indexer cache state.
pub(super) struct MetalLayerKvState {
    pub(super) head_dim: usize,
    pub(super) compress_ratio: usize,
    pub(super) is_kv_source: bool,
    pub(super) kv_nvfp4: bool,
    pub(super) index_k_i8: bool,
    pub(super) window_kv: MetalBuffer,
    pub(super) window_kv_q: MetalBuffer,
    pub(super) window_kv_s: MetalBuffer,
    pub(super) compress_kv: MetalBuffer,
    pub(super) compress_kv_q: MetalBuffer,
    pub(super) compress_kv_s: MetalBuffer,
    pub(super) compress_cap: usize,
    pub(super) compress_len: usize,
    pub(super) index_k: MetalBuffer,
    pub(super) index_k_s: MetalBuffer,
    pub(super) index_head_dim: usize,
    pub(super) index_k_cap: usize,
    pub(super) index_k_len: usize,
    pub(super) comp_kv_state_gpu: Option<MetalBuffer>,
    pub(super) comp_score_state_gpu: Option<MetalBuffer>,
}

impl MetalLayerKvState {
    pub(super) fn new(
        dev: &MetalDevice,
        cfg: &Dsv41Config,
        layer_id: usize,
        kv_nvfp4: bool,
        index_k_i8: bool,
    ) -> Result<Self> {
        let win = cfg.sliding_window.max(1);
        let hd = cfg.head_dim;
        let ratio = cfg.compress_ratio(layer_id);
        let is_kv_source = cfg.is_kv_source(layer_id);
        let is_idx_source = cfg.is_index_source(layer_id);
        let idx_hd = cfg.index_head_dim.max(1);
        let index_k_i8 = index_k_i8 && idx_hd == 128;
        let init_comp = if is_kv_source && ratio > 0 { 256 } else { 0 };
        let init_idx = if is_kv_source || is_idx_source {
            256
        } else {
            0
        };

        let compress_kv = if init_comp > 0 && !kv_nvfp4 {
            dev.alloc_buffer(init_comp * hd * size_of::<u16>())?
        } else {
            dev.alloc_buffer(16)?
        };
        let compress_kv_q = if init_comp > 0 && kv_nvfp4 {
            dev.alloc_buffer(init_comp * (hd / 2))?
        } else {
            dev.alloc_buffer(16)?
        };
        let compress_kv_s = if init_comp > 0 && kv_nvfp4 {
            dev.alloc_buffer(init_comp * (hd / 16))?
        } else {
            dev.alloc_buffer(16)?
        };
        let index_k = if init_idx > 0 {
            let row_b = if index_k_i8 {
                idx_hd
            } else {
                idx_hd * size_of::<u16>()
            };
            dev.alloc_buffer(init_idx * row_b)?
        } else {
            dev.alloc_buffer(16)?
        };
        let index_k_s = if init_idx > 0 && index_k_i8 {
            dev.alloc_buffer(init_idx * size_of::<u16>())?
        } else {
            dev.alloc_buffer(16)?
        };

        let (comp_kv_state_gpu, comp_score_state_gpu) = if is_kv_source && ratio > 1 {
            let bytes = ratio * hd * size_of::<f32>();
            let mut kv_buf = dev.alloc_buffer(bytes)?;
            let mut sc_buf = dev.alloc_buffer(bytes)?;
            kv_buf.zero();
            sc_buf.zero();
            (Some(kv_buf), Some(sc_buf))
        } else {
            (None, None)
        };

        let use_swa_nvfp4 = kv_nvfp4 && ratio > 0;
        let window_kv = if use_swa_nvfp4 {
            dev.alloc_buffer(16)?
        } else {
            dev.alloc_buffer(win * hd * size_of::<u16>())?
        };
        let window_kv_q = if use_swa_nvfp4 {
            dev.alloc_buffer(win * (hd / 2))?
        } else {
            dev.alloc_buffer(16)?
        };
        let window_kv_s = if use_swa_nvfp4 {
            dev.alloc_buffer(win * (hd / 16))?
        } else {
            dev.alloc_buffer(16)?
        };

        Ok(Self {
            head_dim: hd,
            compress_ratio: ratio,
            is_kv_source,
            kv_nvfp4,
            index_k_i8,
            window_kv,
            window_kv_q,
            window_kv_s,
            compress_kv,
            compress_kv_q,
            compress_kv_s,
            compress_cap: init_comp,
            compress_len: 0,
            index_k,
            index_k_s,
            index_head_dim: idx_hd,
            index_k_cap: init_idx,
            index_k_len: 0,
            comp_kv_state_gpu,
            comp_score_state_gpu,
        })
    }

    pub(super) fn ensure_compress_cap(&mut self, dev: &MetalDevice, needed: usize) -> Result<()> {
        if needed <= self.compress_cap {
            return Ok(());
        }
        let next = grow_cap_chunked(self.compress_cap, needed);
        let hd = self.head_dim;
        if self.kv_nvfp4 {
            let half_d = hd / 2;
            let n_blk = hd / 16;
            let mut new_q = dev.alloc_buffer(next * half_d)?;
            let mut new_s = dev.alloc_buffer(next * n_blk)?;
            if self.compress_len > 0 {
                let qb = self.compress_len * half_d;
                let sb = self.compress_len * n_blk;
                new_q.as_bytes_mut()[..qb].copy_from_slice(&self.compress_kv_q.as_bytes()[..qb]);
                new_s.as_bytes_mut()[..sb].copy_from_slice(&self.compress_kv_s.as_bytes()[..sb]);
            }
            self.compress_kv_q = new_q;
            self.compress_kv_s = new_s;
        } else {
            let mut new_kv = dev.alloc_buffer(next * hd * size_of::<u16>())?;
            if self.compress_len > 0 {
                let nb = self.compress_len * hd * size_of::<u16>();
                new_kv.as_bytes_mut()[..nb].copy_from_slice(&self.compress_kv.as_bytes()[..nb]);
            }
            self.compress_kv = new_kv;
        }
        self.compress_cap = next;
        Ok(())
    }

    pub(super) fn ensure_index_k_cap(&mut self, dev: &MetalDevice, needed: usize) -> Result<()> {
        if needed <= self.index_k_cap {
            return Ok(());
        }
        let next = grow_cap_chunked(self.index_k_cap, needed);
        if self.index_k_i8 {
            let row_bytes = self.index_head_dim;
            let mut new_ik = dev.alloc_buffer(next * row_bytes)?;
            let mut new_scales = dev.alloc_buffer(next * size_of::<u16>())?;
            if self.index_k_len > 0 {
                let nb = self.index_k_len * row_bytes;
                let sb = self.index_k_len * size_of::<u16>();
                new_ik.as_bytes_mut()[..nb].copy_from_slice(&self.index_k.as_bytes()[..nb]);
                new_scales.as_bytes_mut()[..sb].copy_from_slice(&self.index_k_s.as_bytes()[..sb]);
            }
            self.index_k = new_ik;
            self.index_k_s = new_scales;
        } else {
            let row_bytes = self.index_head_dim * size_of::<u16>();
            let mut new_ik = dev.alloc_buffer(next * row_bytes)?;
            if self.index_k_len > 0 {
                let nb = self.index_k_len * row_bytes;
                new_ik.as_bytes_mut()[..nb].copy_from_slice(&self.index_k.as_bytes()[..nb]);
            }
            self.index_k = new_ik;
        }
        self.index_k_cap = next;
        Ok(())
    }

    pub(super) fn reset(&mut self) {
        self.window_kv.zero();
        self.window_kv_q.zero();
        self.window_kv_s.zero();
        self.compress_len = 0;
        self.index_k_len = 0;
        if let Some(ref mut b) = self.comp_kv_state_gpu {
            b.zero();
        }
        if let Some(ref mut b) = self.comp_score_state_gpu {
            b.zero();
        }
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        let comp = if self.compress_cap == 0 {
            0
        } else if self.kv_nvfp4 {
            self.compress_kv_q.len() + self.compress_kv_s.len()
        } else {
            self.compress_kv.len()
        };
        let idx = if self.index_k_cap == 0 {
            0
        } else if self.index_k_i8 {
            self.index_k.len() + self.index_k_s.len()
        } else {
            self.index_k.len()
        };
        let comp_ring = self.comp_kv_state_gpu.as_ref().map_or(0, MetalBuffer::len)
            + self
                .comp_score_state_gpu
                .as_ref()
                .map_or(0, MetalBuffer::len);
        let swa = if self.kv_nvfp4 && self.compress_ratio > 0 {
            self.window_kv_q.len() + self.window_kv_s.len()
        } else {
            self.window_kv.len()
        };
        (swa + comp + idx + comp_ring) as u64
    }
}

/// Pre-allocated persistent Metal scratch arena owned by [`Dsv41MetalState`].
pub(super) struct MetalScratchArena {
    pub(super) cap_seq: usize,
    pub(super) tok_ids: MetalBuffer,
    pub(super) pos_ids: MetalBuffer,
    pub(super) cpos: MetalBuffer,
    pub(super) h: MetalBuffer,
    pub(super) h_alt: MetalBuffer,
    pub(super) h_normed: MetalBuffer,
    pub(super) pre_mix: MetalBuffer,
    pub(super) mixes_bf16: MetalBuffer,
    pub(super) mixes_f32: MetalBuffer,
    pub(super) attn_pre: MetalBuffer,
    pub(super) attn_post: MetalBuffer,
    pub(super) attn_comb: MetalBuffer,
    pub(super) ffn_pre: MetalBuffer,
    pub(super) ffn_post: MetalBuffer,
    pub(super) ffn_comb: MetalBuffer,
    pub(super) pre_collapsed: MetalBuffer,
    pub(super) x_in: MetalBuffer,
    pub(super) sub_out: MetalBuffer,
    pub(super) qr_raw: MetalBuffer,
    pub(super) qr: MetalBuffer,
    pub(super) q: MetalBuffer,
    pub(super) wkv_raw: MetalBuffer,
    pub(super) wkv_normed: MetalBuffer,
    pub(super) attn_o: MetalBuffer,
    pub(super) wo_proj: MetalBuffer,
    pub(super) wo_g_in: MetalBuffer,
    pub(super) wo_g_out: MetalBuffer,
    pub(super) comp_raw: MetalBuffer,
    pub(super) comp_normed: MetalBuffer,
    pub(super) comp_sc_all: MetalBuffer,
    pub(super) idx_k_raw: MetalBuffer,
    pub(super) idx_k_normed: MetalBuffer,
    pub(super) idx_q: MetalBuffer,
    pub(super) idx_w_bf16: MetalBuffer,
    pub(super) idx_w_f32: MetalBuffer,
    pub(super) scores: MetalBuffer,
    pub(super) active_topk: MetalBuffer,
    pub(super) cand_block_scores: MetalBuffer,
    pub(super) cand_topk_blocks: MetalBuffer,
    pub(super) cand_mask: MetalBuffer,
    pub(super) kv_cat: MetalBuffer,
    pub(super) kv_cat_q: MetalBuffer,
    pub(super) kv_cat_s: MetalBuffer,
    pub(super) topk_idxs: MetalBuffer,
    pub(super) win_step: MetalBuffer,
    pub(super) win_step_q: MetalBuffer,
    pub(super) win_step_s: MetalBuffer,
    pub(super) eng_in: MetalBuffer,
    pub(super) eng_key: MetalBuffer,
    pub(super) eng_val: MetalBuffer,
    pub(super) router_logits_bf16: MetalBuffer,
    pub(super) router_logits_f32: MetalBuffer,
    pub(super) topk_ids: MetalBuffer,
    pub(super) topk_weights: MetalBuffer,
    pub(super) csr: MetalMoeCsrScratch,
    pub(super) moe_hidden: MetalBuffer,
    pub(super) sh_gate: MetalBuffer,
    pub(super) sh_up: MetalBuffer,
    pub(super) sh_act: MetalBuffer,
    pub(super) sh_out: MetalBuffer,
    pub(super) logits_bf16: MetalBuffer,
    pub(super) logits_f32: MetalBuffer,
    pub(super) argmax_ids: MetalBuffer,
    pub(super) dspark_taps: MetalBuffer,
    pub(super) dosa: MetalDosaScratch,
    pub(super) max_engram_in: usize,
    pub(super) n_engram_layers: usize,
}

impl MetalScratchArena {
    #[expect(
        clippy::too_many_lines,
        reason = "allocates all persistent Metal scratch buffers for DeepSeek-V4.1 in one constructor"
    )]
    pub(super) fn new(
        dev: &MetalDevice,
        cfg: &Dsv41Config,
        max_engram_in: usize,
        n_engram_layers: usize,
        initial_seq: usize,
    ) -> Result<Self> {
        let cap_seq = initial_seq.max(1);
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
        // Keep initial `kv_cat*` small (`win + cap_seq` rows) and let `ensure_kv_cat` /
        // `ensure_kv_cat_nvfp4` lazily grow ONLY the active precision path to the actual
        // compressed KV length (saves ~1 GiB of unused BF16 `kv_cat` scratch at `T = 256..512`).
        let init_kv_rows = (win + cap_seq).max(1);

        Ok(Self {
            cap_seq,
            tok_ids: dev.alloc_buffer(cap_seq * size_of::<u32>())?,
            pos_ids: dev.alloc_buffer(cap_seq * size_of::<u32>())?,
            cpos: dev.alloc_buffer(cap_seq * size_of::<u32>())?,
            h: dev.alloc_buffer(cap_seq * hc * d * size_of::<u16>())?,
            h_alt: dev.alloc_buffer(cap_seq * hc * d * size_of::<u16>())?,
            h_normed: dev.alloc_buffer(cap_seq * hc * d * size_of::<u16>())?,
            pre_mix: dev.alloc_buffer(cap_seq * hc * size_of::<f32>())?,
            mixes_bf16: dev.alloc_buffer(cap_seq * mix_hc * size_of::<u16>())?,
            mixes_f32: dev.alloc_buffer(cap_seq * (mix_hc + 1) * 4 * size_of::<f32>())?,
            attn_pre: dev.alloc_buffer(cap_seq * hc * size_of::<f32>())?,
            attn_post: dev.alloc_buffer(cap_seq * hc * size_of::<f32>())?,
            attn_comb: dev.alloc_buffer(cap_seq * hc * hc * size_of::<f32>())?,
            ffn_pre: dev.alloc_buffer(cap_seq * hc * size_of::<f32>())?,
            ffn_post: dev.alloc_buffer(cap_seq * hc * size_of::<f32>())?,
            ffn_comb: dev.alloc_buffer(cap_seq * hc * hc * size_of::<f32>())?,
            pre_collapsed: dev.alloc_buffer(cap_seq * d * size_of::<u16>())?,
            x_in: dev.alloc_buffer(cap_seq * d * size_of::<u16>())?,
            sub_out: dev.alloc_buffer(cap_seq * d * size_of::<u16>())?,
            qr_raw: dev.alloc_buffer(cap_seq * cfg.q_lora_rank * size_of::<u16>())?,
            qr: dev.alloc_buffer(cap_seq * cfg.q_lora_rank * size_of::<u16>())?,
            q: dev.alloc_buffer(cap_seq * nh * hd * size_of::<u16>())?,
            wkv_raw: dev.alloc_buffer(cap_seq * hd * size_of::<u16>())?,
            wkv_normed: dev.alloc_buffer(cap_seq * hd * size_of::<u16>())?,
            attn_o: dev.alloc_buffer(cap_seq * nh * hd * size_of::<u16>())?,
            wo_proj: dev
                .alloc_buffer(cap_seq * cfg.o_groups * cfg.o_lora_rank * size_of::<u16>())?,
            wo_g_in: dev.alloc_buffer(cap_seq * group_in * size_of::<u16>())?,
            wo_g_out: dev.alloc_buffer(cap_seq * cfg.o_lora_rank * size_of::<u16>())?,
            comp_raw: dev.alloc_buffer(cap_seq * hd * size_of::<u16>())?,
            comp_normed: dev.alloc_buffer(cap_seq * hd * size_of::<u16>())?,
            comp_sc_all: dev.alloc_buffer(cap_seq * hd * size_of::<u16>())?,
            idx_k_raw: dev.alloc_buffer(cap_seq * idx_hd * size_of::<u16>())?,
            idx_k_normed: dev.alloc_buffer(cap_seq * idx_hd * size_of::<u16>())?,
            idx_q: dev.alloc_buffer(cap_seq * idx_nh * idx_hd * size_of::<u16>())?,
            idx_w_bf16: dev.alloc_buffer(cap_seq * idx_nh * size_of::<u16>())?,
            idx_w_f32: dev.alloc_buffer(cap_seq * idx_nh * size_of::<f32>())?,
            scores: dev.alloc_buffer((cap_seq * 256).max(1) * size_of::<f32>())?,
            active_topk: dev.alloc_buffer((cap_seq * cfg.index_topk).max(1) * size_of::<i32>())?,
            cand_block_scores: dev.alloc_buffer((cap_seq * 64).max(1) * size_of::<f32>())?,
            cand_topk_blocks: dev.alloc_buffer((cap_seq * 64).max(1) * size_of::<i32>())?,
            cand_mask: dev.alloc_buffer((cap_seq * 64).max(1))?,
            kv_cat: dev.alloc_buffer(init_kv_rows * hd * size_of::<u16>())?,
            kv_cat_q: dev.alloc_buffer((init_kv_rows * (hd / 2)).max(16))?,
            kv_cat_s: dev.alloc_buffer((init_kv_rows * (hd / 16)).max(16))?,
            topk_idxs: dev
                .alloc_buffer(cap_seq * (win + cfg.index_topk).max(1) * size_of::<i32>())?,
            win_step: dev.alloc_buffer(win * hd * size_of::<u16>())?,
            win_step_q: dev.alloc_buffer((win * (hd / 2)).max(16))?,
            win_step_s: dev.alloc_buffer((win * (hd / 16)).max(16))?,
            eng_in: dev.alloc_buffer(
                (n_engram_layers.max(1) * cap_seq * max_engram_in).max(1) * size_of::<u16>(),
            )?,
            eng_key: dev.alloc_buffer(if max_engram_in > 0 {
                cap_seq * hc * d * size_of::<u16>()
            } else {
                16
            })?,
            eng_val: dev.alloc_buffer(if max_engram_in > 0 {
                cap_seq * d * size_of::<u16>()
            } else {
                16
            })?,
            router_logits_bf16: dev.alloc_buffer(cap_seq * max_exp * size_of::<u16>())?,
            router_logits_f32: dev.alloc_buffer(cap_seq * max_exp * size_of::<f32>())?,
            topk_ids: dev.alloc_buffer(cap_seq * max_topk * size_of::<u32>())?,
            topk_weights: dev.alloc_buffer(cap_seq * max_topk * size_of::<f32>())?,
            csr: MetalMoeCsrScratch::new(dev, cap_seq, max_topk, d, inter)?,
            moe_hidden: dev.alloc_buffer(cap_seq * max_topk * inter * size_of::<u16>())?,
            sh_gate: dev.alloc_buffer(cap_seq * inter * size_of::<u16>())?,
            sh_up: dev.alloc_buffer(cap_seq * inter * size_of::<u16>())?,
            sh_act: dev.alloc_buffer(cap_seq * inter * size_of::<u16>())?,
            sh_out: dev.alloc_buffer(cap_seq * d * size_of::<u16>())?,
            logits_bf16: dev.alloc_buffer(cap_seq.min(16) * cfg.vocab_size * size_of::<u16>())?,
            logits_f32: dev.alloc_buffer(cap_seq.min(16) * cfg.vocab_size * size_of::<f32>())?,
            argmax_ids: dev.alloc_buffer(cap_seq * size_of::<u32>())?,
            dspark_taps: dev
                .alloc_buffer((cap_seq * n_dspark_targets * d).max(1) * size_of::<u16>())?,
            dosa: MetalDosaScratch::empty(dev)?,
            max_engram_in,
            n_engram_layers,
        })
    }

    pub(super) fn ensure_seq_len(
        &mut self,
        dev: &MetalDevice,
        cfg: &Dsv41Config,
        seq_len: usize,
    ) -> Result<()> {
        if seq_len <= self.cap_seq {
            return Ok(());
        }
        let next = seq_len.next_power_of_two().max(self.cap_seq * 2);
        *self = Self::new(dev, cfg, self.max_engram_in, self.n_engram_layers, next)?;
        Ok(())
    }

    pub(super) fn ensure_scores(&mut self, dev: &MetalDevice, needed_elems: usize) -> Result<()> {
        let needed_bytes = needed_elems * size_of::<f32>();
        if needed_bytes > self.scores.len() {
            self.scores = dev.alloc_buffer(needed_bytes.next_power_of_two())?;
        }
        Ok(())
    }

    pub(super) fn ensure_cand_buffers(
        &mut self,
        dev: &MetalDevice,
        block_scores_elems: usize,
        topk_elems: usize,
    ) -> Result<()> {
        let bs_bytes = block_scores_elems * size_of::<f32>();
        if bs_bytes > self.cand_block_scores.len() {
            self.cand_block_scores = dev.alloc_buffer(bs_bytes.next_power_of_two())?;
        }
        let tk_bytes = topk_elems * size_of::<i32>();
        if tk_bytes > self.cand_topk_blocks.len() {
            self.cand_topk_blocks = dev.alloc_buffer(tk_bytes.next_power_of_two())?;
        }
        if block_scores_elems > self.cand_mask.len() {
            self.cand_mask = dev.alloc_buffer(block_scores_elems.next_power_of_two())?;
        }
        Ok(())
    }

    pub(super) fn ensure_kv_cat(&mut self, dev: &MetalDevice, needed_u16: usize) -> Result<()> {
        let bytes = needed_u16 * size_of::<u16>();
        if bytes > self.kv_cat.len() {
            self.kv_cat = dev.alloc_buffer(bytes.next_power_of_two())?;
        }
        Ok(())
    }

    pub(super) fn ensure_kv_cat_nvfp4(
        &mut self,
        dev: &MetalDevice,
        rows: usize,
        head_dim: usize,
    ) -> Result<()> {
        let q_bytes = rows * (head_dim / 2);
        let s_bytes = rows * (head_dim / 16);
        if q_bytes > self.kv_cat_q.len() {
            self.kv_cat_q = dev.alloc_buffer(q_bytes.next_power_of_two())?;
        }
        if s_bytes > self.kv_cat_s.len() {
            self.kv_cat_s = dev.alloc_buffer(s_bytes.next_power_of_two())?;
        }
        Ok(())
    }

    pub(super) fn ensure_topk_idxs(&mut self, dev: &MetalDevice, needed_i32: usize) -> Result<()> {
        let bytes = needed_i32 * size_of::<i32>();
        if bytes > self.topk_idxs.len() {
            self.topk_idxs = dev.alloc_buffer(bytes.next_power_of_two())?;
        }
        Ok(())
    }

    pub(super) fn ensure_logits(&mut self, dev: &MetalDevice, needed_elems: usize) -> Result<()> {
        let b16 = needed_elems * size_of::<u16>();
        let f32b = needed_elems * size_of::<f32>();
        if b16 > self.logits_bf16.len() {
            self.logits_bf16 = dev.alloc_buffer(b16.next_power_of_two())?;
        }
        if f32b > self.logits_f32.len() {
            self.logits_f32 = dev.alloc_buffer(f32b.next_power_of_two())?;
        }
        Ok(())
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        (self.tok_ids.len()
            + self.pos_ids.len()
            + self.cpos.len()
            + self.h.len()
            + self.h_alt.len()
            + self.h_normed.len()
            + self.pre_mix.len()
            + self.mixes_bf16.len()
            + self.mixes_f32.len()
            + self.attn_pre.len()
            + self.attn_post.len()
            + self.attn_comb.len()
            + self.ffn_pre.len()
            + self.ffn_post.len()
            + self.ffn_comb.len()
            + self.pre_collapsed.len()
            + self.x_in.len()
            + self.sub_out.len()
            + self.qr_raw.len()
            + self.qr.len()
            + self.q.len()
            + self.wkv_raw.len()
            + self.wkv_normed.len()
            + self.attn_o.len()
            + self.wo_proj.len()
            + self.wo_g_in.len()
            + self.wo_g_out.len()
            + self.comp_raw.len()
            + self.comp_normed.len()
            + self.comp_sc_all.len()
            + self.idx_k_raw.len()
            + self.idx_k_normed.len()
            + self.idx_q.len()
            + self.idx_w_bf16.len()
            + self.idx_w_f32.len()
            + self.scores.len()
            + self.active_topk.len()
            + self.cand_block_scores.len()
            + self.cand_topk_blocks.len()
            + self.cand_mask.len()
            + self.kv_cat.len()
            + self.kv_cat_q.len()
            + self.kv_cat_s.len()
            + self.topk_idxs.len()
            + self.win_step.len()
            + self.win_step_q.len()
            + self.win_step_s.len()
            + self.eng_in.len()
            + self.eng_key.len()
            + self.eng_val.len()
            + self.router_logits_bf16.len()
            + self.router_logits_f32.len()
            + self.topk_ids.len()
            + self.topk_weights.len()
            + self.moe_hidden.len()
            + self.sh_gate.len()
            + self.sh_up.len()
            + self.sh_act.len()
            + self.sh_out.len()
            + self.logits_bf16.len()
            + self.logits_f32.len()
            + self.argmax_ids.len()
            + self.dspark_taps.len()) as u64
            + self.csr.gpu_bytes()
    }
}

pub(super) struct MetalCacheSnapshot {
    pub(super) start_pos: usize,
    pub(super) end_pos: usize,
    pub(super) win_undo_slots: Vec<Vec<usize>>,
}

/// Mutable per-sequence Metal inference state for one DeepSeek-V4.1 stage (or full model).
pub struct Dsv41MetalState {
    pub seq_len: usize,
    pub stage_start: usize,
    pub stage_end: usize,
    pub(super) layers: Vec<MetalLayerKvState>,
    pub(super) scratch: Box<MetalScratchArena>,
    pub(super) win_undo: Vec<MetalBuffer>,
    pub(super) win_undo_q: Vec<MetalBuffer>,
    pub(super) win_undo_s: Vec<MetalBuffer>,
    pub(super) comp_kv_undo: Vec<Option<MetalBuffer>>,
    pub(super) comp_score_undo: Vec<Option<MetalBuffer>>,
    pub engram_hash: Option<NgramHashState>,
    /// Last accepted DSpark target tap row `[n_dspark_targets * hidden_size]` BF16 on Metal.
    pub(super) last_dspark_tap: MetalBuffer,
    pub(super) last_snapshot: Option<MetalCacheSnapshot>,
}

impl Dsv41MetalState {
    pub(super) fn ensure_win_undo_cap(&mut self, dev: &MetalDevice, steps: usize) -> Result<()> {
        for (li, layer) in self.layers.iter().enumerate() {
            if layer.kv_nvfp4 && layer.compress_ratio > 0 {
                let q_need = steps * (layer.head_dim / 2);
                let s_need = steps * (layer.head_dim / 16);
                if q_need > self.win_undo_q[li].len() {
                    self.win_undo_q[li] = dev.alloc_buffer(q_need.next_power_of_two())?;
                }
                if s_need > self.win_undo_s[li].len() {
                    self.win_undo_s[li] = dev.alloc_buffer(s_need.next_power_of_two())?;
                }
            } else {
                let needed = steps * layer.head_dim * size_of::<u16>();
                if needed > self.win_undo[li].len() {
                    self.win_undo[li] = dev.alloc_buffer(needed.next_power_of_two())?;
                }
            }
            if layer.is_kv_source && layer.compress_ratio > 1 {
                let comp_needed = steps * layer.head_dim * size_of::<f32>();
                if self.comp_kv_undo[li]
                    .as_ref()
                    .is_none_or(|b| comp_needed > b.len())
                {
                    self.comp_kv_undo[li] =
                        Some(dev.alloc_buffer(comp_needed.next_power_of_two())?);
                }
                if self.comp_score_undo[li]
                    .as_ref()
                    .is_none_or(|b| comp_needed > b.len())
                {
                    self.comp_score_undo[li] =
                        Some(dev.alloc_buffer(comp_needed.next_power_of_two())?);
                }
            }
        }
        Ok(())
    }

    /// Clears all Metal KV, SWA ring, Compressor, Indexer, and Engram caches for a new sequence.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        for l in &mut self.layers {
            l.reset();
        }
        if let Some(ref mut eh) = self.engram_hash {
            eh.reset();
        }
        self.last_dspark_tap.zero();
        self.last_snapshot = None;
    }

    /// Losslessly rewinds Metal SWA rings, compressed KV lengths, indexer K lengths, `r>1`
    /// Compressor state, and Engram hash cursor back to `new_len`.
    pub fn rollback_to(&mut self, new_len: usize) -> Result<()> {
        if new_len == self.seq_len {
            return Ok(());
        }
        let snap = self
            .last_snapshot
            .take()
            .ok_or_else(|| anyhow::anyhow!("rollback_to({new_len}) called without snapshot"))?;
        ensure!(
            new_len >= snap.start_pos && new_len <= snap.end_pos && self.seq_len == snap.end_pos,
            "rollback_to({new_len}) outside snapshot range [{}..={}] (seq_len={})",
            snap.start_pos,
            snap.end_pos,
            self.seq_len
        );
        let delta = new_len - snap.start_pos;
        let steps = snap.end_pos - snap.start_pos;

        for (li, layer) in self.layers.iter_mut().enumerate() {
            if layer.kv_nvfp4 && layer.compress_ratio > 0 {
                let q_row = layer.head_dim / 2;
                let s_row = layer.head_dim / 16;
                let uq = self.win_undo_q[li].as_bytes();
                let us = self.win_undo_s[li].as_bytes();
                let rq = layer.window_kv_q.as_bytes_mut();
                let rs = layer.window_kv_s.as_bytes_mut();
                for t in (delta..steps).rev() {
                    let slot = snap.win_undo_slots[li][t];
                    rq[slot * q_row..(slot + 1) * q_row]
                        .copy_from_slice(&uq[t * q_row..(t + 1) * q_row]);
                    rs[slot * s_row..(slot + 1) * s_row]
                        .copy_from_slice(&us[t * s_row..(t + 1) * s_row]);
                }
            } else {
                let row_bytes = layer.head_dim * size_of::<u16>();
                let undo_bytes = self.win_undo[li].as_bytes();
                let ring_bytes = layer.window_kv.as_bytes_mut();
                for t in (delta..steps).rev() {
                    let slot = snap.win_undo_slots[li][t];
                    ring_bytes[slot * row_bytes..(slot + 1) * row_bytes]
                        .copy_from_slice(&undo_bytes[t * row_bytes..(t + 1) * row_bytes]);
                }
            }
            if let Some(target_comp) = new_len.checked_div(layer.compress_ratio) {
                if layer.compress_len > target_comp {
                    layer.compress_len = target_comp;
                }
                if layer.index_k_len > target_comp {
                    layer.index_k_len = target_comp;
                }
                if layer.is_kv_source && layer.compress_ratio > 1 {
                    let ratio = layer.compress_ratio;
                    let row_f32_bytes = layer.head_dim * size_of::<f32>();
                    let kv_state = layer
                        .comp_kv_state_gpu
                        .as_mut()
                        .expect("r>1 kv source missing comp_kv_state_gpu")
                        .as_bytes_mut();
                    let sc_state = layer
                        .comp_score_state_gpu
                        .as_mut()
                        .expect("r>1 kv source missing comp_score_state_gpu")
                        .as_bytes_mut();
                    let undo_kv = self.comp_kv_undo[li]
                        .as_ref()
                        .expect("r>1 kv source missing comp_kv_undo")
                        .as_bytes();
                    let undo_sc = self.comp_score_undo[li]
                        .as_ref()
                        .expect("r>1 kv source missing comp_score_undo")
                        .as_bytes();
                    for t in (delta..steps).rev() {
                        let slot = (snap.start_pos + t) % ratio;
                        let dst_off = slot * row_f32_bytes;
                        let src_off = t * row_f32_bytes;
                        kv_state[dst_off..dst_off + row_f32_bytes]
                            .copy_from_slice(&undo_kv[src_off..src_off + row_f32_bytes]);
                        sc_state[dst_off..dst_off + row_f32_bytes]
                            .copy_from_slice(&undo_sc[src_off..src_off + row_f32_bytes]);
                    }
                }
            }
        }

        if let Some(ref mut eh) = self.engram_hash {
            eh.truncate(new_len);
        }
        self.seq_len = new_len;
        Ok(())
    }

    /// Alias for [`Self::rollback_to`].
    pub fn truncate_to(&mut self, pos: usize) -> Result<()> {
        self.rollback_to(pos)
    }

    /// Bytes currently allocated for KV, Compressor, Indexer, and SWA undo buffers.
    #[must_use]
    pub fn kv_bytes(&self) -> u64 {
        let layer_kv: u64 = self.layers.iter().map(MetalLayerKvState::gpu_bytes).sum();
        let undo: u64 = self
            .win_undo
            .iter()
            .chain(self.win_undo_q.iter())
            .chain(self.win_undo_s.iter())
            .map(|b| b.len() as u64)
            .sum();
        let comp_undo: u64 = self
            .comp_kv_undo
            .iter()
            .chain(self.comp_score_undo.iter())
            .map(|opt| opt.as_ref().map_or(0, |b| b.len() as u64))
            .sum();
        layer_kv + undo + comp_undo
    }

    /// Bytes currently allocated for persistent scratch & drafter-tap buffers.
    #[must_use]
    pub fn scratch_bytes(&self) -> u64 {
        self.scratch.gpu_bytes() + self.last_dspark_tap.len() as u64
    }

    /// Returns `true` if `new_len` can be rolled back in place using the last-step GPU undo buffer.
    #[must_use]
    pub(crate) fn can_rollback_to(&self, new_len: usize) -> bool {
        new_len == self.seq_len
            || self.last_snapshot.as_ref().is_some_and(|s| {
                new_len >= s.start_pos && new_len <= s.end_pos && self.seq_len == s.end_pos
            })
    }

    /// Captures a complete host-side snapshot of all Metal KV rings, compressed KV, indexer K,
    /// `r>1` compressor partial state, and Engram hash cursor for exact prefix-cache reuse.
    #[must_use]
    pub(crate) fn capture_host_snapshot(&self) -> Dsv41MetalHostSnapshot {
        let layers = self
            .layers
            .iter()
            .map(|l| {
                let (window_kv, window_kv_q, window_kv_s) = if l.kv_nvfp4 && l.compress_ratio > 0 {
                    (
                        Vec::new(),
                        l.window_kv_q.as_bytes().to_vec(),
                        l.window_kv_s.as_bytes().to_vec(),
                    )
                } else {
                    (l.window_kv.as_bytes().to_vec(), Vec::new(), Vec::new())
                };
                let (compress_kv, compress_kv_q, compress_kv_s) = if l.compress_len == 0 {
                    (Vec::new(), Vec::new(), Vec::new())
                } else if l.kv_nvfp4 {
                    let qb = l.compress_len * (l.head_dim / 2);
                    let sb = l.compress_len * (l.head_dim / 16);
                    (
                        Vec::new(),
                        l.compress_kv_q.as_bytes()[..qb].to_vec(),
                        l.compress_kv_s.as_bytes()[..sb].to_vec(),
                    )
                } else {
                    let nb = l.compress_len * l.head_dim * size_of::<u16>();
                    (
                        l.compress_kv.as_bytes()[..nb].to_vec(),
                        Vec::new(),
                        Vec::new(),
                    )
                };
                let (index_k, index_k_s) = if l.index_k_len == 0 {
                    (Vec::new(), Vec::new())
                } else if l.index_k_i8 {
                    let nb = l.index_k_len * l.index_head_dim;
                    let sb = l.index_k_len * size_of::<u16>();
                    (
                        l.index_k.as_bytes()[..nb].to_vec(),
                        l.index_k_s.as_bytes()[..sb].to_vec(),
                    )
                } else {
                    let nb = l.index_k_len * l.index_head_dim * size_of::<u16>();
                    (l.index_k.as_bytes()[..nb].to_vec(), Vec::new())
                };
                let comp_kv_state = l.comp_kv_state_gpu.as_ref().map(|b| b.as_bytes().to_vec());
                let comp_score_state = l
                    .comp_score_state_gpu
                    .as_ref()
                    .map(|b| b.as_bytes().to_vec());
                MetalLayerHostSnapshot {
                    window_kv,
                    window_kv_q,
                    window_kv_s,
                    compress_kv,
                    compress_kv_q,
                    compress_kv_s,
                    compress_len: l.compress_len,
                    index_k,
                    index_k_s,
                    index_k_len: l.index_k_len,
                    comp_kv_state,
                    comp_score_state,
                }
            })
            .collect();
        Dsv41MetalHostSnapshot {
            seq_len: self.seq_len,
            layers,
            engram_hash: self.engram_hash.clone(),
        }
    }

    /// Restores a previously captured [`Dsv41MetalHostSnapshot`] bit-exactly onto Metal buffers.
    pub(crate) fn restore_host_snapshot(
        &mut self,
        dev: &MetalDevice,
        snap: &Dsv41MetalHostSnapshot,
    ) -> Result<()> {
        ensure!(
            snap.layers.len() == self.layers.len(),
            "Metal snapshot layer count {} != state layer count {}",
            snap.layers.len(),
            self.layers.len()
        );
        for (l, sl) in self.layers.iter_mut().zip(&snap.layers) {
            if l.kv_nvfp4 && l.compress_ratio > 0 {
                l.window_kv_q
                    .as_bytes_mut()
                    .copy_from_slice(&sl.window_kv_q);
                l.window_kv_s
                    .as_bytes_mut()
                    .copy_from_slice(&sl.window_kv_s);
            } else {
                l.window_kv.as_bytes_mut().copy_from_slice(&sl.window_kv);
            }
            l.ensure_compress_cap(dev, sl.compress_len)?;
            if sl.compress_len > 0 {
                if l.kv_nvfp4 {
                    l.compress_kv_q.as_bytes_mut()[..sl.compress_kv_q.len()]
                        .copy_from_slice(&sl.compress_kv_q);
                    l.compress_kv_s.as_bytes_mut()[..sl.compress_kv_s.len()]
                        .copy_from_slice(&sl.compress_kv_s);
                } else {
                    l.compress_kv.as_bytes_mut()[..sl.compress_kv.len()]
                        .copy_from_slice(&sl.compress_kv);
                }
            }
            l.compress_len = sl.compress_len;
            l.ensure_index_k_cap(dev, sl.index_k_len)?;
            if sl.index_k_len > 0 {
                l.index_k.as_bytes_mut()[..sl.index_k.len()].copy_from_slice(&sl.index_k);
                if l.index_k_i8 {
                    l.index_k_s.as_bytes_mut()[..sl.index_k_s.len()].copy_from_slice(&sl.index_k_s);
                }
            }
            l.index_k_len = sl.index_k_len;
            if let (Some(dst), Some(src)) = (&mut l.comp_kv_state_gpu, &sl.comp_kv_state) {
                dst.as_bytes_mut().copy_from_slice(src);
            }
            if let (Some(dst), Some(src)) = (&mut l.comp_score_state_gpu, &sl.comp_score_state) {
                dst.as_bytes_mut().copy_from_slice(src);
            }
        }
        self.engram_hash.clone_from(&snap.engram_hash);
        self.seq_len = snap.seq_len;
        self.last_snapshot = None;
        Ok(())
    }
}

/// Host-side prefix snapshot for [`Dsv41MetalState`] (SWA rings, compressed KV, indexer K,
/// `r>1` compressor partial state, and Engram cursor).
#[derive(Clone)]
pub(crate) struct Dsv41MetalHostSnapshot {
    pub(crate) seq_len: usize,
    layers: Vec<MetalLayerHostSnapshot>,
    engram_hash: Option<NgramHashState>,
}

#[derive(Clone)]
struct MetalLayerHostSnapshot {
    window_kv: Vec<u8>,
    window_kv_q: Vec<u8>,
    window_kv_s: Vec<u8>,
    compress_kv: Vec<u8>,
    compress_kv_q: Vec<u8>,
    compress_kv_s: Vec<u8>,
    compress_len: usize,
    index_k: Vec<u8>,
    index_k_s: Vec<u8>,
    index_k_len: usize,
    comp_kv_state: Option<Vec<u8>>,
    comp_score_state: Option<Vec<u8>>,
}
