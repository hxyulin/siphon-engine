//! 1-layer-at-a-time GPU streaming quantization evaluator (single and multi-recipe).

use super::engine::Dsv41CudaEngine;
use super::kernels::Dsv41CudaKernels;
use super::state::{GpuLayerKvState, GpuScratchArena};
use super::weights::{
    GpuAttentionWeights, GpuCompressorWeights, GpuEngramWeights, GpuExpertWeight, GpuHcWeights,
    GpuHeadWeight, GpuIndexerWeights, GpuLinearWeight, GpuMoeWeightsRef, upload_wo_a_groups,
};
use super::{Dsv41CudaOptions, f32_slice_to_bf16_bits};
use crate::dsv41::{
    Dsv41Config, Dsv41EngramTable, Dsv41ExpertWeight, Dsv41LayerWeights, Dsv41LinearWeight,
};
use crate::engram::NgramHashState;
use crate::gpu::Gpu;
use anyhow::{Context as _, Result, ensure};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr as _};
use half::bf16;
use siphon_kernels::{CanonicalMoeKind, canonical_bundle_spec_for_dsv41};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// 1-Layer-at-a-Time GPU Streaming Evaluator (Single & Multi-Recipe)
// ---------------------------------------------------------------------------

impl GpuLayerKvState {
    fn new_streaming_slot(
        stream: &Arc<CudaStream>,
        cfg: &Dsv41Config,
        is_kv_src: bool,
        init_comp_cap: usize,
    ) -> Result<Self> {
        let win = cfg.sliding_window;
        let hd = cfg.head_dim;
        let idx_hd = cfg.index_head_dim;
        let comp_cap = if is_kv_src { init_comp_cap.max(16) } else { 0 };
        Ok(Self {
            compress_ratio: 0,
            window_size: win,
            head_dim: hd,
            index_head_dim: idx_hd,
            is_kv_source: is_kv_src,
            kv_nvfp4: false,
            window_kv_gpu: stream.alloc_zeros::<u16>(win * hd)?,
            window_kv_q_gpu: stream.alloc_zeros::<u8>(1)?,
            window_kv_s_gpu: stream.alloc_zeros::<u8>(1)?,
            compress_kv_gpu: stream.alloc_zeros::<u16>((comp_cap * hd).max(1))?,
            compress_kv_q_gpu: stream.alloc_zeros::<u8>(1)?,
            compress_kv_s_gpu: stream.alloc_zeros::<u8>(1)?,
            compress_kv_tq: None,
            compress_kv_cap: comp_cap,
            compress_len: 0,
            index_k_gpu: stream.alloc_zeros::<u16>((comp_cap * idx_hd).max(1))?,
            index_k_cap: comp_cap,
            index_k_len: 0,
            comp_kv_state: Vec::new(),
            comp_score_state: Vec::new(),
            generation: 0,
        })
    }
}

/// Uploaded dense (non-routed-expert) GPU weights for one decoder layer (`~0.23 GiB` on 748B).
pub(crate) struct Dsv41CudaStreamDenseLayer {
    pub(super) layer_id: usize,
    pub(super) engram: Option<GpuEngramWeights>,
    pub(super) attn_norm: CudaSlice<u16>,
    pub(super) attn: GpuAttentionWeights,
    pub(super) ffn_norm: CudaSlice<u16>,
    pub(super) gate_weight: GpuLinearWeight,
    pub(super) gate_bias: CudaSlice<f32>,
    pub(super) shared_w1: GpuLinearWeight,
    pub(super) shared_w2: GpuLinearWeight,
    pub(super) shared_w3: GpuLinearWeight,
    pub(super) hc_attn: GpuHcWeights,
    pub(super) hc_ffn: GpuHcWeights,
}

impl Dsv41CudaStreamDenseLayer {
    #[expect(
        clippy::too_many_lines,
        reason = "uploads all dense layer projections (optionally packing to native NVFP4), norms, mHC, and Engram weights"
    )]
    pub(super) fn upload(
        stream: &Arc<CudaStream>,
        cfg: &Dsv41Config,
        lw: &Dsv41LayerWeights,
        dense_mode: crate::dsv41_eval::DenseQuantMode,
    ) -> Result<Self> {
        let hc = cfg.hc_mult;
        let d = cfg.hidden_size;
        let engram = if let Some(ref eng) = lw.engram {
            let wk = GpuLinearWeight::upload_row_slice(stream, &eng.wkv, 0, hc * d)?;
            let wv = GpuLinearWeight::upload_row_slice(stream, &eng.wkv, hc * d, d)?;
            let qk_prod: Vec<u16> = eng
                .q_weight
                .iter()
                .zip(&eng.k_weight)
                .map(|(&q, &k)| bf16::from_f32(q * k).to_bits())
                .collect();
            Some(GpuEngramWeights {
                layer_hash_index: eng.layer_hash_index,
                table: eng.table.clone(),
                wk,
                wv,
                qk_weight: stream.clone_htod(&qk_prod)?,
                in_dim: eng.wkv.in_dim(),
            })
        } else {
            None
        };

        let upload_maybe_nvfp4 = |lin: &Dsv41LinearWeight| -> Result<GpuLinearWeight> {
            match dense_mode {
                crate::dsv41_eval::DenseQuantMode::Fp8 => GpuLinearWeight::upload(stream, lin),
                crate::dsv41_eval::DenseQuantMode::Nvfp4 => {
                    if lin.in_dim().is_multiple_of(16) {
                        let packed = crate::dsv41_eval::quantize_linear_to_nvfp4(lin)?;
                        GpuLinearWeight::upload(stream, &packed)
                    } else {
                        let sim = crate::dsv41_eval::simulate_linear_nvfp4(lin);
                        GpuLinearWeight::upload(stream, &sim)
                    }
                }
                crate::dsv41_eval::DenseQuantMode::T16K8 => {
                    let sim = crate::dsv41_eval::simulate_linear_t16k8(lin);
                    GpuLinearWeight::upload(stream, &sim)
                }
            }
        };

        let wo_a_groups = match dense_mode {
            crate::dsv41_eval::DenseQuantMode::Fp8 => {
                upload_wo_a_groups(stream, &lw.attn.wo_a, cfg.o_groups, cfg.o_lora_rank)?
            }
            crate::dsv41_eval::DenseQuantMode::Nvfp4 => {
                if lw.attn.wo_a.in_dim().is_multiple_of(16) {
                    let packed_wo_a = crate::dsv41_eval::quantize_linear_to_nvfp4(&lw.attn.wo_a)?;
                    upload_wo_a_groups(stream, &packed_wo_a, cfg.o_groups, cfg.o_lora_rank)?
                } else {
                    let sim_wo_a = crate::dsv41_eval::simulate_linear_nvfp4(&lw.attn.wo_a);
                    upload_wo_a_groups(stream, &sim_wo_a, cfg.o_groups, cfg.o_lora_rank)?
                }
            }
            crate::dsv41_eval::DenseQuantMode::T16K8 => {
                let sim_wo_a = crate::dsv41_eval::simulate_linear_t16k8(&lw.attn.wo_a);
                upload_wo_a_groups(stream, &sim_wo_a, cfg.o_groups, cfg.o_lora_rank)?
            }
        };

        let compressor = if let Some(ref comp) = lw.attn.compressor {
            Some(GpuCompressorWeights {
                norm_bf16: stream.clone_htod(&f32_slice_to_bf16_bits(&comp.norm))?,
                norm_f32: comp.norm.clone(),
                wkv: GpuLinearWeight::upload(stream, &comp.wkv)?,
                wgate: comp
                    .wgate
                    .as_ref()
                    .map(|wg| GpuLinearWeight::upload(stream, wg))
                    .transpose()?,
            })
        } else {
            None
        };

        let indexer = if let Some(ref idx) = lw.attn.indexer {
            Some(GpuIndexerWeights {
                owns_k: idx.owns_k,
                wq_b: GpuLinearWeight::upload(stream, &idx.wq_b)?,
                weights_proj: GpuLinearWeight::upload(stream, &idx.weights_proj)?,
                wk: idx
                    .wk
                    .as_ref()
                    .map(|w| GpuLinearWeight::upload(stream, w))
                    .transpose()?,
                k_norm_bf16: idx
                    .k_norm
                    .as_ref()
                    .map(|n| stream.clone_htod(&f32_slice_to_bf16_bits(n)))
                    .transpose()?,
            })
        } else {
            None
        };

        let attn = GpuAttentionWeights {
            attn_sink: stream.clone_htod(&lw.attn.attn_sink)?,
            wq_a: GpuLinearWeight::upload(stream, &lw.attn.wq_a)?,
            q_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn.q_norm))?,
            wq_b: upload_maybe_nvfp4(&lw.attn.wq_b)?,
            wkv: GpuLinearWeight::upload(stream, &lw.attn.wkv)?,
            kv_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn.kv_norm))?,
            wo_a_groups,
            wo_b: upload_maybe_nvfp4(&lw.attn.wo_b)?,
            compressor,
            indexer,
        };

        Ok(Self {
            layer_id: lw.layer_id,
            engram,
            attn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn_norm))?,
            attn,
            ffn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.ffn_norm))?,
            gate_weight: GpuLinearWeight::upload(stream, &lw.ffn.gate_weight)?,
            gate_bias: stream.clone_htod(&lw.ffn.gate_bias)?,
            shared_w1: upload_maybe_nvfp4(&lw.ffn.shared_w1)?,
            shared_w2: upload_maybe_nvfp4(&lw.ffn.shared_w2)?,
            shared_w3: upload_maybe_nvfp4(&lw.ffn.shared_w3)?,
            hc_attn: GpuHcWeights::upload(stream, &lw.hc_attn, hc, d)?,
            hc_ffn: GpuHcWeights::upload(stream, &lw.hc_ffn, hc, d)?,
        })
    }
}

/// Uploaded routed-expert slab (`w1`, `w3`, or `w2`) reusable across recipes at one layer.
pub(crate) struct Dsv41CudaStreamExpertSlab {
    pub(super) weight: GpuExpertWeight,
}

/// Persistent per-recipe GPU activation & shared-KV state across 1-layer streaming evaluation
/// (`~7 MiB` for `T = 128`, `~22 MiB` for `T = 512`).
pub(crate) struct Dsv41CudaStreamRecipeState {
    pub(super) seq_len: usize,
    pub(super) engram_hashes: Option<Vec<Vec<u64>>>,
    pub(super) h_gpu: CudaSlice<u16>,
    pub(super) pre_mix_gpu: CudaSlice<f32>,
    kv_src_state: GpuLayerKvState,
    has_kv_src: bool,
    pub(super) active_comp_len_max: usize,
    pub(super) active_topk_gpu: CudaSlice<i32>,
    pub(super) cand_all_valid: bool,
    pub(super) cand_num_blocks: usize,
    pub(super) cand_mask_gpu: CudaSlice<u8>,
    pub(super) h_alt_gpu: CudaSlice<u16>,
    pub(super) x_in_gpu: CudaSlice<u16>,
    next_pre_mix_gpu: CudaSlice<f32>,
    pub(super) ffn_post_gpu: CudaSlice<f32>,
    pub(super) ffn_comb_gpu: CudaSlice<f32>,
}

/// Reusable 1-layer-at-a-time CUDA evaluator sharing one compiled [`Dsv41CudaKernels`] bundle and
/// scratch arena across all 40 layers and all recipes in a single-pass sweep (`< 15 GiB` peak VRAM
/// for compact slabs, 100% reuse of verified [`Dsv41CudaEngine`] Laminar CUDA kernels).
pub(crate) struct Dsv41CudaStreamEval {
    pub(super) engine: Dsv41CudaEngine,
    pub(super) seq_len: usize,
    pub(super) engram_token_map: Option<(Vec<i32>, usize)>,
    pub(super) engram_hashes: Option<Vec<Vec<u64>>>,
    pub(super) scratch: GpuScratchArena,
    kv_states: [GpuLayerKvState; 2],
}

impl Dsv41CudaStreamEval {
    /// Opens CUDA device `device_ordinal`, compiles/loads the full canonical `CanonicalMoeKind::All`
    /// bundle ONCE, and prepares reusable scratch + RoPE tables for `tokens`.
    pub(crate) fn new(
        cfg: &Dsv41Config,
        tokens: &[u32],
        engram_token_map: Option<&(Vec<i32>, usize)>,
        device_ordinal: usize,
    ) -> Result<Self> {
        Self::new_with_cap_seq(cfg, tokens, tokens.len(), engram_token_map, device_ordinal)
    }

    /// Opens CUDA device `device_ordinal` with scratch capacity `cap_seq` (allowing disjoint
    /// calibration and evaluation sequences of different lengths on the same GPU context).
    pub(crate) fn new_with_cap_seq(
        cfg: &Dsv41Config,
        tokens: &[u32],
        cap_seq: usize,
        engram_token_map: Option<&(Vec<i32>, usize)>,
        device_ordinal: usize,
    ) -> Result<Self> {
        let seq_len = tokens.len();
        let cap_seq = cap_seq.max(seq_len);
        ensure!(seq_len > 0, "tokens must be non-empty");

        let gpu = Gpu::new(device_ordinal).with_context(|| {
            format!("opening CUDA device {device_ordinal} for DeepSeek-V4.1 streaming eval")
        })?;
        let mut bundle_spec = canonical_bundle_spec_for_dsv41(true, true, true);
        bundle_spec.moe = CanonicalMoeKind::All;
        let kernels = Arc::new(Dsv41CudaKernels::compile_and_load(&gpu, &bundle_spec)?);

        // Keep BF16 compressed KV & BF16 LM head for maximum parity with the CPU reference.
        let opts = Dsv41CudaOptions {
            kv_nvfp4: false,
            int8_lm_head: false,
            host_embed: true,
            ..Dsv41CudaOptions::for_config(cfg)
        };
        let engine = Dsv41CudaEngine::finish_init(
            gpu,
            bundle_spec,
            kernels,
            cfg.clone(),
            0,
            cfg.num_hidden_layers,
            opts,
            0,
            engram_token_map.cloned(),
            None,
            None,
            Vec::new(),
            None,
            None,
        )?;

        let engram_hashes = if let Some(layout) = cfg.engram_layout()? {
            let (token_map, compressed_vocab) = engram_token_map
                .ok_or_else(|| anyhow::anyhow!("engram layers configured without token map"))?;
            let mut hash_state = NgramHashState::new(
                layout,
                token_map.clone(),
                *compressed_vocab,
                cfg.engram_pad_token_id,
            )?;
            Some(hash_state.hash_tokens(tokens, 0, None)?)
        } else {
            None
        };

        let max_engram_in = if cfg.engram_layer_ids.is_empty() {
            0
        } else {
            cfg.engram_max_ngram_size
                .saturating_sub(1)
                .saturating_mul(cfg.engram_n_heads)
                .saturating_mul(cfg.engram_head_dim)
        };

        let stream = engine.gpu.stream();
        let scratch = GpuScratchArena::new(stream, cfg, max_engram_in, cap_seq)?;
        let kernels_ref = engine.kernels();
        kernels_ref.launch_fill_pos_ids_u32(
            stream,
            scratch.pos_ids_gpu.device_ptr(stream).0,
            0,
            cap_seq,
        )?;

        {
            let mut guard = engine.swa_rope.lock().expect("swa_rope lock");
            guard.ensure_len(stream, cap_seq + 1)?;
        }
        {
            let mut guard = engine.compress_rope.lock().expect("compress_rope lock");
            guard.ensure_len(stream, cap_seq + 1)?;
        }

        let kv_states = [
            GpuLayerKvState::new_streaming_slot(stream, cfg, true, cap_seq)?,
            GpuLayerKvState::new_streaming_slot(stream, cfg, false, 0)?,
        ];

        Ok(Self {
            engine,
            seq_len,
            engram_token_map: engram_token_map.cloned(),
            engram_hashes,
            scratch,
            kv_states,
        })
    }

    /// Allocates one per-recipe GPU state initialized from `init_h_bf16` (`[self.seq_len * hc * d]`).
    pub(crate) fn new_recipe_state(
        &self,
        init_h_bf16: &[u16],
    ) -> Result<Dsv41CudaStreamRecipeState> {
        self.new_recipe_state_inner(self.seq_len, self.engram_hashes.clone(), init_h_bf16)
    }

    /// Allocates one per-recipe GPU state for an arbitrary disjoint token sequence `tokens`
    /// (`tokens.len() <= self.scratch.cap_seq`), hashing its own Engram IDs cleanly.
    pub(crate) fn new_recipe_state_for_tokens(
        &self,
        tokens: &[u32],
        init_h_bf16: &[u16],
    ) -> Result<Dsv41CudaStreamRecipeState> {
        let cfg = &self.engine.config;
        let hashes = if let Some(layout) = cfg.engram_layout()? {
            let (token_map, compressed_vocab) = self
                .engram_token_map
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("engram layers configured without token map"))?;
            let mut hash_state = NgramHashState::new(
                layout,
                token_map.clone(),
                *compressed_vocab,
                cfg.engram_pad_token_id,
            )?;
            Some(hash_state.hash_tokens(tokens, 0, None)?)
        } else {
            None
        };
        self.new_recipe_state_inner(tokens.len(), hashes, init_h_bf16)
    }

    fn new_recipe_state_inner(
        &self,
        seq_len: usize,
        engram_hashes: Option<Vec<Vec<u64>>>,
        init_h_bf16: &[u16],
    ) -> Result<Dsv41CudaStreamRecipeState> {
        let cfg = &self.engine.config;
        let stream = self.engine.gpu.stream();
        let kernels = self.engine.kernels();
        let cap_seq = self.scratch.cap_seq;
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        ensure!(
            seq_len <= cap_seq,
            "recipe seq_len ({seq_len}) exceeds scratch cap_seq ({cap_seq})"
        );
        ensure!(
            init_h_bf16.len() == seq_len * hc * d,
            "init_h_bf16 len ({}) != seq_len * hc * d ({})",
            init_h_bf16.len(),
            seq_len * hc * d
        );

        let mut h_gpu = stream.alloc_zeros::<u16>(cap_seq * hc * d)?;
        stream.memcpy_htod(init_h_bf16, &mut h_gpu.slice_mut(0..init_h_bf16.len()))?;

        let pre_mix_gpu = stream.alloc_zeros::<f32>(cap_seq * hc)?;
        kernels.launch_init_pre_mix_f32(stream, pre_mix_gpu.device_ptr(stream).0, seq_len, hc)?;

        Ok(Dsv41CudaStreamRecipeState {
            seq_len,
            engram_hashes,
            h_gpu,
            pre_mix_gpu,
            kv_src_state: GpuLayerKvState::new_streaming_slot(stream, cfg, true, cap_seq)?,
            has_kv_src: false,
            active_comp_len_max: 0,
            active_topk_gpu: stream.alloc_zeros::<i32>((cap_seq * cfg.index_topk).max(1))?,
            cand_all_valid: true,
            cand_num_blocks: 0,
            cand_mask_gpu: stream.alloc_zeros::<u8>((cap_seq * 64).max(1))?,
            h_alt_gpu: stream.alloc_zeros::<u16>(cap_seq * hc * d)?,
            x_in_gpu: stream.alloc_zeros::<u16>(cap_seq * d)?,
            next_pre_mix_gpu: stream.alloc_zeros::<f32>(cap_seq * hc)?,
            ffn_post_gpu: stream.alloc_zeros::<f32>(cap_seq * hc)?,
            ffn_comb_gpu: stream.alloc_zeros::<f32>(cap_seq * hc * hc)?,
        })
    }

    /// Uploads the dense (non-routed-expert) weights of `lw` (`~0.23 GiB` on 748B).
    pub(crate) fn upload_dense_layer(
        &self,
        lw: &Dsv41LayerWeights,
        dense_mode: crate::dsv41_eval::DenseQuantMode,
    ) -> Result<Dsv41CudaStreamDenseLayer> {
        Dsv41CudaStreamDenseLayer::upload(
            self.engine.gpu.stream(),
            &self.engine.config,
            lw,
            dense_mode,
        )
    }

    /// Uploads one routed-expert slab (`w1`, `w3`, or `w2`) onto GPU.
    pub(crate) fn upload_expert_slab(
        &self,
        w: &Dsv41ExpertWeight,
    ) -> Result<Dsv41CudaStreamExpertSlab> {
        Ok(Dsv41CudaStreamExpertSlab {
            weight: GpuExpertWeight::upload(self.engine.gpu.stream(), w)?,
        })
    }

    /// Synchronizes the CUDA stream before dropping temporary GPU weight slabs.
    pub(crate) fn synchronize(&self) -> Result<()> {
        self.engine.gpu.stream().synchronize()?;
        Ok(())
    }

    /// Runs Engram + Pre-Attn + Attention Core + Post-Attn + FFN Pre-Norm + GPU Router for one
    /// recipe at `dense.layer_id`, returning the exact `active_experts: Vec<bool>` mask.
    pub(crate) fn run_layer_pre_moe(
        &mut self,
        dense: &Dsv41CudaStreamDenseLayer,
        recipe: &mut Dsv41CudaStreamRecipeState,
    ) -> Result<Vec<bool>> {
        let (active_mask, _) = self.run_layer_pre_moe_with_topk(dense, recipe)?;
        Ok(active_mask)
    }

    /// Runs Engram + Pre-Attn + Attention Core + Post-Attn + FFN Pre-Norm + GPU Router for one
    /// recipe at `dense.layer_id`, returning `(active_experts, topk_ids)` where `topk_ids` has
    /// length `seq_len * top_n` in row-major `[token, slot]` order.
    #[expect(
        clippy::too_many_lines,
        reason = "executes exact 1-layer GPU pre-MoE pipeline (Engram, mHC, SWA/Compressor/Indexer/SparseAttn, grouped Wo, FFN pre-norm, router active mask)"
    )]
    pub(crate) fn run_layer_pre_moe_with_topk(
        &mut self,
        dense: &Dsv41CudaStreamDenseLayer,
        recipe: &mut Dsv41CudaStreamRecipeState,
    ) -> Result<(Vec<bool>, Vec<u32>)> {
        let cfg = &self.engine.config;
        let stream = self.engine.gpu.stream();
        let kernels = self.engine.kernels();
        let seq_len = recipe.seq_len;
        let layer_id = dense.layer_id;
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let rope_dim = cfg.qk_rope_head_dim;
        let ratio = cfg.compress_ratio(layer_id);
        let is_kv_src = cfg.is_kv_source(layer_id);
        let is_idx_src = cfg.is_index_source(layer_id);

        let (cos_ptr, sin_ptr) = if ratio > 0 {
            let guard = self
                .engine
                .compress_rope
                .lock()
                .expect("compress_rope lock");
            (
                guard.cos.device_ptr(stream).0,
                guard.sin.device_ptr(stream).0,
            )
        } else {
            let guard = self.engine.swa_rope.lock().expect("swa_rope lock");
            (
                guard.cos.device_ptr(stream).0,
                guard.sin.device_ptr(stream).0,
            )
        };

        // O(1) swap recipe's persistent GPU slices into scratch (zero device copies).
        std::mem::swap(&mut self.scratch.h_gpu, &mut recipe.h_gpu);
        std::mem::swap(&mut self.scratch.pre_mix_gpu, &mut recipe.pre_mix_gpu);
        std::mem::swap(
            &mut self.scratch.active_topk_gpu,
            &mut recipe.active_topk_gpu,
        );
        std::mem::swap(&mut self.scratch.cand_mask_gpu, &mut recipe.cand_mask_gpu);
        std::mem::swap(&mut self.kv_states[0], &mut recipe.kv_src_state);

        let (li, active_kv_source_local) = if is_kv_src {
            self.kv_states[0].compress_ratio = ratio;
            if ratio > 1 && self.kv_states[0].comp_kv_state.len() != ratio * hd {
                self.kv_states[0].comp_kv_state = vec![0.0_f32; ratio * hd];
                self.kv_states[0].comp_score_state = vec![f32::NEG_INFINITY; ratio * hd];
            }
            self.kv_states[0].reset(stream)?;
            recipe.has_kv_src = true;
            (0usize, Some(0usize))
        } else {
            stream.memset_zeros(&mut self.kv_states[1].window_kv_gpu)?;
            (1usize, recipe.has_kv_src.then_some(0usize))
        };

        // 1. Engram injection (exact match to Dsv41CudaEngine).
        if let Some(ref eng) = dense.engram {
            let hashes = recipe
                .engram_hashes
                .as_ref()
                .expect("engram_hashes present")[eng.layer_hash_index]
                .as_slice();
            let e_hd = cfg.engram_head_dim;
            let total_elems = hashes.len() * e_hd;
            let mut rows_bf16_u16 = vec![0u16; total_elems];
            match &eng.table {
                Dsv41EngramTable::Disk {
                    store,
                    store_layer_idx,
                    ..
                } => {
                    let mut tmp_bf16 = vec![bf16::ZERO; total_elems];
                    store.fetch_rows_bf16(*store_layer_idx, hashes, &mut tmp_bf16)?;
                    for (dst, &src) in rows_bf16_u16.iter_mut().zip(&tmp_bf16) {
                        *dst = src.to_bits();
                    }
                }
                Dsv41EngramTable::InMemory {
                    data,
                    num_rows,
                    head_dim,
                } => {
                    for (i, &r) in hashes.iter().enumerate() {
                        let row = usize::try_from(r)?;
                        ensure!(row < *num_rows, "synthetic engram row {row} >= {num_rows}");
                        rows_bf16_u16[i * *head_dim..(i + 1) * *head_dim]
                            .copy_from_slice(&data[row * *head_dim..(row + 1) * *head_dim]);
                    }
                }
            }
            stream.memcpy_htod(
                &rows_bf16_u16,
                &mut self.scratch.eng_in_gpu.slice_mut(0..total_elems),
            )?;
            kernels.launch_linear(
                stream,
                &eng.wk,
                self.scratch.eng_in_gpu.device_ptr(stream).0,
                self.scratch.eng_key_gpu.device_ptr(stream).0,
                seq_len,
            )?;
            kernels.launch_linear(
                stream,
                &eng.wv,
                self.scratch.eng_in_gpu.device_ptr(stream).0,
                self.scratch.eng_val_gpu.device_ptr(stream).0,
                seq_len,
            )?;
            kernels.launch_gated_stream_inject(
                stream,
                self.scratch.h_gpu.device_ptr(stream).0,
                self.scratch.eng_key_gpu.device_ptr(stream).0,
                self.scratch.eng_val_gpu.device_ptr(stream).0,
                eng.qk_weight.device_ptr(stream).0,
                self.scratch.scratch_h_alt.device_ptr(stream).0,
                seq_len,
                hc,
                d,
                cfg.rms_norm_eps,
                1.0e-6,
            )?;
            std::mem::swap(&mut self.scratch.h_gpu, &mut self.scratch.scratch_h_alt);
        }

        // 2. Pre-Attention (mHC + attn_norm + Q/RoPE + SWA-KV/RoPE).
        self.engine.enqueue_layer_pre_attn_parts(
            &kernels,
            &dense.hc_attn,
            &dense.attn_norm,
            &dense.attn,
            cos_ptr,
            sin_ptr,
            seq_len,
            None,
            &self.scratch.h_gpu,
            &self.scratch.pre_mix_gpu,
            &self.scratch,
        )?;

        // 3. Attention Core (SWA ring + Compressor + Indexer + Sparse Attn).
        self.engine.run_layer_attn_core_gpu(
            &kernels,
            &dense.attn,
            layer_id,
            li,
            ratio,
            is_kv_src,
            is_idx_src,
            active_kv_source_local,
            cos_ptr,
            sin_ptr,
            seq_len,
            0,
            &mut self.kv_states,
            &mut self.scratch,
            &mut recipe.active_comp_len_max,
            &mut recipe.cand_all_valid,
            &mut recipe.cand_num_blocks,
            None,
            None,
        )?;

        // 4. Post-Attention + FFN pre-norm (identical to first half of enqueue_layer_post_attn_moe_gpu).
        kernels.launch_rope_partial(
            stream,
            self.scratch.scratch_o.device_ptr(stream).0,
            cos_ptr,
            sin_ptr,
            self.scratch.pos_ids_gpu.device_ptr(stream).0,
            seq_len,
            nh,
            hd,
            rope_dim,
            true,
        )?;
        kernels.run_grouped_wo_gpu(
            stream,
            &dense.attn.wo_a_groups,
            &dense.attn.wo_b,
            &self.scratch.scratch_o,
            &self.scratch.wo_proj_gpu,
            &self.scratch.wo_g_in_gpu,
            &self.scratch.wo_g_out_gpu,
            &self.scratch.scratch_ffn_out,
            seq_len,
            nh,
            hd,
            cfg.o_groups,
            cfg.o_lora_rank,
        )?;
        kernels.launch_mhc_post(
            stream,
            self.scratch.h_gpu.device_ptr(stream).0,
            self.scratch.scratch_ffn_out.device_ptr(stream).0,
            self.scratch.scratch_post.device_ptr(stream).0,
            self.scratch.scratch_comb.device_ptr(stream).0,
            self.scratch.scratch_h_alt.device_ptr(stream).0,
            seq_len,
            hc,
            d,
        )?;
        kernels.run_hc_mixes_gpu(
            stream,
            &self.engine.ones_hc_dim,
            &self.scratch.scratch_h_alt,
            &dense.hc_ffn,
            &self.scratch.h_normed_gpu,
            &self.scratch.scratch_mixes_bf16,
            &self.scratch.scratch_mixes,
            &self.scratch.scratch_ffn_pre,
            &self.scratch.scratch_ffn_post,
            &self.scratch.scratch_ffn_comb,
            seq_len,
            hc,
            d,
            cfg.hc_sinkhorn_iters,
            cfg.hc_eps,
            cfg.rms_norm_eps,
        )?;
        let _ = kernels.launch_mhc_pre_rmsnorm(
            stream,
            self.scratch.scratch_h_alt.device_ptr(stream).0,
            self.scratch.scratch_pre.device_ptr(stream).0,
            dense.ffn_norm.device_ptr(stream).0,
            self.scratch.pre_collapsed_gpu.device_ptr(stream).0,
            self.scratch.x_in_gpu.device_ptr(stream).0,
            seq_len,
            hc,
            d,
            cfg.rms_norm_eps,
        )?;

        // 5. GPU router active-expert mask (`~3 KiB` DtoH) so on-the-fly quantization skips
        //    unrouted experts!
        let n_exp = dense.gate_weight.out_dim();
        let (_, topk_exp) = cfg.moe_counts_for_layer(layer_id);
        let top_n = topk_exp.min(n_exp);
        kernels.launch_linear(
            stream,
            &dense.gate_weight,
            self.scratch.x_in_gpu.device_ptr(stream).0,
            self.scratch.router_logits_bf16.device_ptr(stream).0,
            seq_len,
        )?;
        let inv_t = if (cfg.gate_temp - 1.0).abs() < 1e-7 {
            1.0
        } else {
            1.0 / cfg.gate_temp.max(1.0e-6)
        };
        kernels.launch_bf16_to_f32_scale(
            stream,
            self.scratch.router_logits_bf16.device_ptr(stream).0,
            self.scratch.scratch_router_logits.device_ptr(stream).0,
            seq_len * n_exp,
            inv_t,
        )?;
        kernels.launch_moe_router_group_topk(
            stream,
            self.scratch.scratch_router_logits.device_ptr(stream).0,
            dense.gate_bias.device_ptr(stream).0,
            self.scratch.topk_ids.device_ptr(stream).0,
            self.scratch.topk_weights.device_ptr(stream).0,
            seq_len,
            n_exp,
            top_n,
            cfg.scoring_func,
            cfg.norm_topk_prob && top_n > 1,
            cfg.routed_scaling_factor,
        )?;
        let topk_host = stream.clone_dtoh(&self.scratch.topk_ids.slice(0..seq_len * top_n))?;
        let mut active_mask = vec![false; n_exp];
        for &eid in &topk_host {
            if let Some(slot) = active_mask.get_mut(eid as usize) {
                *slot = true;
            }
        }

        // Swap persistent + intermediate buffers back into `recipe`.
        std::mem::swap(&mut self.kv_states[0], &mut recipe.kv_src_state);
        std::mem::swap(&mut self.scratch.h_gpu, &mut recipe.h_gpu);
        std::mem::swap(&mut self.scratch.pre_mix_gpu, &mut recipe.pre_mix_gpu);
        std::mem::swap(
            &mut self.scratch.active_topk_gpu,
            &mut recipe.active_topk_gpu,
        );
        std::mem::swap(&mut self.scratch.cand_mask_gpu, &mut recipe.cand_mask_gpu);
        std::mem::swap(&mut self.scratch.scratch_h_alt, &mut recipe.h_alt_gpu);
        std::mem::swap(&mut self.scratch.x_in_gpu, &mut recipe.x_in_gpu);
        std::mem::swap(
            &mut self.scratch.scratch_ffn_pre,
            &mut recipe.next_pre_mix_gpu,
        );
        std::mem::swap(&mut self.scratch.scratch_ffn_post, &mut recipe.ffn_post_gpu);
        std::mem::swap(&mut self.scratch.scratch_ffn_comb, &mut recipe.ffn_comb_gpu);

        Ok((active_mask, topk_host))
    }

    /// Downloads `recipe.x_in_gpu[0..n_tok, 0..d]` (`BF16 -> f32`) for GPU-accelerated Hybrid LDLQ
    /// calibration (~0.2 ms DtoH instead of a slow CPU forward).
    pub(crate) fn download_recipe_x_in_f32(
        &self,
        recipe: &Dsv41CudaStreamRecipeState,
        max_tokens: usize,
    ) -> Result<(Vec<f32>, usize)> {
        let n_tok = recipe.seq_len.min(max_tokens.max(1));
        let d = self.engine.config.hidden_size;
        let bf16_bits = self
            .engine
            .gpu
            .stream()
            .clone_dtoh(&recipe.x_in_gpu.slice(0..n_tok * d))?;
        Ok((super::bf16_bits_slice_to_f32(&bf16_bits), n_tok))
    }

    /// Downloads `(x_ffn, topk_ids, topk_weights, expert_hidden)` produced by the immediately
    /// preceding `run_layer_moe` call on `recipe`, enabling zero-CPU-matmul `H_w2` accumulation.
    pub(crate) fn capture_last_moe_swiglu(
        &self,
        recipe: &Dsv41CudaStreamRecipeState,
        layer_id: usize,
        num_experts: usize,
        max_tokens: usize,
    ) -> Result<crate::dsv41_ldlq::GpuMoeSwigluCapture> {
        let n_tok = recipe.seq_len.min(max_tokens.max(1));
        let d = self.engine.config.hidden_size;
        let inter = self.engine.config.moe_intermediate_size;
        let (_, topk_exp) = self.engine.config.moe_counts_for_layer(layer_id);
        let top_n = topk_exp.min(num_experts);
        let n_slots = n_tok * top_n;
        let stream = self.engine.gpu.stream();
        let x_bits = stream.clone_dtoh(&recipe.x_in_gpu.slice(0..n_tok * d))?;
        let topk_ids = stream.clone_dtoh(&self.scratch.topk_ids.slice(0..n_slots))?;
        let topk_weights = stream.clone_dtoh(&self.scratch.topk_weights.slice(0..n_slots))?;
        let hidden_bits =
            stream.clone_dtoh(&self.scratch.scratch_moe_hidden.slice(0..n_slots * inter))?;
        Ok(crate::dsv41_ldlq::GpuMoeSwigluCapture {
            layer_id,
            num_experts,
            inter_dim: inter,
            seq_len: n_tok,
            x_ffn: super::bf16_bits_slice_to_f32(&x_bits),
            topk_ids,
            topk_weights,
            expert_hidden: super::bf16_bits_slice_to_f32(&hidden_bits),
        })
    }

    /// Downloads `recipe.h_gpu[0..seq_len * hc * d]` (`BF16 -> f32`) for layer sensitivity probing.
    pub(crate) fn download_recipe_h_f32(
        &self,
        recipe: &Dsv41CudaStreamRecipeState,
    ) -> Result<Vec<f32>> {
        let n_elems = recipe.seq_len * self.engine.config.hc_mult * self.engine.config.hidden_size;
        let bf16_bits = self
            .engine
            .gpu
            .stream()
            .clone_dtoh(&recipe.h_gpu.slice(0..n_elems))?;
        Ok(super::bf16_bits_slice_to_f32(&bf16_bits))
    }

    /// Non-mutating GPU probe: runs MoE + `mhc_post` using candidate expert slabs `(w1, w2, w3)`
    /// against `recipe`'s pre-MoE state (`x_in_gpu`, `h_alt_gpu`, `ffn_post_gpu`, `ffn_comb_gpu`)
    /// into a scratch output buffer and returns `(rel_mse, max_abs)` vs `ref_h_f32`.
    pub(crate) fn eval_layer_moe_probe_rel_err(
        &mut self,
        dense: &Dsv41CudaStreamDenseLayer,
        w1: &Dsv41CudaStreamExpertSlab,
        w2: &Dsv41CudaStreamExpertSlab,
        w3: &Dsv41CudaStreamExpertSlab,
        recipe: &Dsv41CudaStreamRecipeState,
        ref_h_f32: &[f32],
    ) -> Result<(f64, f64)> {
        let cfg = &self.engine.config;
        let stream = self.engine.gpu.stream();
        let kernels = self.engine.kernels();
        let seq_len = recipe.seq_len;
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let inter = cfg.moe_intermediate_size;
        let (_, topk_exp) = cfg.moe_counts_for_layer(dense.layer_id);

        let moe_ref = GpuMoeWeightsRef {
            gate_weight: &dense.gate_weight,
            gate_bias: &dense.gate_bias,
            experts_w1: &w1.weight,
            experts_w2: &w2.weight,
            experts_w3: &w3.weight,
            shared_w1: &dense.shared_w1,
            shared_w2: &dense.shared_w2,
            shared_w3: &dense.shared_w3,
        };
        kernels.run_moe_gpu_ref(
            stream,
            moe_ref,
            &self.engine.absvq_cbs,
            &recipe.x_in_gpu,
            &self.scratch.router_logits_bf16,
            &self.scratch.scratch_router_logits,
            &self.scratch.topk_ids,
            &self.scratch.topk_weights,
            &self.scratch.csr,
            &self.scratch.scratch_moe_hidden,
            &self.scratch.sh_gate,
            &self.scratch.sh_up,
            &self.scratch.sh_act,
            &self.scratch.sh_out,
            &self.scratch.scratch_ffn_out,
            seq_len,
            d,
            inter,
            topk_exp,
            cfg.scoring_func,
            cfg.gate_temp,
            cfg.norm_topk_prob,
            cfg.routed_scaling_factor,
            cfg.swiglu_limit,
        )?;
        let n_elems = seq_len * hc * d;
        let probe_h_gpu = stream.alloc_zeros::<u16>(n_elems)?;
        kernels.launch_mhc_post(
            stream,
            recipe.h_alt_gpu.device_ptr(stream).0,
            self.scratch.scratch_ffn_out.device_ptr(stream).0,
            recipe.ffn_post_gpu.device_ptr(stream).0,
            recipe.ffn_comb_gpu.device_ptr(stream).0,
            probe_h_gpu.device_ptr(stream).0,
            seq_len,
            hc,
            d,
        )?;
        let probe_bits = stream.clone_dtoh(&probe_h_gpu)?;
        let probe_f32 = super::bf16_bits_slice_to_f32(&probe_bits);
        ensure!(probe_f32.len() == ref_h_f32.len());
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        let mut max_abs = 0.0f64;
        for (&p, &r) in probe_f32.iter().zip(ref_h_f32) {
            let d_val = f64::from(p) - f64::from(r);
            diff_sq += d_val * d_val;
            ref_sq += f64::from(r) * f64::from(r);
            max_abs = max_abs.max(d_val.abs());
        }
        Ok((diff_sq / ref_sq.max(1e-30), max_abs))
    }

    /// Runs MoE + FFN residual `mhc_post` on GPU for `recipe` using shared dense + expert slabs.
    pub(crate) fn run_layer_moe(
        &mut self,
        dense: &Dsv41CudaStreamDenseLayer,
        w1: &Dsv41CudaStreamExpertSlab,
        w2: &Dsv41CudaStreamExpertSlab,
        w3: &Dsv41CudaStreamExpertSlab,
        recipe: &mut Dsv41CudaStreamRecipeState,
    ) -> Result<()> {
        let cfg = &self.engine.config;
        let stream = self.engine.gpu.stream();
        let kernels = self.engine.kernels();
        let seq_len = recipe.seq_len;
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let inter = cfg.moe_intermediate_size;
        let (_, topk_exp) = cfg.moe_counts_for_layer(dense.layer_id);

        let moe_ref = GpuMoeWeightsRef {
            gate_weight: &dense.gate_weight,
            gate_bias: &dense.gate_bias,
            experts_w1: &w1.weight,
            experts_w2: &w2.weight,
            experts_w3: &w3.weight,
            shared_w1: &dense.shared_w1,
            shared_w2: &dense.shared_w2,
            shared_w3: &dense.shared_w3,
        };
        kernels.run_moe_gpu_ref(
            stream,
            moe_ref,
            &self.engine.absvq_cbs,
            &recipe.x_in_gpu,
            &self.scratch.router_logits_bf16,
            &self.scratch.scratch_router_logits,
            &self.scratch.topk_ids,
            &self.scratch.topk_weights,
            &self.scratch.csr,
            &self.scratch.scratch_moe_hidden,
            &self.scratch.sh_gate,
            &self.scratch.sh_up,
            &self.scratch.sh_act,
            &self.scratch.sh_out,
            &self.scratch.scratch_ffn_out,
            seq_len,
            d,
            inter,
            topk_exp,
            cfg.scoring_func,
            cfg.gate_temp,
            cfg.norm_topk_prob,
            cfg.routed_scaling_factor,
            cfg.swiglu_limit,
        )?;
        kernels.launch_mhc_post(
            stream,
            recipe.h_alt_gpu.device_ptr(stream).0,
            self.scratch.scratch_ffn_out.device_ptr(stream).0,
            recipe.ffn_post_gpu.device_ptr(stream).0,
            recipe.ffn_comb_gpu.device_ptr(stream).0,
            recipe.h_gpu.device_ptr(stream).0,
            seq_len,
            hc,
            d,
        )?;
        std::mem::swap(&mut recipe.pre_mix_gpu, &mut recipe.next_pre_mix_gpu);
        Ok(())
    }

    /// Uploads `norm_w` + `head_w` ONCE and computes exact `[seq_len * vocab_size]` FP32 logits on
    /// GPU for every recipe state in `recipes`.
    pub(crate) fn finish_logits(
        &mut self,
        norm_w: &[f32],
        head_w: &Dsv41LinearWeight,
        recipes: &mut [Dsv41CudaStreamRecipeState],
    ) -> Result<Vec<Vec<f32>>> {
        let cfg = &self.engine.config;
        let stream = self.engine.gpu.stream();
        let kernels = self.engine.kernels();
        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;

        let norm_gpu = stream.clone_htod(&f32_slice_to_bf16_bits(norm_w))?;
        let head_gpu = GpuHeadWeight::upload(stream, head_w, false)?;
        let last_final_norm_gpu = stream.alloc_zeros::<u16>(d)?;
        let mut all_logits = Vec::with_capacity(recipes.len());
        for recipe in recipes {
            let r_seq = recipe.seq_len;
            self.scratch.ensure_logits(stream, r_seq * vocab)?;
            std::mem::swap(&mut self.scratch.h_gpu, &mut recipe.h_gpu);
            std::mem::swap(&mut self.scratch.pre_mix_gpu, &mut recipe.pre_mix_gpu);
            self.engine.enqueue_final_head_gpu(
                &kernels,
                &norm_gpu,
                &head_gpu,
                r_seq,
                true,
                false,
                false,
                &last_final_norm_gpu,
                &self.scratch,
            )?;
            let logits = stream.clone_dtoh(&self.scratch.logits_f32.slice(0..r_seq * vocab))?;
            std::mem::swap(&mut self.scratch.h_gpu, &mut recipe.h_gpu);
            std::mem::swap(&mut self.scratch.pre_mix_gpu, &mut recipe.pre_mix_gpu);
            all_logits.push(logits);
        }
        stream.synchronize()?;
        Ok(all_logits)
    }
}
