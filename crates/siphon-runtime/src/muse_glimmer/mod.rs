//! Native NVIDIA CUDA inference runtime for Meta Muse Glimmer 1.5 (`30B` dense
//! 3:1 SWA-2048 / global NoPE) with ModelOpt `W4A16_NVFP4` weights, 1M-context unit-scale
//! NVFP4 global KV cache (Split-K), and `DFlash-2` speculative decoding (NVFP4 & BF16 drafters).

mod dflash;
mod forward;
mod launch;
#[cfg(test)]
mod tests;
mod weights;

use std::{path::Path, time::Instant};

use anyhow::{Context as _, Result, ensure};
use cudarc::driver::CudaSlice;
pub use siphon::muse_glimmer::{Dflash2StepResult, MuseGlimmerKvMode};
use siphon::{
    MuseGlimmerConfig, MuseGlimmerVramBudget, SamplingParams,
    muse_glimmer::{
        MG_DEFAULT_PREFILL_CHUNK, MG_MAX_ATTN_PART_SLOTS, MG_MAX_LOGIT_ROWS, MG_SWA_RING_EXTRA,
    },
    vision::PreparedImage,
};
use siphon_kernels::{ModelKernelProfile, MuseGlimmerProfile};

pub use crate::host_sampling::sample_logits_host;
use crate::{
    gpu::{Cubins, Gpu, GraphCache},
    kv_pool::SwaPrefixSnapshot,
    linear_weights::LayerKvCache as GenericLayerKvCache,
    muse_glimmer_engine::{
        DflashSpec, EncodedVisionBatch, MuseGlimmerBackend, MuseGlimmerEngine, TargetKvMode,
    },
    muse_glimmer_vision::MuseGlimmerVisionCuda,
};

use self::{
    launch::MgKernels,
    weights::{Dflash2CudaState, TargetWeights},
};

pub(super) type LayerKvCache = GenericLayerKvCache<CudaSlice<u8>>;

/// Default prefill chunk size on NVIDIA CUDA GPUs.
pub const DEFAULT_MG_CUDA_PREFILL_CHUNK: usize = MG_DEFAULT_PREFILL_CHUNK;

/// Maximum rows held simultaneously in the `[rows, vocab]` FP32 logits scratch buffer.
const MAX_MG_LOGIT_ROWS: usize = MG_MAX_LOGIT_ROWS;

/// Maximum `n_toks * n_splits` slots allocated in the Split-K attention partial buffers.
const MAX_MG_ATTN_PART_SLOTS: usize = MG_MAX_ATTN_PART_SLOTS;

/// Extra SWA ring slots beyond `sliding_window` (`2048 -> 2080`) so 16-token DFlash-2 verify
/// blocks never overwrite live historical SWA KV entries on draft rejection.
const SWA_RING_EXTRA: usize = MG_SWA_RING_EXTRA;

/// Prefill GEMM activation quantization path selected for `M >= 32` target layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PrefillPrecision {
    /// Unquantized BF16 activations (W4A16 MMA, universal fallback).
    W4a16,
    /// Ada `sm_89+` 660-TFLOPS FP8 E4M3 activations (W4A8 FP16-accum MMA + FP32 outer accum).
    W4a8,
    /// Blackwell `sm_120a` 1,068-TFLOPS NVFP4 block-scaled activations (W4A4 MMA).
    W4a4,
}

/// Cache key for persistent CUDA graphs covering the full 52-layer Muse Glimmer decode/verify
/// forward pass + final RMSNorm + LM head + optional argmax.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct MgDecodeGraphKey {
    /// Number of tokens processed in this step (`1..=MAX_MG_LOGIT_ROWS`).
    pub(super) batch: usize,
    /// `true` when all tokens address slot 0 (`slot_kv_stride = 0`, covering `B=1` plain decode
    /// and `M=16` DFlash-2 verify); `false` for contiguous multi-slot batched decode (`0..batch`).
    pub(super) single_slot_kv: bool,
    /// Split-K partition count for global NVFP4 attention (`0` for `GlobalBf16`).
    pub(super) n_splits_global: u32,
    /// Whether to pack the 5 DFlash-2 target hidden taps via `cuMemcpy2DAsync_v2`.
    pub(super) capture_taps: bool,
    /// Whether to launch `laminar_argmax_f32` after `lm_head`.
    pub(super) run_argmax: bool,
}

/// NVIDIA CUDA GPU backend for Meta Muse Glimmer 1.5 (+ optional DFlash-2 & 1M NVFP4 KV).
pub struct CudaMuseGlimmerBackend {
    pub(super) gpu: Gpu,
    cfg: MuseGlimmerConfig,
    weights: TargetWeights,
    kernels: MgKernels,
    kv_mode: MuseGlimmerKvMode,
    swa_ring_cap: usize,
    swa_slot_bytes: usize,
    kv_caches: Vec<LayerKvCache>,
    embed_staging: Vec<u8>,
    residual: CudaSlice<u8>,
    normed: CudaSlice<u8>,
    q_buf: CudaSlice<u8>,
    k_buf: CudaSlice<u8>,
    v_buf: CudaSlice<u8>,
    gate_buf: CudaSlice<u8>,
    attn_out: CudaSlice<u8>,
    sub_out: CudaSlice<u8>,
    mlp_act: CudaSlice<u8>,
    part_o: CudaSlice<f32>,
    part_ml: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    argmax_ids: CudaSlice<u32>,
    act_q_u8: CudaSlice<u8>,
    act_q_sc: CudaSlice<u8>,
    act_q_outer: CudaSlice<f32>,
    sample_draft_toks: CudaSlice<u32>,
    sample_q_rows: CudaSlice<f32>,
    sample_rng_u: CudaSlice<f32>,
    sample_out_accept: CudaSlice<u32>,
    sample_out_corr: CudaSlice<u32>,
    sample_out_bonus: CudaSlice<u32>,
    batch_pos_ids: CudaSlice<u32>,
    batch_slot_offsets: CudaSlice<u32>,
    use_w4a4: bool,
    prefill_prec: PrefillPrecision,
    lm_head_w4a4: bool,
    no_cuda_graph: bool,
    decode_graphs: GraphCache<MgDecodeGraphKey>,
    dflash: Option<Dflash2CudaState>,
    pub(super) vision: Option<MuseGlimmerVisionCuda>,
}

/// Complete NVIDIA CUDA runtime for Meta Muse Glimmer 1.5 (+ optional DFlash-2 & 1M NVFP4 KV).
pub type MuseGlimmerCudaModel = MuseGlimmerEngine<CudaMuseGlimmerBackend>;

impl MuseGlimmerCudaModel {
    /// Creates a single-stream CUDA Muse Glimmer 1.5 engine with optional DFlash-2 drafter.
    pub fn new(
        model_dir: impl AsRef<Path>,
        dflash_dir: Option<&Path>,
        kv_mode: MuseGlimmerKvMode,
        capacity: usize,
    ) -> Result<Self> {
        Self::new_batched(model_dir, dflash_dir, kv_mode, capacity, 1)
    }

    /// Creates a CUDA Muse Glimmer 1.5 engine with up to `max_batch` concurrent request slots
    /// (`1..=16`) sharing a contiguous `capacity`-token global KV pool (with dedicated per-slot
    /// SWA-2048+32 rings and optional solo DFlash-2 drafter on slot 0).
    #[expect(
        clippy::too_many_lines,
        reason = "loads Muse Glimmer config, weights, multi-slot KV caches, and scratch buffers"
    )]
    pub fn new_batched(
        model_dir: impl AsRef<Path>,
        dflash_dir: Option<&Path>,
        kv_mode: MuseGlimmerKvMode,
        capacity: usize,
        max_batch: usize,
    ) -> Result<Self> {
        let max_batch = max_batch.clamp(1, MAX_MG_LOGIT_ROWS);
        let cfg = MuseGlimmerConfig::load(model_dir.as_ref())?;
        let gpu = Gpu::new(0)?;
        let profile = ModelKernelProfile::MuseGlimmer(MuseGlimmerProfile {
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            n_layers: cfg.num_hidden_layers,
            rms_norm_eps: cfg.rms_norm_eps,
        });
        let modules = Cubins::for_profile(&profile)?;
        let kernels = MgKernels::load(gpu.context(), &modules)?;
        let stream = gpu.stream();
        let weights = TargetWeights::load(stream, model_dir.as_ref(), &cfg)?;
        let max_chunk = DEFAULT_MG_CUDA_PREFILL_CHUNK;
        let cap = capacity.max(cfg.sliding_window);
        let swa_ring_cap = cfg.sliding_window + SWA_RING_EXTRA;

        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let swa_slot_bytes = swa_ring_cap * kv_w * 2;

        let mut kv_caches = Vec::with_capacity(cfg.num_hidden_layers);
        let mut kv_bytes = 0usize;
        for &is_swa in &cfg.is_sliding {
            if is_swa {
                let bytes = swa_slot_bytes * max_batch;
                kv_bytes += bytes * 2;
                kv_caches.push(LayerKvCache::SwaBf16 {
                    k: stream.alloc_zeros::<u8>(bytes)?,
                    v: stream.alloc_zeros::<u8>(bytes)?,
                });
            } else {
                match kv_mode {
                    MuseGlimmerKvMode::Bf16 => {
                        let bytes = cap * kv_w * 2;
                        kv_bytes += bytes * 2;
                        kv_caches.push(LayerKvCache::GlobalBf16 {
                            k: stream.alloc_zeros::<u8>(bytes)?,
                            v: stream.alloc_zeros::<u8>(bytes)?,
                        });
                    }
                    MuseGlimmerKvMode::Nvfp4 => {
                        let data_bytes = cap * cfg.num_key_value_heads * 64;
                        let sc_bytes = cap * cfg.num_key_value_heads * 8;
                        kv_bytes += (data_bytes + sc_bytes) * 2;
                        kv_caches.push(LayerKvCache::GlobalNvfp4 {
                            k_u8: stream.alloc_zeros::<u8>(data_bytes)?,
                            k_sc: stream.alloc_zeros::<u8>(sc_bytes)?,
                            v_u8: stream.alloc_zeros::<u8>(data_bytes)?,
                            v_sc: stream.alloc_zeros::<u8>(sc_bytes)?,
                        });
                    }
                }
            }
        }
        eprintln!(
            "[muse-glimmer-cuda] allocated KV caches (cap={}, streams={}, swa_ring={}, mode={:?}): {:.2} GiB VRAM",
            cap,
            max_batch,
            swa_ring_cap,
            kv_mode,
            kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        let part_slots = MAX_MG_ATTN_PART_SLOTS.max(max_chunk);
        // Exact k256 Split-K W4A16 (0-ULP, 1.58-1.61 TB/s on RTX 5090) is default for decode on
        // both sm_120a and sm_89; Blackwell QAT-exact W4A4 prefill (1,068 TFLOPS) is default on
        // sm_120a (opt-out via SIPHON_MG_W4A4_PREFILL=0); Ada 660-TFLOPS W4A8 FP8-accum prefill is
        // default on sm_89+ when W4A4 prefill is off (opt-out via SIPHON_MG_W4A8_PREFILL=0); full
        // W4A4 remains opt-in via SIPHON_MG_W4A4=1.
        let caps = gpu.arch_caps();
        let supports_fp8 = caps.cc_major > 8 || (caps.cc_major == 8 && caps.cc_minor >= 9);
        let use_w4a4 =
            caps.block_scaled_mma && std::env::var("SIPHON_MG_W4A4").ok().as_deref() == Some("1");
        let use_w4a4_mlp_prefill = caps.block_scaled_mma
            && std::env::var("SIPHON_MG_W4A4_PREFILL").ok().as_deref() != Some("0");
        let use_w4a8_prefill = supports_fp8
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
        let dflash = match dflash_dir {
            Some(dir) => Some(Dflash2CudaState::load(stream, dir, &cfg, max_chunk)?),
            None => None,
        };
        let logit_rows = MAX_MG_LOGIT_ROWS.min(max_chunk);
        let max_df_blk = dflash.as_ref().map_or(16, |d| d.cfg.block_size.max(16));
        let max_df_slots = max_df_blk.saturating_sub(1).max(1);
        let max_df_cand = dflash.as_ref().map_or(16, |d| d.cfg.selector_top_k.max(16));
        if let Some(df) = dflash.as_ref() {
            ensure!(
                df.cfg.block_size <= logit_rows,
                "DFlash-2 block_size ({}) exceeds MAX_MG_LOGIT_ROWS ({logit_rows})",
                df.cfg.block_size
            );
        }

        let (act_q_u8_len, act_q_sc_len, act_q_outer_len) = if use_w4a4 {
            let max_k = (5 * h).max(inter);
            (
                (max_chunk * (max_k / 2)).max(if prefill_prec == PrefillPrecision::W4a8 {
                    max_chunk * inter.max(h)
                } else {
                    0
                }),
                max_chunk * (max_k / 16),
                max_chunk,
            )
        } else {
            match prefill_prec {
                PrefillPrecision::W4a4 => {
                    let max_k = inter.max(h);
                    (max_chunk * (max_k / 2), max_chunk * (max_k / 16), max_chunk)
                }
                PrefillPrecision::W4a8 => (max_chunk * inter.max(h), 1, max_chunk),
                PrefillPrecision::W4a16 => (1, 1, 1),
            }
        };

        let backend = CudaMuseGlimmerBackend {
            embed_staging: vec![0u8; max_chunk * h * 2],
            residual: stream.alloc_zeros::<u8>(max_chunk * h * 2)?,
            normed: stream.alloc_zeros::<u8>(max_chunk * h * 2)?,
            q_buf: stream.alloc_zeros::<u8>(max_chunk * q_w * 2)?,
            k_buf: stream.alloc_zeros::<u8>(max_chunk * kv_w * 2)?,
            v_buf: stream.alloc_zeros::<u8>(max_chunk * kv_w * 2)?,
            gate_buf: stream.alloc_zeros::<u8>(max_chunk * q_w * 2)?,
            attn_out: stream.alloc_zeros::<u8>(max_chunk * q_w * 2)?,
            sub_out: stream.alloc_zeros::<u8>(max_chunk * h * 2)?,
            mlp_act: stream.alloc_zeros::<u8>(max_chunk * inter * 2)?,
            part_o: stream
                .alloc_zeros::<f32>(part_slots * cfg.num_attention_heads * cfg.head_dim)?,
            part_ml: stream.alloc_zeros::<f32>(part_slots * cfg.num_attention_heads * 2)?,
            logits: stream.alloc_zeros::<f32>(logit_rows * cfg.vocab_size)?,
            argmax_ids: stream.alloc_zeros::<u32>(logit_rows)?,
            act_q_u8: stream.alloc_zeros::<u8>(act_q_u8_len)?,
            act_q_sc: stream.alloc_zeros::<u8>(act_q_sc_len)?,
            act_q_outer: stream.alloc_zeros::<f32>(act_q_outer_len)?,
            sample_draft_toks: stream.alloc_zeros::<u32>(max_df_slots)?,
            sample_q_rows: stream.alloc_zeros::<f32>(max_df_slots * max_df_cand)?,
            sample_rng_u: stream.alloc_zeros::<f32>(max_df_blk * 2)?,
            sample_out_accept: stream.alloc_zeros::<u32>(max_df_slots)?,
            sample_out_corr: stream.alloc_zeros::<u32>(max_df_slots)?,
            sample_out_bonus: stream.alloc_zeros::<u32>(1)?,
            batch_pos_ids: stream.alloc_zeros::<u32>(logit_rows)?,
            batch_slot_offsets: stream.alloc_zeros::<u32>(logit_rows)?,
            use_w4a4,
            prefill_prec,
            lm_head_w4a4,
            no_cuda_graph,
            decode_graphs: GraphCache::default(),
            gpu,
            cfg: cfg.clone(),
            weights,
            kernels,
            kv_mode,
            swa_ring_cap,
            swa_slot_bytes,
            kv_caches,
            dflash,
            vision: None,
        };
        let model = MuseGlimmerEngine::from_backend(backend, cfg, cap, max_batch, max_chunk);
        model.verify_vram_budget()?;
        Ok(model)
    }

    /// Formal static VRAM budget for the current engine configuration.
    #[must_use]
    pub fn vram_budget(&self) -> MuseGlimmerVramBudget {
        let b = self.backend();
        MuseGlimmerVramBudget::compute(
            self.config(),
            b.dflash.as_ref().map(|d| &d.cfg),
            b.vision.as_ref().map(MuseGlimmerVisionCuda::config),
            self.capacity(),
            self.max_batch(),
            self.kv_mode(),
        )
    }

    /// Exact sum of currently allocated persistent GPU device bytes across weights, KV, and scratch.
    #[must_use]
    pub fn actual_allocated_vram_bytes(&self) -> usize {
        self.backend().actual_allocated_vram_bytes()
    }

    fn verify_vram_budget(&self) -> Result<()> {
        let budget = self.vram_budget();
        let b = self.backend();
        let actual_target_w = b.weights.total_bytes;
        let actual_df_w = b.dflash.as_ref().map_or(0, |d| d.total_bytes);
        let actual_vis_w = b
            .vision
            .as_ref()
            .map_or(0, |v| v.weight_vram_bytes() + v.dequant_scratch_bytes());
        let actual_kv = b.actual_kv_vram_bytes();
        let actual_target_s = b.actual_target_scratch_vram_bytes();
        let actual_df_s = b
            .dflash
            .as_ref()
            .map_or(0, Dflash2CudaState::scratch_vram_bytes);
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
            "[muse-glimmer-cuda] VRAM budget verified: actual_idle={:.3} GiB <= static_alloc={:.3} GiB | idle_bound={:.3} GiB | worst_case_4k_peak_bound={:.3} GiB",
            actual_total as f64 / gib,
            budget.allocated_idle_vram_bytes() as f64 / gib,
            budget.idle_vram_bytes() as f64 / gib,
            budget.worst_case_peak_vram_bytes() as f64 / gib,
        );
        Ok(())
    }

    /// Loads and attaches the Muse Glimmer 1.5 CUDA perception (vision) encoder from `model_dir`.
    pub fn attach_vision(&mut self, model_dir: impl AsRef<Path>) -> Result<()> {
        let vis = MuseGlimmerVisionCuda::load(&self.backend().gpu, model_dir.as_ref())?;
        self.backend_mut().vision = Some(vis);
        self.verify_vram_budget()?;
        Ok(())
    }

    /// Whether the Muse Glimmer 1.5 vision encoder is attached.
    #[must_use]
    pub const fn has_vision(&self) -> bool {
        self.backend().vision.is_some()
    }
}

impl CudaMuseGlimmerBackend {
    fn actual_allocated_vram_bytes(&self) -> usize {
        self.weights.total_bytes
            + self.dflash.as_ref().map_or(0, |d| d.total_bytes)
            + self
                .vision
                .as_ref()
                .map_or(0, |v| v.weight_vram_bytes() + v.dequant_scratch_bytes())
            + self.actual_kv_vram_bytes()
            + self.actual_target_scratch_vram_bytes()
            + self
                .dflash
                .as_ref()
                .map_or(0, Dflash2CudaState::scratch_vram_bytes)
    }

    fn actual_kv_vram_bytes(&self) -> usize {
        self.kv_caches
            .iter()
            .map(LayerKvCache::byte_len)
            .sum::<usize>()
            + self
                .dflash
                .as_ref()
                .map_or(0, Dflash2CudaState::kv_vram_bytes)
    }

    fn actual_target_scratch_vram_bytes(&self) -> usize {
        self.residual.len()
            + self.normed.len()
            + self.q_buf.len()
            + self.k_buf.len()
            + self.v_buf.len()
            + self.gate_buf.len()
            + self.attn_out.len()
            + self.sub_out.len()
            + self.mlp_act.len()
            + self.part_o.len() * 4
            + self.part_ml.len() * 4
            + self.logits.len() * 4
            + self.argmax_ids.len() * 4
            + self.act_q_u8.len()
            + self.act_q_sc.len()
            + self.act_q_outer.len() * 4
            + self.sample_draft_toks.len() * 4
            + self.sample_q_rows.len() * 4
            + self.sample_rng_u.len() * 4
            + self.sample_out_accept.len() * 4
            + self.sample_out_corr.len() * 4
            + self.sample_out_bonus.len() * 4
            + self.batch_pos_ids.len() * 4
            + self.batch_slot_offsets.len() * 4
    }
}

impl MuseGlimmerBackend for CudaMuseGlimmerBackend {
    type VisionSpan = CudaSlice<u8>;

    fn backend_name(&self) -> &'static str {
        "muse_glimmer"
    }

    fn device_name(&self) -> String {
        self.gpu
            .context()
            .name()
            .unwrap_or_else(|_| "CUDA GPU".to_owned())
    }

    fn kv_mode(&self) -> MuseGlimmerKvMode {
        self.kv_mode
    }

    fn total_weight_bytes(&self) -> usize {
        self.weights.total_bytes + self.dflash.as_ref().map_or(0, |d| d.total_bytes)
    }

    fn max_batch_limit(&self) -> usize {
        MAX_MG_LOGIT_ROWS
    }

    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    fn dflash_spec(&self) -> Option<DflashSpec> {
        self.dflash.as_ref().map(|df| DflashSpec {
            block_size: df.cfg.block_size,
            num_draft_tokens: df.cfg.num_draft_tokens(),
            selector_top_k: df.cfg.selector_top_k,
        })
    }

    fn set_dflash_ctx_len(&mut self, ctx_len: usize) {
        if let Some(df) = self.dflash.as_mut() {
            df.ctx_len = ctx_len;
        }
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

    fn after_vision_prefill(&mut self) {
        let _ = self.gpu.trim_mem_pool();
    }

    fn forward_target_chunk(
        &mut self,
        tokens: &[u32],
        kv_mode: TargetKvMode<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        vision_spans: &[(usize, &Self::VisionSpan, usize)],
    ) -> Result<()> {
        self.forward_target_chunk_with_vision(
            tokens,
            kv_mode,
            compute_logits,
            all_rows_logits,
            run_argmax,
            vision_spans,
        )
    }

    fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
        let v = self.cfg.vocab_size;
        let mut host = vec![0.0_f32; rows * v];
        self.gpu
            .stream()
            .memcpy_dtoh(&self.logits.slice(0..rows * v), &mut host)?;
        Ok(host)
    }

    fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
        let mut ids = vec![0u32; rows];
        self.gpu
            .stream()
            .memcpy_dtoh(&self.argmax_ids.slice(0..rows), &mut ids)?;
        Ok(ids)
    }

    fn read_argmax_one(&self) -> Result<u32> {
        let mut out = [0u32; 1];
        self.gpu
            .stream()
            .memcpy_dtoh(&self.argmax_ids.slice(0..1), &mut out)?;
        Ok(out[0])
    }

    fn swa_snapshot_layout(&self, slot: usize) -> (usize, usize, Vec<usize>) {
        let swa_layers = self
            .kv_caches
            .iter()
            .filter(|c| matches!(c, LayerKvCache::SwaBf16 { .. }))
            .count();
        let df_bytes: Vec<usize> = if slot == 0 {
            self.dflash
                .as_ref()
                .map_or_else(Vec::new, |d| d.kv_k.iter().map(CudaSlice::len).collect())
        } else {
            Vec::new()
        };
        (swa_layers, self.swa_slot_bytes, df_bytes)
    }

    fn copy_swa_snapshot_to_host(&self, slot: usize, snap: &mut SwaPrefixSnapshot) -> Result<()> {
        let stream = self.gpu.stream();
        let swa_off = slot * self.swa_slot_bytes;
        let swa_end = swa_off + self.swa_slot_bytes;
        let mut s_idx = 0usize;
        for cache in &self.kv_caches {
            if let LayerKvCache::SwaBf16 { k, v } = cache {
                stream.memcpy_dtoh(&k.slice(swa_off..swa_end), &mut snap.swa_k[s_idx])?;
                stream.memcpy_dtoh(&v.slice(swa_off..swa_end), &mut snap.swa_v[s_idx])?;
                s_idx += 1;
            }
        }
        if slot == 0
            && let Some(df) = self.dflash.as_ref()
        {
            for (i, (k, v)) in df.kv_k.iter().zip(df.kv_v.iter()).enumerate() {
                stream.memcpy_dtoh(k, &mut snap.dflash_k[i])?;
                stream.memcpy_dtoh(v, &mut snap.dflash_v[i])?;
            }
        }
        Ok(())
    }

    fn restore_swa_snapshot_from_host(
        &mut self,
        slot: usize,
        snap: &SwaPrefixSnapshot,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        let swa_off = slot * self.swa_slot_bytes;
        let swa_end = swa_off + self.swa_slot_bytes;
        let mut s_idx = 0usize;
        for cache in &mut self.kv_caches {
            if let LayerKvCache::SwaBf16 { k, v } = cache {
                stream.memcpy_htod(&snap.swa_k[s_idx], &mut k.slice_mut(swa_off..swa_end))?;
                stream.memcpy_htod(&snap.swa_v[s_idx], &mut v.slice_mut(swa_off..swa_end))?;
                s_idx += 1;
            }
        }
        if slot == 0
            && let Some(df) = self.dflash.as_mut()
        {
            for (i, (k, v)) in df.kv_k.iter_mut().zip(df.kv_v.iter_mut()).enumerate() {
                stream.memcpy_htod(&snap.dflash_k[i], k)?;
                stream.memcpy_htod(&snap.dflash_v[i], v)?;
            }
        }
        Ok(())
    }

    fn commit_dflash_context(&mut self, pos0: usize, n_toks: usize) -> Result<()> {
        self.commit_dflash_context_cuda(pos0, n_toks)
    }

    fn draft_dflash_block(
        &mut self,
        anchor_tok: u32,
        temperature: f32,
        rng: &mut u64,
    ) -> Result<(Vec<u32>, Vec<[f32; 16]>)> {
        self.draft_dflash_block_cuda(anchor_tok, temperature, rng)
    }

    fn verify_dflash_stochastic(
        &mut self,
        draft_toks: &[u32],
        draft_q_rows: &[[f32; 16]],
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<(Vec<u32>, usize)> {
        self.verify_dflash_stochastic_cuda(draft_toks, draft_q_rows, sampling, rng)
    }
}
