//! Unified, statically-monomorphized [`LaminarDecoderBackend<D: DeviceDriver>`] implementing
//! [`super::DecoderBackend`] across CUDA, ROCm, Metal, and Vulkan.
//!
//! State is split cleanly into `driver: D` (declared first so persistent CUDA/HIP/Vulkan graphs
//! drop before any device buffers) and `state: DecoderState<D::Buf>`, enabling zero-overhead
//! closure-based decode-graph capture (`driver.run_or_capture_decode_graph(..., |drv| state.run_graph_body(drv, ...))`)
//! with disjoint borrows and zero `dyn` dispatch.

use std::{path::Path, time::Instant};

use anyhow::{Context as _, Result, ensure};
use siphon::{
    DecoderArchSpec, DecoderKvMode, FfnSpec, MixerSpec, PosEncSpec, QkNormSpec, arch_spec::TpShard,
    vision::PreparedImage,
};
use siphon_kernels::{
    CanonicalBundleSpec, CanonicalWeightPrecision,
    canonical_bundle_spec_for_generic_decoder_with_options,
};

use super::{
    DecoderBackend, DecoderKvAddressing, DecoderLoadOptions, EncodedVisionBatch,
    MAX_DECODER_LOGIT_ROWS, StageInput, StageRange, bf16_logits_to_f32_host,
    common::{
        AttnGeom, DecoderDimSummary, DecoderScratchSizes, DeviceEmbedTable, LoadedDecoderWeights,
        apply_max_layers, bucketed_attn_splits_16, copy_global_kv_rows_to_host,
        decoder_weight_bytes, first_of_slot_run, is_full_rope, le_bytes_to_f32_vec,
        le_bytes_to_u32_vec, load_and_validate_dense_gqa_spec,
        load_decoder_core_weights_sharded_quantized, lora_needs_sep_mlp, need_sep_mlp,
        open_decoder_checkpoint, resolve_prefill_chunk, resolve_stage,
        restore_global_kv_rows_from_host, validate_read_hidden_bf16, validate_stage_load_opts,
    },
    detect_loaded_weight_precisions,
    dflash_unified::{Dflash2UnifiedState, DflashDraftTarget},
    dfly2_unified::Dfly2UnifiedState,
    driver::{
        BufSlice, DecodeGraphKey, DeviceDriver, DriverAlloc, DriverCaps, GraphMode, KernelArgs,
        KernelId, KvStorage, LinearCtx, WideResidualArgs,
    },
    hy41_engram::Hy41EngramState,
    hy41_expert_cache::Int4G128ExpertSlruCache,
    layer_plan::{DeviceLoraState, HostQkNorms, KvSlotSlices, download_host_qk_norms},
    mistral5_cpu::embed_wide_init_cpu,
    norm_plus_one_flag,
};
use crate::{
    dflash2_generic::{Dflash2DraftStep, Dflash2Spec, Dflash2VerifyOutcome},
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{DeviceBuffer, GenericFfnWeights, GenericLayerWeights, LinearWeight},
    lora::LoraAdapter,
    weight_loader::DeviceAllocator,
};

/// Checkpoint weights and resolved metadata loaded onto a backend's allocator prior to compiling
/// the driver's canonical Laminar kernel bundle.
pub(super) struct LoadedStageCheckpoint<B> {
    pub(super) spec: DecoderArchSpec,
    pub(super) stage: StageRange,
    pub(super) dims: DecoderDimSummary,
    pub(super) embed_tokens: Option<DeviceEmbedTable<B>>,
    pub(super) layers: Vec<GenericLayerWeights<B>>,
    pub(super) final_norm: Option<B>,
    pub(super) final_read_logit: Option<[f32; 4]>,
    pub(super) hc_head: Option<crate::linear_weights::GenericIhcWeights<B>>,
    pub(super) hy41_engram: Option<Hy41EngramState<B>>,
    pub(super) lm_head: Option<LinearWeight<B>>,
    pub(super) lora_adapter: Option<LoraAdapter>,
    pub(super) bundle_spec: CanonicalBundleSpec,
    pub(super) tp_world_size: usize,
    pub(super) weight_load_secs: f64,
}

/// Loads `config.json`, opens safetensors shards, uploads stage weights via `weight_alloc`,
/// detects loaded weight precisions, and constructs the minimal [`CanonicalBundleSpec`].
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "shared stage checkpoint loader across CUDA (with optional TP), ROCm, Metal, and Vulkan"
)]
pub(super) fn load_stage_checkpoint<A: DeviceAllocator>(
    model_dir: &Path,
    opts: DecoderLoadOptions<'_>,
    weight_alloc: &A,
    tp: TpShard,
    allow_gpu_nvfp4_embed: bool,
    allow_nvfp4_kv: bool,
    allow_mistral5: bool,
    allow_lora: bool,
    require_device_zero: bool,
    backend_name: &str,
    extra_precisions: &[CanonicalWeightPrecision],
) -> Result<LoadedStageCheckpoint<A::Buf>> {
    let mut full_spec = load_and_validate_dense_gqa_spec(model_dir)?;
    apply_max_layers(&mut full_spec, opts.max_layers, opts.stage)?;
    let stage = resolve_stage(&full_spec, opts.stage)?;
    validate_stage_load_opts(opts, stage, require_device_zero, backend_name)?;
    ensure!(
        allow_lora || opts.lora_dir.is_none(),
        "{backend_name} does not yet support runtime LoRA adapters"
    );

    let (index, scheme) = open_decoder_checkpoint(model_dir, &full_spec)?;
    let t_weights = Instant::now();
    let embed_tokens = DeviceEmbedTable::load_for_stage(
        &index,
        weight_alloc,
        &full_spec,
        &scheme,
        stage,
        allow_gpu_nvfp4_embed,
    )?;

    let effective_kv_req = if allow_nvfp4_kv {
        opts.kv_mode
    } else {
        DecoderKvMode::Bf16
    };
    let spec = if tp.world_size > 1 {
        full_spec.shard_for_tp(tp)?
    } else {
        full_spec.clone()
    };
    let dims = DecoderDimSummary::from_spec_range(&spec, stage, effective_kv_req);
    ensure!(
        allow_mistral5 || !dims.has_mistral5_ops(),
        "{backend_name} does not yet support Mistral 5 frontier ops (`{}`)",
        spec.arch_name
    );

    let LoadedDecoderWeights {
        layers,
        final_norm,
        final_read_logit,
        hc_head,
        lm_head,
    } = load_decoder_core_weights_sharded_quantized(
        &index,
        weight_alloc,
        &full_spec,
        &scheme,
        stage,
        tp,
        opts.dense_quant,
        opts.lm_head_quant,
    )?;
    let engram_max_chunk = resolve_prefill_chunk(
        if backend_name.contains("Metal") {
            1024
        } else {
            512
        },
        64,
        true,
    );
    let hy41_engram = Hy41EngramState::try_load(
        model_dir,
        &index,
        weight_alloc,
        &full_spec,
        stage.start_layer,
        stage.end_layer,
        engram_max_chunk,
        opts.max_batch.max(1),
        opts.dense_quant,
    )?;
    let weight_load_secs = t_weights.elapsed().as_secs_f64();

    let lora_adapter = opts
        .lora_dir
        .map(|p| LoraAdapter::load(p, opts.lora_scale))
        .transpose()?;

    let (layers_nvfp4, has_bf16, has_fp8_b128) =
        detect_loaded_weight_precisions(&layers, lm_head.as_ref());
    let has_nvfp4_embed = embed_tokens
        .as_ref()
        .is_some_and(DeviceEmbedTable::is_gpu_nvfp4);
    let has_nvfp4 = layers_nvfp4 || has_nvfp4_embed;
    let is_dfly2_dir = opts.dflash_dir.is_some_and(siphon::Dfly2Spec::is_dfly2_dir);
    let include_dflash = opts.dflash_dir.is_some() && !is_dfly2_dir;
    let include_splitk = dims.has_nvfp4_kv || dims.has_gqa;
    let include_batched = allow_nvfp4_kv && (dims.has_nvfp4_kv || dims.has_weightless_128);
    let mut bundle_spec = canonical_bundle_spec_for_generic_decoder_with_options(
        &spec,
        has_nvfp4,
        has_bf16 || lora_adapter.is_some() || dims.has_mla || is_dfly2_dir,
        dims.kv_precision(),
        include_splitk,
        include_batched,
        has_nvfp4_embed,
        include_dflash,
    );
    if is_dfly2_dir || dims.has_ihc || dims.has_mla || has_fp8_b128 {
        bundle_spec.include_frontier_ops = true;
    }
    for &extra in extra_precisions {
        if !bundle_spec.weight_precisions.contains(&extra) {
            bundle_spec.weight_precisions.push(extra);
        }
    }

    Ok(LoadedStageCheckpoint {
        spec,
        stage,
        dims,
        embed_tokens,
        layers,
        final_norm,
        final_read_logit,
        hc_head,
        hy41_engram,
        lm_head,
        lora_adapter,
        bundle_spec,
        tp_world_size: tp.world_size,
        weight_load_secs,
    })
}

/// Device-resident weights, KV caches, activation scratch, LoRA state, and optional `DFlash-2`
/// drafter state held separately from the hardware [`DeviceDriver`] for disjoint borrowing.
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent runtime capability and fused-iHC pipeline flags"
)]
pub(super) struct DecoderState<B> {
    pub(super) spec: DecoderArchSpec,
    pub(super) stage: StageRange,
    pub(super) embed_tokens: Option<DeviceEmbedTable<B>>,
    pub(super) layers: Vec<GenericLayerWeights<B>>,
    pub(super) host_qk_norms: Vec<HostQkNorms>,
    pub(super) host_mla_kv_norms: Vec<Option<Vec<f32>>>,
    pub(super) host_router_biases: Vec<Option<Vec<u8>>>,
    pub(super) final_norm: Option<B>,
    pub(super) final_read_logit: Option<[f32; 4]>,
    pub(super) hc_head: Option<crate::linear_weights::GenericIhcWeights<B>>,
    pub(super) hy41_engram: Option<Hy41EngramState<B>>,
    pub(super) lm_head: Option<LinearWeight<B>>,
    #[cfg_attr(
        not(any(target_os = "linux", target_os = "windows")),
        expect(dead_code, reason = "used by CUDA VRAM budget verification")
    )]
    pub(super) target_weight_bytes: usize,
    pub(super) total_weight_bytes: usize,
    pub(super) kv_mode: DecoderKvMode,
    pub(super) capacity: usize,
    pub(super) max_chunk: usize,
    pub(super) swa_ring_cap: usize,
    pub(super) swa_slot_bytes: usize,
    pub(super) kv: KvStorage<B>,
    pub(super) tok_buf: Option<B>,
    pub(super) residual: B,
    pub(super) normed: B,
    pub(super) q_buf: B,
    pub(super) k_buf: B,
    pub(super) v_buf: B,
    pub(super) gate_buf: B,
    pub(super) attn_out: B,
    pub(super) sub_out: B,
    pub(super) mlp_gate_buf: B,
    pub(super) mlp_up_buf: B,
    pub(super) mlp_act: B,
    pub(super) mamba_proj_buf: B,
    pub(super) mamba_conv_out: B,
    pub(super) mamba_ssm_out: B,
    pub(super) mamba_norm_out: B,
    pub(super) moe_router_logits: B,
    pub(super) moe_topk_ids: B,
    pub(super) moe_topk_weights: B,
    pub(super) moe_expert_hidden: B,
    pub(super) moe_shared_out: B,
    pub(super) moe_latent_in: B,
    pub(super) moe_latent_out: B,
    pub(super) moe_csr_unique: B,
    pub(super) moe_csr_offsets: B,
    pub(super) moe_csr_sorted: B,
    pub(super) moe_csr_num_unique: B,
    pub(super) moe_down_out: B,
    pub(super) wide_streams: B,
    pub(super) wide_normed2: B,
    pub(super) ihc_streams: B,
    pub(super) ihc_post: B,
    pub(super) ihc_post_alt: B,
    pub(super) ihc_attn_pre_mixed: bool,
    pub(super) ihc_attn_normed_ready: bool,
    pub(super) mla_q_resid: B,
    pub(super) mla_kv_a: B,
    pub(super) mla_q_abs: B,
    pub(super) mla_head_out: B,
    pub(super) gdp_qkv_buf: B,
    pub(super) gdp_db_buf: B,
    pub(super) mixer_tmp: B,
    pub(super) dsa_idx_q_norm: B,
    pub(super) dsa_idx_q: B,
    pub(super) dsa_idx_kw: B,
    pub(super) dsa_idx_q_f32: B,
    pub(super) dsa_idx_weights_f32: B,
    pub(super) dsa_idx_scores: B,
    pub(super) dsa_topk: B,
    pub(super) dosa_cfg: crate::dosa_indexer::DosaIndexerConfig,
    pub(super) part_o: B,
    pub(super) part_ml: B,
    pub(super) logits_bf16: B,
    pub(super) logits_f32: B,
    pub(super) argmax_ids: B,
    pub(super) batch_pos_ids: B,
    pub(super) batch_slot_offsets: B,
    pub(super) host_embed_scratch: Vec<u8>,
    pub(super) host_logits_f32: Vec<f32>,
    pub(super) host_argmax_ids: Vec<u32>,
    pub(super) host_logits_valid: bool,
    pub(super) dflash: Option<Dflash2UnifiedState<B>>,
    pub(super) dfly2: Option<Dfly2UnifiedState<B>>,
    pub(super) hy41_expert_cache: Option<Int4G128ExpertSlruCache<B>>,
    pub(super) last_chunk_normed: Vec<u8>,
    pub(super) last_anchor_hidden: Vec<Vec<u8>>,
    /// Device-resident `[rows, H]` BF16 copy of `final_norm` output from the most recent chunk
    /// (zero-sync GPU handoff to `DFly2.1` without breaking the target command buffer before `lm_head`).
    pub(super) last_chunk_normed_gpu: Option<B>,
    /// Device-resident per-slot `[H]` BF16 anchor hidden state for `DFly2.1`.
    pub(super) last_anchor_hidden_gpu: Vec<B>,
    pub(super) lora: Option<DeviceLoraState<B>>,
    pub(super) lora_token_mask: Option<Vec<bool>>,
    /// Lazy column-major `[K, N]` transposed shadows for experimental ReLU² active-K
    /// zero-weight-skipping (`SIPHON_EXPERIMENTAL_RELU2_SPARSE=1`), indexed by `local_l`.
    /// Tuple: `(w_kn, optional_int8_scales_ref_is_on_orig, out_dim, in_dim)`.
    pub(super) relu2_sparse_down_w: Vec<Option<(B, usize, usize)>>,
    pub(super) relu2_sparse_shared_w: Vec<Option<(B, usize, usize)>>,
    pub(super) can_use_decode_graph: bool,
    pub(super) moe_shared_pending: bool,
    pub(super) tp_world_size: usize,
}

/// Statically-monomorphized unified GPU decoder backend driven by [`DeviceDriver`].
///
/// Field ordering guarantee: `driver` is declared **first** so driver-owned persistent decode
/// graphs (CUDA/HIP/Vulkan) are destroyed before any device buffers in `state` drop.
pub struct LaminarDecoderBackend<D: DeviceDriver> {
    pub(super) driver: D,
    pub(super) state: DecoderState<D::Buf>,
}

impl<D: DeviceDriver> LaminarDecoderBackend<D> {
    /// Assembles a ready-to-run [`LaminarDecoderBackend<D>`] from a compiled `driver` and
    /// [`LoadedStageCheckpoint`], allocating KV caches, activation scratch, optional LoRA state,
    /// and optional `DFlash-2` speculative drafter.
    #[expect(
        clippy::too_many_lines,
        reason = "allocates unified KV caches, activation scratch, LoRA, DFlash-2, and host QK-norm shadow weights"
    )]
    pub(super) fn assemble(
        mut driver: D,
        loaded: LoadedStageCheckpoint<D::Buf>,
        opts: DecoderLoadOptions<'_>,
        t_start: Instant,
    ) -> Result<Self> {
        let caps = driver.caps();
        let LoadedStageCheckpoint {
            spec,
            stage,
            dims,
            embed_tokens,
            layers,
            final_norm,
            final_read_logit,
            hc_head,
            hy41_engram,
            lm_head,
            lora_adapter,
            tp_world_size,
            weight_load_secs,
            ..
        } = loaded;

        let max_batch = opts.max_batch.clamp(1, caps.max_batch_limit);
        let max_chunk = resolve_prefill_chunk(caps.default_prefill_chunk, 64, true);
        let sizing = dims.kv_sizing(opts.capacity);
        let kv_mode = if caps.allow_nvfp4_kv && dims.has_nvfp4_kv {
            DecoderKvMode::Nvfp4
        } else {
            DecoderKvMode::Bf16
        };

        let dev_alloc = DriverAlloc(&driver);
        let kv = KvStorage::allocate(
            &spec,
            &dev_alloc,
            sizing,
            sizing.capacity,
            max_batch,
            kv_mode,
            caps,
            stage,
        )?;

        let sep_mlp = need_sep_mlp(&layers) || lora_needs_sep_mlp(lora_adapter.as_ref());
        let need_bf16_logits = !matches!(lm_head, Some(LinearWeight::Nvfp4(_)));
        let scratch = DecoderScratchSizes::from_dims(
            &spec,
            &dims,
            max_chunk,
            sep_mlp,
            need_bf16_logits,
            stage.has_lm_head,
            caps.min_scratch_bytes,
        );

        let min_b = caps.min_scratch_bytes;
        let part_splits = caps.max_attn_splits as usize;
        let need_splitk_scratch =
            dims.has_nvfp4_kv || driver.has_kernel(KernelId::GqaAttnBf16Splitk);
        let part_slots = if need_splitk_scratch && part_splits > 1 {
            (max_batch.max(MAX_DECODER_LOGIT_ROWS) * part_splits)
                .min(siphon::MAX_ATTN_PART_SLOTS)
                .max(max_chunk)
        } else {
            0
        };
        let part_o_bytes = if dims.max_q_w > 0 && part_slots > 0 {
            (part_slots * dims.max_q_w * 4).max(min_b)
        } else {
            min_b
        };
        let part_ml_bytes = if dims.max_n_q > 0 && part_slots > 0 {
            (part_slots * dims.max_n_q * 2 * 4).max(min_b)
        } else {
            min_b
        };
        let dsa_scores_bytes = if dims.has_dsa {
            (max_chunk * sizing.capacity * 4).max(min_b)
        } else if dims.has_mla_indexer {
            let kpool = dims.min_mla_idx_kpool.max(1);
            let init_groups = (sizing.capacity / kpool).min(8192).max(dims.max_dsa_topk);
            (max_chunk * init_groups * 4).max(min_b)
        } else {
            min_b
        };

        let tok_buf = if embed_tokens
            .as_ref()
            .is_some_and(DeviceEmbedTable::is_gpu_nvfp4)
        {
            Some(driver.alloc_zeros((max_chunk * 4).max(min_b))?)
        } else {
            None
        };

        let residual = driver.alloc_zeros(scratch.hidden_bytes)?;
        let normed = driver.alloc_zeros(scratch.hidden_bytes)?;
        let q_buf = driver.alloc_zeros(scratch.q_bytes)?;
        let k_buf = driver.alloc_zeros(scratch.kv_bytes)?;
        let v_buf = driver.alloc_zeros(scratch.kv_bytes)?;
        let gate_buf = driver.alloc_zeros(scratch.q_bytes)?;
        let attn_out = driver.alloc_zeros(scratch.q_bytes)?;
        let sub_out = driver.alloc_zeros(scratch.hidden_bytes)?;
        let mlp_gate_buf = driver.alloc_zeros(scratch.mlp_sep_bytes)?;
        let mlp_up_buf = driver.alloc_zeros(scratch.mlp_sep_bytes)?;
        let mlp_act = driver.alloc_zeros(scratch.mlp_act_bytes)?;
        let mamba_proj_buf = driver.alloc_zeros(scratch.mamba_proj_bytes)?;
        let mamba_conv_out = driver.alloc_zeros(scratch.mamba_conv_bytes)?;
        let mamba_ssm_out = driver.alloc_zeros(scratch.mamba_din_bytes)?;
        let mamba_norm_out = driver.alloc_zeros(scratch.mamba_din_bytes)?;
        let moe_router_logits = driver.alloc_zeros(scratch.moe_router_logits_bytes)?;
        let moe_topk_ids = driver.alloc_zeros(scratch.moe_topk_bytes)?;
        let moe_topk_weights = driver.alloc_zeros(scratch.moe_topk_bytes)?;
        let moe_expert_hidden = driver.alloc_zeros(scratch.moe_expert_hidden_bytes)?;
        let moe_shared_out = driver.alloc_zeros(scratch.moe_shared_bytes)?;
        let moe_latent_in = driver.alloc_zeros(scratch.moe_latent_bytes)?;
        let moe_latent_out = driver.alloc_zeros(scratch.moe_latent_bytes)?;
        let max_csr_exp = spec
            .layers
            .iter()
            .filter_map(|l| match l.ffn {
                Some(siphon::FfnSpec::Moe { num_experts, .. }) => Some(num_experts),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            .min(512);
        let max_moe_exp_in = spec
            .layers
            .iter()
            .filter_map(|l| match l.ffn {
                Some(siphon::FfnSpec::Moe { latent_dim, .. }) => {
                    Some(latent_dim.unwrap_or(spec.hidden))
                }
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let max_csr_top_k = spec
            .layers
            .iter()
            .filter_map(|l| match l.ffn {
                Some(siphon::FfnSpec::Moe { top_k, .. }) => Some(top_k),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let moe_csr_unique = driver.alloc_zeros((max_csr_exp * 4).max(min_b))?;
        let moe_csr_offsets = driver.alloc_zeros(((max_csr_exp + 1) * 4).max(min_b))?;
        let moe_csr_sorted = driver.alloc_zeros(scratch.moe_topk_bytes)?;
        let moe_csr_num_unique = driver.alloc_zeros(min_b)?;
        let moe_down_out =
            driver.alloc_zeros((max_chunk * max_csr_top_k * max_moe_exp_in * 2).max(min_b))?;
        let wide_streams = driver.alloc_zeros(scratch.wide_streams_bytes)?;
        let wide_normed2 = driver.alloc_zeros(scratch.wide_normed2_bytes)?;
        let ihc_streams = driver.alloc_zeros(scratch.ihc_streams_bytes)?;
        let ihc_post = driver.alloc_zeros(scratch.ihc_post_bytes)?;
        let ihc_post_alt = driver.alloc_zeros(scratch.ihc_post_bytes)?;
        let mla_q_resid = driver.alloc_zeros(scratch.mla_q_resid_bytes)?;
        let mla_kv_a = driver.alloc_zeros(scratch.mla_kv_a_bytes)?;
        let mla_q_abs = driver.alloc_zeros(scratch.mla_q_abs_bytes)?;
        let mla_head_out = driver.alloc_zeros(scratch.mla_q_abs_bytes)?;
        let gdp_qkv_buf = driver.alloc_zeros(scratch.gdp_qkv_bytes)?;
        let gdp_db_buf = driver.alloc_zeros(scratch.gdp_db_bytes)?;
        let mixer_tmp = driver.alloc_zeros(scratch.mixer_tmp_bytes)?;
        let dsa_idx_q_norm = driver.alloc_zeros(scratch.dsa_idx_q_norm_bytes)?;
        let dsa_idx_q = driver.alloc_zeros(scratch.dsa_idx_q_bytes)?;
        let dsa_idx_kw = driver.alloc_zeros(scratch.dsa_idx_kw_bytes)?;
        let dsa_idx_q_f32 = driver.alloc_zeros(scratch.dsa_idx_q_f32_bytes)?;
        let dsa_idx_weights_f32 = driver.alloc_zeros(scratch.dsa_idx_weights_f32_bytes)?;
        let dsa_idx_scores = driver.alloc_zeros(dsa_scores_bytes)?;
        let dsa_topk = driver.alloc_zeros(scratch.dsa_topk_bytes)?;
        let dosa_cfg = crate::dosa_indexer::DosaIndexerConfig::from_env();
        let part_o = driver.alloc_zeros(part_o_bytes)?;
        let part_ml = driver.alloc_zeros(part_ml_bytes)?;
        let logits_bf16 = driver.alloc_zeros(scratch.logits_bf16_bytes)?;
        let logits_f32 = driver.alloc_zeros(scratch.logits_f32_bytes)?;
        let argmax_ids = driver.alloc_host_visible_zeros((scratch.logit_rows * 4).max(min_b))?;
        let batch_pos_ids = driver.alloc_zeros((MAX_DECODER_LOGIT_ROWS * 4).max(min_b))?;
        let batch_slot_offsets = driver.alloc_zeros((MAX_DECODER_LOGIT_ROWS * 4).max(min_b))?;

        let lora = lora_adapter
            .as_ref()
            .map(|la| DeviceLoraState::from_adapter(&DriverAlloc(&driver), la, stage, max_chunk))
            .transpose()?;

        let has_host_moe = layers.iter().any(|l| {
            matches!(
                l.ffn,
                Some(GenericFfnWeights::Moe(ref mw))
                    if matches!(
                        mw.expert_up_slab,
                        crate::linear_weights::StackedExpertWeights::Int4G128HostOffloaded { .. }
                    )
            )
        });
        let (dflash, dfly2) = match opts.dflash_dir {
            Some(dir) if siphon::Dfly2Spec::is_dfly2_dir(dir) => (
                None,
                Some(Dfly2UnifiedState::load(
                    &mut driver,
                    dir,
                    embed_tokens.as_ref(),
                    !has_host_moe,
                    opts.dense_quant,
                )?),
            ),
            Some(dir) => (
                Some(Dflash2UnifiedState::load(
                    &mut driver,
                    dir,
                    &spec,
                    max_chunk,
                    max_batch,
                )?),
                None,
            ),
            None => (None, None),
        };

        let host_qk_norms = download_host_qk_norms(&layers, |buf| {
            let mut out = vec![0u8; buf.byte_len()];
            driver.copy_dtoh_sync(buf, 0, &mut out)?;
            Ok::<_, anyhow::Error>(out)
        })?;
        let mut host_mla_kv_norms = Vec::with_capacity(layers.len());
        for lw in &layers {
            if let crate::linear_weights::GenericMixerWeights::Mla(ref mla) = lw.mixer {
                let mut raw = vec![0u8; mla.kv_a_norm.byte_len()];
                driver.copy_dtoh_sync(&mla.kv_a_norm, 0, &mut raw)?;
                let vals: Vec<f32> = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| half::bf16::from_le_bytes(*c).to_f32())
                    .collect();
                host_mla_kv_norms.push(Some(vals));
            } else {
                host_mla_kv_norms.push(None);
            }
        }
        let mut host_router_biases = Vec::with_capacity(layers.len());
        for lw in &layers {
            if let Some(GenericFfnWeights::Moe(ref mw)) = lw.ffn
                && mw.router_bias.byte_len() > 0
            {
                let mut raw = vec![0u8; mw.router_bias.byte_len()];
                driver.copy_dtoh_sync(&mw.router_bias, 0, &mut raw)?;
                host_router_biases.push(Some(raw));
            } else {
                host_router_biases.push(None);
            }
        }

        let max_top_k = spec
            .layers
            .iter()
            .filter_map(|l| match l.ffn {
                Some(FfnSpec::Moe { top_k, .. }) => Some(top_k),
                _ => None,
            })
            .max()
            .unwrap_or(1);
        let hy41_expert_cache = Int4G128ExpertSlruCache::try_new(&driver, &layers, max_top_k)?;

        let target_weight_bytes = decoder_weight_bytes(
            embed_tokens
                .as_ref()
                .map_or(0, DeviceEmbedTable::gpu_byte_len),
            &layers,
            final_norm.as_ref(),
            lm_head.as_ref(),
        ) + hy41_expert_cache
            .as_ref()
            .map_or(0, Int4G128ExpertSlruCache::total_device_bytes);
        let total_weight_bytes = target_weight_bytes
            + hc_head
                .as_ref()
                .map_or(0, crate::linear_weights::GenericIhcWeights::byte_len)
            + hy41_engram
                .as_ref()
                .map_or(0, Hy41EngramState::total_gpu_bytes)
            + dflash.as_ref().map_or(0, Dflash2UnifiedState::total_bytes)
            + dfly2.as_ref().map_or(0, Dfly2UnifiedState::total_bytes)
            + lora.as_ref().map_or(0, |l| l.total_bytes);

        let can_use_decode_graph =
            Self::compute_can_use_decode_graph(&driver, &spec, stage, lm_head.as_ref(), caps);

        let host_embed_scratch = vec![0u8; scratch.hidden_bytes];
        let host_logits_f32 = if stage.has_lm_head {
            vec![0.0_f32; scratch.logit_rows * spec.vocab]
        } else {
            Vec::new()
        };
        let host_argmax_ids = vec![0u32; scratch.logit_rows];

        let last_chunk_normed_gpu = if dfly2.is_some() {
            Some(driver.alloc_zeros((8 * spec.hidden * 2).max(16))?)
        } else {
            None
        };
        let last_anchor_hidden_gpu = if dfly2.is_some() {
            (0..max_batch)
                .map(|_| driver.alloc_zeros((spec.hidden * 2).max(16)))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };

        let mut relu2_sparse_down_w: Vec<Option<(D::Buf, usize, usize)>> =
            (0..stage.len()).map(|_| None).collect();
        let mut relu2_sparse_shared_w: Vec<Option<(D::Buf, usize, usize)>> =
            (0..stage.len()).map(|_| None).collect();
        if driver.supports_relu2_sparse_colmajor() {
            let t_sp = Instant::now();
            let mut n_transposed = 0usize;
            let mut sp_bytes = 0usize;
            for (local_l, lw) in layers.iter().enumerate() {
                let global_l = stage.start_layer + local_l;
                match (&spec.layers[global_l].ffn, &lw.ffn) {
                    (
                        Some(siphon::FfnSpec::DenseRelu2 { .. }),
                        Some(GenericFfnWeights::Dense(dw)),
                    ) => {
                        if let Some(r) = super::unified_ffn::ensure_relu2_sparse_col_weight(
                            &mut driver,
                            &dw.down,
                            &mut relu2_sparse_down_w[local_l],
                        )? {
                            n_transposed += 1;
                            sp_bytes += r.w_kn.byte_len();
                        }
                    }
                    (Some(siphon::FfnSpec::Moe { .. }), Some(GenericFfnWeights::Moe(mw))) => {
                        if let Some(ref sd) = mw.shared_down
                            && let Some(r) = super::unified_ffn::ensure_relu2_sparse_col_weight(
                                &mut driver,
                                sd,
                                &mut relu2_sparse_shared_w[local_l],
                            )?
                        {
                            n_transposed += 1;
                            sp_bytes += r.w_kn.byte_len();
                        }
                    }
                    _ => {}
                }
            }
            if n_transposed > 0 {
                eprintln!(
                    "[{}] experimental ReLU² zero-skip: pre-transposed {} down_proj weights ({:.1} MiB) in {:.2}s",
                    caps.backend_name,
                    n_transposed,
                    sp_bytes as f64 / (1024.0 * 1024.0),
                    t_sp.elapsed().as_secs_f64(),
                );
            }
        }

        driver.sync()?;
        eprintln!(
            "[{}] loaded `{}` ({} layers, stage {}..{}, hidden={}, vocab={}, kv={:?}, cap={}, weights={:.2} GiB in {:.2}s, total {:.2}s)",
            caps.backend_name,
            spec.arch_name,
            spec.layers.len(),
            stage.start_layer,
            stage.end_layer,
            spec.hidden,
            spec.vocab,
            kv_mode,
            sizing.capacity,
            total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            weight_load_secs,
            t_start.elapsed().as_secs_f64(),
        );

        let state = DecoderState {
            spec,
            stage,
            embed_tokens,
            layers,
            host_qk_norms,
            host_mla_kv_norms,
            host_router_biases,
            final_norm,
            final_read_logit,
            hc_head,
            hy41_engram,
            lm_head,
            target_weight_bytes,
            total_weight_bytes,
            kv_mode,
            capacity: sizing.capacity,
            max_chunk,
            swa_ring_cap: sizing.swa_ring_cap,
            swa_slot_bytes: sizing.swa_slot_bytes,
            kv,
            tok_buf,
            residual,
            normed,
            q_buf,
            k_buf,
            v_buf,
            gate_buf,
            attn_out,
            sub_out,
            mlp_gate_buf,
            mlp_up_buf,
            mlp_act,
            mamba_proj_buf,
            mamba_conv_out,
            mamba_ssm_out,
            mamba_norm_out,
            moe_router_logits,
            moe_topk_ids,
            moe_topk_weights,
            moe_expert_hidden,
            moe_shared_out,
            moe_latent_in,
            moe_latent_out,
            moe_csr_unique,
            moe_csr_offsets,
            moe_csr_sorted,
            moe_csr_num_unique,
            moe_down_out,
            wide_streams,
            wide_normed2,
            ihc_streams,
            ihc_post,
            ihc_post_alt,
            ihc_attn_pre_mixed: false,
            ihc_attn_normed_ready: false,
            mla_q_resid,
            mla_kv_a,
            mla_q_abs,
            mla_head_out,
            gdp_qkv_buf,
            gdp_db_buf,
            mixer_tmp,
            dsa_idx_q_norm,
            dsa_idx_q,
            dsa_idx_kw,
            dsa_idx_q_f32,
            dsa_idx_weights_f32,
            dsa_idx_scores,
            dsa_topk,
            dosa_cfg,
            part_o,
            part_ml,
            logits_bf16,
            logits_f32,
            argmax_ids,
            batch_pos_ids,
            batch_slot_offsets,
            host_embed_scratch,
            host_logits_f32,
            host_argmax_ids,
            host_logits_valid: false,
            dflash,
            dfly2,
            hy41_expert_cache,
            last_chunk_normed: Vec::new(),
            last_anchor_hidden: vec![Vec::new(); max_batch],
            last_chunk_normed_gpu,
            last_anchor_hidden_gpu,
            lora,
            lora_token_mask: None,
            relu2_sparse_down_w,
            relu2_sparse_shared_w,
            can_use_decode_graph,
            moe_shared_pending: false,
            tp_world_size,
        };
        Ok(Self { driver, state })
    }

    fn compute_can_use_decode_graph(
        driver: &D,
        spec: &DecoderArchSpec,
        stage: StageRange,
        lm_head: Option<&LinearWeight<D::Buf>>,
        caps: DriverCaps,
    ) -> bool {
        if !driver.graphs_enabled() || spec.residual_streams > 1 {
            return false;
        }
        match caps.graph_mode {
            GraphMode::None => false,
            GraphMode::BatchedDevicePos => {
                let lm_ok = !stage.has_lm_head || matches!(lm_head, Some(LinearWeight::Nvfp4(_)));
                let layers_ok =
                    spec.layers[stage.start_layer..stage.end_layer]
                        .iter()
                        .all(|lspec| {
                            let mixer_ok = match &lspec.mixer {
                                MixerSpec::None => caps.max_graph_batch == 1,
                                MixerSpec::GqaAttn {
                                    n_q,
                                    n_kv,
                                    head_dim,
                                    pos_enc,
                                    qk_norm,
                                    ..
                                } => {
                                    let dim_ok = if caps.gpu_attn_exact_128 {
                                        *head_dim == 128 && (*n_q / *n_kv) <= 16
                                    } else {
                                        *head_dim <= caps.max_gpu_attn_head_dim
                                    };
                                    let rope_ok = matches!(pos_enc, PosEncSpec::None)
                                        || is_full_rope(pos_enc);
                                    dim_ok
                                        && rope_ok
                                        && matches!(qk_norm, QkNormSpec::Weightless { .. })
                                }
                                _ => false,
                            };
                            let ffn_ok = match &lspec.ffn {
                                None | Some(FfnSpec::Moe { .. }) => caps.max_graph_batch == 1,
                                Some(FfnSpec::DenseSwiGlu { .. }) => true,
                                Some(FfnSpec::DenseRelu2 { tanh_clamp, .. }) => {
                                    caps.max_graph_batch == 1 && tanh_clamp.is_none()
                                }
                            };
                            mixer_ok && ffn_ok
                        });
                lm_ok
                    && layers_ok
                    && driver.has_kernel(KernelId::QkNormRopeKvBf16Batched)
                    && driver.has_kernel(KernelId::GqaAttnBf16Batched)
            }
            GraphMode::SingleSlotPatchedPos => {
                let lm_ok = !stage.has_lm_head
                    || matches!(
                        lm_head,
                        Some(LinearWeight::Nvfp4(_) | LinearWeight::Bf16 { .. })
                    );
                let has_weighted_qk =
                    caps.gpu_weighted_qk_norm && driver.has_kernel(KernelId::DflashQkNormRopeKv);
                let has_plain_rope = driver.has_kernel(KernelId::RopeKvBf16);
                let layers_ok =
                    spec.layers[stage.start_layer..stage.end_layer]
                        .iter()
                        .all(|lspec| {
                            let mixer_ok = match &lspec.mixer {
                                MixerSpec::GqaAttn {
                                    head_dim,
                                    pos_enc,
                                    qk_norm,
                                    ..
                                } => {
                                    *head_dim > 0
                                        && head_dim.is_multiple_of(2)
                                        && *head_dim <= caps.max_gpu_attn_head_dim
                                        && match qk_norm {
                                            QkNormSpec::Weightless { .. } => {
                                                matches!(pos_enc, PosEncSpec::None)
                                                    || is_full_rope(pos_enc)
                                            }
                                            QkNormSpec::RmsNorm { .. } => {
                                                has_weighted_qk && is_full_rope(pos_enc)
                                            }
                                            QkNormSpec::None => {
                                                has_plain_rope && is_full_rope(pos_enc)
                                            }
                                            QkNormSpec::L2Clip { .. } => false,
                                        }
                                }
                                _ => false,
                            };
                            mixer_ok && matches!(lspec.ffn, Some(FfnSpec::DenseSwiGlu { .. }))
                        });
                lm_ok && layers_ok
            }
        }
    }

    /// Configured global KV token capacity.
    #[inline]
    #[must_use]
    pub(super) const fn capacity(&self) -> usize {
        self.state.capacity
    }

    /// Preferred prefill chunk size.
    #[cfg(any(target_os = "macos", feature = "vulkan"))]
    #[inline]
    #[must_use]
    pub(super) const fn max_chunk(&self) -> usize {
        self.state.max_chunk
    }

    /// Exact sum of persistent KV device bytes (target + optional DFlash-2 rings).
    #[cfg_attr(
        not(any(target_os = "linux", target_os = "windows")),
        expect(dead_code, reason = "used by CUDA VRAM budget telemetry")
    )]
    #[must_use]
    pub(super) fn actual_kv_vram_bytes(&self) -> usize {
        self.state.kv.total_byte_len()
            + self
                .state
                .dflash
                .as_ref()
                .map_or(0, Dflash2UnifiedState::kv_vram_bytes)
    }

    /// Exact sum of target activation scratch device bytes.
    #[cfg_attr(
        not(any(target_os = "linux", target_os = "windows")),
        expect(dead_code, reason = "used by CUDA VRAM budget telemetry")
    )]
    #[must_use]
    pub(super) fn actual_target_scratch_vram_bytes(&self) -> usize {
        let s = &self.state;
        let b = |buf: &D::Buf| buf.byte_len();
        s.tok_buf.as_ref().map_or(0, DeviceBuffer::byte_len)
            + b(&s.residual)
            + b(&s.normed)
            + b(&s.q_buf)
            + b(&s.k_buf)
            + b(&s.v_buf)
            + b(&s.gate_buf)
            + b(&s.attn_out)
            + b(&s.sub_out)
            + b(&s.mlp_gate_buf)
            + b(&s.mlp_up_buf)
            + b(&s.mlp_act)
            + b(&s.mamba_proj_buf)
            + b(&s.mamba_conv_out)
            + b(&s.mamba_ssm_out)
            + b(&s.mamba_norm_out)
            + b(&s.moe_router_logits)
            + b(&s.moe_topk_ids)
            + b(&s.moe_topk_weights)
            + b(&s.moe_expert_hidden)
            + b(&s.moe_shared_out)
            + b(&s.moe_latent_in)
            + b(&s.moe_latent_out)
            + b(&s.wide_streams)
            + b(&s.wide_normed2)
            + b(&s.gdp_qkv_buf)
            + b(&s.gdp_db_buf)
            + b(&s.mixer_tmp)
            + b(&s.dsa_idx_q_norm)
            + b(&s.dsa_idx_q)
            + b(&s.dsa_idx_kw)
            + b(&s.dsa_idx_scores)
            + b(&s.dsa_topk)
            + b(&s.part_o)
            + b(&s.part_ml)
            + b(&s.logits_bf16)
            + b(&s.logits_f32)
            + b(&s.argmax_ids)
            + b(&s.batch_pos_ids)
            + b(&s.batch_slot_offsets)
            + s.dflash
                .as_ref()
                .map_or(0, Dflash2UnifiedState::verify_scratch_vram_bytes)
            + self.driver.extra_scratch_vram_bytes()
    }

    /// Core unified forward pass shared across CUDA, ROCm, Metal, and Vulkan.
    #[expect(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "orchestrates graph fast path, embedding/vision splicing, layer loop, and LM head"
    )]
    pub(super) fn forward_chunk_impl(
        &mut self,
        input: StageInput<'_>,
        n_toks: usize,
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        vision_spans: &[(usize, &D::VisionSpan, usize)],
    ) -> Result<()> {
        let driver = &mut self.driver;
        let st = &mut self.state;
        ensure!(n_toks > 0, "forward_chunk requires at least one token");
        ensure!(
            n_toks <= st.max_chunk,
            "chunk length {n_toks} exceeds max_chunk {}",
            st.max_chunk
        );
        let max_slots = st.last_anchor_hidden.len().max(1);
        let max_window = st.swa_ring_cap.saturating_sub(siphon::SWA_RING_EXTRA);
        validate_kv_addressing(
            kv_mode,
            n_toks,
            max_slots,
            st.capacity,
            st.swa_ring_cap,
            max_window,
        )?;
        st.host_logits_valid = false;
        let h = st.spec.hidden;
        let caps = driver.caps();

        // Flush any deferred DFlash-2 tap pack before overwriting `tap_bufs`.
        if caps.dflash_deferred_pack
            && let Some(ref mut df) = st.dflash
        {
            df.flush_pending_if_any(driver, &st.normed, &st.sub_out, &st.k_buf, &st.v_buf)?;
        }

        // Fast persistent decode-graph path (CUDA Graphs, ROCm HIP Graphs, Vulkan CachedDecodeGraph).
        if vision_spans.is_empty()
            && let Some((key, pos0, pos_host, off_host)) = st.try_plan_decode_graph(
                driver,
                n_toks,
                kv_mode,
                compute_logits,
                all_rows_logits,
                run_argmax,
            )
        {
            st.upload_stage_input(driver, input, n_toks)?;
            if caps.graph_mode == GraphMode::BatchedDevicePos {
                let mut pos_bytes = [0u8; MAX_DECODER_LOGIT_ROWS * 4];
                let mut off_bytes = [0u8; MAX_DECODER_LOGIT_ROWS * 4];
                for i in 0..n_toks {
                    pos_bytes[i * 4..i * 4 + 4].copy_from_slice(&pos_host[i].to_le_bytes());
                    off_bytes[i * 4..i * 4 + 4].copy_from_slice(&off_host[i].to_le_bytes());
                }
                driver.copy_htod(&pos_bytes[..n_toks * 4], &mut st.batch_pos_ids, 0)?;
                if st.kv_mode == DecoderKvMode::Nvfp4 || caps.per_slot_kv {
                    driver.copy_htod(&off_bytes[..n_toks * 4], &mut st.batch_slot_offsets, 0)?;
                }
            }
            driver
                .run_or_capture_decode_graph(key, pos0, |drv| st.run_graph_body(drv, key, pos0))?;
            if key.compute_logits && matches!(st.lm_head, Some(LinearWeight::Bf16 { .. })) {
                st.finish_bf16_lm_head(driver, key.batch, key.run_argmax)?;
            }
            return Ok(());
        }

        // Upload per-slot positions & global KV offsets once for batched decode steps.
        if let DecoderKvAddressing::BatchedSlots {
            positions,
            global_bases,
            ..
        } = kv_mode
        {
            let mut pos_bytes = [0u8; MAX_DECODER_LOGIT_ROWS * 4];
            let mut off_bytes = [0u8; MAX_DECODER_LOGIT_ROWS * 4];
            for i in 0..positions.len() {
                pos_bytes[i * 4..i * 4 + 4].copy_from_slice(&(positions[i] as u32).to_le_bytes());
                off_bytes[i * 4..i * 4 + 4]
                    .copy_from_slice(&(global_bases[i] as u32).to_le_bytes());
            }
            driver.copy_htod(&pos_bytes[..positions.len() * 4], &mut st.batch_pos_ids, 0)?;
            driver.copy_htod(
                &off_bytes[..global_bases.len() * 4],
                &mut st.batch_slot_offsets,
                0,
            )?;
        }

        // 1. Embeddings (stage 0) or BF16 hidden input (stage > 0) -> `residual`.
        let prof_step = step_profile_enabled();
        let t_step0 = prof_step.then(std::time::Instant::now);
        st.upload_stage_input(driver, input, n_toks)?;

        // 1a. Start Hy4.1 Engram prefetch. When the first Engram layer is > start_layer (e.g.
        //     Layer 2 on Hy4.1-flash-INT4), launch NVMe/HTTP prefetch asynchronously on background
        //     threads so GPU execution of layers `0..first_engram_layer` completely overlaps I/O!
        let mut engram_ms = 0.0_f64;
        let mut pending_engram = None;
        if let (Some(eng), StageInput::Tokens(toks)) = (&mut st.hy41_engram, input) {
            let t_eng = prof_step.then(std::time::Instant::now);
            let runs: Vec<(usize, usize, usize)> = match kv_mode {
                DecoderKvAddressing::SingleSlot { slot, pos0, .. } => vec![(slot, pos0, n_toks)],
                DecoderKvAddressing::BatchedSlots {
                    slots, positions, ..
                } => slots
                    .iter()
                    .zip(positions.iter())
                    .map(|(&s, &p)| (s, p, 1))
                    .collect(),
            };
            if eng
                .first_engram_layer()
                .is_some_and(|fl| fl > st.stage.start_layer)
            {
                // Ensure any earlier prefill chunk that reads `emb_gpu`/`mask_gpu` has completed
                // before `finish_async_prefetch_and_upload` overwrites those buffers via
                // `copy_htod_disjoint` (no-op when `active_cmd` is empty, e.g. every decode/verify).
                driver.flush_pending_work()?;
                pending_engram = eng.start_async_prefetch(toks, &runs);
            } else {
                eng.prepare_chunk_and_upload(driver, toks, &runs)?;
            }
            if let Some(t) = t_eng {
                engram_ms = t.elapsed().as_secs_f64() * 1e3;
            }
        }
        let t_gpu0 = prof_step.then(std::time::Instant::now);

        // 1b. Multi-stream residual initialization (`ResidualSpec::Wide` or `ResidualSpec::Ihc`).
        let num_streams = st.spec.residual_streams;
        let max_forget = st.spec.wide_residual_max_forget();
        match st.spec.residual {
            siphon::ResidualSpec::Wide { .. } if num_streams > 1 => {
                let emb_bytes = n_toks * h * 2;
                let st_bytes = n_toks * num_streams * h * 4;
                let mut h_emb = vec![0u8; emb_bytes];
                driver.copy_dtoh(&st.residual, 0, &mut h_emb)?;
                let mut h_streams = vec![0u8; st_bytes];
                embed_wide_init_cpu(&h_emb, &mut h_streams, n_toks, h, num_streams);
                driver.copy_htod(&h_streams, &mut st.wide_streams, 0)?;
            }
            siphon::ResidualSpec::Ihc { streams, .. } if streams > 1 => {
                st.run_ihc_embed_expand(driver, n_toks, streams)?;
            }
            _ => {}
        }

        // 2. Splice encoded vision patch embeddings over overlapping token positions.
        if !vision_spans.is_empty()
            && let DecoderKvAddressing::SingleSlot { pos0, .. } = kv_mode
        {
            let chunk_end = pos0 + n_toks;
            let row_bytes = h * 2;
            for &(span_start, emb_buf, span_len) in vision_spans {
                let span_end = span_start.saturating_add(span_len);
                let ov_lo = pos0.max(span_start);
                let ov_hi = chunk_end.min(span_end);
                if ov_lo < ov_hi {
                    let src_b = (ov_lo - span_start) * row_bytes;
                    let dst_b = (ov_lo - pos0) * row_bytes;
                    let copy_b = (ov_hi - ov_lo) * row_bytes;
                    driver.splice_vision_span(emb_buf, src_b, &mut st.residual, dst_b, copy_b)?;
                }
            }
        }

        // Reset Mamba-2 / GDP recurrent states for any slot starting fresh at pos0 == 0.
        let kv_slices = KvSlotSlices::from_addressing(kv_mode, n_toks);
        st.kv
            .reset_recurrent_if_pos0(driver, kv_slices.as_slice())?;

        // 3. Stage layer loop.
        let lctx = LinearCtx::default();
        let mut pre_normed_ready = false;
        st.ihc_attn_pre_mixed = false;
        st.ihc_attn_normed_ready = false;
        for local_l in 0..st.layers.len() {
            let global_l = st.stage.start_layer + local_l;
            if let Some(ref mut eng) = st.hy41_engram
                && eng.has_layer(global_l)
            {
                if let Some(ref mut pend) = pending_engram {
                    // Only split/submit the active command buffer if this layer's NVMe preads are
                    // still in flight; later layers (12/22/32) finish well before they are reached.
                    if pend.needs_gpu_overlap_flush(global_l) {
                        driver.commit_async()?;
                    }
                    let t_eng = prof_step.then(std::time::Instant::now);
                    eng.finish_layer_prefetch_and_upload(driver, global_l, pend)?;
                    if let Some(t) = t_eng {
                        engram_ms += t.elapsed().as_secs_f64() * 1e3;
                    }
                }
                eng.apply_layer(driver, global_l, &mut st.ihc_streams, n_toks, lctx)?;
                st.ihc_attn_pre_mixed = false;
                st.ihc_attn_normed_ready = false;
            }
            pre_normed_ready = st.run_single_layer(
                driver,
                local_l,
                n_toks,
                kv_mode,
                &kv_slices,
                pre_normed_ready,
                num_streams,
                max_forget,
                lctx,
            )?;
        }

        // 3b. Multi-stream residual readout into `residual` (`Wide` or `Ihc`).
        if matches!(st.spec.residual, siphon::ResidualSpec::Ihc { .. }) && st.stage.has_lm_head {
            if !st.ihc_attn_pre_mixed {
                st.run_ihc_head(driver, n_toks)?;
            }
            st.ihc_attn_pre_mixed = false;
        } else if num_streams > 1
            && let Some(final_read) = st.final_read_logit
        {
            let fn_w = st
                .final_norm
                .as_ref()
                .context("wide-residual tail stage missing final_norm")?;
            driver.mistral5_wide_residual(WideResidualArgs {
                streams: &st.wide_streams,
                sub_out1: &st.sub_out,
                sub_out2: &st.sub_out,
                norm1_w: fn_w,
                out1: &st.residual,
                norm2_w: fn_w,
                out2: &st.wide_normed2,
                num_tokens: n_toks as u32,
                dim: h as u32,
                num_streams: num_streams as u32,
                flags: 4,
                eps: st.spec.final_norm.eps,
                max_forget,
                write_logit: [0.0; 4],
                retention_logit: [0.0; 4],
                read1_logit: final_read,
                read2_logit: [0.0; 4],
            })?;
        }

        // 4. Tail final RMSNorm + LM head + optional argmax.
        if compute_logits && st.stage.has_lm_head {
            let skip_final_norm = num_streams > 1 && st.final_read_logit.is_some();
            st.run_lm_head_and_argmax(
                driver,
                n_toks,
                all_rows_logits,
                run_argmax,
                skip_final_norm,
                kv_mode,
                lctx,
            )?;
        }

        driver.flush_pending_work()?;
        if let (Some(t0), Some(tg)) = (t_step0, t_gpu0) {
            let gpu_ms = tg.elapsed().as_secs_f64() * 1e3;
            let total_ms = t0.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "[step-prof] n_toks={n_toks} engram={engram_ms:.2}ms gpu={gpu_ms:.2}ms total={total_ms:.2}ms"
            );
        }
        Ok(())
    }
}

fn step_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("SIPHON_STEP_PROFILE").as_deref() == Ok("1"))
}

impl<B: DeviceBuffer> DecoderState<B> {
    /// Uploads token embeddings (stage 0) or BF16 hidden activations (stage > 0) into `residual`.
    fn upload_stage_input<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        input: StageInput<'_>,
        n_toks: usize,
    ) -> Result<()> {
        let h = self.spec.hidden;
        let emb_bytes = n_toks * h * 2;
        match input {
            StageInput::Tokens(tokens) => {
                ensure!(
                    tokens.len() == n_toks,
                    "StageInput::Tokens len {} != n_toks {n_toks}",
                    tokens.len()
                );
                let embed = self
                    .embed_tokens
                    .as_ref()
                    .context("StageInput::Tokens sent to a stage without embed_tokens")?;
                match embed {
                    DeviceEmbedTable::GpuNvfp4(emb) => {
                        let tok_buf = self
                            .tok_buf
                            .as_mut()
                            .context("tok_buf required for GPU NVFP4 embed")?;
                        let tok_bytes: Vec<u8> =
                            tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
                        driver.copy_htod(&tok_bytes, tok_buf, 0)?;
                        let (apply_norm, eps) = self
                            .spec
                            .embed
                            .norm
                            .map_or((0u32, self.spec.final_norm.eps), |n| (1u32, n.eps));
                        let tok_ref = self.tok_buf.as_ref().expect("tok_buf present");
                        let mut a = KernelArgs::new();
                        a.buf(tok_ref)
                            .buf(&emb.w_u8)
                            .buf(&emb.sc_u8)
                            .buf(&self.residual)
                            .f32(emb.gs2)
                            .f32(eps)
                            .u32(h as u32)
                            .u32(n_toks as u32)
                            .u32(apply_norm);
                        driver.launch_kernel(
                            KernelId::EmbedNvfp4Bf16,
                            [n_toks as u32, 1, 1],
                            [256, 1, 1],
                            0,
                            &a,
                        )?;
                    }
                    DeviceEmbedTable::Host(host_embed) => {
                        host_embed.gather_rows_to_bf16_bytes(
                            tokens,
                            self.spec.embed.norm,
                            self.spec.embed.scale,
                            &mut self.host_embed_scratch[..emb_bytes],
                        )?;
                        driver.copy_htod(
                            &self.host_embed_scratch[..emb_bytes],
                            &mut self.residual,
                            0,
                        )?;
                    }
                }
            }
            StageInput::HiddenBf16(hidden) => {
                ensure!(
                    hidden.len() == emb_bytes,
                    "StageInput::HiddenBf16 byte len {} != expected {emb_bytes}",
                    hidden.len()
                );
                driver.copy_htod(hidden, &mut self.residual, 0)?;
            }
        }
        Ok(())
    }

    /// Plans a persistent decode graph when supported by `driver` and the current addressing mode.
    #[expect(
        clippy::too_many_lines,
        reason = "validates decode-graph eligibility across BatchedDevicePos and SingleSlotPatchedPos modes"
    )]
    fn try_plan_decode_graph<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &D,
        n_toks: usize,
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Option<(
        DecodeGraphKey,
        usize,
        [u32; MAX_DECODER_LOGIT_ROWS],
        [u32; MAX_DECODER_LOGIT_ROWS],
    )> {
        let caps = driver.caps();
        if !self.can_use_decode_graph
            || !driver.graphs_enabled()
            || self.lora_token_mask.is_some()
            || n_toks == 0
            || n_toks > caps.max_graph_batch.min(MAX_DECODER_LOGIT_ROWS)
        {
            return None;
        }
        let mut pos_host = [0u32; MAX_DECODER_LOGIT_ROWS];
        let mut off_host = [0u32; MAX_DECODER_LOGIT_ROWS];
        let tail_logits = compute_logits && self.stage.has_lm_head;

        match caps.graph_mode {
            GraphMode::None => None,
            GraphMode::SingleSlotPatchedPos => {
                if n_toks != 1 {
                    return None;
                }
                let DecoderKvAddressing::SingleSlot {
                    slot,
                    pos0,
                    global_base,
                    global_limit,
                } = kv_mode
                else {
                    return None;
                };
                for lspec in &self.spec.layers[self.stage.start_layer..self.stage.end_layer] {
                    if let MixerSpec::GqaAttn {
                        n_kv,
                        head_dim,
                        window: None,
                        ..
                    } = lspec.mixer
                        && !caps.is_storage_offset_aligned(global_base * n_kv * head_dim * 2)
                    {
                        return None;
                    }
                }
                pos_host[0] = pos0 as u32;
                off_host[0] = global_base as u32;
                Some((
                    DecodeGraphKey {
                        batch: 1,
                        single_slot_kv: true,
                        first_slot: slot,
                        global_base,
                        global_kv_cap: global_limit,
                        n_splits_global: bucketed_attn_splits_16(pos0),
                        capture_taps: self.dflash.is_some(),
                        compute_logits: tail_logits,
                        run_argmax: tail_logits && run_argmax,
                    },
                    pos0,
                    pos_host,
                    off_host,
                ))
            }
            GraphMode::BatchedDevicePos => {
                let graph_tail_ok = !self.stage.has_lm_head
                    || (compute_logits && all_rows_logits)
                    || (!compute_logits && caps.max_graph_batch == 1);
                if !graph_tail_ok {
                    return None;
                }
                match kv_mode {
                    DecoderKvAddressing::SingleSlot {
                        slot,
                        pos0,
                        global_base,
                        global_limit,
                    } => {
                        if !caps.per_slot_kv
                            && (slot != 0
                                || (self.kv_mode == DecoderKvMode::Bf16 && global_base != 0))
                        {
                            return None;
                        }
                        for i in 0..n_toks {
                            pos_host[i] = (pos0 + i) as u32;
                            off_host[i] = global_base as u32;
                        }
                        let n_splits_global = match self.kv_mode {
                            DecoderKvMode::Nvfp4 => {
                                driver.choose_attn_splits(pos0 + n_toks, n_toks)
                            }
                            DecoderKvMode::Bf16 if caps.per_slot_kv => {
                                bucketed_attn_splits_16(pos0)
                            }
                            DecoderKvMode::Bf16 => 0,
                        };
                        Some((
                            DecodeGraphKey {
                                batch: n_toks,
                                single_slot_kv: true,
                                first_slot: slot,
                                global_base,
                                global_kv_cap: global_limit,
                                n_splits_global,
                                capture_taps: self.dflash.is_some(),
                                compute_logits: tail_logits,
                                run_argmax: tail_logits && run_argmax,
                            },
                            pos0,
                            pos_host,
                            off_host,
                        ))
                    }
                    DecoderKvAddressing::BatchedSlots {
                        slots,
                        positions,
                        global_bases,
                        global_limits,
                    } => {
                        let first_slot = first_of_slot_run(slots)?;
                        if slots.len() != n_toks {
                            return None;
                        }
                        if !caps.per_slot_kv
                            && self.kv_mode == DecoderKvMode::Bf16
                            && (n_toks != 1 || global_bases[0] != 0)
                        {
                            return None;
                        }
                        let mut max_seq_end = 1usize;
                        for i in 0..n_toks {
                            pos_host[i] = positions[i] as u32;
                            off_host[i] = global_bases[i] as u32;
                            max_seq_end = max_seq_end.max(positions[i] + 1);
                        }
                        let n_splits_global = match self.kv_mode {
                            DecoderKvMode::Nvfp4 => driver.choose_attn_splits(max_seq_end, n_toks),
                            DecoderKvMode::Bf16 if caps.per_slot_kv => {
                                bucketed_attn_splits_16(positions[0])
                            }
                            DecoderKvMode::Bf16 => 0,
                        };
                        Some((
                            DecodeGraphKey {
                                batch: n_toks,
                                single_slot_kv: n_toks == 1,
                                first_slot,
                                global_base: global_bases[0],
                                global_kv_cap: global_limits[0].max(positions[0] + 1),
                                n_splits_global,
                                capture_taps: self.dflash.is_some(),
                                compute_logits: tail_logits,
                                run_argmax: tail_logits && run_argmax,
                            },
                            positions[0],
                            pos_host,
                            off_host,
                        ))
                    }
                }
            }
        }
    }

    /// Executes the body of a persistent decode graph (`BatchedDevicePos` or `SingleSlotPatchedPos`).
    #[expect(
        clippy::too_many_lines,
        reason = "records full decode-graph body across layers, taps, norms, and LM head"
    )]
    fn run_graph_body<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        key: DecodeGraphKey,
        pos0: usize,
    ) -> Result<()> {
        let n_toks = key.batch;
        let h = self.spec.hidden;
        let lctx = LinearCtx {
            in_graph: true,
            is_dflash: false,
        };
        let mut pre_normed_ready = false;

        for local_l in 0..self.layers.len() {
            let global_l = self.stage.start_layer + local_l;
            if key.capture_taps
                && let Some(ref mut df) = self.dflash
            {
                df.capture_tap(driver, global_l, &self.residual, h, n_toks)?;
            }

            let lspec = self.spec.layers[global_l].clone();
            if !matches!(lspec.mixer, MixerSpec::None) {
                let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
                if !pre_normed_ready {
                    let input_norm = self.layers[local_l]
                        .input_norm
                        .as_ref()
                        .context("graph layer missing input_norm")?;
                    launch_rmsnorm(
                        driver,
                        BufSlice::full(&self.residual),
                        input_norm,
                        &self.normed,
                        pre_mixer.eps,
                        h,
                        n_toks,
                        norm_plus_one_flag(pre_mixer.kind),
                    )?;
                }
                let g = AttnGeom::from_mixer(&lspec.mixer);
                self.run_gqa_qkv_projections(driver, local_l, n_toks, lctx)?;
                self.run_gqa_kv_attn_graph(driver, local_l, g, key, pos0)?;
                self.run_gqa_o_proj(driver, local_l, n_toks, false, lctx)?;
                if !self.try_fused_tp_post_mixer(driver, local_l, n_toks)? {
                    driver.tp_all_reduce_bf16(&mut self.sub_out, n_toks * h)?;
                    self.run_post_mixer_and_pre_ffn_norm(driver, local_l, n_toks)?;
                }
            }

            if let Some(ffn_spec) = lspec.ffn.as_ref() {
                if matches!(lspec.mixer, MixerSpec::None) && !pre_normed_ready {
                    let pre_ffn = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
                    let w = self.layers[local_l]
                        .pre_ffn_norm
                        .as_ref()
                        .or(self.layers[local_l].input_norm.as_ref())
                        .context("FFN-only graph layer missing norm")?;
                    launch_rmsnorm(
                        driver,
                        BufSlice::full(&self.residual),
                        w,
                        &self.normed,
                        pre_ffn.eps,
                        h,
                        n_toks,
                        norm_plus_one_flag(pre_ffn.kind),
                    )?;
                }
                let _ = self.run_layer_ffn(driver, local_l, ffn_spec, n_toks, false, lctx)?;
                pre_normed_ready = if self.try_fused_tp_post_ffn(driver, local_l, n_toks)? {
                    true
                } else {
                    driver.tp_all_reduce_bf16(&mut self.sub_out, n_toks * h)?;
                    self.run_post_ffn_and_next_norm(driver, local_l, n_toks)?
                };
            } else {
                pre_normed_ready = false;
            }
        }

        if key.compute_logits && self.stage.has_lm_head {
            let final_norm = self
                .final_norm
                .as_ref()
                .context("tail stage missing final_norm")?;
            launch_rmsnorm(
                driver,
                BufSlice::full(&self.residual),
                final_norm,
                &self.normed,
                self.spec.final_norm.eps,
                h,
                n_toks,
                norm_plus_one_flag(self.spec.final_norm.kind),
            )?;
            let vocab = self.spec.vocab;
            let lm = self
                .lm_head
                .as_ref()
                .context("tail stage missing lm_head")?;
            match lm {
                LinearWeight::Nvfp4(nv) => {
                    driver.lm_head_nvfp4_f32(
                        BufSlice::full(&self.normed),
                        nv,
                        BufSlice::full(&self.logits_f32),
                        n_toks,
                        vocab,
                        h,
                        self.spec.lm_head.output_multiplier,
                        self.spec.lm_head.logit_softcap.unwrap_or(0.0),
                        lctx,
                    )?;
                    if key.run_argmax {
                        self.launch_argmax(driver, n_toks, vocab)?;
                    }
                }
                LinearWeight::Bf16 { .. } => {
                    let _ = driver.linear(
                        BufSlice::full(&self.normed),
                        lm,
                        BufSlice::full(&self.logits_bf16),
                        n_toks,
                        false,
                        lctx,
                    )?;
                }
                other => {
                    anyhow::bail!(
                        "decode graph LM head does not support weight format {:?}",
                        other.format()
                    );
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "tail LM head + DFly2 anchor capture"
    )]
    fn run_lm_head_and_argmax<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        n_toks: usize,
        all_rows_logits: bool,
        run_argmax: bool,
        skip_final_norm: bool,
        kv_mode: DecoderKvAddressing<'_>,
        lctx: LinearCtx,
    ) -> Result<()> {
        let h = self.spec.hidden;
        let vocab = self.spec.vocab;
        let (rows, src_off) = if all_rows_logits {
            (n_toks, 0usize)
        } else {
            (1usize, (n_toks - 1) * h * 2)
        };
        let lm_in_slice = if skip_final_norm {
            BufSlice::at(&self.residual, src_off)
        } else {
            let final_norm = self
                .final_norm
                .as_ref()
                .context("tail stage missing final_norm")?;
            launch_rmsnorm(
                driver,
                BufSlice::at(&self.residual, src_off),
                final_norm,
                &self.normed,
                self.spec.final_norm.eps,
                h,
                rows,
                norm_plus_one_flag(self.spec.final_norm.kind),
            )?;
            BufSlice::full(&self.normed)
        };

        if self.dfly2.is_some() {
            let bytes = rows * h * 2;
            let need_grow = self
                .last_chunk_normed_gpu
                .as_ref()
                .is_none_or(|b| b.byte_len() < bytes);
            if need_grow {
                self.last_chunk_normed_gpu = Some(driver.alloc_zeros(bytes.next_power_of_two())?);
            }
            if let Some(ref mut dst_chunk) = self.last_chunk_normed_gpu {
                driver.copy_dtod(lm_in_slice.buf, lm_in_slice.offset, dst_chunk, 0, bytes)?;
            }
            match kv_mode {
                DecoderKvAddressing::SingleSlot { slot, .. } => {
                    if let Some(dst) = self.last_anchor_hidden_gpu.get_mut(slot) {
                        let last_off = lm_in_slice.offset + (rows - 1) * h * 2;
                        driver.copy_dtod(lm_in_slice.buf, last_off, dst, 0, h * 2)?;
                    }
                }
                DecoderKvAddressing::BatchedSlots { slots, .. } => {
                    for (r, &slot) in slots.iter().enumerate() {
                        if r < rows
                            && let Some(dst) = self.last_anchor_hidden_gpu.get_mut(slot)
                        {
                            let off = lm_in_slice.offset + r * h * 2;
                            driver.copy_dtod(lm_in_slice.buf, off, dst, 0, h * 2)?;
                        }
                    }
                }
            }
        }

        let lm = self
            .lm_head
            .as_ref()
            .context("tail stage missing lm_head")?;
        if let LinearWeight::Nvfp4(nv) = lm {
            driver.lm_head_nvfp4_f32(
                lm_in_slice,
                nv,
                BufSlice::full(&self.logits_f32),
                rows,
                vocab,
                h,
                self.spec.lm_head.output_multiplier,
                self.spec.lm_head.logit_softcap.unwrap_or(0.0),
                lctx,
            )?;
            if run_argmax {
                self.launch_argmax(driver, rows, vocab)?;
            }
        } else {
            let _ = driver.linear(
                lm_in_slice,
                lm,
                BufSlice::full(&self.logits_bf16),
                rows,
                false,
                lctx,
            )?;
            self.finish_bf16_lm_head(driver, rows, run_argmax)?;
        }
        Ok(())
    }

    fn finish_bf16_lm_head<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        rows: usize,
        run_argmax: bool,
    ) -> Result<()> {
        let vocab = self.spec.vocab;
        let bytes = rows * vocab * 2;
        let mut raw = vec![0u8; bytes];
        driver.copy_dtoh(&self.logits_bf16, 0, &mut raw)?;
        let argmax_dst = run_argmax.then_some(&mut self.host_argmax_ids[..rows]);
        bf16_logits_to_f32_host(
            &raw,
            rows,
            vocab,
            self.spec.lm_head.output_multiplier,
            self.spec.lm_head.logit_softcap,
            &mut self.host_logits_f32[..rows * vocab],
            argmax_dst,
        );
        self.host_logits_valid = true;
        Ok(())
    }

    fn launch_argmax<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &mut D,
        rows: usize,
        vocab: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::new();
        a.buf(&self.logits_f32)
            .buf(&self.argmax_ids)
            .u32(rows as u32)
            .u32(vocab as u32);
        driver.launch_kernel(KernelId::ArgmaxF32, [rows as u32, 1, 1], [256, 1, 1], 0, &a)
    }
}

/// Dispatches canonical `laminar_rmsnorm_bf16` on `driver`.
#[expect(clippy::too_many_arguments, reason = "canonical RMSNorm kernel ABI")]
pub(super) fn launch_rmsnorm<D: DeviceDriver>(
    driver: &mut D,
    x: BufSlice<'_, D::Buf>,
    w: &D::Buf,
    y: &D::Buf,
    eps: f32,
    dim: usize,
    rows: usize,
    plus_one: u32,
) -> Result<()> {
    let mut a = KernelArgs::new();
    a.slice(x)
        .buf(w)
        .buf(y)
        .f32(eps)
        .u32(dim as u32)
        .u32(rows as u32)
        .u32(plus_one);
    driver.launch_kernel(
        KernelId::RmsNormBf16,
        [rows as u32, 1, 1],
        [256, 1, 1],
        0,
        &a,
    )
}

/// Dispatches canonical `laminar_add_inplace_bf16` on `driver`.
pub(super) fn launch_add_inplace<D: DeviceDriver>(
    driver: &mut D,
    a_buf: BufSlice<'_, D::Buf>,
    b_buf: BufSlice<'_, D::Buf>,
    n_elems: usize,
) -> Result<()> {
    let n = n_elems as u32;
    let mut args = KernelArgs::new();
    args.slice(a_buf).slice(b_buf).u32(n);
    driver.launch_kernel(
        KernelId::AddInplaceBf16,
        [n.div_ceil(256), 1, 1],
        [256, 1, 1],
        0,
        &args,
    )
}

impl<D: DeviceDriver> DecoderBackend for LaminarDecoderBackend<D> {
    type VisionSpan = D::VisionSpan;

    fn backend_name(&self) -> &'static str {
        self.driver.caps().backend_name
    }

    fn device_name(&self) -> String {
        self.driver.device_name()
    }

    fn arch_spec(&self) -> &DecoderArchSpec {
        &self.state.spec
    }

    fn total_weight_bytes(&self) -> usize {
        self.state.total_weight_bytes
    }

    fn max_batch_limit(&self) -> usize {
        self.driver.caps().max_batch_limit
    }

    fn kv_mode(&self) -> DecoderKvMode {
        self.state.kv_mode
    }

    fn stage_range(&self) -> StageRange {
        self.state.stage
    }

    fn dflash_spec(&self) -> Option<Dflash2Spec> {
        self.state.dflash.as_ref().map(Dflash2UnifiedState::spec)
    }

    fn dflash_sliding_window(&self) -> Option<usize> {
        self.state.dflash.as_ref().map(|d| d.cfg.sliding_window)
    }

    fn dfly2_spec(&self) -> Option<&siphon::Dfly2Spec> {
        self.state.dfly2.as_ref().map(|d| &d.spec)
    }

    fn draft_dfly2_block(
        &mut self,
        slot: usize,
        pos_anchor: usize,
        global_base: usize,
        anchor_tok: u32,
        sampling: &siphon::SamplingParams,
        rng: &mut u64,
        need_logits: bool,
    ) -> Result<super::Dfly2DraftOutput> {
        let st = &mut self.state;
        let dfly = st
            .dfly2
            .as_mut()
            .context("draft_dfly2_block called without an attached DFly2.1 drafter")?;
        let embed = st
            .embed_tokens
            .as_ref()
            .context("DFly2.1 requires target embed_tokens")?;
        let lm_head = st
            .lm_head
            .as_ref()
            .context("DFly2.1 requires target lm_head")?;
        let anchor_h = st
            .last_anchor_hidden
            .get(slot)
            .map_or(&[][..], Vec::as_slice);
        let anchor_h_gpu = st.last_anchor_hidden_gpu.get(slot);
        let has_host_offload = st.hy41_expert_cache.is_some();
        dfly.draft_block(
            &mut self.driver,
            embed,
            lm_head,
            &st.kv,
            anchor_h,
            anchor_h_gpu,
            slot,
            pos_anchor,
            global_base,
            anchor_tok,
            has_host_offload,
            sampling,
            rng,
            need_logits,
        )
    }

    fn commit_dfly2_anchor(&mut self, slot: usize, accepted_row: usize) {
        let h = self.state.spec.hidden;
        let off = accepted_row * h * 2;
        if let (Some(src_chunk), Some(dst_anchor)) = (
            self.state.last_chunk_normed_gpu.as_ref(),
            self.state.last_anchor_hidden_gpu.get_mut(slot),
        ) && off + h * 2 <= src_chunk.byte_len()
        {
            let _ = self.driver.copy_dtod(src_chunk, off, dst_anchor, 0, h * 2);
        }
        if slot < self.state.last_anchor_hidden.len()
            && off + h * 2 <= self.state.last_chunk_normed.len()
        {
            self.state.last_anchor_hidden[slot].clear();
            self.state.last_anchor_hidden[slot]
                .extend_from_slice(&self.state.last_chunk_normed[off..off + h * 2]);
        }
        if let KvStorage::Monolithic(ref mut caches) = self.state.kv {
            for cache in caches {
                if let crate::linear_weights::LayerKvCache::MlaBf16 {
                    last_topk,
                    last_chunk_topk,
                    last_chunk_topk_width,
                    last_chunk_topk_gpu_row,
                    ..
                } = cache
                {
                    if slot < last_chunk_topk_gpu_row.len() {
                        last_chunk_topk_gpu_row[slot] = accepted_row;
                    }
                    if slot < last_chunk_topk.len() {
                        let w = last_chunk_topk_width[slot];
                        if w > 0 && (accepted_row + 1) * w <= last_chunk_topk[slot].len() {
                            let row =
                                &last_chunk_topk[slot][accepted_row * w..(accepted_row + 1) * w];
                            last_topk[slot].clear();
                            last_topk[slot].extend_from_slice(row);
                        }
                    }
                }
            }
        }
    }

    fn has_lora(&self) -> bool {
        self.state.lora.is_some()
    }

    fn set_lora_token_mask(&mut self, mask: Option<&[bool]>) {
        self.state.lora_token_mask = mask.map(ToOwned::to_owned);
    }

    fn set_dflash_ctx_len(&mut self, slot: usize, ctx_len: usize) {
        if let Some(ref mut df) = self.state.dflash {
            df.set_ctx_len(slot, ctx_len);
        }
    }

    fn commit_dflash_context(&mut self, slot: usize, pos0: usize, n_toks: usize) -> Result<()> {
        let st = &mut self.state;
        if let Some(ref mut df) = st.dflash {
            df.commit_context(
                &mut self.driver,
                &st.normed,
                &st.sub_out,
                &st.k_buf,
                &st.v_buf,
                slot,
                pos0,
                n_toks,
            )?;
        }
        Ok(())
    }

    fn stash_dflash_taps(&mut self, slots: &[usize], positions: &[usize]) -> Result<()> {
        let st = &mut self.state;
        if let Some(ref mut df) = st.dflash {
            df.stash_taps(
                &mut self.driver,
                &st.normed,
                &st.sub_out,
                &st.k_buf,
                &st.v_buf,
                slots,
                positions,
            )?;
        }
        Ok(())
    }

    fn draft_dflash_block(
        &mut self,
        slot: usize,
        anchor: u32,
        temp: f32,
        rng: &mut u64,
    ) -> Result<Dflash2DraftStep> {
        let st = &mut self.state;
        let df = st
            .dflash
            .as_mut()
            .context("draft_dflash_block called without an attached DFlash-2 drafter")?;
        let embed = st
            .embed_tokens
            .as_ref()
            .context("DFlash-2 requires target embed_tokens")?;
        let lm_head = st
            .lm_head
            .as_ref()
            .context("DFlash-2 requires target lm_head")?;
        let target = DflashDraftTarget {
            spec: &st.spec,
            embed,
            lm_head,
            target_logits_f32: &st.logits_f32,
            normed_scratch: &st.normed,
            ctx_hidden: &st.sub_out,
            ctx_k_tmp: &st.k_buf,
            ctx_v_tmp: &st.v_buf,
        };
        df.draft_block(
            &mut self.driver,
            &target,
            &mut st.host_embed_scratch,
            slot,
            anchor,
            temp,
            rng,
        )
    }

    fn read_dflash_cand_ids(&self) -> Result<Vec<u32>> {
        match &self.state.dflash {
            Some(df) => df.read_cand_ids(&self.driver),
            None => Ok(Vec::new()),
        }
    }

    fn verify_dflash_stochastic(
        &mut self,
        draft: &Dflash2DraftStep,
        sampling: &siphon::SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2VerifyOutcome> {
        let st = &mut self.state;
        let df = st
            .dflash
            .as_mut()
            .context("verify_dflash_stochastic called without an attached DFlash-2 drafter")?;
        df.verify_stochastic(
            &mut self.driver,
            &st.logits_f32,
            st.spec.vocab,
            draft,
            sampling,
            rng,
        )
    }

    fn encode_vision_images(
        &mut self,
        images: &[(usize, &PreparedImage)],
        cached_tokens: usize,
    ) -> Result<EncodedVisionBatch<Self::VisionSpan>> {
        self.driver.encode_vision_images(images, cached_tokens)
    }

    fn wait_idle(&mut self) -> Result<()> {
        self.driver.sync()
    }

    fn after_vision_prefill(&mut self) {
        self.driver.after_vision_prefill();
    }

    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        self.forward_chunk_impl(
            StageInput::Tokens(tokens),
            tokens.len(),
            kv_mode,
            compute_logits,
            all_rows_logits,
            run_argmax,
            &[],
        )
    }

    fn forward_chunk_with_vision(
        &mut self,
        tokens: &[u32],
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        vision_spans: &[(usize, &Self::VisionSpan, usize)],
    ) -> Result<()> {
        self.forward_chunk_impl(
            StageInput::Tokens(tokens),
            tokens.len(),
            kv_mode,
            compute_logits,
            all_rows_logits,
            run_argmax,
            vision_spans,
        )
    }

    fn forward_hidden_chunk(
        &mut self,
        input: StageInput<'_>,
        n_toks: usize,
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        self.forward_chunk_impl(
            input,
            n_toks,
            kv_mode,
            compute_logits,
            all_rows_logits,
            run_argmax,
            &[],
        )
    }

    fn read_hidden_bf16(&self, n_toks: usize, dst: &mut [u8]) -> Result<()> {
        let bytes = validate_read_hidden_bf16(n_toks, self.state.spec.hidden, dst.len())?;
        self.driver
            .copy_dtoh_sync(&self.state.residual, 0, &mut dst[..bytes])
    }

    fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
        let count = rows * self.state.spec.vocab;
        if self.state.host_logits_valid {
            return Ok(self.state.host_logits_f32[..count].to_vec());
        }
        let mut bytes = vec![0u8; count * 4];
        self.driver
            .copy_dtoh_sync(&self.state.logits_f32, 0, &mut bytes)?;
        Ok(le_bytes_to_f32_vec(&bytes))
    }

    fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
        if self.state.host_logits_valid {
            return Ok(self.state.host_argmax_ids[..rows].to_vec());
        }
        let mut bytes = vec![0u8; rows * 4];
        self.driver
            .copy_dtoh_sync(&self.state.argmax_ids, 0, &mut bytes)?;
        Ok(le_bytes_to_u32_vec(&bytes))
    }

    fn read_argmax_one(&self) -> Result<u32> {
        if self.state.host_logits_valid {
            return Ok(self.state.host_argmax_ids[0]);
        }
        let mut bytes = [0u8; 4];
        self.driver
            .copy_dtoh_sync(&self.state.argmax_ids, 0, &mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn swa_snapshot_layout(&self, _slot: usize) -> (usize, usize) {
        self.state.kv.swa_snapshot_layout(self.state.swa_slot_bytes)
    }

    fn mamba_snapshot_layout(&self, _slot: usize) -> Vec<(usize, usize)> {
        self.state.kv.mamba_snapshot_layout()
    }

    fn dflash_snapshot_layer_bytes(&self) -> Vec<usize> {
        self.state
            .dflash
            .as_ref()
            .map_or_else(Vec::new, Dflash2UnifiedState::snapshot_layer_bytes)
    }

    fn copy_swa_snapshot_to_host(
        &mut self,
        slot: usize,
        snap: &mut SwaPrefixSnapshot,
    ) -> Result<()> {
        self.state.kv.copy_snapshot_to_host(
            &mut self.driver,
            self.state.swa_slot_bytes,
            slot,
            snap,
        )?;
        let st = &mut self.state;
        if let Some(ref mut df) = st.dflash {
            // The snapshot must include the taps that have not reached the rings yet.
            df.flush_slot_backlog(
                &mut self.driver,
                &st.normed,
                &st.sub_out,
                &st.k_buf,
                &st.v_buf,
                slot,
            )?;
            df.copy_snapshot_to_host(&mut self.driver, slot, snap)?;
        }
        Ok(())
    }

    fn restore_swa_snapshot_from_host(
        &mut self,
        slot: usize,
        snap: &SwaPrefixSnapshot,
    ) -> Result<()> {
        self.state.kv.restore_snapshot_from_host(
            &mut self.driver,
            self.state.swa_slot_bytes,
            slot,
            snap,
        )?;
        if let Some(ref mut df) = self.state.dflash {
            df.restore_snapshot_from_host(&mut self.driver, slot, snap)?;
        }
        Ok(())
    }

    fn global_kv_row_bytes(&mut self) -> Option<Vec<usize>> {
        let layers =
            &self.state.spec.layers[self.state.stage.start_layer..self.state.stage.end_layer];
        let planes = self.state.kv.global_planes(layers)?;
        Some(planes.into_iter().map(|(_, row_bytes)| row_bytes).collect())
    }

    fn copy_global_kv_to_host(&mut self, first: usize, rows: usize, dst: &mut [u8]) -> Result<()> {
        let layers =
            &self.state.spec.layers[self.state.stage.start_layer..self.state.stage.end_layer];
        let planes = self
            .state
            .kv
            .global_planes(layers)
            .context("no global KV rows")?;
        copy_global_kv_rows_to_host(planes, first, rows, dst, |buf, offset, dst| {
            self.driver.copy_dtoh(buf, offset, dst)
        })
    }

    fn restore_global_kv_from_host(
        &mut self,
        first: usize,
        rows: usize,
        stored: usize,
        src: &[u8],
    ) -> Result<()> {
        let layers =
            &self.state.spec.layers[self.state.stage.start_layer..self.state.stage.end_layer];
        let planes = self
            .state
            .kv
            .global_planes(layers)
            .context("no global KV rows")?;
        restore_global_kv_rows_from_host(planes, first, rows, stored, src, |src, buf, offset| {
            self.driver.copy_htod(src, buf, offset)
        })
    }
}

/// Validates caller-provided KV addressing once before any kernel dispatch or graph replay.
fn validate_kv_addressing(
    kv_mode: DecoderKvAddressing<'_>,
    n_toks: usize,
    max_batch: usize,
    capacity: usize,
    swa_ring_cap: usize,
    max_window: usize,
) -> Result<()> {
    let check_one = |slot: usize,
                     pos0: usize,
                     rows: usize,
                     base: usize,
                     limit: usize|
     -> Result<()> {
        ensure!(
            slot < max_batch,
            "KV slot {slot} out of bounds (max_batch={max_batch})"
        );
        let end = pos0.checked_add(rows).context("KV position overflow")?;
        ensure!(
            u32::try_from(end).is_ok(),
            "KV position {end} exceeds u32 range"
        );
        ensure!(
            end <= limit,
            "KV reservation exhausted: end={end} > global_limit={limit}"
        );
        ensure!(
            base <= capacity && end <= capacity - base,
            "KV capacity exceeded: global_base={base}, end={end}, capacity={capacity}"
        );
        if swa_ring_cap > 0 {
            ensure!(
                rows <= swa_ring_cap,
                "SWA chunk {rows} exceeds ring capacity {swa_ring_cap}"
            );
            if max_window > 0 && end > swa_ring_cap {
                let max_safe = swa_ring_cap.saturating_sub(max_window.saturating_sub(1));
                ensure!(
                    rows <= max_safe,
                    "SWA chunk {rows} exceeds safe ring slack {max_safe} (window={max_window}, ring_cap={swa_ring_cap})"
                );
            }
        }
        Ok(())
    };
    match kv_mode {
        DecoderKvAddressing::SingleSlot {
            slot,
            pos0,
            global_base,
            global_limit,
        } => check_one(slot, pos0, n_toks, global_base, global_limit),
        DecoderKvAddressing::BatchedSlots {
            slots,
            positions,
            global_bases,
            global_limits,
        } => {
            ensure!(
                slots.len() == n_toks
                    && positions.len() == n_toks
                    && global_bases.len() == n_toks
                    && global_limits.len() == n_toks,
                "BatchedSlots length mismatch for n_toks={n_toks}"
            );
            for i in 0..n_toks {
                check_one(slots[i], positions[i], 1, global_bases[i], global_limits[i])?;
            }
            Ok(())
        }
    }
}
