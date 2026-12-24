//! Live Apple Silicon Metal [`DecoderBackend`] for [`GenericDecoderEngine`].
//!
//! Runs any dense GQA/MHA [`DecoderArchSpec`] checkpoint (`Llama 3`, `Qwen 2/3`, `Gemma 2/3`,
//! `Mistral`, and `Muse Glimmer 1.5`) in `W4A16_NVFP4` or `BF16` weights on Apple Silicon Metal
//! using Laminar's canonical `laminar_*` Metal shaders, with hybrid BF16/NVFP4 KV caching,
//! Split-K + Metal 4 NA attention, fused 4-way QKVG & `post_norm_add_rmsnorm`, GPU NVFP4
//! embeddings, indirect `B = 1..=8` GPU batching, and optional `DFlash-2` drafting.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    time::Instant,
};

use anyhow::{Context as _, Result, bail, ensure};
use siphon::{
    DecoderArchSpec, DecoderKvMode, FfnSpec, MAX_ATTN_PART_SLOTS, MixerSpec, MoeActivation,
    PosEncSpec, QkNormSpec, RouterKind, SamplingParams, SparseAttnKind,
};
use siphon_kernels::{
    CanonicalBundleSpec, CanonicalWeightPrecision,
    canonical_bundle_spec_for_generic_decoder_with_options, emit_canonical_decoder_metal_source,
};

use crate::{
    decoder_engine::{
        DEFAULT_DECODER_PREFILL_CHUNK, DecoderBackend, DecoderKvAddressing, DecoderLoadOptions,
        GenericDecoderEngine, MAX_DECODER_LOGIT_ROWS, StageInput, StageRange,
        apply_rope_and_kv_append_host, bf16_logits_to_f32_host, cpu::sigmoid_bias_grouped_topk_cpu,
        detect_loaded_weight_precisions, is_plus_one_norm, norm_plus_one_flag, run_gqa_attn_host,
    },
    dflash2_generic::{Dflash2DraftStep, Dflash2Spec, Dflash2VerifyOutcome},
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{
        GenericAttnWeights, GenericFfnWeights, GenericLayerWeights, GenericMixerWeights,
        LayerKvCache, LinearWeight, Nvfp4Linear, StackedExpertWeights,
    },
    lora::{LoraAdapter, LoraTargetModule, active_mask_runs},
    metal::{
        canonical::{
            ArgmaxParams, DflashQkNormRopeKvParams, ElemParams, EmbedParams, GemmBf16Params,
            GqaAttnBf16BatchedParams, GqaAttnBf16BatchedSplitkParams, GqaAttnBf16Params,
            GqaAttnBf16SplitkParams, GqaAttnNvfp4SplitkBatchedParams, GqaAttnNvfp4SplitkParams,
            GqaAttnSplitkReduceParams, Mamba2Conv1dParams, Mamba2SsdScanParams,
            MambaRmsnormGatedParams, MoeBf16Params, MoeNvfp4Params, MoeRouterSigmoidBiasParams,
            Nvfp4LinearPipelines, PostNormAddRmsNormParams, QkNormKvNvfp4BatchedParams,
            QkNormKvNvfp4Params, QkNormRopeKvBf16BatchedParams, QkNormRopeKvBf16Params,
            dispatch_add_inplace, dispatch_bf16_gemm, dispatch_nvfp4_gate_up_swiglu,
            dispatch_nvfp4_linear_ex, dispatch_nvfp4_lm_head, dispatch_nvfp4_qkvg,
            dispatch_rmsnorm, metal_dispatch, write_u32s,
        },
        device::{
            MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
            MetalShardAllocator,
        },
    },
    weight_loader::{HostEmbedTable, load_nvfp4_linear},
};

use super::common::{
    AttnGeom, DecoderDimSummary, DecoderScratchSizes, LoadedDecoderWeights,
    allocate_layer_kv_caches, can_use_gpu_nvfp4_embed, copy_layer_kv_snapshot_to_host,
    decoder_weight_bytes, first_of_slot_run, load_and_validate_dense_gqa_spec,
    load_decoder_core_weights, mamba_snapshot_layout, need_sep_mlp, open_decoder_checkpoint,
    resolve_prefill_chunk, resolve_stage, restore_layer_kv_snapshot_from_host, swa_snapshot_layout,
};
use super::dflash_metal::{Dflash2MetalState, DflashMetalCtx, DflashMetalPipelines};
use super::mistral5_cpu::embed_wide_init_cpu;
use super::mistral5_metal::Mistral5MetalOps;

/// Maximum concurrent request slots supported by [`MetalDecoderBackend`].
pub const MAX_GENERIC_METAL_BATCH: usize = 8;

/// Default prefill chunk size on Apple10+ Metal 4 Neural Accelerators for [`MetalDecoderBackend`].
pub const DEFAULT_DECODER_METAL4_PREFILL_CHUNK: usize = 512;

/// Target embedding table residency on Apple Silicon unified memory.
pub(super) enum MetalEmbedTable {
    GpuNvfp4(Nvfp4Linear<MetalBuffer>),
    Host(HostEmbedTable),
}

struct GenericMetalPipelines {
    lib: MetalLibrary,
    is_metal4: bool,
    archive_hit: bool,
    compile_secs: f64,
    rmsnorm_bf16: MetalPipeline,
    post_norm_add_rmsnorm: MetalPipeline,
    embed_nvfp4: Option<MetalPipeline>,
    nvfp4: Option<Nvfp4LinearPipelines>,
    gemm_bf16: Option<MetalPipeline>,
    qk_norm_rope_kv_bf16: Option<MetalPipeline>,
    qk_norm_kv_nvfp4: Option<MetalPipeline>,
    dflash_qk_norm_rope_kv: Option<MetalPipeline>,
    gqa_attn_bf16: Option<MetalPipeline>,
    gqa_attn_bf16_splitk: Option<MetalPipeline>,
    gqa_attn_nvfp4_splitk: Option<MetalPipeline>,
    gqa_attn_splitk_reduce: Option<MetalPipeline>,
    qk_norm_rope_kv_bf16_batched: Option<MetalPipeline>,
    qk_norm_kv_nvfp4_batched: Option<MetalPipeline>,
    gqa_attn_bf16_batched: Option<MetalPipeline>,
    gqa_attn_bf16_batched_splitk: Option<MetalPipeline>,
    gqa_attn_nvfp4_splitk_batched: Option<MetalPipeline>,
    swiglu_bf16: MetalPipeline,
    relu2_bf16: MetalPipeline,
    add_inplace_bf16: MetalPipeline,
    argmax_f32: MetalPipeline,
    router_gemm_bf16_f32: Option<MetalPipeline>,
    moe_router_sigmoid_bias: Option<MetalPipeline>,
    moe_bf16_w1_relu2: Option<MetalPipeline>,
    moe_nvfp4_w1_relu2: Option<MetalPipeline>,
    moe_bf16_down_combine: Option<MetalPipeline>,
    moe_nvfp4_w2_combine: Option<MetalPipeline>,
    mamba2_conv1d_silu: Option<MetalPipeline>,
    mamba2_ssd_scan: Option<MetalPipeline>,
    mamba_rmsnorm_gated: Option<MetalPipeline>,
    dflash: Option<DflashMetalPipelines>,
}

impl GenericMetalPipelines {
    #[expect(
        clippy::too_many_lines,
        reason = "Compiles all selected canonical Metal pipelines with PSO hints in parallel."
    )]
    fn compile(dev: &MetalDevice, bundle_spec: &CanonicalBundleSpec) -> Result<Self> {
        let t_compile = Instant::now();
        let src = emit_canonical_decoder_metal_source(bundle_spec)
            .context("emitting canonical decoder MSL source from laminar-core")?;
        let lib = dev.compile_source(&src)?;
        let is_metal4 = lib.is_metal4();
        let archive_hit = lib.archive_loaded();
        let selected: BTreeSet<&str> = bundle_spec.selected_kernel_names().into_iter().collect();
        let has_nvfp4 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A16);

        // Compile required + selected non-NVFP4 pipelines with immutable read-only buffer masks
        // (max_tg = 0 inherits the exact MSL `[[max_total_threads_per_threadgroup(N)]]` emitted by
        // Laminar BlockIr; parallelized across threads on cold binary-archive miss).
        let base_specs: [(&str, u32, u32, bool); 27] = [
            // Always compiled:
            (
                "laminar_rmsnorm_bf16",
                0,
                (1 << 0) | (1 << 1) | (1 << 3),
                true,
            ),
            (
                "laminar_post_norm_add_rmsnorm_bf16",
                0,
                (1 << 1) | (1 << 2) | (1 << 3) | (1 << 5),
                true,
            ),
            (
                "laminar_swiglu_bf16",
                0,
                (1 << 0) | (1 << 1) | (1 << 3),
                true,
            ),
            ("laminar_relu2_bf16", 0, (1 << 0) | (1 << 2), true),
            ("laminar_add_inplace_bf16", 0, (1 << 1) | (1 << 2), true),
            ("laminar_argmax_f32", 0, (1 << 0) | (1 << 2), true),
            // Optional canonical kernels:
            (
                "laminar_embed_nvfp4_bf16",
                0,
                (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4),
                false,
            ),
            (
                "laminar_gemm_bf16",
                128,
                (1 << 0) | (1 << 1) | (1 << 3),
                false,
            ),
            (
                "laminar_qk_norm_rope_kv_append_bf16",
                0,
                (1 << 2) | (1 << 5),
                false,
            ),
            (
                "laminar_qk_norm_kv_append_nvfp4",
                0,
                (1 << 2) | (1 << 7),
                false,
            ),
            (
                "laminar_dflash_qk_norm_rope_kv_append",
                0,
                (1 << 2) | (1 << 3) | (1 << 4) | (1 << 7),
                false,
            ),
            (
                "laminar_gqa_attn_bf16",
                0,
                (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 5),
                false,
            ),
            (
                "laminar_gqa_attn_bf16_splitk",
                0,
                (1 << 0) | (1 << 1) | (1 << 2) | (1 << 5),
                false,
            ),
            ("laminar_gqa_attn_nvfp4_splitk", 0, 0x1F | (1 << 7), false),
            (
                "laminar_gqa_attn_splitk_reduce",
                0,
                (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4),
                false,
            ),
            (
                "laminar_qk_norm_rope_kv_append_bf16_batched",
                0,
                (1 << 2) | (1 << 5) | (1 << 6) | (1 << 7),
                false,
            ),
            (
                "laminar_qk_norm_kv_append_nvfp4_batched",
                0,
                (1 << 2) | (1 << 7) | (1 << 8) | (1 << 9),
                false,
            ),
            (
                "laminar_gqa_attn_bf16_batched",
                0,
                0x0F | (1 << 5) | (1 << 6) | (1 << 7),
                false,
            ),
            (
                "laminar_gqa_attn_bf16_batched_splitk",
                0,
                0x07 | (1 << 5) | (1 << 6) | (1 << 7),
                false,
            ),
            (
                "laminar_gqa_attn_nvfp4_splitk_batched",
                0,
                0x1F | (1 << 7) | (1 << 8) | (1 << 9),
                false,
            ),
            (
                "laminar_moe_router_gemm_bf16_f32",
                0,
                (1 << 0) | (1 << 1) | (1 << 3),
                false,
            ),
            (
                "laminar_moe_router_sigmoid_bias_topk",
                0,
                (1 << 0) | (1 << 1) | (1 << 4),
                false,
            ),
            ("laminar_moe_bf16_w1_relu2", 0, 0, false),
            ("laminar_moe_nvfp4_w1_relu2", 0, 0, false),
            ("laminar_moe_bf16_down_combine", 0, 0, false),
            ("laminar_moe_nvfp4_w2_combine", 0, 0, false),
            ("laminar_mamba2_conv1d_silu", 0, 0, false),
        ];
        let tail_specs: [(&str, u32, u32, bool); 2] = [
            ("laminar_mamba2_ssd_scan", 0, 0, false),
            ("laminar_mamba_rmsnorm_gated_bf16", 0, 0, false),
        ];
        let active: Vec<(usize, &str, u32, u32)> = base_specs
            .iter()
            .chain(tail_specs.iter())
            .enumerate()
            .filter_map(|(idx, &(name, max_tg, imm, required))| {
                (required || selected.contains(name)).then_some((idx, name, max_tg, imm))
            })
            .collect();

        let (compiled_base, nvfp4, dflash) = std::thread::scope(|s| -> Result<_> {
            let h_nvfp4 = has_nvfp4.then(|| s.spawn(|| Nvfp4LinearPipelines::compile(dev, &lib)));
            let h_dflash = bundle_spec
                .include_dflash
                .then(|| s.spawn(|| DflashMetalPipelines::compile(dev, &lib)));
            let base_res: Vec<(usize, MetalPipeline)> = if archive_hit || active.len() <= 2 {
                active
                    .iter()
                    .map(|&(idx, name, max_tg, imm)| {
                        Ok((
                            idx,
                            dev.create_pipeline_with_opts(&lib, name, true, max_tg, imm, &[])?,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                let n_workers = std::thread::available_parallelism()
                    .map_or(4, std::num::NonZeroUsize::get)
                    .clamp(1, 8)
                    .min(active.len());
                let chunk = active.len().div_ceil(n_workers);
                let workers: Vec<_> = active
                    .chunks(chunk)
                    .map(|part| {
                        s.spawn(|| -> Result<Vec<(usize, MetalPipeline)>> {
                            part.iter()
                                .map(|&(idx, name, max_tg, imm)| {
                                    Ok((
                                        idx,
                                        dev.create_pipeline_with_opts(
                                            &lib,
                                            name,
                                            true,
                                            max_tg,
                                            imm,
                                            &[],
                                        )?,
                                    ))
                                })
                                .collect()
                        })
                    })
                    .collect();
                let mut out = Vec::with_capacity(active.len());
                for w in workers {
                    out.extend(
                        w.join()
                            .map_err(|_| anyhow::anyhow!("Metal PSO worker thread panicked"))??,
                    );
                }
                out
            };
            let nvfp4 = h_nvfp4
                .map(|h| {
                    h.join()
                        .map_err(|_| anyhow::anyhow!("NVFP4 Metal PSO thread panicked"))?
                })
                .transpose()?;
            let dflash = h_dflash
                .map(|h| {
                    h.join()
                        .map_err(|_| anyhow::anyhow!("DFlash Metal PSO thread panicked"))?
                })
                .transpose()?;
            Ok((base_res, nvfp4, dflash))
        })?;

        let mut slots: [Option<MetalPipeline>; 29] = std::array::from_fn(|_| None);
        for (idx, pipe) in compiled_base {
            slots[idx] = Some(pipe);
        }
        let mut iter = slots.into_iter();
        let mut next = || iter.next().flatten();
        let compile_secs = t_compile.elapsed().as_secs_f64();
        let pipes = Self {
            is_metal4,
            archive_hit,
            compile_secs,
            rmsnorm_bf16: next().expect("rmsnorm_bf16"),
            post_norm_add_rmsnorm: next().expect("post_norm_add_rmsnorm"),
            swiglu_bf16: next().expect("swiglu_bf16"),
            relu2_bf16: next().expect("relu2_bf16"),
            add_inplace_bf16: next().expect("add_inplace_bf16"),
            argmax_f32: next().expect("argmax_f32"),
            embed_nvfp4: next(),
            nvfp4,
            gemm_bf16: next(),
            qk_norm_rope_kv_bf16: next(),
            qk_norm_kv_nvfp4: next(),
            dflash_qk_norm_rope_kv: next(),
            gqa_attn_bf16: next(),
            gqa_attn_bf16_splitk: next(),
            gqa_attn_nvfp4_splitk: next(),
            gqa_attn_splitk_reduce: next(),
            qk_norm_rope_kv_bf16_batched: next(),
            qk_norm_kv_nvfp4_batched: next(),
            gqa_attn_bf16_batched: next(),
            gqa_attn_bf16_batched_splitk: next(),
            gqa_attn_nvfp4_splitk_batched: next(),
            router_gemm_bf16_f32: next(),
            moe_router_sigmoid_bias: next(),
            moe_bf16_w1_relu2: next(),
            moe_nvfp4_w1_relu2: next(),
            moe_bf16_down_combine: next(),
            moe_nvfp4_w2_combine: next(),
            mamba2_conv1d_silu: next(),
            mamba2_ssd_scan: next(),
            mamba_rmsnorm_gated: next(),
            dflash,
            lib,
        };
        pipes.lib.flush_archive();
        Ok(pipes)
    }
}

struct MetalLoraPair {
    a: MetalBuffer,
    b_scaled: MetalBuffer,
    in_features: usize,
    out_features: usize,
    padded_rank: usize,
    scale: f32,
}

struct MetalLoraState {
    pairs: BTreeMap<(usize, LoraTargetModule), MetalLoraPair>,
    mid: MetalBuffer,
    delta: MetalBuffer,
    total_bytes: usize,
}

impl MetalLoraState {
    fn from_adapter(
        dev: &MetalDevice,
        adapter: &LoraAdapter,
        stage: StageRange,
        max_chunk: usize,
    ) -> Result<Self> {
        let mut pairs = BTreeMap::new();
        let mut max_padded_rank = 0usize;
        let mut max_out_dim = 0usize;
        let mut weight_bytes = 0usize;

        for ((layer, module), pair) in &adapter.layers {
            if *layer < stage.start_layer || *layer >= stage.end_layer {
                continue;
            }
            if !matches!(
                module,
                LoraTargetModule::QProj
                    | LoraTargetModule::KProj
                    | LoraTargetModule::VProj
                    | LoraTargetModule::OProj
                    | LoraTargetModule::GateProj
                    | LoraTargetModule::UpProj
                    | LoraTargetModule::DownProj
            ) {
                continue;
            }
            let (padded_rank, a_bytes, b_bytes) = pair.to_padded_bf16_bytes(32);
            let mut a = dev.alloc_buffer(a_bytes.len().max(16))?;
            a.as_bytes_mut()[..a_bytes.len()].copy_from_slice(&a_bytes);
            let mut b_scaled = dev.alloc_buffer(b_bytes.len().max(16))?;
            b_scaled.as_bytes_mut()[..b_bytes.len()].copy_from_slice(&b_bytes);
            weight_bytes += a_bytes.len() + b_bytes.len();
            max_padded_rank = max_padded_rank.max(padded_rank);
            max_out_dim = max_out_dim.max(pair.out_features);
            pairs.insert(
                (*layer, module.clone()),
                MetalLoraPair {
                    a,
                    b_scaled,
                    in_features: pair.in_features,
                    out_features: pair.out_features,
                    padded_rank,
                    scale: pair.scale,
                },
            );
        }

        let mid_bytes = (max_chunk * max_padded_rank * 2).max(16);
        let delta_bytes = (max_chunk * max_out_dim * 2).max(16);
        let mid = dev.alloc_buffer(mid_bytes)?;
        let delta = dev.alloc_buffer(delta_bytes)?;
        Ok(Self {
            pairs,
            mid,
            delta,
            total_bytes: weight_bytes + mid_bytes + delta_bytes,
        })
    }

    fn has_module(&self, layer: usize, module: &LoraTargetModule) -> bool {
        self.pairs.contains_key(&(layer, module.clone()))
    }
}

/// Live Apple Silicon Metal backend for [`GenericDecoderEngine`].
pub struct MetalDecoderBackend {
    dev: MetalDevice,
    spec: DecoderArchSpec,
    stage: StageRange,
    pipes: GenericMetalPipelines,
    ml5: Option<Mistral5MetalOps>,
    embed_tokens: Option<MetalEmbedTable>,
    layers: Vec<GenericLayerWeights<MetalBuffer>>,
    final_norm: Option<MetalBuffer>,
    final_read_logit: Option<[f32; 4]>,
    lm_head: Option<LinearWeight<MetalBuffer>>,
    total_weight_bytes: usize,
    kv_mode: DecoderKvMode,
    capacity: usize,
    max_chunk: usize,
    swa_ring_cap: usize,
    swa_slot_bytes: usize,
    kv_caches: Vec<LayerKvCache<MetalBuffer>>,
    tok_buf: MetalBuffer,
    residual: MetalBuffer,
    normed: MetalBuffer,
    q_buf: MetalBuffer,
    k_buf: MetalBuffer,
    v_buf: MetalBuffer,
    gate_buf: MetalBuffer,
    attn_out: MetalBuffer,
    sub_out: MetalBuffer,
    mlp_gate_buf: MetalBuffer,
    mlp_up_buf: MetalBuffer,
    mlp_act: MetalBuffer,
    mamba_proj_buf: MetalBuffer,
    mamba_conv_out: MetalBuffer,
    mamba_ssm_out: MetalBuffer,
    mamba_norm_out: MetalBuffer,
    moe_router_logits: MetalBuffer,
    moe_topk_ids: MetalBuffer,
    moe_topk_weights: MetalBuffer,
    moe_expert_hidden: MetalBuffer,
    moe_shared_out: MetalBuffer,
    moe_latent_in: MetalBuffer,
    moe_latent_out: MetalBuffer,
    wide_streams: MetalBuffer,
    wide_normed2: MetalBuffer,
    gdp_qkv_buf: MetalBuffer,
    gdp_db_buf: MetalBuffer,
    mixer_tmp: MetalBuffer,
    dsa_idx_q_norm: MetalBuffer,
    dsa_idx_q: MetalBuffer,
    dsa_idx_kw: MetalBuffer,
    dsa_idx_scores: MetalBuffer,
    dsa_topk: MetalBuffer,
    part_o: MetalBuffer,
    part_ml: MetalBuffer,
    logits_bf16: MetalBuffer,
    logits_f32: MetalBuffer,
    argmax_ids: MetalBuffer,
    batch_pos_ids: MetalBuffer,
    batch_slot_offsets: MetalBuffer,
    dflash: Option<Dflash2MetalState>,
    lora: Option<MetalLoraState>,
    lora_token_mask: Option<Vec<bool>>,
}

/// Complete Apple Silicon Metal runtime for any dense [`DecoderArchSpec`] checkpoint.
pub type GenericMetalDecoderModel = GenericDecoderEngine<MetalDecoderBackend>;

impl GenericMetalDecoderModel {
    /// Auto-detects `config.json`, loads weights with BF16 KV and no external drafter, and
    /// constructs a ready-to-run [`GenericMetalDecoderModel`].
    pub fn load(model_dir: impl AsRef<Path>, capacity: usize, max_batch: usize) -> Result<Self> {
        Self::load_with_options(model_dir, DecoderLoadOptions::bf16(capacity, max_batch))
    }

    /// Auto-detects `config.json`, loads weights, hybrid BF16/NVFP4 KV caches, and optional
    /// `DFlash-2` drafter according to `opts`, returning a [`GenericMetalDecoderModel`].
    pub fn load_with_options(
        model_dir: impl AsRef<Path>,
        opts: DecoderLoadOptions<'_>,
    ) -> Result<Self> {
        let max_batch = opts.max_batch.clamp(1, MAX_GENERIC_METAL_BATCH);
        let backend = MetalDecoderBackend::load_with_options(model_dir.as_ref(), opts)?;
        let cap = backend.capacity;
        let max_chunk = backend.max_chunk;
        Self::from_backend(backend, cap, max_batch, max_chunk)
    }
}

impl MetalDecoderBackend {
    /// Loads a dense Hugging Face checkpoint onto Apple Silicon Metal with BF16 KV cache.
    pub fn load(model_dir: &Path, capacity: usize, max_batch: usize) -> Result<Self> {
        Self::load_with_options(model_dir, DecoderLoadOptions::bf16(capacity, max_batch))
    }

    /// Loads a dense Hugging Face checkpoint onto Apple Silicon Metal with explicit KV cache
    /// precision and optional `DFlash-2` speculative drafter.
    #[expect(
        clippy::too_many_lines,
        reason = "loads DecoderArchSpec, weights, hybrid KV caches, optional DFlash-2 drafter, and Metal scratch buffers"
    )]
    pub fn load_with_options(model_dir: &Path, opts: DecoderLoadOptions<'_>) -> Result<Self> {
        let t0 = Instant::now();
        let spec = load_and_validate_dense_gqa_spec(model_dir)?;
        let stage = resolve_stage(&spec, opts.stage)?;
        ensure!(
            opts.dflash_dir.is_none() || stage.is_full(),
            "DFlash-2 speculative drafter requires a full single-stage model"
        );
        ensure!(
            opts.device_ordinal == 0,
            "MetalDecoderBackend supports system default GPU (device_ordinal == 0), got {}",
            opts.device_ordinal
        );

        let dev = MetalDevice::system_default()?;
        let (index, scheme) = open_decoder_checkpoint(model_dir, &spec)?;
        let t_weights = Instant::now();
        let shard_alloc = MetalShardAllocator::new(&dev, &index);
        let h = spec.hidden;
        let embed_name = scheme.embed_name();
        let embed_tokens = if stage.has_embed {
            if can_use_gpu_nvfp4_embed(&index, &spec, &embed_name) {
                Some(MetalEmbedTable::GpuNvfp4(load_nvfp4_linear(
                    &index,
                    &shard_alloc,
                    &embed_name,
                    spec.vocab,
                    h,
                )?))
            } else {
                Some(MetalEmbedTable::Host(HostEmbedTable::load(
                    &index,
                    &embed_name,
                    spec.vocab,
                    h,
                )?))
            }
        } else {
            None
        };

        let dims = DecoderDimSummary::from_spec_range(&spec, stage, opts.kv_mode);
        let LoadedDecoderWeights {
            layers,
            final_norm,
            final_read_logit,
            lm_head,
        } = load_decoder_core_weights(&index, &shard_alloc, &spec, &scheme, stage)?;
        let weight_load_secs = t_weights.elapsed().as_secs_f64();
        let nocopy_gib = shard_alloc.nocopy_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);

        let lora_adapter = opts
            .lora_dir
            .map(|p| LoraAdapter::load(p, opts.lora_scale))
            .transpose()?;
        let lora_needs_sep_mlp = lora_adapter.as_ref().is_some_and(|la| {
            la.layers
                .keys()
                .any(|(_, m)| matches!(m, LoraTargetModule::GateProj | LoraTargetModule::UpProj))
        });

        let (layers_nvfp4, has_bf16) = detect_loaded_weight_precisions(&layers, lm_head.as_ref());
        let include_nvfp4_embed = matches!(embed_tokens, Some(MetalEmbedTable::GpuNvfp4(_)));
        let has_nvfp4 = layers_nvfp4 || include_nvfp4_embed;
        let max_batch = opts.max_batch.clamp(1, MAX_GENERIC_METAL_BATCH);
        let include_splitk = dims.has_nvfp4_kv || dims.has_weightless_128;
        let include_batched = dims.has_nvfp4_kv || (max_batch > 1 && dims.has_weightless_128);
        let bundle_spec = canonical_bundle_spec_for_generic_decoder_with_options(
            &spec,
            has_nvfp4,
            has_bf16 || lora_adapter.is_some(),
            dims.kv_precision(),
            include_splitk,
            include_batched,
            include_nvfp4_embed,
            opts.dflash_dir.is_some(),
        );
        let kernel_count = bundle_spec.selected_kernel_names().len();
        let pipes = GenericMetalPipelines::compile(&dev, &bundle_spec)?;
        let ml5 = if dims.has_mistral5_ops() {
            Some(Mistral5MetalOps::compile(&dev)?)
        } else {
            None
        };

        let sizing = dims.kv_sizing(opts.capacity);
        let effective_kv_mode = dims.effective_kv_mode();
        let (kv_caches, kv_bytes) =
            allocate_layer_kv_caches(&spec, &dev, sizing, max_batch, opts.kv_mode, stage)?;

        let default_chunk = if pipes.is_metal4 {
            DEFAULT_DECODER_METAL4_PREFILL_CHUNK
        } else {
            DEFAULT_DECODER_PREFILL_CHUNK
        };
        let max_chunk = resolve_prefill_chunk(default_chunk, 64, true);

        let dflash = opts
            .dflash_dir
            .map(|dir| Dflash2MetalState::load(&dev, dir, &spec, max_chunk, max_batch))
            .transpose()?;
        let lora = lora_adapter
            .as_ref()
            .map(|adapter| MetalLoraState::from_adapter(&dev, adapter, stage, max_chunk))
            .transpose()?;

        let embed_gpu_bytes = match embed_tokens.as_ref() {
            Some(MetalEmbedTable::GpuNvfp4(e)) => e.byte_len(),
            Some(MetalEmbedTable::Host(_)) | None => 0,
        };
        let total_weight_bytes = decoder_weight_bytes(
            embed_gpu_bytes,
            &layers,
            final_norm.as_ref(),
            lm_head.as_ref(),
        ) + dflash.as_ref().map_or(0, Dflash2MetalState::total_bytes)
            + lora.as_ref().map_or(0, |l| l.total_bytes);

        let scratch = DecoderScratchSizes::from_dims(
            &spec,
            &dims,
            max_chunk,
            need_sep_mlp(&layers) || lora_needs_sep_mlp,
            matches!(lm_head, Some(LinearWeight::Bf16 { .. })),
            stage.has_lm_head,
            16,
        );
        let part_slots = MAX_ATTN_PART_SLOTS.max(max_chunk);
        let (part_o_bytes, part_ml_bytes) = if include_splitk && dims.has_gqa {
            (
                part_slots * dims.max_n_q * dims.max_hd * 4,
                part_slots * dims.max_n_q * 8,
            )
        } else {
            (16, 16)
        };
        let embed_desc = match embed_tokens.as_ref() {
            Some(MetalEmbedTable::GpuNvfp4(_)) => "GPU NVFP4 embed".to_owned(),
            Some(MetalEmbedTable::Host(he)) => format!(
                "{:.1} MiB host embed",
                he.host_byte_len() as f64 / (1024.0 * 1024.0)
            ),
            None => "no embed (stage>0)".to_owned(),
        };
        eprintln!(
            "[generic-metal] loaded {} (layers {}..{}/{}, {} canonical laminar_* shaders, kv={:?}, {:.2} GiB weights [{:.2} GiB zero-copy mmap], {:.2} GiB KV, {}) in {:.2}s (weights: {:.2}s | metal PSOs: {:.2}s [{}])",
            spec.arch_name,
            stage.start_layer,
            stage.end_layer,
            stage.total_layers,
            kernel_count,
            effective_kv_mode,
            total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            nocopy_gib,
            kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            embed_desc,
            t0.elapsed().as_secs_f64(),
            weight_load_secs,
            pipes.compile_secs,
            if pipes.archive_hit {
                "archive hit"
            } else {
                "cold compile"
            },
        );

        Ok(Self {
            tok_buf: dev.alloc_buffer(if include_nvfp4_embed {
                max_chunk * 4
            } else {
                16
            })?,
            residual: dev.alloc_buffer(scratch.hidden_bytes)?,
            normed: dev.alloc_buffer(scratch.hidden_bytes)?,
            q_buf: dev.alloc_buffer(scratch.q_bytes)?,
            k_buf: dev.alloc_buffer(scratch.kv_bytes)?,
            v_buf: dev.alloc_buffer(scratch.kv_bytes)?,
            gate_buf: dev.alloc_buffer(scratch.q_bytes)?,
            attn_out: dev.alloc_buffer(scratch.q_bytes)?,
            sub_out: dev.alloc_buffer(scratch.hidden_bytes)?,
            mlp_gate_buf: dev.alloc_buffer(scratch.mlp_sep_bytes)?,
            mlp_up_buf: dev.alloc_buffer(scratch.mlp_sep_bytes)?,
            mlp_act: dev.alloc_buffer(scratch.mlp_act_bytes)?,
            mamba_proj_buf: dev.alloc_buffer(scratch.mamba_proj_bytes)?,
            mamba_conv_out: dev.alloc_buffer(scratch.mamba_conv_bytes)?,
            mamba_ssm_out: dev.alloc_buffer(scratch.mamba_din_bytes)?,
            mamba_norm_out: dev.alloc_buffer(scratch.mamba_din_bytes)?,
            moe_router_logits: dev.alloc_buffer(scratch.moe_router_logits_bytes)?,
            moe_topk_ids: dev.alloc_buffer(scratch.moe_topk_bytes)?,
            moe_topk_weights: dev.alloc_buffer(scratch.moe_topk_bytes)?,
            moe_expert_hidden: dev.alloc_buffer(scratch.moe_expert_hidden_bytes)?,
            moe_shared_out: dev.alloc_buffer(scratch.moe_shared_bytes)?,
            moe_latent_in: dev.alloc_buffer(scratch.moe_latent_bytes)?,
            moe_latent_out: dev.alloc_buffer(scratch.moe_latent_bytes)?,
            wide_streams: dev.alloc_buffer(scratch.wide_streams_bytes)?,
            wide_normed2: dev.alloc_buffer(scratch.wide_normed2_bytes)?,
            gdp_qkv_buf: dev.alloc_buffer(scratch.gdp_qkv_bytes)?,
            gdp_db_buf: dev.alloc_buffer(scratch.gdp_db_bytes)?,
            mixer_tmp: dev.alloc_buffer(scratch.mixer_tmp_bytes)?,
            dsa_idx_q_norm: dev.alloc_buffer(scratch.dsa_idx_q_norm_bytes)?,
            dsa_idx_q: dev.alloc_buffer(scratch.dsa_idx_q_bytes)?,
            dsa_idx_kw: dev.alloc_buffer(scratch.dsa_idx_kw_bytes)?,
            dsa_idx_scores: dev.alloc_buffer(if dims.has_dsa {
                (max_chunk * sizing.capacity * 4).max(16)
            } else {
                16
            })?,
            dsa_topk: dev.alloc_buffer(scratch.dsa_topk_bytes)?,
            part_o: dev.alloc_buffer(part_o_bytes)?,
            part_ml: dev.alloc_buffer(part_ml_bytes)?,
            logits_bf16: dev.alloc_buffer(scratch.logits_bf16_bytes)?,
            logits_f32: dev.alloc_buffer(scratch.logits_f32_bytes)?,
            argmax_ids: dev.alloc_buffer(scratch.logit_rows * 4)?,
            batch_pos_ids: dev.alloc_buffer(MAX_GENERIC_METAL_BATCH * 4)?,
            batch_slot_offsets: dev.alloc_buffer(MAX_GENERIC_METAL_BATCH * 4)?,
            dev,
            spec,
            stage,
            pipes,
            ml5,
            embed_tokens,
            layers,
            final_norm,
            final_read_logit,
            lm_head,
            total_weight_bytes,
            kv_mode: effective_kv_mode,
            capacity: sizing.capacity,
            max_chunk,
            swa_ring_cap: sizing.swa_ring_cap,
            swa_slot_bytes: sizing.swa_slot_bytes,
            kv_caches,
            dflash,
            lora,
            lora_token_mask: None,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches BF16 LoRA delta with optional FuseSpec per-token mask on Metal"
    )]
    fn dispatch_lora_module(
        cmd: &mut MetalCmdEncoder,
        pipes: &GenericMetalPipelines,
        lora: Option<&MetalLoraState>,
        mask: Option<&[bool]>,
        global_l: usize,
        module: &LoraTargetModule,
        input: &MetalBuffer,
        output: &MetalBuffer,
        n_toks: usize,
    ) -> Result<()> {
        let Some(lora) = lora else {
            return Ok(());
        };
        let Some(pair) = lora.pairs.get(&(global_l, module.clone())) else {
            return Ok(());
        };
        if n_toks == 0 || pair.scale == 0.0 {
            return Ok(());
        }
        let runs = active_mask_runs(n_toks, mask);
        if runs.is_empty() {
            return Ok(());
        }
        let gemm = pipes
            .gemm_bf16
            .as_ref()
            .context("laminar_gemm_bf16 pipeline compiled for LoRA")?;
        dispatch_bf16_gemm(
            cmd,
            gemm,
            None,
            input,
            &pair.a,
            &lora.mid,
            n_toks,
            pair.padded_rank,
            pair.in_features,
        );
        dispatch_bf16_gemm(
            cmd,
            gemm,
            None,
            &lora.mid,
            &pair.b_scaled,
            &lora.delta,
            n_toks,
            pair.out_features,
            pair.padded_rank,
        );
        for run in runs {
            let byte_off = (run.start * pair.out_features * 2) as u64;
            let n_elems = ((run.end - run.start) * pair.out_features) as u32;
            metal_dispatch(
                cmd,
                &pipes.add_inplace_bf16,
                [n_elems.div_ceil(256), 1, 1],
                [256, 1, 1],
                &[(output, byte_off), (&lora.delta, byte_off)],
                &ElemParams { n_elems },
            );
        }
        Ok(())
    }

    fn dispatch_linear_ex(
        cmd: &mut MetalCmdEncoder,
        pipes: &GenericMetalPipelines,
        input: &MetalBuffer,
        weight: &LinearWeight<MetalBuffer>,
        output: &MetalBuffer,
        rows: usize,
        add_inplace: bool,
    ) -> Result<bool> {
        match weight {
            LinearWeight::Nvfp4(linear) => {
                let nvfp4 = pipes
                    .nvfp4
                    .as_ref()
                    .context("NVFP4 canonical pipelines compiled for NVFP4 weights")?;
                dispatch_nvfp4_linear_ex(
                    cmd,
                    nvfp4,
                    pipes.is_metal4,
                    input,
                    linear,
                    output,
                    rows,
                    add_inplace,
                );
                Ok(add_inplace)
            }
            LinearWeight::Bf16 {
                w: buf,
                out_dim,
                in_dim,
            } => {
                let gemm = pipes
                    .gemm_bf16
                    .as_ref()
                    .context("BF16 canonical GEMM pipeline compiled for BF16 weights")?;
                dispatch_bf16_gemm(cmd, gemm, None, input, buf, output, rows, *out_dim, *in_dim);
                Ok(false)
            }
            other => bail!(
                "MetalDecoderBackend currently executes NVFP4 and BF16 linear weights, got {:?}",
                other.format()
            ),
        }
    }

    fn dispatch_linear(
        cmd: &mut MetalCmdEncoder,
        pipes: &GenericMetalPipelines,
        input: &MetalBuffer,
        weight: &LinearWeight<MetalBuffer>,
        output: &MetalBuffer,
        rows: usize,
    ) -> Result<()> {
        let _ = Self::dispatch_linear_ex(cmd, pipes, input, weight, output, rows, false)?;
        Ok(())
    }

    fn dispatch_splitk_reduce(
        &self,
        cmd: &mut MetalCmdEncoder,
        q_off: u64,
        n_toks: usize,
        g: AttnGeom,
        n_splits: u32,
    ) {
        let pipe = self
            .pipes
            .gqa_attn_splitk_reduce
            .as_ref()
            .expect("Split-K reduce pipeline compiled");
        metal_dispatch(
            cmd,
            pipe,
            [g.n_q as u32, n_toks as u32, 1],
            [32, 1, 1],
            &[
                (&self.part_o, 0),
                (&self.part_ml, 0),
                (&self.gate_buf, q_off),
                (&self.attn_out, q_off),
            ],
            &GqaAttnSplitkReduceParams {
                n_toks: n_toks as u32,
                n_q: g.n_q as u32,
                head_dim: g.head_dim as u32,
                n_splits,
                use_gate: u32::from(g.output_gate),
            },
        );
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "encodes single-slot SWA/Global BF16/NVFP4 KV append and GQA attention"
    )]
    fn encode_layer_kv_attn_single(
        &self,
        cmd: &mut MetalCmdEncoder,
        layer: usize,
        slot: usize,
        pos0: usize,
        global_base: usize,
        global_limit: usize,
        rows: usize,
        row_idx: usize,
        g: AttnGeom,
    ) {
        let q_off = (row_idx * g.n_q * g.head_dim * 2) as u64;
        let kv_w = g.n_kv * g.head_dim;
        let kv_off = (row_idx * kv_w * 2) as u64;
        let GenericMixerWeights::GqaAttn(ref aw) = self.layers[layer].mixer else {
            unreachable!("encode_layer_kv_attn_single called on non-GqaAttn layer");
        };

        match &self.kv_caches[layer] {
            LayerKvCache::SwaBf16 { k: kv_k, v: kv_v } => {
                let base = (slot * self.swa_ring_cap * kv_w * 2) as u64;
                self.encode_bf16_qk_append(
                    cmd,
                    q_off,
                    kv_off,
                    kv_k,
                    kv_v,
                    base,
                    aw,
                    pos0,
                    rows,
                    g,
                    self.swa_ring_cap,
                    true,
                );
                let eff_kv = if g.window > 0 {
                    (pos0 + rows).min(g.window)
                } else {
                    pos0 + rows
                };
                self.encode_bf16_gqa_single(
                    cmd,
                    q_off,
                    kv_k,
                    kv_v,
                    base,
                    pos0,
                    rows,
                    g,
                    g.window,
                    self.swa_ring_cap,
                    true,
                    eff_kv,
                );
            }
            LayerKvCache::GlobalBf16 { k: kv_k, v: kv_v } => {
                let base = (global_base * kv_w * 2) as u64;
                let cap = global_limit
                    .max(pos0 + rows)
                    .min(self.capacity.saturating_sub(global_base));
                self.encode_bf16_qk_append(
                    cmd, q_off, kv_off, kv_k, kv_v, base, aw, pos0, rows, g, cap, false,
                );
                self.encode_bf16_gqa_single(
                    cmd,
                    q_off,
                    kv_k,
                    kv_v,
                    base,
                    pos0,
                    rows,
                    g,
                    0,
                    cap,
                    false,
                    pos0 + rows,
                );
            }
            LayerKvCache::GlobalNvfp4 {
                k_u8,
                k_sc,
                v_u8,
                v_sc,
            } => {
                let eps = g.weightless_eps(self.spec.final_norm.eps);
                let (d_off, s_off) = (
                    (global_base * g.n_kv * 64) as u64,
                    (global_base * g.n_kv * 8) as u64,
                );
                metal_dispatch(
                    cmd,
                    self.pipes
                        .qk_norm_kv_nvfp4
                        .as_ref()
                        .expect("NVFP4 KV append pipeline compiled"),
                    [(g.n_q + g.n_kv) as u32, rows as u32, 1],
                    [128, 1, 1],
                    &[
                        (&self.q_buf, q_off),
                        (&self.k_buf, kv_off),
                        (&self.v_buf, kv_off),
                        (k_u8, d_off),
                        (k_sc, s_off),
                        (v_u8, d_off),
                        (v_sc, s_off),
                    ],
                    &QkNormKvNvfp4Params {
                        pos0: pos0 as u32,
                        n_toks: rows as u32,
                        n_q: g.n_q as u32,
                        n_kv: g.n_kv as u32,
                        head_dim: g.head_dim as u32,
                        eps,
                    },
                );
                let n_splits = choose_attn_splits_metal(pos0 + rows, rows);
                let y_blocks = if self.pipes.is_metal4 && rows >= 4 {
                    (rows as u32).div_ceil(4)
                } else {
                    rows as u32
                };
                metal_dispatch(
                    cmd,
                    self.pipes
                        .gqa_attn_nvfp4_splitk
                        .as_ref()
                        .expect("NVFP4 Split-K attention pipeline compiled"),
                    [g.n_kv as u32, y_blocks, n_splits],
                    [128, 1, 1],
                    &[
                        (&self.q_buf, q_off),
                        (k_u8, d_off),
                        (k_sc, s_off),
                        (v_u8, d_off),
                        (v_sc, s_off),
                        (&self.part_o, 0),
                        (&self.part_ml, 0),
                    ],
                    &GqaAttnNvfp4SplitkParams {
                        pos0: pos0 as u32,
                        n_toks: rows as u32,
                        n_q: g.n_q as u32,
                        n_kv: g.n_kv as u32,
                        head_dim: g.head_dim as u32,
                        scale: g.scale,
                        n_splits,
                    },
                );
                self.dispatch_splitk_reduce(cmd, q_off, rows, g, n_splits);
            }
            LayerKvCache::None
            | LayerKvCache::Mamba2State { .. }
            | LayerKvCache::GdpState { .. }
            | LayerKvCache::DsaBf16 { .. } => {
                unreachable!("encode_layer_kv_attn_single called on non-GQA KV layer");
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "encodes BF16 QK-norm + RoPE + KV cache append for single slot"
    )]
    fn encode_bf16_qk_append(
        &self,
        cmd: &mut MetalCmdEncoder,
        q_off: u64,
        kv_off: u64,
        kv_k: &MetalBuffer,
        kv_v: &MetalBuffer,
        kv_base: u64,
        aw: &GenericAttnWeights<MetalBuffer>,
        pos0: usize,
        rows: usize,
        g: AttnGeom,
        kv_cap: usize,
        is_ring: bool,
    ) {
        match g.qk_norm {
            QkNormSpec::None if g.use_rope == 0 && !is_ring => {
                let row_bytes = (g.n_kv * g.head_dim * 2) as u64;
                let dst = kv_base + (pos0 as u64) * row_bytes;
                let copy_bytes = (rows as u64) * row_bytes;
                cmd.copy_buffer(&self.k_buf, kv_off, kv_k, dst, copy_bytes);
                cmd.copy_buffer(&self.v_buf, kv_off, kv_v, dst, copy_bytes);
            }
            QkNormSpec::Weightless { eps, .. } => metal_dispatch(
                cmd,
                self.pipes
                    .qk_norm_rope_kv_bf16
                    .as_ref()
                    .expect("BF16 QK-norm RoPE KV append pipeline compiled"),
                [(g.n_q + g.n_kv) as u32, rows as u32, 1],
                [64, 1, 1],
                &[
                    (&self.q_buf, q_off),
                    (&self.k_buf, kv_off),
                    (&self.v_buf, kv_off),
                    (kv_k, kv_base),
                    (kv_v, kv_base),
                ],
                &QkNormRopeKvBf16Params {
                    pos0: pos0 as u32,
                    n_toks: rows as u32,
                    n_q: g.n_q as u32,
                    n_kv: g.n_kv as u32,
                    head_dim: g.head_dim as u32,
                    eps,
                    rope_theta: g.rope_theta,
                    use_rope: g.use_rope,
                    kv_cap: kv_cap as u32,
                    is_ring: u32::from(is_ring),
                },
            ),
            QkNormSpec::RmsNorm { eps, .. } => metal_dispatch(
                cmd,
                self.pipes
                    .dflash_qk_norm_rope_kv
                    .as_ref()
                    .expect("guarded by use_gpu_qk"),
                [(g.n_q + g.n_kv) as u32, rows as u32, 1],
                [64, 1, 1],
                &[
                    (&self.q_buf, q_off),
                    (&self.k_buf, kv_off),
                    (&self.v_buf, kv_off),
                    (aw.q_norm.as_ref().expect("q_norm loaded"), 0),
                    (aw.k_norm.as_ref().expect("k_norm loaded"), 0),
                    (kv_k, kv_base),
                    (kv_v, kv_base),
                ],
                &DflashQkNormRopeKvParams {
                    pos0: pos0 as u32,
                    n_toks: rows as u32,
                    n_q: g.n_q as u32,
                    n_kv: g.n_kv as u32,
                    head_dim: g.head_dim as u32,
                    eps,
                    rope_theta: g.rope_theta,
                    kv_cap: kv_cap as u32,
                    do_q: 1,
                    write_kv: 1,
                },
            ),
            _ => unreachable!("guarded by use_gpu_qk"),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "encodes single-slot BF16 GQA attention with automatic Split-K dispatch"
    )]
    fn encode_bf16_gqa_single(
        &self,
        cmd: &mut MetalCmdEncoder,
        q_off: u64,
        kv_k: &MetalBuffer,
        kv_v: &MetalBuffer,
        kv_base: u64,
        pos0: usize,
        rows: usize,
        g: AttnGeom,
        window: usize,
        kv_cap: usize,
        is_ring: bool,
        eff_kv: usize,
    ) {
        let n_splits = if self.pipes.gqa_attn_bf16_splitk.is_some() {
            choose_attn_splits_metal(eff_kv, rows)
        } else {
            1
        };
        if n_splits > 1
            && let Some(splitk_pipe) = self.pipes.gqa_attn_bf16_splitk.as_ref()
        {
            let y_blocks = if self.pipes.is_metal4 && rows >= 4 {
                (rows as u32).div_ceil(4)
            } else {
                rows as u32
            };
            metal_dispatch(
                cmd,
                splitk_pipe,
                [g.n_kv as u32, y_blocks, n_splits],
                [128, 1, 1],
                &[
                    (&self.q_buf, q_off),
                    (kv_k, kv_base),
                    (kv_v, kv_base),
                    (&self.part_o, 0),
                    (&self.part_ml, 0),
                ],
                &GqaAttnBf16SplitkParams {
                    pos0: pos0 as u32,
                    n_toks: rows as u32,
                    n_q: g.n_q as u32,
                    n_kv: g.n_kv as u32,
                    head_dim: g.head_dim as u32,
                    scale: g.scale,
                    window: window as u32,
                    kv_cap: kv_cap as u32,
                    is_ring: u32::from(is_ring),
                    n_splits,
                },
            );
            self.dispatch_splitk_reduce(cmd, q_off, rows, g, n_splits);
        } else {
            let tg_x = if self.pipes.is_metal4 { 64 } else { 128 };
            metal_dispatch(
                cmd,
                self.pipes
                    .gqa_attn_bf16
                    .as_ref()
                    .expect("BF16 GQA attention pipeline compiled"),
                [g.n_kv as u32, (rows as u32).div_ceil(2), 1],
                [tg_x, 1, 1],
                &[
                    (&self.q_buf, q_off),
                    (kv_k, kv_base),
                    (kv_v, kv_base),
                    (&self.gate_buf, q_off),
                    (&self.attn_out, q_off),
                ],
                &GqaAttnBf16Params {
                    pos0: pos0 as u32,
                    n_toks: rows as u32,
                    n_q: g.n_q as u32,
                    n_kv: g.n_kv as u32,
                    head_dim: g.head_dim as u32,
                    scale: g.scale,
                    window: window as u32,
                    kv_cap: kv_cap as u32,
                    is_ring: u32::from(is_ring),
                    use_gate: u32::from(g.output_gate),
                },
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "encodes batched indirect multi-slot SWA/Global BF16/NVFP4 KV append and GQA attention"
    )]
    fn encode_layer_kv_attn_batched(
        &self,
        cmd: &mut MetalCmdEncoder,
        layer: usize,
        slots: &[usize],
        positions: &[usize],
        global_bases: &[usize],
        global_limits: &[usize],
        g: AttnGeom,
    ) {
        let batch = slots.len();
        let kv_w = g.n_kv * g.head_dim;
        let first_slot = first_of_slot_run(slots);
        let weightless_eps = match g.qk_norm {
            QkNormSpec::Weightless { eps, .. } => Some(eps),
            _ => None,
        };

        match (&self.kv_caches[layer], weightless_eps) {
            (LayerKvCache::SwaBf16 { k: kv_k, v: kv_v }, Some(eps))
                if let Some(first_slot) = first_slot
                    && let (Some(qk_pipe), Some(attn_pipe)) = (
                        self.pipes.qk_norm_rope_kv_bf16_batched.as_ref(),
                        self.pipes.gqa_attn_bf16_batched.as_ref(),
                    ) =>
            {
                let slot_kv_stride = (self.swa_ring_cap * kv_w) as u32;
                let kv_offset = (first_slot * self.swa_ring_cap * kv_w * 2) as u64;
                metal_dispatch(
                    cmd,
                    qk_pipe,
                    [(g.n_q + g.n_kv) as u32, batch as u32, 1],
                    [64, 1, 1],
                    &[
                        (&self.q_buf, 0),
                        (&self.k_buf, 0),
                        (&self.v_buf, 0),
                        (kv_k, kv_offset),
                        (kv_v, kv_offset),
                        (&self.batch_pos_ids, 0),
                    ],
                    &QkNormRopeKvBf16BatchedParams {
                        batch: batch as u32,
                        n_q: g.n_q as u32,
                        n_kv: g.n_kv as u32,
                        head_dim: g.head_dim as u32,
                        eps,
                        rope_theta: g.rope_theta,
                        use_rope: g.use_rope,
                        kv_cap: self.swa_ring_cap as u32,
                        is_ring: 1,
                        slot_kv_stride,
                    },
                );
                let max_swa = positions
                    .iter()
                    .map(|&p| {
                        if g.window > 0 {
                            (p + 1).min(g.window)
                        } else {
                            p + 1
                        }
                    })
                    .max()
                    .unwrap_or(1);
                let n_splits = if self.pipes.gqa_attn_bf16_batched_splitk.is_some() {
                    choose_attn_splits_metal(max_swa, batch)
                } else {
                    1
                };
                if n_splits > 1
                    && let Some(splitk_pipe) = self.pipes.gqa_attn_bf16_batched_splitk.as_ref()
                {
                    metal_dispatch(
                        cmd,
                        splitk_pipe,
                        [g.n_kv as u32, batch as u32, n_splits],
                        [128, 1, 1],
                        &[
                            (&self.q_buf, 0),
                            (kv_k, kv_offset),
                            (kv_v, kv_offset),
                            (&self.part_o, 0),
                            (&self.part_ml, 0),
                            (&self.batch_pos_ids, 0),
                        ],
                        &GqaAttnBf16BatchedSplitkParams {
                            batch: batch as u32,
                            n_q: g.n_q as u32,
                            n_kv: g.n_kv as u32,
                            head_dim: g.head_dim as u32,
                            scale: g.scale,
                            window: g.window as u32,
                            kv_cap: self.swa_ring_cap as u32,
                            is_ring: 1,
                            n_splits,
                            slot_kv_stride,
                        },
                    );
                    self.dispatch_splitk_reduce(cmd, 0, batch, g, n_splits);
                } else {
                    metal_dispatch(
                        cmd,
                        attn_pipe,
                        [g.n_kv as u32, batch as u32, 1],
                        [256, 1, 1],
                        &[
                            (&self.q_buf, 0),
                            (kv_k, kv_offset),
                            (kv_v, kv_offset),
                            (&self.gate_buf, 0),
                            (&self.attn_out, 0),
                            (&self.batch_pos_ids, 0),
                        ],
                        &GqaAttnBf16BatchedParams {
                            batch: batch as u32,
                            n_q: g.n_q as u32,
                            n_kv: g.n_kv as u32,
                            head_dim: g.head_dim as u32,
                            scale: g.scale,
                            window: g.window as u32,
                            kv_cap: self.swa_ring_cap as u32,
                            is_ring: 1,
                            use_gate: u32::from(g.output_gate),
                            slot_kv_stride,
                        },
                    );
                }
            }
            (
                LayerKvCache::GlobalNvfp4 {
                    k_u8,
                    k_sc,
                    v_u8,
                    v_sc,
                },
                Some(eps),
            ) if let (Some(qk_pipe), Some(attn_pipe)) = (
                self.pipes.qk_norm_kv_nvfp4_batched.as_ref(),
                self.pipes.gqa_attn_nvfp4_splitk_batched.as_ref(),
            ) =>
            {
                metal_dispatch(
                    cmd,
                    qk_pipe,
                    [(g.n_q + g.n_kv) as u32, batch as u32, 1],
                    [128, 1, 1],
                    &[
                        (&self.q_buf, 0),
                        (&self.k_buf, 0),
                        (&self.v_buf, 0),
                        (k_u8, 0),
                        (k_sc, 0),
                        (v_u8, 0),
                        (v_sc, 0),
                        (&self.batch_pos_ids, 0),
                        (&self.batch_slot_offsets, 0),
                    ],
                    &QkNormKvNvfp4BatchedParams {
                        batch: batch as u32,
                        n_q: g.n_q as u32,
                        n_kv: g.n_kv as u32,
                        head_dim: g.head_dim as u32,
                        eps,
                    },
                );
                let max_seq = positions.iter().map(|&p| p + 1).max().unwrap_or(1);
                let n_splits = choose_attn_splits_metal(max_seq, batch);
                metal_dispatch(
                    cmd,
                    attn_pipe,
                    [g.n_kv as u32, batch as u32, n_splits],
                    [128, 1, 1],
                    &[
                        (&self.q_buf, 0),
                        (k_u8, 0),
                        (k_sc, 0),
                        (v_u8, 0),
                        (v_sc, 0),
                        (&self.part_o, 0),
                        (&self.part_ml, 0),
                        (&self.batch_pos_ids, 0),
                        (&self.batch_slot_offsets, 0),
                    ],
                    &GqaAttnNvfp4SplitkBatchedParams {
                        batch: batch as u32,
                        n_q: g.n_q as u32,
                        n_kv: g.n_kv as u32,
                        head_dim: g.head_dim as u32,
                        scale: g.scale,
                        n_splits,
                    },
                );
                self.dispatch_splitk_reduce(cmd, 0, batch, g, n_splits);
            }
            _ => {
                for (bi, (((&slot, &pos0), &g_base), &g_limit)) in slots
                    .iter()
                    .zip(positions.iter())
                    .zip(global_bases.iter())
                    .zip(global_limits.iter())
                    .enumerate()
                {
                    self.encode_layer_kv_attn_single(
                        cmd, layer, slot, pos0, g_base, g_limit, 1, bi, g,
                    );
                }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "executes one full forward chunk across all layers for any dense DecoderArchSpec on Metal"
    )]
    fn forward_chunk_impl(
        &mut self,
        input: StageInput<'_>,
        n_toks: usize,
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        ensure!(
            n_toks <= self.max_chunk,
            "chunk length {n_toks} exceeds max_chunk {}",
            self.max_chunk
        );
        let h = self.spec.hidden;
        let vocab = self.spec.vocab;
        let capture_taps = self.dflash.is_some();

        if let DecoderKvAddressing::BatchedSlots {
            positions,
            global_bases,
            ..
        } = kv_mode
        {
            let mut pos_ids = [0u32; MAX_GENERIC_METAL_BATCH];
            let mut slot_offs = [0u32; MAX_GENERIC_METAL_BATCH];
            for i in 0..positions.len() {
                pos_ids[i] = positions[i] as u32;
                slot_offs[i] = global_bases[i] as u32;
            }
            write_u32s(&mut self.batch_pos_ids, &pos_ids[..positions.len()]);
            write_u32s(
                &mut self.batch_slot_offsets,
                &slot_offs[..global_bases.len()],
            );
        }

        if self.dflash.is_some() {
            let mut df = self.dflash.take().expect("dflash present");
            let flush_res = self
                .dflash_ctx()
                .and_then(|ctx| df.flush_pending_context(&ctx, &self.normed));
            self.dflash = Some(df);
            flush_res?;
        }

        let mut active_cmd: Option<MetalCmdEncoder> = None;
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
                    .context("StageInput::Tokens sent to a Metal stage without embed_tokens")?;
                match embed {
                    MetalEmbedTable::GpuNvfp4(emb) => {
                        write_u32s(&mut self.tok_buf, tokens);
                        let pipe = self
                            .pipes
                            .embed_nvfp4
                            .as_ref()
                            .context("laminar_embed_nvfp4_bf16 compiled for GPU NVFP4 embed")?;
                        let (apply_norm, eps) = self
                            .spec
                            .embed
                            .norm
                            .map_or((0u32, self.spec.final_norm.eps), |n| (1u32, n.eps));
                        let cmd = active_cmd.insert(self.dev.begin_cmd()?);
                        metal_dispatch(
                            cmd,
                            pipe,
                            [n_toks as u32, 1, 1],
                            [256, 1, 1],
                            &[
                                (&self.tok_buf, 0),
                                (&emb.w_u8, 0),
                                (&emb.sc_u8, 0),
                                (&self.residual, 0),
                            ],
                            &EmbedParams {
                                gs2: emb.gs2,
                                eps,
                                hidden: h as u32,
                                n_toks: n_toks as u32,
                                apply_norm,
                            },
                        );
                    }
                    MetalEmbedTable::Host(host_embed) => {
                        host_embed.gather_rows_to_bf16_bytes(
                            tokens,
                            self.spec.embed.norm,
                            self.spec.embed.scale,
                            &mut self.residual.as_bytes_mut()[..n_toks * h * 2],
                        )?;
                    }
                }
            }
            StageInput::HiddenBf16(hidden) => {
                let emb_bytes = n_toks * h * 2;
                ensure!(
                    hidden.len() == emb_bytes,
                    "StageInput::HiddenBf16 byte len {} != expected {emb_bytes}",
                    hidden.len()
                );
                self.residual.as_bytes_mut()[..emb_bytes].copy_from_slice(hidden);
            }
        }

        let num_streams = self.spec.residual_streams;
        let max_forget = self.spec.wide_residual_max_forget();
        if num_streams > 1 {
            if let Some(c) = active_cmd.take() {
                c.commit_and_wait()?;
            }
            let emb_bytes = n_toks * h * 2;
            let st_bytes = n_toks * num_streams * h * 4;
            embed_wide_init_cpu(
                &self.residual.as_bytes()[..emb_bytes],
                &mut self.wide_streams.as_bytes_mut()[..st_bytes],
                n_toks,
                h,
                num_streams,
            );
        }

        // Reset Mamba-2 / GDP recurrent states for any slot starting fresh at pos0 == 0.
        let mut slot_slices_buf =
            [(0usize, 0usize, 0usize, 0usize, 0usize); MAX_DECODER_LOGIT_ROWS];
        let (n_slices, rows_per_slice) = match kv_mode {
            DecoderKvAddressing::SingleSlot {
                slot,
                pos0,
                global_base,
                global_limit,
            } => {
                slot_slices_buf[0] = (slot, pos0, global_base, global_limit, 0);
                (1, n_toks)
            }
            DecoderKvAddressing::BatchedSlots {
                slots,
                positions,
                global_bases,
                global_limits,
            } => {
                for (i, &s) in slots.iter().enumerate() {
                    slot_slices_buf[i] = (s, positions[i], global_bases[i], global_limits[i], i);
                }
                (slots.len(), 1)
            }
        };
        for &(slot, pos0, _, _, _) in &slot_slices_buf[..n_slices] {
            if pos0 == 0 {
                for cache in &mut self.kv_caches {
                    if let LayerKvCache::Mamba2State {
                        conv,
                        ssm,
                        conv_slot_bytes,
                        ssm_slot_bytes,
                    }
                    | LayerKvCache::GdpState {
                        conv,
                        ssm,
                        conv_slot_bytes,
                        ssm_slot_bytes,
                    } = cache
                    {
                        let cs = slot * *conv_slot_bytes;
                        let ss = slot * *ssm_slot_bytes;
                        conv.as_bytes_mut()[cs..cs + *conv_slot_bytes].fill(0);
                        ssm.as_bytes_mut()[ss..ss + *ssm_slot_bytes].fill(0);
                    }
                }
            }
        }

        let mut pre_normed_ready = false;
        let tap_copy_bytes = (n_toks * h * 2) as u64;
        let n_elems_h = (n_toks * h) as u32;

        for local_l in 0..self.layers.len() {
            let global_l = self.stage.start_layer + local_l;
            let lspec = &self.spec.layers[global_l];
            let lw = &self.layers[local_l];

            // Capture DFlash-2 target tap before layer `global_l`.
            if capture_taps && let Some(df) = self.dflash.as_ref() {
                let cmd = match active_cmd.as_mut() {
                    Some(c) => c,
                    None => active_cmd.insert(self.dev.begin_cmd()?),
                };
                df.capture_tap(cmd, global_l, &self.residual, tap_copy_bytes);
            }

            // 2a-pre. Wide-residual block-start read (mixer input + optional shortcut MoE input).
            let has_wide = lw.attn_wide.is_some();
            if let Some(attn_wide) = lw.attn_wide {
                let ml5 = self
                    .ml5
                    .as_ref()
                    .context("wide-residual layer requires Mistral5MetalOps")?;
                let pre_mixer_eps = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm).eps;
                let input_norm = lw
                    .input_norm
                    .as_ref()
                    .context("wide-residual layer missing input_norm")?;
                let cmd = match active_cmd.as_mut() {
                    Some(c) => c,
                    None => active_cmd.insert(self.dev.begin_cmd()?),
                };
                let shortcut = match &lw.ffn {
                    Some(GenericFfnWeights::Moe(mw)) => {
                        mw.shortcut_read.zip(mw.shortcut_norm_w.as_ref())
                    }
                    _ => None,
                };
                if let Some((sr, sn)) = shortcut {
                    ml5.encode_wide_residual(
                        cmd,
                        &self.wide_streams,
                        0,
                        &self.sub_out,
                        &self.moe_shared_out,
                        input_norm,
                        &self.normed,
                        sn,
                        &self.wide_normed2,
                        n_toks as u32,
                        h as u32,
                        num_streams as u32,
                        4 | 8,
                        pre_mixer_eps,
                        max_forget,
                        [0.0; 4],
                        [0.0; 4],
                        attn_wide.read,
                        sr,
                    );
                } else {
                    ml5.encode_wide_residual(
                        cmd,
                        &self.wide_streams,
                        0,
                        &self.sub_out,
                        &self.sub_out,
                        input_norm,
                        &self.normed,
                        input_norm,
                        &self.wide_normed2,
                        n_toks as u32,
                        h as u32,
                        num_streams as u32,
                        4,
                        pre_mixer_eps,
                        max_forget,
                        [0.0; 4],
                        [0.0; 4],
                        attn_wide.read,
                        [0.0; 4],
                    );
                }
                pre_normed_ready = true;
            }

            // 2a. Sequence mixer (`None`, `GqaAttn`, `Mamba2`, `Gdp`, or `SparseAttn(Dsa)`).
            match (&lspec.mixer, &lw.mixer) {
                (MixerSpec::None, GenericMixerWeights::None) => {}
                (MixerSpec::GqaAttn { pos_enc, .. }, GenericMixerWeights::GqaAttn(aw)) => {
                    let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
                    let input_norm = lw
                        .input_norm
                        .as_ref()
                        .context("GqaAttn layer missing input_norm")?;
                    let g = AttnGeom::from_mixer(&lspec.mixer);
                    let (q_w, kv_w) = (g.n_q * g.head_dim, g.n_kv * g.head_dim);

                    {
                        let cmd = match active_cmd.as_mut() {
                            Some(c) => c,
                            None => active_cmd.insert(self.dev.begin_cmd()?),
                        };
                        if !pre_normed_ready {
                            dispatch_rmsnorm(
                                cmd,
                                &self.pipes.rmsnorm_bf16,
                                &self.residual,
                                0,
                                input_norm,
                                &self.normed,
                                pre_mixer.eps,
                                h,
                                n_toks,
                                norm_plus_one_flag(pre_mixer.kind),
                            );
                        }
                        if let (
                            Some(nvfp4),
                            LinearWeight::Nvfp4(qp),
                            LinearWeight::Nvfp4(kp),
                            LinearWeight::Nvfp4(vp),
                            Some(LinearWeight::Nvfp4(gp)),
                        ) = (
                            self.pipes.nvfp4.as_ref(),
                            &aw.q_proj,
                            &aw.k_proj,
                            &aw.v_proj,
                            aw.attn_gate_proj.as_ref(),
                        ) {
                            dispatch_nvfp4_qkvg(
                                cmd,
                                nvfp4,
                                self.pipes.is_metal4,
                                &self.normed,
                                qp,
                                kp,
                                vp,
                                gp,
                                &self.q_buf,
                                &self.k_buf,
                                &self.v_buf,
                                &self.gate_buf,
                                n_toks,
                            );
                        } else {
                            Self::dispatch_linear(
                                cmd,
                                &self.pipes,
                                &self.normed,
                                &aw.q_proj,
                                &self.q_buf,
                                n_toks,
                            )?;
                            Self::dispatch_linear(
                                cmd,
                                &self.pipes,
                                &self.normed,
                                &aw.k_proj,
                                &self.k_buf,
                                n_toks,
                            )?;
                            Self::dispatch_linear(
                                cmd,
                                &self.pipes,
                                &self.normed,
                                &aw.v_proj,
                                &self.v_buf,
                                n_toks,
                            )?;
                            if let Some(ref gp) = aw.attn_gate_proj {
                                Self::dispatch_linear(
                                    cmd,
                                    &self.pipes,
                                    &self.normed,
                                    gp,
                                    &self.gate_buf,
                                    n_toks,
                                )?;
                            }
                        }
                        Self::dispatch_lora_module(
                            cmd,
                            &self.pipes,
                            self.lora.as_ref(),
                            self.lora_token_mask.as_deref(),
                            global_l,
                            &LoraTargetModule::QProj,
                            &self.normed,
                            &self.q_buf,
                            n_toks,
                        )?;
                        Self::dispatch_lora_module(
                            cmd,
                            &self.pipes,
                            self.lora.as_ref(),
                            self.lora_token_mask.as_deref(),
                            global_l,
                            &LoraTargetModule::KProj,
                            &self.normed,
                            &self.k_buf,
                            n_toks,
                        )?;
                        Self::dispatch_lora_module(
                            cmd,
                            &self.pipes,
                            self.lora.as_ref(),
                            self.lora_token_mask.as_deref(),
                            global_l,
                            &LoraTargetModule::VProj,
                            &self.normed,
                            &self.v_buf,
                            n_toks,
                        )?;
                    }

                    // Attention + KV append.
                    let use_gpu_attn = g.head_dim == 128 && (g.n_q / g.n_kv) <= 16;
                    let full_rope = matches!(
                        *pos_enc,
                        PosEncSpec::Rope {
                            partial_rotary_factor,
                            ..
                        } if (partial_rotary_factor - 1.0).abs() < 1e-6
                    );
                    let use_gpu_qk = g.head_dim == 128
                        && match g.qk_norm {
                            QkNormSpec::Weightless { .. } => {
                                matches!(pos_enc, PosEncSpec::None) || full_rope
                            }
                            QkNormSpec::RmsNorm { .. } => {
                                self.pipes.dflash_qk_norm_rope_kv.is_some()
                                    && (matches!(pos_enc, PosEncSpec::None) || full_rope)
                            }
                            QkNormSpec::None => {
                                matches!(pos_enc, PosEncSpec::None) && g.window == 0
                            }
                            QkNormSpec::L2Clip { .. } => false,
                        };

                    if use_gpu_qk && use_gpu_attn {
                        let cmd = match active_cmd.as_mut() {
                            Some(c) => c,
                            None => active_cmd.insert(self.dev.begin_cmd()?),
                        };
                        match kv_mode {
                            DecoderKvAddressing::SingleSlot {
                                slot,
                                pos0,
                                global_base,
                                global_limit,
                            } => {
                                self.encode_layer_kv_attn_single(
                                    cmd,
                                    local_l,
                                    slot,
                                    pos0,
                                    global_base,
                                    global_limit,
                                    n_toks,
                                    0,
                                    g,
                                );
                            }
                            DecoderKvAddressing::BatchedSlots {
                                slots,
                                positions,
                                global_bases,
                                global_limits,
                            } => {
                                self.encode_layer_kv_attn_batched(
                                    cmd,
                                    local_l,
                                    slots,
                                    positions,
                                    global_bases,
                                    global_limits,
                                    g,
                                );
                            }
                        }
                    } else {
                        if let Some(c) = active_cmd.take() {
                            c.commit_and_wait()?;
                        }
                        for &(slot, pos0, global_base, global_limit, row_idx) in
                            &slot_slices_buf[..n_slices]
                        {
                            let (q_off, kv_off) = (row_idx * q_w * 2, row_idx * kv_w * 2);
                            let (kv_base, kv_cap, is_ring) = {
                                let (k, v, base, cap, ring) = match &mut self.kv_caches[local_l] {
                                    LayerKvCache::SwaBf16 { k, v } => (
                                        k,
                                        v,
                                        slot * self.swa_ring_cap * kv_w * 2,
                                        self.swa_ring_cap,
                                        true,
                                    ),
                                    LayerKvCache::GlobalBf16 { k, v } => (
                                        k,
                                        v,
                                        global_base * kv_w * 2,
                                        global_limit.max(pos0 + rows_per_slice),
                                        false,
                                    ),
                                    _ => {
                                        unreachable!("BF16 KV expected in host fallback")
                                    }
                                };
                                let span = cap * kv_w * 2;
                                apply_rope_and_kv_append_host(
                                    &mut self.q_buf.as_bytes_mut()
                                        [q_off..q_off + rows_per_slice * q_w * 2],
                                    &mut self.k_buf.as_bytes_mut()
                                        [kv_off..kv_off + rows_per_slice * kv_w * 2],
                                    &self.v_buf.as_bytes()
                                        [kv_off..kv_off + rows_per_slice * kv_w * 2],
                                    &mut k.as_bytes_mut()[base..base + span],
                                    &mut v.as_bytes_mut()[base..base + span],
                                    pos0,
                                    rows_per_slice,
                                    g.n_q,
                                    g.n_kv,
                                    g.head_dim,
                                    g.qk_norm,
                                    aw.q_norm.as_ref().map(MetalBuffer::as_bytes),
                                    aw.k_norm.as_ref().map(MetalBuffer::as_bytes),
                                    pos_enc,
                                    cap,
                                    ring,
                                );
                                (base, cap, ring)
                            };
                            let (LayerKvCache::SwaBf16 { k: kv_k, v: kv_v }
                            | LayerKvCache::GlobalBf16 { k: kv_k, v: kv_v }) =
                                &self.kv_caches[local_l]
                            else {
                                unreachable!()
                            };
                            if use_gpu_attn {
                                let cmd = match active_cmd.as_mut() {
                                    Some(c) => c,
                                    None => active_cmd.insert(self.dev.begin_cmd()?),
                                };
                                let eff_kv = if g.window > 0 {
                                    (pos0 + rows_per_slice).min(g.window)
                                } else {
                                    pos0 + rows_per_slice
                                };
                                self.encode_bf16_gqa_single(
                                    cmd,
                                    q_off as u64,
                                    kv_k,
                                    kv_v,
                                    kv_base as u64,
                                    pos0,
                                    rows_per_slice,
                                    g,
                                    g.window,
                                    kv_cap,
                                    is_ring,
                                    eff_kv,
                                );
                            } else {
                                let span = kv_cap * kv_w * 2;
                                let gate = g.output_gate.then(|| {
                                    &self.gate_buf.as_bytes()
                                        [q_off..q_off + rows_per_slice * q_w * 2]
                                });
                                run_gqa_attn_host(
                                    &self.q_buf.as_bytes()[q_off..q_off + rows_per_slice * q_w * 2],
                                    &kv_k.as_bytes()[kv_base..kv_base + span],
                                    &kv_v.as_bytes()[kv_base..kv_base + span],
                                    gate,
                                    &mut self.attn_out.as_bytes_mut()
                                        [q_off..q_off + rows_per_slice * q_w * 2],
                                    pos0,
                                    rows_per_slice,
                                    g.n_q,
                                    g.n_kv,
                                    g.head_dim,
                                    g.scale,
                                    g.window,
                                    kv_cap,
                                    is_ring,
                                );
                            }
                        }
                    }

                    // O projection + post-mixer norm / residual add (+ fused pre-FFN norm if eligible).
                    let cmd = match active_cmd.as_mut() {
                        Some(c) => c,
                        None => active_cmd.insert(self.dev.begin_cmd()?),
                    };
                    let has_o_lora = self
                        .lora
                        .as_ref()
                        .is_some_and(|la| la.has_module(global_l, &LoraTargetModule::OProj));
                    let fuse_o_add = lspec.post_mixer_norm.is_none()
                        && matches!(aw.o_proj, LinearWeight::Nvfp4(_))
                        && !has_o_lora;
                    if fuse_o_add {
                        let _ = Self::dispatch_linear_ex(
                            cmd,
                            &self.pipes,
                            &self.attn_out,
                            &aw.o_proj,
                            &self.residual,
                            n_toks,
                            true,
                        )?;
                        pre_normed_ready = false;
                    } else {
                        Self::dispatch_linear(
                            cmd,
                            &self.pipes,
                            &self.attn_out,
                            &aw.o_proj,
                            &self.sub_out,
                            n_toks,
                        )?;
                        Self::dispatch_lora_module(
                            cmd,
                            &self.pipes,
                            self.lora.as_ref(),
                            self.lora_token_mask.as_deref(),
                            global_l,
                            &LoraTargetModule::OProj,
                            &self.attn_out,
                            &self.sub_out,
                            n_toks,
                        )?;
                        let pre_ffn_spec = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
                        if let (Some(_), Some(post_attn), Some(post_attn_w), Some(pre_ffn_w_buf)) = (
                            lspec.ffn.as_ref(),
                            lspec.post_mixer_norm,
                            lw.post_attn_norm.as_ref(),
                            lw.pre_ffn_norm.as_ref(),
                        ) && is_plus_one_norm(post_attn.kind)
                            && is_plus_one_norm(pre_ffn_spec.kind)
                        {
                            metal_dispatch(
                                cmd,
                                &self.pipes.post_norm_add_rmsnorm,
                                [n_toks as u32, 1, 1],
                                [256, 1, 1],
                                &[
                                    (&self.residual, 0),
                                    (&self.sub_out, 0),
                                    (post_attn_w, 0),
                                    (pre_ffn_w_buf, 0),
                                    (&self.normed, 0),
                                ],
                                &PostNormAddRmsNormParams {
                                    post_eps: post_attn.eps,
                                    next_eps: pre_ffn_spec.eps,
                                    dim: h as u32,
                                    rows: n_toks as u32,
                                    do_next: 1,
                                },
                            );
                            pre_normed_ready = true;
                        } else {
                            if let (Some(post_attn), Some(post_attn_w)) =
                                (lspec.post_mixer_norm, lw.post_attn_norm.as_ref())
                            {
                                dispatch_rmsnorm(
                                    cmd,
                                    &self.pipes.rmsnorm_bf16,
                                    &self.sub_out,
                                    0,
                                    post_attn_w,
                                    &self.normed,
                                    post_attn.eps,
                                    h,
                                    n_toks,
                                    norm_plus_one_flag(post_attn.kind),
                                );
                                dispatch_add_inplace(
                                    cmd,
                                    &self.pipes.add_inplace_bf16,
                                    &self.residual,
                                    &self.normed,
                                    n_elems_h,
                                );
                            } else {
                                dispatch_add_inplace(
                                    cmd,
                                    &self.pipes.add_inplace_bf16,
                                    &self.residual,
                                    &self.sub_out,
                                    n_elems_h,
                                );
                            }
                            pre_normed_ready = false;
                        }
                    }
                }
                (
                    MixerSpec::Mamba2 {
                        num_heads,
                        head_dim,
                        ssm_state_size,
                        n_groups,
                        conv_kernel,
                        norm_group_size,
                        time_step_limit,
                        ..
                    },
                    GenericMixerWeights::Mamba2(mw),
                ) => {
                    let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
                    let input_norm = lw
                        .input_norm
                        .as_ref()
                        .context("Mamba2 layer missing input_norm")?;
                    let d_inner = num_heads * head_dim;
                    let conv_dim = d_inner + 2 * n_groups * ssm_state_size;
                    let proj_dim = d_inner + conv_dim + num_heads;
                    let norm_groups = d_inner / norm_group_size;

                    let conv_pipe = self
                        .pipes
                        .mamba2_conv1d_silu
                        .as_ref()
                        .context("laminar_mamba2_conv1d_silu pipeline compiled")?;
                    let ssd_pipe = self
                        .pipes
                        .mamba2_ssd_scan
                        .as_ref()
                        .context("laminar_mamba2_ssd_scan pipeline compiled")?;
                    let norm_pipe = self
                        .pipes
                        .mamba_rmsnorm_gated
                        .as_ref()
                        .context("laminar_mamba_rmsnorm_gated_bf16 pipeline compiled")?;

                    let LayerKvCache::Mamba2State {
                        conv: conv_all,
                        ssm: ssm_all,
                        conv_slot_bytes,
                        ssm_slot_bytes,
                    } = &self.kv_caches[local_l]
                    else {
                        unreachable!("Mamba2 layer missing Mamba2State");
                    };

                    let cmd = match active_cmd.as_mut() {
                        Some(c) => c,
                        None => active_cmd.insert(self.dev.begin_cmd()?),
                    };
                    if !pre_normed_ready {
                        dispatch_rmsnorm(
                            cmd,
                            &self.pipes.rmsnorm_bf16,
                            &self.residual,
                            0,
                            input_norm,
                            &self.normed,
                            pre_mixer.eps,
                            h,
                            n_toks,
                            norm_plus_one_flag(pre_mixer.kind),
                        );
                    }
                    Self::dispatch_linear(
                        cmd,
                        &self.pipes,
                        &self.normed,
                        &mw.in_proj,
                        &self.mamba_proj_buf,
                        n_toks,
                    )?;

                    for &(slot, _, _, _, row_idx) in &slot_slices_buf[..n_slices] {
                        let proj_off = (row_idx * proj_dim * 2) as u64;
                        let conv_off = (row_idx * conv_dim * 2) as u64;
                        let din_off = (row_idx * d_inner * 2) as u64;
                        let conv_st_off = (slot * *conv_slot_bytes) as u64;
                        let ssm_st_off = (slot * *ssm_slot_bytes) as u64;

                        metal_dispatch(
                            cmd,
                            conv_pipe,
                            [(conv_dim as u32).div_ceil(256), 1, 1],
                            [256, 1, 1],
                            &[
                                (&self.mamba_proj_buf, proj_off),
                                (&mw.conv1d_w, 0),
                                (&mw.conv1d_b, 0),
                                (conv_all, conv_st_off),
                                (&self.mamba_conv_out, conv_off),
                            ],
                            &Mamba2Conv1dParams {
                                n_toks: rows_per_slice as u32,
                                channels: conv_dim as u32,
                                kernel_size: *conv_kernel as u32,
                                in_stride: proj_dim as u32,
                                in_offset: d_inner as u32,
                                has_bias: u32::from(mw.has_conv_bias),
                            },
                        );
                        metal_dispatch(
                            cmd,
                            ssd_pipe,
                            [(*head_dim as u32).div_ceil(4), *num_heads as u32, 1],
                            [128, 1, 1],
                            &[
                                (&self.mamba_conv_out, conv_off),
                                (&self.mamba_proj_buf, proj_off),
                                (&mw.dt_bias, 0),
                                (&mw.a_neg, 0),
                                (&mw.d_skip, 0),
                                (ssm_all, ssm_st_off),
                                (&self.mamba_ssm_out, din_off),
                            ],
                            &Mamba2SsdScanParams {
                                n_toks: rows_per_slice as u32,
                                n_heads: *num_heads as u32,
                                head_dim: *head_dim as u32,
                                d_state: *ssm_state_size as u32,
                                n_groups: *n_groups as u32,
                                dt_stride: proj_dim as u32,
                                dt_offset: (d_inner + conv_dim) as u32,
                                dt_min: time_step_limit.0,
                                dt_max: time_step_limit.1,
                            },
                        );
                        metal_dispatch(
                            cmd,
                            norm_pipe,
                            [norm_groups as u32, rows_per_slice as u32, 1],
                            [256, 1, 1],
                            &[
                                (&self.mamba_ssm_out, din_off),
                                (&self.mamba_proj_buf, proj_off),
                                (&mw.norm_w, 0),
                                (&self.mamba_norm_out, din_off),
                            ],
                            &MambaRmsnormGatedParams {
                                n_toks: rows_per_slice as u32,
                                n_groups: norm_groups as u32,
                                group_size: *norm_group_size as u32,
                                gate_stride: proj_dim as u32,
                                gate_offset: 0,
                                eps: pre_mixer.eps,
                            },
                        );
                    }

                    let fuse_mamba_add = lspec.post_mixer_norm.is_none()
                        && matches!(mw.out_proj, LinearWeight::Nvfp4(_));
                    if fuse_mamba_add {
                        let _ = Self::dispatch_linear_ex(
                            cmd,
                            &self.pipes,
                            &self.mamba_norm_out,
                            &mw.out_proj,
                            &self.residual,
                            n_toks,
                            true,
                        )?;
                    } else {
                        Self::dispatch_linear(
                            cmd,
                            &self.pipes,
                            &self.mamba_norm_out,
                            &mw.out_proj,
                            &self.sub_out,
                            n_toks,
                        )?;
                        if let (Some(post_m), Some(post_m_w)) =
                            (lspec.post_mixer_norm, lw.post_attn_norm.as_ref())
                        {
                            dispatch_rmsnorm(
                                cmd,
                                &self.pipes.rmsnorm_bf16,
                                &self.sub_out,
                                0,
                                post_m_w,
                                &self.normed,
                                post_m.eps,
                                h,
                                n_toks,
                                norm_plus_one_flag(post_m.kind),
                            );
                            dispatch_add_inplace(
                                cmd,
                                &self.pipes.add_inplace_bf16,
                                &self.residual,
                                &self.normed,
                                n_elems_h,
                            );
                        } else {
                            dispatch_add_inplace(
                                cmd,
                                &self.pipes.add_inplace_bf16,
                                &self.residual,
                                &self.sub_out,
                                n_elems_h,
                            );
                        }
                    }
                    pre_normed_ready = false;
                }
                (
                    MixerSpec::Gdp {
                        n_qk_heads,
                        n_v_heads,
                        qk_head_dim,
                        v_head_dim,
                        num_householder,
                        ..
                    },
                    GenericMixerWeights::Gdp(gw),
                ) => {
                    let ml5 = self
                        .ml5
                        .as_ref()
                        .context("GDP layer requires Mistral5MetalOps")?;
                    let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
                    let cmd = match active_cmd.as_mut() {
                        Some(c) => c,
                        None => active_cmd.insert(self.dev.begin_cmd()?),
                    };
                    if !pre_normed_ready {
                        let input_norm = lw
                            .input_norm
                            .as_ref()
                            .context("GDP layer missing input_norm")?;
                        dispatch_rmsnorm(
                            cmd,
                            &self.pipes.rmsnorm_bf16,
                            &self.residual,
                            0,
                            input_norm,
                            &self.normed,
                            pre_mixer.eps,
                            h,
                            n_toks,
                            norm_plus_one_flag(pre_mixer.kind),
                        );
                    }
                    let q_dim = n_qk_heads * qk_head_dim;
                    let k_dim = n_qk_heads * num_householder * qk_head_dim;
                    let v_dim = n_v_heads * num_householder * v_head_dim;
                    let conv_dim = q_dim + k_dim + v_dim;
                    let out_dim = n_v_heads * v_head_dim;
                    let qkv_stride = conv_dim + out_dim;
                    let db_stride = n_v_heads * (1 + num_householder);

                    Self::dispatch_linear(
                        cmd,
                        &self.pipes,
                        &self.normed,
                        &gw.wqkv_gate,
                        &self.gdp_qkv_buf,
                        n_toks,
                    )?;
                    Self::dispatch_linear(
                        cmd,
                        &self.pipes,
                        &self.normed,
                        &gw.w_decay_beta,
                        &self.gdp_db_buf,
                        n_toks,
                    )?;
                    let LayerKvCache::GdpState {
                        conv,
                        ssm,
                        conv_slot_bytes,
                        ssm_slot_bytes,
                    } = &self.kv_caches[local_l]
                    else {
                        unreachable!("GDP layer missing GdpState");
                    };
                    for &(slot, _, _, _, row_idx) in &slot_slices_buf[..n_slices] {
                        ml5.encode_gdp_slice(
                            cmd,
                            &self.gdp_qkv_buf,
                            (row_idx * qkv_stride * 2) as u64,
                            &self.gdp_db_buf,
                            (row_idx * db_stride * 2) as u64,
                            &gw.conv_w,
                            &gw.a_log,
                            &gw.dt_bias,
                            &gw.o_norm_w,
                            conv,
                            (slot * *conv_slot_bytes) as u64,
                            ssm,
                            (slot * *ssm_slot_bytes) as u64,
                            &self.mixer_tmp,
                            (row_idx * out_dim * 2) as u64,
                            rows_per_slice as u32,
                            *n_v_heads as u32,
                            *qk_head_dim as u32,
                            *v_head_dim as u32,
                            *num_householder as u32,
                            conv_dim as u32,
                            qkv_stride as u32,
                            db_stride as u32,
                            pre_mixer.eps,
                        );
                    }
                    Self::dispatch_linear(
                        cmd,
                        &self.pipes,
                        &self.mixer_tmp,
                        &gw.o_proj,
                        &self.sub_out,
                        n_toks,
                    )?;
                    if !has_wide {
                        dispatch_add_inplace(
                            cmd,
                            &self.pipes.add_inplace_bf16,
                            &self.residual,
                            &self.sub_out,
                            n_elems_h,
                        );
                    }
                    pre_normed_ready = false;
                }
                (
                    MixerSpec::SparseAttn {
                        kind: SparseAttnKind::Dsa,
                        n_q,
                        n_kv,
                        head_dim,
                        top_k,
                        indexer_heads,
                        indexer_head_dim,
                        ..
                    },
                    GenericMixerWeights::SparseDsa(dw),
                ) => {
                    let ml5 = self
                        .ml5
                        .as_ref()
                        .context("DSA layer requires Mistral5MetalOps")?;
                    let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
                    let cmd = match active_cmd.as_mut() {
                        Some(c) => c,
                        None => active_cmd.insert(self.dev.begin_cmd()?),
                    };
                    if !pre_normed_ready {
                        let input_norm = lw
                            .input_norm
                            .as_ref()
                            .context("DSA layer missing input_norm")?;
                        dispatch_rmsnorm(
                            cmd,
                            &self.pipes.rmsnorm_bf16,
                            &self.residual,
                            0,
                            input_norm,
                            &self.normed,
                            pre_mixer.eps,
                            h,
                            n_toks,
                            norm_plus_one_flag(pre_mixer.kind),
                        );
                    }
                    let q_w = n_q * head_dim;
                    let kv_w = n_kv * head_dim;
                    let qkv_stride = q_w + 2 * kv_w;
                    let kw_stride = indexer_head_dim + indexer_heads;

                    Self::dispatch_linear(
                        cmd,
                        &self.pipes,
                        &self.normed,
                        &dw.wqkv,
                        &self.gdp_qkv_buf,
                        n_toks,
                    )?;
                    if let Some(ref idx_w) = dw.indexer {
                        Self::dispatch_linear(
                            cmd,
                            &self.pipes,
                            &self.normed,
                            &idx_w.wk_weights_proj,
                            &self.dsa_idx_kw,
                            n_toks,
                        )?;
                        ml5.encode_layernorm(
                            cmd,
                            &self.normed,
                            0,
                            &idx_w.q_input_norm_w,
                            &idx_w.q_input_norm_b,
                            &self.dsa_idx_q_norm,
                            0,
                            n_toks as u32,
                            h as u32,
                            1e-6,
                        );
                        Self::dispatch_linear(
                            cmd,
                            &self.pipes,
                            &self.dsa_idx_q_norm,
                            &idx_w.wq_b,
                            &self.dsa_idx_q,
                            n_toks,
                        )?;
                    }
                    let LayerKvCache::DsaBf16 { k, v, idx_k } = &self.kv_caches[local_l] else {
                        unreachable!("DSA layer missing DsaBf16 cache");
                    };
                    for &(_, pos0, global_base, _, row_idx) in &slot_slices_buf[..n_slices] {
                        let kv_base = (global_base * kv_w * 2) as u64;
                        let qkv_off = (row_idx * qkv_stride * 2) as u64;
                        ml5.encode_dsa_kv_append(
                            cmd,
                            &self.gdp_qkv_buf,
                            qkv_off,
                            k,
                            kv_base,
                            v,
                            kv_base,
                            rows_per_slice as u32,
                            pos0 as u32,
                            *head_dim as u32,
                            qkv_stride as u32,
                            q_w as u32,
                            (q_w + kv_w) as u32,
                        );
                        if let (Some(idx_w), Some(idx_k_buf)) =
                            (dw.indexer.as_ref(), idx_k.as_ref())
                        {
                            let ik_base = (global_base * indexer_head_dim * 2) as u64;
                            let kw_off = (row_idx * kw_stride * 2) as u64;
                            ml5.encode_dsa_idx_k_append(
                                cmd,
                                &self.dsa_idx_kw,
                                kw_off,
                                &idx_w.k_norm_w,
                                &idx_w.k_norm_b,
                                idx_k_buf,
                                ik_base,
                                rows_per_slice as u32,
                                pos0 as u32,
                                *indexer_head_dim as u32,
                                kw_stride as u32,
                                1e-6,
                            );
                            if pos0 + rows_per_slice > *top_k {
                                ml5.encode_dsa_indexer_topk(
                                    cmd,
                                    &self.dsa_idx_q,
                                    (row_idx * indexer_heads * indexer_head_dim * 2) as u64,
                                    &self.dsa_idx_kw,
                                    kw_off,
                                    idx_k_buf,
                                    ik_base,
                                    &self.dsa_idx_scores,
                                    &self.dsa_topk,
                                    (row_idx * top_k * 4) as u64,
                                    rows_per_slice as u32,
                                    pos0 as u32,
                                    *indexer_heads as u32,
                                    *indexer_head_dim as u32,
                                    *top_k as u32,
                                    self.capacity as u32,
                                );
                            }
                        }
                        let eff_topk = if dw.indexer.is_some() {
                            *top_k as u32
                        } else {
                            self.capacity as u32
                        };
                        ml5.encode_dsa_mqa_attention(
                            cmd,
                            &self.gdp_qkv_buf,
                            qkv_off,
                            k,
                            kv_base,
                            v,
                            kv_base,
                            &self.dsa_topk,
                            (row_idx * top_k * 4) as u64,
                            &self.mixer_tmp,
                            (row_idx * q_w * 2) as u64,
                            rows_per_slice as u32,
                            pos0 as u32,
                            *n_q as u32,
                            *head_dim as u32,
                            qkv_stride as u32,
                            eff_topk,
                        );
                    }
                    Self::dispatch_linear(
                        cmd,
                        &self.pipes,
                        &self.mixer_tmp,
                        &dw.o_proj,
                        &self.sub_out,
                        n_toks,
                    )?;
                    if !has_wide {
                        dispatch_add_inplace(
                            cmd,
                            &self.pipes.add_inplace_bf16,
                            &self.residual,
                            &self.sub_out,
                            n_elems_h,
                        );
                    }
                    pre_normed_ready = false;
                }
                _ => unreachable!("validated mixer weights match MixerSpec"),
            }

            // 2a-post. Wide-residual mixer write (+ pre-FFN read if block has an FFN).
            if let Some(attn_wide) = lw.attn_wide {
                let ml5 = self
                    .ml5
                    .as_ref()
                    .context("wide-residual layer requires Mistral5MetalOps")?;
                let cmd = match active_cmd.as_mut() {
                    Some(c) => c,
                    None => active_cmd.insert(self.dev.begin_cmd()?),
                };
                if let Some(ffn_wide) = lw.ffn_wide {
                    let pre_ffn_eps = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm).eps;
                    let pre_ffn_w = lw
                        .pre_ffn_norm
                        .as_ref()
                        .or(lw.post_attn_norm.as_ref())
                        .context("wide-residual FFN layer missing pre_ffn_norm")?;
                    ml5.encode_wide_residual(
                        cmd,
                        &self.wide_streams,
                        0,
                        &self.sub_out,
                        &self.moe_shared_out,
                        pre_ffn_w,
                        &self.normed,
                        pre_ffn_w,
                        &self.moe_shared_out,
                        n_toks as u32,
                        h as u32,
                        num_streams as u32,
                        1 | 4,
                        pre_ffn_eps,
                        max_forget,
                        attn_wide.write,
                        attn_wide.retention,
                        ffn_wide.read,
                        [0.0; 4],
                    );
                    pre_normed_ready = true;
                } else {
                    let dummy_w = lw
                        .input_norm
                        .as_ref()
                        .context("wide-residual mixer-only layer missing input_norm")?;
                    ml5.encode_wide_residual(
                        cmd,
                        &self.wide_streams,
                        0,
                        &self.sub_out,
                        &self.sub_out,
                        dummy_w,
                        &self.normed,
                        dummy_w,
                        &self.wide_normed2,
                        n_toks as u32,
                        h as u32,
                        num_streams as u32,
                        1,
                        self.spec.final_norm.eps,
                        max_forget,
                        attn_wide.write,
                        attn_wide.retention,
                        [0.0; 4],
                        [0.0; 4],
                    );
                    pre_normed_ready = false;
                }
            }

            // 2b. Optional FFN sublayer (`DenseSwiGlu`, `DenseRelu2`, or `Moe`).
            if let (Some(ffn_spec), Some(ffn_w)) = (&lspec.ffn, &lw.ffn) {
                let pre_ffn_spec = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
                let pre_ffn_w = lw
                    .pre_ffn_norm
                    .as_ref()
                    .or(lw.post_attn_norm.as_ref())
                    .context("FFN layer missing pre_ffn_norm / post_attn_norm")?;
                {
                    let cmd = match active_cmd.as_mut() {
                        Some(c) => c,
                        None => active_cmd.insert(self.dev.begin_cmd()?),
                    };
                    if !pre_normed_ready {
                        dispatch_rmsnorm(
                            cmd,
                            &self.pipes.rmsnorm_bf16,
                            &self.residual,
                            0,
                            pre_ffn_w,
                            &self.normed,
                            pre_ffn_spec.eps,
                            h,
                            n_toks,
                            norm_plus_one_flag(pre_ffn_spec.kind),
                        );
                    }
                }

                let mut ffn_added_inplace = false;
                let mut wide_has_shared = false;
                match (ffn_spec, ffn_w) {
                    (FfnSpec::DenseSwiGlu { intermediate_size }, GenericFfnWeights::Dense(dw)) => {
                        let cmd = match active_cmd.as_mut() {
                            Some(c) => c,
                            None => active_cmd.insert(self.dev.begin_cmd()?),
                        };
                        let has_gate_or_up_lora = self.lora.as_ref().is_some_and(|la| {
                            la.has_module(global_l, &LoraTargetModule::GateProj)
                                || la.has_module(global_l, &LoraTargetModule::UpProj)
                        });
                        let has_down_lora = self
                            .lora
                            .as_ref()
                            .is_some_and(|la| la.has_module(global_l, &LoraTargetModule::DownProj));
                        if !has_gate_or_up_lora
                            && let (Some(LinearWeight::Nvfp4(gp)), LinearWeight::Nvfp4(up)) =
                                (dw.gate.as_ref(), &dw.up)
                        {
                            let nvfp4 =
                                self.pipes.nvfp4.as_ref().context(
                                    "NVFP4 canonical pipelines compiled for NVFP4 weights",
                                )?;
                            dispatch_nvfp4_gate_up_swiglu(
                                cmd,
                                nvfp4,
                                self.pipes.is_metal4,
                                &self.normed,
                                gp,
                                up,
                                &self.mlp_act,
                                n_toks,
                            );
                        } else {
                            let mlp_gate = dw
                                .gate
                                .as_ref()
                                .context("DenseSwiGlu requires mlp_gate weight")?;
                            Self::dispatch_linear(
                                cmd,
                                &self.pipes,
                                &self.normed,
                                mlp_gate,
                                &self.mlp_gate_buf,
                                n_toks,
                            )?;
                            Self::dispatch_lora_module(
                                cmd,
                                &self.pipes,
                                self.lora.as_ref(),
                                self.lora_token_mask.as_deref(),
                                global_l,
                                &LoraTargetModule::GateProj,
                                &self.normed,
                                &self.mlp_gate_buf,
                                n_toks,
                            )?;
                            Self::dispatch_linear(
                                cmd,
                                &self.pipes,
                                &self.normed,
                                &dw.up,
                                &self.mlp_up_buf,
                                n_toks,
                            )?;
                            Self::dispatch_lora_module(
                                cmd,
                                &self.pipes,
                                self.lora.as_ref(),
                                self.lora_token_mask.as_deref(),
                                global_l,
                                &LoraTargetModule::UpProj,
                                &self.normed,
                                &self.mlp_up_buf,
                                n_toks,
                            )?;
                            let n_inter = (n_toks * *intermediate_size) as u32;
                            metal_dispatch(
                                cmd,
                                &self.pipes.swiglu_bf16,
                                [n_inter.div_ceil(256), 1, 1],
                                [256, 1, 1],
                                &[
                                    (&self.mlp_gate_buf, 0),
                                    (&self.mlp_up_buf, 0),
                                    (&self.mlp_act, 0),
                                ],
                                &ElemParams { n_elems: n_inter },
                            );
                        }
                        let fuse_down_add = lspec.post_ffn_norm.is_none()
                            && matches!(dw.down, LinearWeight::Nvfp4(_))
                            && !has_down_lora;
                        let down_dst = if fuse_down_add {
                            &self.residual
                        } else {
                            &self.sub_out
                        };
                        ffn_added_inplace = Self::dispatch_linear_ex(
                            cmd,
                            &self.pipes,
                            &self.mlp_act,
                            &dw.down,
                            down_dst,
                            n_toks,
                            fuse_down_add,
                        )?;
                        if !fuse_down_add {
                            Self::dispatch_lora_module(
                                cmd,
                                &self.pipes,
                                self.lora.as_ref(),
                                self.lora_token_mask.as_deref(),
                                global_l,
                                &LoraTargetModule::DownProj,
                                &self.mlp_act,
                                &self.sub_out,
                                n_toks,
                            )?;
                        }
                    }
                    (
                        FfnSpec::DenseRelu2 {
                            intermediate_size,
                            tanh_clamp,
                        },
                        GenericFfnWeights::Dense(dw),
                    ) => {
                        let cmd = match active_cmd.as_mut() {
                            Some(c) => c,
                            None => active_cmd.insert(self.dev.begin_cmd()?),
                        };
                        let has_down_lora = self
                            .lora
                            .as_ref()
                            .is_some_and(|la| la.has_module(global_l, &LoraTargetModule::DownProj));
                        Self::dispatch_linear(
                            cmd,
                            &self.pipes,
                            &self.normed,
                            &dw.up,
                            &self.mlp_up_buf,
                            n_toks,
                        )?;
                        Self::dispatch_lora_module(
                            cmd,
                            &self.pipes,
                            self.lora.as_ref(),
                            self.lora_token_mask.as_deref(),
                            global_l,
                            &LoraTargetModule::UpProj,
                            &self.normed,
                            &self.mlp_up_buf,
                            n_toks,
                        )?;
                        let n_inter = (n_toks * *intermediate_size) as u32;
                        let act_buf = if let Some(cs) = *tanh_clamp {
                            let ml5 = self
                                .ml5
                                .as_ref()
                                .context("clamped DenseRelu2 requires Mistral5MetalOps")?;
                            ml5.encode_clamped_relu2_inplace(cmd, &self.mlp_up_buf, n_inter, cs);
                            &self.mlp_up_buf
                        } else {
                            metal_dispatch(
                                cmd,
                                &self.pipes.relu2_bf16,
                                [n_inter.div_ceil(256), 1, 1],
                                [256, 1, 1],
                                &[(&self.mlp_up_buf, 0), (&self.mlp_act, 0)],
                                &ElemParams { n_elems: n_inter },
                            );
                            &self.mlp_act
                        };
                        let fuse_down_add = !has_wide
                            && lspec.post_ffn_norm.is_none()
                            && matches!(dw.down, LinearWeight::Nvfp4(_))
                            && !has_down_lora;
                        let down_dst = if fuse_down_add {
                            &self.residual
                        } else {
                            &self.sub_out
                        };
                        ffn_added_inplace = Self::dispatch_linear_ex(
                            cmd,
                            &self.pipes,
                            act_buf,
                            &dw.down,
                            down_dst,
                            n_toks,
                            fuse_down_add,
                        )?;
                        if !fuse_down_add {
                            Self::dispatch_lora_module(
                                cmd,
                                &self.pipes,
                                self.lora.as_ref(),
                                self.lora_token_mask.as_deref(),
                                global_l,
                                &LoraTargetModule::DownProj,
                                act_buf,
                                &self.sub_out,
                                n_toks,
                            )?;
                        }
                    }
                    (
                        FfnSpec::Moe {
                            num_experts,
                            top_k,
                            expert_intermediate_size,
                            shared_intermediate_size,
                            latent_dim,
                            activation,
                            router:
                                RouterKind::SigmoidBias {
                                    n_group,
                                    topk_group,
                                },
                            route_scale,
                            norm_topk_prob,
                            ..
                        },
                        GenericFfnWeights::Moe(mw),
                    ) => {
                        let (ne, tk, e_inter, sh_inter) = (
                            *num_experts,
                            *top_k,
                            *expert_intermediate_size,
                            *shared_intermediate_size,
                        );
                        let clamp_scale = match *activation {
                            MoeActivation::ClampedRelu2 { tanh_clamp } => Some(tanh_clamp),
                            MoeActivation::Relu2 => None,
                            other => {
                                bail!("MetalDecoderBackend MoE unsupported activation {other:?}")
                            }
                        };
                        let routed_in = if mw.shortcut_read.is_some() {
                            &self.wide_normed2
                        } else {
                            &self.normed
                        };
                        // 1. Router logits -> F32 `[n_toks, ne]`.
                        {
                            let cmd = match active_cmd.as_mut() {
                                Some(c) => c,
                                None => active_cmd.insert(self.dev.begin_cmd()?),
                            };
                            match &mw.router_w {
                                LinearWeight::Bf16 { w, .. } => {
                                    let rg = self.pipes.router_gemm_bf16_f32.as_ref().context(
                                        "laminar_moe_router_gemm_bf16_f32 pipeline compiled",
                                    )?;
                                    metal_dispatch(
                                        cmd,
                                        rg,
                                        [ne as u32, n_toks as u32, 1],
                                        [32, 1, 1],
                                        &[(routed_in, 0), (w, 0), (&self.moe_router_logits, 0)],
                                        &GemmBf16Params {
                                            m: n_toks as u32,
                                            n: ne as u32,
                                            k: h as u32,
                                        },
                                    );
                                }
                                LinearWeight::Nvfp4(nv) => {
                                    let nvfp4 = self
                                        .pipes
                                        .nvfp4
                                        .as_ref()
                                        .context("NVFP4 pipelines compiled for NVFP4 router")?;
                                    dispatch_nvfp4_lm_head(
                                        cmd,
                                        nvfp4,
                                        self.pipes.is_metal4,
                                        routed_in,
                                        nv,
                                        &self.moe_router_logits,
                                        n_toks,
                                        ne,
                                        h,
                                        1.0,
                                        0.0,
                                    );
                                }
                                other => bail!(
                                    "MetalDecoderBackend MoE router supports BF16/NVFP4, got {:?}",
                                    other.format()
                                ),
                            }
                        }

                        // 2. Top-K sigmoid+bias routing.
                        if *n_group <= 1 && *norm_topk_prob {
                            let cmd = match active_cmd.as_mut() {
                                Some(c) => c,
                                None => active_cmd.insert(self.dev.begin_cmd()?),
                            };
                            let rp = self
                                .pipes
                                .moe_router_sigmoid_bias
                                .as_ref()
                                .context("laminar_moe_router_sigmoid_bias_topk compiled")?;
                            metal_dispatch(
                                cmd,
                                rp,
                                [n_toks as u32, 1, 1],
                                [128, 1, 1],
                                &[
                                    (&self.moe_router_logits, 0),
                                    (&mw.router_bias, 0),
                                    (&self.moe_topk_ids, 0),
                                    (&self.moe_topk_weights, 0),
                                ],
                                &MoeRouterSigmoidBiasParams {
                                    num_tokens: n_toks as u32,
                                    num_experts: ne as u32,
                                    topk: tk as u32,
                                    bias_on_logits: 0,
                                    routed_scale: *route_scale,
                                },
                            );
                        } else {
                            if let Some(c) = active_cmd.take() {
                                c.commit_and_wait()?;
                            }
                            sigmoid_bias_grouped_topk_cpu(
                                &self.moe_router_logits.as_bytes()[..n_toks * ne * 4],
                                mw.router_bias.as_bytes(),
                                &mut self.moe_topk_ids.as_bytes_mut()[..n_toks * tk * 4],
                                &mut self.moe_topk_weights.as_bytes_mut()[..n_toks * tk * 4],
                                n_toks,
                                ne,
                                tk,
                                *n_group,
                                *topk_group,
                                *route_scale,
                                *norm_topk_prob,
                            );
                        }

                        // 2b. Optional latent down-projection `[n_toks, H] -> [n_toks, latent_dim]`.
                        let exp_in_dim = if let (Some(ld), Some(ldown)) =
                            (*latent_dim, mw.latent_down.as_ref())
                        {
                            let cmd = match active_cmd.as_mut() {
                                Some(c) => c,
                                None => active_cmd.insert(self.dev.begin_cmd()?),
                            };
                            Self::dispatch_linear(
                                cmd,
                                &self.pipes,
                                routed_in,
                                ldown,
                                &self.moe_latent_in,
                                n_toks,
                            )?;
                            ld
                        } else {
                            h
                        };
                        let exp_in_buf = if latent_dim.is_some() {
                            &self.moe_latent_in
                        } else {
                            routed_in
                        };
                        let exp_out_buf = if latent_dim.is_some() {
                            &self.moe_latent_out
                        } else {
                            &self.sub_out
                        };

                        // 3. Routed expert W1 + (ReLU² | ClampedRelu2) + W2 combine.
                        match (&mw.expert_up_slab, clamp_scale) {
                            (StackedExpertWeights::Bf16 { w, .. }, None) => {
                                let cmd = match active_cmd.as_mut() {
                                    Some(c) => c,
                                    None => active_cmd.insert(self.dev.begin_cmd()?),
                                };
                                let p = self
                                    .pipes
                                    .moe_bf16_w1_relu2
                                    .as_ref()
                                    .context("laminar_moe_bf16_w1_relu2 compiled")?;
                                metal_dispatch(
                                    cmd,
                                    p,
                                    [(e_inter as u32).div_ceil(4), tk as u32, n_toks as u32],
                                    [128, 1, 1],
                                    &[
                                        (exp_in_buf, 0),
                                        (&self.moe_topk_ids, 0),
                                        (w, 0),
                                        (&self.moe_expert_hidden, 0),
                                    ],
                                    &MoeBf16Params {
                                        num_tokens: n_toks as u32,
                                        topk: tk as u32,
                                        latent_dim: exp_in_dim as u32,
                                        hidden_dim: e_inter as u32,
                                    },
                                );
                            }
                            (StackedExpertWeights::Bf16 { w, .. }, Some(cs)) => {
                                if let Some(c) = active_cmd.take() {
                                    c.commit_and_wait()?;
                                }
                                let ml5 = self
                                    .ml5
                                    .as_ref()
                                    .context("ClampedRelu2 MoE requires Mistral5MetalOps")?;
                                let gemm = self
                                    .pipes
                                    .gemm_bf16
                                    .as_ref()
                                    .context("laminar_gemm_bf16 compiled for BF16 MoE")?;
                                let ids_raw = self.moe_topk_ids.as_bytes();
                                let cmd = active_cmd.insert(self.dev.begin_cmd()?);
                                for t in 0..n_toks {
                                    let x_off = (t * exp_in_dim * 2) as u64;
                                    for k in 0..tk {
                                        let id_off = (t * tk + k) * 4;
                                        let eid = u32::from_le_bytes([
                                            ids_raw[id_off],
                                            ids_raw[id_off + 1],
                                            ids_raw[id_off + 2],
                                            ids_raw[id_off + 3],
                                        ])
                                            as usize;
                                        let w_off = (eid * e_inter * exp_in_dim * 2) as u64;
                                        let y_off = ((t * tk + k) * e_inter * 2) as u64;
                                        metal_dispatch(
                                            cmd,
                                            gemm,
                                            [(e_inter as u32).div_ceil(4), 1, 1],
                                            [128, 1, 1],
                                            &[
                                                (exp_in_buf, x_off),
                                                (w, w_off),
                                                (&self.moe_expert_hidden, y_off),
                                            ],
                                            &GemmBf16Params {
                                                m: 1,
                                                n: e_inter as u32,
                                                k: exp_in_dim as u32,
                                            },
                                        );
                                    }
                                }
                                ml5.encode_clamped_relu2_inplace(
                                    cmd,
                                    &self.moe_expert_hidden,
                                    (n_toks * tk * e_inter) as u32,
                                    cs,
                                );
                            }
                            (
                                StackedExpertWeights::Nvfp4 {
                                    w_u8, sc_u8, gs2, ..
                                },
                                None,
                            ) => {
                                let cmd = match active_cmd.as_mut() {
                                    Some(c) => c,
                                    None => active_cmd.insert(self.dev.begin_cmd()?),
                                };
                                let p = self
                                    .pipes
                                    .moe_nvfp4_w1_relu2
                                    .as_ref()
                                    .context("laminar_moe_nvfp4_w1_relu2 compiled")?;
                                metal_dispatch(
                                    cmd,
                                    p,
                                    [(e_inter as u32).div_ceil(4), tk as u32, n_toks as u32],
                                    [128, 1, 1],
                                    &[
                                        (exp_in_buf, 0),
                                        (&self.moe_topk_ids, 0),
                                        (w_u8, 0),
                                        (sc_u8, 0),
                                        (&self.moe_expert_hidden, 0),
                                    ],
                                    &MoeNvfp4Params {
                                        num_tokens: n_toks as u32,
                                        topk: tk as u32,
                                        latent_dim: exp_in_dim as u32,
                                        hidden_dim: e_inter as u32,
                                        global_scale: *gs2,
                                    },
                                );
                            }
                            (
                                StackedExpertWeights::Nvfp4 {
                                    w_u8, sc_u8, gs2, ..
                                },
                                Some(cs),
                            ) => {
                                let cmd = match active_cmd.as_mut() {
                                    Some(c) => c,
                                    None => active_cmd.insert(self.dev.begin_cmd()?),
                                };
                                let ml5 = self
                                    .ml5
                                    .as_ref()
                                    .context("ClampedRelu2 NVFP4 MoE requires Mistral5MetalOps")?;
                                ml5.encode_moe_nvfp4_w1_clamped(
                                    cmd,
                                    exp_in_buf,
                                    &self.moe_topk_ids,
                                    w_u8,
                                    sc_u8,
                                    &self.moe_expert_hidden,
                                    n_toks as u32,
                                    tk as u32,
                                    exp_in_dim as u32,
                                    e_inter as u32,
                                    *gs2,
                                    cs,
                                );
                            }
                        }

                        let cmd = match active_cmd.as_mut() {
                            Some(c) => c,
                            None => active_cmd.insert(self.dev.begin_cmd()?),
                        };
                        match &mw.expert_down_slab {
                            StackedExpertWeights::Bf16 { w, .. } => {
                                let p = self
                                    .pipes
                                    .moe_bf16_down_combine
                                    .as_ref()
                                    .context("laminar_moe_bf16_down_combine compiled")?;
                                metal_dispatch(
                                    cmd,
                                    p,
                                    [(exp_in_dim as u32).div_ceil(4), n_toks as u32, 1],
                                    [128, 1, 1],
                                    &[
                                        (&self.moe_expert_hidden, 0),
                                        (&self.moe_topk_ids, 0),
                                        (&self.moe_topk_weights, 0),
                                        (w, 0),
                                        (exp_out_buf, 0),
                                    ],
                                    &MoeBf16Params {
                                        num_tokens: n_toks as u32,
                                        topk: tk as u32,
                                        latent_dim: exp_in_dim as u32,
                                        hidden_dim: e_inter as u32,
                                    },
                                );
                            }
                            StackedExpertWeights::Nvfp4 {
                                w_u8, sc_u8, gs2, ..
                            } => {
                                let p = self
                                    .pipes
                                    .moe_nvfp4_w2_combine
                                    .as_ref()
                                    .context("laminar_moe_nvfp4_w2_combine compiled")?;
                                metal_dispatch(
                                    cmd,
                                    p,
                                    [(exp_in_dim as u32).div_ceil(4), n_toks as u32, 1],
                                    [128, 1, 1],
                                    &[
                                        (&self.moe_expert_hidden, 0),
                                        (&self.moe_topk_ids, 0),
                                        (&self.moe_topk_weights, 0),
                                        (w_u8, 0),
                                        (sc_u8, 0),
                                        (exp_out_buf, 0),
                                    ],
                                    &MoeNvfp4Params {
                                        num_tokens: n_toks as u32,
                                        topk: tk as u32,
                                        latent_dim: exp_in_dim as u32,
                                        hidden_dim: e_inter as u32,
                                        global_scale: *gs2,
                                    },
                                );
                            }
                        }

                        if let (Some(ld), Some(lnorm), Some(lup)) = (
                            *latent_dim,
                            mw.latent_norm_w.as_ref(),
                            mw.latent_up.as_ref(),
                        ) {
                            dispatch_rmsnorm(
                                cmd,
                                &self.pipes.rmsnorm_bf16,
                                &self.moe_latent_out,
                                0,
                                lnorm,
                                &self.moe_latent_in,
                                pre_ffn_spec.eps,
                                ld,
                                n_toks,
                                norm_plus_one_flag(pre_ffn_spec.kind),
                            );
                            Self::dispatch_linear(
                                cmd,
                                &self.pipes,
                                &self.moe_latent_in,
                                lup,
                                &self.sub_out,
                                n_toks,
                            )?;
                        }

                        if let (Some(su), Some(sd)) = (&mw.shared_up, &mw.shared_down) {
                            Self::dispatch_linear(
                                cmd,
                                &self.pipes,
                                &self.normed,
                                su,
                                &self.mlp_up_buf,
                                n_toks,
                            )?;
                            let n_sh = (n_toks * sh_inter) as u32;
                            let sh_act_buf = if let Some(cs) = clamp_scale {
                                let ml5 = self.ml5.as_ref().context(
                                    "ClampedRelu2 shared expert requires Mistral5MetalOps",
                                )?;
                                ml5.encode_clamped_relu2_inplace(cmd, &self.mlp_up_buf, n_sh, cs);
                                &self.mlp_up_buf
                            } else {
                                metal_dispatch(
                                    cmd,
                                    &self.pipes.relu2_bf16,
                                    [n_sh.div_ceil(256), 1, 1],
                                    [256, 1, 1],
                                    &[(&self.mlp_up_buf, 0), (&self.mlp_act, 0)],
                                    &ElemParams { n_elems: n_sh },
                                );
                                &self.mlp_act
                            };
                            Self::dispatch_linear(
                                cmd,
                                &self.pipes,
                                sh_act_buf,
                                sd,
                                &self.moe_shared_out,
                                n_toks,
                            )?;
                            if has_wide {
                                wide_has_shared = true;
                            } else {
                                dispatch_add_inplace(
                                    cmd,
                                    &self.pipes.add_inplace_bf16,
                                    &self.sub_out,
                                    &self.moe_shared_out,
                                    n_elems_h,
                                );
                            }
                        }
                    }
                    _ => unreachable!("validated FFN weights match FfnSpec"),
                }

                // Post-FFN norm + residual add (or wide-residual FFN write).
                let cmd = match active_cmd.as_mut() {
                    Some(c) => c,
                    None => active_cmd.insert(self.dev.begin_cmd()?),
                };
                if let Some(ffn_wide) = lw.ffn_wide {
                    let ml5 = self
                        .ml5
                        .as_ref()
                        .context("wide-residual FFN layer requires Mistral5MetalOps")?;
                    let dummy_w = lw
                        .input_norm
                        .as_ref()
                        .context("wide-residual FFN layer missing input_norm")?;
                    ml5.encode_wide_residual(
                        cmd,
                        &self.wide_streams,
                        0,
                        &self.sub_out,
                        &self.moe_shared_out,
                        dummy_w,
                        &self.normed,
                        dummy_w,
                        &self.wide_normed2,
                        n_toks as u32,
                        h as u32,
                        num_streams as u32,
                        if wide_has_shared { 1 | 2 } else { 1 },
                        pre_ffn_spec.eps,
                        max_forget,
                        ffn_wide.write,
                        ffn_wide.retention,
                        [0.0; 4],
                        [0.0; 4],
                    );
                    pre_normed_ready = false;
                } else if let (Some(post_ffn), Some(post_ffn_w)) =
                    (lspec.post_ffn_norm, lw.post_ffn_norm.as_ref())
                {
                    if is_plus_one_norm(post_ffn.kind) {
                        // Never fuse past the last layer owned by this pipeline stage.
                        let next_info = if local_l + 1 < self.layers.len() {
                            self.spec.layers.get(global_l + 1).and_then(|nl| {
                                let np = nl.pre_mixer_norm?;
                                let nw = self.layers[local_l + 1].input_norm.as_ref()?;
                                is_plus_one_norm(np.kind).then_some((nw, np.eps))
                            })
                        } else {
                            None
                        };
                        let (fuse_next, next_w, next_eps) = match next_info {
                            Some((nw, eps)) => (true, nw, eps),
                            None => (false, post_ffn_w, post_ffn.eps),
                        };
                        metal_dispatch(
                            cmd,
                            &self.pipes.post_norm_add_rmsnorm,
                            [n_toks as u32, 1, 1],
                            [256, 1, 1],
                            &[
                                (&self.residual, 0),
                                (&self.sub_out, 0),
                                (post_ffn_w, 0),
                                (next_w, 0),
                                (&self.normed, 0),
                            ],
                            &PostNormAddRmsNormParams {
                                post_eps: post_ffn.eps,
                                next_eps,
                                dim: h as u32,
                                rows: n_toks as u32,
                                do_next: u32::from(fuse_next),
                            },
                        );
                        pre_normed_ready = fuse_next;
                    } else {
                        dispatch_rmsnorm(
                            cmd,
                            &self.pipes.rmsnorm_bf16,
                            &self.sub_out,
                            0,
                            post_ffn_w,
                            &self.normed,
                            post_ffn.eps,
                            h,
                            n_toks,
                            norm_plus_one_flag(post_ffn.kind),
                        );
                        dispatch_add_inplace(
                            cmd,
                            &self.pipes.add_inplace_bf16,
                            &self.residual,
                            &self.normed,
                            n_elems_h,
                        );
                        pre_normed_ready = false;
                    }
                } else if !ffn_added_inplace {
                    dispatch_add_inplace(
                        cmd,
                        &self.pipes.add_inplace_bf16,
                        &self.residual,
                        &self.sub_out,
                        n_elems_h,
                    );
                    pre_normed_ready = false;
                } else {
                    pre_normed_ready = false;
                }
            }
        }

        if compute_logits && self.stage.has_lm_head {
            let final_norm = self
                .final_norm
                .as_ref()
                .context("tail stage missing final_norm")?;
            let lm_head = self
                .lm_head
                .as_ref()
                .context("tail stage missing lm_head")?;
            let (rows, row_idx_start) = if all_rows_logits {
                (n_toks, 0usize)
            } else {
                (1usize, n_toks - 1)
            };
            let cmd = match active_cmd.as_mut() {
                Some(c) => c,
                None => active_cmd.insert(self.dev.begin_cmd()?),
            };
            if let Some(final_read) = self.final_read_logit {
                let ml5 = self
                    .ml5
                    .as_ref()
                    .context("wide-residual final readout requires Mistral5MetalOps")?;
                let stream_off = (row_idx_start * num_streams * h * 4) as u64;
                ml5.encode_wide_residual(
                    cmd,
                    &self.wide_streams,
                    stream_off,
                    &self.sub_out,
                    &self.sub_out,
                    final_norm,
                    &self.normed,
                    final_norm,
                    &self.wide_normed2,
                    rows as u32,
                    h as u32,
                    num_streams as u32,
                    4,
                    self.spec.final_norm.eps,
                    max_forget,
                    [0.0; 4],
                    [0.0; 4],
                    final_read,
                    [0.0; 4],
                );
            } else {
                let row_off = (row_idx_start * h * 2) as u64;
                dispatch_rmsnorm(
                    cmd,
                    &self.pipes.rmsnorm_bf16,
                    &self.residual,
                    row_off,
                    final_norm,
                    &self.normed,
                    self.spec.final_norm.eps,
                    h,
                    rows,
                    norm_plus_one_flag(self.spec.final_norm.kind),
                );
            }
            match lm_head {
                LinearWeight::Nvfp4(lm) => {
                    let nvfp4 = self
                        .pipes
                        .nvfp4
                        .as_ref()
                        .context("NVFP4 lm_head requires NVFP4 canonical pipelines")?;
                    dispatch_nvfp4_lm_head(
                        cmd,
                        nvfp4,
                        self.pipes.is_metal4,
                        &self.normed,
                        lm,
                        &self.logits_f32,
                        rows,
                        vocab,
                        h,
                        self.spec.lm_head.output_multiplier,
                        self.spec.lm_head.logit_softcap.unwrap_or(0.0),
                    );
                    if run_argmax {
                        metal_dispatch(
                            cmd,
                            &self.pipes.argmax_f32,
                            [rows as u32, 1, 1],
                            [256, 1, 1],
                            &[(&self.logits_f32, 0), (&self.argmax_ids, 0)],
                            &ArgmaxParams {
                                n_rows: rows as u32,
                                vocab: vocab as u32,
                            },
                        );
                    }
                    if let Some(c) = active_cmd.take() {
                        c.commit_and_wait()?;
                    }
                }
                LinearWeight::Bf16 { w, out_dim, in_dim } => {
                    let gemm = self
                        .pipes
                        .gemm_bf16
                        .as_ref()
                        .context("BF16 lm_head requires BF16 canonical GEMM pipeline")?;
                    dispatch_bf16_gemm(
                        cmd,
                        gemm,
                        None,
                        &self.normed,
                        w,
                        &self.logits_bf16,
                        rows,
                        *out_dim,
                        *in_dim,
                    );
                    if let Some(c) = active_cmd.take() {
                        c.commit_and_wait()?;
                    }
                    let mut am_buf = [0u32; MAX_DECODER_LOGIT_ROWS];
                    let am = run_argmax.then(|| &mut am_buf[..rows]);
                    bf16_logits_to_f32_host(
                        self.logits_bf16.as_bytes(),
                        rows,
                        vocab,
                        self.spec.lm_head.output_multiplier,
                        self.spec.lm_head.logit_softcap,
                        &mut self.logits_f32.as_f32_mut()[..rows * vocab],
                        am,
                    );
                    if run_argmax {
                        write_u32s(&mut self.argmax_ids, &am_buf[..rows]);
                    }
                }
                other => bail!("unsupported lm_head format {:?}", other.format()),
            }
        }
        if let Some(c) = active_cmd.take() {
            c.commit_and_wait()?;
        }
        Ok(())
    }

    fn dflash_ctx(&self) -> Result<DflashMetalCtx<'_>> {
        Ok(DflashMetalCtx {
            dev: &self.dev,
            nvfp4: self.pipes.nvfp4.as_ref(),
            embed_nvfp4: self.pipes.embed_nvfp4.as_ref(),
            rmsnorm_bf16: &self.pipes.rmsnorm_bf16,
            df_pipes: self
                .pipes
                .dflash
                .as_ref()
                .context("DFlash-2 pipelines compiled when drafter is loaded")?,
            is_metal4: self.pipes.is_metal4,
            target_embed: self
                .embed_tokens
                .as_ref()
                .context("DFlash-2 requires full-stage embed_tokens")?,
            target_lm_head: self
                .lm_head
                .as_ref()
                .context("DFlash-2 requires full-stage lm_head")?,
            target_spec: &self.spec,
        })
    }
}

const fn choose_attn_splits_metal(eff_kv_len: usize, n_toks: usize) -> u32 {
    if n_toks >= 32 || eff_kv_len <= 256 {
        return 1;
    }
    let max_sp = (MAX_ATTN_PART_SLOTS / n_toks) as u32;
    let raw = if n_toks == 1 {
        if eff_kv_len <= 1024 {
            16
        } else if eff_kv_len <= 2048 {
            32
        } else if eff_kv_len <= 131_072 {
            64
        } else {
            128
        }
    } else if n_toks <= 4 {
        if eff_kv_len <= 2048 { 16 } else { 32 }
    } else if eff_kv_len <= 1024 {
        4
    } else {
        16
    };
    if raw < max_sp { raw } else { max_sp }
}

impl DecoderBackend for MetalDecoderBackend {
    type VisionSpan = ();

    fn backend_name(&self) -> &'static str {
        "generic_decoder_metal"
    }

    fn device_name(&self) -> String {
        self.dev.name()
    }

    fn arch_spec(&self) -> &DecoderArchSpec {
        &self.spec
    }

    fn total_weight_bytes(&self) -> usize {
        self.total_weight_bytes
    }

    fn max_batch_limit(&self) -> usize {
        MAX_GENERIC_METAL_BATCH
    }

    fn kv_mode(&self) -> DecoderKvMode {
        self.kv_mode
    }

    fn stage_range(&self) -> StageRange {
        self.stage
    }

    fn dflash_spec(&self) -> Option<Dflash2Spec> {
        self.dflash.as_ref().map(Dflash2MetalState::spec)
    }

    fn has_lora(&self) -> bool {
        self.lora.is_some()
    }

    fn set_lora_token_mask(&mut self, mask: Option<&[bool]>) {
        self.lora_token_mask = mask.map(<[bool]>::to_vec);
    }

    fn set_dflash_ctx_len(&mut self, slot: usize, ctx_len: usize) {
        if let Some(df) = self.dflash.as_mut() {
            df.set_ctx_len(slot, ctx_len);
        }
    }

    fn stash_dflash_taps(&mut self, slots: &[usize], positions: &[usize]) -> Result<()> {
        let Some(mut df) = self.dflash.take() else {
            return Ok(());
        };
        let res = self
            .dflash_ctx()
            .and_then(|ctx| df.stash_taps(&ctx, &self.normed, slots, positions));
        self.dflash = Some(df);
        res
    }

    fn commit_dflash_context(&mut self, slot: usize, pos0: usize, n_toks: usize) -> Result<()> {
        let Some(mut df) = self.dflash.take() else {
            return Ok(());
        };
        let res = self
            .dflash_ctx()
            .and_then(|ctx| df.commit_context(&ctx, &self.normed, slot, pos0, n_toks));
        self.dflash = Some(df);
        res
    }

    fn draft_dflash_block(
        &mut self,
        slot: usize,
        anchor_tok: u32,
        temperature: f32,
        rng: &mut u64,
    ) -> Result<Dflash2DraftStep> {
        let mut df = self
            .dflash
            .take()
            .context("draft_dflash_block called without an attached DFlash-2 drafter")?;
        let res = self
            .dflash_ctx()
            .and_then(|ctx| df.draft_block(&ctx, &self.normed, slot, anchor_tok, temperature, rng));
        self.dflash = Some(df);
        res
    }

    fn read_dflash_cand_ids(&self) -> Result<Vec<u32>> {
        Ok(self
            .dflash
            .as_ref()
            .map_or_else(Vec::new, Dflash2MetalState::read_cand_ids))
    }

    fn verify_dflash_stochastic(
        &mut self,
        draft: &Dflash2DraftStep,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2VerifyOutcome> {
        let df = self
            .dflash
            .as_ref()
            .context("verify_dflash_stochastic called without an attached DFlash-2 drafter")?;
        Ok(df.verify_stochastic(
            self.logits_f32.as_f32(),
            draft,
            self.spec.vocab,
            sampling,
            rng,
        ))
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
        )
    }

    fn read_hidden_bf16(&self, n_toks: usize, dst: &mut [u8]) -> Result<()> {
        let bytes = n_toks * self.spec.hidden * 2;
        ensure!(
            dst.len() == bytes,
            "read_hidden_bf16 dst len {} != expected {bytes}",
            dst.len()
        );
        dst.copy_from_slice(&self.residual.as_bytes()[..bytes]);
        Ok(())
    }

    fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
        ensure!(self.stage.has_lm_head, "Metal stage has no lm_head");
        Ok(self.logits_f32.as_f32()[..rows * self.spec.vocab].to_vec())
    }

    fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
        ensure!(self.stage.has_lm_head, "Metal stage has no lm_head");
        Ok(self.argmax_ids.as_u32()[..rows].to_vec())
    }

    fn read_argmax_one(&self) -> Result<u32> {
        ensure!(self.stage.has_lm_head, "Metal stage has no lm_head");
        Ok(self.argmax_ids.as_u32()[0])
    }

    fn swa_snapshot_layout(&self, _slot: usize) -> (usize, usize) {
        swa_snapshot_layout(&self.kv_caches, self.swa_slot_bytes)
    }

    fn mamba_snapshot_layout(&self, _slot: usize) -> Vec<(usize, usize)> {
        mamba_snapshot_layout(&self.kv_caches)
    }

    fn dflash_snapshot_layer_bytes(&self) -> Vec<usize> {
        self.dflash
            .as_ref()
            .map_or_else(Vec::new, Dflash2MetalState::snapshot_layer_bytes)
    }

    fn copy_swa_snapshot_to_host(
        &mut self,
        slot: usize,
        snap: &mut SwaPrefixSnapshot,
    ) -> Result<()> {
        copy_layer_kv_snapshot_to_host(
            &self.kv_caches,
            self.swa_slot_bytes,
            slot,
            snap,
            |buf, start, end, dst| {
                dst.copy_from_slice(&buf.as_bytes()[start..end]);
                Ok::<(), anyhow::Error>(())
            },
        )?;
        if let Some(mut df) = self.dflash.take() {
            let flush_res = self
                .dflash_ctx()
                .and_then(|ctx| df.flush_slot(&ctx, &self.normed, slot));
            df.copy_snapshot_to_host(slot, snap);
            self.dflash = Some(df);
            flush_res?;
        }
        Ok(())
    }

    fn restore_swa_snapshot_from_host(
        &mut self,
        slot: usize,
        snap: &SwaPrefixSnapshot,
    ) -> Result<()> {
        restore_layer_kv_snapshot_from_host(
            &mut self.kv_caches,
            self.swa_slot_bytes,
            slot,
            snap,
            |src, buf, start, end| {
                buf.as_bytes_mut()[start..end].copy_from_slice(src);
                Ok::<(), anyhow::Error>(())
            },
        )?;
        if let Some(df) = self.dflash.as_mut() {
            df.restore_snapshot_from_host(slot, snap);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use siphon::BatchModel as _;
    use siphon_kernels::{CanonicalKvPrecision, canonical_bundle_spec_for_generic_decoder};

    use super::*;
    use crate::host_sampling::sample_logits_host;

    #[test]
    fn canonical_metal_pipelines_compile_minimal_for_llama3_gemma3_qwen3_and_muse_glimmer() {
        let dev = MetalDevice::system_default().expect("macOS Metal device");
        let models = [
            (
                "llama3",
                r#"{"model_type":"llama","hidden_size":4096,"intermediate_size":14336,"num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8,"vocab_size":128256,"rms_norm_eps":1e-5,"rope_theta":500000.0}"#,
            ),
            (
                "gemma3",
                r#"{"model_type":"gemma3_text","hidden_size":2560,"intermediate_size":10240,"num_hidden_layers":34,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":256,"vocab_size":262208,"sliding_window":1024,"sliding_window_pattern":6}"#,
            ),
            (
                "qwen3",
                r#"{"model_type":"qwen3","hidden_size":4096,"intermediate_size":12288,"num_hidden_layers":36,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936}"#,
            ),
        ];

        for (name, json) in models {
            let spec = DecoderArchSpec::from_hf_config_str(json)
                .unwrap_or_else(|e| panic!("parse {name}: {e}"));
            let bf16_spec = canonical_bundle_spec_for_generic_decoder(&spec, false, true);
            let bf16_names = bf16_spec.selected_kernel_names();
            assert_eq!(bf16_names.len(), 10);
            assert!(
                bf16_names
                    .iter()
                    .all(|k| !k.contains("dflash") && !k.contains("moe"))
            );
            let bf16_pipes = GenericMetalPipelines::compile(&dev, &bf16_spec)
                .unwrap_or_else(|e| panic!("compile {name} BF16 canonical MSL: {e}"));
            assert!(bf16_pipes.gemm_bf16.is_some());
            assert!(bf16_pipes.nvfp4.is_none());
            assert!(bf16_pipes.dflash.is_none());
        }

        // NVFP4 W4A16 BF16-KV dense bundle (18 canonical kernels).
        let llama = DecoderArchSpec::from_hf_config_str(models[0].1).unwrap();
        let nvfp4_spec = canonical_bundle_spec_for_generic_decoder(&llama, true, false);
        assert_eq!(nvfp4_spec.selected_kernel_names().len(), 18);
        let nvfp4_pipes = GenericMetalPipelines::compile(&dev, &nvfp4_spec)
            .expect("compile Llama 3 NVFP4 canonical MSL");
        assert!(nvfp4_pipes.nvfp4.is_some());
        assert!(nvfp4_pipes.gemm_bf16.is_none());

        // Muse Glimmer 1.5 hybrid NVFP4-KV batched (28 kernels) and + DFlash-2 (37 kernels).
        let mg = DecoderArchSpec::from_hf_config_str(r#"{"model_type": "muse_glimmer"}"#).unwrap();
        let mg_target = canonical_bundle_spec_for_generic_decoder_with_options(
            &mg,
            true,
            false,
            CanonicalKvPrecision::HybridBf16Nvfp4,
            true,
            true,
            true,
            false,
        );
        assert_eq!(mg_target.selected_kernel_names().len(), 28);
        let mg_target_pipes = GenericMetalPipelines::compile(&dev, &mg_target)
            .expect("compile Muse Glimmer 28-kernel target canonical MSL");
        assert!(mg_target_pipes.dflash.is_none());
        assert!(mg_target_pipes.gqa_attn_nvfp4_splitk_batched.is_some());

        let mg_dflash = canonical_bundle_spec_for_generic_decoder_with_options(
            &mg,
            true,
            false,
            CanonicalKvPrecision::HybridBf16Nvfp4,
            true,
            true,
            true,
            true,
        );
        assert_eq!(mg_dflash.selected_kernel_names().len(), 37);
        let mg_dflash_pipes = GenericMetalPipelines::compile(&dev, &mg_dflash)
            .expect("compile Muse Glimmer 37-kernel target+DFlash canonical MSL");
        assert!(mg_dflash_pipes.dflash.is_some());
    }

    #[test]
    #[ignore = "requires local Muse-Glimmer-1.5-30B-NVFP4 checkpoint (SIPHON_MODEL)"]
    fn prefix_cache_savepoints_and_batch_parity_on_metal() -> Result<()> {
        let model_dir = std::env::var("SIPHON_MODEL").map_or_else(
            |_| {
                PathBuf::from(std::env::var("HOME").unwrap_or_default())
                    .join("models/Muse-Glimmer-1.5-30B-NVFP4")
            },
            PathBuf::from,
        );
        let mut model = GenericMetalDecoderModel::load_with_options(
            &model_dir,
            DecoderLoadOptions {
                capacity: 4096,
                max_batch: 2,
                kv_mode: DecoderKvMode::Nvfp4,
                dflash_dir: None,
                device_ordinal: 0,
                stage: None,
                lora_dir: None,
                lora_scale: 1.0,
            },
        )?;
        let greedy = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            seed: 42,
        };

        let p1: Vec<u32> = (100..140).collect();
        let r1 = model.prefill_slot_cached(0, &p1, &p1, &[], &[24], greedy)?;
        assert_eq!(r1.cached_tokens, 0);

        let mut p2 = p1.clone();
        p2.extend(200..216);
        let r2 = model.prefill_slot_cached(0, &p2, &p2, &[], &[24, 40], greedy)?;
        assert_eq!(r2.cached_tokens, p1.len());

        let mut p3 = p1[..24].to_vec();
        p3.extend(300..312);
        let r3 = model.prefill_slot_cached(0, &p3, &p3, &[], &[], greedy)?;
        assert_eq!(r3.cached_tokens, 24);

        model.reset();
        let cold_logits = model.prefill(&p3)?;
        let mut rng = 42u64;
        let cold_tok = sample_logits_host(&cold_logits, &greedy, &mut rng);
        assert_eq!(r3.first_token, cold_tok);

        eprintln!(
            "[prefix-cache-metal] PASS: turn1_cached={} turn2_cached={} turn3_savepoint_cached={} tok_match={}=={}",
            r1.cached_tokens, r2.cached_tokens, r3.cached_tokens, r3.first_token, cold_tok
        );
        Ok(())
    }
}
