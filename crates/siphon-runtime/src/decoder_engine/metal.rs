//! Live Apple Silicon Metal [`DecoderBackend`] for [`GenericDecoderEngine`].
//!
//! Runs any dense GQA/MHA [`DecoderArchSpec`] checkpoint (`Llama 3`, `Qwen 2/3`, `Gemma 2/3`,
//! `Mistral`, and `Muse Glimmer 1.5`) in `W4A16_NVFP4` or `BF16` weights on Apple Silicon Metal
//! using Laminar's canonical `laminar_*` Metal shaders, with hybrid BF16/NVFP4 KV caching,
//! Split-K + Metal 4 NA attention, fused 4-way QKVG & `post_norm_add_rmsnorm`, GPU NVFP4
//! embeddings, indirect `B = 1..=8` GPU batching, and optional `DFlash-2` drafting.

use std::{collections::BTreeSet, path::Path, time::Instant};

use anyhow::{Context as _, Result, bail, ensure};
use siphon::{
    DecoderArchSpec, FfnSpec, MixerSpec, MuseGlimmerKvMode, NormKind, NormSpec, PosEncSpec,
    QkNormSpec, SamplingParams, WeightNameScheme,
    muse_glimmer::{MG_MAX_ATTN_PART_SLOTS, MG_SWA_RING_EXTRA},
};
use siphon_kernels::{
    CanonicalBundleSpec, CanonicalKvPrecision, CanonicalWeightPrecision,
    canonical_bundle_spec_for_generic_decoder_with_options, emit_canonical_decoder_metal_source,
};

use crate::{
    decoder_engine::{
        DEFAULT_DECODER_PREFILL_CHUNK, DecoderBackend, DecoderKvMode, DecoderLoadOptions,
        GenericDecoderEngine, MAX_DECODER_LOGIT_ROWS, apply_rope_and_kv_append_host,
        bf16_logits_to_f32_host, detect_loaded_weight_precisions, norm_plus_one_flag,
        run_gqa_attn_host,
    },
    dflash2_generic::{Dflash2DraftStep, Dflash2Spec, Dflash2VerifyOutcome},
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{
        DeviceBuffer as _, GenericLayerWeights, LayerKvCache, LinearQuantFormat, LinearWeight,
        Nvfp4Linear,
    },
    metal::{
        canonical::{
            ArgmaxParams, DflashQkNormRopeKvParams, ElemParams, EmbedParams,
            GqaAttnBf16BatchedParams, GqaAttnBf16BatchedSplitkParams, GqaAttnBf16Params,
            GqaAttnBf16SplitkParams, GqaAttnNvfp4SplitkBatchedParams, GqaAttnNvfp4SplitkParams,
            GqaAttnSplitkReduceParams, Nvfp4LinearPipelines, PostNormAddRmsNormParams,
            QkNormKvNvfp4BatchedParams, QkNormKvNvfp4Params, QkNormRopeKvBf16BatchedParams,
            QkNormRopeKvBf16Params, dispatch_add_inplace, dispatch_bf16_gemm,
            dispatch_nvfp4_gate_up_swiglu, dispatch_nvfp4_linear, dispatch_nvfp4_lm_head,
            dispatch_nvfp4_qkvg, dispatch_rmsnorm, metal_dispatch, write_u32s,
        },
        device::{MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline},
    },
    weight_loader::{
        HostEmbedTable, ShardIndex, load_bf16_vec, load_nvfp4_linear, load_target_layer_weights,
        load_weight_matrix,
    },
};

use super::dflash_metal::{Dflash2MetalState, DflashMetalCtx, DflashMetalPipelines};

/// Maximum concurrent request slots supported by [`MetalDecoderBackend`].
pub const MAX_GENERIC_METAL_BATCH: usize = 8;

/// Default prefill chunk size on Apple10+ Metal 4 Neural Accelerators for [`MetalDecoderBackend`].
pub const DEFAULT_DECODER_METAL4_PREFILL_CHUNK: usize = 512;

/// Target embedding table residency on Apple Silicon unified memory.
pub(super) enum MetalEmbedTable {
    GpuNvfp4(Nvfp4Linear<MetalBuffer>),
    Host(HostEmbedTable),
}

#[derive(Clone, Copy)]
struct AttnGeom {
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    window: usize,
    use_rope: u32,
    rope_theta: f32,
    qk_norm: QkNormSpec,
    output_gate: bool,
    scale: f32,
}

impl AttnGeom {
    fn from_mixer(mixer: &MixerSpec) -> Self {
        let MixerSpec::GqaAttn {
            n_q,
            n_kv,
            head_dim,
            window,
            ref pos_enc,
            qk_norm,
            output_gate,
            ..
        } = *mixer
        else {
            unreachable!("validated dense GQA");
        };
        let (use_rope, rope_theta) = match *pos_enc {
            PosEncSpec::Rope { theta, .. } => (1u32, theta as f32),
            _ => (0u32, 10_000.0_f32),
        };
        let scale = match qk_norm {
            QkNormSpec::Weightless { scale_factor, .. } => scale_factor / (head_dim as f32).sqrt(),
            _ => 1.0_f32 / (head_dim as f32).sqrt(),
        };
        Self {
            n_q,
            n_kv,
            head_dim,
            window: window.unwrap_or(0),
            use_rope,
            rope_theta,
            qk_norm,
            output_gate,
            scale,
        }
    }
}

struct GenericMetalPipelines {
    _lib: MetalLibrary,
    is_metal4: bool,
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
    add_inplace_bf16: MetalPipeline,
    argmax_f32: MetalPipeline,
    dflash: Option<DflashMetalPipelines>,
}

impl GenericMetalPipelines {
    fn compile(dev: &MetalDevice, bundle_spec: &CanonicalBundleSpec) -> Result<Self> {
        let src = emit_canonical_decoder_metal_source(bundle_spec)
            .context("emitting canonical decoder MSL source from laminar-core")?;
        let lib = dev.compile_source(&src)?;
        let is_metal4 = lib.is_metal4();
        let selected: BTreeSet<&str> = bundle_spec.selected_kernel_names().into_iter().collect();
        let opt = |name: &str| -> Result<Option<MetalPipeline>> {
            if selected.contains(name) {
                Ok(Some(dev.create_pipeline(&lib, name)?))
            } else {
                Ok(None)
            }
        };
        let has_nvfp4 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A16);
        Ok(Self {
            is_metal4,
            rmsnorm_bf16: dev.create_pipeline(&lib, "laminar_rmsnorm_bf16")?,
            post_norm_add_rmsnorm: dev
                .create_pipeline(&lib, "laminar_post_norm_add_rmsnorm_bf16")?,
            embed_nvfp4: opt("laminar_embed_nvfp4_bf16")?,
            nvfp4: has_nvfp4
                .then(|| Nvfp4LinearPipelines::compile(dev, &lib))
                .transpose()?,
            gemm_bf16: opt("laminar_gemm_bf16")?,
            qk_norm_rope_kv_bf16: opt("laminar_qk_norm_rope_kv_append_bf16")?,
            qk_norm_kv_nvfp4: opt("laminar_qk_norm_kv_append_nvfp4")?,
            dflash_qk_norm_rope_kv: opt("laminar_dflash_qk_norm_rope_kv_append")?,
            gqa_attn_bf16: opt("laminar_gqa_attn_bf16")?,
            gqa_attn_bf16_splitk: opt("laminar_gqa_attn_bf16_splitk")?,
            gqa_attn_nvfp4_splitk: opt("laminar_gqa_attn_nvfp4_splitk")?,
            gqa_attn_splitk_reduce: opt("laminar_gqa_attn_splitk_reduce")?,
            qk_norm_rope_kv_bf16_batched: opt("laminar_qk_norm_rope_kv_append_bf16_batched")?,
            qk_norm_kv_nvfp4_batched: opt("laminar_qk_norm_kv_append_nvfp4_batched")?,
            gqa_attn_bf16_batched: opt("laminar_gqa_attn_bf16_batched")?,
            gqa_attn_bf16_batched_splitk: opt("laminar_gqa_attn_bf16_batched_splitk")?,
            gqa_attn_nvfp4_splitk_batched: opt("laminar_gqa_attn_nvfp4_splitk_batched")?,
            swiglu_bf16: dev.create_pipeline(&lib, "laminar_swiglu_bf16")?,
            add_inplace_bf16: dev.create_pipeline(&lib, "laminar_add_inplace_bf16")?,
            argmax_f32: dev.create_pipeline(&lib, "laminar_argmax_f32")?,
            dflash: bundle_spec
                .include_dflash
                .then(|| DflashMetalPipelines::compile(dev, &lib))
                .transpose()?,
            _lib: lib,
        })
    }
}

/// Live Apple Silicon Metal backend for [`GenericDecoderEngine`].
pub struct MetalDecoderBackend {
    dev: MetalDevice,
    spec: DecoderArchSpec,
    pipes: GenericMetalPipelines,
    embed_tokens: MetalEmbedTable,
    layers: Vec<GenericLayerWeights<MetalBuffer>>,
    final_norm: MetalBuffer,
    lm_head: LinearWeight<MetalBuffer>,
    total_weight_bytes: usize,
    kv_mode: MuseGlimmerKvMode,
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
    part_o: MetalBuffer,
    part_ml: MetalBuffer,
    logits_bf16: MetalBuffer,
    logits_f32: MetalBuffer,
    argmax_ids: MetalBuffer,
    batch_pos_ids: MetalBuffer,
    batch_slot_offsets: MetalBuffer,
    dflash: Option<Dflash2MetalState>,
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
        let spec = DecoderArchSpec::from_hf_config_json(model_dir)?;
        ensure!(
            spec.is_dense_gqa(),
            "GenericDecoderEngine requires a dense GQA architecture, got `{}`",
            spec.arch_name
        );

        let dev = MetalDevice::system_default()?;
        let index = ShardIndex::open(model_dir)?;
        let scheme = WeightNameScheme::for_arch(&spec).with_prefix(index.detect_weight_prefix());
        let h = spec.hidden;
        let embed_name = scheme.embed_name();
        let can_gpu_nvfp4_embed = index.detect_quant_format(&embed_name)
            == Some(LinearQuantFormat::Nvfp4)
            && spec.embed.scale.is_none()
            && matches!(
                spec.embed.norm,
                None | Some(NormSpec {
                    kind: NormKind::Weightless,
                    ..
                })
            );
        let embed_tokens = if can_gpu_nvfp4_embed {
            MetalEmbedTable::GpuNvfp4(load_nvfp4_linear(&index, &dev, &embed_name, spec.vocab, h)?)
        } else {
            MetalEmbedTable::Host(HostEmbedTable::load(&index, &embed_name, spec.vocab, h)?)
        };

        let mut layers = Vec::with_capacity(spec.layers.len());
        let (mut max_q_w, mut max_kv_w, mut max_n_q, mut max_hd, mut max_inter, mut max_win) =
            (0, 0, 0, 0, 0, 0);
        let (mut has_weightless_128, mut has_bf16_kv, mut has_nvfp4_kv) = (false, false, false);

        for (l, lspec) in spec.layers.iter().enumerate() {
            layers.push(load_target_layer_weights(&index, &dev, &spec, &scheme, l)?);
            if let MixerSpec::GqaAttn {
                n_q,
                n_kv,
                head_dim,
                window,
                ref pos_enc,
                qk_norm,
                ..
            } = lspec.mixer
            {
                max_q_w = max_q_w.max(n_q * head_dim);
                max_kv_w = max_kv_w.max(n_kv * head_dim);
                max_n_q = max_n_q.max(n_q);
                max_hd = max_hd.max(head_dim);
                max_win = max_win.max(window.unwrap_or(0));
                if head_dim == 128 && matches!(qk_norm, QkNormSpec::Weightless { .. }) {
                    has_weightless_128 = true;
                }
                if opts.kv_mode == MuseGlimmerKvMode::Nvfp4
                    && window.is_none()
                    && head_dim == 128
                    && matches!(pos_enc, PosEncSpec::None)
                    && matches!(qk_norm, QkNormSpec::Weightless { .. })
                {
                    has_nvfp4_kv = true;
                } else {
                    has_bf16_kv = true;
                }
            }
            if let Some(FfnSpec::DenseSwiGlu { intermediate_size }) = lspec.ffn {
                max_inter = max_inter.max(intermediate_size);
            }
        }
        let final_norm = load_bf16_vec(&index, &dev, &scheme.final_norm_name(), h)?;
        let lm_head_base = if index.contains(&format!("{}.weight", scheme.lm_head_name())) {
            scheme.lm_head_name()
        } else if spec.lm_head.tied_embeddings {
            embed_name
        } else {
            bail!(
                "missing `{}.weight` and `tie_word_embeddings` is false",
                scheme.lm_head_name()
            );
        };
        let lm_head = load_weight_matrix(&index, &dev, &lm_head_base, spec.vocab, h)?;

        let (layers_nvfp4, has_bf16) = detect_loaded_weight_precisions(&layers, &lm_head);
        let include_nvfp4_embed = matches!(embed_tokens, MetalEmbedTable::GpuNvfp4(_));
        let has_nvfp4 = layers_nvfp4 || include_nvfp4_embed;
        let max_batch = opts.max_batch.clamp(1, MAX_GENERIC_METAL_BATCH);
        let kv_precision = match (has_bf16_kv, has_nvfp4_kv) {
            (true, true) => CanonicalKvPrecision::HybridBf16Nvfp4,
            (false, true) => CanonicalKvPrecision::Nvfp4,
            _ => CanonicalKvPrecision::Bf16,
        };
        let include_splitk = has_nvfp4_kv || has_weightless_128;
        let include_batched = has_nvfp4_kv || (max_batch > 1 && has_weightless_128);
        let bundle_spec = canonical_bundle_spec_for_generic_decoder_with_options(
            &spec,
            has_nvfp4,
            has_bf16,
            kv_precision,
            include_splitk,
            include_batched,
            include_nvfp4_embed,
            opts.dflash_dir.is_some(),
        );
        let kernel_count = bundle_spec.selected_kernel_names().len();
        let pipes = GenericMetalPipelines::compile(&dev, &bundle_spec)?;

        let cap = opts.capacity.max(max_win.max(64));
        let swa_ring_cap = if max_win > 0 {
            max_win + MG_SWA_RING_EXTRA
        } else {
            0
        };
        let swa_slot_bytes = swa_ring_cap * max_kv_w * 2;
        let effective_kv_mode = if has_nvfp4_kv {
            MuseGlimmerKvMode::Nvfp4
        } else {
            MuseGlimmerKvMode::Bf16
        };

        let mut kv_caches = Vec::with_capacity(spec.layers.len());
        let mut kv_bytes = 0usize;
        for lspec in &spec.layers {
            let MixerSpec::GqaAttn {
                n_kv,
                head_dim,
                window,
                ref pos_enc,
                qk_norm,
                ..
            } = lspec.mixer
            else {
                unreachable!("validated dense GQA");
            };
            let kv_w = n_kv * head_dim;
            if window.is_some() {
                let bytes = swa_ring_cap * kv_w * 2 * max_batch;
                kv_bytes += bytes * 2;
                kv_caches.push(LayerKvCache::SwaBf16 {
                    k: dev.alloc_buffer(bytes)?,
                    v: dev.alloc_buffer(bytes)?,
                });
            } else if opts.kv_mode == MuseGlimmerKvMode::Nvfp4
                && head_dim == 128
                && matches!(pos_enc, PosEncSpec::None)
                && matches!(qk_norm, QkNormSpec::Weightless { .. })
            {
                let (d_bytes, s_bytes) = (cap * n_kv * 64, cap * n_kv * 8);
                kv_bytes += (d_bytes + s_bytes) * 2;
                kv_caches.push(LayerKvCache::GlobalNvfp4 {
                    k_u8: dev.alloc_buffer(d_bytes)?,
                    k_sc: dev.alloc_buffer(s_bytes)?,
                    v_u8: dev.alloc_buffer(d_bytes)?,
                    v_sc: dev.alloc_buffer(s_bytes)?,
                });
            } else {
                let bytes = cap * kv_w * 2;
                kv_bytes += bytes * 2;
                kv_caches.push(LayerKvCache::GlobalBf16 {
                    k: dev.alloc_buffer(bytes)?,
                    v: dev.alloc_buffer(bytes)?,
                });
            }
        }

        let default_chunk = if pipes.is_metal4 {
            DEFAULT_DECODER_METAL4_PREFILL_CHUNK
        } else {
            DEFAULT_DECODER_PREFILL_CHUNK
        };
        let max_chunk = std::env::var("SIPHON_DECODER_PREFILL_CHUNK")
            .or_else(|_| std::env::var("SIPHON_MG_PREFILL_CHUNK"))
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map_or(default_chunk, |c| c.clamp(64, 4096));

        let dflash = opts
            .dflash_dir
            .map(|dir| Dflash2MetalState::load(&dev, dir, &spec, max_chunk))
            .transpose()?;

        let embed_gpu_bytes = match &embed_tokens {
            MetalEmbedTable::GpuNvfp4(e) => e.byte_len(),
            MetalEmbedTable::Host(_) => 0,
        };
        let total_weight_bytes = embed_gpu_bytes
            + layers
                .iter()
                .map(GenericLayerWeights::byte_len)
                .sum::<usize>()
            + final_norm.byte_len()
            + lm_head.byte_len()
            + dflash.as_ref().map_or(0, Dflash2MetalState::total_bytes);

        let logit_rows = MAX_DECODER_LOGIT_ROWS.min(max_chunk);
        let logits_bf16_bytes = if matches!(lm_head, LinearWeight::Bf16 { .. }) {
            logit_rows * spec.vocab * 2
        } else {
            16
        };
        let need_sep_mlp = layers.iter().any(|lw| {
            !matches!(
                (lw.mlp_gate.as_ref(), &lw.mlp_up),
                (Some(LinearWeight::Nvfp4(_)), LinearWeight::Nvfp4(_))
            )
        });
        let mlp_sep_bytes = if need_sep_mlp {
            max_chunk * max_inter * 2
        } else {
            16
        };
        let part_slots = MG_MAX_ATTN_PART_SLOTS.max(max_chunk);
        let (part_o_bytes, part_ml_bytes) = if include_splitk {
            (part_slots * max_n_q * max_hd * 4, part_slots * max_n_q * 8)
        } else {
            (16, 16)
        };
        let embed_desc = match &embed_tokens {
            MetalEmbedTable::GpuNvfp4(_) => "GPU NVFP4 embed".to_owned(),
            MetalEmbedTable::Host(he) => format!(
                "{:.1} MiB host embed",
                he.host_byte_len() as f64 / (1024.0 * 1024.0)
            ),
        };
        eprintln!(
            "[generic-metal] loaded {} ({} layers, {} canonical laminar_* shaders, kv={:?}, {:.2} GiB weights, {:.2} GiB KV, {}) in {:.2}s",
            spec.arch_name,
            spec.layers.len(),
            kernel_count,
            effective_kv_mode,
            total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            embed_desc,
            t0.elapsed().as_secs_f64(),
        );

        Ok(Self {
            tok_buf: dev.alloc_buffer(if include_nvfp4_embed {
                max_chunk * 4
            } else {
                16
            })?,
            residual: dev.alloc_buffer(max_chunk * h * 2)?,
            normed: dev.alloc_buffer(max_chunk * h * 2)?,
            q_buf: dev.alloc_buffer(max_chunk * max_q_w * 2)?,
            k_buf: dev.alloc_buffer(max_chunk * max_kv_w * 2)?,
            v_buf: dev.alloc_buffer(max_chunk * max_kv_w * 2)?,
            gate_buf: dev.alloc_buffer(max_chunk * max_q_w * 2)?,
            attn_out: dev.alloc_buffer(max_chunk * max_q_w * 2)?,
            sub_out: dev.alloc_buffer(max_chunk * h * 2)?,
            mlp_gate_buf: dev.alloc_buffer(mlp_sep_bytes)?,
            mlp_up_buf: dev.alloc_buffer(mlp_sep_bytes)?,
            mlp_act: dev.alloc_buffer(max_chunk * max_inter * 2)?,
            part_o: dev.alloc_buffer(part_o_bytes)?,
            part_ml: dev.alloc_buffer(part_ml_bytes)?,
            logits_bf16: dev.alloc_buffer(logits_bf16_bytes)?,
            logits_f32: dev.alloc_buffer(logit_rows * spec.vocab * 4)?,
            argmax_ids: dev.alloc_buffer(logit_rows * 4)?,
            batch_pos_ids: dev.alloc_buffer(MAX_GENERIC_METAL_BATCH * 4)?,
            batch_slot_offsets: dev.alloc_buffer(MAX_GENERIC_METAL_BATCH * 4)?,
            dev,
            spec,
            pipes,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            total_weight_bytes,
            kv_mode: effective_kv_mode,
            capacity: cap,
            max_chunk,
            swa_ring_cap,
            swa_slot_bytes,
            kv_caches,
            dflash,
        })
    }

    fn dispatch_linear(
        cmd: &mut MetalCmdEncoder,
        pipes: &GenericMetalPipelines,
        input: &MetalBuffer,
        weight: &LinearWeight<MetalBuffer>,
        output: &MetalBuffer,
        rows: usize,
    ) -> Result<()> {
        match weight {
            LinearWeight::Nvfp4(linear) => {
                let nvfp4 = pipes
                    .nvfp4
                    .as_ref()
                    .context("NVFP4 canonical pipelines compiled for NVFP4 weights")?;
                dispatch_nvfp4_linear(cmd, nvfp4, pipes.is_metal4, input, linear, output, rows);
                Ok(())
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
                Ok(())
            }
            other => bail!(
                "MetalDecoderBackend currently executes NVFP4 and BF16 linear weights, got {:?}",
                other.format()
            ),
        }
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
        let lw = &self.layers[layer];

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
                    lw,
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
                    cmd, q_off, kv_off, kv_k, kv_v, base, lw, pos0, rows, g, cap, false,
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
                let eps = match g.qk_norm {
                    QkNormSpec::Weightless { eps, .. } => eps,
                    _ => self.spec.final_norm.eps,
                };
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
        lw: &GenericLayerWeights<MetalBuffer>,
        pos0: usize,
        rows: usize,
        g: AttnGeom,
        kv_cap: usize,
        is_ring: bool,
    ) {
        match g.qk_norm {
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
                    (lw.q_norm.as_ref().expect("q_norm loaded"), 0),
                    (lw.k_norm.as_ref().expect("k_norm loaded"), 0),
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
        let contiguous = slots.iter().enumerate().all(|(i, &s)| i == s);
        let weightless_eps = match g.qk_norm {
            QkNormSpec::Weightless { eps, .. } => Some(eps),
            _ => None,
        };

        match (&self.kv_caches[layer], weightless_eps) {
            (LayerKvCache::SwaBf16 { k: kv_k, v: kv_v }, Some(eps))
                if contiguous
                    && let (Some(qk_pipe), Some(attn_pipe)) = (
                        self.pipes.qk_norm_rope_kv_bf16_batched.as_ref(),
                        self.pipes.gqa_attn_bf16_batched.as_ref(),
                    ) =>
            {
                let slot_kv_stride = (self.swa_ring_cap * kv_w) as u32;
                metal_dispatch(
                    cmd,
                    qk_pipe,
                    [(g.n_q + g.n_kv) as u32, batch as u32, 1],
                    [64, 1, 1],
                    &[
                        (&self.q_buf, 0),
                        (&self.k_buf, 0),
                        (&self.v_buf, 0),
                        (kv_k, 0),
                        (kv_v, 0),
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
                            (kv_k, 0),
                            (kv_v, 0),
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
                            (kv_k, 0),
                            (kv_v, 0),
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
        tokens: &[u32],
        kv_mode: DecoderKvMode<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        let n_toks = tokens.len();
        let h = self.spec.hidden;
        let vocab = self.spec.vocab;
        let capture_taps =
            self.dflash.is_some() && matches!(kv_mode, DecoderKvMode::SingleSlot { slot: 0, .. });

        if let DecoderKvMode::BatchedSlots {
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

        let mut active_cmd: Option<MetalCmdEncoder> = None;
        match &self.embed_tokens {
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

        let mut pre_normed_ready = false;
        let tap_copy_bytes = (n_toks * h * 2) as u64;

        for l in 0..self.spec.layers.len() {
            let lspec = &self.spec.layers[l];
            let lw = &self.layers[l];
            let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
            let g = AttnGeom::from_mixer(&lspec.mixer);
            let MixerSpec::GqaAttn { ref pos_enc, .. } = lspec.mixer else {
                unreachable!("validated dense GQA");
            };
            let (q_w, kv_w) = (g.n_q * g.head_dim, g.n_kv * g.head_dim);

            // Hardware-blit target tap capture + pre-attention norm + Q/K/V/(Gate).
            {
                let cmd = match active_cmd.as_mut() {
                    Some(c) => c,
                    None => active_cmd.insert(self.dev.begin_cmd()?),
                };
                if capture_taps && let Some(df) = self.dflash.as_ref() {
                    df.capture_tap(cmd, l, &self.residual, tap_copy_bytes);
                }
                if !pre_normed_ready {
                    dispatch_rmsnorm(
                        cmd,
                        &self.pipes.rmsnorm_bf16,
                        &self.residual,
                        0,
                        &lw.input_norm,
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
                    &lw.q_proj,
                    &lw.k_proj,
                    &lw.v_proj,
                    lw.attn_gate_proj.as_ref(),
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
                        &lw.q_proj,
                        &self.q_buf,
                        n_toks,
                    )?;
                    Self::dispatch_linear(
                        cmd,
                        &self.pipes,
                        &self.normed,
                        &lw.k_proj,
                        &self.k_buf,
                        n_toks,
                    )?;
                    Self::dispatch_linear(
                        cmd,
                        &self.pipes,
                        &self.normed,
                        &lw.v_proj,
                        &self.v_buf,
                        n_toks,
                    )?;
                    if let Some(ref gp) = lw.attn_gate_proj {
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
                    QkNormSpec::Weightless { .. } => true,
                    QkNormSpec::RmsNorm { .. } => self.pipes.dflash_qk_norm_rope_kv.is_some(),
                    _ => false,
                }
                && (matches!(pos_enc, PosEncSpec::None) || full_rope);

            if use_gpu_qk && use_gpu_attn {
                let cmd = match active_cmd.as_mut() {
                    Some(c) => c,
                    None => active_cmd.insert(self.dev.begin_cmd()?),
                };
                match kv_mode {
                    DecoderKvMode::SingleSlot {
                        slot,
                        pos0,
                        global_base,
                        global_limit,
                    } => {
                        self.encode_layer_kv_attn_single(
                            cmd,
                            l,
                            slot,
                            pos0,
                            global_base,
                            global_limit,
                            n_toks,
                            0,
                            g,
                        );
                    }
                    DecoderKvMode::BatchedSlots {
                        slots,
                        positions,
                        global_bases,
                        global_limits,
                    } => {
                        self.encode_layer_kv_attn_batched(
                            cmd,
                            l,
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
                let mut slot_slices =
                    [(0usize, 0usize, 0usize, 0usize, 0usize); MAX_DECODER_LOGIT_ROWS];
                let (n_slices, rows) = match kv_mode {
                    DecoderKvMode::SingleSlot {
                        slot,
                        pos0,
                        global_base,
                        global_limit,
                    } => {
                        slot_slices[0] = (slot, pos0, global_base, global_limit, 0);
                        (1, n_toks)
                    }
                    DecoderKvMode::BatchedSlots {
                        slots,
                        positions,
                        global_bases,
                        global_limits,
                    } => {
                        for (i, &s) in slots.iter().enumerate() {
                            slot_slices[i] =
                                (s, positions[i], global_bases[i], global_limits[i], i);
                        }
                        (slots.len(), 1)
                    }
                };
                for &(slot, pos0, global_base, global_limit, row_idx) in &slot_slices[..n_slices] {
                    let (q_off, kv_off) = (row_idx * q_w * 2, row_idx * kv_w * 2);
                    let (kv_base, kv_cap, is_ring) = {
                        let (k, v, base, cap, ring) = match &mut self.kv_caches[l] {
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
                                global_limit.max(pos0 + rows),
                                false,
                            ),
                            LayerKvCache::GlobalNvfp4 { .. } => {
                                unreachable!("NVFP4 KV always uses GPU QK+attn")
                            }
                        };
                        let span = cap * kv_w * 2;
                        apply_rope_and_kv_append_host(
                            &mut self.q_buf.as_bytes_mut()[q_off..q_off + rows * q_w * 2],
                            &mut self.k_buf.as_bytes_mut()[kv_off..kv_off + rows * kv_w * 2],
                            &self.v_buf.as_bytes()[kv_off..kv_off + rows * kv_w * 2],
                            &mut k.as_bytes_mut()[base..base + span],
                            &mut v.as_bytes_mut()[base..base + span],
                            pos0,
                            rows,
                            g.n_q,
                            g.n_kv,
                            g.head_dim,
                            g.qk_norm,
                            lw.q_norm.as_ref().map(MetalBuffer::as_bytes),
                            lw.k_norm.as_ref().map(MetalBuffer::as_bytes),
                            pos_enc,
                            cap,
                            ring,
                        );
                        (base, cap, ring)
                    };
                    let (kv_k, kv_v) = match &self.kv_caches[l] {
                        LayerKvCache::SwaBf16 { k, v } | LayerKvCache::GlobalBf16 { k, v } => {
                            (k, v)
                        }
                        LayerKvCache::GlobalNvfp4 { .. } => unreachable!(),
                    };
                    if use_gpu_attn {
                        let cmd = match active_cmd.as_mut() {
                            Some(c) => c,
                            None => active_cmd.insert(self.dev.begin_cmd()?),
                        };
                        let eff_kv = if g.window > 0 {
                            (pos0 + rows).min(g.window)
                        } else {
                            pos0 + rows
                        };
                        self.encode_bf16_gqa_single(
                            cmd,
                            q_off as u64,
                            kv_k,
                            kv_v,
                            kv_base as u64,
                            pos0,
                            rows,
                            g,
                            g.window,
                            kv_cap,
                            is_ring,
                            eff_kv,
                        );
                    } else {
                        let span = kv_cap * kv_w * 2;
                        let gate = g
                            .output_gate
                            .then(|| &self.gate_buf.as_bytes()[q_off..q_off + rows * q_w * 2]);
                        run_gqa_attn_host(
                            &self.q_buf.as_bytes()[q_off..q_off + rows * q_w * 2],
                            &kv_k.as_bytes()[kv_base..kv_base + span],
                            &kv_v.as_bytes()[kv_base..kv_base + span],
                            gate,
                            &mut self.attn_out.as_bytes_mut()[q_off..q_off + rows * q_w * 2],
                            pos0,
                            rows,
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

            // O proj + post-attn norm + residual add + pre-FFN norm + SwiGLU MLP + post-FFN norm.
            {
                let cmd = match active_cmd.as_mut() {
                    Some(c) => c,
                    None => active_cmd.insert(self.dev.begin_cmd()?),
                };
                Self::dispatch_linear(
                    cmd,
                    &self.pipes,
                    &self.attn_out,
                    &lw.o_proj,
                    &self.sub_out,
                    n_toks,
                )?;
                let n_elems_h = (n_toks * h) as u32;
                let pre_ffn_spec = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
                let pre_ffn_w = lw.pre_ffn_norm.as_ref().unwrap_or(&lw.post_attn_norm);

                if let (Some(post_attn), Some(pre_ffn_w_buf)) =
                    (lspec.post_mixer_norm, lw.pre_ffn_norm.as_ref())
                    && is_plus_one_norm(post_attn.kind)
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
                            (&lw.post_attn_norm, 0),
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
                } else {
                    if let Some(post_attn) = lspec.post_mixer_norm {
                        dispatch_rmsnorm(
                            cmd,
                            &self.pipes.rmsnorm_bf16,
                            &self.sub_out,
                            0,
                            &lw.post_attn_norm,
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

                let Some(FfnSpec::DenseSwiGlu { intermediate_size }) = lspec.ffn else {
                    unreachable!("validated dense SwiGLU");
                };
                if let (Some(LinearWeight::Nvfp4(gp)), LinearWeight::Nvfp4(up)) =
                    (lw.mlp_gate.as_ref(), &lw.mlp_up)
                {
                    let nvfp4 = self
                        .pipes
                        .nvfp4
                        .as_ref()
                        .context("NVFP4 canonical pipelines compiled for NVFP4 weights")?;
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
                    let mlp_gate = lw
                        .mlp_gate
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
                    Self::dispatch_linear(
                        cmd,
                        &self.pipes,
                        &self.normed,
                        &lw.mlp_up,
                        &self.mlp_up_buf,
                        n_toks,
                    )?;
                    let n_inter = (n_toks * intermediate_size) as u32;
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
                Self::dispatch_linear(
                    cmd,
                    &self.pipes,
                    &self.mlp_act,
                    &lw.mlp_down,
                    &self.sub_out,
                    n_toks,
                )?;

                if let (Some(post_ffn), Some(post_ffn_w)) =
                    (lspec.post_ffn_norm, lw.post_ffn_norm.as_ref())
                {
                    if is_plus_one_norm(post_ffn.kind) {
                        let next_pre = self
                            .spec
                            .layers
                            .get(l + 1)
                            .map(|nl| nl.pre_mixer_norm.unwrap_or(self.spec.final_norm));
                        let fuse_next = next_pre.is_some_and(|n| is_plus_one_norm(n.kind));
                        let (next_w, next_eps) = if fuse_next {
                            (&self.layers[l + 1].input_norm, next_pre.expect("some").eps)
                        } else {
                            (&lw.input_norm, pre_mixer.eps)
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
                } else {
                    dispatch_add_inplace(
                        cmd,
                        &self.pipes.add_inplace_bf16,
                        &self.residual,
                        &self.sub_out,
                        n_elems_h,
                    );
                    pre_normed_ready = false;
                }
            }
        }

        if compute_logits {
            let (rows, row_off) = if all_rows_logits {
                (n_toks, 0u64)
            } else {
                (1usize, ((n_toks - 1) * h * 2) as u64)
            };
            let cmd = match active_cmd.as_mut() {
                Some(c) => c,
                None => active_cmd.insert(self.dev.begin_cmd()?),
            };
            dispatch_rmsnorm(
                cmd,
                &self.pipes.rmsnorm_bf16,
                &self.residual,
                row_off,
                &self.final_norm,
                &self.normed,
                self.spec.final_norm.eps,
                h,
                rows,
                norm_plus_one_flag(self.spec.final_norm.kind),
            );
            match &self.lm_head {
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
            target_embed: &self.embed_tokens,
            target_lm_head: &self.lm_head,
            target_spec: &self.spec,
        })
    }
}

#[inline]
const fn is_plus_one_norm(kind: NormKind) -> bool {
    matches!(kind, NormKind::OnePlusW | NormKind::Centered)
}

const fn choose_attn_splits_metal(eff_kv_len: usize, n_toks: usize) -> u32 {
    if n_toks >= 32 || eff_kv_len <= 256 {
        return 1;
    }
    let max_sp = (MG_MAX_ATTN_PART_SLOTS / n_toks) as u32;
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

    fn kv_mode(&self) -> MuseGlimmerKvMode {
        self.kv_mode
    }

    fn dflash_spec(&self) -> Option<Dflash2Spec> {
        self.dflash.as_ref().map(Dflash2MetalState::spec)
    }

    fn set_dflash_ctx_len(&mut self, ctx_len: usize) {
        if let Some(df) = self.dflash.as_mut() {
            df.set_ctx_len(ctx_len);
        }
    }

    fn commit_dflash_context(&mut self, pos0: usize, n_toks: usize) -> Result<()> {
        let Some(mut df) = self.dflash.take() else {
            return Ok(());
        };
        let res = self
            .dflash_ctx()
            .and_then(|ctx| df.commit_context(&ctx, &self.normed, pos0, n_toks));
        self.dflash = Some(df);
        res
    }

    fn draft_dflash_block(
        &mut self,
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
            .and_then(|ctx| df.draft_block(&ctx, anchor_tok, temperature, rng));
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
        kv_mode: DecoderKvMode<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        self.forward_chunk_impl(tokens, kv_mode, compute_logits, all_rows_logits, run_argmax)
    }

    fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
        Ok(self.logits_f32.as_f32()[..rows * self.spec.vocab].to_vec())
    }

    fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
        Ok(self.argmax_ids.as_u32()[..rows].to_vec())
    }

    fn read_argmax_one(&self) -> Result<u32> {
        Ok(self.argmax_ids.as_u32()[0])
    }

    fn swa_snapshot_layout(&self, _slot: usize) -> (usize, usize) {
        let swa_layers = self
            .kv_caches
            .iter()
            .filter(|c| matches!(c, LayerKvCache::SwaBf16 { .. }))
            .count();
        (swa_layers, self.swa_slot_bytes)
    }

    fn dflash_snapshot_layer_bytes(&self, slot: usize) -> Vec<usize> {
        if slot == 0 {
            self.dflash
                .as_ref()
                .map_or_else(Vec::new, Dflash2MetalState::snapshot_layer_bytes)
        } else {
            Vec::new()
        }
    }

    fn copy_swa_snapshot_to_host(&self, slot: usize, snap: &mut SwaPrefixSnapshot) -> Result<()> {
        let swa_off = slot * self.swa_slot_bytes;
        let swa_end = swa_off + self.swa_slot_bytes;
        let mut idx = 0usize;
        for cache in &self.kv_caches {
            if let LayerKvCache::SwaBf16 { k, v } = cache {
                snap.swa_k[idx].copy_from_slice(&k.as_bytes()[swa_off..swa_end]);
                snap.swa_v[idx].copy_from_slice(&v.as_bytes()[swa_off..swa_end]);
                idx += 1;
            }
        }
        if slot == 0
            && let Some(df) = self.dflash.as_ref()
        {
            df.copy_snapshot_to_host(snap);
        }
        Ok(())
    }

    fn restore_swa_snapshot_from_host(
        &mut self,
        slot: usize,
        snap: &SwaPrefixSnapshot,
    ) -> Result<()> {
        let swa_off = slot * self.swa_slot_bytes;
        let swa_end = swa_off + self.swa_slot_bytes;
        let mut idx = 0usize;
        for cache in &mut self.kv_caches {
            if let LayerKvCache::SwaBf16 { k, v } = cache {
                k.as_bytes_mut()[swa_off..swa_end].copy_from_slice(&snap.swa_k[idx]);
                v.as_bytes_mut()[swa_off..swa_end].copy_from_slice(&snap.swa_v[idx]);
                idx += 1;
            }
        }
        if slot == 0
            && let Some(df) = self.dflash.as_mut()
        {
            df.restore_snapshot_from_host(snap);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use siphon::BatchModel as _;
    use siphon_kernels::canonical_bundle_spec_for_generic_decoder;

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
            assert_eq!(bf16_names.len(), 9);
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

        // NVFP4 W4A16 BF16-KV dense bundle (17 canonical kernels).
        let llama = DecoderArchSpec::from_hf_config_str(models[0].1).unwrap();
        let nvfp4_spec = canonical_bundle_spec_for_generic_decoder(&llama, true, false);
        assert_eq!(nvfp4_spec.selected_kernel_names().len(), 17);
        let nvfp4_pipes = GenericMetalPipelines::compile(&dev, &nvfp4_spec)
            .expect("compile Llama 3 NVFP4 canonical MSL");
        assert!(nvfp4_pipes.nvfp4.is_some());
        assert!(nvfp4_pipes.gemm_bf16.is_none());

        // Muse Glimmer 1.5 hybrid NVFP4-KV batched (27 kernels) and + DFlash-2 (36 kernels).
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
        assert_eq!(mg_target.selected_kernel_names().len(), 27);
        let mg_target_pipes = GenericMetalPipelines::compile(&dev, &mg_target)
            .expect("compile Muse Glimmer 27-kernel target canonical MSL");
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
        assert_eq!(mg_dflash.selected_kernel_names().len(), 36);
        let mg_dflash_pipes = GenericMetalPipelines::compile(&dev, &mg_dflash)
            .expect("compile Muse Glimmer 36-kernel target+DFlash canonical MSL");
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
                kv_mode: MuseGlimmerKvMode::Nvfp4,
                dflash_dir: None,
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
