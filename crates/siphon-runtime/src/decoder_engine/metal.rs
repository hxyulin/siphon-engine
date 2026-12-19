//! Live Apple Silicon Metal [`DecoderBackend`] for [`GenericDecoderEngine`].
//!
//! Runs any dense GQA/MHA [`DecoderArchSpec`] checkpoint (Llama 3, Qwen 2/3, Gemma 2/3,
//! Mistral, Muse Glimmer) in either `W4A16_NVFP4` or `BF16` weights on Apple Silicon Metal
//! using Laminar-emitted Metal shaders.

use std::{path::Path, time::Instant};

use anyhow::{Context as _, Result, bail, ensure};
use siphon::{DecoderArchSpec, FfnSpec, MixerSpec, PosEncSpec, QkNormSpec, WeightNameScheme};
use siphon_kernels::{
    CanonicalBundleSpec, CanonicalWeightPrecision, canonical_bundle_spec_for_generic_decoder,
    emit_canonical_decoder_metal_source,
};

use crate::{
    decoder_engine::{
        DEFAULT_DECODER_PREFILL_CHUNK, DecoderBackend, DecoderKvMode, GenericDecoderEngine,
        MAX_DECODER_LOGIT_ROWS, apply_rope_and_kv_append_host, bf16_logits_to_f32_host,
        detect_loaded_weight_precisions, norm_plus_one_flag, run_gqa_attn_host,
    },
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{
        DeviceBuffer as _, GenericLayerWeights, LayerKvCache, LinearWeight, Nvfp4Linear,
    },
    metal::device::{MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline},
    weight_loader::{
        HostEmbedTable, ShardIndex, load_bf16_vec, load_target_layer_weights, load_weight_matrix,
    },
};

/// Maximum concurrent request slots supported by [`MetalDecoderBackend`].
pub const MAX_GENERIC_METAL_BATCH: usize = 8;

/// Default prefill chunk size on Apple10+ Metal 4 Neural Accelerators for [`MetalDecoderBackend`].
pub const DEFAULT_DECODER_METAL4_PREFILL_CHUNK: usize = 512;

struct Nvfp4MetalPipelines {
    gemv_nvfp4: MetalPipeline,
    gemm_nvfp4: MetalPipeline,
    gemm_nvfp4_prefill: MetalPipeline,
    gemv_nvfp4_gate_up_swiglu: MetalPipeline,
    gemm_nvfp4_gate_up_swiglu: MetalPipeline,
    gemm_nvfp4_prefill_gate_up_swiglu: MetalPipeline,
    lm_head_nvfp4: MetalPipeline,
}

struct GenericMetalPipelines {
    _lib: MetalLibrary,
    is_metal4: bool,
    rmsnorm_bf16: MetalPipeline,
    nvfp4: Option<Nvfp4MetalPipelines>,
    gemm_bf16: Option<MetalPipeline>,
    qk_norm_rope_kv_bf16: MetalPipeline,
    dflash_qk_norm_rope_kv: Option<MetalPipeline>,
    gqa_attn_bf16: MetalPipeline,
    swiglu_bf16: MetalPipeline,
    add_inplace_bf16: MetalPipeline,
    argmax_f32: MetalPipeline,
}

impl GenericMetalPipelines {
    fn compile(dev: &MetalDevice, bundle_spec: &CanonicalBundleSpec) -> Result<Self> {
        let src = emit_canonical_decoder_metal_source(bundle_spec)
            .context("emitting canonical decoder MSL source from laminar-core")?;
        let lib = dev.compile_source(&src)?;
        let is_metal4 = lib.is_metal4();
        let has_nvfp4 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A16);
        let has_bf16 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Bf16);
        let nvfp4 = if has_nvfp4 {
            Some(Nvfp4MetalPipelines {
                gemv_nvfp4: dev.create_pipeline(&lib, "laminar_gemv_nvfp4_bf16")?,
                gemm_nvfp4: dev.create_pipeline(&lib, "laminar_gemm_nvfp4_bf16")?,
                gemm_nvfp4_prefill: dev.create_pipeline(&lib, "laminar_gemm_nvfp4_prefill_bf16")?,
                gemv_nvfp4_gate_up_swiglu: dev
                    .create_pipeline(&lib, "laminar_gemv_nvfp4_gate_up_swiglu_bf16")?,
                gemm_nvfp4_gate_up_swiglu: dev
                    .create_pipeline(&lib, "laminar_gemm_nvfp4_gate_up_swiglu_bf16")?,
                gemm_nvfp4_prefill_gate_up_swiglu: dev
                    .create_pipeline(&lib, "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16")?,
                lm_head_nvfp4: dev.create_pipeline(&lib, "laminar_lm_head_nvfp4_f32")?,
            })
        } else {
            None
        };
        let gemm_bf16 = if has_bf16 {
            Some(dev.create_pipeline(&lib, "laminar_gemm_bf16")?)
        } else {
            None
        };
        let dflash_qk_norm_rope_kv = if bundle_spec.include_dflash {
            Some(dev.create_pipeline(&lib, "laminar_dflash_qk_norm_rope_kv_append")?)
        } else {
            None
        };
        Ok(Self {
            is_metal4,
            rmsnorm_bf16: dev.create_pipeline(&lib, "laminar_rmsnorm_bf16")?,
            nvfp4,
            gemm_bf16,
            qk_norm_rope_kv_bf16: dev
                .create_pipeline(&lib, "laminar_qk_norm_rope_kv_append_bf16")?,
            dflash_qk_norm_rope_kv,
            gqa_attn_bf16: dev.create_pipeline(&lib, "laminar_gqa_attn_bf16")?,
            swiglu_bf16: dev.create_pipeline(&lib, "laminar_swiglu_bf16")?,
            add_inplace_bf16: dev.create_pipeline(&lib, "laminar_add_inplace_bf16")?,
            argmax_f32: dev.create_pipeline(&lib, "laminar_argmax_f32")?,
            _lib: lib,
        })
    }
}

/// Live Apple Silicon Metal backend for [`GenericDecoderEngine`].
pub struct MetalDecoderBackend {
    dev: MetalDevice,
    spec: DecoderArchSpec,
    pipes: GenericMetalPipelines,
    embed_tokens: HostEmbedTable,
    layers: Vec<GenericLayerWeights<MetalBuffer>>,
    final_norm: MetalBuffer,
    lm_head: LinearWeight<MetalBuffer>,
    total_weight_bytes: usize,
    capacity: usize,
    max_chunk: usize,
    swa_ring_cap: usize,
    swa_slot_bytes: usize,
    kv_caches: Vec<LayerKvCache<MetalBuffer>>,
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
    logits_bf16: MetalBuffer,
    logits_f32: MetalBuffer,
    argmax_ids: MetalBuffer,
}

/// Complete Apple Silicon Metal runtime for any dense [`DecoderArchSpec`] checkpoint.
pub type GenericMetalDecoderModel = GenericDecoderEngine<MetalDecoderBackend>;

impl GenericMetalDecoderModel {
    /// Auto-detects `config.json`, loads weights (`NVFP4` or `BF16`), allocates KV caches, and
    /// constructs a ready-to-run [`GenericMetalDecoderModel`].
    pub fn load(model_dir: impl AsRef<Path>, capacity: usize, max_batch: usize) -> Result<Self> {
        let max_batch = max_batch.clamp(1, MAX_GENERIC_METAL_BATCH);
        let backend = MetalDecoderBackend::load(model_dir.as_ref(), capacity, max_batch)?;
        let cap = backend.capacity;
        let max_chunk = backend.max_chunk;
        Self::from_backend(backend, cap, max_batch, max_chunk)
    }
}

impl MetalDecoderBackend {
    /// Loads a dense Hugging Face checkpoint onto Apple Silicon Metal driven by `config.json`.
    #[expect(
        clippy::too_many_lines,
        reason = "loads DecoderArchSpec, weights, KV caches, and scratch buffers on Metal"
    )]
    pub fn load(model_dir: &Path, capacity: usize, max_batch: usize) -> Result<Self> {
        let t0 = Instant::now();
        let spec = DecoderArchSpec::from_hf_config_json(model_dir)?;
        ensure!(
            spec.is_dense_gqa(),
            "GenericDecoderEngine requires a dense GQA architecture, got `{}`",
            spec.arch_name
        );

        let dev = MetalDevice::system_default()?;
        let index = ShardIndex::open(model_dir)?;
        let pfx = index.detect_weight_prefix();
        let scheme = WeightNameScheme::for_arch(&spec).with_prefix(pfx);

        let h = spec.hidden;
        let embed_tokens = HostEmbedTable::load(&index, &scheme.embed_name(), spec.vocab, h)?;

        let mut layers = Vec::with_capacity(spec.layers.len());
        let mut max_q_w = 0usize;
        let mut max_kv_w = 0usize;
        let mut max_inter = 0usize;
        let mut max_window = 0usize;
        for (l, lspec) in spec.layers.iter().enumerate() {
            layers.push(load_target_layer_weights(&index, &dev, &spec, &scheme, l)?);
            if let MixerSpec::GqaAttn {
                n_q,
                n_kv,
                head_dim,
                window,
                ..
            } = lspec.mixer
            {
                max_q_w = max_q_w.max(n_q * head_dim);
                max_kv_w = max_kv_w.max(n_kv * head_dim);
                if let Some(w) = window {
                    max_window = max_window.max(w);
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
            scheme.embed_name()
        } else {
            bail!(
                "missing `{}.weight` and `tie_word_embeddings` is false",
                scheme.lm_head_name()
            );
        };
        let lm_head = load_weight_matrix(&index, &dev, &lm_head_base, spec.vocab, h)?;
        let (has_nvfp4, has_bf16) = detect_loaded_weight_precisions(&layers, &lm_head);
        let bundle_spec = canonical_bundle_spec_for_generic_decoder(&spec, has_nvfp4, has_bf16);
        let kernel_count = bundle_spec.selected_kernel_names().len();
        let pipes = GenericMetalPipelines::compile(&dev, &bundle_spec)?;
        let total_weight_bytes = layers
            .iter()
            .map(GenericLayerWeights::byte_len)
            .sum::<usize>()
            + final_norm.byte_len()
            + lm_head.byte_len();

        let cap = capacity.max(max_window.max(64));
        let swa_ring_cap = if max_window > 0 { max_window + 32 } else { 0 };
        let swa_slot_bytes = swa_ring_cap * max_kv_w * 2;
        let max_batch = max_batch.clamp(1, MAX_GENERIC_METAL_BATCH);

        let mut kv_caches = Vec::with_capacity(spec.layers.len());
        for lspec in &spec.layers {
            let MixerSpec::GqaAttn {
                n_kv,
                head_dim,
                window,
                ..
            } = lspec.mixer
            else {
                unreachable!("validated dense GQA");
            };
            let kv_w = n_kv * head_dim;
            if window.is_some() {
                let bytes = swa_ring_cap * kv_w * 2 * max_batch;
                kv_caches.push(LayerKvCache::SwaBf16 {
                    k: dev.alloc_buffer(bytes)?,
                    v: dev.alloc_buffer(bytes)?,
                });
            } else {
                let bytes = cap * kv_w * 2;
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
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map_or(default_chunk, |c| c.clamp(64, 4096));
        let logit_rows = MAX_DECODER_LOGIT_ROWS.min(max_chunk);
        let need_bf16_logits = matches!(lm_head, LinearWeight::Bf16 { .. });
        let logits_bf16_bytes = if need_bf16_logits {
            logit_rows * spec.vocab * 2
        } else {
            16
        };

        eprintln!(
            "[generic-metal] loaded {} ({} layers, {} canonical laminar_* shaders, {:.2} GiB weights, {:.1} MiB host embed) in {:.2}s",
            spec.arch_name,
            spec.layers.len(),
            kernel_count,
            total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            embed_tokens.host_byte_len() as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );

        Ok(Self {
            residual: dev.alloc_buffer(max_chunk * h * 2)?,
            normed: dev.alloc_buffer(max_chunk * h * 2)?,
            q_buf: dev.alloc_buffer(max_chunk * max_q_w * 2)?,
            k_buf: dev.alloc_buffer(max_chunk * max_kv_w * 2)?,
            v_buf: dev.alloc_buffer(max_chunk * max_kv_w * 2)?,
            gate_buf: dev.alloc_buffer(max_chunk * max_q_w * 2)?,
            attn_out: dev.alloc_buffer(max_chunk * max_q_w * 2)?,
            sub_out: dev.alloc_buffer(max_chunk * h * 2)?,
            mlp_gate_buf: dev.alloc_buffer(max_chunk * max_inter * 2)?,
            mlp_up_buf: dev.alloc_buffer(max_chunk * max_inter * 2)?,
            mlp_act: dev.alloc_buffer(max_chunk * max_inter * 2)?,
            logits_bf16: dev.alloc_buffer(logits_bf16_bytes)?,
            logits_f32: dev.alloc_buffer(logit_rows * spec.vocab * 4)?,
            argmax_ids: dev.alloc_buffer(logit_rows * 4)?,
            dev,
            spec,
            pipes,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            total_weight_bytes,
            capacity: cap,
            max_chunk,
            swa_ring_cap,
            swa_slot_bytes,
            kv_caches,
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
                dispatch_nvfp4_linear(cmd, pipes, input, linear, output, rows);
                Ok(())
            }
            LinearWeight::Bf16 {
                w: buf,
                out_dim,
                in_dim,
            } => {
                dispatch_bf16_gemm(cmd, pipes, input, buf, output, rows, *out_dim, *in_dim);
                Ok(())
            }
            other => bail!(
                "MetalDecoderBackend currently executes NVFP4 and BF16 linear weights, got {:?}",
                other.format()
            ),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "executes one full forward chunk across all layers for any dense DecoderArchSpec"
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

        // 1. Host embedding gather (NVFP4 or BF16) + optional weightless norm / scale.
        let emb_bytes = n_toks * h * 2;
        self.embed_tokens.gather_rows_to_bf16_bytes(
            tokens,
            self.spec.embed.norm,
            self.spec.embed.scale,
            &mut self.residual.as_bytes_mut()[..emb_bytes],
        )?;

        // Keep one Metal command buffer open across all GPU-resident layers + lm_head, flushing
        // only before unified-memory CPU fallback ops or at the end of the chunk.
        let mut active_cmd: Option<MetalCmdEncoder> = None;

        for l in 0..self.spec.layers.len() {
            let lspec = &self.spec.layers[l];
            let lw = &self.layers[l];
            let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
            let MixerSpec::GqaAttn {
                n_q,
                n_kv,
                head_dim,
                window,
                ref pos_enc,
                qk_norm,
                output_gate,
                ..
            } = lspec.mixer
            else {
                unreachable!("validated dense GQA");
            };
            let q_w = n_q * head_dim;
            let kv_w = n_kv * head_dim;
            let attn_scale = match qk_norm {
                QkNormSpec::Weightless { scale_factor, .. } => {
                    scale_factor / (head_dim as f32).sqrt()
                }
                _ => 1.0_f32 / (head_dim as f32).sqrt(),
            };

            // Pre-attention RMSNorm + Q/K/V/(Gate) projections.
            {
                let cmd = match active_cmd.as_mut() {
                    Some(c) => c,
                    None => active_cmd.insert(self.dev.begin_cmd()?),
                };
                metal_dispatch(
                    cmd,
                    &self.pipes.rmsnorm_bf16,
                    [n_toks as u32, 1, 1],
                    [256, 1, 1],
                    &[(&self.residual, 0), (&lw.input_norm, 0), (&self.normed, 0)],
                    &RmsNormParams {
                        eps: pre_mixer.eps,
                        dim: h as u32,
                        rows: n_toks as u32,
                        plus_one: norm_plus_one_flag(pre_mixer.kind),
                    },
                );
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

            // Attention + KV append (per-slot loop cleanly handles both SingleSlot and BatchedSlots).
            let use_gpu_attn = head_dim == 128 && (n_q / n_kv) <= 16;
            let full_rope = matches!(
                *pos_enc,
                PosEncSpec::Rope {
                    partial_rotary_factor,
                    ..
                } if (partial_rotary_factor - 1.0).abs() < 1e-6
            );
            let use_gpu_qk = head_dim == 128
                && match qk_norm {
                    QkNormSpec::Weightless { .. } => true,
                    QkNormSpec::RmsNorm { .. } => self.pipes.dflash_qk_norm_rope_kv.is_some(),
                    _ => false,
                }
                && (matches!(pos_enc, PosEncSpec::None) || full_rope);

            let mut slot_slices_buf =
                [(0usize, 0usize, 0usize, 0usize, 0usize); MAX_DECODER_LOGIT_ROWS];
            let n_slices = match kv_mode {
                DecoderKvMode::SingleSlot {
                    slot,
                    pos0,
                    global_base,
                    global_limit,
                } => {
                    slot_slices_buf[0] = (slot, pos0, global_base, global_limit, 0);
                    1
                }
                DecoderKvMode::BatchedSlots {
                    slots,
                    positions,
                    global_bases,
                    global_limits,
                } => {
                    for (i, &s) in slots.iter().enumerate() {
                        slot_slices_buf[i] =
                            (s, positions[i], global_bases[i], global_limits[i], i);
                    }
                    slots.len()
                }
            };
            let rows_per_slice = match kv_mode {
                DecoderKvMode::SingleSlot { .. } => n_toks,
                DecoderKvMode::BatchedSlots { .. } => 1,
            };

            if !(use_gpu_qk && use_gpu_attn)
                && let Some(c) = active_cmd.take()
            {
                c.commit_and_wait()?;
            }

            for &(slot, pos0, global_base, global_limit, row_idx) in &slot_slices_buf[..n_slices] {
                let q_off = row_idx * q_w * 2;
                let kv_off = row_idx * kv_w * 2;
                let (kv_k, kv_v, kv_base_bytes, kv_cap, is_ring) = match &mut self.kv_caches[l] {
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
                    LayerKvCache::GlobalNvfp4 { .. } => {
                        unreachable!("generic backend uses BF16 KV")
                    }
                };
                let kv_span_bytes = kv_cap * kv_w * 2;

                if use_gpu_qk && use_gpu_attn {
                    let cmd = match active_cmd.as_mut() {
                        Some(c) => c,
                        None => active_cmd.insert(self.dev.begin_cmd()?),
                    };
                    let (use_rope, rope_theta) = match *pos_enc {
                        PosEncSpec::Rope { theta, .. } => (1u32, theta as f32),
                        _ => (0u32, 10_000.0_f32),
                    };
                    match qk_norm {
                        QkNormSpec::Weightless { eps, .. } => {
                            metal_dispatch(
                                cmd,
                                &self.pipes.qk_norm_rope_kv_bf16,
                                [(n_q + n_kv) as u32, rows_per_slice as u32, 1],
                                [64, 1, 1],
                                &[
                                    (&self.q_buf, q_off as u64),
                                    (&self.k_buf, kv_off as u64),
                                    (&self.v_buf, kv_off as u64),
                                    (kv_k, kv_base_bytes as u64),
                                    (kv_v, kv_base_bytes as u64),
                                ],
                                &QkNormRopeKvBf16Params {
                                    pos0: pos0 as u32,
                                    n_toks: rows_per_slice as u32,
                                    n_q: n_q as u32,
                                    n_kv: n_kv as u32,
                                    head_dim: head_dim as u32,
                                    eps,
                                    rope_theta,
                                    use_rope,
                                    kv_cap: kv_cap as u32,
                                    is_ring: u32::from(is_ring),
                                },
                            );
                        }
                        QkNormSpec::RmsNorm { eps, .. } => {
                            let qnw = lw.q_norm.as_ref().expect("q_norm loaded");
                            let knw = lw.k_norm.as_ref().expect("k_norm loaded");
                            let pipe = self
                                .pipes
                                .dflash_qk_norm_rope_kv
                                .as_ref()
                                .expect("guarded by use_gpu_qk");
                            metal_dispatch(
                                cmd,
                                pipe,
                                [(n_q + n_kv) as u32, rows_per_slice as u32, 1],
                                [64, 1, 1],
                                &[
                                    (&self.q_buf, q_off as u64),
                                    (&self.k_buf, kv_off as u64),
                                    (&self.v_buf, kv_off as u64),
                                    (qnw, 0),
                                    (knw, 0),
                                    (kv_k, kv_base_bytes as u64),
                                    (kv_v, kv_base_bytes as u64),
                                ],
                                &DflashQkNormRopeKvParams {
                                    pos0: pos0 as u32,
                                    n_toks: rows_per_slice as u32,
                                    n_q: n_q as u32,
                                    n_kv: n_kv as u32,
                                    head_dim: head_dim as u32,
                                    eps,
                                    rope_theta,
                                    kv_cap: kv_cap as u32,
                                    do_q: 1,
                                    write_kv: 1,
                                },
                            );
                        }
                        _ => unreachable!("guarded by use_gpu_qk"),
                    }
                    let tg_x = if self.pipes.is_metal4 { 64 } else { 128 };
                    metal_dispatch(
                        cmd,
                        &self.pipes.gqa_attn_bf16,
                        [n_kv as u32, (rows_per_slice as u32).div_ceil(2), 1],
                        [tg_x, 1, 1],
                        &[
                            (&self.q_buf, q_off as u64),
                            (kv_k, kv_base_bytes as u64),
                            (kv_v, kv_base_bytes as u64),
                            (&self.gate_buf, q_off as u64),
                            (&self.attn_out, q_off as u64),
                        ],
                        &GqaAttnBf16Params {
                            pos0: pos0 as u32,
                            n_toks: rows_per_slice as u32,
                            n_q: n_q as u32,
                            n_kv: n_kv as u32,
                            head_dim: head_dim as u32,
                            scale: attn_scale,
                            window: window.unwrap_or(0) as u32,
                            kv_cap: kv_cap as u32,
                            is_ring: u32::from(is_ring),
                            use_gate: u32::from(output_gate),
                        },
                    );
                } else {
                    if let Some(c) = active_cmd.take() {
                        c.commit_and_wait()?;
                    }
                    // Exact unified-memory host RoPE/QK-norm + KV append, then GPU or host GQA.
                    apply_rope_and_kv_append_host(
                        &mut self.q_buf.as_bytes_mut()[q_off..q_off + rows_per_slice * q_w * 2],
                        &mut self.k_buf.as_bytes_mut()[kv_off..kv_off + rows_per_slice * kv_w * 2],
                        &self.v_buf.as_bytes()[kv_off..kv_off + rows_per_slice * kv_w * 2],
                        &mut kv_k.as_bytes_mut()[kv_base_bytes..kv_base_bytes + kv_span_bytes],
                        &mut kv_v.as_bytes_mut()[kv_base_bytes..kv_base_bytes + kv_span_bytes],
                        pos0,
                        rows_per_slice,
                        n_q,
                        n_kv,
                        head_dim,
                        qk_norm,
                        lw.q_norm.as_ref().map(MetalBuffer::as_bytes),
                        lw.k_norm.as_ref().map(MetalBuffer::as_bytes),
                        pos_enc,
                        kv_cap,
                        is_ring,
                    );
                    if use_gpu_attn {
                        let cmd = match active_cmd.as_mut() {
                            Some(c) => c,
                            None => active_cmd.insert(self.dev.begin_cmd()?),
                        };
                        let tg_x = if self.pipes.is_metal4 { 64 } else { 128 };
                        metal_dispatch(
                            cmd,
                            &self.pipes.gqa_attn_bf16,
                            [n_kv as u32, (rows_per_slice as u32).div_ceil(2), 1],
                            [tg_x, 1, 1],
                            &[
                                (&self.q_buf, q_off as u64),
                                (kv_k, kv_base_bytes as u64),
                                (kv_v, kv_base_bytes as u64),
                                (&self.gate_buf, q_off as u64),
                                (&self.attn_out, q_off as u64),
                            ],
                            &GqaAttnBf16Params {
                                pos0: pos0 as u32,
                                n_toks: rows_per_slice as u32,
                                n_q: n_q as u32,
                                n_kv: n_kv as u32,
                                head_dim: head_dim as u32,
                                scale: attn_scale,
                                window: window.unwrap_or(0) as u32,
                                kv_cap: kv_cap as u32,
                                is_ring: u32::from(is_ring),
                                use_gate: u32::from(output_gate),
                            },
                        );
                    } else {
                        let gate_slice = output_gate.then(|| {
                            &self.gate_buf.as_bytes()[q_off..q_off + rows_per_slice * q_w * 2]
                        });
                        run_gqa_attn_host(
                            &self.q_buf.as_bytes()[q_off..q_off + rows_per_slice * q_w * 2],
                            &kv_k.as_bytes()[kv_base_bytes..kv_base_bytes + kv_span_bytes],
                            &kv_v.as_bytes()[kv_base_bytes..kv_base_bytes + kv_span_bytes],
                            gate_slice,
                            &mut self.attn_out.as_bytes_mut()
                                [q_off..q_off + rows_per_slice * q_w * 2],
                            pos0,
                            rows_per_slice,
                            n_q,
                            n_kv,
                            head_dim,
                            attn_scale,
                            window.unwrap_or(0),
                            kv_cap,
                            is_ring,
                        );
                    }
                }
            }

            // O proj + optional post-attn norm + residual add + pre-FFN norm + SwiGLU MLP + residual add.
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
                if let Some(post_attn_spec) = lspec.post_mixer_norm {
                    metal_dispatch(
                        cmd,
                        &self.pipes.rmsnorm_bf16,
                        [n_toks as u32, 1, 1],
                        [256, 1, 1],
                        &[
                            (&self.sub_out, 0),
                            (&lw.post_attn_norm, 0),
                            (&self.normed, 0),
                        ],
                        &RmsNormParams {
                            eps: post_attn_spec.eps,
                            dim: h as u32,
                            rows: n_toks as u32,
                            plus_one: norm_plus_one_flag(post_attn_spec.kind),
                        },
                    );
                    metal_dispatch(
                        cmd,
                        &self.pipes.add_inplace_bf16,
                        [n_elems_h.div_ceil(256), 1, 1],
                        [256, 1, 1],
                        &[(&self.residual, 0), (&self.normed, 0)],
                        &ElemParams { n_elems: n_elems_h },
                    );
                } else {
                    metal_dispatch(
                        cmd,
                        &self.pipes.add_inplace_bf16,
                        [n_elems_h.div_ceil(256), 1, 1],
                        [256, 1, 1],
                        &[(&self.residual, 0), (&self.sub_out, 0)],
                        &ElemParams { n_elems: n_elems_h },
                    );
                }

                // Pre-FFN RMSNorm (either `pre_ffn_norm` on 4-norm models or `post_attn_norm` on 2-norm models).
                let pre_ffn_spec = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
                let pre_ffn_w = lw.pre_ffn_norm.as_ref().unwrap_or(&lw.post_attn_norm);
                metal_dispatch(
                    cmd,
                    &self.pipes.rmsnorm_bf16,
                    [n_toks as u32, 1, 1],
                    [256, 1, 1],
                    &[(&self.residual, 0), (pre_ffn_w, 0), (&self.normed, 0)],
                    &RmsNormParams {
                        eps: pre_ffn_spec.eps,
                        dim: h as u32,
                        rows: n_toks as u32,
                        plus_one: norm_plus_one_flag(pre_ffn_spec.kind),
                    },
                );

                // SwiGLU MLP
                let Some(FfnSpec::DenseSwiGlu { intermediate_size }) = lspec.ffn else {
                    unreachable!("validated dense SwiGLU");
                };
                if let (Some(LinearWeight::Nvfp4(gp)), LinearWeight::Nvfp4(up)) =
                    (lw.mlp_gate.as_ref(), &lw.mlp_up)
                {
                    dispatch_nvfp4_gate_up_swiglu(
                        cmd,
                        &self.pipes,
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

                if let (Some(post_ffn_spec), Some(post_ffn_w)) =
                    (lspec.post_ffn_norm, lw.post_ffn_norm.as_ref())
                {
                    metal_dispatch(
                        cmd,
                        &self.pipes.rmsnorm_bf16,
                        [n_toks as u32, 1, 1],
                        [256, 1, 1],
                        &[(&self.sub_out, 0), (post_ffn_w, 0), (&self.normed, 0)],
                        &RmsNormParams {
                            eps: post_ffn_spec.eps,
                            dim: h as u32,
                            rows: n_toks as u32,
                            plus_one: norm_plus_one_flag(post_ffn_spec.kind),
                        },
                    );
                    metal_dispatch(
                        cmd,
                        &self.pipes.add_inplace_bf16,
                        [n_elems_h.div_ceil(256), 1, 1],
                        [256, 1, 1],
                        &[(&self.residual, 0), (&self.normed, 0)],
                        &ElemParams { n_elems: n_elems_h },
                    );
                } else {
                    metal_dispatch(
                        cmd,
                        &self.pipes.add_inplace_bf16,
                        [n_elems_h.div_ceil(256), 1, 1],
                        [256, 1, 1],
                        &[(&self.residual, 0), (&self.sub_out, 0)],
                        &ElemParams { n_elems: n_elems_h },
                    );
                }
            }
        }

        if compute_logits {
            let (rows, row_byte_off) = if all_rows_logits {
                (n_toks, 0u64)
            } else {
                (1usize, ((n_toks - 1) * h * 2) as u64)
            };
            let cmd = match active_cmd.as_mut() {
                Some(c) => c,
                None => active_cmd.insert(self.dev.begin_cmd()?),
            };
            metal_dispatch(
                cmd,
                &self.pipes.rmsnorm_bf16,
                [rows as u32, 1, 1],
                [256, 1, 1],
                &[
                    (&self.residual, row_byte_off),
                    (&self.final_norm, 0),
                    (&self.normed, 0),
                ],
                &RmsNormParams {
                    eps: self.spec.final_norm.eps,
                    dim: h as u32,
                    rows: rows as u32,
                    plus_one: norm_plus_one_flag(self.spec.final_norm.kind),
                },
            );
            match &self.lm_head {
                LinearWeight::Nvfp4(lm) => {
                    let nvfp4 = self
                        .pipes
                        .nvfp4
                        .as_ref()
                        .context("NVFP4 lm_head requires NVFP4 canonical pipelines")?;
                    let (grid_x, grid_y, tg_x) = if rows == 1 {
                        ((vocab as u32).div_ceil(8), 1, 128)
                    } else if self.pipes.is_metal4 {
                        ((vocab as u32).div_ceil(16), (rows as u32).div_ceil(16), 256)
                    } else {
                        ((vocab as u32).div_ceil(64), (rows as u32).div_ceil(16), 128)
                    };
                    metal_dispatch(
                        cmd,
                        &nvfp4.lm_head_nvfp4,
                        [grid_x, grid_y, 1],
                        [tg_x, 1, 1],
                        &[
                            (&self.normed, 0),
                            (&lm.w_u8, 0),
                            (&lm.sc_u8, 0),
                            (&self.logits_f32, 0),
                        ],
                        &LmHeadParams {
                            gs2: lm.gs2,
                            out_mul: self.spec.lm_head.output_multiplier,
                            softcap: self.spec.lm_head.logit_softcap.unwrap_or(0.0),
                            m: rows as u32,
                            vocab: vocab as u32,
                            k: h as u32,
                        },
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
                    dispatch_bf16_gemm(
                        cmd,
                        &self.pipes,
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
                        let dst = self.argmax_ids.as_bytes_mut();
                        for (i, &id) in am_buf[..rows].iter().enumerate() {
                            dst[i * 4..(i + 1) * 4].copy_from_slice(&id.to_le_bytes());
                        }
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
}

impl DecoderBackend for MetalDecoderBackend {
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
        Ok(())
    }
}

fn dispatch_nvfp4_linear(
    cmd: &mut MetalCmdEncoder,
    pipes: &GenericMetalPipelines,
    x: &MetalBuffer,
    w: &Nvfp4Linear<MetalBuffer>,
    y: &MetalBuffer,
    m: usize,
) {
    let nvfp4 = pipes
        .nvfp4
        .as_ref()
        .expect("NVFP4 canonical pipelines compiled for NVFP4 weights");
    if m == 1 {
        metal_dispatch(
            cmd,
            &nvfp4.gemv_nvfp4,
            [(w.out_dim as u32).div_ceil(8), 1, 1],
            [128, 1, 1],
            &[(x, 0), (&w.w_u8, 0), (&w.sc_u8, 0), (y, 0)],
            &GemvNvfp4Params {
                gs2: w.gs2,
                n: w.out_dim as u32,
                k: w.in_dim as u32,
            },
        );
    } else if pipes.is_metal4 && m >= 64 {
        metal_dispatch(
            cmd,
            &nvfp4.gemm_nvfp4_prefill,
            [(w.out_dim as u32).div_ceil(64), (m as u32).div_ceil(128), 1],
            [128, 1, 1],
            &[(x, 0), (&w.w_u8, 0), (&w.sc_u8, 0), (y, 0)],
            &GemmNvfp4Params {
                gs2: w.gs2,
                m: m as u32,
                n: w.out_dim as u32,
                k: w.in_dim as u32,
            },
        );
    } else {
        let tg_x = if pipes.is_metal4 { 256 } else { 64 };
        metal_dispatch(
            cmd,
            &nvfp4.gemm_nvfp4,
            [(w.out_dim as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
            [tg_x, 1, 1],
            &[(x, 0), (&w.w_u8, 0), (&w.sc_u8, 0), (y, 0)],
            &GemmNvfp4Params {
                gs2: w.gs2,
                m: m as u32,
                n: w.out_dim as u32,
                k: w.in_dim as u32,
            },
        );
    }
}

fn dispatch_nvfp4_gate_up_swiglu(
    cmd: &mut MetalCmdEncoder,
    pipes: &GenericMetalPipelines,
    x: &MetalBuffer,
    w_gate: &Nvfp4Linear<MetalBuffer>,
    w_up: &Nvfp4Linear<MetalBuffer>,
    y: &MetalBuffer,
    m: usize,
) {
    let nvfp4 = pipes
        .nvfp4
        .as_ref()
        .expect("NVFP4 canonical pipelines compiled for NVFP4 weights");
    if m == 1 {
        metal_dispatch(
            cmd,
            &nvfp4.gemv_nvfp4_gate_up_swiglu,
            [(w_gate.out_dim as u32).div_ceil(4), 1, 1],
            [128, 1, 1],
            &[
                (x, 0),
                (&w_gate.w_u8, 0),
                (&w_gate.sc_u8, 0),
                (&w_up.w_u8, 0),
                (&w_up.sc_u8, 0),
                (y, 0),
            ],
            &GemvGateUpParams {
                gs2_gate: w_gate.gs2,
                gs2_up: w_up.gs2,
                n: w_gate.out_dim as u32,
                k: w_gate.in_dim as u32,
            },
        );
    } else if pipes.is_metal4 && m >= 64 {
        metal_dispatch(
            cmd,
            &nvfp4.gemm_nvfp4_prefill_gate_up_swiglu,
            [
                (w_gate.out_dim as u32).div_ceil(64),
                (m as u32).div_ceil(128),
                1,
            ],
            [128, 1, 1],
            &[
                (x, 0),
                (&w_gate.w_u8, 0),
                (&w_gate.sc_u8, 0),
                (&w_up.w_u8, 0),
                (&w_up.sc_u8, 0),
                (y, 0),
            ],
            &GemmGateUpParams {
                gs2_gate: w_gate.gs2,
                gs2_up: w_up.gs2,
                m: m as u32,
                n: w_gate.out_dim as u32,
                k: w_gate.in_dim as u32,
            },
        );
    } else {
        let (grid_x, tg_x) = if pipes.is_metal4 {
            ((w_gate.out_dim as u32).div_ceil(16), 256)
        } else {
            ((w_gate.out_dim as u32).div_ceil(32), 128)
        };
        metal_dispatch(
            cmd,
            &nvfp4.gemm_nvfp4_gate_up_swiglu,
            [grid_x, (m as u32).div_ceil(16), 1],
            [tg_x, 1, 1],
            &[
                (x, 0),
                (&w_gate.w_u8, 0),
                (&w_gate.sc_u8, 0),
                (&w_up.w_u8, 0),
                (&w_up.sc_u8, 0),
                (y, 0),
            ],
            &GemmGateUpParams {
                gs2_gate: w_gate.gs2,
                gs2_up: w_up.gs2,
                m: m as u32,
                n: w_gate.out_dim as u32,
                k: w_gate.in_dim as u32,
            },
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "standard GEMM (x, w, y, m, n, k) parameters"
)]
fn dispatch_bf16_gemm(
    cmd: &mut MetalCmdEncoder,
    pipes: &GenericMetalPipelines,
    x: &MetalBuffer,
    w: &MetalBuffer,
    y: &MetalBuffer,
    m: usize,
    n: usize,
    k: usize,
) {
    let gemm_bf16 = pipes
        .gemm_bf16
        .as_ref()
        .expect("BF16 canonical GEMM pipeline compiled for BF16 weights");
    let (grid_x, grid_y) = if m == 1 {
        ((n as u32).div_ceil(4), 1)
    } else {
        ((n as u32).div_ceil(32), (m as u32).div_ceil(16))
    };
    metal_dispatch(
        cmd,
        gemm_bf16,
        [grid_x, grid_y, 1],
        [128, 1, 1],
        &[(x, 0), (w, 0), (y, 0)],
        &GemmBf16Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
        },
    );
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormParams {
    eps: f32,
    dim: u32,
    rows: u32,
    plus_one: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemvNvfp4Params {
    gs2: f32,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmNvfp4Params {
    gs2: f32,
    m: u32,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemvGateUpParams {
    gs2_gate: f32,
    gs2_up: f32,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmGateUpParams {
    gs2_gate: f32,
    gs2_up: f32,
    m: u32,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmBf16Params {
    m: u32,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LmHeadParams {
    gs2: f32,
    out_mul: f32,
    softcap: f32,
    m: u32,
    vocab: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QkNormRopeKvBf16Params {
    pos0: u32,
    n_toks: u32,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    eps: f32,
    rope_theta: f32,
    use_rope: u32,
    kv_cap: u32,
    is_ring: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DflashQkNormRopeKvParams {
    pos0: u32,
    n_toks: u32,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    eps: f32,
    rope_theta: f32,
    kv_cap: u32,
    do_q: u32,
    write_kv: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GqaAttnBf16Params {
    pos0: u32,
    n_toks: u32,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    scale: f32,
    window: u32,
    kv_cap: u32,
    is_ring: u32,
    use_gate: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ElemParams {
    n_elems: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ArgmaxParams {
    n_rows: u32,
    vocab: u32,
}

fn metal_dispatch<P: Copy>(
    cmd: &mut MetalCmdEncoder,
    pipe: &MetalPipeline,
    grid: [u32; 3],
    tg: [u32; 3],
    bufs: &[(&MetalBuffer, u64)],
    params: &P,
) {
    cmd.dispatch(
        pipe,
        (grid[0], grid[1], grid[2]),
        (tg[0], tg[1], tg[2]),
        bufs,
        Some(params),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_metal_pipelines_compile_minimal_for_llama3_gemma3_qwen3() {
        let dev = MetalDevice::system_default().expect("macOS Metal device");
        let models = [
            (
                "llama3",
                r#"{
                    "model_type": "llama",
                    "hidden_size": 4096,
                    "intermediate_size": 14336,
                    "num_hidden_layers": 32,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 8,
                    "vocab_size": 128256,
                    "rms_norm_eps": 1e-5,
                    "rope_theta": 500000.0
                }"#,
            ),
            (
                "gemma3",
                r#"{
                    "model_type": "gemma3_text",
                    "hidden_size": 2560,
                    "intermediate_size": 10240,
                    "num_hidden_layers": 34,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 4,
                    "head_dim": 256,
                    "vocab_size": 262208,
                    "sliding_window": 1024,
                    "sliding_window_pattern": 6
                }"#,
            ),
            (
                "qwen3",
                r#"{
                    "model_type": "qwen3",
                    "hidden_size": 4096,
                    "intermediate_size": 12288,
                    "num_hidden_layers": 36,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "vocab_size": 151936
                }"#,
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
            assert!(bf16_pipes.dflash_qk_norm_rope_kv.is_none());
        }

        // Also compile one NVFP4 W4A16 canonical bundle end-to-end on Apple Silicon Metal.
        let llama = DecoderArchSpec::from_hf_config_str(models[0].1).unwrap();
        let nvfp4_spec = canonical_bundle_spec_for_generic_decoder(&llama, true, false);
        assert_eq!(nvfp4_spec.selected_kernel_names().len(), 17);
        let nvfp4_pipes = GenericMetalPipelines::compile(&dev, &nvfp4_spec)
            .expect("compile Llama 3 NVFP4 canonical MSL");
        assert!(nvfp4_pipes.nvfp4.is_some());
        assert!(nvfp4_pipes.gemm_bf16.is_none());
        assert!(nvfp4_pipes.dflash_qk_norm_rope_kv.is_none());
    }
}
