//! Live NVIDIA CUDA [`DecoderBackend`] for [`GenericDecoderEngine`].
//!
//! Runs any dense GQA/MHA [`DecoderArchSpec`] checkpoint (Llama 3, Qwen 2/3, Gemma 2/3,
//! Mistral, Muse Glimmer) in either `W4A16_NVFP4` or `BF16` weights on NVIDIA GPUs using
//! Laminar-emitted CUDA kernels.

use std::{path::Path, sync::Arc, time::Instant};

use anyhow::{Context as _, Result, bail, ensure};
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr as _, LaunchConfig,
};
use siphon::{DecoderArchSpec, FfnSpec, MixerSpec, PosEncSpec, QkNormSpec, WeightNameScheme};
use siphon_kernels::{
    CanonicalBundleSpec, CanonicalWeightPrecision, KernelJitCache,
    canonical_bundle_spec_for_generic_decoder,
};

use crate::{
    decoder_engine::{
        DEFAULT_DECODER_PREFILL_CHUNK, DecoderBackend, DecoderKvMode, GenericDecoderEngine,
        MAX_DECODER_LOGIT_ROWS, apply_rope_and_kv_append_host, bf16_logits_to_f32_host,
        detect_loaded_weight_precisions, norm_plus_one_flag, run_gqa_attn_host,
    },
    gpu::{Gpu, KernelArgs, load_module},
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{
        DeviceBuffer as _, GenericLayerWeights, LayerKvCache, LinearWeight, Nvfp4Linear,
    },
    weight_loader::{
        HostEmbedTable, ShardIndex, load_bf16_vec, load_target_layer_weights, load_weight_matrix,
    },
};

/// Maximum concurrent request slots supported by [`CudaDecoderBackend`].
pub const MAX_GENERIC_CUDA_BATCH: usize = MAX_DECODER_LOGIT_ROWS;

struct Nvfp4CudaKernels {
    gemv_nvfp4: CudaFunction,
    gemm_nvfp4: CudaFunction,
    gemm_nvfp4_prefill: CudaFunction,
    gemv_nvfp4_gate_up_swiglu: CudaFunction,
    gemm_nvfp4_gate_up_swiglu: CudaFunction,
    gemm_nvfp4_prefill_gate_up_swiglu: CudaFunction,
    lm_head_nvfp4: CudaFunction,
}

struct GenericCudaKernels {
    _module: Arc<CudaModule>,
    rmsnorm_bf16: CudaFunction,
    nvfp4: Option<Nvfp4CudaKernels>,
    gemm_bf16: Option<CudaFunction>,
    qk_norm_rope_kv_bf16: CudaFunction,
    dflash_qk_norm_rope_kv: Option<CudaFunction>,
    gqa_attn_bf16: CudaFunction,
    swiglu_bf16: CudaFunction,
    add_inplace_bf16: CudaFunction,
    argmax_f32: CudaFunction,
}

impl GenericCudaKernels {
    fn load(module: Arc<CudaModule>, bundle_spec: &CanonicalBundleSpec) -> Result<Self> {
        let f = |name: &str| {
            module
                .load_function(name)
                .with_context(|| format!("loading canonical CUDA kernel `{name}`"))
        };
        let has_nvfp4 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A16);
        let has_bf16 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Bf16);
        let nvfp4 = if has_nvfp4 {
            Some(Nvfp4CudaKernels {
                gemv_nvfp4: f("laminar_gemv_nvfp4_bf16")?,
                gemm_nvfp4: f("laminar_gemm_nvfp4_bf16")?,
                gemm_nvfp4_prefill: f("laminar_gemm_nvfp4_prefill_bf16")?,
                gemv_nvfp4_gate_up_swiglu: f("laminar_gemv_nvfp4_gate_up_swiglu_bf16")?,
                gemm_nvfp4_gate_up_swiglu: f("laminar_gemm_nvfp4_gate_up_swiglu_bf16")?,
                gemm_nvfp4_prefill_gate_up_swiglu: f(
                    "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
                )?,
                lm_head_nvfp4: f("laminar_lm_head_nvfp4_f32")?,
            })
        } else {
            None
        };
        let gemm_bf16 = if has_bf16 {
            Some(f("laminar_gemm_bf16")?)
        } else {
            None
        };
        let dflash_qk_norm_rope_kv = if bundle_spec.include_dflash {
            Some(f("laminar_dflash_qk_norm_rope_kv_append")?)
        } else {
            None
        };
        Ok(Self {
            rmsnorm_bf16: f("laminar_rmsnorm_bf16")?,
            nvfp4,
            gemm_bf16,
            qk_norm_rope_kv_bf16: f("laminar_qk_norm_rope_kv_append_bf16")?,
            dflash_qk_norm_rope_kv,
            gqa_attn_bf16: f("laminar_gqa_attn_bf16")?,
            swiglu_bf16: f("laminar_swiglu_bf16")?,
            add_inplace_bf16: f("laminar_add_inplace_bf16")?,
            argmax_f32: f("laminar_argmax_f32")?,
            _module: module,
        })
    }
}

/// Live NVIDIA CUDA backend for [`GenericDecoderEngine`].
pub struct CudaDecoderBackend {
    gpu: Gpu,
    spec: DecoderArchSpec,
    kernels: GenericCudaKernels,
    embed_tokens: HostEmbedTable,
    layers: Vec<GenericLayerWeights<CudaSlice<u8>>>,
    final_norm: CudaSlice<u8>,
    lm_head: LinearWeight<CudaSlice<u8>>,
    total_weight_bytes: usize,
    capacity: usize,
    swa_ring_cap: usize,
    swa_slot_bytes: usize,
    kv_caches: Vec<LayerKvCache<CudaSlice<u8>>>,
    embed_staging: Vec<u8>,
    residual: CudaSlice<u8>,
    normed: CudaSlice<u8>,
    q_buf: CudaSlice<u8>,
    k_buf: CudaSlice<u8>,
    v_buf: CudaSlice<u8>,
    gate_buf: CudaSlice<u8>,
    attn_out: CudaSlice<u8>,
    sub_out: CudaSlice<u8>,
    mlp_gate_buf: CudaSlice<u8>,
    mlp_up_buf: CudaSlice<u8>,
    mlp_act: CudaSlice<u8>,
    logits_bf16: CudaSlice<u8>,
    logits_f32: CudaSlice<f32>,
    argmax_ids: CudaSlice<u32>,
    host_logits_f32: Vec<f32>,
    host_argmax_ids: Vec<u32>,
    host_logits_valid: bool,
}

/// Complete NVIDIA CUDA runtime for any dense [`DecoderArchSpec`] checkpoint.
pub type GenericCudaDecoderModel = GenericDecoderEngine<CudaDecoderBackend>;

impl GenericCudaDecoderModel {
    /// Auto-detects `config.json`, loads weights (`NVFP4` or `BF16`), allocates KV caches, and
    /// constructs a ready-to-run [`GenericCudaDecoderModel`].
    pub fn load(model_dir: impl AsRef<Path>, capacity: usize, max_batch: usize) -> Result<Self> {
        let max_batch = max_batch.clamp(1, MAX_GENERIC_CUDA_BATCH);
        let backend = CudaDecoderBackend::load(model_dir.as_ref(), capacity, max_batch)?;
        let cap = backend.capacity;
        Self::from_backend(backend, cap, max_batch, DEFAULT_DECODER_PREFILL_CHUNK)
    }
}

impl CudaDecoderBackend {
    /// Loads a dense Hugging Face checkpoint onto NVIDIA CUDA driven by `config.json`.
    #[expect(
        clippy::too_many_lines,
        reason = "loads DecoderArchSpec, CUDA kernels, weights, KV caches, and scratch buffers"
    )]
    pub fn load(model_dir: &Path, capacity: usize, max_batch: usize) -> Result<Self> {
        let t0 = Instant::now();
        let spec = DecoderArchSpec::from_hf_config_json(model_dir)?;
        ensure!(
            spec.is_dense_gqa(),
            "GenericDecoderEngine requires a dense GQA architecture, got `{}`",
            spec.arch_name
        );

        let gpu = Gpu::new(0)?;
        let stream = gpu.stream();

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
            layers.push(load_target_layer_weights(
                &index, stream, &spec, &scheme, l,
            )?);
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
        let final_norm = load_bf16_vec(&index, stream, &scheme.final_norm_name(), h)?;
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
        let lm_head = load_weight_matrix(&index, stream, &lm_head_base, spec.vocab, h)?;
        stream.synchronize()?;

        let (has_nvfp4, has_bf16) = detect_loaded_weight_precisions(&layers, &lm_head);
        let bundle_spec = canonical_bundle_spec_for_generic_decoder(&spec, has_nvfp4, has_bf16);
        let kernel_count = bundle_spec.selected_kernel_names().len();
        let target = gpu.arch_caps().to_engine_target();
        let stem = format!("laminar_decoder_{}", spec.arch_name);
        let cache = KernelJitCache::default_root();
        let artifact = cache.compile_canonical_cuda_bundle(&target, &stem, &bundle_spec)?;
        let cubin_bytes = std::fs::read(&artifact.artifact_path).with_context(|| {
            format!(
                "reading canonical CUDA cubin {}",
                artifact.artifact_path.display()
            )
        })?;
        let module = load_module(gpu.context(), &stem, &cubin_bytes)?;
        let kernels = GenericCudaKernels::load(module, &bundle_spec)?;

        let total_weight_bytes = layers
            .iter()
            .map(GenericLayerWeights::byte_len)
            .sum::<usize>()
            + final_norm.byte_len()
            + lm_head.byte_len();

        let cap = capacity.max(max_window.max(64));
        let swa_ring_cap = if max_window > 0 { max_window + 32 } else { 0 };
        let swa_slot_bytes = swa_ring_cap * max_kv_w * 2;
        let max_batch = max_batch.clamp(1, MAX_GENERIC_CUDA_BATCH);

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
                    k: stream.alloc_zeros::<u8>(bytes)?,
                    v: stream.alloc_zeros::<u8>(bytes)?,
                });
            } else {
                let bytes = cap * kv_w * 2;
                kv_caches.push(LayerKvCache::GlobalBf16 {
                    k: stream.alloc_zeros::<u8>(bytes)?,
                    v: stream.alloc_zeros::<u8>(bytes)?,
                });
            }
        }

        let max_chunk = DEFAULT_DECODER_PREFILL_CHUNK;
        let logit_rows = MAX_DECODER_LOGIT_ROWS.min(max_chunk);
        let need_bf16_logits = matches!(lm_head, LinearWeight::Bf16 { .. });
        let logits_bf16_bytes = if need_bf16_logits {
            logit_rows * spec.vocab * 2
        } else {
            16
        };

        eprintln!(
            "[generic-cuda] loaded {} ({} layers, {} canonical laminar_* kernels, {:.2} GiB VRAM weights, {:.1} MiB host embed) in {:.2}s",
            spec.arch_name,
            spec.layers.len(),
            kernel_count,
            total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            embed_tokens.host_byte_len() as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );

        Ok(Self {
            embed_staging: vec![0u8; max_chunk * h * 2],
            residual: stream.alloc_zeros::<u8>(max_chunk * h * 2)?,
            normed: stream.alloc_zeros::<u8>(max_chunk * h * 2)?,
            q_buf: stream.alloc_zeros::<u8>(max_chunk * max_q_w * 2)?,
            k_buf: stream.alloc_zeros::<u8>(max_chunk * max_kv_w * 2)?,
            v_buf: stream.alloc_zeros::<u8>(max_chunk * max_kv_w * 2)?,
            gate_buf: stream.alloc_zeros::<u8>(max_chunk * max_q_w * 2)?,
            attn_out: stream.alloc_zeros::<u8>(max_chunk * max_q_w * 2)?,
            sub_out: stream.alloc_zeros::<u8>(max_chunk * h * 2)?,
            mlp_gate_buf: stream.alloc_zeros::<u8>(max_chunk * max_inter * 2)?,
            mlp_up_buf: stream.alloc_zeros::<u8>(max_chunk * max_inter * 2)?,
            mlp_act: stream.alloc_zeros::<u8>(max_chunk * max_inter * 2)?,
            logits_bf16: stream.alloc_zeros::<u8>(logits_bf16_bytes)?,
            logits_f32: stream.alloc_zeros::<f32>(logit_rows * spec.vocab)?,
            argmax_ids: stream.alloc_zeros::<u32>(logit_rows)?,
            host_logits_f32: vec![0.0_f32; logit_rows * spec.vocab],
            host_argmax_ids: vec![0u32; logit_rows],
            host_logits_valid: false,
            gpu,
            spec,
            kernels,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            total_weight_bytes,
            capacity: cap,
            swa_ring_cap,
            swa_slot_bytes,
            kv_caches,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "executes one full CUDA forward chunk across all layers for any dense DecoderArchSpec"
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
        let stream = self.gpu.stream();
        self.host_logits_valid = false;

        // 1. Host embedding gather + H2D upload into `residual`.
        let emb_bytes = n_toks * h * 2;
        self.embed_tokens.gather_rows_to_bf16_bytes(
            tokens,
            self.spec.embed.norm,
            self.spec.embed.scale,
            &mut self.embed_staging[..emb_bytes],
        )?;
        stream.memcpy_htod(
            &self.embed_staging[..emb_bytes],
            &mut self.residual.slice_mut(0..emb_bytes),
        )?;

        let slot_slices: Vec<(usize, usize, usize, usize, usize)> = match kv_mode {
            DecoderKvMode::SingleSlot {
                slot,
                pos0,
                global_base,
                global_limit,
            } => vec![(slot, pos0, global_base, global_limit, 0)],
            DecoderKvMode::BatchedSlots {
                slots,
                positions,
                global_bases,
                global_limits,
            } => slots
                .iter()
                .enumerate()
                .map(|(i, &s)| (s, positions[i], global_bases[i], global_limits[i], i))
                .collect(),
        };
        let rows_per_slice = match kv_mode {
            DecoderKvMode::SingleSlot { .. } => n_toks,
            DecoderKvMode::BatchedSlots { .. } => 1,
        };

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

            launch_rmsnorm(
                stream,
                &self.kernels.rmsnorm_bf16,
                self.residual.device_ptr(stream).0,
                lw.input_norm.device_ptr(stream).0,
                self.normed.device_ptr(stream).0,
                pre_mixer.eps,
                h as u32,
                n_toks as u32,
                norm_plus_one_flag(pre_mixer.kind),
            )?;
            launch_linear(
                stream,
                &self.kernels,
                self.normed.device_ptr(stream).0,
                &lw.q_proj,
                self.q_buf.device_ptr(stream).0,
                n_toks,
            )?;
            launch_linear(
                stream,
                &self.kernels,
                self.normed.device_ptr(stream).0,
                &lw.k_proj,
                self.k_buf.device_ptr(stream).0,
                n_toks,
            )?;
            launch_linear(
                stream,
                &self.kernels,
                self.normed.device_ptr(stream).0,
                &lw.v_proj,
                self.v_buf.device_ptr(stream).0,
                n_toks,
            )?;
            if let Some(ref gp) = lw.attn_gate_proj {
                launch_linear(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    gp,
                    self.gate_buf.device_ptr(stream).0,
                    n_toks,
                )?;
            }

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
                    QkNormSpec::RmsNorm { .. } => self.kernels.dflash_qk_norm_rope_kv.is_some(),
                    _ => false,
                }
                && (matches!(pos_enc, PosEncSpec::None) || full_rope);

            for &(slot, pos0, global_base, global_limit, row_idx) in &slot_slices {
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
                    let (use_rope, rope_theta) = match *pos_enc {
                        PosEncSpec::Rope { theta, .. } => (1u32, theta as f32),
                        _ => (0u32, 10_000.0_f32),
                    };
                    match qk_norm {
                        QkNormSpec::Weightless { eps, .. } => {
                            let mut a = KernelArgs::default();
                            a.arg(self.q_buf.device_ptr(stream).0 + q_off as u64)
                                .arg(self.k_buf.device_ptr(stream).0 + kv_off as u64)
                                .arg(self.v_buf.device_ptr(stream).0 + kv_off as u64)
                                .arg(kv_k.device_ptr(stream).0 + kv_base_bytes as u64)
                                .arg(kv_v.device_ptr(stream).0 + kv_base_bytes as u64)
                                .arg(pos0 as u32)
                                .arg(rows_per_slice as u32)
                                .arg(n_q as u32)
                                .arg(n_kv as u32)
                                .arg(head_dim as u32)
                                .arg(eps)
                                .arg(rope_theta)
                                .arg(use_rope)
                                .arg(kv_cap as u32)
                                .arg(u32::from(is_ring));
                            // SAFETY: matches `laminar_qk_norm_rope_kv_append_bf16`.
                            unsafe {
                                a.launch(
                                    stream,
                                    &self.kernels.qk_norm_rope_kv_bf16,
                                    lcfg(
                                        ((n_q + n_kv) as u32, rows_per_slice as u32, 1),
                                        (64, 1, 1),
                                    ),
                                )?;
                            }
                        }
                        QkNormSpec::RmsNorm { eps, .. } => {
                            let qnw = lw.q_norm.as_ref().expect("q_norm loaded");
                            let knw = lw.k_norm.as_ref().expect("k_norm loaded");
                            let func = self
                                .kernels
                                .dflash_qk_norm_rope_kv
                                .as_ref()
                                .expect("guarded by use_gpu_qk");
                            let mut a = KernelArgs::default();
                            a.arg(self.q_buf.device_ptr(stream).0 + q_off as u64)
                                .arg(self.k_buf.device_ptr(stream).0 + kv_off as u64)
                                .arg(self.v_buf.device_ptr(stream).0 + kv_off as u64)
                                .arg(qnw.device_ptr(stream).0)
                                .arg(knw.device_ptr(stream).0)
                                .arg(kv_k.device_ptr(stream).0 + kv_base_bytes as u64)
                                .arg(kv_v.device_ptr(stream).0 + kv_base_bytes as u64)
                                .arg(pos0 as u32)
                                .arg(rows_per_slice as u32)
                                .arg(n_q as u32)
                                .arg(n_kv as u32)
                                .arg(head_dim as u32)
                                .arg(eps)
                                .arg(rope_theta)
                                .arg(kv_cap as u32)
                                .arg(1u32)
                                .arg(1u32);
                            // SAFETY: matches `laminar_dflash_qk_norm_rope_kv_append`.
                            unsafe {
                                a.launch(
                                    stream,
                                    func,
                                    lcfg(
                                        ((n_q + n_kv) as u32, rows_per_slice as u32, 1),
                                        (64, 1, 1),
                                    ),
                                )?;
                            }
                        }
                        _ => unreachable!("guarded by use_gpu_qk"),
                    }
                    launch_gqa_attn_bf16(
                        stream,
                        &self.kernels.gqa_attn_bf16,
                        self.q_buf.device_ptr(stream).0 + q_off as u64,
                        kv_k.device_ptr(stream).0 + kv_base_bytes as u64,
                        kv_v.device_ptr(stream).0 + kv_base_bytes as u64,
                        self.gate_buf.device_ptr(stream).0 + q_off as u64,
                        self.attn_out.device_ptr(stream).0 + q_off as u64,
                        pos0,
                        rows_per_slice,
                        n_q,
                        n_kv,
                        head_dim,
                        attn_scale,
                        window.unwrap_or(0),
                        kv_cap,
                        is_ring,
                        output_gate,
                    )?;
                } else {
                    let q_bytes_len = rows_per_slice * q_w * 2;
                    let kv_bytes_len = rows_per_slice * kv_w * 2;
                    let mut h_q = vec![0u8; q_bytes_len];
                    let mut h_k = vec![0u8; kv_bytes_len];
                    let mut h_v = vec![0u8; kv_bytes_len];
                    let mut h_kv_k = vec![0u8; kv_span_bytes];
                    let mut h_kv_v = vec![0u8; kv_span_bytes];
                    stream.memcpy_dtoh(&self.q_buf.slice(q_off..q_off + q_bytes_len), &mut h_q)?;
                    stream
                        .memcpy_dtoh(&self.k_buf.slice(kv_off..kv_off + kv_bytes_len), &mut h_k)?;
                    stream
                        .memcpy_dtoh(&self.v_buf.slice(kv_off..kv_off + kv_bytes_len), &mut h_v)?;
                    stream.memcpy_dtoh(
                        &kv_k.slice(kv_base_bytes..kv_base_bytes + kv_span_bytes),
                        &mut h_kv_k,
                    )?;
                    stream.memcpy_dtoh(
                        &kv_v.slice(kv_base_bytes..kv_base_bytes + kv_span_bytes),
                        &mut h_kv_v,
                    )?;

                    let qnw_host = match &lw.q_norm {
                        Some(buf) => Some(stream.clone_dtoh(buf)?),
                        None => None,
                    };
                    let knw_host = match &lw.k_norm {
                        Some(buf) => Some(stream.clone_dtoh(buf)?),
                        None => None,
                    };

                    apply_rope_and_kv_append_host(
                        &mut h_q,
                        &mut h_k,
                        &h_v,
                        &mut h_kv_k,
                        &mut h_kv_v,
                        pos0,
                        rows_per_slice,
                        n_q,
                        n_kv,
                        head_dim,
                        qk_norm,
                        qnw_host.as_deref(),
                        knw_host.as_deref(),
                        pos_enc,
                        kv_cap,
                        is_ring,
                    );
                    stream
                        .memcpy_htod(&h_q, &mut self.q_buf.slice_mut(q_off..q_off + q_bytes_len))?;
                    stream.memcpy_htod(
                        &h_kv_k,
                        &mut kv_k.slice_mut(kv_base_bytes..kv_base_bytes + kv_span_bytes),
                    )?;
                    stream.memcpy_htod(
                        &h_kv_v,
                        &mut kv_v.slice_mut(kv_base_bytes..kv_base_bytes + kv_span_bytes),
                    )?;

                    if use_gpu_attn {
                        launch_gqa_attn_bf16(
                            stream,
                            &self.kernels.gqa_attn_bf16,
                            self.q_buf.device_ptr(stream).0 + q_off as u64,
                            kv_k.device_ptr(stream).0 + kv_base_bytes as u64,
                            kv_v.device_ptr(stream).0 + kv_base_bytes as u64,
                            self.gate_buf.device_ptr(stream).0 + q_off as u64,
                            self.attn_out.device_ptr(stream).0 + q_off as u64,
                            pos0,
                            rows_per_slice,
                            n_q,
                            n_kv,
                            head_dim,
                            attn_scale,
                            window.unwrap_or(0),
                            kv_cap,
                            is_ring,
                            output_gate,
                        )?;
                    } else {
                        let h_gate = if output_gate {
                            let mut g = vec![0u8; q_bytes_len];
                            stream.memcpy_dtoh(
                                &self.gate_buf.slice(q_off..q_off + q_bytes_len),
                                &mut g,
                            )?;
                            Some(g)
                        } else {
                            None
                        };
                        let mut h_out = vec![0u8; q_bytes_len];
                        run_gqa_attn_host(
                            &h_q,
                            &h_kv_k,
                            &h_kv_v,
                            h_gate.as_deref(),
                            &mut h_out,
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
                        stream.memcpy_htod(
                            &h_out,
                            &mut self.attn_out.slice_mut(q_off..q_off + q_bytes_len),
                        )?;
                    }
                }
            }

            // O proj + optional post-attn norm + residual add.
            launch_linear(
                stream,
                &self.kernels,
                self.attn_out.device_ptr(stream).0,
                &lw.o_proj,
                self.sub_out.device_ptr(stream).0,
                n_toks,
            )?;
            let n_elems_h = (n_toks * h) as u32;
            if let Some(post_attn_spec) = lspec.post_mixer_norm {
                launch_rmsnorm(
                    stream,
                    &self.kernels.rmsnorm_bf16,
                    self.sub_out.device_ptr(stream).0,
                    lw.post_attn_norm.device_ptr(stream).0,
                    self.normed.device_ptr(stream).0,
                    post_attn_spec.eps,
                    h as u32,
                    n_toks as u32,
                    norm_plus_one_flag(post_attn_spec.kind),
                )?;
                launch_add_inplace(
                    stream,
                    &self.kernels.add_inplace_bf16,
                    self.residual.device_ptr(stream).0,
                    self.normed.device_ptr(stream).0,
                    n_elems_h,
                )?;
            } else {
                launch_add_inplace(
                    stream,
                    &self.kernels.add_inplace_bf16,
                    self.residual.device_ptr(stream).0,
                    self.sub_out.device_ptr(stream).0,
                    n_elems_h,
                )?;
            }

            // Pre-FFN RMSNorm + SwiGLU MLP + residual add.
            let pre_ffn_spec = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
            let pre_ffn_w = lw.pre_ffn_norm.as_ref().unwrap_or(&lw.post_attn_norm);
            launch_rmsnorm(
                stream,
                &self.kernels.rmsnorm_bf16,
                self.residual.device_ptr(stream).0,
                pre_ffn_w.device_ptr(stream).0,
                self.normed.device_ptr(stream).0,
                pre_ffn_spec.eps,
                h as u32,
                n_toks as u32,
                norm_plus_one_flag(pre_ffn_spec.kind),
            )?;

            let Some(FfnSpec::DenseSwiGlu { intermediate_size }) = lspec.ffn else {
                unreachable!("validated dense SwiGLU");
            };
            if let (Some(LinearWeight::Nvfp4(gp)), LinearWeight::Nvfp4(up)) =
                (lw.mlp_gate.as_ref(), &lw.mlp_up)
            {
                launch_nvfp4_gate_up_swiglu(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    gp,
                    up,
                    self.mlp_act.device_ptr(stream).0,
                    n_toks,
                )?;
            } else {
                let mlp_gate = lw
                    .mlp_gate
                    .as_ref()
                    .context("DenseSwiGlu requires mlp_gate weight")?;
                launch_linear(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    mlp_gate,
                    self.mlp_gate_buf.device_ptr(stream).0,
                    n_toks,
                )?;
                launch_linear(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    &lw.mlp_up,
                    self.mlp_up_buf.device_ptr(stream).0,
                    n_toks,
                )?;
                let n_inter = (n_toks * intermediate_size) as u32;
                let mut sw = KernelArgs::default();
                sw.arg(self.mlp_gate_buf.device_ptr(stream).0)
                    .arg(self.mlp_up_buf.device_ptr(stream).0)
                    .arg(self.mlp_act.device_ptr(stream).0)
                    .arg(n_inter);
                // SAFETY: matches `laminar_swiglu_bf16`.
                unsafe {
                    sw.launch(
                        stream,
                        &self.kernels.swiglu_bf16,
                        lcfg((n_inter.div_ceil(256), 1, 1), (256, 1, 1)),
                    )?;
                }
            }
            launch_linear(
                stream,
                &self.kernels,
                self.mlp_act.device_ptr(stream).0,
                &lw.mlp_down,
                self.sub_out.device_ptr(stream).0,
                n_toks,
            )?;

            if let (Some(post_ffn_spec), Some(post_ffn_w)) =
                (lspec.post_ffn_norm, lw.post_ffn_norm.as_ref())
            {
                launch_rmsnorm(
                    stream,
                    &self.kernels.rmsnorm_bf16,
                    self.sub_out.device_ptr(stream).0,
                    post_ffn_w.device_ptr(stream).0,
                    self.normed.device_ptr(stream).0,
                    post_ffn_spec.eps,
                    h as u32,
                    n_toks as u32,
                    norm_plus_one_flag(post_ffn_spec.kind),
                )?;
                launch_add_inplace(
                    stream,
                    &self.kernels.add_inplace_bf16,
                    self.residual.device_ptr(stream).0,
                    self.normed.device_ptr(stream).0,
                    n_elems_h,
                )?;
            } else {
                launch_add_inplace(
                    stream,
                    &self.kernels.add_inplace_bf16,
                    self.residual.device_ptr(stream).0,
                    self.sub_out.device_ptr(stream).0,
                    n_elems_h,
                )?;
            }
        }

        if compute_logits {
            let (rows, row_byte_off) = if all_rows_logits {
                (n_toks, 0u64)
            } else {
                (1usize, ((n_toks - 1) * h * 2) as u64)
            };
            launch_rmsnorm(
                stream,
                &self.kernels.rmsnorm_bf16,
                self.residual.device_ptr(stream).0 + row_byte_off,
                self.final_norm.device_ptr(stream).0,
                self.normed.device_ptr(stream).0,
                self.spec.final_norm.eps,
                h as u32,
                rows as u32,
                norm_plus_one_flag(self.spec.final_norm.kind),
            )?;

            match &self.lm_head {
                LinearWeight::Nvfp4(lm) => {
                    let nvfp4 = self
                        .kernels
                        .nvfp4
                        .as_ref()
                        .context("NVFP4 lm_head requires NVFP4 canonical kernels")?;
                    let (grid_x, grid_y, block_x) = if rows == 1 {
                        ((vocab as u32).div_ceil(8), 1, 128)
                    } else {
                        ((vocab as u32).div_ceil(16), (rows as u32).div_ceil(16), 64)
                    };
                    let mut a = KernelArgs::default();
                    a.arg(self.normed.device_ptr(stream).0)
                        .arg(lm.w_u8.device_ptr(stream).0)
                        .arg(lm.sc_u8.device_ptr(stream).0)
                        .arg(self.logits_f32.device_ptr(stream).0)
                        .arg(lm.gs2)
                        .arg(self.spec.lm_head.output_multiplier)
                        .arg(self.spec.lm_head.logit_softcap.unwrap_or(0.0))
                        .arg(rows as u32)
                        .arg(vocab as u32)
                        .arg(h as u32);
                    // SAFETY: matches `laminar_lm_head_nvfp4_f32`.
                    unsafe {
                        a.launch(
                            stream,
                            &nvfp4.lm_head_nvfp4,
                            lcfg((grid_x, grid_y, 1), (block_x, 1, 1)),
                        )?;
                    }
                    if run_argmax {
                        let mut am = KernelArgs::default();
                        am.arg(self.logits_f32.device_ptr(stream).0)
                            .arg(self.argmax_ids.device_ptr(stream).0)
                            .arg(rows as u32)
                            .arg(vocab as u32);
                        // SAFETY: matches `laminar_argmax_f32`.
                        unsafe {
                            am.launch(
                                stream,
                                &self.kernels.argmax_f32,
                                lcfg((rows as u32, 1, 1), (256, 1, 1)),
                            )?;
                        }
                    }
                }
                LinearWeight::Bf16 { w, out_dim, in_dim } => {
                    let gemm_bf16 = self
                        .kernels
                        .gemm_bf16
                        .as_ref()
                        .context("BF16 lm_head requires BF16 canonical GEMM kernel")?;
                    launch_bf16_gemm(
                        stream,
                        gemm_bf16,
                        self.normed.device_ptr(stream).0,
                        w.device_ptr(stream).0,
                        self.logits_bf16.device_ptr(stream).0,
                        rows,
                        *out_dim,
                        *in_dim,
                    )?;
                    let mut raw_bf16 = vec![0u8; rows * vocab * 2];
                    stream
                        .memcpy_dtoh(&self.logits_bf16.slice(0..rows * vocab * 2), &mut raw_bf16)?;
                    let am = run_argmax.then(|| &mut self.host_argmax_ids[..rows]);
                    bf16_logits_to_f32_host(
                        &raw_bf16,
                        rows,
                        vocab,
                        self.spec.lm_head.output_multiplier,
                        self.spec.lm_head.logit_softcap,
                        &mut self.host_logits_f32[..rows * vocab],
                        am,
                    );
                    self.host_logits_valid = true;
                }
                other => bail!("unsupported lm_head format {:?}", other.format()),
            }
        }

        Ok(())
    }
}

impl DecoderBackend for CudaDecoderBackend {
    fn backend_name(&self) -> &'static str {
        "generic_decoder_cuda"
    }

    fn device_name(&self) -> String {
        self.gpu
            .context()
            .name()
            .unwrap_or_else(|_| "CUDA GPU".to_owned())
    }

    fn arch_spec(&self) -> &DecoderArchSpec {
        &self.spec
    }

    fn total_weight_bytes(&self) -> usize {
        self.total_weight_bytes
    }

    fn max_batch_limit(&self) -> usize {
        MAX_GENERIC_CUDA_BATCH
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
        let count = rows * self.spec.vocab;
        if self.host_logits_valid {
            return Ok(self.host_logits_f32[..count].to_vec());
        }
        let mut out = vec![0.0_f32; count];
        self.gpu
            .stream()
            .memcpy_dtoh(&self.logits_f32.slice(0..count), &mut out)?;
        Ok(out)
    }

    fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
        if self.host_logits_valid {
            return Ok(self.host_argmax_ids[..rows].to_vec());
        }
        let mut out = vec![0u32; rows];
        self.gpu
            .stream()
            .memcpy_dtoh(&self.argmax_ids.slice(0..rows), &mut out)?;
        Ok(out)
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
        let stream = self.gpu.stream();
        let mut idx = 0usize;
        for cache in &self.kv_caches {
            if let LayerKvCache::SwaBf16 { k, v } = cache {
                stream.memcpy_dtoh(&k.slice(swa_off..swa_end), &mut snap.swa_k[idx])?;
                stream.memcpy_dtoh(&v.slice(swa_off..swa_end), &mut snap.swa_v[idx])?;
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
        let stream = self.gpu.stream();
        let mut idx = 0usize;
        for cache in &mut self.kv_caches {
            if let LayerKvCache::SwaBf16 { k, v } = cache {
                stream.memcpy_htod(&snap.swa_k[idx], &mut k.slice_mut(swa_off..swa_end))?;
                stream.memcpy_htod(&snap.swa_v[idx], &mut v.slice_mut(swa_off..swa_end))?;
                idx += 1;
            }
        }
        Ok(())
    }
}

const fn lcfg(grid_dim: (u32, u32, u32), block_dim: (u32, u32, u32)) -> LaunchConfig {
    LaunchConfig {
        grid_dim,
        block_dim,
        shared_mem_bytes: 0,
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
fn launch_rmsnorm(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    w: u64,
    y: u64,
    eps: f32,
    dim: u32,
    rows: u32,
    plus_one: u32,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(w)
        .arg(y)
        .arg(eps)
        .arg(dim)
        .arg(rows)
        .arg(plus_one);
    // SAFETY: matches `laminar_rmsnorm_bf16`.
    unsafe { a.launch(stream, func, lcfg((rows, 1, 1), (256, 1, 1))) }
}

fn launch_add_inplace(
    stream: &CudaStream,
    func: &CudaFunction,
    a_ptr: u64,
    b_ptr: u64,
    n_elems: u32,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(a_ptr).arg(b_ptr).arg(n_elems);
    // SAFETY: matches `laminar_add_inplace_bf16`.
    unsafe {
        a.launch(
            stream,
            func,
            lcfg((n_elems.div_ceil(256), 1, 1), (256, 1, 1)),
        )
    }
}

fn launch_linear(
    stream: &CudaStream,
    kernels: &GenericCudaKernels,
    input: u64,
    weight: &LinearWeight<CudaSlice<u8>>,
    output: u64,
    rows: usize,
) -> Result<()> {
    match weight {
        LinearWeight::Nvfp4(linear) => {
            launch_nvfp4_linear(stream, kernels, input, linear, output, rows)
        }
        LinearWeight::Bf16 {
            w: buf,
            out_dim,
            in_dim,
        } => {
            let gemm_bf16 = kernels
                .gemm_bf16
                .as_ref()
                .context("BF16 linear weight requires BF16 canonical GEMM kernel")?;
            launch_bf16_gemm(
                stream,
                gemm_bf16,
                input,
                buf.device_ptr(stream).0,
                output,
                rows,
                *out_dim,
                *in_dim,
            )
        }
        other => bail!(
            "CudaDecoderBackend currently executes NVFP4 and BF16 linear weights, got {:?}",
            other.format()
        ),
    }
}

fn launch_nvfp4_linear(
    stream: &CudaStream,
    kernels: &GenericCudaKernels,
    x: u64,
    w: &Nvfp4Linear<CudaSlice<u8>>,
    y: u64,
    m: usize,
) -> Result<()> {
    let nvfp4 = kernels
        .nvfp4
        .as_ref()
        .context("NVFP4 linear weight requires NVFP4 canonical kernels")?;
    let mut args = KernelArgs::default();
    if m == 1 {
        args.arg(x)
            .arg(w.w_u8.device_ptr(stream).0)
            .arg(w.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w.gs2)
            .arg(w.out_dim as u32)
            .arg(w.in_dim as u32);
        // SAFETY: matches `laminar_gemv_nvfp4_bf16`.
        unsafe {
            args.launch(
                stream,
                &nvfp4.gemv_nvfp4,
                lcfg(((w.out_dim as u32).div_ceil(8), 1, 1), (128, 1, 1)),
            )
        }
    } else if m >= 32 {
        args.arg(x)
            .arg(w.w_u8.device_ptr(stream).0)
            .arg(w.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w.gs2)
            .arg(m as u32)
            .arg(w.out_dim as u32)
            .arg(w.in_dim as u32);
        // SAFETY: matches `laminar_gemm_nvfp4_prefill_bf16`.
        unsafe {
            args.launch(
                stream,
                &nvfp4.gemm_nvfp4_prefill,
                lcfg(
                    ((w.out_dim as u32).div_ceil(64), (m as u32).div_ceil(64), 1),
                    (128, 1, 1),
                ),
            )
        }
    } else {
        args.arg(x)
            .arg(w.w_u8.device_ptr(stream).0)
            .arg(w.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w.gs2)
            .arg(m as u32)
            .arg(w.out_dim as u32)
            .arg(w.in_dim as u32);
        // SAFETY: matches `laminar_gemm_nvfp4_bf16`.
        unsafe {
            args.launch(
                stream,
                &nvfp4.gemm_nvfp4,
                lcfg(
                    ((w.out_dim as u32).div_ceil(16), (m as u32).div_ceil(16), 1),
                    (128, 1, 1),
                ),
            )
        }
    }
}

fn launch_nvfp4_gate_up_swiglu(
    stream: &CudaStream,
    kernels: &GenericCudaKernels,
    x: u64,
    w_gate: &Nvfp4Linear<CudaSlice<u8>>,
    w_up: &Nvfp4Linear<CudaSlice<u8>>,
    y: u64,
    m: usize,
) -> Result<()> {
    let nvfp4 = kernels
        .nvfp4
        .as_ref()
        .context("NVFP4 gate/up SwiGLU requires NVFP4 canonical kernels")?;
    let mut a = KernelArgs::default();
    if m == 1 {
        a.arg(x)
            .arg(w_gate.w_u8.device_ptr(stream).0)
            .arg(w_gate.sc_u8.device_ptr(stream).0)
            .arg(w_up.w_u8.device_ptr(stream).0)
            .arg(w_up.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w_gate.gs2)
            .arg(w_up.gs2)
            .arg(w_gate.out_dim as u32)
            .arg(w_gate.in_dim as u32);
        // SAFETY: matches `laminar_gemv_nvfp4_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &nvfp4.gemv_nvfp4_gate_up_swiglu,
                lcfg(((w_gate.out_dim as u32).div_ceil(4), 1, 1), (128, 1, 1)),
            )
        }
    } else if m >= 32 {
        a.arg(x)
            .arg(w_gate.w_u8.device_ptr(stream).0)
            .arg(w_gate.sc_u8.device_ptr(stream).0)
            .arg(w_up.w_u8.device_ptr(stream).0)
            .arg(w_up.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w_gate.gs2)
            .arg(w_up.gs2)
            .arg(m as u32)
            .arg(w_gate.out_dim as u32)
            .arg(w_gate.in_dim as u32);
        // SAFETY: matches `laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &nvfp4.gemm_nvfp4_prefill_gate_up_swiglu,
                lcfg(
                    (
                        (w_gate.out_dim as u32).div_ceil(64),
                        (m as u32).div_ceil(64),
                        1,
                    ),
                    (256, 1, 1),
                ),
            )
        }
    } else {
        a.arg(x)
            .arg(w_gate.w_u8.device_ptr(stream).0)
            .arg(w_gate.sc_u8.device_ptr(stream).0)
            .arg(w_up.w_u8.device_ptr(stream).0)
            .arg(w_up.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w_gate.gs2)
            .arg(w_up.gs2)
            .arg(m as u32)
            .arg(w_gate.out_dim as u32)
            .arg(w_gate.in_dim as u32);
        // SAFETY: matches `laminar_gemm_nvfp4_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &nvfp4.gemm_nvfp4_gate_up_swiglu,
                lcfg(
                    (
                        (w_gate.out_dim as u32).div_ceil(16),
                        (m as u32).div_ceil(16),
                        1,
                    ),
                    (128, 1, 1),
                ),
            )
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "kernel ABI parameters"
)]
fn launch_bf16_gemm(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    w: u64,
    y: u64,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let (grid_x, grid_y) = if m == 1 {
        ((n as u32).div_ceil(4), 1)
    } else {
        ((n as u32).div_ceil(16), (m as u32).div_ceil(16))
    };
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(w)
        .arg(y)
        .arg(m as u32)
        .arg(n as u32)
        .arg(k as u32);
    // SAFETY: matches `laminar_gemm_bf16`.
    unsafe { a.launch(stream, func, lcfg((grid_x, grid_y, 1), (128, 1, 1))) }
}

#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "GQA attention kernel ABI"
)]
fn launch_gqa_attn_bf16(
    stream: &CudaStream,
    func: &CudaFunction,
    q_ptr: u64,
    kv_k_ptr: u64,
    kv_v_ptr: u64,
    gate_ptr: u64,
    out_ptr: u64,
    pos0: usize,
    n_toks: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f32,
    window: usize,
    kv_cap: usize,
    is_ring: bool,
    output_gate: bool,
) -> Result<()> {
    let mut b = KernelArgs::default();
    b.arg(q_ptr)
        .arg(kv_k_ptr)
        .arg(kv_v_ptr)
        .arg(gate_ptr)
        .arg(out_ptr)
        .arg(pos0 as u32)
        .arg(n_toks as u32)
        .arg(n_q as u32)
        .arg(n_kv as u32)
        .arg(head_dim as u32)
        .arg(scale)
        .arg(window as u32)
        .arg(kv_cap as u32)
        .arg(u32::from(is_ring))
        .arg(u32::from(output_gate));
    // SAFETY: matches `laminar_gqa_attn_bf16`.
    unsafe {
        b.launch(
            stream,
            func,
            lcfg((n_kv as u32, n_toks as u32, 1), (128, 1, 1)),
        )
    }
}
