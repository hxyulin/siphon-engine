//! Portable multi-threaded CPU [`DecoderBackend`] for [`GenericDecoderEngine`].
//!
//! Unconditionally compiled on all platforms (macOS, Linux, Windows, and CPU-only targets) with
//! zero GPU dependencies. Runs any dense GQA/MHA [`DecoderArchSpec`] checkpoint (`Llama 3`,
//! `Qwen 2/3`, `Gemma 2/3`, `Mistral`, `Muse Glimmer`) supporting `BF16`, `NVFP4`, `MXFP8`,
//! `FP8`, and `INT8` linear weights, `BF16`/`NVFP4` host embeddings, all `NormKind` variants,
//! half-split & interleaved RoPE / NoPE, QK-norm, optional sigmoid output gate, `DenseSwiGlu` &
//! `DenseRelu2` FFNs, multi-slot batching, and SWA prefix snapshots.

use std::{path::Path, thread, time::Instant};

use anyhow::{Context as _, Result, bail, ensure};
use half::bf16;
use siphon::{
    DecoderArchSpec, FfnSpec, MixerSpec, NormKind, PosEncSpec, QkNormSpec, WeightNameScheme,
};

use crate::{
    decoder_engine::{
        DEFAULT_DECODER_PREFILL_CHUNK, DecoderBackend, DecoderKvMode, GenericDecoderEngine,
        MAX_DECODER_LOGIT_ROWS,
    },
    host_sampling::argmax_f32,
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{
        DeviceBuffer as _, GenericLayerWeights, LayerKvCache, LinearWeight, Nvfp4Linear,
    },
    nvfp4_host::{E2M1_LUT, bf16_bits_to_f32, fp8_e4m3_to_f32},
    weight_loader::{
        HostAllocator, HostEmbedTable, ShardIndex, load_bf16_vec, load_target_layer_weights,
        load_weight_matrix,
    },
};

/// Maximum concurrent request slots supported by [`CpuDecoderBackend`].
pub const MAX_GENERIC_CPU_BATCH: usize = MAX_DECODER_LOGIT_ROWS;

/// Minimum multiply-add work before fanning out across CPU worker threads.
const PARALLEL_MAC_THRESHOLD: usize = 65_536;

/// Rotary embedding element pairing layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeLayout {
    /// Standard GPT-NeoX / Llama / Qwen / Gemma half-split pairing `(i, i + rot_dim / 2)`.
    HalfSplit,
    /// Interleaved complex pairing `(2 * i, 2 * i + 1)`.
    Interleaved,
}

/// Converts an OCP MX UE8M0 scale byte into its exact `f32` power-of-two factor (`2^(b - 127)`).
#[inline]
#[must_use]
pub fn ue8m0_to_f32(b: u8) -> f32 {
    if b == 255 {
        return f32::NAN;
    }
    if b == 0 {
        // 2^-127 is an f32 subnormal: 0x0040_0000.
        return f32::from_bits(1u32 << 22);
    }
    f32::from_bits(u32::from(b) << 23)
}

/// Returns `true` if `spec` is a dense GQA/MHA architecture executable by [`CpuDecoderBackend`].
#[must_use]
pub fn is_dense_cpu_supported(spec: &DecoderArchSpec) -> bool {
    spec.residual_streams == 1
        && spec.loop_config.is_none()
        && !spec.layers.is_empty()
        && spec.layers.iter().all(|l| {
            matches!(l.mixer, MixerSpec::GqaAttn { .. })
                && matches!(
                    l.ffn,
                    Some(FfnSpec::DenseSwiGlu { .. } | FfnSpec::DenseRelu2 { .. })
                )
        })
}

/// Portable multi-threaded CPU backend for [`GenericDecoderEngine`].
pub struct CpuDecoderBackend {
    spec: DecoderArchSpec,
    num_threads: usize,
    embed_tokens: HostEmbedTable,
    layers: Vec<GenericLayerWeights<Vec<u8>>>,
    final_norm: Vec<u8>,
    lm_head: LinearWeight<Vec<u8>>,
    total_weight_bytes: usize,
    capacity: usize,
    max_chunk: usize,
    swa_ring_cap: usize,
    swa_slot_bytes: usize,
    kv_caches: Vec<LayerKvCache<Vec<u8>>>,
    // Pre-allocated activation & staging scratch buffers (zero heap allocation in hot loops).
    residual: Vec<u8>,
    normed: Vec<u8>,
    q_buf: Vec<u8>,
    k_buf: Vec<u8>,
    v_buf: Vec<u8>,
    gate_buf: Vec<u8>,
    attn_out: Vec<u8>,
    sub_out: Vec<u8>,
    mlp_gate_buf: Vec<u8>,
    mlp_up_buf: Vec<u8>,
    mlp_act: Vec<u8>,
    x_f32: Vec<f32>,
    y_t_bf16: Vec<u8>,
    logits_t_f32: Vec<f32>,
    logits_f32: Vec<f32>,
    argmax_ids: Vec<u32>,
}

/// Complete portable CPU runtime for any dense [`DecoderArchSpec`] checkpoint.
pub type GenericCpuDecoderModel = GenericDecoderEngine<CpuDecoderBackend>;

impl GenericCpuDecoderModel {
    /// Auto-detects `config.json`, loads weights (`BF16`, `NVFP4`, `MXFP8`, `FP8`, or `INT8`),
    /// allocates KV caches, and constructs a ready-to-run [`GenericCpuDecoderModel`].
    pub fn load(model_dir: impl AsRef<Path>, capacity: usize, max_batch: usize) -> Result<Self> {
        let max_batch = max_batch.clamp(1, MAX_GENERIC_CPU_BATCH);
        let backend = CpuDecoderBackend::load(model_dir.as_ref(), capacity, max_batch)?;
        let cap = backend.capacity;
        let max_chunk = backend.max_chunk;
        Self::from_backend(backend, cap, max_batch, max_chunk)
    }

    /// Loads a checkpoint on CPU using an explicit [`DecoderArchSpec`] override.
    pub fn load_with_spec(
        model_dir: impl AsRef<Path>,
        spec: DecoderArchSpec,
        capacity: usize,
        max_batch: usize,
    ) -> Result<Self> {
        let max_batch = max_batch.clamp(1, MAX_GENERIC_CPU_BATCH);
        let backend =
            CpuDecoderBackend::load_with_spec(model_dir.as_ref(), spec, capacity, max_batch)?;
        let cap = backend.capacity;
        let max_chunk = backend.max_chunk;
        Self::from_backend(backend, cap, max_batch, max_chunk)
    }
}

impl CpuDecoderBackend {
    /// Loads a dense Hugging Face checkpoint onto CPU RAM driven by `config.json`.
    pub fn load(model_dir: &Path, capacity: usize, max_batch: usize) -> Result<Self> {
        let spec = DecoderArchSpec::from_hf_config_json(model_dir)?;
        Self::load_with_spec(model_dir, spec, capacity, max_batch)
    }

    /// Loads a dense checkpoint onto CPU RAM using an explicit [`DecoderArchSpec`].
    #[expect(
        clippy::too_many_lines,
        reason = "loads DecoderArchSpec, host weights, KV caches, and pre-allocated CPU scratch buffers"
    )]
    pub fn load_with_spec(
        model_dir: &Path,
        spec: DecoderArchSpec,
        capacity: usize,
        max_batch: usize,
    ) -> Result<Self> {
        let t0 = Instant::now();
        spec.validate()?;
        ensure!(
            is_dense_cpu_supported(&spec),
            "CpuDecoderBackend requires a dense GQA architecture (DenseSwiGlu or DenseRelu2), got `{}`",
            spec.arch_name
        );

        let num_threads = std::env::var("SIPHON_CPU_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| thread::available_parallelism().map_or(1, usize::from));

        let index = ShardIndex::open(model_dir)?;
        let pfx = index.detect_weight_prefix();
        let scheme = WeightNameScheme::for_arch(&spec).with_prefix(pfx);
        let alloc = HostAllocator;

        let h = spec.hidden;
        let embed_tokens = HostEmbedTable::load(&index, &scheme.embed_name(), spec.vocab, h)?;

        let mut layers = Vec::with_capacity(spec.layers.len());
        let mut max_q_w = 0usize;
        let mut max_kv_w = 0usize;
        let mut max_inter = 0usize;
        let mut max_window = 0usize;
        for (l, lspec) in spec.layers.iter().enumerate() {
            layers.push(load_target_layer_weights(
                &index, &alloc, &spec, &scheme, l,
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
            if let Some(
                FfnSpec::DenseSwiGlu { intermediate_size }
                | FfnSpec::DenseRelu2 {
                    intermediate_size, ..
                },
            ) = lspec.ffn
            {
                max_inter = max_inter.max(intermediate_size);
            }
        }
        let final_norm = load_bf16_vec(&index, &alloc, &scheme.final_norm_name(), h)?;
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
        let lm_head = load_weight_matrix(&index, &alloc, &lm_head_base, spec.vocab, h)?;

        let total_weight_bytes = layers
            .iter()
            .map(GenericLayerWeights::byte_len)
            .sum::<usize>()
            + final_norm.byte_len()
            + lm_head.byte_len();

        let cap = capacity.max(max_window.max(64));
        let swa_ring_cap = if max_window > 0 { max_window + 32 } else { 0 };
        let swa_slot_bytes = swa_ring_cap * max_kv_w * 2;
        let max_batch = max_batch.clamp(1, MAX_GENERIC_CPU_BATCH);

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
                    k: vec![0u8; bytes],
                    v: vec![0u8; bytes],
                });
            } else {
                let bytes = cap * kv_w * 2;
                kv_caches.push(LayerKvCache::GlobalBf16 {
                    k: vec![0u8; bytes],
                    v: vec![0u8; bytes],
                });
            }
        }

        let max_chunk = std::env::var("SIPHON_DECODER_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map_or(DEFAULT_DECODER_PREFILL_CHUNK, |c| c.clamp(16, 4096));
        let logit_rows = MAX_DECODER_LOGIT_ROWS.min(max_chunk);
        let max_inner_dim = h.max(max_q_w).max(max_kv_w).max(max_inter);

        eprintln!(
            "[generic-cpu] loaded {} ({} layers, {} threads, {:.2} GiB weights, {:.1} MiB embed) in {:.2}s",
            spec.arch_name,
            spec.layers.len(),
            num_threads,
            total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            embed_tokens.host_byte_len() as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );

        Ok(Self {
            residual: vec![0u8; max_chunk * h * 2],
            normed: vec![0u8; max_chunk * h * 2],
            q_buf: vec![0u8; max_chunk * max_q_w * 2],
            k_buf: vec![0u8; max_chunk * max_kv_w * 2],
            v_buf: vec![0u8; max_chunk * max_kv_w * 2],
            gate_buf: vec![0u8; max_chunk * max_q_w * 2],
            attn_out: vec![0u8; max_chunk * max_q_w * 2],
            sub_out: vec![0u8; max_chunk * h * 2],
            mlp_gate_buf: vec![0u8; max_chunk * max_inter * 2],
            mlp_up_buf: vec![0u8; max_chunk * max_inter * 2],
            mlp_act: vec![0u8; max_chunk * max_inter * 2],
            x_f32: vec![0.0_f32; max_chunk * max_inner_dim],
            y_t_bf16: vec![0u8; max_chunk * max_inner_dim * 2],
            logits_t_f32: vec![0.0_f32; logit_rows * spec.vocab],
            logits_f32: vec![0.0_f32; logit_rows * spec.vocab],
            argmax_ids: vec![0u32; logit_rows],
            spec,
            num_threads,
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

    #[expect(
        clippy::too_many_lines,
        reason = "executes one full CPU forward chunk across all layers for any dense DecoderArchSpec"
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
        ensure!(
            n_toks <= self.max_chunk,
            "chunk length {n_toks} exceeds max_chunk {}",
            self.max_chunk
        );
        let h = self.spec.hidden;
        let vocab = self.spec.vocab;
        let threads = self.num_threads;

        // 1. Embedding gather (NVFP4 or BF16) + optional weightless norm / scale.
        let emb_bytes = n_toks * h * 2;
        self.embed_tokens.gather_rows_to_bf16_bytes(
            tokens,
            self.spec.embed.norm,
            self.spec.embed.scale,
            &mut self.residual[..emb_bytes],
        )?;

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
                    slot_slices_buf[i] = (s, positions[i], global_bases[i], global_limits[i], i);
                }
                slots.len()
            }
        };
        let rows_per_slice = match kv_mode {
            DecoderKvMode::SingleSlot { .. } => n_toks,
            DecoderKvMode::BatchedSlots { .. } => 1,
        };

        // 2. Decoder layers.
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

            // Pre-attention RMSNorm.
            rmsnorm_bf16_cpu(
                &self.residual[..emb_bytes],
                Some(&lw.input_norm),
                &mut self.normed[..emb_bytes],
                n_toks,
                h,
                pre_mixer.eps,
                pre_mixer.kind,
                threads,
            );

            // Convert `normed` once to f32 for Q, K, V, and optional output gate projections.
            bf16_bytes_to_f32(&self.normed[..emb_bytes], &mut self.x_f32[..n_toks * h]);
            let x_slice = &self.x_f32[..n_toks * h];

            linear_f32_to_bf16_cpu(
                x_slice,
                &lw.q_proj,
                &mut self.q_buf[..n_toks * q_w * 2],
                &mut self.y_t_bf16,
                n_toks,
                threads,
            )?;
            linear_f32_to_bf16_cpu(
                x_slice,
                &lw.k_proj,
                &mut self.k_buf[..n_toks * kv_w * 2],
                &mut self.y_t_bf16,
                n_toks,
                threads,
            )?;
            linear_f32_to_bf16_cpu(
                x_slice,
                &lw.v_proj,
                &mut self.v_buf[..n_toks * kv_w * 2],
                &mut self.y_t_bf16,
                n_toks,
                threads,
            )?;
            if let Some(ref gp) = lw.attn_gate_proj {
                linear_f32_to_bf16_cpu(
                    x_slice,
                    gp,
                    &mut self.gate_buf[..n_toks * q_w * 2],
                    &mut self.y_t_bf16,
                    n_toks,
                    threads,
                )?;
            }

            // Per-slot QK-norm + RoPE + KV append + parallel causal/SWA GQA attention.
            for &(slot, pos0, global_base, global_limit, row_idx) in &slot_slices_buf[..n_slices] {
                let q_off = row_idx * q_w * 2;
                let q_len = rows_per_slice * q_w * 2;
                let kv_off = row_idx * kv_w * 2;
                let kv_len = rows_per_slice * kv_w * 2;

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
                        unreachable!("CpuDecoderBackend uses BF16 KV caches")
                    }
                };
                let kv_span_bytes = kv_cap * kv_w * 2;

                apply_qk_norm_rope_kv_append_cpu(
                    &mut self.q_buf[q_off..q_off + q_len],
                    &mut self.k_buf[kv_off..kv_off + kv_len],
                    &self.v_buf[kv_off..kv_off + kv_len],
                    &mut kv_k[kv_base_bytes..kv_base_bytes + kv_span_bytes],
                    &mut kv_v[kv_base_bytes..kv_base_bytes + kv_span_bytes],
                    pos0,
                    rows_per_slice,
                    n_q,
                    n_kv,
                    head_dim,
                    qk_norm,
                    lw.q_norm.as_deref(),
                    lw.k_norm.as_deref(),
                    pos_enc,
                    kv_cap,
                    is_ring,
                );

                let gate_slice = output_gate.then_some(&self.gate_buf[q_off..q_off + q_len]);
                run_gqa_attn_cpu(
                    &self.q_buf[q_off..q_off + q_len],
                    &kv_k[kv_base_bytes..kv_base_bytes + kv_span_bytes],
                    &kv_v[kv_base_bytes..kv_base_bytes + kv_span_bytes],
                    gate_slice,
                    &mut self.attn_out[q_off..q_off + q_len],
                    pos0,
                    rows_per_slice,
                    n_q,
                    n_kv,
                    head_dim,
                    attn_scale,
                    window.unwrap_or(0),
                    kv_cap,
                    is_ring,
                    threads,
                );
            }

            // O projection + optional post-attention norm + residual add.
            bf16_bytes_to_f32(
                &self.attn_out[..n_toks * q_w * 2],
                &mut self.x_f32[..n_toks * q_w],
            );
            linear_f32_to_bf16_cpu(
                &self.x_f32[..n_toks * q_w],
                &lw.o_proj,
                &mut self.sub_out[..emb_bytes],
                &mut self.y_t_bf16,
                n_toks,
                threads,
            )?;

            if let Some(post_attn_spec) = lspec.post_mixer_norm {
                rmsnorm_bf16_cpu(
                    &self.sub_out[..emb_bytes],
                    Some(&lw.post_attn_norm),
                    &mut self.normed[..emb_bytes],
                    n_toks,
                    h,
                    post_attn_spec.eps,
                    post_attn_spec.kind,
                    threads,
                );
                add_inplace_bf16_cpu(&mut self.residual[..emb_bytes], &self.normed[..emb_bytes]);
            } else {
                add_inplace_bf16_cpu(&mut self.residual[..emb_bytes], &self.sub_out[..emb_bytes]);
            }

            // Pre-FFN RMSNorm.
            let pre_ffn_spec = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
            let pre_ffn_w = lw.pre_ffn_norm.as_deref().unwrap_or(&lw.post_attn_norm);
            rmsnorm_bf16_cpu(
                &self.residual[..emb_bytes],
                Some(pre_ffn_w),
                &mut self.normed[..emb_bytes],
                n_toks,
                h,
                pre_ffn_spec.eps,
                pre_ffn_spec.kind,
                threads,
            );

            // FFN (`DenseSwiGlu` or `DenseRelu2`).
            bf16_bytes_to_f32(&self.normed[..emb_bytes], &mut self.x_f32[..n_toks * h]);
            let inter = match lspec.ffn {
                Some(FfnSpec::DenseSwiGlu { intermediate_size }) => {
                    let mlp_gate = lw
                        .mlp_gate
                        .as_ref()
                        .context("DenseSwiGlu layer missing mlp_gate")?;
                    let inter_bytes = n_toks * intermediate_size * 2;
                    linear_f32_to_bf16_cpu(
                        &self.x_f32[..n_toks * h],
                        mlp_gate,
                        &mut self.mlp_gate_buf[..inter_bytes],
                        &mut self.y_t_bf16,
                        n_toks,
                        threads,
                    )?;
                    linear_f32_to_bf16_cpu(
                        &self.x_f32[..n_toks * h],
                        &lw.mlp_up,
                        &mut self.mlp_up_buf[..inter_bytes],
                        &mut self.y_t_bf16,
                        n_toks,
                        threads,
                    )?;
                    swiglu_bf16_cpu(
                        &self.mlp_gate_buf[..inter_bytes],
                        &self.mlp_up_buf[..inter_bytes],
                        &mut self.mlp_act[..inter_bytes],
                    );
                    intermediate_size
                }
                Some(FfnSpec::DenseRelu2 {
                    intermediate_size,
                    tanh_clamp,
                }) => {
                    let inter_bytes = n_toks * intermediate_size * 2;
                    linear_f32_to_bf16_cpu(
                        &self.x_f32[..n_toks * h],
                        &lw.mlp_up,
                        &mut self.mlp_up_buf[..inter_bytes],
                        &mut self.y_t_bf16,
                        n_toks,
                        threads,
                    )?;
                    relu2_bf16_cpu(
                        &self.mlp_up_buf[..inter_bytes],
                        tanh_clamp,
                        &mut self.mlp_act[..inter_bytes],
                    );
                    intermediate_size
                }
                _ => unreachable!("validated DenseSwiGlu or DenseRelu2"),
            };

            bf16_bytes_to_f32(
                &self.mlp_act[..n_toks * inter * 2],
                &mut self.x_f32[..n_toks * inter],
            );
            linear_f32_to_bf16_cpu(
                &self.x_f32[..n_toks * inter],
                &lw.mlp_down,
                &mut self.sub_out[..emb_bytes],
                &mut self.y_t_bf16,
                n_toks,
                threads,
            )?;

            if let (Some(post_ffn_spec), Some(post_ffn_w)) =
                (lspec.post_ffn_norm, lw.post_ffn_norm.as_deref())
            {
                rmsnorm_bf16_cpu(
                    &self.sub_out[..emb_bytes],
                    Some(post_ffn_w),
                    &mut self.normed[..emb_bytes],
                    n_toks,
                    h,
                    post_ffn_spec.eps,
                    post_ffn_spec.kind,
                    threads,
                );
                add_inplace_bf16_cpu(&mut self.residual[..emb_bytes], &self.normed[..emb_bytes]);
            } else {
                add_inplace_bf16_cpu(&mut self.residual[..emb_bytes], &self.sub_out[..emb_bytes]);
            }
        }

        // 3. Final RMSNorm + LM Head + output_multiplier + optional softcap + optional argmax.
        if compute_logits {
            let (rows, row_byte_off) = if all_rows_logits {
                (n_toks, 0usize)
            } else {
                (1usize, (n_toks - 1) * h * 2)
            };
            let norm_bytes = rows * h * 2;
            rmsnorm_bf16_cpu(
                &self.residual[row_byte_off..row_byte_off + norm_bytes],
                Some(&self.final_norm),
                &mut self.normed[..norm_bytes],
                rows,
                h,
                self.spec.final_norm.eps,
                self.spec.final_norm.kind,
                threads,
            );
            bf16_bytes_to_f32(&self.normed[..norm_bytes], &mut self.x_f32[..rows * h]);
            linear_f32_logits_cpu(
                &self.x_f32[..rows * h],
                &self.lm_head,
                &mut self.logits_f32[..rows * vocab],
                &mut self.logits_t_f32,
                rows,
                self.spec.lm_head.output_multiplier,
                self.spec.lm_head.logit_softcap,
                threads,
            )?;
            if run_argmax {
                for r in 0..rows {
                    self.argmax_ids[r] = argmax_f32(&self.logits_f32[r * vocab..(r + 1) * vocab]);
                }
            }
        }

        Ok(())
    }
}

impl DecoderBackend for CpuDecoderBackend {
    fn backend_name(&self) -> &'static str {
        "generic_decoder_cpu"
    }

    fn device_name(&self) -> String {
        format!("CPU ({} threads)", self.num_threads)
    }

    fn arch_spec(&self) -> &DecoderArchSpec {
        &self.spec
    }

    fn total_weight_bytes(&self) -> usize {
        self.total_weight_bytes
    }

    fn max_batch_limit(&self) -> usize {
        MAX_GENERIC_CPU_BATCH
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
        Ok(self.logits_f32[..rows * self.spec.vocab].to_vec())
    }

    fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
        Ok(self.argmax_ids[..rows].to_vec())
    }

    fn read_argmax_one(&self) -> Result<u32> {
        Ok(self.argmax_ids[0])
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
                snap.swa_k[idx].copy_from_slice(&k[swa_off..swa_end]);
                snap.swa_v[idx].copy_from_slice(&v[swa_off..swa_end]);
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
                k[swa_off..swa_end].copy_from_slice(&snap.swa_k[idx]);
                v[swa_off..swa_end].copy_from_slice(&snap.swa_v[idx]);
                idx += 1;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Fast, zero-allocation CPU compute primitives
// ---------------------------------------------------------------------------

#[inline]
fn bf16_bytes_to_f32(src: &[u8], dst: &mut [f32]) {
    for (ch, out) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
        *out = bf16_bits_to_f32(u16::from_le_bytes(*ch));
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "RMSNorm across all NormKind variants with optional parallel row execution"
)]
fn rmsnorm_bf16_cpu(
    x: &[u8],
    w: Option<&[u8]>,
    y: &mut [u8],
    rows: usize,
    dim: usize,
    eps: f32,
    kind: NormKind,
    num_threads: usize,
) {
    let row_bytes = dim * 2;
    let run_range = |x_sub: &[u8], y_sub: &mut [u8]| {
        for (xr, yr) in x_sub
            .chunks_exact(row_bytes)
            .zip(y_sub.chunks_exact_mut(row_bytes))
        {
            let mut ss = 0.0_f32;
            for ch in xr.as_chunks::<2>().0 {
                let v = bf16_bits_to_f32(u16::from_le_bytes(*ch));
                ss = v.mul_add(v, ss);
            }
            let inv = 1.0_f32 / (ss / dim as f32 + eps).sqrt();
            match kind {
                NormKind::Weightless => {
                    for (xch, ych) in xr.as_chunks::<2>().0.iter().zip(yr.as_chunks_mut::<2>().0) {
                        let v = bf16_bits_to_f32(u16::from_le_bytes(*xch)) * inv;
                        *ych = bf16::from_f32(v).to_le_bytes();
                    }
                }
                NormKind::Standard => {
                    let wb = w.expect("Standard RMSNorm requires weight");
                    for ((xch, wch), ych) in xr
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(wb.as_chunks::<2>().0)
                        .zip(yr.as_chunks_mut::<2>().0)
                    {
                        let v = bf16_bits_to_f32(u16::from_le_bytes(*xch)) * inv;
                        let wv = bf16_bits_to_f32(u16::from_le_bytes(*wch));
                        *ych = bf16::from_f32(v * wv).to_le_bytes();
                    }
                }
                NormKind::OnePlusW | NormKind::Centered => {
                    let wb = w.expect("OnePlusW/Centered RMSNorm requires weight");
                    for ((xch, wch), ych) in xr
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(wb.as_chunks::<2>().0)
                        .zip(yr.as_chunks_mut::<2>().0)
                    {
                        let v = bf16_bits_to_f32(u16::from_le_bytes(*xch)) * inv;
                        let wv = 1.0_f32 + bf16_bits_to_f32(u16::from_le_bytes(*wch));
                        *ych = bf16::from_f32(v * wv).to_le_bytes();
                    }
                }
            }
        }
    };

    if num_threads > 1 && rows >= 4 && rows * dim >= PARALLEL_MAC_THRESHOLD {
        let rows_per_t = rows.div_ceil(num_threads);
        let chunk_bytes = rows_per_t * row_bytes;
        thread::scope(|s| {
            for (x_ch, y_ch) in x.chunks(chunk_bytes).zip(y.chunks_mut(chunk_bytes)) {
                s.spawn(move || run_range(x_ch, y_ch));
            }
        });
    } else {
        run_range(x, y);
    }
}

#[inline]
fn add_inplace_bf16_cpu(a: &mut [u8], b: &[u8]) {
    for (ach, bch) in a
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(b.as_chunks::<2>().0)
    {
        let av = bf16_bits_to_f32(u16::from_le_bytes(*ach));
        let bv = bf16_bits_to_f32(u16::from_le_bytes(*bch));
        *ach = bf16::from_f32(av + bv).to_le_bytes();
    }
}

#[inline]
fn swiglu_bf16_cpu(gate: &[u8], up: &[u8], out: &mut [u8]) {
    for ((gch, uch), och) in gate
        .as_chunks::<2>()
        .0
        .iter()
        .zip(up.as_chunks::<2>().0)
        .zip(out.as_chunks_mut::<2>().0)
    {
        let g = bf16_bits_to_f32(u16::from_le_bytes(*gch));
        let u = bf16_bits_to_f32(u16::from_le_bytes(*uch));
        let silu = g / (1.0_f32 + (-g).exp());
        *och = bf16::from_f32(silu * u).to_le_bytes();
    }
}

#[inline]
fn relu2_bf16_cpu(up: &[u8], tanh_clamp: Option<f32>, out: &mut [u8]) {
    let clamp = tanh_clamp.filter(|&c| c > 0.0);
    for (uch, och) in up.as_chunks::<2>().0.iter().zip(out.as_chunks_mut::<2>().0) {
        let z = bf16_bits_to_f32(u16::from_le_bytes(*uch));
        let act = if z > 0.0 {
            let sq = z * z;
            if let Some(c) = clamp {
                c * (sq / c).tanh()
            } else {
                sq
            }
        } else {
            0.0
        };
        *och = bf16::from_f32(act).to_le_bytes();
    }
}

/// Computes `dot(x_row, w_row)` for one output row `n` across any [`LinearWeight<Vec<u8>>`] format.
#[inline]
#[expect(
    clippy::too_many_lines,
    reason = "handles all 5 LinearWeight quantization formats (BF16, NVFP4, MXFP8, FP8, INT8)"
)]
fn dot_linear_row_f32(x_row: &[f32], weight: &LinearWeight<Vec<u8>>, n: usize) -> f32 {
    match weight {
        LinearWeight::Bf16 { w, in_dim, .. } => {
            let k = *in_dim;
            let w_row = &w[n * k * 2..(n + 1) * k * 2];
            let w_pairs = w_row.as_chunks::<2>().0;
            let mut s0 = 0.0_f32;
            let mut s1 = 0.0_f32;
            let mut s2 = 0.0_f32;
            let mut s3 = 0.0_f32;
            let mut i = 0usize;
            while i + 4 <= k {
                s0 = x_row[i].mul_add(bf16_bits_to_f32(u16::from_le_bytes(w_pairs[i])), s0);
                s1 = x_row[i + 1].mul_add(bf16_bits_to_f32(u16::from_le_bytes(w_pairs[i + 1])), s1);
                s2 = x_row[i + 2].mul_add(bf16_bits_to_f32(u16::from_le_bytes(w_pairs[i + 2])), s2);
                s3 = x_row[i + 3].mul_add(bf16_bits_to_f32(u16::from_le_bytes(w_pairs[i + 3])), s3);
                i += 4;
            }
            let mut acc = (s0 + s1) + (s2 + s3);
            while i < k {
                acc = x_row[i].mul_add(bf16_bits_to_f32(u16::from_le_bytes(w_pairs[i])), acc);
                i += 1;
            }
            acc
        }
        LinearWeight::Nvfp4(nv) => dot_nvfp4_row_f32(x_row, nv, n),
        LinearWeight::Mxfp8 { q, s, in_dim, .. } => {
            let k = *in_dim;
            let n_blk = k / 32;
            let q_row = &q[n * k..(n + 1) * k];
            let s_row = &s[n * n_blk..(n + 1) * n_blk];
            let mut acc = 0.0_f32;
            for (blk, &sb) in s_row.iter().enumerate() {
                let sc = ue8m0_to_f32(sb);
                let q_blk = &q_row[blk * 32..(blk + 1) * 32];
                let x_blk = &x_row[blk * 32..(blk + 1) * 32];
                let mut bdot = 0.0_f32;
                for j in 0..32 {
                    bdot = x_blk[j].mul_add(fp8_e4m3_to_f32(q_blk[j]), bdot);
                }
                acc = bdot.mul_add(sc, acc);
            }
            acc
        }
        LinearWeight::Fp8 {
            q,
            s,
            out_dim,
            in_dim,
        } => {
            let k = *in_dim;
            let q_row = &q[n * k..(n + 1) * k];
            let s_len = s.len() / 4;
            if s_len == 1 {
                let sc = f32::from_le_bytes(s[0..4].try_into().expect("4 bytes"));
                let mut dot = 0.0_f32;
                for j in 0..k {
                    dot = x_row[j].mul_add(fp8_e4m3_to_f32(q_row[j]), dot);
                }
                dot * sc
            } else if s_len == *out_dim {
                let sc = f32::from_le_bytes(s[n * 4..(n + 1) * 4].try_into().expect("4 bytes"));
                let mut dot = 0.0_f32;
                for j in 0..k {
                    dot = x_row[j].mul_add(fp8_e4m3_to_f32(q_row[j]), dot);
                }
                dot * sc
            } else {
                // Block-128 FP8 (`[ceil(N/128), ceil(K/128)]`).
                let k_blocks = k.div_ceil(128);
                let n_blk = n / 128;
                let mut acc = 0.0_f32;
                for kb in 0..k_blocks {
                    let s_idx = n_blk * k_blocks + kb;
                    let sc = f32::from_le_bytes(
                        s[s_idx * 4..(s_idx + 1) * 4].try_into().expect("4 bytes"),
                    );
                    let j0 = kb * 128;
                    let j1 = (j0 + 128).min(k);
                    let mut bdot = 0.0_f32;
                    for j in j0..j1 {
                        bdot = x_row[j].mul_add(fp8_e4m3_to_f32(q_row[j]), bdot);
                    }
                    acc = bdot.mul_add(sc, acc);
                }
                acc
            }
        }
        LinearWeight::Int8 { q, s, in_dim, .. } => {
            let k = *in_dim;
            let q_row = &q[n * k..(n + 1) * k];
            let sc = if s.len() == 4 {
                f32::from_le_bytes(s[0..4].try_into().expect("4 bytes"))
            } else {
                f32::from_le_bytes(s[n * 4..(n + 1) * 4].try_into().expect("4 bytes"))
            };
            let mut dot = 0.0_f32;
            for j in 0..k {
                let wv = f32::from(q_row[j].cast_signed());
                dot = x_row[j].mul_add(wv, dot);
            }
            dot * sc
        }
    }
}

#[inline]
fn dot_nvfp4_row_f32(x_row: &[f32], nv: &Nvfp4Linear<Vec<u8>>, n: usize) -> f32 {
    let k = nv.in_dim;
    let half_k = k / 2;
    let n_blk = k / 16;
    let w_row = &nv.w_u8[n * half_k..(n + 1) * half_k];
    let s_row = &nv.sc_u8[n * n_blk..(n + 1) * n_blk];
    let gs2 = nv.gs2;
    let mut acc = 0.0_f32;
    for (blk, &sb) in s_row.iter().enumerate() {
        let sc = fp8_e4m3_to_f32(sb) * gs2;
        let w_blk = &w_row[blk * 8..(blk + 1) * 8];
        let x_blk = &x_row[blk * 16..(blk + 1) * 16];
        let mut bdot = 0.0_f32;
        for (j, &byte) in w_blk.iter().enumerate() {
            let w0 = E2M1_LUT[usize::from(byte & 0x0F)];
            let w1 = E2M1_LUT[usize::from((byte >> 4) & 0x0F)];
            bdot = x_blk[2 * j].mul_add(w0, bdot);
            bdot = x_blk[2 * j + 1].mul_add(w1, bdot);
        }
        acc = bdot.mul_add(sc, acc);
    }
    acc
}

/// Computes `Y_bf16[rows, out_dim] = X_f32[rows, in_dim] @ W^T` across CPU threads with zero
/// heap allocations.
fn linear_f32_to_bf16_cpu(
    x_f32: &[f32],
    weight: &LinearWeight<Vec<u8>>,
    out_bf16: &mut [u8],
    y_t_bf16: &mut [u8],
    rows: usize,
    num_threads: usize,
) -> Result<()> {
    let (out_dim, in_dim) = weight.dims();
    ensure!(
        x_f32.len() == rows * in_dim,
        "linear input length {} != {rows} * {in_dim}",
        x_f32.len()
    );
    ensure!(
        out_bf16.len() == rows * out_dim * 2,
        "linear output length {} != {rows} * {out_dim} * 2",
        out_bf16.len()
    );

    let use_parallel =
        num_threads > 1 && out_dim >= 32 && rows * out_dim * in_dim >= PARALLEL_MAC_THRESHOLD;

    if rows == 1 {
        if use_parallel {
            let chunk_n = out_dim.div_ceil(num_threads);
            let chunk_bytes = chunk_n * 2;
            thread::scope(|s| {
                for (ti, out_ch) in out_bf16.chunks_mut(chunk_bytes).enumerate() {
                    let n0 = ti * chunk_n;
                    s.spawn(move || {
                        for (local_n, slot) in out_ch.as_chunks_mut::<2>().0.iter_mut().enumerate()
                        {
                            let v = dot_linear_row_f32(x_f32, weight, n0 + local_n);
                            *slot = bf16::from_f32(v).to_le_bytes();
                        }
                    });
                }
            });
        } else {
            for (n, slot) in out_bf16.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let v = dot_linear_row_f32(x_f32, weight, n);
                *slot = bf16::from_f32(v).to_le_bytes();
            }
        }
        return Ok(());
    }

    // Multi-row path (`rows > 1`): compute `[out_dim, rows]` transposed into pre-allocated
    // `y_t_bf16` (so each output-row thread slice is disjoint and reuses weight rows across `m`),
    // then transpose-pack into `[rows, out_dim]`.
    let yt_bytes = out_dim * rows * 2;
    let yt = &mut y_t_bf16[..yt_bytes];
    if use_parallel {
        let chunk_n = out_dim.div_ceil(num_threads);
        let chunk_bytes = chunk_n * rows * 2;
        thread::scope(|s| {
            for (ti, yt_ch) in yt.chunks_mut(chunk_bytes).enumerate() {
                let n0 = ti * chunk_n;
                s.spawn(move || {
                    for (local_n, row_bytes) in yt_ch.chunks_exact_mut(rows * 2).enumerate() {
                        let n = n0 + local_n;
                        for (m, slot) in row_bytes.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                            let v =
                                dot_linear_row_f32(&x_f32[m * in_dim..(m + 1) * in_dim], weight, n);
                            *slot = bf16::from_f32(v).to_le_bytes();
                        }
                    }
                });
            }
        });
    } else {
        for (n, row_bytes) in yt.chunks_exact_mut(rows * 2).enumerate() {
            for (m, slot) in row_bytes.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let v = dot_linear_row_f32(&x_f32[m * in_dim..(m + 1) * in_dim], weight, n);
                *slot = bf16::from_f32(v).to_le_bytes();
            }
        }
    }

    // Transpose `[out_dim, rows]` -> `[rows, out_dim]` in BF16.
    let yt_pairs = yt.as_chunks::<2>().0;
    let out_pairs = out_bf16.as_chunks_mut::<2>().0;
    for m in 0..rows {
        let dst_row = &mut out_pairs[m * out_dim..(m + 1) * out_dim];
        for (n, slot) in dst_row.iter_mut().enumerate() {
            *slot = yt_pairs[n * rows + m];
        }
    }
    Ok(())
}

/// Computes FP32 LM-head logits (`[rows, vocab]`) with `output_multiplier` and optional tanh
/// `logit_softcap` directly from `x_f32`, parallelized across CPU threads.
#[expect(
    clippy::too_many_arguments,
    reason = "LM head projection with multiplier, softcap, transposed scratch, and threading"
)]
fn linear_f32_logits_cpu(
    x_f32: &[f32],
    lm_head: &LinearWeight<Vec<u8>>,
    logits_f32: &mut [f32],
    logits_t_f32: &mut [f32],
    rows: usize,
    output_multiplier: f32,
    logit_softcap: Option<f32>,
    num_threads: usize,
) -> Result<()> {
    let (vocab, in_dim) = lm_head.dims();
    ensure!(
        x_f32.len() == rows * in_dim && logits_f32.len() == rows * vocab,
        "lm_head buffer shape mismatch"
    );
    let softcap = logit_softcap.filter(|&c| c > 0.0);
    let finalize = |raw: f32| {
        let v = raw * output_multiplier;
        if let Some(cap) = softcap {
            cap * (v / cap).tanh()
        } else {
            v
        }
    };

    let use_parallel =
        num_threads > 1 && vocab >= 32 && rows * vocab * in_dim >= PARALLEL_MAC_THRESHOLD;

    if rows == 1 {
        if use_parallel {
            let chunk_n = vocab.div_ceil(num_threads);
            thread::scope(|s| {
                for (ti, out_ch) in logits_f32.chunks_mut(chunk_n).enumerate() {
                    let n0 = ti * chunk_n;
                    s.spawn(move || {
                        for (local_n, slot) in out_ch.iter_mut().enumerate() {
                            *slot = finalize(dot_linear_row_f32(x_f32, lm_head, n0 + local_n));
                        }
                    });
                }
            });
        } else {
            for (n, slot) in logits_f32.iter_mut().enumerate() {
                *slot = finalize(dot_linear_row_f32(x_f32, lm_head, n));
            }
        }
        return Ok(());
    }

    let lt = &mut logits_t_f32[..vocab * rows];
    if use_parallel {
        let chunk_n = vocab.div_ceil(num_threads);
        thread::scope(|s| {
            for (ti, lt_ch) in lt.chunks_mut(chunk_n * rows).enumerate() {
                let n0 = ti * chunk_n;
                s.spawn(move || {
                    for (local_n, row_vals) in lt_ch.chunks_exact_mut(rows).enumerate() {
                        let n = n0 + local_n;
                        for (m, slot) in row_vals.iter_mut().enumerate() {
                            let raw = dot_linear_row_f32(
                                &x_f32[m * in_dim..(m + 1) * in_dim],
                                lm_head,
                                n,
                            );
                            *slot = finalize(raw);
                        }
                    }
                });
            }
        });
    } else {
        for (n, row_vals) in lt.chunks_exact_mut(rows).enumerate() {
            for (m, slot) in row_vals.iter_mut().enumerate() {
                let raw = dot_linear_row_f32(&x_f32[m * in_dim..(m + 1) * in_dim], lm_head, n);
                *slot = finalize(raw);
            }
        }
    }

    for m in 0..rows {
        let dst = &mut logits_f32[m * vocab..(m + 1) * vocab];
        for (n, slot) in dst.iter_mut().enumerate() {
            *slot = lt[n * rows + m];
        }
    }
    Ok(())
}

/// Applies one rotary position embedding rotation to a single BF16 head slice (`[head_dim * 2]`)
/// using either [`RopeLayout::HalfSplit`] or [`RopeLayout::Interleaved`].
pub fn apply_rope_head_bf16(
    head_bytes: &mut [u8],
    pos: f64,
    theta: f64,
    half_rot: usize,
    layout: RopeLayout,
) {
    let rot_dim_f = (half_rot * 2) as f64;
    for i in 0..half_rot {
        let freq = pos / theta.powf((2 * i) as f64 / rot_dim_f);
        let (sn, cs) = freq.sin_cos();
        let (o0, o1) = match layout {
            RopeLayout::HalfSplit => (i * 2, (i + half_rot) * 2),
            RopeLayout::Interleaved => ((2 * i) * 2, (2 * i + 1) * 2),
        };
        let x0 = f64::from(bf16_bits_to_f32(u16::from_le_bytes([
            head_bytes[o0],
            head_bytes[o0 + 1],
        ])));
        let x1 = f64::from(bf16_bits_to_f32(u16::from_le_bytes([
            head_bytes[o1],
            head_bytes[o1 + 1],
        ])));
        let r0 = (x0 * cs - x1 * sn) as f32;
        let r1 = (x1 * cs + x0 * sn) as f32;
        head_bytes[o0..o0 + 2].copy_from_slice(&bf16::from_f32(r0).to_le_bytes());
        head_bytes[o1..o1 + 2].copy_from_slice(&bf16::from_f32(r1).to_le_bytes());
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "exact QK-norm + RoPE/NoPE + BF16 KV cache append for CpuDecoderBackend"
)]
fn apply_qk_norm_rope_kv_append_cpu(
    q_bytes: &mut [u8],
    k_bytes: &mut [u8],
    v_bytes: &[u8],
    kv_k_bytes: &mut [u8],
    kv_v_bytes: &mut [u8],
    pos0: usize,
    n_toks: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    qk_norm: QkNormSpec,
    q_norm_w: Option<&[u8]>,
    k_norm_w: Option<&[u8]>,
    pos_enc: &PosEncSpec,
    kv_cap: usize,
    is_ring: bool,
) {
    let apply_head_norm = |vec_bytes: &mut [u8], w_bytes: Option<&[u8]>| match qk_norm {
        QkNormSpec::None => {}
        QkNormSpec::L2Clip { threshold } => {
            let mut ss = 0.0_f32;
            for ch in vec_bytes.as_chunks::<2>().0 {
                let v = bf16_bits_to_f32(u16::from_le_bytes(*ch));
                ss = v.mul_add(v, ss);
            }
            let norm = ss.sqrt();
            if norm > threshold && norm > 0.0 {
                let scale = threshold / norm;
                for ch in vec_bytes.as_chunks_mut::<2>().0 {
                    let v = bf16_bits_to_f32(u16::from_le_bytes(*ch)) * scale;
                    *ch = bf16::from_f32(v).to_le_bytes();
                }
            }
        }
        QkNormSpec::Weightless { eps, .. } => {
            let mut ss = 0.0_f32;
            for ch in vec_bytes.as_chunks::<2>().0 {
                let v = bf16_bits_to_f32(u16::from_le_bytes(*ch));
                ss = v.mul_add(v, ss);
            }
            let inv = 1.0_f32 / (ss / head_dim as f32 + eps).sqrt();
            for ch in vec_bytes.as_chunks_mut::<2>().0 {
                let v = bf16_bits_to_f32(u16::from_le_bytes(*ch)) * inv;
                *ch = bf16::from_f32(v).to_le_bytes();
            }
        }
        QkNormSpec::RmsNorm { eps, .. } => {
            let mut ss = 0.0_f32;
            for ch in vec_bytes.as_chunks::<2>().0 {
                let v = bf16_bits_to_f32(u16::from_le_bytes(*ch));
                ss = v.mul_add(v, ss);
            }
            let inv = 1.0_f32 / (ss / head_dim as f32 + eps).sqrt();
            if let Some(wb) = w_bytes {
                for (ch, wch) in vec_bytes
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(wb.as_chunks::<2>().0)
                {
                    let v = bf16_bits_to_f32(u16::from_le_bytes(*ch)) * inv;
                    let w = bf16_bits_to_f32(u16::from_le_bytes(*wch));
                    *ch = bf16::from_f32(v * w).to_le_bytes();
                }
            }
        }
    };

    let (use_rope, theta, rot_dim, layout) = match *pos_enc {
        PosEncSpec::Rope {
            theta,
            partial_rotary_factor,
        } => {
            #[expect(
                clippy::cast_sign_loss,
                reason = "head_dim and clamped partial_rotary_factor are non-negative"
            )]
            let rd = (((head_dim as f64) * partial_rotary_factor.max(0.0)).round() as usize)
                .min(head_dim)
                & !1usize;
            (rd > 0, theta, rd, RopeLayout::HalfSplit)
        }
        PosEncSpec::MRope {
            theta,
            partial_rotary_factor,
            interleaved,
            ..
        } => {
            #[expect(
                clippy::cast_sign_loss,
                reason = "head_dim and clamped partial_rotary_factor are non-negative"
            )]
            let rd = (((head_dim as f64) * partial_rotary_factor.max(0.0)).round() as usize)
                .min(head_dim)
                & !1usize;
            let layout = if interleaved {
                RopeLayout::Interleaved
            } else {
                RopeLayout::HalfSplit
            };
            (rd > 0, theta, rd, layout)
        }
        PosEncSpec::None | PosEncSpec::RelativeBias { .. } => {
            (false, 1.0, 0, RopeLayout::HalfSplit)
        }
    };
    let half_rot = rot_dim / 2;
    let head_bytes = head_dim * 2;
    let kv_row_bytes = n_kv * head_bytes;

    for t in 0..n_toks {
        let pos = (pos0 + t) as f64;
        for h in 0..n_q {
            let off = (t * n_q + h) * head_bytes;
            let slice = &mut q_bytes[off..off + head_bytes];
            apply_head_norm(slice, q_norm_w);
            if use_rope {
                apply_rope_head_bf16(slice, pos, theta, half_rot, layout);
            }
        }
        let kv_slot = if is_ring {
            (pos0 + t) % kv_cap
        } else {
            pos0 + t
        };
        let dst_row_off = kv_slot * kv_row_bytes;
        for h in 0..n_kv {
            let off = (t * n_kv + h) * head_bytes;
            let slice = &mut k_bytes[off..off + head_bytes];
            apply_head_norm(slice, k_norm_w);
            if use_rope {
                apply_rope_head_bf16(slice, pos, theta, half_rot, layout);
            }
            let dst_off = dst_row_off + h * head_bytes;
            kv_k_bytes[dst_off..dst_off + head_bytes].copy_from_slice(slice);
            kv_v_bytes[dst_off..dst_off + head_bytes]
                .copy_from_slice(&v_bytes[off..off + head_bytes]);
        }
    }
}

/// Parallel, zero-allocation online-softmax causal/SWA GQA attention with optional sigmoid output gate.
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "parallel causal/SWA GQA attention kernel over BF16 KV cache"
)]
fn run_gqa_attn_cpu(
    q_bytes: &[u8],
    kv_k_bytes: &[u8],
    kv_v_bytes: &[u8],
    gate_bytes: Option<&[u8]>,
    out_bytes: &mut [u8],
    pos0: usize,
    n_toks: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f32,
    window: usize,
    kv_cap: usize,
    is_ring: bool,
    num_threads: usize,
) {
    let gqa = n_q / n_kv;
    let head_bytes = head_dim * 2;
    let total_heads = n_toks * n_q;

    let run_head = |th: usize, o_slice: &mut [u8]| {
        let t = th / n_q;
        let h = th % n_q;
        let kv_h = h / gqa;
        let q_pos = pos0 + t;
        let k_start = if window > 0 {
            q_pos.saturating_add(1).saturating_sub(window)
        } else {
            0
        };
        let q_off = th * head_bytes;
        let q_slice = &q_bytes[q_off..q_off + head_bytes];

        let mut stack_q = [0.0_f32; 256];
        let mut heap_q;
        let q_f32: &mut [f32] = if head_dim <= stack_q.len() {
            &mut stack_q[..head_dim]
        } else {
            heap_q = vec![0.0_f32; head_dim];
            &mut heap_q
        };
        bf16_bytes_to_f32(q_slice, q_f32);

        let mut stack_acc = [0.0_f32; 256];
        let mut heap_acc;
        let acc: &mut [f32] = if head_dim <= stack_acc.len() {
            &mut stack_acc[..head_dim]
        } else {
            heap_acc = vec![0.0_f32; head_dim];
            &mut heap_acc
        };

        let mut max_s = f32::NEG_INFINITY;
        let mut sum_exp = 0.0_f32;
        for p in k_start..=q_pos {
            let slot = if is_ring { p % kv_cap } else { p };
            let kv_off = (slot * n_kv + kv_h) * head_bytes;
            let k_pairs = kv_k_bytes[kv_off..kv_off + head_bytes].as_chunks::<2>().0;
            let mut dot = 0.0_f32;
            for (d, &qv) in q_f32.iter().enumerate() {
                let kv = bf16_bits_to_f32(u16::from_le_bytes(k_pairs[d]));
                dot = qv.mul_add(kv, dot);
            }
            let s = dot * scale;
            let new_max = max_s.max(s);
            let alpha = if max_s.is_finite() {
                (max_s - new_max).exp()
            } else {
                0.0
            };
            let w = (s - new_max).exp();
            sum_exp = sum_exp.mul_add(alpha, w);
            max_s = new_max;

            let v_pairs = kv_v_bytes[kv_off..kv_off + head_bytes].as_chunks::<2>().0;
            for (d, a) in acc.iter_mut().enumerate() {
                let vv = bf16_bits_to_f32(u16::from_le_bytes(v_pairs[d]));
                *a = (*a).mul_add(alpha, w * vv);
            }
        }

        let inv_sum = 1.0_f32 / sum_exp.max(1e-30);
        let o_pairs = o_slice.as_chunks_mut::<2>().0;
        if let Some(gb) = gate_bytes {
            let g_pairs = gb[q_off..q_off + head_bytes].as_chunks::<2>().0;
            for (d, &a) in acc.iter().enumerate() {
                let gv = bf16_bits_to_f32(u16::from_le_bytes(g_pairs[d]));
                let sig = 1.0_f32 / (1.0_f32 + (-gv).exp());
                o_pairs[d] = bf16::from_f32(a * inv_sum * sig).to_le_bytes();
            }
        } else {
            for (d, &a) in acc.iter().enumerate() {
                o_pairs[d] = bf16::from_f32(a * inv_sum).to_le_bytes();
            }
        }
    };

    let avg_k_len = if window > 0 {
        (pos0 + n_toks).min(window)
    } else {
        pos0 + n_toks
    };
    let total_work = total_heads * avg_k_len * head_dim;
    if num_threads > 1 && total_heads >= 4 && total_work >= PARALLEL_MAC_THRESHOLD {
        let heads_per_t = total_heads.div_ceil(num_threads);
        let chunk_bytes = heads_per_t * head_bytes;
        thread::scope(|s| {
            for (ti, o_chunk) in out_bytes.chunks_mut(chunk_bytes).enumerate() {
                let th0 = ti * heads_per_t;
                s.spawn(move || {
                    for (local_i, o_slice) in o_chunk.chunks_exact_mut(head_bytes).enumerate() {
                        run_head(th0 + local_i, o_slice);
                    }
                });
            }
        });
    } else {
        for (th, o_slice) in out_bytes.chunks_exact_mut(head_bytes).enumerate() {
            run_head(th, o_slice);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, fs};

    use safetensors::{Dtype, tensor::TensorView};
    use siphon::{BatchModel as _, SamplingParams};

    use super::*;

    /// Deterministic SplitMix64 PRNG for reproducible synthetic safetensors checkpoints.
    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_f32(&mut self, scale: f32) -> f32 {
            // Uniform in [-scale, +scale].
            let u = ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
            (u * 2.0 - 1.0) * scale
        }
    }

    fn bf16_vec(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn rand_bf16_matrix(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        let mut vals = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            vals.push(rng.next_f32(scale));
        }
        bf16_vec(&vals)
    }

    /// Generates well-conditioned synthetic NVFP4 `(w_u8, sc_u8, gs2_f32_bytes)` tensors with
    /// non-trivial positive/negative E2M1 nibbles and FP8 E4M3 block scales.
    fn rand_nvfp4_matrix(
        rng: &mut Rng,
        out_dim: usize,
        in_dim: usize,
        gs2: f32,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        // Valid positive finite FP8 E4M3 scales around 0.25..2.0.
        const SCALES: [u8; 8] = [0x28, 0x2C, 0x30, 0x34, 0x38, 0x3C, 0x40, 0x36];
        assert!(in_dim.is_multiple_of(16));
        let half_k = in_dim / 2;
        let n_blk = in_dim / 16;
        let mut w_u8 = vec![0u8; out_dim * half_k];
        let mut sc_u8 = vec![0u8; out_dim * n_blk];
        for b in &mut w_u8 {
            let n0 = (rng.next_u64() & 0x0F) as u8;
            let n1 = (rng.next_u64() & 0x0F) as u8;
            *b = n0 | (n1 << 4);
        }
        for s in &mut sc_u8 {
            *s = SCALES[(rng.next_u64() as usize) % SCALES.len()];
        }
        (w_u8, sc_u8, gs2.to_le_bytes().to_vec())
    }

    fn write_safetensors(dir: &Path, tensors: &[(String, Dtype, Vec<usize>, Vec<u8>)]) {
        let mut map: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
        for (name, dtype, shape, data) in tensors {
            map.insert(
                name.clone(),
                TensorView::new(*dtype, shape.clone(), data).unwrap(),
            );
        }
        let bytes = safetensors::serialize(&map, None).unwrap();
        fs::write(dir.join("model.safetensors"), bytes).unwrap();
    }

    /// Writes a tiny 2-layer Qwen 3 / Llama 3 style BF16 checkpoint (QK-norm + RoPE + SwiGLU).
    #[expect(
        clippy::too_many_lines,
        reason = "constructs a complete 2-layer HF Qwen 3 BF16 safetensors fixture"
    )]
    fn write_synthetic_qwen3_bf16_ckpt(dir: &Path) {
        let h = 256usize;
        let inter = 512usize;
        let n_q = 4usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let q_w = n_q * head_dim;
        let kv_w = n_kv * head_dim;
        let vocab = 64usize;
        let n_layers = 2usize;

        let cfg = format!(
            r#"{{
                "model_type": "qwen3",
                "hidden_size": {h},
                "intermediate_size": {inter},
                "num_hidden_layers": {n_layers},
                "num_attention_heads": {n_q},
                "num_key_value_heads": {n_kv},
                "head_dim": {head_dim},
                "vocab_size": {vocab},
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "tie_word_embeddings": false
            }}"#
        );
        fs::write(dir.join("config.json"), cfg).unwrap();

        let mut rng = Rng(0x1234_5678_9ABC_DEF0);
        let mut tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push_bf16 = |name: String, shape: Vec<usize>, data: Vec<u8>| {
            tensors.push((name, Dtype::BF16, shape, data));
        };

        push_bf16(
            "model.embed_tokens.weight".to_owned(),
            vec![vocab, h],
            rand_bf16_matrix(&mut rng, vocab, h, 0.5),
        );
        for l in 0..n_layers {
            let p = format!("model.layers.{l}.");
            let norm_w = |rng: &mut Rng, n: usize| {
                let vals: Vec<f32> = (0..n).map(|_| 1.0 + rng.next_f32(0.15)).collect();
                bf16_vec(&vals)
            };
            push_bf16(
                format!("{p}input_layernorm.weight"),
                vec![h],
                norm_w(&mut rng, h),
            );
            push_bf16(
                format!("{p}post_attention_layernorm.weight"),
                vec![h],
                norm_w(&mut rng, h),
            );
            push_bf16(
                format!("{p}self_attn.q_norm.weight"),
                vec![head_dim],
                norm_w(&mut rng, head_dim),
            );
            push_bf16(
                format!("{p}self_attn.k_norm.weight"),
                vec![head_dim],
                norm_w(&mut rng, head_dim),
            );
            let s_h = 0.35 / (h as f32).sqrt();
            let s_q = 0.35 / (q_w as f32).sqrt();
            let s_i = 0.35 / (inter as f32).sqrt();
            push_bf16(
                format!("{p}self_attn.q_proj.weight"),
                vec![q_w, h],
                rand_bf16_matrix(&mut rng, q_w, h, s_h),
            );
            push_bf16(
                format!("{p}self_attn.k_proj.weight"),
                vec![kv_w, h],
                rand_bf16_matrix(&mut rng, kv_w, h, s_h),
            );
            push_bf16(
                format!("{p}self_attn.v_proj.weight"),
                vec![kv_w, h],
                rand_bf16_matrix(&mut rng, kv_w, h, s_h),
            );
            push_bf16(
                format!("{p}self_attn.o_proj.weight"),
                vec![h, q_w],
                rand_bf16_matrix(&mut rng, h, q_w, s_q),
            );
            push_bf16(
                format!("{p}mlp.gate_proj.weight"),
                vec![inter, h],
                rand_bf16_matrix(&mut rng, inter, h, s_h),
            );
            push_bf16(
                format!("{p}mlp.up_proj.weight"),
                vec![inter, h],
                rand_bf16_matrix(&mut rng, inter, h, s_h),
            );
            push_bf16(
                format!("{p}mlp.down_proj.weight"),
                vec![h, inter],
                rand_bf16_matrix(&mut rng, h, inter, s_i),
            );
        }
        let final_w: Vec<f32> = (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect();
        push_bf16("model.norm.weight".to_owned(), vec![h], bf16_vec(&final_w));
        push_bf16(
            "lm_head.weight".to_owned(),
            vec![vocab, h],
            rand_bf16_matrix(&mut rng, vocab, h, 0.8 / (h as f32).sqrt()),
        );
        write_safetensors(dir, &tensors);
    }

    /// Writes a tiny 2-layer Muse Glimmer / Gemma 3 style NVFP4 checkpoint:
    /// Layer 0 = SWA (`sliding_window=4`, ring cap=36) + RoPE, Layer 1 = Global NoPE,
    /// `OnePlusW` pre-norms + `Centered` post-norms + weightless QK-norm + sigmoid output gate
    /// + weightless embed norm + `output_multiplier` + `final_logit_softcapping`.
    #[expect(
        clippy::too_many_lines,
        reason = "constructs a complete 2-layer Muse Glimmer NVFP4 safetensors fixture"
    )]
    fn write_synthetic_muse_glimmer_nvfp4_ckpt(dir: &Path) {
        let h = 256usize;
        let inter = 512usize;
        let n_q = 4usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let q_w = n_q * head_dim;
        let kv_w = n_kv * head_dim;
        let vocab = 64usize;
        let n_layers = 2usize;

        let cfg = format!(
            r#"{{
                "model_type": "muse_glimmer",
                "hidden_size": {h},
                "intermediate_size": {inter},
                "num_hidden_layers": {n_layers},
                "num_attention_heads": {n_q},
                "num_key_value_heads": {n_kv},
                "head_dim": {head_dim},
                "vocab_size": {vocab},
                "sliding_window": 4,
                "layer_types": ["sliding_attention", "full_attention"],
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-6,
                "qk_scale_factor": 2.0,
                "output_multiplier": 0.25,
                "final_logit_softcapping": 20.0,
                "rope_theta": 500000.0
            }}"#
        );
        fs::write(dir.join("config.json"), cfg).unwrap();

        let mut rng = Rng(0xCAFE_BABE_DEAD_BEEF);
        let mut tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();

        let push_nvfp4 = |tensors: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
                          rng: &mut Rng,
                          base: String,
                          out_dim: usize,
                          in_dim: usize,
                          gs2: f32| {
            let (w, sc, s2) = rand_nvfp4_matrix(rng, out_dim, in_dim, gs2);
            tensors.push((
                format!("{base}.weight"),
                Dtype::U8,
                vec![out_dim, in_dim / 2],
                w,
            ));
            tensors.push((
                format!("{base}.weight_scale"),
                Dtype::F8_E4M3,
                vec![out_dim, in_dim / 16],
                sc,
            ));
            tensors.push((format!("{base}.weight_scale_2"), Dtype::F32, vec![1], s2));
        };
        let push_norm = |tensors: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
                         rng: &mut Rng,
                         name: String,
                         len: usize| {
            let vals: Vec<f32> = (0..len).map(|_| rng.next_f32(0.15)).collect();
            tensors.push((name, Dtype::BF16, vec![len], bf16_vec(&vals)));
        };

        push_nvfp4(
            &mut tensors,
            &mut rng,
            "model.embed_tokens".to_owned(),
            vocab,
            h,
            0.15,
        );
        for l in 0..n_layers {
            let p = format!("model.layers.{l}.");
            push_norm(
                &mut tensors,
                &mut rng,
                format!("{p}input_layernorm.weight"),
                h,
            );
            push_norm(
                &mut tensors,
                &mut rng,
                format!("{p}post_attention_layernorm.weight"),
                h,
            );
            push_norm(
                &mut tensors,
                &mut rng,
                format!("{p}pre_feedforward_layernorm.weight"),
                h,
            );
            push_norm(
                &mut tensors,
                &mut rng,
                format!("{p}post_feedforward_layernorm.weight"),
                h,
            );

            let gs_h = 0.04 / (h as f32).sqrt();
            let gs_q = 0.04 / (q_w as f32).sqrt();
            let gs_i = 0.04 / (inter as f32).sqrt();
            push_nvfp4(
                &mut tensors,
                &mut rng,
                format!("{p}self_attn.q_proj"),
                q_w,
                h,
                gs_h,
            );
            push_nvfp4(
                &mut tensors,
                &mut rng,
                format!("{p}self_attn.k_proj"),
                kv_w,
                h,
                gs_h,
            );
            push_nvfp4(
                &mut tensors,
                &mut rng,
                format!("{p}self_attn.v_proj"),
                kv_w,
                h,
                gs_h,
            );
            push_nvfp4(
                &mut tensors,
                &mut rng,
                format!("{p}self_attn.gate_proj"),
                q_w,
                h,
                gs_h,
            );
            push_nvfp4(
                &mut tensors,
                &mut rng,
                format!("{p}self_attn.o_proj"),
                h,
                q_w,
                gs_q,
            );
            push_nvfp4(
                &mut tensors,
                &mut rng,
                format!("{p}mlp.gate_proj"),
                inter,
                h,
                gs_h,
            );
            push_nvfp4(
                &mut tensors,
                &mut rng,
                format!("{p}mlp.up_proj"),
                inter,
                h,
                gs_h,
            );
            push_nvfp4(
                &mut tensors,
                &mut rng,
                format!("{p}mlp.down_proj"),
                h,
                inter,
                gs_i,
            );
        }
        push_norm(&mut tensors, &mut rng, "model.norm.weight".to_owned(), h);
        push_nvfp4(
            &mut tensors,
            &mut rng,
            "lm_head".to_owned(),
            vocab,
            h,
            0.25 / (h as f32).sqrt(),
        );

        write_safetensors(dir, &tensors);
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn greedy() -> SamplingParams {
        SamplingParams::GREEDY
    }

    /// Runs identical prefill, multi-step decode, and 2-slot batched decode on `cpu` and `gpu`,
    /// asserting exact greedy token match and `max_abs_logit_diff < 5e-2` at every step.
    fn assert_cpu_vs_backend_parity<G: DecoderBackend>(
        label: &str,
        cpu: &mut GenericCpuDecoderModel,
        gpu: &mut GenericDecoderEngine<G>,
        prompt: &[u32],
        decode_steps: usize,
        slot0_prompt: &[u32],
        slot1_prompt: &[u32],
    ) {
        let mut worst_diff = 0.0_f32;

        // 1. Prefill parity
        let cpu_pre = cpu.prefill(prompt).unwrap();
        let gpu_pre = gpu.prefill(prompt).unwrap();
        let pre_diff = max_abs_diff(&cpu_pre, &gpu_pre);
        worst_diff = worst_diff.max(pre_diff);
        let cpu_tok0 = argmax_f32(&cpu_pre);
        let gpu_tok0 = argmax_f32(&gpu_pre);
        assert_eq!(
            cpu_tok0, gpu_tok0,
            "[{label}] prefill greedy token mismatch: cpu={cpu_tok0} gpu={gpu_tok0} (max_abs={pre_diff:.5})"
        );
        assert!(
            pre_diff < 5e-2,
            "[{label}] prefill max_abs_logit_diff {pre_diff:.5} >= 5e-2"
        );

        // 2. Multi-step autoregressive decode parity
        let mut cur = cpu_tok0;
        let mut cpu_gen = vec![cpu_tok0];
        let mut gpu_gen = vec![gpu_tok0];
        for step_idx in 0..decode_steps {
            let cpu_l = cpu.step(cur).unwrap();
            let gpu_l = gpu.step(cur).unwrap();
            let diff = max_abs_diff(&cpu_l, &gpu_l);
            worst_diff = worst_diff.max(diff);
            let ct = argmax_f32(&cpu_l);
            let gt = argmax_f32(&gpu_l);
            assert_eq!(
                ct, gt,
                "[{label}] decode step {step_idx} greedy token mismatch: cpu={ct} gpu={gt} (max_abs={diff:.5})"
            );
            assert!(
                diff < 5e-2,
                "[{label}] decode step {step_idx} max_abs_logit_diff {diff:.5} >= 5e-2"
            );
            cpu_gen.push(ct);
            gpu_gen.push(gt);
            cur = ct;
        }
        assert_eq!(cpu_gen, gpu_gen);

        // 3. Multi-slot batched decode parity
        cpu.reset_slot(0);
        cpu.reset_slot(1);
        gpu.reset_slot(0);
        gpu.reset_slot(1);

        let c0 = cpu.prefill_slot(0, slot0_prompt, greedy()).unwrap();
        let g0 = gpu.prefill_slot(0, slot0_prompt, greedy()).unwrap();
        assert_eq!(c0, g0, "[{label}] batch slot 0 prefill token mismatch");

        let c1 = cpu.prefill_slot(1, slot1_prompt, greedy()).unwrap();
        let g1 = gpu.prefill_slot(1, slot1_prompt, greedy()).unwrap();
        assert_eq!(c1, g1, "[{label}] batch slot 1 prefill token mismatch");

        let mut b_toks = vec![c0, c1];
        for bstep in 0..3 {
            let c_next = cpu
                .step_batch_tokens(&[0, 1], &b_toks, &[greedy(), greedy()])
                .unwrap();
            let g_next = gpu
                .step_batch_tokens(&[0, 1], &b_toks, &[greedy(), greedy()])
                .unwrap();
            assert_eq!(
                c_next, g_next,
                "[{label}] batched decode step {bstep} mismatch: cpu={c_next:?} gpu={g_next:?}"
            );
            b_toks = c_next;
        }

        eprintln!(
            "[parity-oracle] {label}: PASS | prefill={} decode={} batch=2x3 | max_abs_logit_diff={worst_diff:.6} | tokens={cpu_gen:?}",
            prompt.len(),
            decode_steps,
        );
    }

    #[test]
    fn cpu_vs_gpu_end_to_end_parity_qwen3_bf16() {
        let dir = tempfile::tempdir().unwrap();
        write_synthetic_qwen3_bf16_ckpt(dir.path());

        let mut cpu = GenericCpuDecoderModel::load(dir.path(), 128, 2).unwrap();
        let prompt = [3u32, 17, 42, 7, 29, 51];
        let s0 = [5u32, 11, 23, 37, 41];
        let s1 = [9u32, 19, 31];

        #[cfg(target_os = "macos")]
        {
            let mut metal =
                crate::decoder_engine::GenericMetalDecoderModel::load(dir.path(), 128, 2).unwrap();
            assert_cpu_vs_backend_parity(
                "qwen3_bf16 CPU vs Metal",
                &mut cpu,
                &mut metal,
                &prompt,
                4,
                &s0,
                &s1,
            );
        }

        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            let mut cuda =
                crate::decoder_engine::GenericCudaDecoderModel::load(dir.path(), 128, 2).unwrap();
            assert_cpu_vs_backend_parity(
                "qwen3_bf16 CPU vs CUDA",
                &mut cpu,
                &mut cuda,
                &prompt,
                4,
                &s0,
                &s1,
            );
        }

        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        {
            let logits = cpu.prefill(&prompt).unwrap();
            assert_eq!(logits.len(), 64);
            let t0 = argmax_f32(&logits);
            let _ = cpu.step_greedy(t0).unwrap();
        }
    }

    #[test]
    fn cpu_vs_gpu_end_to_end_parity_muse_glimmer_nvfp4_swa_wrap() {
        let dir = tempfile::tempdir().unwrap();
        write_synthetic_muse_glimmer_nvfp4_ckpt(dir.path());

        let mut cpu = GenericCpuDecoderModel::load(dir.path(), 128, 2).unwrap();
        // 38 tokens > swa_ring_cap (4 + 32 = 36) -> exercises BOTH SWA window masking AND ring wrap!
        let prompt: Vec<u32> = (0u32..38).map(|i| (i * 7 + 3) % 64).collect();
        let s0: Vec<u32> = (0u32..37).map(|i| (i * 5 + 1) % 64).collect();
        let s1 = [12u32, 24, 36, 48, 60];

        #[cfg(target_os = "macos")]
        {
            let mut metal =
                crate::decoder_engine::GenericMetalDecoderModel::load(dir.path(), 128, 2).unwrap();
            assert_cpu_vs_backend_parity(
                "muse_glimmer_nvfp4_swa_wrap CPU vs Metal",
                &mut cpu,
                &mut metal,
                &prompt,
                4,
                &s0,
                &s1,
            );
        }

        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            let mut cuda =
                crate::decoder_engine::GenericCudaDecoderModel::load(dir.path(), 128, 2).unwrap();
            assert_cpu_vs_backend_parity(
                "muse_glimmer_nvfp4_swa_wrap CPU vs CUDA",
                &mut cpu,
                &mut cuda,
                &prompt,
                4,
                &s0,
                &s1,
            );
        }

        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        {
            let logits = cpu.prefill(&prompt).unwrap();
            assert_eq!(logits.len(), 64);
            let t0 = argmax_f32(&logits);
            let _ = cpu.step_greedy(t0).unwrap();
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercises MXFP8, FP8, INT8, DenseRelu2, Interleaved RoPE, tied lm_head, and SWA snapshots on CPU"
    )]
    fn cpu_supports_mxfp8_int8_fp8_relu2_interleaved_rope_and_swa_snapshots() {
        let dir = tempfile::tempdir().unwrap();
        let h = 64usize;
        let inter = 128usize;
        let n_q = 4usize;
        let n_kv = 2usize;
        let head_dim = 16usize;
        let q_w = n_q * head_dim;
        let kv_w = n_kv * head_dim;
        let vocab = 32usize;

        let mut spec = DecoderArchSpec::from_hf_config_str(&format!(
            r#"{{
                "model_type": "gemma3_text",
                "hidden_size": {h},
                "intermediate_size": {inter},
                "num_hidden_layers": 2,
                "num_attention_heads": {n_q},
                "num_key_value_heads": {n_kv},
                "head_dim": {head_dim},
                "vocab_size": {vocab},
                "sliding_window": 4,
                "sliding_window_pattern": 2,
                "final_logit_softcapping": 30.0,
                "tie_word_embeddings": true
            }}"#
        ))
        .unwrap();
        // Switch layer 1 to DenseRelu2 (tanh clamped) + interleaved M-RoPE to exercise both paths.
        spec.layers[1].ffn = Some(FfnSpec::DenseRelu2 {
            intermediate_size: inter,
            tanh_clamp: Some(16.0),
        });
        if let MixerSpec::GqaAttn { pos_enc, .. } = &mut spec.layers[1].mixer {
            *pos_enc = PosEncSpec::MRope {
                theta: 100_000.0,
                partial_rotary_factor: 0.5,
                section: [4, 2, 2],
                interleaved: true,
            };
        }

        let mut rng = Rng(0xABCD_1234_5678_EF01);
        let mut tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();

        // BF16 tied embed_tokens
        tensors.push((
            "model.embed_tokens.weight".to_owned(),
            Dtype::BF16,
            vec![vocab, h],
            rand_bf16_matrix(&mut rng, vocab, h, 0.25),
        ));
        for l in 0..2 {
            let p = format!("model.layers.{l}.");
            for norm in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            ] {
                tensors.push((
                    format!("{p}{norm}"),
                    Dtype::BF16,
                    vec![h],
                    rand_bf16_matrix(&mut rng, 1, h, 0.1),
                ));
            }
            for qkn in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
                tensors.push((
                    format!("{p}{qkn}"),
                    Dtype::BF16,
                    vec![head_dim],
                    rand_bf16_matrix(&mut rng, 1, head_dim, 0.1),
                ));
            }

            // q_proj: MXFP8
            tensors.push((
                format!("{p}self_attn.q_proj.weight"),
                Dtype::F8_E4M3,
                vec![q_w, h],
                vec![0x38u8; q_w * h],
            ));
            tensors.push((
                format!("{p}self_attn.q_proj.weight_scale"),
                Dtype::U8,
                vec![q_w, h / 32],
                vec![124u8; q_w * (h / 32)],
            ));

            // k_proj: INT8 per-row
            let k_i8: Vec<u8> = (0..kv_w * h)
                .map(|_| ((rng.next_u64() % 11) as i8 - 5).cast_unsigned())
                .collect();
            let k_sc: Vec<u8> = (0..kv_w).flat_map(|_| 0.02_f32.to_le_bytes()).collect();
            tensors.push((
                format!("{p}self_attn.k_proj.weight"),
                Dtype::I8,
                vec![kv_w, h],
                k_i8,
            ));
            tensors.push((
                format!("{p}self_attn.k_proj.weight_scale"),
                Dtype::F32,
                vec![kv_w],
                k_sc,
            ));

            // v_proj: FP8 per-row
            tensors.push((
                format!("{p}self_attn.v_proj.weight"),
                Dtype::F8_E4M3,
                vec![kv_w, h],
                vec![0x34u8; kv_w * h],
            ));
            tensors.push((
                format!("{p}self_attn.v_proj.weight_scale_inv"),
                Dtype::F32,
                vec![kv_w],
                (0..kv_w).flat_map(|_| 0.05_f32.to_le_bytes()).collect(),
            ));

            // o_proj: BF16
            tensors.push((
                format!("{p}self_attn.o_proj.weight"),
                Dtype::BF16,
                vec![h, q_w],
                rand_bf16_matrix(&mut rng, h, q_w, 0.1),
            ));

            // FFN: layer 0 SwiGLU (BF16), layer 1 DenseRelu2 (no gate_proj!)
            if l == 0 {
                tensors.push((
                    format!("{p}mlp.gate_proj.weight"),
                    Dtype::BF16,
                    vec![inter, h],
                    rand_bf16_matrix(&mut rng, inter, h, 0.1),
                ));
            }
            tensors.push((
                format!("{p}mlp.up_proj.weight"),
                Dtype::BF16,
                vec![inter, h],
                rand_bf16_matrix(&mut rng, inter, h, 0.1),
            ));
            tensors.push((
                format!("{p}mlp.down_proj.weight"),
                Dtype::BF16,
                vec![h, inter],
                rand_bf16_matrix(&mut rng, h, inter, 0.1),
            ));
        }
        tensors.push((
            "model.norm.weight".to_owned(),
            Dtype::BF16,
            vec![h],
            rand_bf16_matrix(&mut rng, 1, h, 0.1),
        ));
        write_safetensors(dir.path(), &tensors);

        let mut model = GenericCpuDecoderModel::load_with_spec(dir.path(), spec, 128, 2).unwrap();

        // Prefill with savepoint at 5 (> sliding_window=4), then fork at 5 to verify SWA snapshot restore!
        let p1 = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let r1 = model
            .prefill_slot_cached(0, &p1, &p1, &[], &[5], greedy())
            .unwrap();
        assert_eq!(r1.cached_tokens, 0);

        let p2 = [1u32, 2, 3, 4, 5, 11, 12];
        let r2 = model
            .prefill_slot_cached(0, &p2, &p2, &[], &[], greedy())
            .unwrap();
        assert_eq!(r2.cached_tokens, 5);

        // Fresh uncached prefill of p2 must produce identical next token!
        model.reset_slot(1);
        let fresh = model.prefill_slot(1, &p2, greedy()).unwrap();
        assert_eq!(r2.first_token, fresh);
    }
}
