//! Portable multi-threaded CPU [`DecoderBackend`] for [`GenericDecoderEngine`].
//!
//! Unconditionally compiled on all platforms (macOS, Linux, Windows, and CPU-only targets) with
//! zero GPU dependencies. Delegates all canonical dense decoder kernels (`RMSNorm`, `SwiGLU`,
//! `AddInplace`, `BF16` GEMM, `NVFP4` GEMV/GEMM/fused-SwiGLU/LM-head, `Argmax`, canonical
//! `QK-norm + RoPE + KV append`, and `GQA` attention) to [`laminar_runtime::cpu_rust::RustCpuRuntime`]
//! (NEON/AVX2/AVX-512, 0 ms compile, Kani/Miri-verified), and uses
//! [`laminar_runtime::cpu_pool::RustHybridPool`] for Siphon-specific non-canonical extensions
//! (`MXFP8`, `FP8`, `INT8`, `DenseRelu2`, partial/interleaved RoPE, and weighted QK-norm).

use std::{path::Path, time::Instant};

use anyhow::{Context as _, Result, bail, ensure};
use laminar_runtime::{
    cpu_pool::RustHybridPool,
    cpu_rust::{FP8_E4M3_LUT, RustCpuRuntime, RustCpuScalar, UE8M0_LUT, bf16_to_f32, f32_to_bf16},
};
use siphon::{
    DecoderArchSpec, FfnSpec, MixerSpec, NormKind, NormSpec, PosEncSpec, QkNormSpec,
    WeightNameScheme,
};

use crate::{
    decoder_engine::{
        DEFAULT_DECODER_PREFILL_CHUNK, DecoderBackend, DecoderKvMode, GenericDecoderEngine,
        MAX_DECODER_LOGIT_ROWS, norm_plus_one_flag,
    },
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{
        DeviceBuffer as _, GenericLayerWeights, LayerKvCache, LinearWeight, Nvfp4Linear,
    },
    weight_loader::{
        HostAllocator, HostEmbedTable, ShardIndex, load_bf16_vec, load_target_layer_weights,
        load_weight_matrix,
    },
};

/// Maximum concurrent request slots supported by [`CpuDecoderBackend`].
pub const MAX_GENERIC_CPU_BATCH: usize = MAX_DECODER_LOGIT_ROWS;

/// Rotary embedding element pairing layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeLayout {
    /// Standard GPT-NeoX / Llama / Qwen / Gemma half-split pairing `(i, i + rot_dim / 2)`.
    HalfSplit,
    /// Interleaved complex pairing `(2 * i, 2 * i + 1)`.
    Interleaved,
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

/// Execution engine bundling `RustCpuRuntime`, `RustHybridPool`, and a pre-filled `1.0` BF16
/// weight slice for weightless RMSNorm delegation.
struct CpuExec {
    runtime: RustCpuRuntime,
    pool: RustHybridPool,
    ones_bf16: Vec<u8>,
}

/// Portable multi-threaded CPU backend for [`GenericDecoderEngine`] powered by
/// [`RustCpuRuntime`] and [`RustHybridPool`].
pub struct CpuDecoderBackend {
    spec: DecoderArchSpec,
    exec: CpuExec,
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
    lm_bf16: Vec<u8>,
    logits_bytes: Vec<u8>,
    argmax_bytes: Vec<u8>,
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

        let configured_threads = std::env::var("SIPHON_CPU_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0);
        let runtime =
            configured_threads.map_or_else(RustCpuRuntime::new, RustCpuRuntime::with_threads);
        let pool =
            configured_threads.map_or_else(RustHybridPool::new, RustHybridPool::with_threads);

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
        let lm_bf16 = if matches!(lm_head, LinearWeight::Bf16 { .. }) {
            vec![0u8; logit_rows * spec.vocab * 2]
        } else {
            Vec::new()
        };
        let one_le = f32_to_bf16(1.0_f32).to_le_bytes();
        let mut ones_bf16 = Vec::with_capacity(h * 2);
        for _ in 0..h {
            ones_bf16.extend_from_slice(&one_le);
        }

        eprintln!(
            "[generic-cpu] loaded {} ({} layers, {}, {:.2} GiB weights, {:.1} MiB embed) in {:.2}s",
            spec.arch_name,
            spec.layers.len(),
            runtime.device_name(),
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
            lm_bf16,
            logits_bytes: vec![0u8; logit_rows * spec.vocab * 4],
            argmax_bytes: vec![0u8; logit_rows * 4],
            spec,
            exec: CpuExec {
                runtime,
                pool,
                ones_bf16,
            },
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
        reason = "executes one full CPU forward chunk across all layers via laminar_runtime::cpu_rust"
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
        let emb_bytes = n_toks * h * 2;

        // 1. Embedding gather (NVFP4 or BF16) + optional weightless norm / scale.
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
            let lw = &mut self.layers[l];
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

            // Pre-attention RMSNorm (`laminar_rmsnorm_bf16`).
            self.exec.rmsnorm_bf16(
                &mut self.residual[..emb_bytes],
                &mut lw.input_norm,
                &mut self.normed[..emb_bytes],
                n_toks,
                h,
                pre_mixer,
            )?;

            // Q, K, V, and optional output gate projections.
            self.exec.linear_bf16(
                &mut self.normed[..emb_bytes],
                &mut lw.q_proj,
                &mut self.q_buf[..n_toks * q_w * 2],
                n_toks,
            )?;
            self.exec.linear_bf16(
                &mut self.normed[..emb_bytes],
                &mut lw.k_proj,
                &mut self.k_buf[..n_toks * kv_w * 2],
                n_toks,
            )?;
            self.exec.linear_bf16(
                &mut self.normed[..emb_bytes],
                &mut lw.v_proj,
                &mut self.v_buf[..n_toks * kv_w * 2],
                n_toks,
            )?;
            if let Some(ref mut gp) = lw.attn_gate_proj {
                self.exec.linear_bf16(
                    &mut self.normed[..emb_bytes],
                    gp,
                    &mut self.gate_buf[..n_toks * q_w * 2],
                    n_toks,
                )?;
            }

            // Per-slot QK-norm + RoPE + KV append + GQA attention (`laminar_gqa_attn_bf16`).
            let canonical_qk = canonical_qk_norm_rope_params(qk_norm, pos_enc, head_dim);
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
                let key_cache = &mut kv_k[kv_base_bytes..kv_base_bytes + kv_span_bytes];
                let val_cache = &mut kv_v[kv_base_bytes..kv_base_bytes + kv_span_bytes];

                if let Some((eps, rope_theta, use_rope)) = canonical_qk {
                    use RustCpuScalar::{F32, U32};
                    self.exec.runtime.dispatch(
                        "laminar_qk_norm_rope_kv_append_bf16",
                        &mut [
                            &mut self.q_buf[q_off..q_off + q_len],
                            &mut self.k_buf[kv_off..kv_off + kv_len],
                            &mut self.v_buf[kv_off..kv_off + kv_len],
                            key_cache,
                            val_cache,
                        ],
                        &[
                            U32(pos0 as u32),
                            U32(rows_per_slice as u32),
                            U32(n_q as u32),
                            U32(n_kv as u32),
                            U32(head_dim as u32),
                            F32(eps),
                            F32(rope_theta),
                            U32(u32::from(use_rope)),
                            U32(kv_cap as u32),
                            U32(u32::from(is_ring)),
                        ],
                    )?;
                } else {
                    apply_qk_norm_rope_kv_append_fallback(
                        &mut self.q_buf[q_off..q_off + q_len],
                        &mut self.k_buf[kv_off..kv_off + kv_len],
                        &self.v_buf[kv_off..kv_off + kv_len],
                        key_cache,
                        val_cache,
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
                }

                {
                    use RustCpuScalar::{F32, U32};
                    self.exec.runtime.dispatch(
                        "laminar_gqa_attn_bf16",
                        &mut [
                            &mut self.q_buf[q_off..q_off + q_len],
                            key_cache,
                            val_cache,
                            &mut self.gate_buf[q_off..q_off + q_len],
                            &mut self.attn_out[q_off..q_off + q_len],
                        ],
                        &[
                            U32(pos0 as u32),
                            U32(rows_per_slice as u32),
                            U32(n_q as u32),
                            U32(n_kv as u32),
                            U32(head_dim as u32),
                            F32(attn_scale),
                            U32(window.unwrap_or(0) as u32),
                            U32(kv_cap as u32),
                            U32(u32::from(is_ring)),
                            U32(u32::from(output_gate)),
                        ],
                    )?;
                }
            }

            // O projection + optional post-attention norm + residual add.
            self.exec.linear_bf16(
                &mut self.attn_out[..n_toks * q_w * 2],
                &mut lw.o_proj,
                &mut self.sub_out[..emb_bytes],
                n_toks,
            )?;
            self.exec.post_norm_add(
                &mut self.residual[..emb_bytes],
                &mut self.sub_out[..emb_bytes],
                &mut self.normed[..emb_bytes],
                lspec
                    .post_mixer_norm
                    .map(|ns| (ns, lw.post_attn_norm.as_mut_slice())),
                n_toks,
                h,
            )?;

            // Pre-FFN RMSNorm.
            let pre_ffn_spec = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
            let pre_ffn_w = lw
                .pre_ffn_norm
                .as_deref_mut()
                .unwrap_or(lw.post_attn_norm.as_mut_slice());
            self.exec.rmsnorm_bf16(
                &mut self.residual[..emb_bytes],
                pre_ffn_w,
                &mut self.normed[..emb_bytes],
                n_toks,
                h,
                pre_ffn_spec,
            )?;

            // FFN (`DenseSwiGlu` with fused NVFP4 fast path, or `DenseRelu2`).
            let inter = match lspec.ffn {
                Some(FfnSpec::DenseSwiGlu { intermediate_size }) => {
                    let mlp_gate = lw
                        .mlp_gate
                        .as_mut()
                        .context("DenseSwiGlu layer missing mlp_gate")?;
                    let inter_bytes = n_toks * intermediate_size * 2;
                    if let (LinearWeight::Nvfp4(nv_gate), LinearWeight::Nvfp4(nv_up)) =
                        (&mut *mlp_gate, &mut lw.mlp_up)
                    {
                        self.exec.nvfp4_gate_up_swiglu(
                            &mut self.normed[..emb_bytes],
                            nv_gate,
                            nv_up,
                            &mut self.mlp_act[..inter_bytes],
                            n_toks,
                            intermediate_size,
                            h,
                        )?;
                    } else {
                        self.exec.linear_bf16(
                            &mut self.normed[..emb_bytes],
                            mlp_gate,
                            &mut self.mlp_gate_buf[..inter_bytes],
                            n_toks,
                        )?;
                        self.exec.linear_bf16(
                            &mut self.normed[..emb_bytes],
                            &mut lw.mlp_up,
                            &mut self.mlp_up_buf[..inter_bytes],
                            n_toks,
                        )?;
                        self.exec.runtime.dispatch(
                            "laminar_swiglu_bf16",
                            &mut [
                                &mut self.mlp_gate_buf[..inter_bytes],
                                &mut self.mlp_up_buf[..inter_bytes],
                                &mut self.mlp_act[..inter_bytes],
                            ],
                            &[RustCpuScalar::U32((n_toks * intermediate_size) as u32)],
                        )?;
                    }
                    intermediate_size
                }
                Some(FfnSpec::DenseRelu2 {
                    intermediate_size,
                    tanh_clamp,
                }) => {
                    let inter_bytes = n_toks * intermediate_size * 2;
                    self.exec.linear_bf16(
                        &mut self.normed[..emb_bytes],
                        &mut lw.mlp_up,
                        &mut self.mlp_up_buf[..inter_bytes],
                        n_toks,
                    )?;
                    relu2_bf16_cpu(
                        &self.exec.pool,
                        &self.mlp_up_buf[..inter_bytes],
                        tanh_clamp,
                        &mut self.mlp_act[..inter_bytes],
                    );
                    intermediate_size
                }
                _ => unreachable!("validated DenseSwiGlu or DenseRelu2"),
            };

            self.exec.linear_bf16(
                &mut self.mlp_act[..n_toks * inter * 2],
                &mut lw.mlp_down,
                &mut self.sub_out[..emb_bytes],
                n_toks,
            )?;
            self.exec.post_norm_add(
                &mut self.residual[..emb_bytes],
                &mut self.sub_out[..emb_bytes],
                &mut self.normed[..emb_bytes],
                lspec.post_ffn_norm.zip(lw.post_ffn_norm.as_deref_mut()),
                n_toks,
                h,
            )?;
        }

        // 3. Final RMSNorm + LM Head + output_multiplier + optional softcap + optional argmax.
        if compute_logits {
            let (rows, row_byte_off) = if all_rows_logits {
                (n_toks, 0usize)
            } else {
                (1usize, (n_toks - 1) * h * 2)
            };
            let norm_bytes = rows * h * 2;
            self.exec.rmsnorm_bf16(
                &mut self.residual[row_byte_off..row_byte_off + norm_bytes],
                &mut self.final_norm,
                &mut self.normed[..norm_bytes],
                rows,
                h,
                self.spec.final_norm,
            )?;
            self.exec.lm_head_logits(
                &mut self.normed[..norm_bytes],
                &mut self.lm_head,
                &mut self.lm_bf16,
                &mut self.logits_bytes[..rows * vocab * 4],
                rows,
                self.spec.lm_head.output_multiplier,
                self.spec.lm_head.logit_softcap,
            )?;
            if run_argmax {
                self.exec.runtime.dispatch(
                    "laminar_argmax_f32",
                    &mut [
                        &mut self.logits_bytes[..rows * vocab * 4],
                        &mut self.argmax_bytes[..rows * 4],
                    ],
                    &[
                        RustCpuScalar::U32(rows as u32),
                        RustCpuScalar::U32(vocab as u32),
                    ],
                )?;
            }
        }

        Ok(())
    }
}

impl DecoderBackend for CpuDecoderBackend {
    type VisionSpan = ();

    fn backend_name(&self) -> &'static str {
        "generic_decoder_cpu"
    }

    fn device_name(&self) -> String {
        self.exec.runtime.device_name()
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
        Ok(self.logits_bytes[..rows * self.spec.vocab * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
        Ok(self.argmax_bytes[..rows * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect())
    }

    fn read_argmax_one(&self) -> Result<u32> {
        Ok(u32::from_le_bytes(
            self.argmax_bytes[0..4].try_into().expect("4 bytes"),
        ))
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
// Canonical `RustCpuRuntime` Dispatchers & Siphon-Specific Fallback Helpers
// ---------------------------------------------------------------------------

impl CpuExec {
    fn rmsnorm_bf16(
        &mut self,
        x: &mut [u8],
        w: &mut [u8],
        y: &mut [u8],
        rows: usize,
        dim: usize,
        norm: NormSpec,
    ) -> Result<()> {
        use RustCpuScalar::{F32, U32};
        let w_buf = if matches!(norm.kind, NormKind::Weightless) {
            self.ones_bf16.as_mut_slice()
        } else {
            w
        };
        self.runtime.dispatch(
            "laminar_rmsnorm_bf16",
            &mut [x, w_buf, y],
            &[
                F32(norm.eps),
                U32(dim as u32),
                U32(rows as u32),
                U32(norm_plus_one_flag(norm.kind)),
            ],
        )
    }

    fn post_norm_add(
        &mut self,
        residual: &mut [u8],
        sub_out: &mut [u8],
        normed: &mut [u8],
        post_norm: Option<(NormSpec, &mut [u8])>,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        let add_src = if let Some((ns, w)) = post_norm {
            self.rmsnorm_bf16(sub_out, w, normed, rows, dim, ns)?;
            normed
        } else {
            sub_out
        };
        self.runtime.dispatch(
            "laminar_add_inplace_bf16",
            &mut [residual, add_src],
            &[RustCpuScalar::U32((rows * dim) as u32)],
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "fused NVFP4 gate+up+SwiGLU dispatch for both decode (m=1) and prefill (m>1)"
    )]
    fn nvfp4_gate_up_swiglu(
        &self,
        x_bf16: &mut [u8],
        nv_gate: &mut Nvfp4Linear<Vec<u8>>,
        nv_up: &mut Nvfp4Linear<Vec<u8>>,
        out_bf16: &mut [u8],
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<()> {
        use RustCpuScalar::{F32, U32};
        let mut bufs: [&mut [u8]; 6] = [
            x_bf16,
            nv_gate.w_u8.as_mut_slice(),
            nv_gate.sc_u8.as_mut_slice(),
            nv_up.w_u8.as_mut_slice(),
            nv_up.sc_u8.as_mut_slice(),
            out_bf16,
        ];
        if rows == 1 {
            self.runtime.dispatch(
                "laminar_gemv_nvfp4_gate_up_swiglu_bf16",
                &mut bufs,
                &[
                    F32(nv_gate.gs2),
                    F32(nv_up.gs2),
                    U32(out_dim as u32),
                    U32(in_dim as u32),
                ],
            )
        } else {
            self.runtime.dispatch(
                "laminar_gemm_nvfp4_gate_up_swiglu_bf16",
                &mut bufs,
                &[
                    F32(nv_gate.gs2),
                    F32(nv_up.gs2),
                    U32(rows as u32),
                    U32(out_dim as u32),
                    U32(in_dim as u32),
                ],
            )
        }
    }

    fn linear_bf16(
        &self,
        x_bf16: &mut [u8],
        weight: &mut LinearWeight<Vec<u8>>,
        out_bf16: &mut [u8],
        rows: usize,
    ) -> Result<()> {
        use RustCpuScalar::{F32, U32};
        let (out_dim, in_dim) = weight.dims();
        ensure!(
            x_bf16.len() == rows * in_dim * 2 && out_bf16.len() == rows * out_dim * 2,
            "linear buffer shape mismatch ({rows}x{in_dim} -> {rows}x{out_dim})"
        );
        match weight {
            LinearWeight::Bf16 { w, .. } => self.runtime.dispatch(
                "laminar_gemm_bf16",
                &mut [x_bf16, w.as_mut_slice(), out_bf16],
                &[U32(rows as u32), U32(out_dim as u32), U32(in_dim as u32)],
            ),
            LinearWeight::Nvfp4(nv) => {
                let mut bufs: [&mut [u8]; 4] = [
                    x_bf16,
                    nv.w_u8.as_mut_slice(),
                    nv.sc_u8.as_mut_slice(),
                    out_bf16,
                ];
                if rows == 1 {
                    self.runtime.dispatch(
                        "laminar_gemv_nvfp4_bf16",
                        &mut bufs,
                        &[F32(nv.gs2), U32(out_dim as u32), U32(in_dim as u32)],
                    )
                } else {
                    self.runtime.dispatch(
                        "laminar_gemm_nvfp4_bf16",
                        &mut bufs,
                        &[
                            F32(nv.gs2),
                            U32(rows as u32),
                            U32(out_dim as u32),
                            U32(in_dim as u32),
                        ],
                    )
                }
            }
            other => {
                extra_weight_gemm::<2>(&self.pool, x_bf16, other, out_bf16, rows, |v| {
                    f32_to_bf16(v).to_le_bytes()
                });
                Ok(())
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "LM head projection supporting NVFP4, BF16, MXFP8, FP8, and INT8 with multiplier and softcap"
    )]
    fn lm_head_logits(
        &self,
        x_bf16: &mut [u8],
        lm_head: &mut LinearWeight<Vec<u8>>,
        lm_bf16: &mut [u8],
        logits_bytes: &mut [u8],
        rows: usize,
        output_multiplier: f32,
        logit_softcap: Option<f32>,
    ) -> Result<()> {
        use RustCpuScalar::{F32, U32};
        let (vocab, in_dim) = lm_head.dims();
        ensure!(
            x_bf16.len() == rows * in_dim * 2 && logits_bytes.len() == rows * vocab * 4,
            "lm_head buffer shape mismatch"
        );
        let softcap = logit_softcap.filter(|&c| c > 0.0);
        let finalize = |raw: f32| {
            let v = raw * output_multiplier;
            softcap.map_or(v, |cap| cap * (v / cap).tanh())
        };
        match lm_head {
            LinearWeight::Nvfp4(nv) => self.runtime.dispatch(
                "laminar_lm_head_nvfp4_f32",
                &mut [
                    x_bf16,
                    nv.w_u8.as_mut_slice(),
                    nv.sc_u8.as_mut_slice(),
                    logits_bytes,
                ],
                &[
                    F32(nv.gs2),
                    F32(output_multiplier),
                    F32(softcap.unwrap_or(0.0)),
                    U32(rows as u32),
                    U32(vocab as u32),
                    U32(in_dim as u32),
                ],
            ),
            LinearWeight::Bf16 { w, .. } => {
                let bf16_slice = &mut lm_bf16[..rows * vocab * 2];
                self.runtime.dispatch(
                    "laminar_gemm_bf16",
                    &mut [x_bf16, w.as_mut_slice(), bf16_slice],
                    &[U32(rows as u32), U32(vocab as u32), U32(in_dim as u32)],
                )?;
                for (src, dst) in bf16_slice
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(logits_bytes.as_chunks_mut::<4>().0.iter_mut())
                {
                    *dst = finalize(bf16_to_f32(u16::from_le_bytes(*src))).to_le_bytes();
                }
                Ok(())
            }
            other => {
                extra_weight_gemm::<4>(&self.pool, x_bf16, other, logits_bytes, rows, |raw| {
                    finalize(raw).to_le_bytes()
                });
                Ok(())
            }
        }
    }
}

#[inline]
fn decode_bf16_slice(src: &[u8], dst: &mut [f32]) {
    for (ch, out) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
        *out = bf16_to_f32(u16::from_le_bytes(*ch));
    }
}

/// Parallel `RustHybridPool` matmul fallback for Siphon-specific non-canonical weight formats
/// (`MXFP8`, `FP8`, `INT8`), parameterized by output element width (`2` for BF16, `4` for F32).
fn extra_weight_gemm<const ELEM_BYTES: usize>(
    pool: &RustHybridPool,
    x_bf16: &[u8],
    weight: &LinearWeight<Vec<u8>>,
    out_bytes: &mut [u8],
    rows: usize,
    encode: impl Fn(f32) -> [u8; ELEM_BYTES] + Sync,
) {
    let (out_dim, in_dim) = weight.dims();
    if rows == 1 {
        let mut x_row = vec![0.0_f32; in_dim];
        decode_bf16_slice(x_bf16, &mut x_row);
        pool.parallel_chunks_mut(out_bytes, ELEM_BYTES, 16, |lo_n, y_sub, _| {
            for (local_n, slot) in y_sub.as_chunks_mut::<ELEM_BYTES>().0.iter_mut().enumerate() {
                *slot = encode(dot_extra_weight_row(&x_row, weight, lo_n + local_n));
            }
        });
    } else {
        let row_bytes = out_dim * ELEM_BYTES;
        pool.parallel_chunks_mut(out_bytes, row_bytes, 1, |lo_m, y_sub, scratch| {
            let x_row = scratch.f32_slice(in_dim);
            for (local_m, y_row) in y_sub.chunks_exact_mut(row_bytes).enumerate() {
                let m = lo_m + local_m;
                decode_bf16_slice(&x_bf16[m * in_dim * 2..(m + 1) * in_dim * 2], x_row);
                for (n, slot) in y_row.as_chunks_mut::<ELEM_BYTES>().0.iter_mut().enumerate() {
                    *slot = encode(dot_extra_weight_row(x_row, weight, n));
                }
            }
        });
    }
}

/// Computes `dot(x_row, w_row)` for Siphon-specific non-canonical formats (`MXFP8`, `FP8`, `INT8`).
#[inline]
fn dot_extra_weight_row(x_row: &[f32], weight: &LinearWeight<Vec<u8>>, n: usize) -> f32 {
    match weight {
        LinearWeight::Mxfp8 { q, s, in_dim, .. } => {
            let k = *in_dim;
            let n_blk = k / 32;
            let q_row = &q[n * k..(n + 1) * k];
            let s_row = &s[n * n_blk..(n + 1) * n_blk];
            let mut acc = 0.0_f32;
            for (blk, &sb) in s_row.iter().enumerate() {
                let sc = UE8M0_LUT[usize::from(sb)];
                let q_blk = &q_row[blk * 32..(blk + 1) * 32];
                let x_blk = &x_row[blk * 32..(blk + 1) * 32];
                let mut bdot = 0.0_f32;
                for j in 0..32 {
                    bdot = x_blk[j].mul_add(FP8_E4M3_LUT[usize::from(q_blk[j])], bdot);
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
            if s_len == 1 || s_len == *out_dim {
                let s_off = if s_len == 1 { 0 } else { n * 4 };
                let sc = f32::from_le_bytes(s[s_off..s_off + 4].try_into().expect("4 bytes"));
                let mut dot = 0.0_f32;
                for j in 0..k {
                    dot = x_row[j].mul_add(FP8_E4M3_LUT[usize::from(q_row[j])], dot);
                }
                dot * sc
            } else {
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
                        bdot = x_row[j].mul_add(FP8_E4M3_LUT[usize::from(q_row[j])], bdot);
                    }
                    acc = bdot.mul_add(sc, acc);
                }
                acc
            }
        }
        LinearWeight::Int8 { q, s, in_dim, .. } => {
            let k = *in_dim;
            let q_row = &q[n * k..(n + 1) * k];
            let s_off = if s.len() == 4 { 0 } else { n * 4 };
            let sc = f32::from_le_bytes(s[s_off..s_off + 4].try_into().expect("4 bytes"));
            let mut dot = 0.0_f32;
            for j in 0..k {
                let wv = f32::from(q_row[j].cast_signed());
                dot = x_row[j].mul_add(wv, dot);
            }
            dot * sc
        }
        LinearWeight::Bf16 { .. } | LinearWeight::Nvfp4(_) => {
            unreachable!("BF16 and NVFP4 are dispatched via RustCpuRuntime")
        }
    }
}

fn relu2_bf16_cpu(pool: &RustHybridPool, up: &[u8], tanh_clamp: Option<f32>, out: &mut [u8]) {
    let clamp = tanh_clamp.filter(|&c| c > 0.0);
    pool.parallel_chunks_mut(out, 2, 256, |lo, out_sub, _| {
        let up_pairs = up[lo * 2..lo * 2 + out_sub.len()].as_chunks::<2>().0;
        for (uch, och) in up_pairs.iter().zip(out_sub.as_chunks_mut::<2>().0) {
            let z = bf16_to_f32(u16::from_le_bytes(*uch));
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
            *och = f32_to_bf16(act).to_le_bytes();
        }
    });
}

/// Returns `Some((eps, rope_theta, use_rope))` when `(qk_norm, pos_enc, head_dim)` matches
/// `RustCpuRuntime::laminar_qk_norm_rope_kv_append_bf16` (weightless QK-norm + full half-split
/// RoPE or NoPE).
fn canonical_qk_norm_rope_params(
    qk_norm: QkNormSpec,
    pos_enc: &PosEncSpec,
    head_dim: usize,
) -> Option<(f32, f32, bool)> {
    let QkNormSpec::Weightless { eps, .. } = qk_norm else {
        return None;
    };
    if !head_dim.is_multiple_of(2) {
        return None;
    }
    match *pos_enc {
        PosEncSpec::None => Some((eps, 1.0, false)),
        PosEncSpec::Rope {
            theta,
            partial_rotary_factor,
        }
        | PosEncSpec::MRope {
            theta,
            partial_rotary_factor,
            interleaved: false,
            ..
        } => {
            #[expect(
                clippy::cast_sign_loss,
                reason = "head_dim and clamped partial_rotary_factor are non-negative"
            )]
            let rd = (((head_dim as f64) * partial_rotary_factor.max(0.0)).round() as usize)
                .min(head_dim)
                & !1usize;
            (rd == head_dim).then_some((eps, theta as f32, true))
        }
        PosEncSpec::MRope {
            interleaved: true, ..
        }
        | PosEncSpec::RelativeBias { .. } => None,
    }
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
        let x0 = f64::from(bf16_to_f32(u16::from_le_bytes([
            head_bytes[o0],
            head_bytes[o0 + 1],
        ])));
        let x1 = f64::from(bf16_to_f32(u16::from_le_bytes([
            head_bytes[o1],
            head_bytes[o1 + 1],
        ])));
        let r0 = (x0 * cs - x1 * sn) as f32;
        let r1 = (x1 * cs + x0 * sn) as f32;
        head_bytes[o0..o0 + 2].copy_from_slice(&f32_to_bf16(r0).to_le_bytes());
        head_bytes[o1..o1 + 2].copy_from_slice(&f32_to_bf16(r1).to_le_bytes());
    }
}

fn apply_qk_head_norm(
    vec_bytes: &mut [u8],
    head_dim: usize,
    qk_norm: QkNormSpec,
    w_bytes: Option<&[u8]>,
) {
    if matches!(qk_norm, QkNormSpec::None) {
        return;
    }
    let ss: f32 = vec_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .fold(0.0_f32, |acc, ch| {
            let v = bf16_to_f32(u16::from_le_bytes(*ch));
            v.mul_add(v, acc)
        });
    match qk_norm {
        QkNormSpec::None => {}
        QkNormSpec::L2Clip { threshold } => {
            let norm = ss.sqrt();
            if norm > threshold && norm > 0.0 {
                let scale = threshold / norm;
                for ch in vec_bytes.as_chunks_mut::<2>().0 {
                    *ch = f32_to_bf16(bf16_to_f32(u16::from_le_bytes(*ch)) * scale).to_le_bytes();
                }
            }
        }
        QkNormSpec::Weightless { eps, .. } => {
            let inv = 1.0_f32 / (ss / head_dim as f32 + eps).sqrt();
            for ch in vec_bytes.as_chunks_mut::<2>().0 {
                *ch = f32_to_bf16(bf16_to_f32(u16::from_le_bytes(*ch)) * inv).to_le_bytes();
            }
        }
        QkNormSpec::RmsNorm { eps, .. } => {
            let inv = 1.0_f32 / (ss / head_dim as f32 + eps).sqrt();
            if let Some(wb) = w_bytes {
                for (ch, wch) in vec_bytes
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(wb.as_chunks::<2>().0)
                {
                    let v = bf16_to_f32(u16::from_le_bytes(*ch)) * inv;
                    let w = bf16_to_f32(u16::from_le_bytes(*wch));
                    *ch = f32_to_bf16(v * w).to_le_bytes();
                }
            }
        }
    }
}

/// Fallback QK-norm + RoPE/NoPE + BF16 KV append for Siphon-specific non-canonical variants
/// (`QkNormSpec::None` / `L2Clip` / weighted `RmsNorm`, partial RoPE, or interleaved M-RoPE).
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "handles weighted/clipped QK-norm, partial RoPE, and interleaved M-RoPE fallback"
)]
fn apply_qk_norm_rope_kv_append_fallback(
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
    let (theta, factor, layout) = match *pos_enc {
        PosEncSpec::Rope {
            theta,
            partial_rotary_factor,
        } => (theta, partial_rotary_factor, RopeLayout::HalfSplit),
        PosEncSpec::MRope {
            theta,
            partial_rotary_factor,
            interleaved,
            ..
        } => (
            theta,
            partial_rotary_factor,
            if interleaved {
                RopeLayout::Interleaved
            } else {
                RopeLayout::HalfSplit
            },
        ),
        PosEncSpec::None | PosEncSpec::RelativeBias { .. } => (1.0, 0.0, RopeLayout::HalfSplit),
    };
    #[expect(
        clippy::cast_sign_loss,
        reason = "head_dim and clamped partial_rotary_factor are non-negative"
    )]
    let rot_dim = (((head_dim as f64) * factor.max(0.0)).round() as usize).min(head_dim) & !1usize;
    let half_rot = rot_dim / 2;
    let head_bytes = head_dim * 2;
    let kv_row_bytes = n_kv * head_bytes;

    for t in 0..n_toks {
        let pos = (pos0 + t) as f64;
        for h in 0..n_q {
            let off = (t * n_q + h) * head_bytes;
            let slice = &mut q_bytes[off..off + head_bytes];
            apply_qk_head_norm(slice, head_dim, qk_norm, q_norm_w);
            if half_rot > 0 {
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
            apply_qk_head_norm(slice, head_dim, qk_norm, k_norm_w);
            if half_rot > 0 {
                apply_rope_head_bf16(slice, pos, theta, half_rot, layout);
            }
            let dst_off = dst_row_off + h * head_bytes;
            kv_k_bytes[dst_off..dst_off + head_bytes].copy_from_slice(slice);
            kv_v_bytes[dst_off..dst_off + head_bytes]
                .copy_from_slice(&v_bytes[off..off + head_bytes]);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, fs};

    use half::bf16;
    use safetensors::{Dtype, tensor::TensorView};
    use siphon::{BatchModel as _, SamplingParams};

    use super::*;
    use crate::host_sampling::argmax_f32;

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

    struct BackendTrace {
        prefill_logits: Vec<f32>,
        decode_logits: Vec<Vec<f32>>,
        gen_tokens: Vec<u32>,
        batch_prefill_tokens: [u32; 2],
        batch_decode_tokens: Vec<Vec<u32>>,
    }

    fn run_backend_trace<B: DecoderBackend>(
        engine: &mut GenericDecoderEngine<B>,
        prompt: &[u32],
        decode_steps: usize,
        slot0_prompt: &[u32],
        slot1_prompt: &[u32],
    ) -> BackendTrace {
        let prefill_logits = engine.prefill(prompt).unwrap();
        let mut cur = argmax_f32(&prefill_logits);
        let mut gen_tokens = Vec::with_capacity(decode_steps + 1);
        gen_tokens.push(cur);
        let mut decode_logits = Vec::with_capacity(decode_steps);
        for _ in 0..decode_steps {
            let logits = engine.step(cur).unwrap();
            cur = argmax_f32(&logits);
            gen_tokens.push(cur);
            decode_logits.push(logits);
        }

        engine.reset_slot(0);
        engine.reset_slot(1);
        let t0 = engine.prefill_slot(0, slot0_prompt, greedy()).unwrap();
        let t1 = engine.prefill_slot(1, slot1_prompt, greedy()).unwrap();
        let mut b_toks = vec![t0, t1];
        let mut batch_decode_tokens = Vec::with_capacity(3);
        for _ in 0..3 {
            b_toks = engine
                .step_batch_tokens(&[0, 1], &b_toks, &[greedy(), greedy()])
                .unwrap();
            batch_decode_tokens.push(b_toks.clone());
        }

        BackendTrace {
            prefill_logits,
            decode_logits,
            gen_tokens,
            batch_prefill_tokens: [t0, t1],
            batch_decode_tokens,
        }
    }

    /// Asserts exact greedy token parity and bounded `max_abs_logit_diff < 5e-2` across prefill,
    /// multi-step autoregressive decode, and 2-slot batched decode between two backend traces.
    fn assert_traces_parity(
        ckpt_label: &str,
        name_a: &str,
        a: &BackendTrace,
        name_b: &str,
        b: &BackendTrace,
        prompt_len: usize,
    ) -> f32 {
        let label = format!("{ckpt_label} {name_a} vs {name_b}");
        let mut worst_diff = 0.0_f32;

        // 1. Prefill parity
        let pre_diff = max_abs_diff(&a.prefill_logits, &b.prefill_logits);
        worst_diff = worst_diff.max(pre_diff);
        let a_tok0 = argmax_f32(&a.prefill_logits);
        let b_tok0 = argmax_f32(&b.prefill_logits);
        assert_eq!(
            a_tok0, b_tok0,
            "[{label}] prefill greedy token mismatch: {name_a}={a_tok0} {name_b}={b_tok0} (max_abs={pre_diff:.5})"
        );
        assert!(
            pre_diff < 5e-2,
            "[{label}] prefill max_abs_logit_diff {pre_diff:.5} >= 5e-2"
        );

        // 2. Multi-step autoregressive decode parity
        assert_eq!(a.decode_logits.len(), b.decode_logits.len());
        for (step_idx, (la, lb)) in a.decode_logits.iter().zip(&b.decode_logits).enumerate() {
            let diff = max_abs_diff(la, lb);
            worst_diff = worst_diff.max(diff);
            let ta = argmax_f32(la);
            let tb = argmax_f32(lb);
            assert_eq!(
                ta, tb,
                "[{label}] decode step {step_idx} greedy token mismatch: {name_a}={ta} {name_b}={tb} (max_abs={diff:.5})"
            );
            assert!(
                diff < 5e-2,
                "[{label}] decode step {step_idx} max_abs_logit_diff {diff:.5} >= 5e-2"
            );
        }
        assert_eq!(
            a.gen_tokens, b.gen_tokens,
            "[{label}] generated token sequence mismatch"
        );

        // 3. Multi-slot batched decode parity
        assert_eq!(
            a.batch_prefill_tokens, b.batch_prefill_tokens,
            "[{label}] batch prefill token mismatch: {name_a}={:?} {name_b}={:?}",
            a.batch_prefill_tokens, b.batch_prefill_tokens
        );
        assert_eq!(
            a.batch_decode_tokens, b.batch_decode_tokens,
            "[{label}] batched decode mismatch: {name_a}={:?} {name_b}={:?}",
            a.batch_decode_tokens, b.batch_decode_tokens
        );

        eprintln!(
            "[parity-oracle] {label}: PASS | prefill={prompt_len} decode={} batch=2x3 | max_abs_logit_diff={worst_diff:.6} | tokens={:?}",
            a.decode_logits.len(),
            a.gen_tokens,
        );
        worst_diff
    }

    #[cfg(feature = "vulkan")]
    fn vulkan_16bit_available() -> bool {
        if !laminar_runtime::vulkan::VulkanRuntime::is_available() {
            return false;
        }
        match laminar_runtime::vulkan::VulkanRuntime::new() {
            Ok(rt) => rt.device_info().supports_16bit_storage,
            Err(err) => {
                eprintln!("[parity-oracle] Vulkan runtime init failed ({err}); skipping Vulkan");
                false
            }
        }
    }

    #[cfg(feature = "vulkan")]
    fn try_load_vulkan_model(
        dir: &Path,
        capacity: usize,
        max_batch: usize,
    ) -> Option<crate::decoder_engine::GenericVulkanDecoderModel> {
        if !vulkan_16bit_available() {
            eprintln!(
                "[parity-oracle] no Vulkan 1.3+ device with 16-bit storage on this host; skipping Vulkan leg"
            );
            return None;
        }
        Some(
            crate::decoder_engine::GenericVulkanDecoderModel::load(dir, capacity, max_batch)
                .expect("GenericVulkanDecoderModel::load on Vulkan 1.3+ 16-bit-storage device"),
        )
    }

    /// Runs the full cross-backend parity oracle on `dir` (`RustCpu` + native GPU backend
    /// `CUDA`/`Metal` + live `Vulkan` when `--features vulkan` and a 16-bit-storage Vulkan
    /// device are present), asserting pairwise exact token match and bounded logit diff.
    fn run_cross_backend_parity_oracle(
        ckpt_label: &str,
        dir: &Path,
        prompt: &[u32],
        decode_steps: usize,
        slot0_prompt: &[u32],
        slot1_prompt: &[u32],
    ) {
        let mut cpu = GenericCpuDecoderModel::load(dir, 128, 2).unwrap();
        let cpu_trace =
            run_backend_trace(&mut cpu, prompt, decode_steps, slot0_prompt, slot1_prompt);

        #[cfg(target_os = "macos")]
        let native_pair = {
            let mut metal =
                crate::decoder_engine::GenericMetalDecoderModel::load(dir, 128, 2).unwrap();
            let metal_trace =
                run_backend_trace(&mut metal, prompt, decode_steps, slot0_prompt, slot1_prompt);
            let diff = assert_traces_parity(
                ckpt_label,
                "RustCpu",
                &cpu_trace,
                "Metal",
                &metal_trace,
                prompt.len(),
            );
            Some(("Metal", metal_trace, diff))
        };

        #[cfg(any(target_os = "linux", target_os = "windows"))]
        let native_pair = {
            let mut cuda =
                crate::decoder_engine::GenericCudaDecoderModel::load(dir, 128, 2).unwrap();
            let cuda_trace =
                run_backend_trace(&mut cuda, prompt, decode_steps, slot0_prompt, slot1_prompt);
            let diff = assert_traces_parity(
                ckpt_label,
                "RustCpu",
                &cpu_trace,
                "CUDA",
                &cuda_trace,
                prompt.len(),
            );
            Some(("CUDA", cuda_trace, diff))
        };

        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        let native_pair: Option<(&'static str, BackendTrace, f32)> = {
            assert_eq!(cpu_trace.prefill_logits.len(), 64);
            None
        };

        #[cfg(feature = "vulkan")]
        if let Some(mut vulkan) = try_load_vulkan_model(dir, 128, 2) {
            let vk_trace = run_backend_trace(
                &mut vulkan,
                prompt,
                decode_steps,
                slot0_prompt,
                slot1_prompt,
            );
            let cpu_vs_vk = assert_traces_parity(
                ckpt_label,
                "RustCpu",
                &cpu_trace,
                "Vulkan",
                &vk_trace,
                prompt.len(),
            );
            if let Some((native_name, ref native_trace, cpu_vs_native)) = native_pair {
                let native_vs_vk = assert_traces_parity(
                    ckpt_label,
                    native_name,
                    native_trace,
                    "Vulkan",
                    &vk_trace,
                    prompt.len(),
                );
                eprintln!(
                    "[parity-oracle-3way] {ckpt_label}: RustCpu == {native_name} == Vulkan PASS | \
                     cpu_vs_{native_name}={cpu_vs_native:.6} cpu_vs_Vulkan={cpu_vs_vk:.6} \
                     {native_name}_vs_Vulkan={native_vs_vk:.6} | tokens={:?}",
                    cpu_trace.gen_tokens,
                );
            }
        }

        #[cfg(not(feature = "vulkan"))]
        let _ = native_pair;
    }

    #[test]
    fn cpu_vs_gpu_end_to_end_parity_qwen3_bf16() {
        let dir = tempfile::tempdir().unwrap();
        write_synthetic_qwen3_bf16_ckpt(dir.path());

        let prompt = [3u32, 17, 42, 7, 29, 51];
        let s0 = [5u32, 11, 23, 37, 41];
        let s1 = [9u32, 19, 31];
        run_cross_backend_parity_oracle("qwen3_bf16", dir.path(), &prompt, 4, &s0, &s1);
    }

    #[test]
    fn cpu_vs_gpu_end_to_end_parity_muse_glimmer_nvfp4_swa_wrap() {
        let dir = tempfile::tempdir().unwrap();
        write_synthetic_muse_glimmer_nvfp4_ckpt(dir.path());

        // 38 tokens > swa_ring_cap (4 + 32 = 36) -> exercises BOTH SWA window masking AND ring wrap!
        let prompt: Vec<u32> = (0u32..38).map(|i| (i * 7 + 3) % 64).collect();
        let s0: Vec<u32> = (0u32..37).map(|i| (i * 5 + 1) % 64).collect();
        let s1 = [12u32, 24, 36, 48, 60];
        run_cross_backend_parity_oracle(
            "muse_glimmer_nvfp4_swa_wrap",
            dir.path(),
            &prompt,
            4,
            &s0,
            &s1,
        );
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_vs_cpu_and_cuda_end_to_end_safetensors_parity() {
        if !vulkan_16bit_available() {
            eprintln!(
                "[parity-oracle] skipping vulkan_vs_cpu_and_cuda_end_to_end_safetensors_parity: \
                 no Vulkan 1.3+ device with 16-bit storage available"
            );
            return;
        }

        // 1. Qwen 3 BF16 (QK-norm + RoPE + SwiGLU + multi-slot batching)
        let qwen_dir = tempfile::tempdir().unwrap();
        write_synthetic_qwen3_bf16_ckpt(qwen_dir.path());
        run_cross_backend_parity_oracle(
            "qwen3_bf16",
            qwen_dir.path(),
            &[3u32, 17, 42, 7, 29, 51],
            4,
            &[5u32, 11, 23, 37, 41],
            &[9u32, 19, 31],
        );

        // 2. Muse Glimmer NVFP4 + SWA ring wrap (38 tokens > swa_ring_cap 36)
        let mg_dir = tempfile::tempdir().unwrap();
        write_synthetic_muse_glimmer_nvfp4_ckpt(mg_dir.path());
        let prompt: Vec<u32> = (0u32..38).map(|i| (i * 7 + 3) % 64).collect();
        let s0: Vec<u32> = (0u32..37).map(|i| (i * 5 + 1) % 64).collect();
        run_cross_backend_parity_oracle(
            "muse_glimmer_nvfp4_swa_wrap",
            mg_dir.path(),
            &prompt,
            4,
            &s0,
            &[12u32, 24, 36, 48, 60],
        );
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
