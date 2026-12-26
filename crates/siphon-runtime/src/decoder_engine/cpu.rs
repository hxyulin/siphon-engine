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
    DecoderArchSpec, DecoderKvMode, FfnSpec, MixerSpec, MoeActivation, NormKind, NormSpec,
    PosEncSpec, QkNormSpec, RouterKind, SparseAttnKind,
};

use crate::{
    decoder_engine::{
        DEFAULT_DECODER_PREFILL_CHUNK, DecoderBackend, DecoderKvAddressing, DecoderLoadOptions,
        GenericDecoderEngine, MAX_DECODER_LOGIT_ROWS, StageInput, StageRange, norm_plus_one_flag,
    },
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{
        GenericFfnWeights, GenericLayerWeights, GenericMixerWeights, LayerKvCache, LinearWeight,
        Nvfp4Linear, StackedExpertWeights,
    },
    lora::{LoraAdapter, LoraTargetModule, apply_lora_bf16},
    weight_loader::{HostAllocator, HostEmbedTable, TpShard},
};

use super::common::{
    DecoderDimSummary, DecoderScratchSizes, GdpGeom, LoadedDecoderWeights,
    allocate_layer_kv_caches, apply_max_layers, copy_global_kv_rows_to_host,
    copy_layer_kv_snapshot_to_host, decoder_weight_bytes, global_kv_planes,
    impl_decoder_backend_basics, le_bytes_to_f32_vec, le_bytes_to_u32_vec,
    load_decoder_core_weights_sharded_quantized, load_host_embed_for_stage, lora_needs_sep_mlp,
    mamba_snapshot_layout, need_sep_mlp, open_decoder_checkpoint, resolve_logits_rows,
    resolve_prefill_chunk, resolve_stage, restore_global_kv_rows_from_host,
    restore_layer_kv_snapshot_from_host, swa_snapshot_layout, validate_read_hidden_bf16,
    validate_stage_load_opts,
};
use super::dfly2_cpu::Dfly2CpuState;
use super::hy41_cpu::{
    hy41_router_group_topk_cpu, ihc_embed_expand_bf16_cpu, ihc_post_inject_bf16_cpu,
    ihc_pre_mix_bf16_cpu, run_mla_slice_cpu, run_stacked_swiglu_moe_cpu,
};
use super::layer_plan::{KvSlotSlice, KvSlotSlices, resolve_monolithic_bf16_kv_mut};
use super::mistral5_cpu::{
    dsa_idx_k_norm_append_cpu, dsa_indexer_topk_cpu, dsa_kv_append_cpu, dsa_mqa_attention_cpu,
    embed_wide_init_cpu, gdp_step_cpu, layernorm_bf16_cpu, moe_bf16_w1_clamped_relu2_cpu,
    wide_residual_op_cpu,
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

/// Returns `true` if `spec` is executable by [`CpuDecoderBackend`].
#[must_use]
pub fn is_dense_cpu_supported(spec: &DecoderArchSpec) -> bool {
    spec.is_generic_decoder_supported()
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
    stage: StageRange,
    exec: CpuExec,
    embed_tokens: Option<HostEmbedTable>,
    layers: Vec<GenericLayerWeights<Vec<u8>>>,
    final_norm: Option<Vec<u8>>,
    final_read_logit: Option<[f32; 4]>,
    hc_head: Option<crate::linear_weights::GenericIhcWeights<Vec<u8>>>,
    lm_head: Option<LinearWeight<Vec<u8>>>,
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
    mamba_proj_buf: Vec<u8>,
    mamba_conv_out: Vec<u8>,
    mamba_ssm_out: Vec<u8>,
    mamba_norm_out: Vec<u8>,
    moe_router_logits: Vec<u8>,
    moe_topk_ids: Vec<u8>,
    moe_topk_weights: Vec<u8>,
    moe_expert_hidden: Vec<u8>,
    moe_shared_out: Vec<u8>,
    moe_latent_in: Vec<u8>,
    moe_latent_out: Vec<u8>,
    wide_streams: Vec<u8>,
    wide_normed2: Vec<u8>,
    ihc_streams: Vec<u8>,
    ihc_post: Vec<u8>,
    gdp_qkv_buf: Vec<u8>,
    gdp_db_buf: Vec<u8>,
    mixer_tmp: Vec<u8>,
    dsa_idx_q_norm: Vec<u8>,
    dsa_idx_q: Vec<u8>,
    dsa_idx_kw: Vec<u8>,
    dsa_topk: Vec<u8>,
    lm_bf16: Vec<u8>,
    logits_bytes: Vec<u8>,
    argmax_bytes: Vec<u8>,
    dfly2: Option<Dfly2CpuState>,
    last_chunk_normed: Vec<u8>,
    last_anchor_hidden: Vec<Vec<u8>>,
    lora: Option<LoraAdapter>,
    lora_token_mask: Option<Vec<bool>>,
}

/// Complete portable CPU runtime for any generic [`DecoderArchSpec`] checkpoint.
pub type GenericCpuDecoderModel =
    GenericDecoderEngine<super::HybridDecoderBackend<CpuDecoderBackend>>;

impl GenericCpuDecoderModel {
    /// Auto-detects `config.json`, loads weights (`BF16`, `NVFP4`, `MXFP8`, `FP8`, or `INT8`),
    /// allocates KV caches, and constructs a ready-to-run [`GenericCpuDecoderModel`].
    pub fn load(model_dir: impl AsRef<Path>, capacity: usize, max_batch: usize) -> Result<Self> {
        Self::load_with_options(model_dir, DecoderLoadOptions::bf16(capacity, max_batch))
    }

    /// Auto-detects `config.json` and loads a CPU decoder according to `opts`.
    pub fn load_with_options(
        model_dir: impl AsRef<Path>,
        opts: DecoderLoadOptions<'_>,
    ) -> Result<Self> {
        let dir = model_dir.as_ref();
        let spec = DecoderArchSpec::from_hf_config_json(dir)?;
        let max_batch = opts.max_batch.clamp(1, MAX_GENERIC_CPU_BATCH);
        if super::Dsv41GenericBackend::is_deepseek_v41(&spec) {
            let dsv = super::Dsv41GenericBackend::load_cpu(dir, spec, opts)?;
            let cap = dsv.capacity();
            let max_chunk = dsv.max_chunk();
            return Self::from_backend(
                super::HybridDecoderBackend::DeepSeekV41(Box::new(dsv)),
                cap,
                max_batch,
                max_chunk,
            );
        }
        let backend = CpuDecoderBackend::load_with_spec_and_options(dir, spec, opts)?;
        let cap = backend.capacity;
        let max_chunk = backend.max_chunk;
        Self::from_backend(
            super::HybridDecoderBackend::Native(backend),
            cap,
            max_batch,
            max_chunk,
        )
    }

    /// Loads a checkpoint on CPU using an explicit [`DecoderArchSpec`] override.
    pub fn load_with_spec(
        model_dir: impl AsRef<Path>,
        spec: DecoderArchSpec,
        capacity: usize,
        max_batch: usize,
    ) -> Result<Self> {
        let dir = model_dir.as_ref();
        let opts = DecoderLoadOptions::bf16(capacity, max_batch);
        let max_batch = max_batch.clamp(1, MAX_GENERIC_CPU_BATCH);
        if super::Dsv41GenericBackend::is_deepseek_v41(&spec) {
            let dsv = super::Dsv41GenericBackend::load_cpu(dir, spec, opts)?;
            let cap = dsv.capacity();
            let max_chunk = dsv.max_chunk();
            return Self::from_backend(
                super::HybridDecoderBackend::DeepSeekV41(Box::new(dsv)),
                cap,
                max_batch,
                max_chunk,
            );
        }
        let backend = CpuDecoderBackend::load_with_spec_and_options(dir, spec, opts)?;
        let cap = backend.capacity;
        let max_chunk = backend.max_chunk;
        Self::from_backend(
            super::HybridDecoderBackend::Native(backend),
            cap,
            max_batch,
            max_chunk,
        )
    }
}

impl CpuDecoderBackend {
    /// Loads a dense Hugging Face checkpoint onto CPU RAM driven by `config.json`.
    pub fn load(model_dir: &Path, capacity: usize, max_batch: usize) -> Result<Self> {
        Self::load_with_options(model_dir, DecoderLoadOptions::bf16(capacity, max_batch))
    }

    /// Loads a dense Hugging Face checkpoint (or pipeline stage) onto CPU RAM according to `opts`.
    pub fn load_with_options(model_dir: &Path, opts: DecoderLoadOptions<'_>) -> Result<Self> {
        let spec = DecoderArchSpec::from_hf_config_json(model_dir)?;
        Self::load_with_spec_and_options(model_dir, spec, opts)
    }

    /// Loads a dense checkpoint onto CPU RAM using an explicit [`DecoderArchSpec`].
    pub fn load_with_spec(
        model_dir: &Path,
        spec: DecoderArchSpec,
        capacity: usize,
        max_batch: usize,
    ) -> Result<Self> {
        Self::load_with_spec_and_options(
            model_dir,
            spec,
            DecoderLoadOptions::bf16(capacity, max_batch),
        )
    }

    /// Loads a dense checkpoint (or pipeline stage) onto CPU RAM using an explicit
    /// [`DecoderArchSpec`] and [`DecoderLoadOptions`].
    #[expect(
        clippy::too_many_lines,
        reason = "loads DecoderArchSpec stage weights, KV caches, and activation scratch buffers onto CPU"
    )]
    pub fn load_with_spec_and_options(
        model_dir: &Path,
        mut spec: DecoderArchSpec,
        opts: DecoderLoadOptions<'_>,
    ) -> Result<Self> {
        let t0 = Instant::now();
        spec.validate()?;
        ensure!(
            is_dense_cpu_supported(&spec),
            "CpuDecoderBackend requires a dense GQA architecture (DenseSwiGlu or DenseRelu2), got `{}`",
            spec.arch_name
        );
        apply_max_layers(&mut spec, opts.max_layers, opts.stage)?;
        let stage = resolve_stage(&spec, opts.stage)?;
        validate_stage_load_opts(opts, stage, false, "CpuDecoderBackend")?;

        let configured_threads = std::env::var("SIPHON_CPU_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0);
        let runtime =
            configured_threads.map_or_else(RustCpuRuntime::new, RustCpuRuntime::with_threads);
        let pool =
            configured_threads.map_or_else(RustHybridPool::new, RustHybridPool::with_threads);

        let (index, scheme) = open_decoder_checkpoint(model_dir, &spec)?;
        let alloc = HostAllocator;

        let h = spec.hidden;
        let embed_tokens = load_host_embed_for_stage(&index, &spec, &scheme, stage)?;

        let dims = DecoderDimSummary::from_spec_range(&spec, stage, DecoderKvMode::Bf16);
        let LoadedDecoderWeights {
            layers,
            final_norm,
            final_read_logit,
            hc_head,
            lm_head,
        } = load_decoder_core_weights_sharded_quantized(
            &index,
            &alloc,
            &spec,
            &scheme,
            stage,
            TpShard::NONE,
            opts.dense_quant,
            opts.lm_head_quant,
        )?;

        let dfly2 = match opts.dflash_dir {
            Some(dir) if siphon::Dfly2Spec::is_dfly2_dir(dir) => Some(Dfly2CpuState::load(dir)?),
            _ => None,
        };

        let total_weight_bytes =
            decoder_weight_bytes(0, &layers, final_norm.as_ref(), lm_head.as_ref())
                + hc_head
                    .as_ref()
                    .map_or(0, crate::linear_weights::GenericIhcWeights::byte_len)
                + dfly2.as_ref().map_or(0, Dfly2CpuState::total_bytes);
        let sizing = dims.kv_sizing(opts.capacity);
        let max_batch = opts.max_batch.clamp(1, MAX_GENERIC_CPU_BATCH);
        let (kv_caches, _) =
            allocate_layer_kv_caches(&spec, &alloc, sizing, max_batch, DecoderKvMode::Bf16, stage)?;

        let lora = opts
            .lora_dir
            .map(|p| LoraAdapter::load(p, opts.lora_scale))
            .transpose()?;
        let lora_needs_sep_mlp = lora_needs_sep_mlp(lora.as_ref());

        let max_chunk = resolve_prefill_chunk(DEFAULT_DECODER_PREFILL_CHUNK, 16, false);
        let scratch = DecoderScratchSizes::from_dims(
            &spec,
            &dims,
            max_chunk,
            need_sep_mlp(&layers) || lora_needs_sep_mlp,
            matches!(lm_head, Some(LinearWeight::Bf16 { .. })),
            stage.has_lm_head,
            0,
        );
        let one_le = f32_to_bf16(1.0_f32).to_le_bytes();
        let mut ones_bf16 = Vec::with_capacity(h * 2);
        for _ in 0..h {
            ones_bf16.extend_from_slice(&one_le);
        }

        let embed_mib = embed_tokens
            .as_ref()
            .map_or(0.0, |e| e.host_byte_len() as f64 / (1024.0 * 1024.0));
        eprintln!(
            "[generic-cpu] loaded {} (layers {}..{}/{}, {}, {:.2} GiB weights, {:.1} MiB embed) in {:.2}s",
            spec.arch_name,
            stage.start_layer,
            stage.end_layer,
            stage.total_layers,
            runtime.device_name(),
            total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            embed_mib,
            t0.elapsed().as_secs_f64(),
        );

        Ok(Self {
            residual: vec![0u8; scratch.hidden_bytes],
            normed: vec![0u8; scratch.hidden_bytes],
            q_buf: vec![0u8; scratch.q_bytes],
            k_buf: vec![0u8; scratch.kv_bytes],
            v_buf: vec![0u8; scratch.kv_bytes],
            gate_buf: vec![0u8; scratch.q_bytes],
            attn_out: vec![0u8; scratch.q_bytes],
            sub_out: vec![0u8; scratch.hidden_bytes],
            mlp_gate_buf: vec![0u8; scratch.mlp_sep_bytes],
            mlp_up_buf: vec![0u8; scratch.mlp_sep_bytes],
            mlp_act: vec![0u8; scratch.mlp_act_bytes],
            mamba_proj_buf: vec![0u8; scratch.mamba_proj_bytes],
            mamba_conv_out: vec![0u8; scratch.mamba_conv_bytes],
            mamba_ssm_out: vec![0u8; scratch.mamba_din_bytes],
            mamba_norm_out: vec![0u8; scratch.mamba_din_bytes],
            moe_router_logits: vec![0u8; scratch.moe_router_logits_bytes],
            moe_topk_ids: vec![0u8; scratch.moe_topk_bytes],
            moe_topk_weights: vec![0u8; scratch.moe_topk_bytes],
            moe_expert_hidden: vec![0u8; scratch.moe_expert_hidden_bytes],
            moe_shared_out: vec![0u8; scratch.moe_shared_bytes],
            moe_latent_in: vec![0u8; scratch.moe_latent_bytes],
            moe_latent_out: vec![0u8; scratch.moe_latent_bytes],
            wide_streams: vec![0u8; scratch.wide_streams_bytes],
            wide_normed2: vec![0u8; scratch.wide_normed2_bytes],
            ihc_streams: vec![0u8; scratch.ihc_streams_bytes],
            ihc_post: vec![0u8; scratch.ihc_post_bytes],
            gdp_qkv_buf: vec![0u8; scratch.gdp_qkv_bytes],
            gdp_db_buf: vec![0u8; scratch.gdp_db_bytes],
            mixer_tmp: vec![0u8; scratch.mixer_tmp_bytes],
            dsa_idx_q_norm: vec![0u8; scratch.dsa_idx_q_norm_bytes],
            dsa_idx_q: vec![0u8; scratch.dsa_idx_q_bytes],
            dsa_idx_kw: vec![0u8; scratch.dsa_idx_kw_bytes],
            dsa_topk: vec![0u8; scratch.dsa_topk_bytes],
            lm_bf16: vec![0u8; scratch.logits_bf16_bytes],
            logits_bytes: vec![0u8; scratch.logits_f32_bytes],
            argmax_bytes: vec![0u8; scratch.logit_rows * 4],
            dfly2,
            last_chunk_normed: Vec::new(),
            last_anchor_hidden: vec![Vec::new(); max_batch],
            lora,
            lora_token_mask: None,
            spec,
            stage,
            exec: CpuExec {
                runtime,
                pool,
                ones_bf16,
            },
            embed_tokens,
            layers,
            final_norm,
            final_read_logit,
            hc_head,
            lm_head,
            total_weight_bytes,
            capacity: sizing.capacity,
            max_chunk,
            swa_ring_cap: sizing.swa_ring_cap,
            swa_slot_bytes: sizing.swa_slot_bytes,
            kv_caches,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "executes one full CPU forward chunk across all stage layers via laminar_runtime::cpu_rust"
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
        let emb_bytes = n_toks * h * 2;

        // 1. Embedding gather (stage 0) or hidden-state upload (pipeline stage > 0).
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
                embed.gather_rows_to_bf16_bytes(
                    tokens,
                    self.spec.embed.norm,
                    self.spec.embed.scale,
                    &mut self.residual[..emb_bytes],
                )?;
            }
            StageInput::HiddenBf16(hidden) => {
                ensure!(
                    hidden.len() == emb_bytes,
                    "StageInput::HiddenBf16 byte len {} != expected {emb_bytes}",
                    hidden.len()
                );
                self.residual[..emb_bytes].copy_from_slice(hidden);
            }
        }
        let num_streams = self.spec.residual_streams;
        let max_forget = self.spec.wide_residual_max_forget();
        match self.spec.residual {
            siphon::ResidualSpec::Wide { .. } if num_streams > 1 => {
                embed_wide_init_cpu(
                    &self.residual[..emb_bytes],
                    &mut self.wide_streams[..n_toks * num_streams * h * 4],
                    n_toks,
                    h,
                    num_streams,
                );
            }
            siphon::ResidualSpec::Ihc { streams, .. } if streams > 1 => {
                ihc_embed_expand_bf16_cpu(
                    &self.residual[..emb_bytes],
                    &mut self.ihc_streams[..n_toks * streams * h * 2],
                    n_toks,
                    streams,
                    h,
                );
            }
            _ => {}
        }

        let kv_slices = KvSlotSlices::from_addressing(kv_mode, n_toks);
        let rows_per_slice = kv_slices.rows_per_slice;

        // 2. Decoder layers for this stage.
        for local_l in 0..self.layers.len() {
            let global_l = self.stage.start_layer + local_l;
            let lspec = &self.spec.layers[global_l];
            let lw = &mut self.layers[local_l];

            // 2a-pre. Multi-stream block-start read (`Wide` or `Ihc`).
            let has_wide = lw.attn_wide.is_some();
            let has_ihc_attn = lw.attn_ihc.is_some();
            let has_ihc_ffn = lw.ffn_ihc.is_some();
            if let (
                Some(attn_ihc),
                siphon::ResidualSpec::Ihc {
                    streams,
                    eps: hc_eps,
                    magnitude: hc_mag,
                },
            ) = (lw.attn_ihc.as_ref(), self.spec.residual)
            {
                let pre_mixer_eps = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm).eps;
                ihc_pre_mix_bf16_cpu(
                    &self.ihc_streams[..n_toks * streams * h * 2],
                    &attn_ihc.fn_w,
                    &attn_ihc.base,
                    &attn_ihc.scale,
                    &mut self.residual[..emb_bytes],
                    &mut self.ihc_post[..n_toks * streams * 4],
                    n_toks,
                    streams,
                    h,
                    pre_mixer_eps,
                    hc_eps,
                    hc_mag,
                );
            }
            if let Some(attn_wide) = lw.attn_wide {
                let pre_mixer_eps = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm).eps;
                let input_norm = lw
                    .input_norm
                    .as_deref()
                    .context("wide-residual layer missing input_norm")?;
                let shortcut = match &lw.ffn {
                    Some(GenericFfnWeights::Moe(mw)) => {
                        mw.shortcut_read.zip(mw.shortcut_norm_w.as_deref())
                    }
                    _ => None,
                };
                if let Some((sr, sn)) = shortcut {
                    wide_residual_op_cpu(
                        &mut self.wide_streams[..n_toks * num_streams * h * 4],
                        &self.sub_out[..emb_bytes],
                        &self.sub_out[..emb_bytes],
                        input_norm,
                        &mut self.normed[..emb_bytes],
                        sn,
                        &mut self.wide_normed2[..emb_bytes],
                        n_toks,
                        h,
                        num_streams,
                        4 | 8,
                        pre_mixer_eps,
                        max_forget,
                        [0.0; 4],
                        [0.0; 4],
                        attn_wide.read,
                        sr,
                    );
                } else {
                    wide_residual_op_cpu(
                        &mut self.wide_streams[..n_toks * num_streams * h * 4],
                        &self.sub_out[..emb_bytes],
                        &self.sub_out[..emb_bytes],
                        input_norm,
                        &mut self.normed[..emb_bytes],
                        input_norm,
                        &mut self.wide_normed2[..emb_bytes],
                        n_toks,
                        h,
                        num_streams,
                        4,
                        pre_mixer_eps,
                        max_forget,
                        [0.0; 4],
                        [0.0; 4],
                        attn_wide.read,
                        [0.0; 4],
                    );
                }
            }

            // 2a. Sequence mixer (`None`, `GqaAttn`, `Mamba2`, `Gdp`, or `SparseAttn(Dsa)`).
            match (&lspec.mixer, &mut lw.mixer) {
                (MixerSpec::None, GenericMixerWeights::None) => {}
                (
                    MixerSpec::GqaAttn {
                        n_q,
                        n_kv,
                        head_dim,
                        window,
                        pos_enc,
                        qk_norm,
                        output_gate,
                        ..
                    },
                    GenericMixerWeights::GqaAttn(aw),
                ) => {
                    let (n_q, n_kv, head_dim, window, qk_norm, output_gate) =
                        (*n_q, *n_kv, *head_dim, *window, *qk_norm, *output_gate);
                    let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
                    let input_norm = lw
                        .input_norm
                        .as_mut()
                        .context("GqaAttn layer missing input_norm")?;
                    let q_w = n_q * head_dim;
                    let kv_w = n_kv * head_dim;
                    let attn_scale = match qk_norm {
                        QkNormSpec::Weightless { scale_factor, .. } => {
                            scale_factor / (head_dim as f32).sqrt()
                        }
                        _ => 1.0_f32 / (head_dim as f32).sqrt(),
                    };

                    // Pre-attention RMSNorm (`laminar_rmsnorm_bf16`).
                    if !has_wide {
                        self.exec.rmsnorm_bf16(
                            &mut self.residual[..emb_bytes],
                            input_norm,
                            &mut self.normed[..emb_bytes],
                            n_toks,
                            h,
                            pre_mixer,
                        )?;
                    }

                    // Q, K, V, and optional output gate projections.
                    self.exec.linear_bf16(
                        &mut self.normed[..emb_bytes],
                        &mut aw.q_proj,
                        &mut self.q_buf[..n_toks * q_w * 2],
                        n_toks,
                    )?;
                    if let Some(pair) = self
                        .lora
                        .as_ref()
                        .and_then(|la| la.get(global_l, &LoraTargetModule::QProj))
                    {
                        apply_lora_bf16(
                            &self.normed[..emb_bytes],
                            &mut self.q_buf[..n_toks * q_w * 2],
                            n_toks,
                            pair,
                            self.lora_token_mask.as_deref(),
                        );
                    }
                    self.exec.linear_bf16(
                        &mut self.normed[..emb_bytes],
                        &mut aw.k_proj,
                        &mut self.k_buf[..n_toks * kv_w * 2],
                        n_toks,
                    )?;
                    if let Some(pair) = self
                        .lora
                        .as_ref()
                        .and_then(|la| la.get(global_l, &LoraTargetModule::KProj))
                    {
                        apply_lora_bf16(
                            &self.normed[..emb_bytes],
                            &mut self.k_buf[..n_toks * kv_w * 2],
                            n_toks,
                            pair,
                            self.lora_token_mask.as_deref(),
                        );
                    }
                    self.exec.linear_bf16(
                        &mut self.normed[..emb_bytes],
                        &mut aw.v_proj,
                        &mut self.v_buf[..n_toks * kv_w * 2],
                        n_toks,
                    )?;
                    if let Some(pair) = self
                        .lora
                        .as_ref()
                        .and_then(|la| la.get(global_l, &LoraTargetModule::VProj))
                    {
                        apply_lora_bf16(
                            &self.normed[..emb_bytes],
                            &mut self.v_buf[..n_toks * kv_w * 2],
                            n_toks,
                            pair,
                            self.lora_token_mask.as_deref(),
                        );
                    }
                    if let Some(ref mut gp) = aw.attn_gate_proj {
                        self.exec.linear_bf16(
                            &mut self.normed[..emb_bytes],
                            gp,
                            &mut self.gate_buf[..n_toks * q_w * 2],
                            n_toks,
                        )?;
                    }

                    // Per-slot QK-norm + RoPE + KV append + GQA attention (`laminar_gqa_attn_bf16`).
                    let canonical_qk = canonical_qk_norm_rope_params(qk_norm, pos_enc, head_dim);
                    for &slice in kv_slices.as_slice() {
                        let KvSlotSlice { pos0, row_idx, .. } = slice;
                        let q_off = row_idx * q_w * 2;
                        let q_len = rows_per_slice * q_w * 2;
                        let kv_off = row_idx * kv_w * 2;
                        let kv_len = rows_per_slice * kv_w * 2;

                        let (kv_k, kv_v, kv_base_bytes, kv_cap, is_ring) =
                            resolve_monolithic_bf16_kv_mut(
                                &mut self.kv_caches[local_l],
                                slice,
                                rows_per_slice,
                                self.swa_ring_cap,
                                kv_w,
                            );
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
                                aw.q_norm.as_deref(),
                                aw.k_norm.as_deref(),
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
                        &mut aw.o_proj,
                        &mut self.sub_out[..emb_bytes],
                        n_toks,
                    )?;
                    if let Some(pair) = self
                        .lora
                        .as_ref()
                        .and_then(|la| la.get(global_l, &LoraTargetModule::OProj))
                    {
                        apply_lora_bf16(
                            &self.attn_out[..n_toks * q_w * 2],
                            &mut self.sub_out[..emb_bytes],
                            n_toks,
                            pair,
                            self.lora_token_mask.as_deref(),
                        );
                    }
                    if !has_wide {
                        self.exec.post_norm_add(
                            &mut self.residual[..emb_bytes],
                            &mut self.sub_out[..emb_bytes],
                            &mut self.normed[..emb_bytes],
                            lspec.post_mixer_norm.zip(lw.post_attn_norm.as_deref_mut()),
                            n_toks,
                            h,
                        )?;
                    }
                }
                (MixerSpec::Mla { .. }, GenericMixerWeights::Mla(mla)) => {
                    let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
                    if !has_wide {
                        let input_norm = lw
                            .input_norm
                            .as_mut()
                            .context("Mla layer missing input_norm")?;
                        self.exec.rmsnorm_bf16(
                            &mut self.residual[..emb_bytes],
                            input_norm,
                            &mut self.normed[..emb_bytes],
                            n_toks,
                            h,
                            pre_mixer,
                        )?;
                    }
                    for &KvSlotSlice {
                        slot,
                        row_idx,
                        pos0,
                        global_base,
                        ..
                    } in kv_slices.as_slice()
                    {
                        let r_off = row_idx * h * 2;
                        let r_len = rows_per_slice * h * 2;
                        run_mla_slice_cpu(
                            &self.normed[r_off..r_off + r_len],
                            mla,
                            &lspec.mixer,
                            &mut self.kv_caches[local_l],
                            &mut self.sub_out[r_off..r_off + r_len],
                            slot,
                            pos0,
                            global_base,
                            rows_per_slice,
                            h,
                            pre_mixer.eps,
                        )?;
                    }
                    if has_ihc_attn {
                        if let (Some(pn_spec), Some(pn_w)) =
                            (lspec.post_mixer_norm, lw.post_attn_norm.as_mut())
                        {
                            self.exec.rmsnorm_bf16(
                                &mut self.sub_out[..emb_bytes],
                                pn_w,
                                &mut self.normed[..emb_bytes],
                                n_toks,
                                h,
                                pn_spec,
                            )?;
                            ihc_post_inject_bf16_cpu(
                                &mut self.ihc_streams[..n_toks * num_streams * h * 2],
                                &self.normed[..emb_bytes],
                                &self.ihc_post[..n_toks * num_streams * 4],
                                n_toks,
                                num_streams,
                                h,
                            );
                        } else {
                            ihc_post_inject_bf16_cpu(
                                &mut self.ihc_streams[..n_toks * num_streams * h * 2],
                                &self.sub_out[..emb_bytes],
                                &self.ihc_post[..n_toks * num_streams * 4],
                                n_toks,
                                num_streams,
                                h,
                            );
                        }
                    } else if !has_wide {
                        self.exec.post_norm_add(
                            &mut self.residual[..emb_bytes],
                            &mut self.sub_out[..emb_bytes],
                            &mut self.normed[..emb_bytes],
                            lspec.post_mixer_norm.zip(lw.post_attn_norm.as_deref_mut()),
                            n_toks,
                            h,
                        )?;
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
                    let (
                        num_heads,
                        head_dim,
                        ssm_state_size,
                        n_groups,
                        conv_kernel,
                        norm_group_size,
                        dt_limit,
                    ) = (
                        *num_heads,
                        *head_dim,
                        *ssm_state_size,
                        *n_groups,
                        *conv_kernel,
                        *norm_group_size,
                        *time_step_limit,
                    );
                    let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
                    let input_norm = lw
                        .input_norm
                        .as_mut()
                        .context("Mamba2 layer missing input_norm")?;
                    let d_inner = num_heads * head_dim;
                    let conv_dim = d_inner + 2 * n_groups * ssm_state_size;
                    let proj_dim = d_inner + conv_dim + num_heads;
                    let norm_groups = d_inner / norm_group_size;

                    self.exec.rmsnorm_bf16(
                        &mut self.residual[..emb_bytes],
                        input_norm,
                        &mut self.normed[..emb_bytes],
                        n_toks,
                        h,
                        pre_mixer,
                    )?;
                    self.exec.linear_bf16(
                        &mut self.normed[..emb_bytes],
                        &mut mw.in_proj,
                        &mut self.mamba_proj_buf[..n_toks * proj_dim * 2],
                        n_toks,
                    )?;

                    let LayerKvCache::Mamba2State {
                        conv: conv_all,
                        ssm: ssm_all,
                        conv_slot_bytes,
                        ssm_slot_bytes,
                    } = &mut self.kv_caches[local_l]
                    else {
                        unreachable!("Mamba2 layer missing Mamba2State");
                    };
                    let (conv_sb, ssm_sb) = (*conv_slot_bytes, *ssm_slot_bytes);

                    for &KvSlotSlice {
                        slot,
                        pos0,
                        row_idx,
                        ..
                    } in kv_slices.as_slice()
                    {
                        let conv_slice = &mut conv_all[slot * conv_sb..(slot + 1) * conv_sb];
                        let ssm_slice = &mut ssm_all[slot * ssm_sb..(slot + 1) * ssm_sb];
                        if pos0 == 0 {
                            conv_slice.fill(0);
                            ssm_slice.fill(0);
                        }
                        let proj_off = row_idx * proj_dim * 2;
                        let proj_len = rows_per_slice * proj_dim * 2;
                        let conv_off = row_idx * conv_dim * 2;
                        let conv_len = rows_per_slice * conv_dim * 2;
                        let din_off = row_idx * d_inner * 2;
                        let din_len = rows_per_slice * d_inner * 2;

                        self.exec.runtime.dispatch(
                            "laminar_mamba2_conv1d_silu",
                            &mut [
                                &mut self.mamba_proj_buf[proj_off..proj_off + proj_len],
                                mw.conv1d_w.as_mut_slice(),
                                mw.conv1d_b.as_mut_slice(),
                                conv_slice,
                                &mut self.mamba_conv_out[conv_off..conv_off + conv_len],
                            ],
                            &[
                                RustCpuScalar::U32(rows_per_slice as u32),
                                RustCpuScalar::U32(conv_dim as u32),
                                RustCpuScalar::U32(conv_kernel as u32),
                                RustCpuScalar::U32(proj_dim as u32),
                                RustCpuScalar::U32(d_inner as u32),
                                RustCpuScalar::U32(u32::from(mw.has_conv_bias)),
                            ],
                        )?;
                        self.exec.runtime.dispatch(
                            "laminar_mamba2_ssd_scan",
                            &mut [
                                &mut self.mamba_conv_out[conv_off..conv_off + conv_len],
                                &mut self.mamba_proj_buf[proj_off..proj_off + proj_len],
                                mw.dt_bias.as_mut_slice(),
                                mw.a_neg.as_mut_slice(),
                                mw.d_skip.as_mut_slice(),
                                ssm_slice,
                                &mut self.mamba_ssm_out[din_off..din_off + din_len],
                            ],
                            &[
                                RustCpuScalar::U32(rows_per_slice as u32),
                                RustCpuScalar::U32(num_heads as u32),
                                RustCpuScalar::U32(head_dim as u32),
                                RustCpuScalar::U32(ssm_state_size as u32),
                                RustCpuScalar::U32(n_groups as u32),
                                RustCpuScalar::U32(proj_dim as u32),
                                RustCpuScalar::U32((d_inner + conv_dim) as u32),
                                RustCpuScalar::F32(dt_limit.0),
                                RustCpuScalar::F32(dt_limit.1),
                            ],
                        )?;
                        self.exec.runtime.dispatch(
                            "laminar_mamba_rmsnorm_gated_bf16",
                            &mut [
                                &mut self.mamba_ssm_out[din_off..din_off + din_len],
                                &mut self.mamba_proj_buf[proj_off..proj_off + proj_len],
                                mw.norm_w.as_mut_slice(),
                                &mut self.mamba_norm_out[din_off..din_off + din_len],
                            ],
                            &[
                                RustCpuScalar::U32(rows_per_slice as u32),
                                RustCpuScalar::U32(norm_groups as u32),
                                RustCpuScalar::U32(norm_group_size as u32),
                                RustCpuScalar::U32(proj_dim as u32),
                                RustCpuScalar::U32(0),
                                RustCpuScalar::F32(pre_mixer.eps),
                            ],
                        )?;
                    }

                    self.exec.linear_bf16(
                        &mut self.mamba_norm_out[..n_toks * d_inner * 2],
                        &mut mw.out_proj,
                        &mut self.sub_out[..emb_bytes],
                        n_toks,
                    )?;
                    if !has_wide {
                        self.exec.post_norm_add(
                            &mut self.residual[..emb_bytes],
                            &mut self.sub_out[..emb_bytes],
                            &mut self.normed[..emb_bytes],
                            lspec.post_mixer_norm.zip(lw.post_attn_norm.as_deref_mut()),
                            n_toks,
                            h,
                        )?;
                    }
                }
                (
                    MixerSpec::Gdp {
                        n_qk_heads,
                        n_v_heads,
                        qk_head_dim,
                        v_head_dim,
                        conv_kernel_size,
                        num_householder,
                    },
                    GenericMixerWeights::Gdp(gw),
                ) => {
                    let (n_qk_h, n_v_h, qk_d, v_d, k_sz, n_hh) = (
                        *n_qk_heads,
                        *n_v_heads,
                        *qk_head_dim,
                        *v_head_dim,
                        *conv_kernel_size,
                        *num_householder,
                    );
                    let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
                    if !has_wide {
                        let input_norm = lw
                            .input_norm
                            .as_mut()
                            .context("Gdp layer missing input_norm")?;
                        self.exec.rmsnorm_bf16(
                            &mut self.residual[..emb_bytes],
                            input_norm,
                            &mut self.normed[..emb_bytes],
                            n_toks,
                            h,
                            pre_mixer,
                        )?;
                    }
                    let gg = GdpGeom::new(n_qk_h, n_v_h, qk_d, v_d, k_sz, n_hh);
                    let (out_dim, qkv_stride, db_stride) =
                        (gg.out_dim, gg.qkv_stride, gg.db_stride);

                    self.exec.linear_bf16(
                        &mut self.normed[..emb_bytes],
                        &mut gw.wqkv_gate,
                        &mut self.gdp_qkv_buf[..n_toks * qkv_stride * 2],
                        n_toks,
                    )?;
                    self.exec.linear_bf16(
                        &mut self.normed[..emb_bytes],
                        &mut gw.w_decay_beta,
                        &mut self.gdp_db_buf[..n_toks * db_stride * 2],
                        n_toks,
                    )?;

                    let LayerKvCache::GdpState {
                        conv: conv_all,
                        ssm: ssm_all,
                        conv_slot_bytes,
                        ssm_slot_bytes,
                    } = &mut self.kv_caches[local_l]
                    else {
                        unreachable!("Gdp layer missing GdpState");
                    };
                    let (conv_sb, ssm_sb) = (*conv_slot_bytes, *ssm_slot_bytes);
                    for &KvSlotSlice {
                        slot,
                        pos0,
                        row_idx,
                        ..
                    } in kv_slices.as_slice()
                    {
                        let conv_slice = &mut conv_all[slot * conv_sb..(slot + 1) * conv_sb];
                        let ssm_slice = &mut ssm_all[slot * ssm_sb..(slot + 1) * ssm_sb];
                        if pos0 == 0 {
                            conv_slice.fill(0);
                            ssm_slice.fill(0);
                        }
                        let qkv_off = row_idx * qkv_stride * 2;
                        let qkv_len = rows_per_slice * qkv_stride * 2;
                        let db_off = row_idx * db_stride * 2;
                        let db_len = rows_per_slice * db_stride * 2;
                        let out_off = row_idx * out_dim * 2;
                        let out_len = rows_per_slice * out_dim * 2;
                        gdp_step_cpu(
                            &mut self.gdp_qkv_buf[qkv_off..qkv_off + qkv_len],
                            &self.gdp_db_buf[db_off..db_off + db_len],
                            &gw.conv_w,
                            &gw.a_log,
                            &gw.dt_bias,
                            &gw.o_norm_w,
                            conv_slice,
                            ssm_slice,
                            &mut self.mixer_tmp[out_off..out_off + out_len],
                            rows_per_slice,
                            n_qk_h,
                            n_v_h,
                            qk_d,
                            v_d,
                            k_sz,
                            n_hh,
                            pre_mixer.eps,
                        );
                    }
                    self.exec.linear_bf16(
                        &mut self.mixer_tmp[..n_toks * out_dim * 2],
                        &mut gw.o_proj,
                        &mut self.sub_out[..emb_bytes],
                        n_toks,
                    )?;
                    if !has_wide {
                        self.exec.post_norm_add(
                            &mut self.residual[..emb_bytes],
                            &mut self.sub_out[..emb_bytes],
                            &mut self.normed[..emb_bytes],
                            lspec.post_mixer_norm.zip(lw.post_attn_norm.as_deref_mut()),
                            n_toks,
                            h,
                        )?;
                    }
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
                    let (n_q, n_kv, head_dim, top_k, idx_h, idx_d) = (
                        *n_q,
                        *n_kv,
                        *head_dim,
                        *top_k,
                        *indexer_heads,
                        *indexer_head_dim,
                    );
                    let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
                    if !has_wide {
                        let input_norm = lw
                            .input_norm
                            .as_mut()
                            .context("DSA layer missing input_norm")?;
                        self.exec.rmsnorm_bf16(
                            &mut self.residual[..emb_bytes],
                            input_norm,
                            &mut self.normed[..emb_bytes],
                            n_toks,
                            h,
                            pre_mixer,
                        )?;
                    }
                    let q_w = n_q * head_dim;
                    let kv_w = n_kv * head_dim;
                    let qkv_stride = q_w + 2 * kv_w;
                    self.exec.linear_bf16(
                        &mut self.normed[..emb_bytes],
                        &mut dw.wqkv,
                        &mut self.gdp_qkv_buf[..n_toks * qkv_stride * 2],
                        n_toks,
                    )?;
                    let kw_stride = idx_d + idx_h;
                    let has_idx = dw.indexer.is_some();
                    if let Some(ref mut idx_w) = dw.indexer {
                        self.exec.linear_bf16(
                            &mut self.normed[..emb_bytes],
                            &mut idx_w.wk_weights_proj,
                            &mut self.dsa_idx_kw[..n_toks * kw_stride * 2],
                            n_toks,
                        )?;
                        layernorm_bf16_cpu(
                            &self.normed[..emb_bytes],
                            &idx_w.q_input_norm_w,
                            &idx_w.q_input_norm_b,
                            &mut self.dsa_idx_q_norm[..emb_bytes],
                            n_toks,
                            h,
                            1e-6,
                        );
                        self.exec.linear_bf16(
                            &mut self.dsa_idx_q_norm[..emb_bytes],
                            &mut idx_w.wq_b,
                            &mut self.dsa_idx_q[..n_toks * idx_h * idx_d * 2],
                            n_toks,
                        )?;
                    }
                    let LayerKvCache::DsaBf16 { k, v, idx_k } = &mut self.kv_caches[local_l] else {
                        unreachable!("DSA layer missing DsaBf16 cache");
                    };
                    for &KvSlotSlice {
                        pos0,
                        global_base,
                        global_limit,
                        row_idx,
                        ..
                    } in kv_slices.as_slice()
                    {
                        let cap = global_limit.max(pos0 + rows_per_slice);
                        let kv_base = global_base * kv_w * 2;
                        let kv_span = cap * kv_w * 2;
                        let qkv_off = row_idx * qkv_stride * 2;
                        let qkv_len = rows_per_slice * qkv_stride * 2;
                        dsa_kv_append_cpu(
                            &self.gdp_qkv_buf[qkv_off..qkv_off + qkv_len],
                            &mut k[kv_base..kv_base + kv_span],
                            &mut v[kv_base..kv_base + kv_span],
                            rows_per_slice,
                            pos0,
                            kv_w,
                            qkv_stride,
                            q_w,
                            q_w + kv_w,
                        );
                        if let (Some(idx_w), Some(idx_k_all)) =
                            (dw.indexer.as_ref(), idx_k.as_mut())
                        {
                            let ik_base = global_base * idx_d * 2;
                            let ik_span = cap * idx_d * 2;
                            let kw_off = row_idx * kw_stride * 2;
                            let kw_len = rows_per_slice * kw_stride * 2;
                            dsa_idx_k_norm_append_cpu(
                                &self.dsa_idx_kw[kw_off..kw_off + kw_len],
                                &idx_w.k_norm_w,
                                &idx_w.k_norm_b,
                                &mut idx_k_all[ik_base..ik_base + ik_span],
                                rows_per_slice,
                                pos0,
                                idx_d,
                                kw_stride,
                                1e-6,
                            );
                            if pos0 + rows_per_slice > top_k {
                                let iq_off = row_idx * idx_h * idx_d * 2;
                                let iq_len = rows_per_slice * idx_h * idx_d * 2;
                                let tk_off = row_idx * top_k * 4;
                                let tk_len = rows_per_slice * top_k * 4;
                                dsa_indexer_topk_cpu(
                                    &self.dsa_idx_q[iq_off..iq_off + iq_len],
                                    &self.dsa_idx_kw[kw_off..kw_off + kw_len],
                                    &idx_k_all[ik_base..ik_base + ik_span],
                                    &mut self.dsa_topk[tk_off..tk_off + tk_len],
                                    rows_per_slice,
                                    pos0,
                                    idx_h,
                                    idx_d,
                                    top_k,
                                );
                            }
                        }
                        let tk_off = row_idx * top_k * 4;
                        let tk_len = rows_per_slice * top_k * 4;
                        let out_off = row_idx * q_w * 2;
                        let out_len = rows_per_slice * q_w * 2;
                        dsa_mqa_attention_cpu(
                            &self.gdp_qkv_buf[qkv_off..qkv_off + qkv_len],
                            &k[kv_base..kv_base + kv_span],
                            &v[kv_base..kv_base + kv_span],
                            &self.dsa_topk[tk_off..tk_off + tk_len],
                            &mut self.mixer_tmp[out_off..out_off + out_len],
                            rows_per_slice,
                            pos0,
                            n_q,
                            n_kv,
                            head_dim,
                            qkv_stride,
                            top_k,
                            has_idx,
                        );
                    }
                    self.exec.linear_bf16(
                        &mut self.mixer_tmp[..n_toks * q_w * 2],
                        &mut dw.o_proj,
                        &mut self.sub_out[..emb_bytes],
                        n_toks,
                    )?;
                    if !has_wide {
                        self.exec.post_norm_add(
                            &mut self.residual[..emb_bytes],
                            &mut self.sub_out[..emb_bytes],
                            &mut self.normed[..emb_bytes],
                            lspec.post_mixer_norm.zip(lw.post_attn_norm.as_deref_mut()),
                            n_toks,
                            h,
                        )?;
                    }
                }
                _ => unreachable!("validated mixer weights match MixerSpec"),
            }

            // 2a-post. Wide-residual mixer write (+ pre-FFN read if this block has an FFN).
            if let Some(attn_wide) = lw.attn_wide {
                if let Some(ffn_wide) = lw.ffn_wide {
                    let pre_ffn_eps = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm).eps;
                    let pre_ffn_w = lw
                        .pre_ffn_norm
                        .as_deref()
                        .or(lw.post_attn_norm.as_deref())
                        .context("wide-residual FFN layer missing pre_ffn_norm")?;
                    wide_residual_op_cpu(
                        &mut self.wide_streams[..n_toks * num_streams * h * 4],
                        &self.sub_out[..emb_bytes],
                        &self.sub_out[..emb_bytes],
                        pre_ffn_w,
                        &mut self.normed[..emb_bytes],
                        pre_ffn_w,
                        &mut self.residual[..emb_bytes],
                        n_toks,
                        h,
                        num_streams,
                        1 | 4,
                        pre_ffn_eps,
                        max_forget,
                        attn_wide.write,
                        attn_wide.retention,
                        ffn_wide.read,
                        [0.0; 4],
                    );
                } else {
                    let dummy_w = lw
                        .input_norm
                        .as_deref()
                        .context("wide-residual mixer-only layer missing input_norm")?;
                    wide_residual_op_cpu(
                        &mut self.wide_streams[..n_toks * num_streams * h * 4],
                        &self.sub_out[..emb_bytes],
                        &self.sub_out[..emb_bytes],
                        dummy_w,
                        &mut self.normed[..emb_bytes],
                        dummy_w,
                        &mut self.wide_normed2[..emb_bytes],
                        n_toks,
                        h,
                        num_streams,
                        1,
                        self.spec.final_norm.eps,
                        max_forget,
                        attn_wide.write,
                        attn_wide.retention,
                        [0.0; 4],
                        [0.0; 4],
                    );
                }
            }

            // 2b. Optional FFN sublayer (`DenseSwiGlu`, `DenseRelu2`, or `Moe`).
            if let (Some(ffn_spec), Some(ffn_w)) = (&lspec.ffn, &mut lw.ffn) {
                let pre_ffn_spec = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
                if let (
                    Some(ffn_ihc),
                    siphon::ResidualSpec::Ihc {
                        streams,
                        eps: hc_eps,
                        magnitude: hc_mag,
                    },
                ) = (lw.ffn_ihc.as_ref(), self.spec.residual)
                {
                    ihc_pre_mix_bf16_cpu(
                        &self.ihc_streams[..n_toks * streams * h * 2],
                        &ffn_ihc.fn_w,
                        &ffn_ihc.base,
                        &ffn_ihc.scale,
                        &mut self.residual[..emb_bytes],
                        &mut self.ihc_post[..n_toks * streams * 4],
                        n_toks,
                        streams,
                        h,
                        pre_ffn_spec.eps,
                        hc_eps,
                        hc_mag,
                    );
                }
                if !has_wide {
                    let pre_ffn_w = lw
                        .pre_ffn_norm
                        .as_deref_mut()
                        .or(lw.post_attn_norm.as_deref_mut())
                        .context("FFN layer missing pre_ffn_norm / post_attn_norm")?;
                    self.exec.rmsnorm_bf16(
                        &mut self.residual[..emb_bytes],
                        pre_ffn_w,
                        &mut self.normed[..emb_bytes],
                        n_toks,
                        h,
                        pre_ffn_spec,
                    )?;
                }

                let mut wide_has_shared = false;
                match (ffn_spec, ffn_w) {
                    (FfnSpec::DenseSwiGlu { intermediate_size }, GenericFfnWeights::Dense(dw)) => {
                        let inter = *intermediate_size;
                        let mlp_gate = dw
                            .gate
                            .as_mut()
                            .context("DenseSwiGlu layer missing mlp_gate")?;
                        let inter_bytes = n_toks * inter * 2;
                        let has_gate_or_up_lora = self.lora.as_ref().is_some_and(|la| {
                            la.get(global_l, &LoraTargetModule::GateProj).is_some()
                                || la.get(global_l, &LoraTargetModule::UpProj).is_some()
                        });
                        if !has_gate_or_up_lora
                            && let (LinearWeight::Nvfp4(nv_gate), LinearWeight::Nvfp4(nv_up)) =
                                (&mut *mlp_gate, &mut dw.up)
                        {
                            self.exec.nvfp4_gate_up_swiglu(
                                &mut self.normed[..emb_bytes],
                                nv_gate,
                                nv_up,
                                &mut self.mlp_act[..inter_bytes],
                                n_toks,
                                inter,
                                h,
                            )?;
                        } else {
                            self.exec.linear_bf16(
                                &mut self.normed[..emb_bytes],
                                mlp_gate,
                                &mut self.mlp_gate_buf[..inter_bytes],
                                n_toks,
                            )?;
                            if let Some(pair) = self
                                .lora
                                .as_ref()
                                .and_then(|la| la.get(global_l, &LoraTargetModule::GateProj))
                            {
                                apply_lora_bf16(
                                    &self.normed[..emb_bytes],
                                    &mut self.mlp_gate_buf[..inter_bytes],
                                    n_toks,
                                    pair,
                                    self.lora_token_mask.as_deref(),
                                );
                            }
                            self.exec.linear_bf16(
                                &mut self.normed[..emb_bytes],
                                &mut dw.up,
                                &mut self.mlp_up_buf[..inter_bytes],
                                n_toks,
                            )?;
                            if let Some(pair) = self
                                .lora
                                .as_ref()
                                .and_then(|la| la.get(global_l, &LoraTargetModule::UpProj))
                            {
                                apply_lora_bf16(
                                    &self.normed[..emb_bytes],
                                    &mut self.mlp_up_buf[..inter_bytes],
                                    n_toks,
                                    pair,
                                    self.lora_token_mask.as_deref(),
                                );
                            }
                            self.exec.runtime.dispatch(
                                "laminar_swiglu_bf16",
                                &mut [
                                    &mut self.mlp_gate_buf[..inter_bytes],
                                    &mut self.mlp_up_buf[..inter_bytes],
                                    &mut self.mlp_act[..inter_bytes],
                                ],
                                &[RustCpuScalar::U32((n_toks * inter) as u32)],
                            )?;
                        }
                        self.exec.linear_bf16(
                            &mut self.mlp_act[..inter_bytes],
                            &mut dw.down,
                            &mut self.sub_out[..emb_bytes],
                            n_toks,
                        )?;
                        if let Some(pair) = self
                            .lora
                            .as_ref()
                            .and_then(|la| la.get(global_l, &LoraTargetModule::DownProj))
                        {
                            apply_lora_bf16(
                                &self.mlp_act[..inter_bytes],
                                &mut self.sub_out[..emb_bytes],
                                n_toks,
                                pair,
                                self.lora_token_mask.as_deref(),
                            );
                        }
                    }
                    (
                        FfnSpec::DenseRelu2 {
                            intermediate_size,
                            tanh_clamp,
                        },
                        GenericFfnWeights::Dense(dw),
                    ) => {
                        let inter = *intermediate_size;
                        let inter_bytes = n_toks * inter * 2;
                        self.exec.linear_bf16(
                            &mut self.normed[..emb_bytes],
                            &mut dw.up,
                            &mut self.mlp_up_buf[..inter_bytes],
                            n_toks,
                        )?;
                        if let Some(pair) = self
                            .lora
                            .as_ref()
                            .and_then(|la| la.get(global_l, &LoraTargetModule::UpProj))
                        {
                            apply_lora_bf16(
                                &self.normed[..emb_bytes],
                                &mut self.mlp_up_buf[..inter_bytes],
                                n_toks,
                                pair,
                                self.lora_token_mask.as_deref(),
                            );
                        }
                        if tanh_clamp.is_none() {
                            self.exec.runtime.dispatch(
                                "laminar_relu2_bf16",
                                &mut [
                                    &mut self.mlp_up_buf[..inter_bytes],
                                    &mut self.mlp_act[..inter_bytes],
                                ],
                                &[RustCpuScalar::U32((n_toks * inter) as u32)],
                            )?;
                        } else {
                            relu2_bf16_cpu(
                                &self.exec.pool,
                                &self.mlp_up_buf[..inter_bytes],
                                *tanh_clamp,
                                &mut self.mlp_act[..inter_bytes],
                            );
                        }
                        self.exec.linear_bf16(
                            &mut self.mlp_act[..inter_bytes],
                            &mut dw.down,
                            &mut self.sub_out[..emb_bytes],
                            n_toks,
                        )?;
                        if let Some(pair) = self
                            .lora
                            .as_ref()
                            .and_then(|la| la.get(global_l, &LoraTargetModule::DownProj))
                        {
                            apply_lora_bf16(
                                &self.mlp_act[..inter_bytes],
                                &mut self.sub_out[..emb_bytes],
                                n_toks,
                                pair,
                                self.lora_token_mask.as_deref(),
                            );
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
                        let (ne, tk, e_inter, sh_inter, n_grp, tk_grp, r_scale, norm_tk) = (
                            *num_experts,
                            *top_k,
                            *expert_intermediate_size,
                            *shared_intermediate_size,
                            *n_group,
                            *topk_group,
                            *route_scale,
                            *norm_topk_prob,
                        );
                        let clamp_scale = match *activation {
                            MoeActivation::ClampedRelu2 { tanh_clamp } => Some(tanh_clamp),
                            MoeActivation::Relu2 => None,
                            MoeActivation::ClippedSwiGlu { .. } | MoeActivation::SwiGlu => {
                                let limit = match *activation {
                                    MoeActivation::ClippedSwiGlu { limit } => limit,
                                    _ => 0.0,
                                };
                                let rl_bytes = n_toks * ne * 4;
                                let tk_bytes = n_toks * tk * 4;
                                let eh_bytes = n_toks * tk * e_inter * 2;
                                self.exec.router_logits_f32(
                                    &mut self.normed[..emb_bytes],
                                    &mut mw.router_w,
                                    &mut self.moe_router_logits[..rl_bytes],
                                    n_toks,
                                )?;
                                hy41_router_group_topk_cpu(
                                    &self.moe_router_logits[..rl_bytes],
                                    &mw.router_bias,
                                    &mut self.moe_topk_ids[..tk_bytes],
                                    &mut self.moe_topk_weights[..tk_bytes],
                                    n_toks,
                                    ne,
                                    tk,
                                    n_grp,
                                    tk_grp,
                                    r_scale,
                                    norm_tk,
                                );
                                let (exp_in_dim, exp_in_bytes) = if let (Some(ld), Some(ldown)) =
                                    (*latent_dim, mw.latent_down.as_mut())
                                {
                                    let lb = n_toks * ld * 2;
                                    self.exec.linear_bf16(
                                        &mut self.normed[..emb_bytes],
                                        ldown,
                                        &mut self.moe_latent_in[..lb],
                                        n_toks,
                                    )?;
                                    (ld, lb)
                                } else {
                                    (h, emb_bytes)
                                };
                                let exp_in_slice: &[u8] = if latent_dim.is_some() {
                                    &self.moe_latent_in[..exp_in_bytes]
                                } else {
                                    &self.normed[..emb_bytes]
                                };
                                let exp_out_slice: &mut [u8] = if latent_dim.is_some() {
                                    &mut self.moe_latent_out[..exp_in_bytes]
                                } else {
                                    &mut self.sub_out[..emb_bytes]
                                };
                                run_stacked_swiglu_moe_cpu(
                                    exp_in_slice,
                                    &mw.expert_up_slab,
                                    &mw.expert_down_slab,
                                    &self.moe_topk_ids[..tk_bytes],
                                    &self.moe_topk_weights[..tk_bytes],
                                    &mut self.moe_expert_hidden[..eh_bytes],
                                    exp_out_slice,
                                    n_toks,
                                    tk,
                                    exp_in_dim,
                                    e_inter,
                                    ne,
                                    limit,
                                )?;
                                if let (Some(ld), Some(lup)) = (*latent_dim, mw.latent_up.as_mut())
                                {
                                    let lb = n_toks * ld * 2;
                                    self.exec.linear_bf16(
                                        &mut self.moe_latent_out[..lb],
                                        lup,
                                        &mut self.sub_out[..emb_bytes],
                                        n_toks,
                                    )?;
                                }
                                if let (Some(su), Some(sd)) =
                                    (&mut mw.shared_up, &mut mw.shared_down)
                                {
                                    let sh_bytes = n_toks * sh_inter * 2;
                                    if let Some(ref mut sg) = mw.shared_gate {
                                        self.exec.linear_bf16(
                                            &mut self.normed[..emb_bytes],
                                            sg,
                                            &mut self.mlp_gate_buf[..sh_bytes],
                                            n_toks,
                                        )?;
                                        self.exec.linear_bf16(
                                            &mut self.normed[..emb_bytes],
                                            su,
                                            &mut self.mlp_up_buf[..sh_bytes],
                                            n_toks,
                                        )?;
                                        self.exec.runtime.dispatch(
                                            "laminar_swiglu_bf16",
                                            &mut [
                                                &mut self.mlp_gate_buf[..sh_bytes],
                                                &mut self.mlp_up_buf[..sh_bytes],
                                                &mut self.mlp_act[..sh_bytes],
                                            ],
                                            &[RustCpuScalar::U32((n_toks * sh_inter) as u32)],
                                        )?;
                                    } else {
                                        self.exec.linear_bf16(
                                            &mut self.normed[..emb_bytes],
                                            su,
                                            &mut self.mlp_up_buf[..sh_bytes],
                                            n_toks,
                                        )?;
                                        self.exec.runtime.dispatch(
                                            "laminar_relu2_bf16",
                                            &mut [
                                                &mut self.mlp_up_buf[..sh_bytes],
                                                &mut self.mlp_act[..sh_bytes],
                                            ],
                                            &[RustCpuScalar::U32((n_toks * sh_inter) as u32)],
                                        )?;
                                    }
                                    self.exec.linear_bf16(
                                        &mut self.mlp_act[..sh_bytes],
                                        sd,
                                        &mut self.moe_shared_out[..emb_bytes],
                                        n_toks,
                                    )?;
                                    self.exec.runtime.dispatch(
                                        "laminar_add_inplace_bf16",
                                        &mut [
                                            &mut self.sub_out[..emb_bytes],
                                            &mut self.moe_shared_out[..emb_bytes],
                                        ],
                                        &[RustCpuScalar::U32((n_toks * h) as u32)],
                                    )?;
                                }
                                // Handled completely above; skip Relu2 path.
                                None
                            }
                            other @ MoeActivation::SoftcappedSwiGlu { .. } => {
                                bail!("CpuDecoderBackend MoE unsupported activation {other:?}")
                            }
                        };
                        if matches!(
                            *activation,
                            MoeActivation::ClippedSwiGlu { .. } | MoeActivation::SwiGlu
                        ) {
                            // Already executed ClippedSwiGlu LatentMoE above.
                        } else {
                            let rl_bytes = n_toks * ne * 4;
                            let tk_bytes = n_toks * tk * 4;
                            let eh_bytes = n_toks * tk * e_inter * 2;
                            let use_shortcut = mw.shortcut_read.is_some();
                            let routed_in = if use_shortcut {
                                &mut self.wide_normed2[..emb_bytes]
                            } else {
                                &mut self.normed[..emb_bytes]
                            };

                            self.exec.router_logits_f32(
                                routed_in,
                                &mut mw.router_w,
                                &mut self.moe_router_logits[..rl_bytes],
                                n_toks,
                            )?;
                            if n_grp <= 1 && norm_tk {
                                use RustCpuScalar::{F32, U32};
                                self.exec.runtime.dispatch(
                                    "laminar_moe_router_sigmoid_bias_topk",
                                    &mut [
                                        &mut self.moe_router_logits[..rl_bytes],
                                        mw.router_bias.as_mut_slice(),
                                        &mut self.moe_topk_ids[..tk_bytes],
                                        &mut self.moe_topk_weights[..tk_bytes],
                                    ],
                                    &[
                                        U32(n_toks as u32),
                                        U32(ne as u32),
                                        U32(tk as u32),
                                        U32(0),
                                        F32(r_scale),
                                    ],
                                )?;
                            } else {
                                sigmoid_bias_grouped_topk_cpu(
                                    &self.moe_router_logits[..rl_bytes],
                                    &mw.router_bias,
                                    &mut self.moe_topk_ids[..tk_bytes],
                                    &mut self.moe_topk_weights[..tk_bytes],
                                    n_toks,
                                    ne,
                                    tk,
                                    n_grp,
                                    tk_grp,
                                    r_scale,
                                    norm_tk,
                                );
                            }

                            let (exp_in_dim, exp_in_bytes) = if let (Some(ld), Some(ldown)) =
                                (*latent_dim, mw.latent_down.as_mut())
                            {
                                let lb = n_toks * ld * 2;
                                self.exec.linear_bf16(
                                    routed_in,
                                    ldown,
                                    &mut self.moe_latent_in[..lb],
                                    n_toks,
                                )?;
                                (ld, lb)
                            } else {
                                (h, emb_bytes)
                            };
                            let exp_in_slice: &mut [u8] = if latent_dim.is_some() {
                                &mut self.moe_latent_in[..exp_in_bytes]
                            } else {
                                routed_in
                            };
                            let exp_out_slice: &mut [u8] = if latent_dim.is_some() {
                                &mut self.moe_latent_out[..exp_in_bytes]
                            } else {
                                &mut self.sub_out[..emb_bytes]
                            };

                            match (&mut mw.expert_up_slab, clamp_scale) {
                                (StackedExpertWeights::Bf16 { w, .. }, None) => {
                                    self.exec.runtime.dispatch(
                                        "laminar_moe_bf16_w1_relu2",
                                        &mut [
                                            exp_in_slice,
                                            &mut self.moe_topk_ids[..tk_bytes],
                                            w.as_mut_slice(),
                                            &mut self.moe_expert_hidden[..eh_bytes],
                                        ],
                                        &[
                                            RustCpuScalar::U32(n_toks as u32),
                                            RustCpuScalar::U32(tk as u32),
                                            RustCpuScalar::U32(exp_in_dim as u32),
                                            RustCpuScalar::U32(e_inter as u32),
                                        ],
                                    )?;
                                }
                                (StackedExpertWeights::Bf16 { w, .. }, Some(cs)) => {
                                    moe_bf16_w1_clamped_relu2_cpu(
                                        exp_in_slice,
                                        &self.moe_topk_ids[..tk_bytes],
                                        w,
                                        &mut self.moe_expert_hidden[..eh_bytes],
                                        n_toks,
                                        tk,
                                        exp_in_dim,
                                        e_inter,
                                        cs,
                                    );
                                }
                                (
                                    StackedExpertWeights::Nvfp4 {
                                        w_u8, sc_u8, gs2, ..
                                    },
                                    None,
                                ) => {
                                    self.exec.runtime.dispatch(
                                        "laminar_moe_nvfp4_w1_relu2",
                                        &mut [
                                            exp_in_slice,
                                            &mut self.moe_topk_ids[..tk_bytes],
                                            w_u8.as_mut_slice(),
                                            sc_u8.as_mut_slice(),
                                            &mut self.moe_expert_hidden[..eh_bytes],
                                        ],
                                        &[
                                            RustCpuScalar::U32(n_toks as u32),
                                            RustCpuScalar::U32(tk as u32),
                                            RustCpuScalar::U32(exp_in_dim as u32),
                                            RustCpuScalar::U32(e_inter as u32),
                                            RustCpuScalar::F32(*gs2),
                                        ],
                                    )?;
                                }
                                (
                                    StackedExpertWeights::Nvfp4 {
                                        w_u8, sc_u8, gs2, ..
                                    },
                                    Some(cs),
                                ) => {
                                    self.exec.runtime.dispatch(
                                        "laminar_moe_nvfp4_w1_act",
                                        &mut [
                                            exp_in_slice,
                                            &mut self.moe_topk_ids[..tk_bytes],
                                            w_u8.as_mut_slice(),
                                            sc_u8.as_mut_slice(),
                                            &mut self.moe_expert_hidden[..eh_bytes],
                                        ],
                                        &[
                                            RustCpuScalar::U32(n_toks as u32),
                                            RustCpuScalar::U32(tk as u32),
                                            RustCpuScalar::U32(exp_in_dim as u32),
                                            RustCpuScalar::U32(e_inter as u32),
                                            RustCpuScalar::F32(*gs2),
                                            RustCpuScalar::F32(cs),
                                            RustCpuScalar::F32(1.0_f32 / cs),
                                        ],
                                    )?;
                                }
                                (
                                    StackedExpertWeights::Int4G128 { .. }
                                    | StackedExpertWeights::Int4G128HostOffloaded { .. },
                                    _,
                                ) => {
                                    bail!(
                                        "Int4G128 stacked experts require SwiGlu/ClippedSwiGlu activation"
                                    )
                                }
                            }

                            match &mut mw.expert_down_slab {
                                StackedExpertWeights::Bf16 { w, .. } => {
                                    self.exec.runtime.dispatch(
                                        "laminar_moe_bf16_down_combine",
                                        &mut [
                                            &mut self.moe_expert_hidden[..eh_bytes],
                                            &mut self.moe_topk_ids[..tk_bytes],
                                            &mut self.moe_topk_weights[..tk_bytes],
                                            w.as_mut_slice(),
                                            exp_out_slice,
                                        ],
                                        &[
                                            RustCpuScalar::U32(n_toks as u32),
                                            RustCpuScalar::U32(tk as u32),
                                            RustCpuScalar::U32(exp_in_dim as u32),
                                            RustCpuScalar::U32(e_inter as u32),
                                        ],
                                    )?;
                                }
                                StackedExpertWeights::Nvfp4 {
                                    w_u8, sc_u8, gs2, ..
                                } => {
                                    self.exec.runtime.dispatch(
                                        "laminar_moe_nvfp4_w2_combine",
                                        &mut [
                                            &mut self.moe_expert_hidden[..eh_bytes],
                                            &mut self.moe_topk_ids[..tk_bytes],
                                            &mut self.moe_topk_weights[..tk_bytes],
                                            w_u8.as_mut_slice(),
                                            sc_u8.as_mut_slice(),
                                            exp_out_slice,
                                        ],
                                        &[
                                            RustCpuScalar::U32(n_toks as u32),
                                            RustCpuScalar::U32(tk as u32),
                                            RustCpuScalar::U32(exp_in_dim as u32),
                                            RustCpuScalar::U32(e_inter as u32),
                                            RustCpuScalar::F32(*gs2),
                                        ],
                                    )?;
                                }
                                StackedExpertWeights::Int4G128 { .. }
                                | StackedExpertWeights::Int4G128HostOffloaded { .. } => {
                                    bail!(
                                        "Int4G128 stacked experts require SwiGlu/ClippedSwiGlu activation"
                                    )
                                }
                            }

                            if let (Some(ld), Some(lnorm), Some(lup)) = (
                                *latent_dim,
                                mw.latent_norm_w.as_mut(),
                                mw.latent_up.as_mut(),
                            ) {
                                let lb = n_toks * ld * 2;
                                self.exec.rmsnorm_bf16(
                                    &mut self.moe_latent_out[..lb],
                                    lnorm,
                                    &mut self.moe_latent_in[..lb],
                                    n_toks,
                                    ld,
                                    pre_ffn_spec,
                                )?;
                                self.exec.linear_bf16(
                                    &mut self.moe_latent_in[..lb],
                                    lup,
                                    &mut self.sub_out[..emb_bytes],
                                    n_toks,
                                )?;
                            }

                            if let (Some(su), Some(sd)) = (&mut mw.shared_up, &mut mw.shared_down) {
                                let sh_bytes = n_toks * sh_inter * 2;
                                self.exec.linear_bf16(
                                    &mut self.normed[..emb_bytes],
                                    su,
                                    &mut self.mlp_up_buf[..sh_bytes],
                                    n_toks,
                                )?;
                                if clamp_scale.is_none() {
                                    self.exec.runtime.dispatch(
                                        "laminar_relu2_bf16",
                                        &mut [
                                            &mut self.mlp_up_buf[..sh_bytes],
                                            &mut self.mlp_act[..sh_bytes],
                                        ],
                                        &[RustCpuScalar::U32((n_toks * sh_inter) as u32)],
                                    )?;
                                } else {
                                    relu2_bf16_cpu(
                                        &self.exec.pool,
                                        &self.mlp_up_buf[..sh_bytes],
                                        clamp_scale,
                                        &mut self.mlp_act[..sh_bytes],
                                    );
                                }
                                self.exec.linear_bf16(
                                    &mut self.mlp_act[..sh_bytes],
                                    sd,
                                    &mut self.moe_shared_out[..emb_bytes],
                                    n_toks,
                                )?;
                                if has_wide {
                                    wide_has_shared = true;
                                } else {
                                    self.exec.runtime.dispatch(
                                        "laminar_add_inplace_bf16",
                                        &mut [
                                            &mut self.sub_out[..emb_bytes],
                                            &mut self.moe_shared_out[..emb_bytes],
                                        ],
                                        &[RustCpuScalar::U32((n_toks * h) as u32)],
                                    )?;
                                }
                            }
                        }
                    }
                    _ => unreachable!("validated FFN weights match FfnSpec"),
                }

                if has_ihc_ffn {
                    if let (Some(pn_spec), Some(pn_w)) =
                        (lspec.post_ffn_norm, lw.post_ffn_norm.as_mut())
                    {
                        self.exec.rmsnorm_bf16(
                            &mut self.sub_out[..emb_bytes],
                            pn_w,
                            &mut self.normed[..emb_bytes],
                            n_toks,
                            h,
                            pn_spec,
                        )?;
                        ihc_post_inject_bf16_cpu(
                            &mut self.ihc_streams[..n_toks * num_streams * h * 2],
                            &self.normed[..emb_bytes],
                            &self.ihc_post[..n_toks * num_streams * 4],
                            n_toks,
                            num_streams,
                            h,
                        );
                    } else {
                        ihc_post_inject_bf16_cpu(
                            &mut self.ihc_streams[..n_toks * num_streams * h * 2],
                            &self.sub_out[..emb_bytes],
                            &self.ihc_post[..n_toks * num_streams * 4],
                            n_toks,
                            num_streams,
                            h,
                        );
                    }
                } else if let Some(ffn_wide) = lw.ffn_wide {
                    let dummy_w = lw
                        .input_norm
                        .as_deref()
                        .context("wide-residual FFN layer missing input_norm")?;
                    let w_flags = if wide_has_shared { 1 | 2 } else { 1 };
                    let upd2 = if wide_has_shared {
                        &self.moe_shared_out[..emb_bytes]
                    } else {
                        &self.sub_out[..emb_bytes]
                    };
                    wide_residual_op_cpu(
                        &mut self.wide_streams[..n_toks * num_streams * h * 4],
                        &self.sub_out[..emb_bytes],
                        upd2,
                        dummy_w,
                        &mut self.normed[..emb_bytes],
                        dummy_w,
                        &mut self.wide_normed2[..emb_bytes],
                        n_toks,
                        h,
                        num_streams,
                        w_flags,
                        pre_ffn_spec.eps,
                        max_forget,
                        ffn_wide.write,
                        ffn_wide.retention,
                        [0.0; 4],
                        [0.0; 4],
                    );
                } else {
                    self.exec.post_norm_add(
                        &mut self.residual[..emb_bytes],
                        &mut self.sub_out[..emb_bytes],
                        &mut self.normed[..emb_bytes],
                        lspec.post_ffn_norm.zip(lw.post_ffn_norm.as_deref_mut()),
                        n_toks,
                        h,
                    )?;
                }
            }
        }

        // 2c. iHC 4-stream final collapse head (`hc_head`) into `self.residual`.
        if let (
            Some(head),
            siphon::ResidualSpec::Ihc {
                streams,
                eps: hc_eps,
                magnitude: hc_mag,
            },
        ) = (self.hc_head.as_ref(), self.spec.residual)
        {
            ihc_pre_mix_bf16_cpu(
                &self.ihc_streams[..n_toks * streams * h * 2],
                &head.fn_w,
                &head.base,
                &head.scale,
                &mut self.residual[..emb_bytes],
                &mut self.ihc_post[..n_toks * streams * 4],
                n_toks,
                streams,
                h,
                self.spec.final_norm.eps,
                hc_eps,
                hc_mag,
            );
        }

        // 3. Final RMSNorm + LM Head + output_multiplier + optional softcap + optional argmax.
        if compute_logits && self.stage.has_lm_head {
            let final_norm = self
                .final_norm
                .as_mut()
                .context("tail stage missing final_norm")?;
            let lm_head = self
                .lm_head
                .as_mut()
                .context("tail stage missing lm_head")?;
            let (rows, row_idx_start) = resolve_logits_rows(n_toks, all_rows_logits);
            let norm_bytes = rows * h * 2;
            if let Some(final_read) = self.final_read_logit {
                let s_off = row_idx_start * num_streams * h * 4;
                let s_len = rows * num_streams * h * 4;
                wide_residual_op_cpu(
                    &mut self.wide_streams[s_off..s_off + s_len],
                    &self.sub_out[..norm_bytes],
                    &self.sub_out[..norm_bytes],
                    final_norm,
                    &mut self.normed[..norm_bytes],
                    final_norm,
                    &mut self.wide_normed2[..norm_bytes],
                    rows,
                    h,
                    num_streams,
                    4,
                    self.spec.final_norm.eps,
                    max_forget,
                    [0.0; 4],
                    [0.0; 4],
                    final_read,
                    [0.0; 4],
                );
            } else {
                let row_byte_off = row_idx_start * h * 2;
                self.exec.rmsnorm_bf16(
                    &mut self.residual[row_byte_off..row_byte_off + norm_bytes],
                    final_norm,
                    &mut self.normed[..norm_bytes],
                    rows,
                    h,
                    self.spec.final_norm,
                )?;
            }
            if self.dfly2.is_some() {
                self.last_chunk_normed.clear();
                self.last_chunk_normed
                    .extend_from_slice(&self.normed[..norm_bytes]);
                match kv_mode {
                    DecoderKvAddressing::SingleSlot { slot, .. } => {
                        if slot < self.last_anchor_hidden.len() {
                            let last_off = (rows - 1) * h * 2;
                            self.last_anchor_hidden[slot].clear();
                            self.last_anchor_hidden[slot].extend_from_slice(
                                &self.last_chunk_normed[last_off..last_off + h * 2],
                            );
                        }
                    }
                    DecoderKvAddressing::BatchedSlots { slots, .. } => {
                        for (r, &slot) in slots.iter().enumerate() {
                            if r < rows && slot < self.last_anchor_hidden.len() {
                                let off = r * h * 2;
                                self.last_anchor_hidden[slot].clear();
                                self.last_anchor_hidden[slot]
                                    .extend_from_slice(&self.last_chunk_normed[off..off + h * 2]);
                            }
                        }
                    }
                }
            }
            self.exec.lm_head_logits(
                &mut self.normed[..norm_bytes],
                lm_head,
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

    impl_decoder_backend_basics!(
        name: "generic_decoder_cpu",
        max_batch: MAX_GENERIC_CPU_BATCH,
        kv_layout: monolithic,
        lora: true,
        forward_impl: forward_chunk_impl,
    );

    fn device_name(&self) -> String {
        self.exec.runtime.device_name()
    }

    fn dfly2_spec(&self) -> Option<&siphon::Dfly2Spec> {
        self.dfly2.as_ref().map(|d| &d.spec)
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
        let dfly = self
            .dfly2
            .as_ref()
            .context("draft_dfly2_block called without an attached DFly2.1 drafter")?;
        let embed = self
            .embed_tokens
            .as_ref()
            .context("DFly2.1 requires target embed_tokens")?;
        let lm_head = self
            .lm_head
            .as_ref()
            .context("DFly2.1 requires target lm_head")?;
        let anchor_h = self
            .last_anchor_hidden
            .get(slot)
            .map_or(&[][..], Vec::as_slice);
        dfly.draft_block(
            embed,
            lm_head,
            &self.kv_caches,
            anchor_h,
            slot,
            pos_anchor,
            global_base,
            anchor_tok,
            sampling,
            rng,
            need_logits,
        )
    }

    fn commit_dfly2_anchor(&mut self, slot: usize, accepted_row: usize) {
        let h = self.spec.hidden;
        let off = accepted_row * h * 2;
        if slot < self.last_anchor_hidden.len() && off + h * 2 <= self.last_chunk_normed.len() {
            self.last_anchor_hidden[slot].clear();
            self.last_anchor_hidden[slot]
                .extend_from_slice(&self.last_chunk_normed[off..off + h * 2]);
        }
        for cache in &mut self.kv_caches {
            if let LayerKvCache::MlaBf16 {
                last_topk,
                last_chunk_topk,
                last_chunk_topk_width,
                ..
            } = cache
                && slot < last_chunk_topk.len()
            {
                let w = last_chunk_topk_width[slot];
                if w > 0 && (accepted_row + 1) * w <= last_chunk_topk[slot].len() {
                    let row = &last_chunk_topk[slot][accepted_row * w..(accepted_row + 1) * w];
                    last_topk[slot].clear();
                    last_topk[slot].extend_from_slice(row);
                }
            }
        }
    }

    fn read_hidden_bf16(&self, n_toks: usize, dst: &mut [u8]) -> Result<()> {
        let bytes = validate_read_hidden_bf16(n_toks, self.spec.hidden, dst.len())?;
        dst.copy_from_slice(&self.residual[..bytes]);
        Ok(())
    }

    fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
        ensure!(self.stage.has_lm_head, "stage has no lm_head");
        Ok(le_bytes_to_f32_vec(
            &self.logits_bytes[..rows * self.spec.vocab * 4],
        ))
    }

    fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
        ensure!(self.stage.has_lm_head, "stage has no lm_head");
        Ok(le_bytes_to_u32_vec(&self.argmax_bytes[..rows * 4]))
    }

    fn read_argmax_one(&self) -> Result<u32> {
        ensure!(self.stage.has_lm_head, "stage has no lm_head");
        Ok(u32::from_le_bytes(
            self.argmax_bytes[0..4].try_into().expect("4 bytes"),
        ))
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
                dst.copy_from_slice(&buf[start..end]);
                Ok(())
            },
        )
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
                buf[start..end].copy_from_slice(src);
                Ok(())
            },
        )
    }

    fn global_kv_row_bytes(&mut self) -> Option<Vec<usize>> {
        let layers = &self.spec.layers[self.stage.start_layer..self.stage.end_layer];
        let planes = global_kv_planes(layers, &mut self.kv_caches)?;
        Some(planes.into_iter().map(|(_, row_bytes)| row_bytes).collect())
    }

    fn copy_global_kv_to_host(&mut self, first: usize, rows: usize, dst: &mut [u8]) -> Result<()> {
        let layers = &self.spec.layers[self.stage.start_layer..self.stage.end_layer];
        let planes = global_kv_planes(layers, &mut self.kv_caches).context("no global KV rows")?;
        copy_global_kv_rows_to_host(planes, first, rows, dst, |buf, offset, dst| {
            dst.copy_from_slice(&buf[offset..offset + dst.len()]);
            Ok(())
        })
    }

    fn restore_global_kv_from_host(
        &mut self,
        first: usize,
        rows: usize,
        stored: usize,
        src: &[u8],
    ) -> Result<()> {
        let layers = &self.spec.layers[self.stage.start_layer..self.stage.end_layer];
        let planes = global_kv_planes(layers, &mut self.kv_caches).context("no global KV rows")?;
        restore_global_kv_rows_from_host(planes, first, rows, stored, src, |src, buf, offset| {
            buf[offset..offset + src.len()].copy_from_slice(src);
            Ok(())
        })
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

    fn router_logits_f32(
        &self,
        x_bf16: &mut [u8],
        router_w: &mut LinearWeight<Vec<u8>>,
        out_f32_bytes: &mut [u8],
        rows: usize,
    ) -> Result<()> {
        use RustCpuScalar::{F32, U32};
        let (num_experts, in_dim) = router_w.dims();
        ensure!(
            x_bf16.len() == rows * in_dim * 2 && out_f32_bytes.len() == rows * num_experts * 4,
            "router_logits_f32 buffer shape mismatch"
        );
        match router_w {
            LinearWeight::Nvfp4(nv) => self.runtime.dispatch(
                "laminar_lm_head_nvfp4_f32",
                &mut [
                    x_bf16,
                    nv.w_u8.as_mut_slice(),
                    nv.sc_u8.as_mut_slice(),
                    out_f32_bytes,
                ],
                &[
                    F32(nv.gs2),
                    F32(1.0),
                    F32(0.0),
                    U32(rows as u32),
                    U32(num_experts as u32),
                    U32(in_dim as u32),
                ],
            ),
            LinearWeight::Bf16 { w, .. } => {
                let mut x_row = vec![0.0_f32; in_dim];
                for r in 0..rows {
                    decode_bf16_slice(&x_bf16[r * in_dim * 2..(r + 1) * in_dim * 2], &mut x_row);
                    for e in 0..num_experts {
                        let w_row = &w[e * in_dim * 2..(e + 1) * in_dim * 2];
                        let mut acc = 0.0_f32;
                        for (xv, wch) in x_row.iter().zip(w_row.as_chunks::<2>().0) {
                            let wv = bf16_to_f32(u16::from_le_bytes(*wch));
                            acc = xv.mul_add(wv, acc);
                        }
                        let off = (r * num_experts + e) * 4;
                        out_f32_bytes[off..off + 4].copy_from_slice(&acc.to_le_bytes());
                    }
                }
                Ok(())
            }
            other => {
                extra_weight_gemm::<4>(&self.pool, x_bf16, other, out_f32_bytes, rows, |v| {
                    v.to_le_bytes()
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
#[expect(
    clippy::too_many_lines,
    reason = "dispatches dot products across all extra non-canonical weight formats"
)]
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
        LinearWeight::Fp8B128 { q, s, in_dim, .. } => {
            let k = *in_dim;
            let k_blocks = k.div_ceil(128);
            let q_row = &q[n * k..(n + 1) * k];
            let s_row_base = (n >> 7) * k_blocks;
            let mut acc = 0.0_f32;
            for blk in 0..k_blocks {
                let s_off = (s_row_base + blk) * 4;
                let sc = f32::from_le_bytes(s[s_off..s_off + 4].try_into().unwrap());
                let k0 = blk << 7;
                let k1 = (k0 + 128).min(k);
                let mut b_acc = 0.0_f32;
                for kk in k0..k1 {
                    b_acc = x_row[kk].mul_add(FP8_E4M3_LUT[usize::from(q_row[kk])], b_acc);
                }
                acc = b_acc.mul_add(sc, acc);
            }
            acc
        }
        LinearWeight::Int4G128 {
            w_packed,
            scales,
            in_dim,
            ..
        } => {
            let k = *in_dim;
            let k_words = k.div_ceil(8);
            let k_groups = k.div_ceil(128);
            let w_row_base = n * k_words;
            let s_row_base = n * k_groups;
            let mut acc = 0.0_f32;
            for w_idx in 0..k_words {
                let w_off = (w_row_base + w_idx) * 4;
                let word = u32::from_le_bytes(w_packed[w_off..w_off + 4].try_into().unwrap());
                let s_off = (s_row_base + (w_idx >> 4)) * 2;
                let sc = bf16_to_f32(u16::from_le_bytes([scales[s_off], scales[s_off + 1]]));
                let k0 = w_idx << 3;
                let mut w_acc = 0.0_f32;
                for j in 0..8 {
                    let kk = k0 + j;
                    if kk < k {
                        let qv = ((word >> (j * 4)) & 0xF) as f32 - 8.0;
                        w_acc = x_row[kk].mul_add(qv, w_acc);
                    }
                }
                acc = w_acc.mul_add(sc, acc);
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

#[expect(
    clippy::too_many_arguments,
    reason = "generic group-limited sigmoid+bias top-k router fallback matching NemotronHTopkRouter"
)]
pub(super) fn sigmoid_bias_grouped_topk_cpu(
    logits_f32_bytes: &[u8],
    bias_f32_bytes: &[u8],
    topk_ids_bytes: &mut [u8],
    topk_weights_bytes: &mut [u8],
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
    route_scale: f32,
    norm_topk_prob: bool,
) {
    let ng = n_group.max(1);
    let tkg = topk_group.clamp(1, ng);
    let per_group = num_experts / ng;
    let mut scores = vec![0.0_f32; num_experts];
    let mut choice = vec![0.0_f32; num_experts];
    let mut used = vec![false; num_experts];
    let mut group_scores = vec![0.0_f32; ng];
    let mut group_keep = vec![false; ng];

    for t in 0..num_tokens {
        for e in 0..num_experts {
            let l_off = (t * num_experts + e) * 4;
            let l = f32::from_le_bytes(
                logits_f32_bytes[l_off..l_off + 4]
                    .try_into()
                    .expect("4 bytes"),
            );
            let b = f32::from_le_bytes(
                bias_f32_bytes[e * 4..e * 4 + 4]
                    .try_into()
                    .expect("4 bytes"),
            );
            let sc = 1.0_f32 / (1.0_f32 + (-l).exp());
            scores[e] = sc;
            choice[e] = sc + b;
            used[e] = false;
        }
        if ng > 1 && tkg < ng {
            for (g, gs) in group_scores.iter_mut().enumerate() {
                let mut m1 = f32::NEG_INFINITY;
                let mut m2 = f32::NEG_INFINITY;
                for &v in &choice[g * per_group..(g + 1) * per_group] {
                    if v > m1 {
                        m2 = m1;
                        m1 = v;
                    } else if v > m2 {
                        m2 = v;
                    }
                }
                *gs = if per_group >= 2 { m1 + m2 } else { m1 };
            }
            group_keep.fill(false);
            for _ in 0..tkg {
                let mut best_g = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (g, &v) in group_scores.iter().enumerate() {
                    if !group_keep[g] && v > best_v {
                        best_v = v;
                        best_g = g;
                    }
                }
                group_keep[best_g] = true;
            }
            for (g, &keep) in group_keep.iter().enumerate() {
                if !keep {
                    choice[g * per_group..(g + 1) * per_group].fill(0.0);
                }
            }
        }
        let mut w_sum = 0.0_f32;
        for k in 0..top_k {
            let mut best_e = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for e in 0..num_experts {
                if !used[e] && choice[e] > best_v {
                    best_v = choice[e];
                    best_e = e;
                }
            }
            used[best_e] = true;
            let dst_off = (t * top_k + k) * 4;
            topk_ids_bytes[dst_off..dst_off + 4].copy_from_slice(&(best_e as u32).to_le_bytes());
            w_sum += scores[best_e];
        }
        let scale = if norm_topk_prob {
            route_scale / (w_sum + 1e-20_f32)
        } else {
            route_scale
        };
        for k in 0..top_k {
            let dst_off = (t * top_k + k) * 4;
            let e = u32::from_le_bytes(
                topk_ids_bytes[dst_off..dst_off + 4]
                    .try_into()
                    .expect("4 bytes"),
            ) as usize;
            topk_weights_bytes[dst_off..dst_off + 4]
                .copy_from_slice(&(scores[e] * scale).to_le_bytes());
        }
    }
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
        | PosEncSpec::ScaledRope { .. }
        | PosEncSpec::RelativeBias { .. } => None,
    }
}

/// Applies one rotary position embedding rotation to a single BF16 head slice (`[head_dim * 2]`)
/// using either [`RopeLayout::HalfSplit`] or [`RopeLayout::Interleaved`] and optional frequency
/// scaling (`llama3`, `linear`, `yarn`).
pub fn apply_rope_head_bf16_scaled(
    head_bytes: &mut [u8],
    pos: f64,
    theta: f64,
    half_rot: usize,
    layout: RopeLayout,
    scaling: Option<siphon::RopeScalingSpec>,
) {
    let rot_dim = half_rot * 2;
    let rot_dim_f = rot_dim as f64;
    for i in 0..half_rot {
        let inv_freq = match scaling {
            Some(sc) => sc.inv_freq_for_pair(i, rot_dim, theta),
            None => 1.0 / theta.powf((2 * i) as f64 / rot_dim_f),
        };
        let freq = pos * inv_freq;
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
    let (theta, factor, layout, scaling) = match *pos_enc {
        PosEncSpec::Rope {
            theta,
            partial_rotary_factor,
        } => (theta, partial_rotary_factor, RopeLayout::HalfSplit, None),
        PosEncSpec::ScaledRope {
            theta,
            partial_rotary_factor,
            scaling,
        } => (
            theta,
            partial_rotary_factor,
            RopeLayout::HalfSplit,
            Some(scaling),
        ),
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
            None,
        ),
        PosEncSpec::None | PosEncSpec::RelativeBias { .. } => {
            (1.0, 0.0, RopeLayout::HalfSplit, None)
        }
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
                apply_rope_head_bf16_scaled(slice, pos, theta, half_rot, layout, scaling);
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
                apply_rope_head_bf16_scaled(slice, pos, theta, half_rot, layout, scaling);
            }
            let dst_off = dst_row_off + h * head_bytes;
            kv_k_bytes[dst_off..dst_off + head_bytes].copy_from_slice(slice);
            kv_v_bytes[dst_off..dst_off + head_bytes]
                .copy_from_slice(&v_bytes[off..off + head_bytes]);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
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
    pub(crate) fn write_synthetic_qwen3_bf16_ckpt(dir: &Path) {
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
    pub(crate) fn write_synthetic_muse_glimmer_nvfp4_ckpt(dir: &Path) {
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
        batch_prefill_tokens: Vec<[u32; 2]>,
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

        // Pairs that start at slot 0, start later, and leave a gap. The prompts swap places so that
        // reading another slot's cache changes the tokens.
        let mut batch_prefill_tokens = Vec::new();
        let mut batch_decode_tokens = Vec::new();
        for (slots, prompts) in [
            ([0, 1], [slot0_prompt, slot1_prompt]),
            ([1, 2], [slot1_prompt, slot0_prompt]),
            ([0, 2], [slot1_prompt, slot0_prompt]),
        ] {
            for slot in 0..3 {
                engine.reset_slot(slot);
                engine.release_slot(slot);
            }
            let first =
                [0, 1].map(|i| engine.prefill_slot(slots[i], prompts[i], greedy()).unwrap());
            batch_prefill_tokens.push(first);
            let mut b_toks = first.to_vec();
            for _ in 0..3 {
                b_toks = engine
                    .step_batch_tokens(&slots, &b_toks, &[greedy(), greedy()])
                    .unwrap();
                batch_decode_tokens.push(b_toks.clone());
            }
        }

        BackendTrace {
            prefill_logits,
            decode_logits,
            gen_tokens,
            batch_prefill_tokens,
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
            "[parity-oracle] {label}: PASS | prefill={prompt_len} decode={} batch=3x2x3 | max_abs_logit_diff={worst_diff:.6} | tokens={:?}",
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
        let mut cpu = GenericCpuDecoderModel::load(dir, 128, 3).unwrap();
        let cpu_trace =
            run_backend_trace(&mut cpu, prompt, decode_steps, slot0_prompt, slot1_prompt);

        #[cfg(target_os = "macos")]
        let native_pair = {
            let mut metal =
                crate::decoder_engine::GenericMetalDecoderModel::load(dir, 128, 3).unwrap();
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
        let native_pair = match crate::decoder_engine::GenericCudaDecoderModel::load(dir, 128, 3) {
            Ok(mut cuda) => {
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
            }
            Err(_) => None,
        };

        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        let native_pair: Option<(&'static str, BackendTrace, f32)> = {
            assert_eq!(cpu_trace.prefill_logits.len(), 64);
            None
        };

        #[cfg(feature = "vulkan")]
        if let Some(mut vulkan) = try_load_vulkan_model(dir, 128, 3) {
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

    /// A prefill that decode steps interrupt after every chunk must leave the same state as one that
    /// runs in one go, and must not disturb the other slot.
    fn check_interleaved_prefill<B: DecoderBackend>(mut engine: GenericDecoderEngine<B>) {
        let reply: Vec<u32> = (0u32..37).map(|i| (i * 5 + 1) % 64).collect();
        let prompt: Vec<u32> = (0u32..60).map(|i| (i * 7 + 3) % 64).collect();
        let cuts = [20, 41];
        let mut runs = Vec::new();
        for interleave in [false, true] {
            for slot in 0..3 {
                engine.reset_slot(slot);
                engine.release_slot(slot);
            }
            let mut tok = engine.prefill_slot(0, &reply, greedy()).unwrap();
            let mut text = vec![tok];
            let mut step = |engine: &mut GenericDecoderEngine<B>| {
                tok = engine.step_batch(&[0], &[tok], &[greedy()]).unwrap()[0];
                text.push(tok);
            };
            assert!(
                engine
                    .start_prefill(1, &prompt, &prompt, &[], &cuts, greedy())
                    .unwrap()
                    .is_none()
            );
            let mut chunks = 0;
            let first = loop {
                chunks += 1;
                if let Some(done) = engine.resume_prefill(1).unwrap() {
                    break done.first_token;
                }
                if interleave {
                    step(&mut engine);
                }
            };
            assert!(chunks >= 2, "nothing to interleave");
            assert!(engine.resume_prefill(1).is_err());
            for _ in if interleave { chunks..30 } else { 1..30 } {
                step(&mut engine);
            }
            let mut toks = vec![first];
            for _ in 0..4 {
                let last = toks[toks.len() - 1];
                toks.extend(engine.step_batch(&[1], &[last], &[greedy()]).unwrap());
            }
            runs.push((text, toks));
        }
        assert_eq!(runs[0], runs[1]);
    }

    #[test]
    fn interleaved_prefill_matches_a_prefill_in_one_go() {
        let writers: [fn(&Path); 2] = [
            write_synthetic_qwen3_bf16_ckpt,
            write_synthetic_muse_glimmer_nvfp4_ckpt,
        ];
        for write in writers {
            let dir = tempfile::tempdir().unwrap();
            write(dir.path());
            // Chunks of 16 tokens, so that a model without snapshots has several too.
            let mut cpu = GenericCpuDecoderModel::load(dir.path(), 256, 3).unwrap();
            cpu.max_chunk = cpu.max_chunk.min(16);
            check_interleaved_prefill(cpu);
            #[cfg(target_os = "macos")]
            let gpu = crate::decoder_engine::GenericMetalDecoderModel::load(dir.path(), 256, 3);
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            let gpu = crate::decoder_engine::GenericCudaDecoderModel::load(dir.path(), 256, 3);
            #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
            {
                let mut gpu = gpu.unwrap();
                gpu.max_chunk = gpu.max_chunk.min(16);
                check_interleaved_prefill(gpu);
            }
        }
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

    #[expect(
        clippy::too_many_lines,
        clippy::vec_init_then_push,
        reason = "constructs a complete 3-layer Nemotron-H M/E/* safetensors fixture"
    )]
    pub(crate) fn build_synthetic_nemotron_h_checkpoint(dir: &Path) {
        let h = 32usize;
        let vocab = 32usize;
        let n_q = 4usize;
        let n_kv = 2usize;
        let attn_hd = 8usize;
        let m_heads = 4usize;
        let m_hd = 8usize;
        let d_inner = m_heads * m_hd; // 32
        let d_state = 8usize;
        let n_groups = 2usize;
        let conv_kernel = 4usize;
        let conv_dim = d_inner + 2 * n_groups * d_state; // 32 + 32 = 64
        let in_proj_dim = d_inner + conv_dim + m_heads; // 32 + 64 + 4 = 100
        let n_experts = 8usize;
        let top_k = 2usize;
        let moe_inter = 16usize;
        let shared_inter = 16usize;

        let cfg = format!(
            r#"{{
                "model_type": "nemotron_h",
                "architectures": ["NemotronHForCausalLM"],
                "hidden_size": {h},
                "vocab_size": {vocab},
                "num_hidden_layers": 3,
                "hybrid_override_pattern": "ME*",
                "num_attention_heads": {n_q},
                "num_key_value_heads": {n_kv},
                "head_dim": {attn_hd},
                "mamba_num_heads": {m_heads},
                "mamba_head_dim": {m_hd},
                "ssm_state_size": {d_state},
                "n_groups": {n_groups},
                "conv_kernel": {conv_kernel},
                "use_conv_bias": true,
                "n_routed_experts": {n_experts},
                "num_experts_per_tok": {top_k},
                "moe_intermediate_size": {moe_inter},
                "moe_shared_expert_intermediate_size": {shared_inter},
                "n_shared_experts": 1,
                "n_group": 1,
                "topk_group": 1,
                "norm_topk_prob": true,
                "routed_scaling_factor": 2.5,
                "layer_norm_epsilon": 1e-5,
                "tie_word_embeddings": false
            }}"#
        );
        std::fs::write(dir.join("config.json"), cfg).expect("write nemotron_h config.json");

        let mut rng = Rng(0x4E45_4D4F_5452_4F4E);
        let mut tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();

        tensors.push((
            "backbone.embeddings.weight".to_owned(),
            Dtype::BF16,
            vec![vocab, h],
            rand_bf16_matrix(&mut rng, vocab, h, 0.25),
        ));
        tensors.push((
            "backbone.norm_f.weight".to_owned(),
            Dtype::BF16,
            vec![h],
            rand_bf16_matrix(&mut rng, 1, h, 0.2),
        ));
        tensors.push((
            "lm_head.weight".to_owned(),
            Dtype::BF16,
            vec![vocab, h],
            rand_bf16_matrix(&mut rng, vocab, h, 0.2),
        ));

        // Layer 0: Mamba-2 (`M`)
        tensors.push((
            "backbone.layers.0.norm.weight".to_owned(),
            Dtype::BF16,
            vec![h],
            rand_bf16_matrix(&mut rng, 1, h, 0.2),
        ));
        tensors.push((
            "backbone.layers.0.mixer.in_proj.weight".to_owned(),
            Dtype::BF16,
            vec![in_proj_dim, h],
            rand_bf16_matrix(&mut rng, in_proj_dim, h, 0.12),
        ));
        tensors.push((
            "backbone.layers.0.mixer.out_proj.weight".to_owned(),
            Dtype::BF16,
            vec![h, d_inner],
            rand_bf16_matrix(&mut rng, h, d_inner, 0.12),
        ));
        tensors.push((
            "backbone.layers.0.mixer.conv1d.weight".to_owned(),
            Dtype::BF16,
            vec![conv_dim, 1, conv_kernel],
            rand_bf16_matrix(&mut rng, conv_dim, conv_kernel, 0.15),
        ));
        tensors.push((
            "backbone.layers.0.mixer.conv1d.bias".to_owned(),
            Dtype::BF16,
            vec![conv_dim],
            rand_bf16_matrix(&mut rng, 1, conv_dim, 0.05),
        ));
        tensors.push((
            "backbone.layers.0.mixer.dt_bias".to_owned(),
            Dtype::BF16,
            vec![m_heads],
            rand_bf16_matrix(&mut rng, 1, m_heads, 0.2),
        ));
        tensors.push((
            "backbone.layers.0.mixer.A_log".to_owned(),
            Dtype::BF16,
            vec![m_heads],
            rand_bf16_matrix(&mut rng, 1, m_heads, 0.3),
        ));
        tensors.push((
            "backbone.layers.0.mixer.D".to_owned(),
            Dtype::BF16,
            vec![m_heads],
            rand_bf16_matrix(&mut rng, 1, m_heads, 0.3),
        ));
        tensors.push((
            "backbone.layers.0.mixer.norm.weight".to_owned(),
            Dtype::BF16,
            vec![d_inner],
            rand_bf16_matrix(&mut rng, 1, d_inner, 0.2),
        ));

        // Layer 1: ReLU^2 SigmoidBias MoE (`E`)
        tensors.push((
            "backbone.layers.1.norm.weight".to_owned(),
            Dtype::BF16,
            vec![h],
            rand_bf16_matrix(&mut rng, 1, h, 0.2),
        ));
        tensors.push((
            "backbone.layers.1.mixer.gate.weight".to_owned(),
            Dtype::BF16,
            vec![n_experts, h],
            rand_bf16_matrix(&mut rng, n_experts, h, 0.25),
        ));
        let bias_bytes: Vec<u8> = (0..n_experts)
            .flat_map(|i| ((i as f32 - 3.5) * 0.03_f32).to_le_bytes())
            .collect();
        tensors.push((
            "backbone.layers.1.mixer.gate.e_score_correction_bias".to_owned(),
            Dtype::F32,
            vec![n_experts],
            bias_bytes,
        ));
        for e in 0..n_experts {
            tensors.push((
                format!("backbone.layers.1.mixer.experts.{e}.up_proj.weight"),
                Dtype::BF16,
                vec![moe_inter, h],
                rand_bf16_matrix(&mut rng, moe_inter, h, 0.15),
            ));
            tensors.push((
                format!("backbone.layers.1.mixer.experts.{e}.down_proj.weight"),
                Dtype::BF16,
                vec![h, moe_inter],
                rand_bf16_matrix(&mut rng, h, moe_inter, 0.15),
            ));
        }
        tensors.push((
            "backbone.layers.1.mixer.shared_experts.up_proj.weight".to_owned(),
            Dtype::BF16,
            vec![shared_inter, h],
            rand_bf16_matrix(&mut rng, shared_inter, h, 0.15),
        ));
        tensors.push((
            "backbone.layers.1.mixer.shared_experts.down_proj.weight".to_owned(),
            Dtype::BF16,
            vec![h, shared_inter],
            rand_bf16_matrix(&mut rng, h, shared_inter, 0.15),
        ));

        // Layer 2: NoPE GQA Attention (`*`)
        let q_w = n_q * attn_hd;
        let kv_w = n_kv * attn_hd;
        tensors.push((
            "backbone.layers.2.norm.weight".to_owned(),
            Dtype::BF16,
            vec![h],
            rand_bf16_matrix(&mut rng, 1, h, 0.2),
        ));
        tensors.push((
            "backbone.layers.2.mixer.q_proj.weight".to_owned(),
            Dtype::BF16,
            vec![q_w, h],
            rand_bf16_matrix(&mut rng, q_w, h, 0.15),
        ));
        tensors.push((
            "backbone.layers.2.mixer.k_proj.weight".to_owned(),
            Dtype::BF16,
            vec![kv_w, h],
            rand_bf16_matrix(&mut rng, kv_w, h, 0.15),
        ));
        tensors.push((
            "backbone.layers.2.mixer.v_proj.weight".to_owned(),
            Dtype::BF16,
            vec![kv_w, h],
            rand_bf16_matrix(&mut rng, kv_w, h, 0.15),
        ));
        tensors.push((
            "backbone.layers.2.mixer.o_proj.weight".to_owned(),
            Dtype::BF16,
            vec![h, q_w],
            rand_bf16_matrix(&mut rng, h, q_w, 0.15),
        ));

        write_safetensors(dir, &tensors);
    }

    pub(crate) fn verify_nemotron_h_backend<B: crate::decoder_engine::DecoderBackend>(
        label: &str,
        model: &mut GenericDecoderEngine<B>,
        prompt: &[u32],
        ref_prefill_logits: &[f32],
        ref_tokens: &[u32],
    ) {
        let logits = model.prefill(prompt).expect("prefill");
        let max_diff = logits
            .iter()
            .zip(ref_prefill_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 5e-2,
            "[{label}] prefill logit max_diff={max_diff:.5} exceeds 5e-2"
        );
        let mut cur = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i as u32);
        let mut got = vec![cur];
        for _ in 1..ref_tokens.len() {
            cur = model
                .step_batch_tokens(&[0], &[cur], &[greedy()])
                .expect("step_batch_tokens")[0];
            got.push(cur);
        }
        assert_eq!(
            got, ref_tokens,
            "[{label}] greedy decode token mismatch vs RustCpu (max_prefill_diff={max_diff:.5})"
        );

        // Multi-turn Mamba-2 prefix snapshot save/restore verification.
        model.reset();
        let turn1 = [1u32, 5, 9, 13, 17, 21];
        let r1 = model
            .prefill_slot_cached(0, &turn1, &turn1, &[], &[3], greedy())
            .expect("turn1 cached prefill");
        assert_eq!(r1.cached_tokens, 0);

        let turn2 = [1u32, 5, 9, 25, 29];
        let r2 = model
            .prefill_slot_cached(0, &turn2, &turn2, &[], &[], greedy())
            .expect("turn2 cached prefill");
        assert_eq!(
            r2.cached_tokens, 3,
            "[{label}] expected Mamba-2 prefix snapshot hit at 3 tokens"
        );
        let mut cached_seq = vec![r2.first_token];
        let mut tok = r2.first_token;
        for _ in 0..4 {
            tok = model
                .step_batch_tokens(&[0], &[tok], &[greedy()])
                .expect("cached step")[0];
            cached_seq.push(tok);
        }

        // Cold prefill on slot 1 must produce 100% identical tokens!
        model.reset_slot(1);
        let cold_first = model
            .prefill_slot(1, &turn2, greedy())
            .expect("cold prefill");
        let mut cold_seq = vec![cold_first];
        let mut ctok = cold_first;
        for _ in 0..4 {
            ctok = model
                .step_batch_tokens(&[1], &[ctok], &[greedy()])
                .expect("cold step")[0];
            cold_seq.push(ctok);
        }
        assert_eq!(
            cached_seq, cold_seq,
            "[{label}] Mamba-2 prefix snapshot restore diverged from cold prefill"
        );
    }

    #[test]
    fn synthetic_nemotron_h_multi_backend_parity_and_mamba2_snapshot() {
        let dir = tempfile::tempdir().expect("tempdir");
        build_synthetic_nemotron_h_checkpoint(dir.path());

        let prompt = [1u32, 5, 9, 13, 17, 21];
        let mut cpu =
            GenericCpuDecoderModel::load(dir.path(), 128, 2).expect("load nemotron_h on RustCpu");
        let ref_logits = cpu.prefill(&prompt).expect("cpu prefill");
        assert!(
            ref_logits.iter().all(|v| v.is_finite()),
            "CPU Nemotron-H logits contain non-finite values"
        );
        let mut cur = ref_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i as u32);
        let mut ref_tokens = vec![cur];
        for _ in 0..6 {
            cur = cpu
                .step_batch_tokens(&[0], &[cur], &[greedy()])
                .expect("cpu step")[0];
            ref_tokens.push(cur);
        }

        // Verify CPU Mamba-2 prefix snapshot save/restore + self-parity.
        cpu.reset();
        verify_nemotron_h_backend("RustCpu", &mut cpu, &prompt, &ref_logits, &ref_tokens);

        #[cfg(target_os = "macos")]
        {
            let mut metal =
                crate::decoder_engine::GenericMetalDecoderModel::load(dir.path(), 128, 2)
                    .expect("load nemotron_h on Metal");
            verify_nemotron_h_backend("Metal", &mut metal, &prompt, &ref_logits, &ref_tokens);
        }

        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            #[cfg(target_os = "linux")]
            let skip_cuda = laminar_runtime::rocm::rocm_is_available()
                && !std::path::Path::new("/dev/nvidiactl").exists();
            #[cfg(not(target_os = "linux"))]
            let skip_cuda = false;
            if !skip_cuda {
                let mut cuda =
                    crate::decoder_engine::GenericCudaDecoderModel::load(dir.path(), 128, 2)
                        .expect("load nemotron_h on CUDA");
                verify_nemotron_h_backend("CUDA", &mut cuda, &prompt, &ref_logits, &ref_tokens);
            }
        }

        #[cfg(target_os = "linux")]
        {
            if laminar_runtime::rocm::rocm_is_available() {
                let mut rocm =
                    crate::decoder_engine::GenericRocmDecoderModel::load(dir.path(), 128, 2)
                        .expect("load nemotron_h on ROCm");
                verify_nemotron_h_backend("ROCm", &mut rocm, &prompt, &ref_logits, &ref_tokens);
            }
        }

        #[cfg(feature = "vulkan")]
        {
            let has_vk = laminar_runtime::vulkan::VulkanRuntime::new().is_ok();
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            assert!(has_vk, "expected Vulkan runtime on Linux/Windows test host");
            if has_vk {
                let mut vk =
                    crate::decoder_engine::GenericVulkanDecoderModel::load(dir.path(), 128, 2)
                        .expect("load nemotron_h on Vulkan");
                verify_nemotron_h_backend("Vulkan", &mut vk, &prompt, &ref_logits, &ref_tokens);
            }
        }
    }
}
