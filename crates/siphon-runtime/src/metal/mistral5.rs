//! Native Apple Silicon Metal inference runtime for Mistral 5 (`NemoChonk`).
//!
//! Runs the full 40-block hybrid architecture (3-stream wide residuals, 32 Gated DeltaProduct
//! linear-attention blocks, 8 DSA sparse MQA blocks with lightning indexers, 4 dense clamped
//! squared-ReLU FFNs, and 28 shortcut latent OCP-MXFP4 512-expert MoE blocks) inside a single
//! batched `MTLCommandBuffer` per forward step on unified memory.

use std::{path::Path, time::Instant};

use anyhow::{Context as _, Result, ensure};
#[cfg(test)]
use half::{bf16, f16};
use siphon::Mistral5Config;

#[cfg(test)]
use crate::absvq::quantize_bf16_slices_to_int8_host;
use crate::absvq::{
    LatentCovCollector, Mistral5KvPrecision, Mistral5MoePrecision, MoeMatrixFormat,
    SiphonQuantManifest,
};
#[cfg(test)]
use crate::mistral5_loader::quantize_bf16_slices_to_mxfp8;
use crate::mistral5_loader::{EmbedLoaded, SlabEncoder, load_mistral5_weights_generic};
use crate::mistral5_pack::metal_enc::MetalPacker;

use super::device::{MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline};

/// Default prefill chunk size (trades tiny scratch memory for high GEMM utilization).
pub const DEFAULT_PREFILL_CHUNK: usize = 64;

pub use crate::mistral5_engine::{Mistral5DensePrecision, Mistral5PrefixSnapshot, MtpStepResult};
use crate::{
    linear_weights::WeightMatrix as GenericWeightMatrix,
    mistral5_engine::{CapturedPrefixState, Mistral5Backend, Mistral5Engine},
    mistral5_types::{
        AbsVqCodebooks as GenericAbsVqCodebooks, BlockWeights as GenericBlockWeights,
        FfnWeights as GenericFfnWeights, LogitsMode,
        Mistral5MtpWeights as GenericMistral5MtpWeights, MixerWeights as GenericMixerWeights,
        MoeFfnWeights as GenericMoeFfnWeights,
    },
};

type WeightMatrix = GenericWeightMatrix<MetalBuffer>;
type MixerWeights = GenericMixerWeights<MetalBuffer>;
type AbsVqCodebooks = GenericAbsVqCodebooks<MetalBuffer>;
type MoeFfnWeights = GenericMoeFfnWeights<MetalBuffer>;
type FfnWeights = GenericFfnWeights<MetalBuffer>;
type BlockWeights = GenericBlockWeights<MetalBuffer>;
type Mistral5MtpWeights = GenericMistral5MtpWeights<MetalBuffer>;

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedInitParams {
    num_tokens: u32,
    dim: u32,
    num_streams: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WideOpsParams {
    num_tokens: u32,
    dim: u32,
    num_streams: u32,
    flags: u32,
    eps: f32,
    max_forget: f32,
    write_logit: [f32; 4],
    retention_logit: [f32; 4],
    read1_logit: [f32; 4],
    read2_logit: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NormParams {
    num_tokens: u32,
    dim: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LinearParams {
    m: u32,
    n: u32,
    k: u32,
    x_stride: u32,
    y_stride: u32,
    x_col_offset: u32,
    y_col_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdpConvParams {
    num_tokens: u32,
    conv_dim: u32,
    qkv_stride: u32,
    save_snapshots: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdpRecurrenceParams {
    num_tokens: u32,
    n_heads: u32,
    qk_head_dim: u32,
    v_head_dim: u32,
    num_householder: u32,
    qkv_stride: u32,
    decay_beta_stride: u32,
    q_scale: f32,
    save_snapshots: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdpGatedNormParams {
    num_tokens: u32,
    n_heads: u32,
    head_v_dim: u32,
    gate_stride: u32,
    gate_offset: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsaCacheAppendParams {
    num_tokens: u32,
    start_pos: u32,
    head_dim: u32,
    qkv_stride: u32,
    k_offset: u32,
    v_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsaIdxAppendParams {
    num_tokens: u32,
    start_pos: u32,
    idx_dim: u32,
    kw_stride: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsaIndexerScoreParams {
    num_tokens: u32,
    start_pos: u32,
    idx_heads: u32,
    idx_dim: u32,
    kw_stride: u32,
    score_stride: u32,
    weights_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsaTopkParams {
    num_tokens: u32,
    start_pos: u32,
    topk: u32,
    score_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsaAttnParams {
    num_tokens: u32,
    start_pos: u32,
    n_heads: u32,
    head_dim: u32,
    qkv_stride: u32,
    topk: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ClampedRelu2Params {
    num_elements: u32,
    clamp_scale: f32,
    inv_clamp_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RouterTopkParams {
    num_tokens: u32,
    num_experts: u32,
    topk: u32,
    bias_on_logits: u32,
    routed_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeMxfp4W1Params {
    num_tokens: u32,
    topk: u32,
    latent_dim: u32,
    hidden_dim: u32,
    clamp_scale: f32,
    inv_clamp_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeMxfp4W2Params {
    num_tokens: u32,
    topk: u32,
    latent_dim: u32,
    hidden_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Fwht256Params {
    rows: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeAbsVqW1Params {
    num_tokens: u32,
    topk: u32,
    latent_dim: u32,
    hidden_dim: u32,
    group_shift: u32,
    clamp_scale: f32,
    inv_clamp_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeAbsVqW2Params {
    num_tokens: u32,
    topk: u32,
    latent_dim: u32,
    hidden_dim: u32,
    group_shift: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeNvfp4W1Params {
    num_tokens: u32,
    topk: u32,
    latent_dim: u32,
    hidden_dim: u32,
    global_scale: f32,
    clamp_scale: f32,
    inv_clamp_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeNvfp4W2Params {
    num_tokens: u32,
    topk: u32,
    latent_dim: u32,
    hidden_dim: u32,
    global_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CopyF32Params {
    num_elements: u32,
    src_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MtpEmbedConcatParams {
    num_tokens: u32,
    dim: u32,
    apply_norms: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AddRmsNormParams {
    num_tokens: u32,
    dim: u32,
    has_delta2: u32,
    eps: f32,
}

/// Compiled MSL 3.1 compute pipelines for Mistral 5.
struct Mistral5Pipelines {
    _library: MetalLibrary,
    embed_wide_init: MetalPipeline,
    wide_residual_op: MetalPipeline,
    rmsnorm_bf16: MetalPipeline,
    layernorm_bf16: MetalPipeline,
    gemv_bf16: MetalPipeline,
    gemv_bf16_f32: MetalPipeline,
    gemm_bf16: MetalPipeline,
    gemv_mxfp8: MetalPipeline,
    gemv_mxfp8_f32: MetalPipeline,
    gemm_mxfp8: MetalPipeline,
    gemv_int8: MetalPipeline,
    gemv_int8_f32: MetalPipeline,
    gemm_int8: MetalPipeline,
    gdp_conv1d_silu: MetalPipeline,
    gdp_delta_h3: MetalPipeline,
    gdp_mamba2_norm: MetalPipeline,
    dsa_kv_append: MetalPipeline,
    dsa_kv_append_nvfp4: MetalPipeline,
    dsa_idx_k_norm_append: MetalPipeline,
    dsa_indexer_scores: MetalPipeline,
    dsa_indexer_topk: MetalPipeline,
    dsa_mqa_attention: MetalPipeline,
    dsa_mqa_attention_nvfp4: MetalPipeline,
    clamped_relu2_inplace: MetalPipeline,
    moe_sigmoid_bias_topk: MetalPipeline,
    moe_mxfp4_w1_act: MetalPipeline,
    moe_mxfp4_w2_combine: MetalPipeline,
    moe_nvfp4_w1_act: MetalPipeline,
    moe_nvfp4_w2_combine: MetalPipeline,
    moe_absvq4d256_w2_combine: MetalPipeline,
    moe_absvq8d16_w1_act: MetalPipeline,
    moe_absvq4096_w1_act: MetalPipeline,
    moe_absvq4096_w2_combine: MetalPipeline,
    fwht256_bf16_to_f32: MetalPipeline,
    moe_absvq4d256_w1_act_rot: MetalPipeline,
    moe_absvq8d16_w2_combine_rot: MetalPipeline,
    moe_absvq256_w1_act_rot: MetalPipeline,
    moe_absvq256_w2_combine_rot: MetalPipeline,
    copy_f32: MetalPipeline,
    mtp_embed_concat_norm: MetalPipeline,
    add_rmsnorm_bf16: MetalPipeline,
}

impl Mistral5Pipelines {
    fn compile(dev: &MetalDevice) -> Result<Self> {
        let source = siphon_kernels::emit_mistral5_metal_source()?;
        let lib = dev.compile_source(&source)?;
        Ok(Self {
            embed_wide_init: dev.create_pipeline(&lib, "ml5_embed_wide_init")?,
            wide_residual_op: dev.create_pipeline(&lib, "ml5_wide_residual_op")?,
            rmsnorm_bf16: dev.create_pipeline(&lib, "ml5_rmsnorm_bf16")?,
            layernorm_bf16: dev.create_pipeline(&lib, "ml5_layernorm_bf16")?,
            gemv_bf16: dev.create_pipeline(&lib, "ml5_gemv_bf16")?,
            gemv_bf16_f32: dev.create_pipeline(&lib, "ml5_gemv_bf16_f32")?,
            gemm_bf16: dev.create_pipeline(&lib, "ml5_gemm_bf16")?,
            gemv_mxfp8: dev.create_pipeline(&lib, "ml5_gemv_mxfp8")?,
            gemv_mxfp8_f32: dev.create_pipeline(&lib, "ml5_gemv_mxfp8_f32")?,
            gemm_mxfp8: dev.create_pipeline(&lib, "ml5_gemm_mxfp8")?,
            gemv_int8: dev.create_pipeline(&lib, "ml5_gemv_int8")?,
            gemv_int8_f32: dev.create_pipeline(&lib, "ml5_gemv_int8_f32")?,
            gemm_int8: dev.create_pipeline(&lib, "ml5_gemm_int8")?,
            gdp_conv1d_silu: dev.create_pipeline(&lib, "ml5_gdp_conv1d_silu")?,
            gdp_delta_h3: dev.create_pipeline(&lib, "ml5_gdp_delta_householder3")?,
            gdp_mamba2_norm: dev.create_pipeline(&lib, "ml5_gdp_mamba2_gated_rmsnorm")?,
            dsa_kv_append: dev.create_pipeline(&lib, "ml5_dsa_kv_append")?,
            dsa_kv_append_nvfp4: dev.create_pipeline(&lib, "ml5_dsa_kv_append_nvfp4")?,
            dsa_idx_k_norm_append: dev.create_pipeline(&lib, "ml5_dsa_idx_k_norm_append")?,
            dsa_indexer_scores: dev.create_pipeline(&lib, "ml5_dsa_indexer_scores")?,
            dsa_indexer_topk: dev.create_pipeline(&lib, "ml5_dsa_indexer_topk")?,
            dsa_mqa_attention: dev.create_pipeline(&lib, "ml5_dsa_mqa_attention")?,
            dsa_mqa_attention_nvfp4: dev.create_pipeline(&lib, "ml5_dsa_mqa_attention_nvfp4")?,
            clamped_relu2_inplace: dev.create_pipeline(&lib, "ml5_clamped_relu2_inplace")?,
            moe_sigmoid_bias_topk: dev.create_pipeline(&lib, "ml5_moe_sigmoid_bias_topk")?,
            moe_mxfp4_w1_act: dev.create_pipeline(&lib, "ml5_moe_mxfp4_w1_act")?,
            moe_mxfp4_w2_combine: dev.create_pipeline(&lib, "ml5_moe_mxfp4_w2_combine")?,
            moe_nvfp4_w1_act: dev.create_pipeline(&lib, "ml5_moe_nvfp4_w1_act")?,
            moe_nvfp4_w2_combine: dev.create_pipeline(&lib, "ml5_moe_nvfp4_w2_combine")?,
            moe_absvq4d256_w2_combine: dev
                .create_pipeline(&lib, "ml5_moe_absvq4d256_w2_combine")?,
            moe_absvq8d16_w1_act: dev.create_pipeline(&lib, "ml5_moe_absvq8d16_w1_act")?,
            moe_absvq4096_w1_act: dev.create_pipeline(&lib, "ml5_moe_absvq4096_w1_act")?,
            moe_absvq4096_w2_combine: dev.create_pipeline(&lib, "ml5_moe_absvq4096_w2_combine")?,
            fwht256_bf16_to_f32: dev.create_pipeline(&lib, "ml5_fwht256_bf16_to_f32")?,
            moe_absvq4d256_w1_act_rot: dev
                .create_pipeline(&lib, "ml5_moe_absvq4d256_w1_act_rot")?,
            moe_absvq8d16_w2_combine_rot: dev
                .create_pipeline(&lib, "ml5_moe_absvq8d16_w2_combine_rot")?,
            moe_absvq256_w1_act_rot: dev.create_pipeline(&lib, "ml5_moe_absvq256_w1_act_rot")?,
            moe_absvq256_w2_combine_rot: dev
                .create_pipeline(&lib, "ml5_moe_absvq256_w2_combine_rot")?,
            copy_f32: dev.create_pipeline(&lib, "ml5_copy_f32")?,
            mtp_embed_concat_norm: dev.create_pipeline(&lib, "ml5_mtp_embed_concat_norm")?,
            add_rmsnorm_bf16: dev.create_pipeline(&lib, "ml5_add_rmsnorm_bf16")?,
            _library: lib,
        })
    }
}

/// Complete Mistral 5 (`NemoChonk`) weights resident in Apple Silicon Metal unified memory.
pub struct Mistral5MetalWeights {
    embed_tokens: MetalBuffer,
    final_read_logit: [f32; 4],
    final_norm_w: MetalBuffer,
    lm_head: WeightMatrix,
    blocks: Vec<BlockWeights>,
    mtp: Option<Box<Mistral5MtpWeights>>,
    absvq_cbs: AbsVqCodebooks,
    moe_precision: Mistral5MoePrecision,
    total_bytes: usize,
    precision: Mistral5DensePrecision,
}

impl Mistral5MetalWeights {
    /// Total bytes allocated across all Metal weight buffers.
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Loads all text-decoder weights of a Mistral 5 checkpoint directory into Metal shared memory.
    ///
    /// # Errors
    ///
    /// Returns an error if required checkpoint tensors are missing or Metal allocation fails.
    pub fn load(
        dev: &MetalDevice,
        model_dir: impl AsRef<Path>,
        cfg: &Mistral5Config,
        precision: Mistral5DensePrecision,
    ) -> Result<Self> {
        Self::load_with_moe(dev, model_dir, cfg, precision, Mistral5MoePrecision::Mxfp4)
    }

    /// Loads all text-decoder weights with explicit dense and routed MoE precisions.
    ///
    /// # Errors
    ///
    /// Returns an error if required checkpoint tensors are missing or Metal allocation fails.
    pub fn load_with_moe(
        dev: &MetalDevice,
        model_dir: impl AsRef<Path>,
        cfg: &Mistral5Config,
        precision: Mistral5DensePrecision,
        moe_precision: Mistral5MoePrecision,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let quant_manifest = SiphonQuantManifest::load_optional(model_dir.as_ref())?;
        let gpu_packer = if quant_manifest.is_none()
            && !matches!(
                moe_precision,
                Mistral5MoePrecision::Mxfp4 | Mistral5MoePrecision::Nvfp4
            ) {
            MetalPacker::new().ok()
        } else {
            None
        };
        let encode_fn =
            |q: &[u8], s: &[u8], rows: usize, cols: usize, fmt: MoeMatrixFormat, gs: u32| {
                gpu_packer
                    .as_ref()
                    .expect("checked is_some")
                    .encode_slab(q, s, rows, cols, fmt, gs)
            };
        let encoder: Option<SlabEncoder<'_>> =
            gpu_packer.as_ref().map(|_| &encode_fn as SlabEncoder<'_>);

        let loaded = load_mistral5_weights_generic(
            dev,
            model_dir.as_ref(),
            cfg,
            precision,
            moe_precision,
            quant_manifest.as_ref(),
            false,
            encoder,
        )?;
        let EmbedLoaded::Device(embed_tokens) = loaded.embed_tokens else {
            unreachable!("Metal always loads embeddings into unified device memory");
        };

        #[expect(clippy::cast_precision_loss, reason = "display GiB")]
        let gib = loaded.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let mtp_tag = loaded
            .mtp
            .as_ref()
            .map_or_else(|| "off".to_owned(), |m| format!("depth={}", m.depth));
        eprintln!(
            "[mistral5-metal] loaded {} blocks ({gib:.2} GiB unified RAM, dense={:?}, moe={}, mtp={mtp_tag}) in {:.2}s",
            loaded.blocks.len(),
            loaded.precision,
            loaded.recipe_tag,
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            embed_tokens,
            final_read_logit: loaded.final_read_logit,
            final_norm_w: loaded.final_norm_w,
            lm_head: loaded.lm_head,
            blocks: loaded.blocks,
            mtp: loaded.mtp,
            absvq_cbs: loaded.absvq_cbs,
            moe_precision: loaded.moe_precision,
            total_bytes: loaded.total_bytes,
            precision: loaded.precision,
        })
    }
}

struct GdpState {
    /// `[16896, 3]` F32 causal conv state.
    conv_state: MetalBuffer,
    /// `[24, 64, 128]` F32 recurrent state.
    ssm_state: MetalBuffer,
    /// `[max_verify, 16896, 3]` F32 speculative rollback snapshots.
    conv_snapshots: MetalBuffer,
    /// `[max_verify, 24, 64, 128]` F32 speculative rollback snapshots.
    ssm_snapshots: MetalBuffer,
    conv_elems: usize,
    ssm_elems: usize,
}

enum DsaKvCache {
    Bf16 {
        k_cache: MetalBuffer,
        v_cache: MetalBuffer,
    },
    Nvfp4 {
        k_q: MetalBuffer,
        k_s: MetalBuffer,
        v_q: MetalBuffer,
        v_s: MetalBuffer,
    },
}

impl DsaKvCache {
    fn alloc(
        dev: &MetalDevice,
        capacity: usize,
        head_dim: usize,
        kv_precision: Mistral5KvPrecision,
    ) -> Result<Self> {
        match kv_precision {
            Mistral5KvPrecision::Bf16 => Ok(Self::Bf16 {
                k_cache: dev.alloc_buffer(capacity * head_dim * 2)?,
                v_cache: dev.alloc_buffer(capacity * head_dim * 2)?,
            }),
            Mistral5KvPrecision::Nvfp4 | Mistral5KvPrecision::Nvfp4Host => Ok(Self::Nvfp4 {
                k_q: dev.alloc_buffer(capacity * (head_dim / 2))?,
                k_s: dev.alloc_buffer(capacity * (head_dim / 16) * 2)?,
                v_q: dev.alloc_buffer(capacity * (head_dim / 2))?,
                v_s: dev.alloc_buffer(capacity * (head_dim / 16) * 2)?,
            }),
        }
    }
}

struct DsaState {
    kv: DsaKvCache,
    /// `[capacity, idx_dim]` BF16.
    idx_k_cache: Option<MetalBuffer>,
}

/// Runtime KV cache and scratch state for the sequential 3-token MTP drafter.
struct Mistral5MtpState {
    dsa: DsaState,
    pos: usize,
    ready: bool,
    ready_h_offset: usize,
    concat_buf: MetalBuffer,
    residual_buf: MetalBuffer,
    h_in_buf: MetalBuffer,
    h_out_buf: MetalBuffer,
    draft_logits: MetalBuffer,
}

struct ScratchBuffers {
    token_ids: MetalBuffer,
    streams: MetalBuffer,
    normed1: MetalBuffer,
    normed2: MetalBuffer,
    qkv_buf: MetalBuffer,
    decay_beta: MetalBuffer,
    mixer_tmp: MetalBuffer,
    mixer_out: MetalBuffer,
    idx_q_norm: MetalBuffer,
    idx_q: MetalBuffer,
    idx_kw: MetalBuffer,
    idx_scores: MetalBuffer,
    topk_indices: MetalBuffer,
    ffn_hidden: MetalBuffer,
    ffn_out: MetalBuffer,
    router_logits: MetalBuffer,
    moe_topk_ids: MetalBuffer,
    moe_topk_weights: MetalBuffer,
    moe_latent_in: MetalBuffer,
    moe_rot_buf: MetalBuffer,
    moe_expert_hidden: MetalBuffer,
    moe_latent_out: MetalBuffer,
    moe_routed_out: MetalBuffer,
    target_h: MetalBuffer,
    logits: MetalBuffer,
}

/// Low-level Apple Silicon Metal GPU backend for Mistral 5 (`NemoChonk`), driven by the
/// shared [`Mistral5Engine`] host orchestrator.
pub struct MetalMistral5Backend {
    dev: MetalDevice,
    device_name: String,
    pipelines: Mistral5Pipelines,
    config: Mistral5Config,
    weights: Mistral5MetalWeights,
    gdp_states: Vec<Option<GdpState>>,
    dsa_states: Vec<Option<DsaState>>,
    mtp_state: Option<Mistral5MtpState>,
    scratch: ScratchBuffers,
    capacity: usize,
    max_chunk: usize,
    max_verify: usize,
    kv_precision: Mistral5KvPrecision,
    lat_calib: Option<LatentCovCollector>,
}

/// Stateful Apple Silicon Metal inference engine for Mistral 5 (`NemoChonk`).
pub type Mistral5MetalModel = Mistral5Engine<MetalMistral5Backend>;

impl Mistral5MetalModel {
    /// Loads a Mistral 5 checkpoint directory onto the system default Apple Silicon Metal GPU.
    ///
    /// # Errors
    ///
    /// Returns an error if config loading, shader compilation, or weight/cache allocation fails.
    pub fn load(
        model_dir: impl AsRef<Path>,
        capacity: usize,
        max_chunk: usize,
        precision: Mistral5DensePrecision,
    ) -> Result<Self> {
        Self::load_with_options(
            model_dir,
            capacity,
            max_chunk,
            precision,
            Mistral5KvPrecision::Bf16,
            Mistral5MoePrecision::Mxfp4,
        )
    }

    /// Loads a Mistral 5 checkpoint directory with explicit dense, KV cache, and MoE precisions.
    ///
    /// # Errors
    ///
    /// Returns an error if config loading, shader compilation, or weight/cache allocation fails.
    pub fn load_with_options(
        model_dir: impl AsRef<Path>,
        capacity: usize,
        max_chunk: usize,
        precision: Mistral5DensePrecision,
        kv_precision: Mistral5KvPrecision,
        moe_precision: Mistral5MoePrecision,
    ) -> Result<Self> {
        let dev = MetalDevice::system_default()?;
        let config = Mistral5Config::load(model_dir.as_ref())?;
        let pipelines = Mistral5Pipelines::compile(&dev)?;
        let weights = Mistral5MetalWeights::load_with_moe(
            &dev,
            model_dir.as_ref(),
            &config,
            precision,
            moe_precision,
        )?;
        Self::from_parts(
            dev,
            pipelines,
            config,
            weights,
            capacity,
            max_chunk,
            kv_precision,
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "allocates per-block GDP/DSA/MTP state buffers and shared scratch slabs"
    )]
    fn from_parts(
        dev: MetalDevice,
        pipelines: Mistral5Pipelines,
        config: Mistral5Config,
        weights: Mistral5MetalWeights,
        capacity: usize,
        max_chunk: usize,
        kv_precision: Mistral5KvPrecision,
    ) -> Result<Self> {
        let max_chunk = max_chunk.max(1);
        let capacity = capacity.max(max_chunk);
        let dim = config.dim;
        let num_streams = config.num_residual_streams();

        let gdp_cfg = config.gdp.as_ref();
        let dsa_cfg = config.dsa.as_ref();
        let moe_cfg = config.moe.as_ref();

        let gdp_conv_dim = gdp_cfg.map_or(0, |g| {
            g.n_qk_heads * g.qk_head_dim
                + g.n_qk_heads * g.num_householder * g.qk_head_dim
                + g.n_v_heads * g.num_householder * g.v_head_dim
        });
        let gdp_out_dim = gdp_cfg.map_or(0, |g| g.n_v_heads * g.v_head_dim);
        let gdp_qkv_stride = gdp_conv_dim + gdp_out_dim;
        let gdp_db_stride = gdp_cfg.map_or(0, |g| g.n_v_heads * (1 + g.num_householder));

        let dsa_qkv_stride = (config.n_heads + 2 * config.n_kv_heads) * config.head_dim;
        let dsa_out_dim = config.n_heads * config.head_dim;
        let idx_heads = dsa_cfg.map_or(4, |d| d.n_heads);
        let idx_dim = dsa_cfg.map_or(128, |d| d.head_dim);
        let topk_dsa = dsa_cfg.map_or(2048, |d| d.topk);

        let num_experts = moe_cfg.map_or(1, |m| m.num_experts);
        let moe_topk = moe_cfg.map_or(1, |m| m.num_experts_per_tok);
        let moe_latent = moe_cfg.map_or(dim, |m| m.expert_latent_dim);
        let moe_hidden = moe_cfg.map_or(config.hidden_dim, |m| m.expert_hidden_dim);
        let max_ffn_hidden = config.hidden_dim.max(moe_hidden);

        let max_verify = weights
            .mtp
            .as_ref()
            .map_or(1, |m| (m.depth + 1).clamp(1, 8));
        let mut gdp_states = Vec::with_capacity(weights.blocks.len());
        let mut dsa_states = Vec::with_capacity(weights.blocks.len());
        for blk in &weights.blocks {
            match &blk.mixer {
                MixerWeights::Gdp(_) => {
                    let g = gdp_cfg.context("GDP layer missing `gdp` config")?;
                    let conv_elems = gdp_conv_dim * (g.conv_kernel_size - 1);
                    let ssm_elems = g.n_v_heads * g.v_head_dim * g.qk_head_dim;
                    let conv_state = dev.alloc_buffer(conv_elems * 4)?;
                    let ssm_state = dev.alloc_buffer(ssm_elems * 4)?;
                    let conv_snapshots = dev.alloc_buffer(max_verify * conv_elems * 4)?;
                    let ssm_snapshots = dev.alloc_buffer(max_verify * ssm_elems * 4)?;
                    gdp_states.push(Some(GdpState {
                        conv_state,
                        ssm_state,
                        conv_snapshots,
                        ssm_snapshots,
                        conv_elems,
                        ssm_elems,
                    }));
                    dsa_states.push(None);
                }
                MixerWeights::Dsa(dsa_w) => {
                    let kv = DsaKvCache::alloc(&dev, capacity, config.head_dim, kv_precision)?;
                    let idx_k_cache = if dsa_w.indexer.is_some() {
                        Some(dev.alloc_buffer(capacity * idx_dim * 2)?)
                    } else {
                        None
                    };
                    gdp_states.push(None);
                    dsa_states.push(Some(DsaState { kv, idx_k_cache }));
                }
            }
        }

        let mtp_state = if let Some(mtp_w) = weights.mtp.as_ref() {
            let mtp_idx_dim = mtp_w.dsa_cfg.head_dim;
            let kv = DsaKvCache::alloc(&dev, capacity, config.head_dim, kv_precision)?;
            let idx_k_cache = if mtp_w.dsa.indexer.is_some() {
                Some(dev.alloc_buffer(capacity * mtp_idx_dim * 2)?)
            } else {
                None
            };
            Some(Mistral5MtpState {
                dsa: DsaState { kv, idx_k_cache },
                pos: 0,
                ready: false,
                ready_h_offset: 0,
                concat_buf: dev.alloc_buffer(max_chunk * 2 * dim * 2)?,
                residual_buf: dev.alloc_buffer(max_chunk * dim * 2)?,
                h_in_buf: dev.alloc_buffer(max_chunk * dim * 2)?,
                h_out_buf: dev.alloc_buffer(max_chunk * dim * 2)?,
                draft_logits: dev.alloc_buffer(mtp_w.depth.max(1) * config.vocab_size * 4)?,
            })
        } else {
            None
        };

        let max_qkv_stride = gdp_qkv_stride.max(dsa_qkv_stride).max(dim);
        let max_mixer_tmp = gdp_out_dim.max(dsa_out_dim).max(dim);

        let scratch = ScratchBuffers {
            token_ids: dev.alloc_buffer(max_chunk * 4)?,
            streams: dev.alloc_buffer(max_chunk * num_streams * dim * 4)?,
            normed1: dev.alloc_buffer(max_chunk * dim * 2)?,
            normed2: dev.alloc_buffer(max_chunk * dim * 2)?,
            qkv_buf: dev.alloc_buffer(max_chunk * max_qkv_stride * 2)?,
            decay_beta: dev.alloc_buffer(max_chunk * gdp_db_stride.max(1) * 2)?,
            mixer_tmp: dev.alloc_buffer(max_chunk * max_mixer_tmp * 2)?,
            mixer_out: dev.alloc_buffer(max_chunk * dim * 2)?,
            idx_q_norm: dev.alloc_buffer(max_chunk * dim * 2)?,
            idx_q: dev.alloc_buffer(max_chunk * idx_heads * idx_dim * 2)?,
            idx_kw: dev.alloc_buffer(max_chunk * (idx_dim + idx_heads) * 2)?,
            idx_scores: dev.alloc_buffer(max_chunk * capacity * 4)?,
            topk_indices: dev.alloc_buffer(max_chunk * topk_dsa * 4)?,
            ffn_hidden: dev.alloc_buffer(max_chunk * max_ffn_hidden * 2)?,
            ffn_out: dev.alloc_buffer(max_chunk * dim * 2)?,
            router_logits: dev.alloc_buffer(max_chunk * num_experts * 4)?,
            moe_topk_ids: dev.alloc_buffer(max_chunk * moe_topk * 4)?,
            moe_topk_weights: dev.alloc_buffer(max_chunk * moe_topk * 4)?,
            moe_latent_in: dev.alloc_buffer(max_chunk * moe_latent * 2)?,
            moe_rot_buf: dev
                .alloc_buffer(max_chunk * (moe_topk * moe_hidden).max(moe_latent) * 4)?,
            moe_expert_hidden: dev.alloc_buffer(max_chunk * moe_topk * moe_hidden * 2)?,
            moe_latent_out: dev.alloc_buffer(max_chunk * moe_latent * 2)?,
            moe_routed_out: dev.alloc_buffer(max_chunk * dim * 2)?,
            target_h: dev.alloc_buffer(max_chunk * dim * 2)?,
            logits: dev.alloc_buffer(max_verify * config.vocab_size * 4)?,
        };

        let moe_block_indices: Vec<usize> = weights
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| matches!(b.ffn, FfnWeights::Moe { .. }).then_some(i))
            .collect();
        let lat_calib =
            LatentCovCollector::from_env(weights.blocks.len(), &moe_block_indices, moe_latent);

        let device_name = dev.name();
        let backend = MetalMistral5Backend {
            dev,
            device_name,
            pipelines,
            config: config.clone(),
            weights,
            gdp_states,
            dsa_states,
            mtp_state,
            scratch,
            capacity,
            max_chunk,
            max_verify,
            kv_precision,
            lat_calib,
        };
        Ok(Mistral5Engine::from_backend(
            backend, config, capacity, max_chunk, max_verify,
        ))
    }
}

impl Mistral5Backend for MetalMistral5Backend {
    fn backend_name(&self) -> &'static str {
        "mistral5-metal"
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn weight_bytes(&self) -> usize {
        self.weights.total_bytes()
    }

    fn dense_precision(&self) -> Mistral5DensePrecision {
        self.weights.precision
    }

    fn kv_precision(&self) -> Mistral5KvPrecision {
        self.kv_precision
    }

    fn moe_precision(&self) -> Mistral5MoePrecision {
        self.weights.moe_precision
    }

    fn has_mtp(&self) -> bool {
        self.weights.mtp.is_some() && self.mtp_state.is_some()
    }

    fn mtp_depth(&self) -> usize {
        self.weights.mtp.as_ref().map_or(0, |m| m.depth)
    }

    fn reset_gpu_state(&mut self) -> Result<()> {
        for st in self.gdp_states.iter_mut().flatten() {
            st.conv_state.zero();
            st.ssm_state.zero();
        }
        if let Some(mtp_st) = self.mtp_state.as_mut() {
            mtp_st.pos = 0;
            mtp_st.ready = false;
            mtp_st.ready_h_offset = 0;
        }
        Ok(())
    }

    fn set_mtp_ready(&mut self, ready: bool) {
        if let Some(mtp_st) = self.mtp_state.as_mut() {
            mtp_st.ready = ready;
        }
    }

    fn set_mtp_pos(&mut self, pos: usize) {
        if let Some(mtp_st) = self.mtp_state.as_mut() {
            mtp_st.pos = pos;
        }
    }

    fn mtp_is_ready(&self) -> bool {
        self.mtp_state.as_ref().is_some_and(|s| s.ready)
    }

    fn capture_prefix_state(&self, pos: usize) -> Result<CapturedPrefixState> {
        let gdp = self
            .gdp_states
            .iter()
            .map(|opt| {
                opt.as_ref().map(|st| {
                    (
                        st.conv_state.as_bytes().to_vec(),
                        st.ssm_state.as_bytes().to_vec(),
                    )
                })
            })
            .collect();
        let (last_target_h, mtp_valid) = if let Some(mtp_st) = self.mtp_state.as_ref()
            && mtp_st.ready
            && mtp_st.pos == pos
        {
            let h_bytes = self.config.dim * 2;
            let start = mtp_st.ready_h_offset;
            let end = start + h_bytes;
            let src = self.scratch.target_h.as_bytes();
            if end <= src.len() {
                (Some(src[start..end].to_vec()), true)
            } else {
                (None, false)
            }
        } else {
            (None, false)
        };
        Ok(CapturedPrefixState {
            gdp,
            last_target_h,
            mtp_valid,
        })
    }

    fn restore_gdp_state(&mut self, gdp: &[Option<(Vec<u8>, Vec<u8>)>]) -> Result<()> {
        ensure!(
            gdp.len() == self.gdp_states.len(),
            "prefix snapshot GDP layer count mismatch"
        );
        for (dst_opt, src_opt) in self.gdp_states.iter_mut().zip(gdp) {
            if let (Some(dst), Some((conv, ssm))) = (dst_opt.as_mut(), src_opt.as_ref()) {
                dst.conv_state.as_bytes_mut().copy_from_slice(conv);
                dst.ssm_state.as_bytes_mut().copy_from_slice(ssm);
            }
        }
        Ok(())
    }

    fn restore_target_h_row0(&mut self, h_bytes: &[u8]) -> Result<()> {
        self.scratch.target_h.as_bytes_mut()[..h_bytes.len()].copy_from_slice(h_bytes);
        Ok(())
    }

    fn forward_chunk(
        &mut self,
        start_pos: usize,
        tokens: &[u32],
        logits_mode: LogitsMode,
        save_gdp_snapshots: bool,
    ) -> Result<()> {
        Self::forward_chunk(self, start_pos, tokens, logits_mode, save_gdp_snapshots)
    }

    fn sync_logits(&mut self, _num_rows: usize) -> Result<()> {
        Ok(())
    }

    fn logits_rows(&self, num_rows: usize) -> &[f32] {
        &self.scratch.logits.as_f32()[..num_rows * self.config.vocab_size]
    }

    fn run_mtp_from_target_h(
        &mut self,
        next_tokens: &[u32],
        compute_last_logits: bool,
        rollback_slot: Option<usize>,
    ) -> Result<()> {
        Self::run_mtp_from_target_h(self, next_tokens, compute_last_logits, rollback_slot)
    }

    fn stage_mtp_draft_hidden(&mut self, step: usize) -> Result<()> {
        let dim_bytes = self.config.dim * 2;
        let mtp_st = self.mtp_state.as_mut().context("MTP state missing")?;
        let src_off = if step == 1 { mtp_st.ready_h_offset } else { 0 };
        let src_bytes = mtp_st.h_out_buf.as_bytes()[src_off..src_off + dim_bytes].to_vec();
        mtp_st.h_in_buf.as_bytes_mut()[..dim_bytes].copy_from_slice(&src_bytes);
        Ok(())
    }

    fn run_mtp_single_draft(
        &mut self,
        token_id: u32,
        mtp_pos: usize,
        draft_slot: usize,
    ) -> Result<()> {
        Self::run_mtp_single_draft(self, token_id, mtp_pos, draft_slot)
    }

    fn sync_draft_logits_slot(&mut self, _slot: usize) -> Result<()> {
        Ok(())
    }

    fn draft_logits_slot(&self, slot: usize) -> Result<&[f32]> {
        let vocab = self.config.vocab_size;
        let mtp_st = self.mtp_state.as_ref().context("MTP state missing")?;
        Ok(&mtp_st.draft_logits.as_f32()[slot * vocab..(slot + 1) * vocab])
    }

    fn draft_logits_rows(&self, num_slots: usize) -> Result<&[f32]> {
        let mtp_st = self.mtp_state.as_ref().context("MTP state missing")?;
        Ok(&mtp_st.draft_logits.as_f32()[..num_slots * self.config.vocab_size])
    }
}

impl MetalMistral5Backend {
    #[expect(
        clippy::too_many_lines,
        reason = "complete 40-block forward pass encoded into a single command buffer"
    )]
    #[expect(clippy::cast_possible_truncation, reason = "dimensions fit in u32")]
    fn forward_chunk(
        &mut self,
        start_pos: usize,
        tokens: &[u32],
        logits_mode: LogitsMode,
        save_gdp_snapshots: bool,
    ) -> Result<()> {
        let t_len = tokens.len();
        ensure!(
            t_len > 0 && t_len <= self.max_chunk,
            "invalid chunk size {t_len}"
        );

        // Write token IDs into unified-memory buffer before encoding.
        {
            let dst = self.scratch.token_ids.as_bytes_mut();
            for (i, &tok) in tokens.iter().enumerate() {
                dst[i * 4..(i + 1) * 4].copy_from_slice(&tok.to_le_bytes());
            }
        }

        let dim = self.config.dim as u32;
        let num_streams = self.config.num_residual_streams() as u32;
        let eps = self.config.norm_eps;
        let max_forget = self.config.wide_residual_max_forget();
        let clamp_scale = self.config.squared_relu_tanh_clamp_scale;
        let inv_clamp_scale = 1.0f32 / clamp_scale;
        let m = t_len as u32;

        let mut cmd = self.dev.begin_cmd()?;

        // 1. Initialize wide residual streams from token embeddings.
        {
            let params = EmbedInitParams {
                num_tokens: m,
                dim,
                num_streams,
            };
            cmd.dispatch(
                &self.pipelines.embed_wide_init,
                (dim.div_ceil(256), m, 1),
                (256, 1, 1),
                &[
                    (&self.weights.embed_tokens, 0),
                    (&self.scratch.token_ids, 0),
                    (&self.scratch.streams, 0),
                ],
                Some(&params),
            );
        }

        // 2. Run all 40 decoder blocks in one serial command encoder.
        for b_idx in 0..self.weights.blocks.len() {
            let blk = &self.weights.blocks[b_idx];

            // 2a. Block start: read mixer input (and shortcut MoE input BEFORE mixer writes!).
            match &blk.ffn {
                FfnWeights::Moe { moe, .. } => {
                    let params = WideOpsParams {
                        num_tokens: m,
                        dim,
                        num_streams,
                        flags: 4 | 8, // read1 + read2
                        eps,
                        max_forget,
                        write_logit: [0.0; 4],
                        retention_logit: [0.0; 4],
                        read1_logit: blk.attn_conn.read,
                        read2_logit: moe.shortcut_read,
                    };
                    cmd.dispatch(
                        &self.pipelines.wide_residual_op,
                        (m, 1, 1),
                        (256, 1, 1),
                        &[
                            (&self.scratch.streams, 0),
                            (&self.scratch.mixer_out, 0),
                            (&self.scratch.ffn_out, 0),
                            (&blk.attn_norm_w, 0),
                            (&self.scratch.normed1, 0),
                            (&moe.shortcut_norm_w, 0),
                            (&self.scratch.normed2, 0),
                        ],
                        Some(&params),
                    );
                }
                FfnWeights::None | FfnWeights::Dense { .. } => {
                    let params = WideOpsParams {
                        num_tokens: m,
                        dim,
                        num_streams,
                        flags: 4, // read1 only
                        eps,
                        max_forget,
                        write_logit: [0.0; 4],
                        retention_logit: [0.0; 4],
                        read1_logit: blk.attn_conn.read,
                        read2_logit: [0.0; 4],
                    };
                    cmd.dispatch(
                        &self.pipelines.wide_residual_op,
                        (m, 1, 1),
                        (256, 1, 1),
                        &[
                            (&self.scratch.streams, 0),
                            (&self.scratch.mixer_out, 0),
                            (&self.scratch.ffn_out, 0),
                            (&blk.attn_norm_w, 0),
                            (&self.scratch.normed1, 0),
                            (&blk.attn_norm_w, 0),
                            (&self.scratch.normed2, 0),
                        ],
                        Some(&params),
                    );
                }
            }

            // 2b. Mixer: GDP linear attention or DSA sparse MQA.
            match &blk.mixer {
                MixerWeights::Gdp(gdp_w) => {
                    let g = self.config.gdp.as_ref().expect("gdp config");
                    let st = self.gdp_states[b_idx].as_ref().expect("gdp state");
                    let q_dim = (g.n_qk_heads * g.qk_head_dim) as u32;
                    let k_dim = (g.n_qk_heads * g.num_householder * g.qk_head_dim) as u32;
                    let v_dim = (g.n_v_heads * g.num_householder * g.v_head_dim) as u32;
                    let conv_dim = q_dim + k_dim + v_dim;
                    let out_dim = (g.n_v_heads * g.v_head_dim) as u32;
                    let qkv_stride = conv_dim + out_dim;
                    let db_stride = (g.n_v_heads * (1 + g.num_householder)) as u32;

                    // Projection 1: [wq; wk; wv; wo_gate]
                    dispatch_linear_wm(
                        &mut cmd,
                        &self.pipelines,
                        &self.scratch.normed1,
                        &gdp_w.wqkv_gate,
                        &self.scratch.qkv_buf,
                        m,
                        qkv_stride,
                        dim,
                        dim,
                        qkv_stride,
                        0,
                        0,
                    );
                    // Projection 2: [w_decay; w_beta]
                    dispatch_linear_bf16(
                        &mut cmd,
                        &self.pipelines,
                        &self.scratch.normed1,
                        &gdp_w.w_decay_beta,
                        &self.scratch.decay_beta,
                        m,
                        db_stride,
                        dim,
                        dim,
                        db_stride,
                        0,
                        0,
                    );
                    // Causal Conv1d + SiLU on q||k||v
                    let snap_flag = u32::from(save_gdp_snapshots);
                    let conv_p = GdpConvParams {
                        num_tokens: m,
                        conv_dim,
                        qkv_stride,
                        save_snapshots: snap_flag,
                    };
                    cmd.dispatch(
                        &self.pipelines.gdp_conv1d_silu,
                        (conv_dim.div_ceil(256), 1, 1),
                        (256, 1, 1),
                        &[
                            (&self.scratch.qkv_buf, 0),
                            (&st.conv_state, 0),
                            (&gdp_w.conv_w, 0),
                            (&st.conv_snapshots, 0),
                        ],
                        Some(&conv_p),
                    );
                    // 3-Householder Gated DeltaProduct recurrence
                    let rec_p = GdpRecurrenceParams {
                        num_tokens: m,
                        n_heads: g.n_v_heads as u32,
                        qk_head_dim: g.qk_head_dim as u32,
                        v_head_dim: g.v_head_dim as u32,
                        num_householder: g.num_householder as u32,
                        qkv_stride,
                        decay_beta_stride: db_stride,
                        #[expect(clippy::cast_precision_loss, reason = "small head dim")]
                        q_scale: (g.qk_head_dim as f32).sqrt().recip(),
                        save_snapshots: snap_flag,
                    };
                    cmd.dispatch(
                        &self.pipelines.gdp_delta_h3,
                        (g.n_v_heads as u32, 1, 1),
                        (128, 1, 1),
                        &[
                            (&self.scratch.qkv_buf, 0),
                            (&self.scratch.decay_beta, 0),
                            (&gdp_w.a_log, 0),
                            (&gdp_w.dt_bias, 0),
                            (&st.ssm_state, 0),
                            (&self.scratch.mixer_tmp, 0),
                            (&st.ssm_snapshots, 0),
                        ],
                        Some(&rec_p),
                    );
                    // Mamba-2 gated RMSNorm (`norm_before_gate = false`, group_size = 64)
                    let gn_p = GdpGatedNormParams {
                        num_tokens: m,
                        n_heads: g.n_v_heads as u32,
                        head_v_dim: g.v_head_dim as u32,
                        gate_stride: qkv_stride,
                        gate_offset: conv_dim,
                        eps,
                    };
                    cmd.dispatch(
                        &self.pipelines.gdp_mamba2_norm,
                        (g.n_v_heads as u32, m, 1),
                        (32, 1, 1),
                        &[
                            (&self.scratch.mixer_tmp, 0),
                            (&self.scratch.qkv_buf, 0),
                            (&gdp_w.o_norm_w, 0),
                        ],
                        Some(&gn_p),
                    );
                    // Output projection wo: [1536 -> 3072]
                    dispatch_linear_wm(
                        &mut cmd,
                        &self.pipelines,
                        &self.scratch.mixer_tmp,
                        &gdp_w.o_proj,
                        &self.scratch.mixer_out,
                        m,
                        dim,
                        out_dim,
                        out_dim,
                        dim,
                        0,
                        0,
                    );
                }
                MixerWeights::Dsa(dsa_w) => {
                    let dsa_cfg = self.config.dsa.as_ref().expect("dsa config");
                    let st = self.dsa_states[b_idx].as_ref().expect("dsa state");
                    let n_heads = self.config.n_heads as u32;
                    let head_dim = self.config.head_dim as u32;
                    let q_size = n_heads * head_dim;
                    let qkv_stride = q_size + 2 * head_dim;
                    let topk = dsa_cfg.topk as u32;
                    let idx_heads = dsa_cfg.n_heads as u32;
                    let idx_dim = dsa_cfg.head_dim as u32;
                    let kw_stride = idx_dim + idx_heads;

                    // QKV projection: [4608, 3072]
                    dispatch_linear_wm(
                        &mut cmd,
                        &self.pipelines,
                        &self.scratch.normed1,
                        &dsa_w.wqkv,
                        &self.scratch.qkv_buf,
                        m,
                        qkv_stride,
                        dim,
                        dim,
                        qkv_stride,
                        0,
                        0,
                    );
                    // Append K and V to layer's KV cache
                    let append_p = DsaCacheAppendParams {
                        num_tokens: m,
                        start_pos: start_pos as u32,
                        head_dim,
                        qkv_stride,
                        k_offset: q_size,
                        v_offset: q_size + head_dim,
                    };
                    match &st.kv {
                        DsaKvCache::Bf16 { k_cache, v_cache } => {
                            cmd.dispatch(
                                &self.pipelines.dsa_kv_append,
                                (head_dim.div_ceil(256), m, 1),
                                (256, 1, 1),
                                &[(&self.scratch.qkv_buf, 0), (k_cache, 0), (v_cache, 0)],
                                Some(&append_p),
                            );
                        }
                        DsaKvCache::Nvfp4 { k_q, k_s, v_q, v_s } => {
                            cmd.dispatch(
                                &self.pipelines.dsa_kv_append_nvfp4,
                                (m, 2, 1),
                                (32, 1, 1),
                                &[
                                    (&self.scratch.qkv_buf, 0),
                                    (k_q, 0),
                                    (k_s, 0),
                                    (v_q, 0),
                                    (v_s, 0),
                                ],
                                Some(&append_p),
                            );
                        }
                    }

                    // Lightning indexer: always update idx_k_cache; score+topk when any row >= topk.
                    if let (Some(idx_w), Some(idx_k_cache)) =
                        (dsa_w.indexer.as_ref(), st.idx_k_cache.as_ref())
                    {
                        dispatch_linear_bf16(
                            &mut cmd,
                            &self.pipelines,
                            &self.scratch.normed1,
                            &idx_w.wk_weights_proj,
                            &self.scratch.idx_kw,
                            m,
                            kw_stride,
                            dim,
                            dim,
                            kw_stride,
                            0,
                            0,
                        );
                        let idx_ap = DsaIdxAppendParams {
                            num_tokens: m,
                            start_pos: start_pos as u32,
                            idx_dim,
                            kw_stride,
                            eps: dsa_cfg.norm_eps,
                        };
                        cmd.dispatch(
                            &self.pipelines.dsa_idx_k_norm_append,
                            (m, 1, 1),
                            (128, 1, 1),
                            &[
                                (&self.scratch.idx_kw, 0),
                                (&idx_w.k_norm_w, 0),
                                (&idx_w.k_norm_b, 0),
                                (idx_k_cache, 0),
                            ],
                            Some(&idx_ap),
                        );

                        if start_pos + t_len > dsa_cfg.topk {
                            let ln_p = NormParams {
                                num_tokens: m,
                                dim,
                                eps: dsa_cfg.norm_eps,
                            };
                            cmd.dispatch(
                                &self.pipelines.layernorm_bf16,
                                (m, 1, 1),
                                (256, 1, 1),
                                &[
                                    (&self.scratch.normed1, 0),
                                    (&idx_w.q_input_norm_w, 0),
                                    (&idx_w.q_input_norm_b, 0),
                                    (&self.scratch.idx_q_norm, 0),
                                ],
                                Some(&ln_p),
                            );
                            dispatch_linear_wm(
                                &mut cmd,
                                &self.pipelines,
                                &self.scratch.idx_q_norm,
                                &idx_w.wq_b,
                                &self.scratch.idx_q,
                                m,
                                idx_heads * idx_dim,
                                dim,
                                dim,
                                idx_heads * idx_dim,
                                0,
                                0,
                            );
                            let max_k_len = (start_pos + t_len) as u32;
                            #[expect(clippy::cast_precision_loss, reason = "small dims")]
                            let weights_scale =
                                ((idx_dim as f32) * (idx_heads as f32)).sqrt().recip();
                            let sc_p = DsaIndexerScoreParams {
                                num_tokens: m,
                                start_pos: start_pos as u32,
                                idx_heads,
                                idx_dim,
                                kw_stride,
                                score_stride: self.capacity as u32,
                                weights_scale,
                            };
                            cmd.dispatch(
                                &self.pipelines.dsa_indexer_scores,
                                (max_k_len.div_ceil(4), m, 1),
                                (128, 1, 1),
                                &[
                                    (&self.scratch.idx_q, 0),
                                    (&self.scratch.idx_kw, 0),
                                    (idx_k_cache, 0),
                                    (&self.scratch.idx_scores, 0),
                                ],
                                Some(&sc_p),
                            );
                            let tk_p = DsaTopkParams {
                                num_tokens: m,
                                start_pos: start_pos as u32,
                                topk,
                                score_stride: self.capacity as u32,
                            };
                            cmd.dispatch(
                                &self.pipelines.dsa_indexer_topk,
                                (m, 1, 1),
                                (256, 1, 1),
                                &[
                                    (&self.scratch.idx_scores, 0),
                                    (&self.scratch.topk_indices, 0),
                                ],
                                Some(&tk_p),
                            );
                        }
                    }

                    // Sparse/Dense MQA Attention
                    #[expect(clippy::cast_precision_loss, reason = "head_dim=256")]
                    let attn_scale = (head_dim as f32).sqrt().recip();
                    let attn_p = DsaAttnParams {
                        num_tokens: m,
                        start_pos: start_pos as u32,
                        n_heads,
                        head_dim,
                        qkv_stride,
                        topk,
                        scale: attn_scale,
                    };
                    match &st.kv {
                        DsaKvCache::Bf16 { k_cache, v_cache } => {
                            cmd.dispatch(
                                &self.pipelines.dsa_mqa_attention,
                                (n_heads, m, 1),
                                (128, 1, 1),
                                &[
                                    (&self.scratch.qkv_buf, 0),
                                    (k_cache, 0),
                                    (v_cache, 0),
                                    (&self.scratch.topk_indices, 0),
                                    (&self.scratch.mixer_tmp, 0),
                                ],
                                Some(&attn_p),
                            );
                        }
                        DsaKvCache::Nvfp4 { k_q, k_s, v_q, v_s } => {
                            cmd.dispatch(
                                &self.pipelines.dsa_mqa_attention_nvfp4,
                                (n_heads, m, 1),
                                (128, 1, 1),
                                &[
                                    (&self.scratch.qkv_buf, 0),
                                    (k_q, 0),
                                    (k_s, 0),
                                    (v_q, 0),
                                    (v_s, 0),
                                    (&self.scratch.topk_indices, 0),
                                    (&self.scratch.mixer_tmp, 0),
                                ],
                                Some(&attn_p),
                            );
                        }
                    }
                    // Output projection wo: [4096 -> 3072]
                    dispatch_linear_wm(
                        &mut cmd,
                        &self.pipelines,
                        &self.scratch.mixer_tmp,
                        &dsa_w.o_proj,
                        &self.scratch.mixer_out,
                        m,
                        dim,
                        q_size,
                        q_size,
                        dim,
                        0,
                        0,
                    );
                }
            }

            // 2c. Write mixer output into wide residual streams (+ read FFN input if block has FFN).
            match &blk.ffn {
                FfnWeights::None => {
                    let params = WideOpsParams {
                        num_tokens: m,
                        dim,
                        num_streams,
                        flags: 1, // write only
                        eps,
                        max_forget,
                        write_logit: blk.attn_conn.write,
                        retention_logit: blk.attn_conn.retention,
                        read1_logit: [0.0; 4],
                        read2_logit: [0.0; 4],
                    };
                    cmd.dispatch(
                        &self.pipelines.wide_residual_op,
                        (m, 1, 1),
                        (256, 1, 1),
                        &[
                            (&self.scratch.streams, 0),
                            (&self.scratch.mixer_out, 0),
                            (&self.scratch.ffn_out, 0),
                            (&blk.attn_norm_w, 0),
                            (&self.scratch.normed1, 0),
                            (&blk.attn_norm_w, 0),
                            (&self.scratch.normed2, 0),
                        ],
                        Some(&params),
                    );
                }
                FfnWeights::Dense {
                    conn,
                    norm_w,
                    dense,
                } => {
                    let params = WideOpsParams {
                        num_tokens: m,
                        dim,
                        num_streams,
                        flags: 1 | 4, // write mixer_out + read1 FFN input
                        eps,
                        max_forget,
                        write_logit: blk.attn_conn.write,
                        retention_logit: blk.attn_conn.retention,
                        read1_logit: conn.read,
                        read2_logit: [0.0; 4],
                    };
                    cmd.dispatch(
                        &self.pipelines.wide_residual_op,
                        (m, 1, 1),
                        (256, 1, 1),
                        &[
                            (&self.scratch.streams, 0),
                            (&self.scratch.mixer_out, 0),
                            (&self.scratch.ffn_out, 0),
                            (norm_w, 0),
                            (&self.scratch.normed1, 0),
                            (norm_w, 0),
                            (&self.scratch.normed2, 0),
                        ],
                        Some(&params),
                    );

                    let inter = self.config.hidden_dim as u32;
                    dispatch_linear_wm(
                        &mut cmd,
                        &self.pipelines,
                        &self.scratch.normed1,
                        &dense.w1,
                        &self.scratch.ffn_hidden,
                        m,
                        inter,
                        dim,
                        dim,
                        inter,
                        0,
                        0,
                    );
                    let act_p = ClampedRelu2Params {
                        num_elements: m * inter,
                        clamp_scale,
                        inv_clamp_scale,
                    };
                    cmd.dispatch(
                        &self.pipelines.clamped_relu2_inplace,
                        ((m * inter).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        &[(&self.scratch.ffn_hidden, 0)],
                        Some(&act_p),
                    );
                    dispatch_linear_wm(
                        &mut cmd,
                        &self.pipelines,
                        &self.scratch.ffn_hidden,
                        &dense.w2,
                        &self.scratch.ffn_out,
                        m,
                        dim,
                        inter,
                        inter,
                        dim,
                        0,
                        0,
                    );

                    // Write dense FFN output into wide residual streams.
                    let w_params = WideOpsParams {
                        num_tokens: m,
                        dim,
                        num_streams,
                        flags: 1,
                        eps,
                        max_forget,
                        write_logit: conn.write,
                        retention_logit: conn.retention,
                        read1_logit: [0.0; 4],
                        read2_logit: [0.0; 4],
                    };
                    cmd.dispatch(
                        &self.pipelines.wide_residual_op,
                        (m, 1, 1),
                        (256, 1, 1),
                        &[
                            (&self.scratch.streams, 0),
                            (&self.scratch.ffn_out, 0),
                            (&self.scratch.moe_routed_out, 0),
                            (norm_w, 0),
                            (&self.scratch.normed1, 0),
                            (norm_w, 0),
                            (&self.scratch.normed2, 0),
                        ],
                        Some(&w_params),
                    );
                }
                FfnWeights::Moe { conn, norm_w, moe } => {
                    let mc = self.config.moe.as_ref().expect("moe config");
                    let num_experts = mc.num_experts as u32;
                    let topk = mc.num_experts_per_tok as u32;
                    let latent_dim = mc.expert_latent_dim as u32;
                    let expert_hidden = mc.expert_hidden_dim as u32;
                    let shared_hidden = (mc.expert_hidden_dim * mc.num_shared_experts) as u32;

                    // Write mixer output into wide residual streams & read post-mixer shared-expert input into normed1
                    // (while `normed2` STILL holds the pre-mixer shortcut MoE input!).
                    let params = WideOpsParams {
                        num_tokens: m,
                        dim,
                        num_streams,
                        flags: 1 | 4,
                        eps,
                        max_forget,
                        write_logit: blk.attn_conn.write,
                        retention_logit: blk.attn_conn.retention,
                        read1_logit: conn.read,
                        read2_logit: [0.0; 4],
                    };
                    cmd.dispatch(
                        &self.pipelines.wide_residual_op,
                        (m, 1, 1),
                        (256, 1, 1),
                        &[
                            (&self.scratch.streams, 0),
                            (&self.scratch.mixer_out, 0),
                            (&self.scratch.ffn_out, 0),
                            (norm_w, 0),
                            (&self.scratch.normed1, 0),
                            (norm_w, 0),
                            (&self.scratch.normed2, 0),
                        ],
                        Some(&params),
                    );

                    // --- Routed Latent MoE branch (reads `normed2` from pre-mixer shortcut) ---
                    // Router logits (F32): [m, 512] = normed2 @ gate^T
                    dispatch_linear_bf16_f32(
                        &mut cmd,
                        &self.pipelines,
                        &self.scratch.normed2,
                        &moe.gate,
                        &self.scratch.router_logits,
                        m,
                        num_experts,
                        dim,
                        dim,
                        num_experts,
                        0,
                        0,
                    );
                    let rt_p = RouterTopkParams {
                        num_tokens: m,
                        num_experts,
                        topk,
                        bias_on_logits: u32::from(mc.router_bias_space == "logit"),
                        routed_scale: mc.routed_scale,
                    };
                    cmd.dispatch(
                        &self.pipelines.moe_sigmoid_bias_topk,
                        (m, 1, 1),
                        (128, 1, 1),
                        &[
                            (&self.scratch.router_logits, 0),
                            (&moe.router_biases, 0),
                            (&self.scratch.moe_topk_ids, 0),
                            (&self.scratch.moe_topk_weights, 0),
                        ],
                        Some(&rt_p),
                    );
                    // Down-project shortcut to latent space [3072 -> 768]
                    dispatch_linear_wm(
                        &mut cmd,
                        &self.pipelines,
                        &self.scratch.normed2,
                        &moe.down_proj,
                        &self.scratch.moe_latent_in,
                        m,
                        latent_dim,
                        dim,
                        dim,
                        latent_dim,
                        0,
                        0,
                    );
                    if let Some(lat_col) = self.lat_calib.as_mut()
                        && lat_col.tracks_block(b_idx)
                    {
                        cmd.commit_and_wait()?;
                        let nbytes = (m as usize) * (latent_dim as usize) * 2;
                        let id_bytes = (m as usize) * (topk as usize) * 4;
                        lat_col.record_bf16_bytes_with_routing(
                            b_idx,
                            m as usize,
                            &self.scratch.moe_latent_in.as_bytes()[..nbytes],
                            Some((
                                &self.scratch.moe_topk_ids.as_bytes()[..id_bytes],
                                topk as usize,
                            )),
                        );
                        cmd = self.dev.begin_cmd()?;
                    }
                    // Fused routed experts W1 + clamped squared-ReLU & W2 + weighted combine
                    dispatch_moe_experts(
                        &mut cmd,
                        &self.pipelines,
                        &self.weights.absvq_cbs,
                        moe,
                        &self.scratch,
                        m,
                        topk,
                        latent_dim,
                        expert_hidden,
                        clamp_scale,
                        inv_clamp_scale,
                    );
                    // Latent RMSNorm [768] (in-place via moe_latent_in as output)
                    let ln_p = NormParams {
                        num_tokens: m,
                        dim: latent_dim,
                        eps,
                    };
                    cmd.dispatch(
                        &self.pipelines.rmsnorm_bf16,
                        (m, 1, 1),
                        (256, 1, 1),
                        &[
                            (&self.scratch.moe_latent_out, 0),
                            (&moe.latent_norm_w, 0),
                            (&self.scratch.moe_latent_in, 0),
                        ],
                        Some(&ln_p),
                    );
                    // Up-project latent back to model dim [768 -> 3072]
                    dispatch_linear_wm(
                        &mut cmd,
                        &self.pipelines,
                        &self.scratch.moe_latent_in,
                        &moe.up_proj,
                        &self.scratch.moe_routed_out,
                        m,
                        dim,
                        latent_dim,
                        latent_dim,
                        dim,
                        0,
                        0,
                    );

                    // --- Shared Expert branch (reads post-mixer `normed1`) ---
                    dispatch_linear_wm(
                        &mut cmd,
                        &self.pipelines,
                        &self.scratch.normed1,
                        &moe.shared_w1,
                        &self.scratch.ffn_hidden,
                        m,
                        shared_hidden,
                        dim,
                        dim,
                        shared_hidden,
                        0,
                        0,
                    );
                    let act_p = ClampedRelu2Params {
                        num_elements: m * shared_hidden,
                        clamp_scale,
                        inv_clamp_scale,
                    };
                    cmd.dispatch(
                        &self.pipelines.clamped_relu2_inplace,
                        ((m * shared_hidden).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        &[(&self.scratch.ffn_hidden, 0)],
                        Some(&act_p),
                    );
                    dispatch_linear_wm(
                        &mut cmd,
                        &self.pipelines,
                        &self.scratch.ffn_hidden,
                        &moe.shared_w2,
                        &self.scratch.ffn_out,
                        m,
                        dim,
                        shared_hidden,
                        shared_hidden,
                        dim,
                        0,
                        0,
                    );

                    // Write (routed_out + shared_out) into wide residual streams.
                    let w_params = WideOpsParams {
                        num_tokens: m,
                        dim,
                        num_streams,
                        flags: 1 | 2, // write update1 + update2
                        eps,
                        max_forget,
                        write_logit: conn.write,
                        retention_logit: conn.retention,
                        read1_logit: [0.0; 4],
                        read2_logit: [0.0; 4],
                    };
                    cmd.dispatch(
                        &self.pipelines.wide_residual_op,
                        (m, 1, 1),
                        (256, 1, 1),
                        &[
                            (&self.scratch.streams, 0),
                            (&self.scratch.moe_routed_out, 0),
                            (&self.scratch.ffn_out, 0),
                            (norm_w, 0),
                            (&self.scratch.normed1, 0),
                            (norm_w, 0),
                            (&self.scratch.normed2, 0),
                        ],
                        Some(&w_params),
                    );
                }
            }
        }

        // 3. Final readout + optional LM head (for last token or all verify tokens).
        match logits_mode {
            LogitsMode::None => {}
            LogitsMode::LastOnly => {
                let last_row = (t_len - 1) as u64;
                let last_stream_off = last_row * u64::from(num_streams) * u64::from(dim) * 4;
                let read_p = WideOpsParams {
                    num_tokens: 1,
                    dim,
                    num_streams,
                    flags: 4, // read1 only
                    eps,
                    max_forget,
                    write_logit: [0.0; 4],
                    retention_logit: [0.0; 4],
                    read1_logit: self.weights.final_read_logit,
                    read2_logit: [0.0; 4],
                };
                cmd.dispatch(
                    &self.pipelines.wide_residual_op,
                    (1, 1, 1),
                    (256, 1, 1),
                    &[
                        (&self.scratch.streams, last_stream_off),
                        (&self.scratch.mixer_out, 0),
                        (&self.scratch.ffn_out, 0),
                        (&self.weights.final_norm_w, 0),
                        (&self.scratch.normed1, 0),
                        (&self.weights.final_norm_w, 0),
                        (&self.scratch.normed2, 0),
                    ],
                    Some(&read_p),
                );
                dispatch_linear_wm_f32_at(
                    &mut cmd,
                    &self.pipelines,
                    &self.scratch.normed1,
                    0,
                    &self.weights.lm_head,
                    &self.scratch.logits,
                    0,
                    1,
                    self.config.vocab_size as u32,
                    dim,
                    dim,
                    self.config.vocab_size as u32,
                    0,
                    0,
                );
            }
            LogitsMode::TargetHiddenOnly
            | LogitsMode::TargetHiddenAndLast
            | LogitsMode::TargetHiddenAndAll => {
                // Compute final normed hidden states for ALL `m` tokens into `scratch.target_h`.
                let read_p = WideOpsParams {
                    num_tokens: m,
                    dim,
                    num_streams,
                    flags: 4, // read1 only
                    eps,
                    max_forget,
                    write_logit: [0.0; 4],
                    retention_logit: [0.0; 4],
                    read1_logit: self.weights.final_read_logit,
                    read2_logit: [0.0; 4],
                };
                cmd.dispatch(
                    &self.pipelines.wide_residual_op,
                    (m, 1, 1),
                    (256, 1, 1),
                    &[
                        (&self.scratch.streams, 0),
                        (&self.scratch.mixer_out, 0),
                        (&self.scratch.ffn_out, 0),
                        (&self.weights.final_norm_w, 0),
                        (&self.scratch.target_h, 0),
                        (&self.weights.final_norm_w, 0),
                        (&self.scratch.normed2, 0),
                    ],
                    Some(&read_p),
                );
                match logits_mode {
                    LogitsMode::TargetHiddenAndLast => {
                        let last_h_off = ((t_len - 1) * self.config.dim * 2) as u64;
                        dispatch_linear_wm_f32_at(
                            &mut cmd,
                            &self.pipelines,
                            &self.scratch.target_h,
                            last_h_off,
                            &self.weights.lm_head,
                            &self.scratch.logits,
                            0,
                            1,
                            self.config.vocab_size as u32,
                            dim,
                            dim,
                            self.config.vocab_size as u32,
                            0,
                            0,
                        );
                    }
                    LogitsMode::TargetHiddenAndAll => {
                        ensure!(
                            t_len <= self.max_verify,
                            "verify batch {t_len} exceeds max_verify {}",
                            self.max_verify
                        );
                        dispatch_linear_wm_f32_at(
                            &mut cmd,
                            &self.pipelines,
                            &self.scratch.target_h,
                            0,
                            &self.weights.lm_head,
                            &self.scratch.logits,
                            0,
                            m,
                            self.config.vocab_size as u32,
                            dim,
                            dim,
                            self.config.vocab_size as u32,
                            0,
                            0,
                        );
                    }
                    _ => {}
                }
            }
        }

        cmd.commit_and_wait()?;
        Ok(())
    }

    #[expect(clippy::cast_possible_truncation, reason = "dimensions fit in u32")]
    fn run_mtp_from_target_h(
        &mut self,
        tokens: &[u32],
        compute_last_logits: bool,
        gdp_rollback_slot: Option<usize>,
    ) -> Result<()> {
        let t_len = tokens.len();
        ensure!(
            t_len > 0 && t_len <= self.max_chunk,
            "invalid MTP chunk size {t_len}"
        );
        {
            let dst = self.scratch.token_ids.as_bytes_mut();
            for (i, &tok) in tokens.iter().enumerate() {
                dst[i * 4..(i + 1) * 4].copy_from_slice(&tok.to_le_bytes());
            }
        }
        let mtp_w = self
            .weights
            .mtp
            .as_ref()
            .context("MTP weights not loaded")?;
        let mtp_st = self.mtp_state.as_ref().context("MTP state missing")?;
        let start_pos = mtp_st.pos;
        let mut cmd = self.dev.begin_cmd()?;
        if let Some(slot) = gdp_rollback_slot {
            self.encode_gdp_rollback(&mut cmd, slot);
        }
        self.encode_mtp_forward(
            &mut cmd,
            mtp_w,
            mtp_st,
            t_len as u32,
            start_pos as u32,
            &self.scratch.target_h,
            0,
            compute_last_logits,
            &mtp_st.draft_logits,
            0,
        );
        cmd.commit_and_wait()?;
        let mtp_st = self.mtp_state.as_mut().expect("checked above");
        mtp_st.pos = start_pos + t_len;
        mtp_st.ready_h_offset = (t_len - 1) * self.config.dim * 2;
        Ok(())
    }

    #[expect(clippy::cast_possible_truncation, reason = "dimensions fit in u32")]
    fn run_mtp_single_draft(
        &mut self,
        token: u32,
        mtp_pos: usize,
        draft_slot: usize,
    ) -> Result<()> {
        self.scratch.token_ids.as_bytes_mut()[..4].copy_from_slice(&token.to_le_bytes());
        let mtp_w = self
            .weights
            .mtp
            .as_ref()
            .context("MTP weights not loaded")?;
        let mtp_st = self.mtp_state.as_ref().context("MTP state missing")?;
        let logits_off = (draft_slot * self.config.vocab_size * 4) as u64;
        let mut cmd = self.dev.begin_cmd()?;
        self.encode_mtp_forward(
            &mut cmd,
            mtp_w,
            mtp_st,
            1,
            mtp_pos as u32,
            &mtp_st.h_in_buf,
            0,
            true,
            &mtp_st.draft_logits,
            logits_off,
        );
        cmd.commit_and_wait()?;
        Ok(())
    }

    #[expect(clippy::cast_possible_truncation, reason = "state sizes fit in u32")]
    fn encode_gdp_rollback(&self, cmd: &mut MetalCmdEncoder, slot: usize) {
        for st in self.gdp_states.iter().flatten() {
            let conv_p = CopyF32Params {
                num_elements: st.conv_elems as u32,
                src_offset: (slot * st.conv_elems) as u32,
            };
            cmd.dispatch(
                &self.pipelines.copy_f32,
                ((st.conv_elems as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                &[(&st.conv_snapshots, 0), (&st.conv_state, 0)],
                Some(&conv_p),
            );
            let ssm_p = CopyF32Params {
                num_elements: st.ssm_elems as u32,
                src_offset: (slot * st.ssm_elems) as u32,
            };
            cmd.dispatch(
                &self.pipelines.copy_f32,
                ((st.ssm_elems as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                &[(&st.ssm_snapshots, 0), (&st.ssm_state, 0)],
                Some(&ssm_p),
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::cast_possible_truncation,
        reason = "encodes complete 1-layer Mistral 5 MTP forward pass into one command buffer"
    )]
    fn encode_mtp_forward(
        &self,
        cmd: &mut MetalCmdEncoder,
        mtp_w: &Mistral5MtpWeights,
        mtp_st: &Mistral5MtpState,
        m: u32,
        start_pos: u32,
        h_in_buf: &MetalBuffer,
        h_in_offset: u64,
        compute_last_logits: bool,
        logits_dst: &MetalBuffer,
        logits_dst_offset: u64,
    ) {
        let dim = self.config.dim as u32;
        let eps = self.config.norm_eps;
        let clamp_scale = self.config.squared_relu_tanh_clamp_scale;
        let inv_clamp_scale = 1.0f32 / clamp_scale;

        // 1. [norm_e(embed(tok)) || norm_h(h_in)] -> mtp_st.concat_buf [m, 2*dim]
        let embed_norm_ref = mtp_w.norm_e_w.as_ref().unwrap_or(&mtp_w.final_norm_w);
        let hidden_norm_ref = mtp_w.norm_h_w.as_ref().unwrap_or(&mtp_w.final_norm_w);
        let cat_p = MtpEmbedConcatParams {
            num_tokens: m,
            dim,
            apply_norms: u32::from(mtp_w.apply_norms),
            eps,
        };
        cmd.dispatch(
            &self.pipelines.mtp_embed_concat_norm,
            (m, 1, 1),
            (256, 1, 1),
            &[
                (&self.weights.embed_tokens, 0),
                (&self.scratch.token_ids, 0),
                (h_in_buf, h_in_offset),
                (embed_norm_ref, 0),
                (hidden_norm_ref, 0),
                (&mtp_st.concat_buf, 0),
            ],
            Some(&cat_p),
        );

        // 2. Project [2*dim -> dim] into mtp_st.residual_buf (also shortcut_in!)
        dispatch_linear_wm(
            cmd,
            &self.pipelines,
            &mtp_st.concat_buf,
            &mtp_w.linear,
            &mtp_st.residual_buf,
            m,
            dim,
            2 * dim,
            2 * dim,
            dim,
            0,
            0,
        );

        // 3. Attention pre-norm (and shortcut MoE pre-norm BEFORE attention mutates residual!)
        let norm_p = NormParams {
            num_tokens: m,
            dim,
            eps,
        };
        cmd.dispatch(
            &self.pipelines.rmsnorm_bf16,
            (m, 1, 1),
            (256, 1, 1),
            &[
                (&mtp_st.residual_buf, 0),
                (&mtp_w.attn_norm_w, 0),
                (&self.scratch.normed1, 0),
            ],
            Some(&norm_p),
        );
        if mtp_w.has_shortcut
            && let Some(moe) = mtp_w.moe.as_ref()
        {
            cmd.dispatch(
                &self.pipelines.rmsnorm_bf16,
                (m, 1, 1),
                (256, 1, 1),
                &[
                    (&mtp_st.residual_buf, 0),
                    (&moe.shortcut_norm_w, 0),
                    (&self.scratch.normed2, 0),
                ],
                Some(&norm_p),
            );
        }

        // 4. DSA Sparse MQA + Lightning Indexer using MTP's dedicated KV/indexer cache.
        {
            let dsa_w = &mtp_w.dsa;
            let dsa_cfg = &mtp_w.dsa_cfg;
            let st = &mtp_st.dsa;
            let n_heads = self.config.n_heads as u32;
            let head_dim = self.config.head_dim as u32;
            let q_size = n_heads * head_dim;
            let qkv_stride = q_size + 2 * head_dim;
            let topk = dsa_cfg.topk as u32;
            let idx_heads = dsa_cfg.n_heads as u32;
            let idx_dim = dsa_cfg.head_dim as u32;
            let kw_stride = idx_dim + idx_heads;

            dispatch_linear_wm(
                cmd,
                &self.pipelines,
                &self.scratch.normed1,
                &dsa_w.wqkv,
                &self.scratch.qkv_buf,
                m,
                qkv_stride,
                dim,
                dim,
                qkv_stride,
                0,
                0,
            );
            let append_p = DsaCacheAppendParams {
                num_tokens: m,
                start_pos,
                head_dim,
                qkv_stride,
                k_offset: q_size,
                v_offset: q_size + head_dim,
            };
            match &st.kv {
                DsaKvCache::Bf16 { k_cache, v_cache } => {
                    cmd.dispatch(
                        &self.pipelines.dsa_kv_append,
                        (head_dim.div_ceil(256), m, 1),
                        (256, 1, 1),
                        &[(&self.scratch.qkv_buf, 0), (k_cache, 0), (v_cache, 0)],
                        Some(&append_p),
                    );
                }
                DsaKvCache::Nvfp4 { k_q, k_s, v_q, v_s } => {
                    cmd.dispatch(
                        &self.pipelines.dsa_kv_append_nvfp4,
                        (m, 2, 1),
                        (32, 1, 1),
                        &[
                            (&self.scratch.qkv_buf, 0),
                            (k_q, 0),
                            (k_s, 0),
                            (v_q, 0),
                            (v_s, 0),
                        ],
                        Some(&append_p),
                    );
                }
            }

            if let (Some(idx_w), Some(idx_k_cache)) =
                (dsa_w.indexer.as_ref(), st.idx_k_cache.as_ref())
            {
                dispatch_linear_bf16(
                    cmd,
                    &self.pipelines,
                    &self.scratch.normed1,
                    &idx_w.wk_weights_proj,
                    &self.scratch.idx_kw,
                    m,
                    kw_stride,
                    dim,
                    dim,
                    kw_stride,
                    0,
                    0,
                );
                let idx_ap = DsaIdxAppendParams {
                    num_tokens: m,
                    start_pos,
                    idx_dim,
                    kw_stride,
                    eps: dsa_cfg.norm_eps,
                };
                cmd.dispatch(
                    &self.pipelines.dsa_idx_k_norm_append,
                    (m, 1, 1),
                    (128, 1, 1),
                    &[
                        (&self.scratch.idx_kw, 0),
                        (&idx_w.k_norm_w, 0),
                        (&idx_w.k_norm_b, 0),
                        (idx_k_cache, 0),
                    ],
                    Some(&idx_ap),
                );
                if (start_pos + m) as usize > dsa_cfg.topk {
                    let ln_p = NormParams {
                        num_tokens: m,
                        dim,
                        eps: dsa_cfg.norm_eps,
                    };
                    cmd.dispatch(
                        &self.pipelines.layernorm_bf16,
                        (m, 1, 1),
                        (256, 1, 1),
                        &[
                            (&self.scratch.normed1, 0),
                            (&idx_w.q_input_norm_w, 0),
                            (&idx_w.q_input_norm_b, 0),
                            (&self.scratch.idx_q_norm, 0),
                        ],
                        Some(&ln_p),
                    );
                    dispatch_linear_wm(
                        cmd,
                        &self.pipelines,
                        &self.scratch.idx_q_norm,
                        &idx_w.wq_b,
                        &self.scratch.idx_q,
                        m,
                        idx_heads * idx_dim,
                        dim,
                        dim,
                        idx_heads * idx_dim,
                        0,
                        0,
                    );
                    let max_k_len = start_pos + m;
                    #[expect(clippy::cast_precision_loss, reason = "small dims")]
                    let weights_scale = ((idx_dim as f32) * (idx_heads as f32)).sqrt().recip();
                    let sc_p = DsaIndexerScoreParams {
                        num_tokens: m,
                        start_pos,
                        idx_heads,
                        idx_dim,
                        kw_stride,
                        score_stride: self.capacity as u32,
                        weights_scale,
                    };
                    cmd.dispatch(
                        &self.pipelines.dsa_indexer_scores,
                        (max_k_len.div_ceil(4), m, 1),
                        (128, 1, 1),
                        &[
                            (&self.scratch.idx_q, 0),
                            (&self.scratch.idx_kw, 0),
                            (idx_k_cache, 0),
                            (&self.scratch.idx_scores, 0),
                        ],
                        Some(&sc_p),
                    );
                    let tk_p = DsaTopkParams {
                        num_tokens: m,
                        start_pos,
                        topk,
                        score_stride: self.capacity as u32,
                    };
                    cmd.dispatch(
                        &self.pipelines.dsa_indexer_topk,
                        (m, 1, 1),
                        (256, 1, 1),
                        &[
                            (&self.scratch.idx_scores, 0),
                            (&self.scratch.topk_indices, 0),
                        ],
                        Some(&tk_p),
                    );
                }
            }

            #[expect(clippy::cast_precision_loss, reason = "head_dim=256")]
            let attn_scale = (head_dim as f32).sqrt().recip();
            let attn_p = DsaAttnParams {
                num_tokens: m,
                start_pos,
                n_heads,
                head_dim,
                qkv_stride,
                topk,
                scale: attn_scale,
            };
            match &st.kv {
                DsaKvCache::Bf16 { k_cache, v_cache } => {
                    cmd.dispatch(
                        &self.pipelines.dsa_mqa_attention,
                        (n_heads, m, 1),
                        (128, 1, 1),
                        &[
                            (&self.scratch.qkv_buf, 0),
                            (k_cache, 0),
                            (v_cache, 0),
                            (&self.scratch.topk_indices, 0),
                            (&self.scratch.mixer_tmp, 0),
                        ],
                        Some(&attn_p),
                    );
                }
                DsaKvCache::Nvfp4 { k_q, k_s, v_q, v_s } => {
                    cmd.dispatch(
                        &self.pipelines.dsa_mqa_attention_nvfp4,
                        (n_heads, m, 1),
                        (128, 1, 1),
                        &[
                            (&self.scratch.qkv_buf, 0),
                            (k_q, 0),
                            (k_s, 0),
                            (v_q, 0),
                            (v_s, 0),
                            (&self.scratch.topk_indices, 0),
                            (&self.scratch.mixer_tmp, 0),
                        ],
                        Some(&attn_p),
                    );
                }
            }
            dispatch_linear_wm(
                cmd,
                &self.pipelines,
                &self.scratch.mixer_tmp,
                &dsa_w.o_proj,
                &self.scratch.mixer_out,
                m,
                dim,
                q_size,
                q_size,
                dim,
                0,
                0,
            );
        }

        // 5. residual += attn_out; normed1 = RMSNorm(residual, ffn_norm_w)
        let add1_p = AddRmsNormParams {
            num_tokens: m,
            dim,
            has_delta2: 0,
            eps,
        };
        cmd.dispatch(
            &self.pipelines.add_rmsnorm_bf16,
            (m, 1, 1),
            (256, 1, 1),
            &[
                (&mtp_st.residual_buf, 0),
                (&self.scratch.mixer_out, 0),
                (&self.scratch.ffn_out, 0),
                (&mtp_w.ffn_norm_w, 0),
                (&self.scratch.normed1, 0),
            ],
            Some(&add1_p),
        );

        // 6. MoE (shortcut or post-attn) or Dense FFN, then residual += ffn_out & final mtp_norm!
        if let Some(moe) = mtp_w.moe.as_ref() {
            let mc = self.config.moe.as_ref().expect("moe config");
            let num_experts = mc.num_experts as u32;
            let topk = mc.num_experts_per_tok as u32;
            let latent_dim = mc.expert_latent_dim as u32;
            let expert_hidden = mc.expert_hidden_dim as u32;
            let shared_hidden = (mc.expert_hidden_dim * mc.num_shared_experts) as u32;

            let routed_in = if mtp_w.has_shortcut {
                &self.scratch.normed2
            } else {
                &self.scratch.normed1
            };
            dispatch_linear_bf16_f32(
                cmd,
                &self.pipelines,
                routed_in,
                &moe.gate,
                &self.scratch.router_logits,
                m,
                num_experts,
                dim,
                dim,
                num_experts,
                0,
                0,
            );
            let rt_p = RouterTopkParams {
                num_tokens: m,
                num_experts,
                topk,
                bias_on_logits: u32::from(mc.router_bias_space == "logit"),
                routed_scale: mc.routed_scale,
            };
            cmd.dispatch(
                &self.pipelines.moe_sigmoid_bias_topk,
                (m, 1, 1),
                (128, 1, 1),
                &[
                    (&self.scratch.router_logits, 0),
                    (&moe.router_biases, 0),
                    (&self.scratch.moe_topk_ids, 0),
                    (&self.scratch.moe_topk_weights, 0),
                ],
                Some(&rt_p),
            );
            dispatch_linear_wm(
                cmd,
                &self.pipelines,
                routed_in,
                &moe.down_proj,
                &self.scratch.moe_latent_in,
                m,
                latent_dim,
                dim,
                dim,
                latent_dim,
                0,
                0,
            );
            dispatch_moe_experts(
                cmd,
                &self.pipelines,
                &self.weights.absvq_cbs,
                moe,
                &self.scratch,
                m,
                topk,
                latent_dim,
                expert_hidden,
                clamp_scale,
                inv_clamp_scale,
            );
            let ln_p = NormParams {
                num_tokens: m,
                dim: latent_dim,
                eps,
            };
            cmd.dispatch(
                &self.pipelines.rmsnorm_bf16,
                (m, 1, 1),
                (256, 1, 1),
                &[
                    (&self.scratch.moe_latent_out, 0),
                    (&moe.latent_norm_w, 0),
                    (&self.scratch.moe_latent_in, 0),
                ],
                Some(&ln_p),
            );
            dispatch_linear_wm(
                cmd,
                &self.pipelines,
                &self.scratch.moe_latent_in,
                &moe.up_proj,
                &self.scratch.moe_routed_out,
                m,
                dim,
                latent_dim,
                latent_dim,
                dim,
                0,
                0,
            );

            // Shared expert reads post-attn `normed1`
            dispatch_linear_wm(
                cmd,
                &self.pipelines,
                &self.scratch.normed1,
                &moe.shared_w1,
                &self.scratch.ffn_hidden,
                m,
                shared_hidden,
                dim,
                dim,
                shared_hidden,
                0,
                0,
            );
            let act_p = ClampedRelu2Params {
                num_elements: m * shared_hidden,
                clamp_scale,
                inv_clamp_scale,
            };
            cmd.dispatch(
                &self.pipelines.clamped_relu2_inplace,
                ((m * shared_hidden).div_ceil(256), 1, 1),
                (256, 1, 1),
                &[(&self.scratch.ffn_hidden, 0)],
                Some(&act_p),
            );
            dispatch_linear_wm(
                cmd,
                &self.pipelines,
                &self.scratch.ffn_hidden,
                &moe.shared_w2,
                &self.scratch.ffn_out,
                m,
                dim,
                shared_hidden,
                shared_hidden,
                dim,
                0,
                0,
            );

            let add2_p = AddRmsNormParams {
                num_tokens: m,
                dim,
                has_delta2: 1,
                eps,
            };
            cmd.dispatch(
                &self.pipelines.add_rmsnorm_bf16,
                (m, 1, 1),
                (256, 1, 1),
                &[
                    (&mtp_st.residual_buf, 0),
                    (&self.scratch.moe_routed_out, 0),
                    (&self.scratch.ffn_out, 0),
                    (&mtp_w.final_norm_w, 0),
                    (&mtp_st.h_out_buf, 0),
                ],
                Some(&add2_p),
            );
        } else if let Some(dense) = mtp_w.dense.as_ref() {
            let inter = self.config.hidden_dim as u32;
            dispatch_linear_wm(
                cmd,
                &self.pipelines,
                &self.scratch.normed1,
                &dense.w1,
                &self.scratch.ffn_hidden,
                m,
                inter,
                dim,
                dim,
                inter,
                0,
                0,
            );
            let act_p = ClampedRelu2Params {
                num_elements: m * inter,
                clamp_scale,
                inv_clamp_scale,
            };
            cmd.dispatch(
                &self.pipelines.clamped_relu2_inplace,
                ((m * inter).div_ceil(256), 1, 1),
                (256, 1, 1),
                &[(&self.scratch.ffn_hidden, 0)],
                Some(&act_p),
            );
            dispatch_linear_wm(
                cmd,
                &self.pipelines,
                &self.scratch.ffn_hidden,
                &dense.w2,
                &self.scratch.ffn_out,
                m,
                dim,
                inter,
                inter,
                dim,
                0,
                0,
            );
            let add2_p = AddRmsNormParams {
                num_tokens: m,
                dim,
                has_delta2: 0,
                eps,
            };
            cmd.dispatch(
                &self.pipelines.add_rmsnorm_bf16,
                (m, 1, 1),
                (256, 1, 1),
                &[
                    (&mtp_st.residual_buf, 0),
                    (&self.scratch.ffn_out, 0),
                    (&self.scratch.ffn_out, 0),
                    (&mtp_w.final_norm_w, 0),
                    (&mtp_st.h_out_buf, 0),
                ],
                Some(&add2_p),
            );
        }

        // 7. Shared LM head on the last token of `mtp_st.h_out_buf` -> `logits_dst`.
        if compute_last_logits {
            let last_off = u64::from(m - 1) * u64::from(dim) * 2;
            dispatch_linear_wm_f32_at(
                cmd,
                &self.pipelines,
                &mtp_st.h_out_buf,
                last_off,
                &self.weights.lm_head,
                logits_dst,
                logits_dst_offset,
                1,
                self.config.vocab_size as u32,
                dim,
                dim,
                self.config.vocab_size as u32,
                0,
                0,
            );
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "explicit strided GEMM/GEMV dispatch using standard (m, n, k, x, w, y) notation"
)]
fn dispatch_linear_wm(
    cmd: &mut MetalCmdEncoder,
    pipes: &Mistral5Pipelines,
    x: &MetalBuffer,
    w: &WeightMatrix,
    y: &MetalBuffer,
    m: u32,
    n: u32,
    k: u32,
    x_stride: u32,
    y_stride: u32,
    x_col_offset: u32,
    y_col_offset: u32,
) {
    match w {
        WeightMatrix::Bf16(buf) => dispatch_linear_bf16(
            cmd,
            pipes,
            x,
            buf,
            y,
            m,
            n,
            k,
            x_stride,
            y_stride,
            x_col_offset,
            y_col_offset,
        ),
        WeightMatrix::Mxfp8 { q, s } => {
            let p = LinearParams {
                m,
                n,
                k,
                x_stride,
                y_stride,
                x_col_offset,
                y_col_offset,
            };
            if m >= 8 {
                cmd.dispatch(
                    &pipes.gemm_mxfp8,
                    (n.div_ceil(32), m.div_ceil(32), 1),
                    (128, 1, 1),
                    &[(x, 0), (q, 0), (s, 0), (y, 0)],
                    Some(&p),
                );
            } else {
                cmd.dispatch(
                    &pipes.gemv_mxfp8,
                    (n.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    &[(x, 0), (q, 0), (s, 0), (y, 0)],
                    Some(&p),
                );
            }
        }
        WeightMatrix::Int8 { q, s } => {
            let p = LinearParams {
                m,
                n,
                k,
                x_stride,
                y_stride,
                x_col_offset,
                y_col_offset,
            };
            if m >= 8 {
                cmd.dispatch(
                    &pipes.gemm_int8,
                    (n.div_ceil(32), m.div_ceil(32), 1),
                    (128, 1, 1),
                    &[(x, 0), (q, 0), (s, 0), (y, 0)],
                    Some(&p),
                );
            } else {
                cmd.dispatch(
                    &pipes.gemv_int8,
                    (n.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    &[(x, 0), (q, 0), (s, 0), (y, 0)],
                    Some(&p),
                );
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "explicit per-matrix W1/W2 MoE expert dispatch across MXFP4, NVFP4, and AbsVQ formats"
)]
fn dispatch_moe_experts(
    cmd: &mut MetalCmdEncoder,
    pipes: &Mistral5Pipelines,
    cbs: &AbsVqCodebooks,
    moe: &MoeFfnWeights,
    scratch: &ScratchBuffers,
    m: u32,
    topk: u32,
    latent_dim: u32,
    expert_hidden: u32,
    clamp_scale: f32,
    inv_clamp_scale: f32,
) {
    // 1. Dispatch W1 + clamped squared-ReLU according to `moe.w1_fmt`.
    match moe.w1_fmt {
        MoeMatrixFormat::Mxfp4 => {
            let w1_p = MoeMxfp4W1Params {
                num_tokens: m,
                topk,
                latent_dim,
                hidden_dim: expert_hidden,
                clamp_scale,
                inv_clamp_scale,
            };
            cmd.dispatch(
                &pipes.moe_mxfp4_w1_act,
                (expert_hidden.div_ceil(4), topk, m),
                (128, 1, 1),
                &[
                    (&scratch.moe_latent_in, 0),
                    (&scratch.moe_topk_ids, 0),
                    (&moe.w1_q, 0),
                    (&moe.w1_s, 0),
                    (&scratch.moe_expert_hidden, 0),
                ],
                Some(&w1_p),
            );
        }
        MoeMatrixFormat::Nvfp4 => {
            let w1_p = MoeNvfp4W1Params {
                num_tokens: m,
                topk,
                latent_dim,
                hidden_dim: expert_hidden,
                global_scale: moe.w1_global_scale,
                clamp_scale,
                inv_clamp_scale,
            };
            cmd.dispatch(
                &pipes.moe_nvfp4_w1_act,
                (expert_hidden.div_ceil(4), topk, m),
                (128, 1, 1),
                &[
                    (&scratch.moe_latent_in, 0),
                    (&scratch.moe_topk_ids, 0),
                    (&moe.w1_q, 0),
                    (&moe.w1_s, 0),
                    (&scratch.moe_expert_hidden, 0),
                ],
                Some(&w1_p),
            );
        }
        MoeMatrixFormat::AbsVq4d256 | MoeMatrixFormat::AbsVq8d256 => {
            let rot_p = Fwht256Params {
                rows: m,
                k: latent_dim,
            };
            cmd.dispatch(
                &pipes.fwht256_bf16_to_f32,
                (latent_dim / 256, m, 1),
                (32, 1, 1),
                &[(&scratch.moe_latent_in, 0), (&scratch.moe_rot_buf, 0)],
                Some(&rot_p),
            );
            let (p_w1, cb) = match moe.w1_fmt {
                MoeMatrixFormat::AbsVq4d256 => (&pipes.moe_absvq4d256_w1_act_rot, &cbs.k4d_256),
                MoeMatrixFormat::AbsVq8d256 => (&pipes.moe_absvq256_w1_act_rot, &cbs.k8d_256),
                _ => unreachable!(),
            };
            let w1_p = MoeAbsVqW1Params {
                num_tokens: m,
                topk,
                latent_dim,
                hidden_dim: expert_hidden,
                group_shift: moe.group_shift,
                clamp_scale,
                inv_clamp_scale,
            };
            cmd.dispatch(
                p_w1,
                (expert_hidden.div_ceil(4), topk, m),
                (128, 1, 1),
                &[
                    (&scratch.moe_rot_buf, 0),
                    (&scratch.moe_topk_ids, 0),
                    (&moe.w1_q, 0),
                    (&moe.w1_s, 0),
                    (cb, 0),
                    (&scratch.moe_expert_hidden, 0),
                ],
                Some(&w1_p),
            );
        }
        MoeMatrixFormat::AbsVq8d16 | MoeMatrixFormat::AbsVq4096 => {
            let (p_w1, cb) = match moe.w1_fmt {
                MoeMatrixFormat::AbsVq8d16 => (&pipes.moe_absvq8d16_w1_act, &cbs.k8d_16),
                MoeMatrixFormat::AbsVq4096 => (&pipes.moe_absvq4096_w1_act, &cbs.k8d_4096),
                _ => unreachable!(),
            };
            let w1_p = MoeAbsVqW1Params {
                num_tokens: m,
                topk,
                latent_dim,
                hidden_dim: expert_hidden,
                group_shift: moe.group_shift,
                clamp_scale,
                inv_clamp_scale,
            };
            cmd.dispatch(
                p_w1,
                (expert_hidden.div_ceil(4), topk, m),
                (128, 1, 1),
                &[
                    (&scratch.moe_latent_in, 0),
                    (&scratch.moe_topk_ids, 0),
                    (&moe.w1_q, 0),
                    (&moe.w1_s, 0),
                    (cb, 0),
                    (&scratch.moe_expert_hidden, 0),
                ],
                Some(&w1_p),
            );
        }
    }

    // 2. Dispatch W2 + weighted combine independently according to `moe.w2_fmt`.
    match moe.w2_fmt {
        MoeMatrixFormat::Mxfp4 => {
            let w2_p = MoeMxfp4W2Params {
                num_tokens: m,
                topk,
                latent_dim,
                hidden_dim: expert_hidden,
            };
            cmd.dispatch(
                &pipes.moe_mxfp4_w2_combine,
                (latent_dim.div_ceil(4), m, 1),
                (128, 1, 1),
                &[
                    (&scratch.moe_expert_hidden, 0),
                    (&scratch.moe_topk_ids, 0),
                    (&scratch.moe_topk_weights, 0),
                    (&moe.w2_q, 0),
                    (&moe.w2_s, 0),
                    (&scratch.moe_latent_out, 0),
                ],
                Some(&w2_p),
            );
        }
        MoeMatrixFormat::Nvfp4 => {
            let w2_p = MoeNvfp4W2Params {
                num_tokens: m,
                topk,
                latent_dim,
                hidden_dim: expert_hidden,
                global_scale: moe.w2_global_scale,
            };
            cmd.dispatch(
                &pipes.moe_nvfp4_w2_combine,
                (latent_dim.div_ceil(4), m, 1),
                (128, 1, 1),
                &[
                    (&scratch.moe_expert_hidden, 0),
                    (&scratch.moe_topk_ids, 0),
                    (&scratch.moe_topk_weights, 0),
                    (&moe.w2_q, 0),
                    (&moe.w2_s, 0),
                    (&scratch.moe_latent_out, 0),
                ],
                Some(&w2_p),
            );
        }
        MoeMatrixFormat::AbsVq8d16 | MoeMatrixFormat::AbsVq8d256 => {
            let rot_p = Fwht256Params {
                rows: m * topk,
                k: expert_hidden,
            };
            cmd.dispatch(
                &pipes.fwht256_bf16_to_f32,
                (expert_hidden / 256, m * topk, 1),
                (32, 1, 1),
                &[(&scratch.moe_expert_hidden, 0), (&scratch.moe_rot_buf, 0)],
                Some(&rot_p),
            );
            let (p_w2, cb) = match moe.w2_fmt {
                MoeMatrixFormat::AbsVq8d16 => (&pipes.moe_absvq8d16_w2_combine_rot, &cbs.k8d_16),
                MoeMatrixFormat::AbsVq8d256 => (&pipes.moe_absvq256_w2_combine_rot, &cbs.k8d_256),
                _ => unreachable!(),
            };
            let w2_p = MoeAbsVqW2Params {
                num_tokens: m,
                topk,
                latent_dim,
                hidden_dim: expert_hidden,
                group_shift: moe.group_shift,
            };
            cmd.dispatch(
                p_w2,
                (latent_dim, m, 1),
                (160, 1, 1),
                &[
                    (&scratch.moe_rot_buf, 0),
                    (&scratch.moe_topk_ids, 0),
                    (&scratch.moe_topk_weights, 0),
                    (&moe.w2_q, 0),
                    (&moe.w2_s, 0),
                    (cb, 0),
                    (&scratch.moe_latent_out, 0),
                ],
                Some(&w2_p),
            );
        }
        MoeMatrixFormat::AbsVq4d256 | MoeMatrixFormat::AbsVq4096 => {
            let (p_w2, cb) = match moe.w2_fmt {
                MoeMatrixFormat::AbsVq4d256 => (&pipes.moe_absvq4d256_w2_combine, &cbs.k4d_256),
                MoeMatrixFormat::AbsVq4096 => (&pipes.moe_absvq4096_w2_combine, &cbs.k8d_4096),
                _ => unreachable!(),
            };
            let w2_p = MoeAbsVqW2Params {
                num_tokens: m,
                topk,
                latent_dim,
                hidden_dim: expert_hidden,
                group_shift: moe.group_shift,
            };
            cmd.dispatch(
                p_w2,
                (latent_dim.div_ceil(4), m, 1),
                (128, 1, 1),
                &[
                    (&scratch.moe_expert_hidden, 0),
                    (&scratch.moe_topk_ids, 0),
                    (&scratch.moe_topk_weights, 0),
                    (&moe.w2_q, 0),
                    (&moe.w2_s, 0),
                    (cb, 0),
                    (&scratch.moe_latent_out, 0),
                ],
                Some(&w2_p),
            );
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "explicit strided GEMV-to-F32 dispatch with byte offsets"
)]
fn dispatch_linear_wm_f32_at(
    cmd: &mut MetalCmdEncoder,
    pipes: &Mistral5Pipelines,
    x: &MetalBuffer,
    x_byte_off: u64,
    w: &WeightMatrix,
    y: &MetalBuffer,
    y_byte_off: u64,
    m: u32,
    n: u32,
    k: u32,
    x_stride: u32,
    y_stride: u32,
    x_col_offset: u32,
    y_col_offset: u32,
) {
    let p = LinearParams {
        m,
        n,
        k,
        x_stride,
        y_stride,
        x_col_offset,
        y_col_offset,
    };
    match w {
        WeightMatrix::Bf16(buf) => {
            cmd.dispatch(
                &pipes.gemv_bf16_f32,
                (n.div_ceil(4), m.div_ceil(8), 1),
                (128, 1, 1),
                &[(x, x_byte_off), (buf, 0), (y, y_byte_off)],
                Some(&p),
            );
        }
        WeightMatrix::Mxfp8 { q, s } => {
            cmd.dispatch(
                &pipes.gemv_mxfp8_f32,
                (n.div_ceil(4), m.div_ceil(8), 1),
                (128, 1, 1),
                &[(x, x_byte_off), (q, 0), (s, 0), (y, y_byte_off)],
                Some(&p),
            );
        }
        WeightMatrix::Int8 { q, s } => {
            cmd.dispatch(
                &pipes.gemv_int8_f32,
                (n.div_ceil(4), m.div_ceil(8), 1),
                (128, 1, 1),
                &[(x, x_byte_off), (q, 0), (s, 0), (y, y_byte_off)],
                Some(&p),
            );
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "explicit strided GEMM/GEMV dispatch using standard (m, n, k, x, w, y) notation"
)]
fn dispatch_linear_bf16(
    cmd: &mut MetalCmdEncoder,
    pipes: &Mistral5Pipelines,
    x: &MetalBuffer,
    w: &MetalBuffer,
    y: &MetalBuffer,
    m: u32,
    n: u32,
    k: u32,
    x_stride: u32,
    y_stride: u32,
    x_col_offset: u32,
    y_col_offset: u32,
) {
    let p = LinearParams {
        m,
        n,
        k,
        x_stride,
        y_stride,
        x_col_offset,
        y_col_offset,
    };
    if m >= 8 {
        cmd.dispatch(
            &pipes.gemm_bf16,
            (n.div_ceil(32), m.div_ceil(32), 1),
            (128, 1, 1),
            &[(x, 0), (w, 0), (y, 0)],
            Some(&p),
        );
    } else {
        cmd.dispatch(
            &pipes.gemv_bf16,
            (n.div_ceil(4), 1, 1),
            (128, 1, 1),
            &[(x, 0), (w, 0), (y, 0)],
            Some(&p),
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "explicit strided GEMV-to-F32 dispatch using standard (m, n, k, x, w, y) notation"
)]
fn dispatch_linear_bf16_f32(
    cmd: &mut MetalCmdEncoder,
    pipes: &Mistral5Pipelines,
    x: &MetalBuffer,
    w: &MetalBuffer,
    y: &MetalBuffer,
    m: u32,
    n: u32,
    k: u32,
    x_stride: u32,
    y_stride: u32,
    x_col_offset: u32,
    y_col_offset: u32,
) {
    let p = LinearParams {
        m,
        n,
        k,
        x_stride,
        y_stride,
        x_col_offset,
        y_col_offset,
    };
    cmd.dispatch(
        &pipes.gemv_bf16_f32,
        (n.div_ceil(4), m.div_ceil(8), 1),
        (128, 1, 1),
        &[(x, 0), (w, 0), (y, 0)],
        Some(&p),
    );
}

pub use crate::host_sampling::sample_logits_sparse as sample_logits;

#[cfg(test)]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    reason = "self-contained GPU vs CPU numerical parity test harnesses"
)]
mod tests {
    use super::*;
    use crate::absvq::{ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_256_CB, ABSVQ_4096_CB};

    fn to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn from_bf16_buf(buf: &MetalBuffer) -> Vec<f32> {
        buf.as_u16()
            .iter()
            .map(|&bits| bf16::from_bits(bits).to_f32())
            .collect()
    }

    fn det_vec(len: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut s = u64::from(seed).wrapping_add(1);
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / ((1u32 << 31) as f32) * 2.0 - 1.0;
                u * scale
            })
            .collect()
    }

    #[test]
    fn metal_mistral5_wide_residual_parity() {
        let dev = MetalDevice::system_default().expect("Metal device");
        let pipes = Mistral5Pipelines::compile(&dev).expect("compile Mistral 5 MSL");

        let m = 2usize;
        let dim = 256usize;
        let streams_init = det_vec(m * 3 * dim, 1, 1.0);
        let upd1: Vec<f32> = det_vec(m * dim, 2, 0.5)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let upd2: Vec<f32> = det_vec(m * dim, 3, 0.5)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let w1: Vec<f32> = det_vec(dim, 4, 1.2)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let w2: Vec<f32> = det_vec(dim, 5, 1.2)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();

        let write_logit = [0.3f32, -0.4, 0.8, 0.0];
        let ret_logit = [2.5f32, 1.0, -0.5, 0.0];
        let read1_logit = [0.2f32, 0.7, -0.3, 0.0];
        let read2_logit = [-0.6f32, 0.1, 0.9, 0.0];
        let eps = 1e-5f32;
        let max_forget = 0.1f32;

        // CPU reference
        let sig = |x: f32| 1.0f32 / (1.0 + (-x).exp());
        let mut streams_ref = streams_init.clone();
        let mut out1_ref = vec![0.0f32; m * dim];
        let mut out2_ref = vec![0.0f32; m * dim];
        for row in 0..m {
            let mut mix1 = vec![0.0f32; dim];
            let mut mix2 = vec![0.0f32; dim];
            for col in 0..dim {
                let u = upd1[row * dim + col] + upd2[row * dim + col];
                for s in 0..3 {
                    let idx = (row * 3 + s) * dim + col;
                    let wf = 2.0 * sig(write_logit[s]);
                    let rf = 1.0 - max_forget * sig(-ret_logit[s]);
                    streams_ref[idx] = streams_ref[idx] * rf + u * wf;
                    mix1[col] += sig(read1_logit[s]) * streams_ref[idx];
                    mix2[col] += sig(read2_logit[s]) * streams_ref[idx];
                }
                mix1[col] = bf16::from_f32(mix1[col]).to_f32();
                mix2[col] = bf16::from_f32(mix2[col]).to_f32();
            }
            let inv1 = (mix1.iter().map(|v| v * v).sum::<f32>() / dim as f32 + eps)
                .sqrt()
                .recip();
            let inv2 = (mix2.iter().map(|v| v * v).sum::<f32>() / dim as f32 + eps)
                .sqrt()
                .recip();
            for col in 0..dim {
                out1_ref[row * dim + col] = bf16::from_f32(mix1[col] * inv1 * w1[col]).to_f32();
                out2_ref[row * dim + col] = bf16::from_f32(mix2[col] * inv2 * w2[col]).to_f32();
            }
        }

        let b_streams = dev.buffer_from_f32(&streams_init).expect("buf");
        let b_u1 = dev.buffer_from_bytes(&to_bf16_bytes(&upd1)).expect("buf");
        let b_u2 = dev.buffer_from_bytes(&to_bf16_bytes(&upd2)).expect("buf");
        let b_w1 = dev.buffer_from_bytes(&to_bf16_bytes(&w1)).expect("buf");
        let b_w2 = dev.buffer_from_bytes(&to_bf16_bytes(&w2)).expect("buf");
        let b_o1 = dev.alloc_buffer(m * dim * 2).expect("buf");
        let b_o2 = dev.alloc_buffer(m * dim * 2).expect("buf");

        let params = WideOpsParams {
            num_tokens: m as u32,
            dim: dim as u32,
            num_streams: 3,
            flags: 1 | 2 | 4 | 8,
            eps,
            max_forget,
            write_logit,
            retention_logit: ret_logit,
            read1_logit,
            read2_logit,
        };
        let mut cmd = dev.begin_cmd().expect("cmd");
        cmd.dispatch(
            &pipes.wide_residual_op,
            (m as u32, 1, 1),
            (256, 1, 1),
            &[
                (&b_streams, 0),
                (&b_u1, 0),
                (&b_u2, 0),
                (&b_w1, 0),
                (&b_o1, 0),
                (&b_w2, 0),
                (&b_o2, 0),
            ],
            Some(&params),
        );
        cmd.commit_and_wait().expect("gpu");

        let max_s_err = b_streams
            .as_f32()
            .iter()
            .zip(&streams_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_o1_err = from_bf16_buf(&b_o1)
            .iter()
            .zip(&out1_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_o2_err = from_bf16_buf(&b_o2)
            .iter()
            .zip(&out2_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_s_err < 1e-5, "streams max err {max_s_err}");
        assert!(max_o1_err < 2e-2, "out1 max err {max_o1_err}");
        assert!(max_o2_err < 2e-2, "out2 max err {max_o2_err}");
    }

    #[test]
    fn metal_mistral5_gemv_and_gemm_parity() {
        let dev = MetalDevice::system_default().expect("Metal device");
        let pipes = Mistral5Pipelines::compile(&dev).expect("compile");

        for (m, n, k) in [(1usize, 128usize, 512usize), (4, 128, 512), (17, 73, 384)] {
            let x: Vec<f32> = det_vec(m * k, 10, 0.5)
                .into_iter()
                .map(|v| bf16::from_f32(v).to_f32())
                .collect();
            let w: Vec<f32> = det_vec(n * k, 11, 0.5)
                .into_iter()
                .map(|v| bf16::from_f32(v).to_f32())
                .collect();

            let mut y_ref = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut s = 0.0f64;
                    for kk in 0..k {
                        s += f64::from(x[r * k + kk]) * f64::from(w[c * k + kk]);
                    }
                    y_ref[r * n + c] = s as f32;
                }
            }

            let bx = dev.buffer_from_bytes(&to_bf16_bytes(&x)).expect("buf");
            let bw = dev.buffer_from_bytes(&to_bf16_bytes(&w)).expect("buf");
            let by = dev.alloc_buffer(m * n * 2).expect("buf");

            let mut cmd = dev.begin_cmd().expect("cmd");
            dispatch_linear_bf16(
                &mut cmd, &pipes, &bx, &bw, &by, m as u32, n as u32, k as u32, k as u32, n as u32,
                0, 0,
            );
            cmd.commit_and_wait().expect("gpu");

            let got = from_bf16_buf(&by);
            let max_err = got
                .iter()
                .zip(&y_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 0.15, "m={m} n={n} k={k} max_err={max_err}");
        }
    }

    #[test]
    fn metal_mistral5_gdp_conv_householder3_mamba2_parity() {
        let dev = MetalDevice::system_default().expect("Metal device");
        let pipes = Mistral5Pipelines::compile(&dev).expect("compile");

        let t_len = 5usize;
        let n_heads = 2usize;
        let qk_dim = 128usize;
        let v_dim = 64usize;
        let h_steps = 3usize;
        let q_tot = n_heads * qk_dim;
        let k_tot = n_heads * h_steps * qk_dim;
        let v_tot = n_heads * h_steps * v_dim;
        let conv_dim = q_tot + k_tot + v_tot;
        let out_dim = n_heads * v_dim;
        let qkv_stride = conv_dim + out_dim;
        let db_stride = n_heads * (1 + h_steps);

        let qkv_init: Vec<f32> = det_vec(t_len * qkv_stride, 20, 0.5)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let conv_w: Vec<f32> = det_vec(conv_dim * 4, 21, 0.5)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let db: Vec<f32> = det_vec(t_len * db_stride, 22, 0.8)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let a_log = vec![-0.5f32, 0.2f32];
        let dt_bias = vec![0.1f32, -0.3f32];
        let o_norm_w: Vec<f32> = det_vec(out_dim, 23, 1.0)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();

        // CPU reference
        let silu = |x: f32| x / (1.0 + (-x).exp());
        let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
        let softplus = |x: f32| if x > 20.0 { x } else { (1.0 + x.exp()).ln() };

        let mut qkv_ref = qkv_init.clone();
        let mut conv_st_ref = vec![0.0f32; conv_dim * 3];
        for c in 0..conv_dim {
            for t in 0..t_len {
                let x = qkv_ref[t * qkv_stride + c];
                let y = conv_st_ref[c * 3] * conv_w[c * 4]
                    + conv_st_ref[c * 3 + 1] * conv_w[c * 4 + 1]
                    + conv_st_ref[c * 3 + 2] * conv_w[c * 4 + 2]
                    + x * conv_w[c * 4 + 3];
                conv_st_ref[c * 3] = conv_st_ref[c * 3 + 1];
                conv_st_ref[c * 3 + 1] = conv_st_ref[c * 3 + 2];
                conv_st_ref[c * 3 + 2] = x;
                qkv_ref[t * qkv_stride + c] = bf16::from_f32(silu(y)).to_f32();
            }
        }

        let mut ssm_ref = vec![0.0f32; n_heads * v_dim * qk_dim];
        let mut out_ref = vec![0.0f32; t_len * out_dim];
        let q_scale = (qk_dim as f32).sqrt().recip();
        for h in 0..n_heads {
            for t in 0..t_len {
                let row = &qkv_ref[t * qkv_stride..(t + 1) * qkv_stride];
                let d_row = &db[t * db_stride..(t + 1) * db_stride];
                let g = (-a_log[h].exp() * softplus(d_row[h] + dt_bias[h])).exp();
                let s_slice = &mut ssm_ref[h * v_dim * qk_dim..(h + 1) * v_dim * qk_dim];
                for x in s_slice.iter_mut() {
                    *x *= g;
                }
                for j in 0..h_steps {
                    let k_raw = &row[q_tot + (h * h_steps + j) * qk_dim..][..qk_dim];
                    let k_norm = (k_raw.iter().map(|v| v * v).sum::<f32>() + 1e-6)
                        .sqrt()
                        .recip();
                    let k: Vec<f32> = k_raw.iter().map(|v| v * k_norm).collect();
                    let v_raw = &row[q_tot + k_tot + (h * h_steps + j) * v_dim..][..v_dim];
                    let beta = sig(d_row[n_heads + h * h_steps + j]);
                    for vr in 0..v_dim {
                        let dot: f32 = (0..qk_dim)
                            .map(|kc| s_slice[vr * qk_dim + kc] * k[kc])
                            .sum();
                        let delta = beta * (v_raw[vr] - dot);
                        for kc in 0..qk_dim {
                            s_slice[vr * qk_dim + kc] += delta * k[kc];
                        }
                    }
                }
                let q_raw = &row[h * qk_dim..][..qk_dim];
                let q_norm = (q_raw.iter().map(|v| v * v).sum::<f32>() + 1e-6)
                    .sqrt()
                    .recip()
                    * q_scale;
                let q: Vec<f32> = q_raw.iter().map(|v| v * q_norm).collect();
                for vr in 0..v_dim {
                    let y: f32 = (0..qk_dim)
                        .map(|kc| s_slice[vr * qk_dim + kc] * q[kc])
                        .sum();
                    out_ref[t * out_dim + h * v_dim + vr] = bf16::from_f32(y).to_f32();
                }
            }
        }
        // Mamba2 gated RMSNorm (`norm_before_gate = false`, group_size = 64)
        for t in 0..t_len {
            for h in 0..n_heads {
                let mut gated = vec![0.0f32; v_dim];
                for vr in 0..v_dim {
                    let g_val = qkv_ref[t * qkv_stride + conv_dim + h * v_dim + vr];
                    gated[vr] = out_ref[t * out_dim + h * v_dim + vr] * silu(g_val);
                }
                let inv_rms = (gated.iter().map(|v| v * v).sum::<f32>() / v_dim as f32 + 1e-5)
                    .sqrt()
                    .recip();
                for vr in 0..v_dim {
                    out_ref[t * out_dim + h * v_dim + vr] =
                        bf16::from_f32(gated[vr] * inv_rms * o_norm_w[h * v_dim + vr]).to_f32();
                }
            }
        }

        let b_qkv = dev
            .buffer_from_bytes(&to_bf16_bytes(&qkv_init))
            .expect("buf");
        let b_conv_st = dev.alloc_buffer(conv_dim * 3 * 4).expect("buf");
        let b_conv_w = dev.buffer_from_bytes(&to_bf16_bytes(&conv_w)).expect("buf");
        let b_db = dev.buffer_from_bytes(&to_bf16_bytes(&db)).expect("buf");
        let b_alog = dev.buffer_from_f32(&a_log).expect("buf");
        let b_dt = dev.buffer_from_f32(&dt_bias).expect("buf");
        let b_ssm = dev.alloc_buffer(n_heads * v_dim * qk_dim * 4).expect("buf");
        let b_out = dev.alloc_buffer(t_len * out_dim * 2).expect("buf");
        let b_onorm = dev
            .buffer_from_bytes(&to_bf16_bytes(&o_norm_w))
            .expect("buf");

        let b_conv_snap = dev.alloc_buffer(t_len * conv_dim * 3 * 4).expect("buf");
        let b_ssm_snap = dev
            .alloc_buffer(t_len * n_heads * v_dim * qk_dim * 4)
            .expect("buf");

        let mut cmd = dev.begin_cmd().expect("cmd");
        let conv_p = GdpConvParams {
            num_tokens: t_len as u32,
            conv_dim: conv_dim as u32,
            qkv_stride: qkv_stride as u32,
            save_snapshots: 1,
        };
        cmd.dispatch(
            &pipes.gdp_conv1d_silu,
            ((conv_dim as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            &[
                (&b_qkv, 0),
                (&b_conv_st, 0),
                (&b_conv_w, 0),
                (&b_conv_snap, 0),
            ],
            Some(&conv_p),
        );
        let rec_p = GdpRecurrenceParams {
            num_tokens: t_len as u32,
            n_heads: n_heads as u32,
            qk_head_dim: qk_dim as u32,
            v_head_dim: v_dim as u32,
            num_householder: h_steps as u32,
            qkv_stride: qkv_stride as u32,
            decay_beta_stride: db_stride as u32,
            q_scale,
            save_snapshots: 1,
        };
        cmd.dispatch(
            &pipes.gdp_delta_h3,
            (n_heads as u32, 1, 1),
            (128, 1, 1),
            &[
                (&b_qkv, 0),
                (&b_db, 0),
                (&b_alog, 0),
                (&b_dt, 0),
                (&b_ssm, 0),
                (&b_out, 0),
                (&b_ssm_snap, 0),
            ],
            Some(&rec_p),
        );
        let gn_p = GdpGatedNormParams {
            num_tokens: t_len as u32,
            n_heads: n_heads as u32,
            head_v_dim: v_dim as u32,
            gate_stride: qkv_stride as u32,
            gate_offset: conv_dim as u32,
            eps: 1e-5,
        };
        cmd.dispatch(
            &pipes.gdp_mamba2_norm,
            (n_heads as u32, t_len as u32, 1),
            (32, 1, 1),
            &[(&b_out, 0), (&b_qkv, 0), (&b_onorm, 0)],
            Some(&gn_p),
        );
        cmd.commit_and_wait().expect("gpu");

        let max_ssm_err = b_ssm
            .as_f32()
            .iter()
            .zip(&ssm_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_out_err = from_bf16_buf(&b_out)
            .iter()
            .zip(&out_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_ssm_err < 1e-4, "GDP ssm max err {max_ssm_err}");
        assert!(
            max_out_err < 2e-2,
            "GDP gated norm out max err {max_out_err}"
        );
    }

    #[test]
    fn metal_mistral5_moe_router_and_mxfp4_parity() {
        let dev = MetalDevice::system_default().expect("Metal device");
        let pipes = Mistral5Pipelines::compile(&dev).expect("compile");

        let m = 2usize;
        let num_experts = 16usize;
        let topk = 4usize;
        let latent_dim = 128usize; // 4 blocks of 32
        let hidden_dim = 256usize; // 8 blocks of 32
        let routed_scale = 3.16f32;
        let clamp_scale = 16.0f32;

        let logits = det_vec(m * num_experts, 30, 2.0);
        let biases = det_vec(num_experts, 31, 0.3);
        let latent_in: Vec<f32> = det_vec(m * latent_dim, 32, 0.5)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();

        // Deterministic OCP MXFP4 weights & E8M0 scales
        let e2m1 = [
            0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
            -6.0,
        ];
        let mut s_rng = 12345u64;
        let mut next_u8 = || -> u8 {
            s_rng = s_rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (s_rng >> 56) as u8
        };
        let w1_q: Vec<u8> = (0..num_experts * hidden_dim * (latent_dim / 2))
            .map(|_| next_u8())
            .collect();
        let w1_s: Vec<u8> = (0..num_experts * hidden_dim * (latent_dim / 32))
            .map(|_| 124 + (next_u8() % 5))
            .collect();
        let w2_q: Vec<u8> = (0..num_experts * latent_dim * (hidden_dim / 2))
            .map(|_| next_u8())
            .collect();
        let w2_s: Vec<u8> = (0..num_experts * latent_dim * (hidden_dim / 32))
            .map(|_| 122 + (next_u8() % 5))
            .collect();

        // CPU reference
        let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
        let mut ids_ref = vec![0u32; m * topk];
        let mut wts_ref = vec![0.0f32; m * topk];
        let mut out_ref = vec![0.0f32; m * latent_dim];

        for row in 0..m {
            let mut scored: Vec<(usize, f32, f32)> = (0..num_experts)
                .map(|e| {
                    let sc = sig(logits[row * num_experts + e]);
                    (e, sc + biases[e], sc)
                })
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let wsum: f32 = scored[..topk].iter().map(|x| x.2).sum();
            for k in 0..topk {
                let (e, _, sc) = scored[k];
                let wt = sc / wsum * routed_scale;
                ids_ref[row * topk + k] = e as u32;
                wts_ref[row * topk + k] = wt;

                // W1 + clamped ReLU2
                let mut h = vec![0.0f32; hidden_dim];
                for n in 0..hidden_dim {
                    let mut acc = 0.0f32;
                    for blk in 0..(latent_dim / 32) {
                        let sc_b = f32::from_bits(
                            u32::from(w1_s[(e * hidden_dim + n) * (latent_dim / 32) + blk]) << 23,
                        );
                        let q_base = (e * hidden_dim + n) * (latent_dim / 2) + blk * 16;
                        let mut sub = 0.0f32;
                        for b in 0..16 {
                            let byte = w1_q[q_base + b];
                            sub += e2m1[usize::from(byte & 0xF)]
                                * latent_in[row * latent_dim + blk * 32 + b * 2];
                            sub += e2m1[usize::from(byte >> 4)]
                                * latent_in[row * latent_dim + blk * 32 + b * 2 + 1];
                        }
                        acc += sub * sc_b;
                    }
                    let c = bf16::from_f32(clamp_scale * (acc / clamp_scale).tanh()).to_f32();
                    let r = c.max(0.0);
                    h[n] = bf16::from_f32(r * r).to_f32();
                }

                // W2 + weighted combine
                for d in 0..latent_dim {
                    let mut acc = 0.0f32;
                    for blk in 0..(hidden_dim / 32) {
                        let sc_b = f32::from_bits(
                            u32::from(w2_s[(e * latent_dim + d) * (hidden_dim / 32) + blk]) << 23,
                        );
                        let q_base = (e * latent_dim + d) * (hidden_dim / 2) + blk * 16;
                        let mut sub = 0.0f32;
                        for b in 0..16 {
                            let byte = w2_q[q_base + b];
                            sub += e2m1[usize::from(byte & 0xF)] * h[blk * 32 + b * 2];
                            sub += e2m1[usize::from(byte >> 4)] * h[blk * 32 + b * 2 + 1];
                        }
                        acc += sub * sc_b;
                    }
                    out_ref[row * latent_dim + d] += wt * acc;
                }
            }
        }

        let b_logits = dev.buffer_from_f32(&logits).expect("buf");
        let b_biases = dev.buffer_from_f32(&biases).expect("buf");
        let b_ids = dev.alloc_buffer(m * topk * 4).expect("buf");
        let b_wts = dev.alloc_buffer(m * topk * 4).expect("buf");
        let b_lin = dev
            .buffer_from_bytes(&to_bf16_bytes(&latent_in))
            .expect("buf");
        let b_w1q = dev.buffer_from_bytes(&w1_q).expect("buf");
        let b_w1s = dev.buffer_from_bytes(&w1_s).expect("buf");
        let b_w2q = dev.buffer_from_bytes(&w2_q).expect("buf");
        let b_w2s = dev.buffer_from_bytes(&w2_s).expect("buf");
        let b_eh = dev.alloc_buffer(m * topk * hidden_dim * 2).expect("buf");
        let b_lout = dev.alloc_buffer(m * latent_dim * 2).expect("buf");

        let mut cmd = dev.begin_cmd().expect("cmd");
        let rt_p = RouterTopkParams {
            num_tokens: m as u32,
            num_experts: num_experts as u32,
            topk: topk as u32,
            bias_on_logits: 0,
            routed_scale,
        };
        cmd.dispatch(
            &pipes.moe_sigmoid_bias_topk,
            (m as u32, 1, 1),
            (128, 1, 1),
            &[(&b_logits, 0), (&b_biases, 0), (&b_ids, 0), (&b_wts, 0)],
            Some(&rt_p),
        );
        let w1_p = MoeMxfp4W1Params {
            num_tokens: m as u32,
            topk: topk as u32,
            latent_dim: latent_dim as u32,
            hidden_dim: hidden_dim as u32,
            clamp_scale,
            inv_clamp_scale: 1.0 / clamp_scale,
        };
        cmd.dispatch(
            &pipes.moe_mxfp4_w1_act,
            ((hidden_dim as u32).div_ceil(4), topk as u32, m as u32),
            (128, 1, 1),
            &[
                (&b_lin, 0),
                (&b_ids, 0),
                (&b_w1q, 0),
                (&b_w1s, 0),
                (&b_eh, 0),
            ],
            Some(&w1_p),
        );
        let w2_p = MoeMxfp4W2Params {
            num_tokens: m as u32,
            topk: topk as u32,
            latent_dim: latent_dim as u32,
            hidden_dim: hidden_dim as u32,
        };
        cmd.dispatch(
            &pipes.moe_mxfp4_w2_combine,
            ((latent_dim as u32).div_ceil(4), m as u32, 1),
            (128, 1, 1),
            &[
                (&b_eh, 0),
                (&b_ids, 0),
                (&b_wts, 0),
                (&b_w2q, 0),
                (&b_w2s, 0),
                (&b_lout, 0),
            ],
            Some(&w2_p),
        );
        cmd.commit_and_wait().expect("gpu");

        assert_eq!(
            b_ids.as_u32(),
            ids_ref.as_slice(),
            "router topk_ids mismatch"
        );
        let max_w_err = b_wts
            .as_f32()
            .iter()
            .zip(&wts_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_w_err < 1e-5, "router weights max err {max_w_err}");

        let got_out = from_bf16_buf(&b_lout);
        let max_rel = got_out
            .iter()
            .zip(&out_ref)
            .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
            .fold(0.0f32, f32::max);
        assert!(max_rel < 2e-2, "MXFP4 MoE max rel err {max_rel}");
    }

    #[test]
    fn metal_mistral5_dsa_mqa_and_sparse_indexer_parity() {
        let dev = MetalDevice::system_default().expect("Metal device");
        let pipes = Mistral5Pipelines::compile(&dev).expect("compile");

        // Test sparse mode with seq_len = 20, topk = 8 so both indexer scores + topk + MQA run!
        let seq_len = 20usize;
        let topk = 8usize;
        let n_heads = 4usize;
        let head_dim = 256usize;
        let qkv_stride = n_heads * head_dim + 2 * head_dim;
        let idx_dim = 128usize;
        let idx_heads = 4usize;
        let kw_stride = idx_dim + idx_heads;
        let scale = (head_dim as f32).sqrt().recip();
        let w_scale = ((idx_dim * idx_heads) as f32).sqrt().recip();

        let k_cache: Vec<f32> = det_vec(seq_len * head_dim, 40, 0.4)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let v_cache: Vec<f32> = det_vec(seq_len * head_dim, 41, 0.4)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let idx_k: Vec<f32> = det_vec(seq_len * idx_dim, 42, 0.5)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let qkv: Vec<f32> = det_vec(qkv_stride, 43, 0.4)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let q_idx: Vec<f32> = det_vec(idx_heads * idx_dim, 44, 0.5)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let kw: Vec<f32> = det_vec(kw_stride, 45, 0.5)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();

        // CPU reference for query at start_pos = seq_len - 1
        let q_pos = seq_len - 1;
        let mut sc_ref = vec![0.0f32; seq_len];
        for t in 0..seq_len {
            if t == q_pos {
                sc_ref[t] = f32::INFINITY;
            } else {
                let mut sum = 0.0f32;
                for h in 0..idx_heads {
                    let dot: f32 = (0..idx_dim)
                        .map(|d| q_idx[h * idx_dim + d] * idx_k[t * idx_dim + d])
                        .sum();
                    sum += kw[idx_dim + h] * w_scale * dot.max(0.0);
                }
                sc_ref[t] = sum;
            }
        }
        let mut order: Vec<(usize, f32)> = sc_ref.iter().copied().enumerate().collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1));
        let topk_ref: Vec<usize> = order[..topk].iter().map(|x| x.0).collect();

        let mut attn_ref = vec![0.0f32; n_heads * head_dim];
        for h in 0..n_heads {
            let mut logits = Vec::with_capacity(topk);
            for &kp in &topk_ref {
                let dot: f32 = (0..head_dim)
                    .map(|d| qkv[h * head_dim + d] * k_cache[kp * head_dim + d])
                    .sum();
                logits.push(dot * scale);
            }
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
            let lsum: f32 = exps.iter().sum();
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for (i, &kp) in topk_ref.iter().enumerate() {
                    acc += (exps[i] / lsum) * v_cache[kp * head_dim + d];
                }
                attn_ref[h * head_dim + d] = acc;
            }
        }

        let b_qkv = dev.buffer_from_bytes(&to_bf16_bytes(&qkv)).expect("buf");
        let b_k = dev
            .buffer_from_bytes(&to_bf16_bytes(&k_cache))
            .expect("buf");
        let b_v = dev
            .buffer_from_bytes(&to_bf16_bytes(&v_cache))
            .expect("buf");
        let b_ik = dev.buffer_from_bytes(&to_bf16_bytes(&idx_k)).expect("buf");
        let b_qi = dev.buffer_from_bytes(&to_bf16_bytes(&q_idx)).expect("buf");
        let b_kw = dev.buffer_from_bytes(&to_bf16_bytes(&kw)).expect("buf");
        let b_scores = dev.alloc_buffer(seq_len * 4).expect("buf");
        let b_topk = dev.alloc_buffer(topk * 4).expect("buf");
        let b_out = dev.alloc_buffer(n_heads * head_dim * 2).expect("buf");

        let mut cmd = dev.begin_cmd().expect("cmd");
        let sc_p = DsaIndexerScoreParams {
            num_tokens: 1,
            start_pos: q_pos as u32,
            idx_heads: idx_heads as u32,
            idx_dim: idx_dim as u32,
            kw_stride: kw_stride as u32,
            score_stride: seq_len as u32,
            weights_scale: w_scale,
        };
        cmd.dispatch(
            &pipes.dsa_indexer_scores,
            ((seq_len as u32).div_ceil(4), 1, 1),
            (128, 1, 1),
            &[(&b_qi, 0), (&b_kw, 0), (&b_ik, 0), (&b_scores, 0)],
            Some(&sc_p),
        );
        let tk_p = DsaTopkParams {
            num_tokens: 1,
            start_pos: q_pos as u32,
            topk: topk as u32,
            score_stride: seq_len as u32,
        };
        cmd.dispatch(
            &pipes.dsa_indexer_topk,
            (1, 1, 1),
            (256, 1, 1),
            &[(&b_scores, 0), (&b_topk, 0)],
            Some(&tk_p),
        );
        let attn_p = DsaAttnParams {
            num_tokens: 1,
            start_pos: q_pos as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            qkv_stride: qkv_stride as u32,
            topk: topk as u32,
            scale,
        };
        cmd.dispatch(
            &pipes.dsa_mqa_attention,
            (n_heads as u32, 1, 1),
            (128, 1, 1),
            &[(&b_qkv, 0), (&b_k, 0), (&b_v, 0), (&b_topk, 0), (&b_out, 0)],
            Some(&attn_p),
        );
        cmd.commit_and_wait().expect("gpu");

        let mut got_set: Vec<usize> = b_topk.as_u32().iter().map(|&x| x as usize).collect();
        let mut ref_set = topk_ref.clone();
        got_set.sort_unstable();
        ref_set.sort_unstable();
        assert_eq!(got_set, ref_set, "DSA indexer topk set mismatch");

        let got_out = from_bf16_buf(&b_out);
        let max_err = got_out
            .iter()
            .zip(&attn_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-2, "DSA sparse MQA max err {max_err}");
    }

    #[test]
    fn metal_mistral5_mxfp8_gemv_and_gemm_parity() {
        let dev = MetalDevice::system_default().expect("Metal device");
        let pipes = Mistral5Pipelines::compile(&dev).expect("compile");

        for (m, n, k) in [(1usize, 128usize, 512usize), (4, 128, 512), (17, 73, 384)] {
            let x: Vec<f32> = det_vec(m * k, 50, 0.5)
                .into_iter()
                .map(|v| bf16::from_f32(v).to_f32())
                .collect();
            let w: Vec<f32> = det_vec(n * k, 51, 0.5)
                .into_iter()
                .map(|v| bf16::from_f32(v).to_f32())
                .collect();
            let w_bytes = to_bf16_bytes(&w);
            let wm = quantize_bf16_slices_to_mxfp8(&dev, &[(&w_bytes, k)]).expect("mxfp8");

            let mut y_ref = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut s = 0.0f64;
                    for kk in 0..k {
                        s += f64::from(x[r * k + kk]) * f64::from(w[c * k + kk]);
                    }
                    y_ref[r * n + c] = s as f32;
                }
            }

            let bx = dev.buffer_from_bytes(&to_bf16_bytes(&x)).expect("buf");
            let by = dev.alloc_buffer(m * n * 2).expect("buf");

            let mut cmd = dev.begin_cmd().expect("cmd");
            dispatch_linear_wm(
                &mut cmd, &pipes, &bx, &wm, &by, m as u32, n as u32, k as u32, k as u32, n as u32,
                0, 0,
            );
            cmd.commit_and_wait().expect("gpu");

            let got = from_bf16_buf(&by);
            let num: f64 = got
                .iter()
                .zip(&y_ref)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let da: f64 = got
                .iter()
                .map(|&a| f64::from(a) * f64::from(a))
                .sum::<f64>()
                .sqrt();
            let db: f64 = y_ref
                .iter()
                .map(|&b| f64::from(b) * f64::from(b))
                .sum::<f64>()
                .sqrt();
            let cos = num / (da * db);
            assert!(cos > 0.998, "MXFP8 m={m} n={n} k={k} cosine={cos}");
        }
    }

    #[test]
    fn metal_mistral5_mtp_helpers_and_rollback_parity() {
        let dev = MetalDevice::system_default().expect("Metal device");
        let pipes = Mistral5Pipelines::compile(&dev).expect("compile");

        let m = 3usize;
        let dim = 256usize;
        let vocab = 16usize;
        let eps = 1e-5f32;
        let embed: Vec<f32> = det_vec(vocab * dim, 60, 0.8)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let h_in: Vec<f32> = det_vec(m * dim, 61, 0.8)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let ne_w: Vec<f32> = det_vec(dim, 62, 1.1)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let nh_w: Vec<f32> = det_vec(dim, 63, 1.1)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let toks = [3u32, 11, 5];

        let mut cat_ref = vec![0.0f32; m * 2 * dim];
        for r in 0..m {
            let e_row = &embed[toks[r] as usize * dim..(toks[r] as usize + 1) * dim];
            let h_row = &h_in[r * dim..(r + 1) * dim];
            let inv_e = (e_row.iter().map(|v| v * v).sum::<f32>() / dim as f32 + eps)
                .sqrt()
                .recip();
            let inv_h = (h_row.iter().map(|v| v * v).sum::<f32>() / dim as f32 + eps)
                .sqrt()
                .recip();
            for c in 0..dim {
                cat_ref[r * 2 * dim + c] = bf16::from_f32(e_row[c] * inv_e * ne_w[c]).to_f32();
                cat_ref[r * 2 * dim + dim + c] =
                    bf16::from_f32(h_row[c] * inv_h * nh_w[c]).to_f32();
            }
        }

        let b_emb = dev.buffer_from_bytes(&to_bf16_bytes(&embed)).expect("buf");
        let b_toks = dev
            .buffer_from_bytes(
                &toks
                    .iter()
                    .flat_map(|t| t.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("buf");
        let b_hin = dev.buffer_from_bytes(&to_bf16_bytes(&h_in)).expect("buf");
        let b_new = dev.buffer_from_bytes(&to_bf16_bytes(&ne_w)).expect("buf");
        let b_nhw = dev.buffer_from_bytes(&to_bf16_bytes(&nh_w)).expect("buf");
        let b_cat = dev.alloc_buffer(m * 2 * dim * 2).expect("buf");

        let res_init: Vec<f32> = det_vec(m * dim, 64, 0.5)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let d1: Vec<f32> = det_vec(m * dim, 65, 0.4)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let d2: Vec<f32> = det_vec(m * dim, 66, 0.4)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let mut res_ref = vec![0.0f32; m * dim];
        let mut out_ref = vec![0.0f32; m * dim];
        for r in 0..m {
            for c in 0..dim {
                res_ref[r * dim + c] =
                    bf16::from_f32(res_init[r * dim + c] + d1[r * dim + c] + d2[r * dim + c])
                        .to_f32();
            }
            let inv = (res_ref[r * dim..(r + 1) * dim]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                / dim as f32
                + eps)
                .sqrt()
                .recip();
            for c in 0..dim {
                out_ref[r * dim + c] =
                    bf16::from_f32(res_ref[r * dim + c] * inv * ne_w[c]).to_f32();
            }
        }
        let b_res = dev
            .buffer_from_bytes(&to_bf16_bytes(&res_init))
            .expect("buf");
        let b_d1 = dev.buffer_from_bytes(&to_bf16_bytes(&d1)).expect("buf");
        let b_d2 = dev.buffer_from_bytes(&to_bf16_bytes(&d2)).expect("buf");
        let b_out = dev.alloc_buffer(m * dim * 2).expect("buf");

        let src_snap: Vec<f32> = det_vec(4 * 512, 67, 1.0);
        let b_snap = dev.buffer_from_f32(&src_snap).expect("buf");
        let b_dst = dev.alloc_buffer(512 * 4).expect("buf");

        let mut cmd = dev.begin_cmd().expect("cmd");
        let cat_p = MtpEmbedConcatParams {
            num_tokens: m as u32,
            dim: dim as u32,
            apply_norms: 1,
            eps,
        };
        cmd.dispatch(
            &pipes.mtp_embed_concat_norm,
            (m as u32, 1, 1),
            (256, 1, 1),
            &[
                (&b_emb, 0),
                (&b_toks, 0),
                (&b_hin, 0),
                (&b_new, 0),
                (&b_nhw, 0),
                (&b_cat, 0),
            ],
            Some(&cat_p),
        );
        let add_p = AddRmsNormParams {
            num_tokens: m as u32,
            dim: dim as u32,
            has_delta2: 1,
            eps,
        };
        cmd.dispatch(
            &pipes.add_rmsnorm_bf16,
            (m as u32, 1, 1),
            (256, 1, 1),
            &[
                (&b_res, 0),
                (&b_d1, 0),
                (&b_d2, 0),
                (&b_new, 0),
                (&b_out, 0),
            ],
            Some(&add_p),
        );
        let copy_p = CopyF32Params {
            num_elements: 512,
            src_offset: 2 * 512,
        };
        cmd.dispatch(
            &pipes.copy_f32,
            (512u32.div_ceil(256), 1, 1),
            (256, 1, 1),
            &[(&b_snap, 0), (&b_dst, 0)],
            Some(&copy_p),
        );
        cmd.commit_and_wait().expect("gpu");

        let max_cat = from_bf16_buf(&b_cat)
            .iter()
            .zip(&cat_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_out = from_bf16_buf(&b_out)
            .iter()
            .zip(&out_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_cat < 2e-2, "mtp_embed_concat_norm max err {max_cat}");
        assert!(max_out < 2e-2, "add_rmsnorm_bf16 max err {max_out}");
        assert_eq!(b_dst.as_f32(), &src_snap[2 * 512..3 * 512]);
    }

    #[test]
    fn metal_mistral5_int8_nvfp4_kv_and_absvq_parity() {
        use crate::absvq::{
            AbsVqCodebook, dequant_row_absvq256, dequant_row_absvq4096, encode_row_absvq256,
            encode_row_absvq4096,
        };

        let dev = MetalDevice::system_default().expect("metal device");
        let pipes = Mistral5Pipelines::compile(&dev).expect("compile mistral5 metal");

        // 1. Per-row INT8 GEMV (m=1, m=4), GEMV->F32, and tiled GEMM (m=12) parity.
        let (n, k) = (64usize, 256usize);
        let w_f32 = det_vec(n * k, 101, 0.8);
        let w_bytes = to_bf16_bytes(&w_f32);
        let (wq_bytes, ws_vec) = quantize_bf16_slices_to_int8_host(&[(&w_bytes, n)], k);
        let b_wq = dev.buffer_from_bytes(&wq_bytes).expect("wq");
        let b_ws = dev.buffer_from_f32(&ws_vec).expect("ws");
        let wm = WeightMatrix::Int8 { q: b_wq, s: b_ws };

        // Reconstruct exact dequantized INT8 weights for reference
        let mut w_dq = vec![0.0f32; n * k];
        for r in 0..n {
            for c in 0..k {
                let qi = i8::from_ne_bytes([wq_bytes[r * k + c]]);
                w_dq[r * k + c] = f32::from(qi) * ws_vec[r];
            }
        }

        for m in [1usize, 4, 12] {
            let x_f32 = det_vec(m * k, 200 + m as u32, 0.5);
            let b_x = dev.buffer_from_bytes(&to_bf16_bytes(&x_f32)).expect("x");
            let b_y = dev.alloc_buffer(m * n * 2).expect("y");
            let b_yf = dev.alloc_buffer(m * n * 4).expect("yf");
            let mut cmd = dev.begin_cmd().expect("cmd");
            dispatch_linear_wm(
                &mut cmd, &pipes, &b_x, &wm, &b_y, m as u32, n as u32, k as u32, k as u32,
                n as u32, 0, 0,
            );
            dispatch_linear_wm_f32_at(
                &mut cmd, &pipes, &b_x, 0, &wm, &b_yf, 0, m as u32, n as u32, k as u32, k as u32,
                n as u32, 0, 0,
            );
            cmd.commit_and_wait().expect("gpu");
            let got_bf16 = from_bf16_buf(&b_y);
            let got_f32 = b_yf.as_f32();
            let mut max_e_bf16 = 0.0f32;
            let mut max_e_f32 = 0.0f32;
            for r in 0..m {
                for j in 0..n {
                    let mut ref_v = 0.0f64;
                    for c in 0..k {
                        ref_v += f64::from(bf16::from_f32(x_f32[r * k + c]).to_f32())
                            * f64::from(w_dq[j * k + c]);
                    }
                    let rv = ref_v as f32;
                    max_e_bf16 = max_e_bf16.max((got_bf16[r * n + j] - rv).abs());
                    max_e_f32 = max_e_f32.max((got_f32[r * n + j] - rv).abs());
                }
            }
            assert!(
                max_e_bf16 < 0.08 && max_e_f32 < 1e-3,
                "INT8 linear m={m} mismatch: bf16={max_e_bf16}, f32={max_e_f32}"
            );
        }

        // 2. NVFP4 DSA KV append + MQA attention parity vs BF16 DSA attention.
        let (m_kv, n_heads, head_dim, topk_dsa) = (6usize, 4usize, 256usize, 16usize);
        let qkv_stride = (n_heads + 2) * head_dim;
        let qkv_f32 = det_vec(m_kv * qkv_stride, 303, 0.5);
        let b_qkv = dev
            .buffer_from_bytes(&to_bf16_bytes(&qkv_f32))
            .expect("qkv");
        let kv_bf16 = DsaKvCache::alloc(&dev, 16, head_dim, Mistral5KvPrecision::Bf16).expect("kv");
        let kv_nvfp4 =
            DsaKvCache::alloc(&dev, 16, head_dim, Mistral5KvPrecision::Nvfp4).expect("kv4");
        let b_topk = dev.alloc_buffer(m_kv * topk_dsa * 4).expect("topk");
        let b_out_bf16 = dev.alloc_buffer(m_kv * n_heads * head_dim * 2).expect("o1");
        let b_out_nvfp4 = dev.alloc_buffer(m_kv * n_heads * head_dim * 2).expect("o2");
        let append_p = DsaCacheAppendParams {
            num_tokens: m_kv as u32,
            start_pos: 0,
            head_dim: head_dim as u32,
            qkv_stride: qkv_stride as u32,
            k_offset: (n_heads * head_dim) as u32,
            v_offset: ((n_heads + 1) * head_dim) as u32,
        };
        let attn_p = DsaAttnParams {
            num_tokens: m_kv as u32,
            start_pos: 0,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            qkv_stride: qkv_stride as u32,
            topk: topk_dsa as u32,
            scale: (head_dim as f32).sqrt().recip(),
        };
        let mut cmd = dev.begin_cmd().expect("cmd");
        if let DsaKvCache::Bf16 { k_cache, v_cache } = &kv_bf16 {
            cmd.dispatch(
                &pipes.dsa_kv_append,
                (1, m_kv as u32, 1),
                (256, 1, 1),
                &[(&b_qkv, 0), (k_cache, 0), (v_cache, 0)],
                Some(&append_p),
            );
            cmd.dispatch(
                &pipes.dsa_mqa_attention,
                (n_heads as u32, m_kv as u32, 1),
                (128, 1, 1),
                &[
                    (&b_qkv, 0),
                    (k_cache, 0),
                    (v_cache, 0),
                    (&b_topk, 0),
                    (&b_out_bf16, 0),
                ],
                Some(&attn_p),
            );
        }
        if let DsaKvCache::Nvfp4 { k_q, k_s, v_q, v_s } = &kv_nvfp4 {
            cmd.dispatch(
                &pipes.dsa_kv_append_nvfp4,
                (m_kv as u32, 2, 1),
                (32, 1, 1),
                &[(&b_qkv, 0), (k_q, 0), (k_s, 0), (v_q, 0), (v_s, 0)],
                Some(&append_p),
            );
            cmd.dispatch(
                &pipes.dsa_mqa_attention_nvfp4,
                (n_heads as u32, m_kv as u32, 1),
                (128, 1, 1),
                &[
                    (&b_qkv, 0),
                    (k_q, 0),
                    (k_s, 0),
                    (v_q, 0),
                    (v_s, 0),
                    (&b_topk, 0),
                    (&b_out_nvfp4, 0),
                ],
                Some(&attn_p),
            );
        }
        cmd.commit_and_wait().expect("kv gpu");
        let o1 = from_bf16_buf(&b_out_bf16);
        let o2 = from_bf16_buf(&b_out_nvfp4);
        let dot_o: f64 = o1
            .iter()
            .zip(&o2)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let n1: f64 = o1
            .iter()
            .map(|&a| f64::from(a) * f64::from(a))
            .sum::<f64>()
            .sqrt();
        let n2: f64 = o2
            .iter()
            .map(|&a| f64::from(a) * f64::from(a))
            .sum::<f64>()
            .sqrt();
        let cos_kv = dot_o / (n1 * n2);
        assert!(
            cos_kv > 0.99,
            "NVFP4 DSA KV attention cosine {cos_kv:.5} too low"
        );

        // 3. AbsVQ-8D-256 and AbsVQ-8D-4096 MoE W1 + W2 exact parity against CPU dequant reference.
        let (m_moe, n_exp, topk, lat, hid, gshift) =
            (2usize, 4usize, 2usize, 256usize, 256usize, 7u32);
        let clamp_scale = 16.0f32;
        let x_lat = det_vec(m_moe * lat, 401, 0.4);
        let w1_f32 = det_vec(n_exp * hid * lat, 402, 0.3);
        let w2_f32 = det_vec(n_exp * lat * hid, 403, 0.3);
        let topk_ids: Vec<u32> = vec![0, 2, 1, 3];
        let topk_w: Vec<f32> = vec![0.6, 0.4, 0.7, 0.3];

        let b_lat = dev.buffer_from_bytes(&to_bf16_bytes(&x_lat)).expect("lat");
        let b_ids = dev
            .buffer_from_bytes(
                &topk_ids
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("ids");
        let b_tw = dev.buffer_from_f32(&topk_w).expect("tw");
        let b_hid = dev.alloc_buffer(m_moe * topk * hid * 2).expect("hid");
        let b_out = dev.alloc_buffer(m_moe * lat * 2).expect("out");

        for is_4096 in [false, true] {
            let (cb_bytes, q1_b, s1_b, q2_b, s2_b, w1_dq, w2_dq) = if is_4096 {
                let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_4096_CB);
                let r1b = (lat / 256) * 80;
                let mut p1 = vec![0u8; n_exp * hid * r1b];
                let mut s1 = vec![f16::ZERO; n_exp * hid * (lat >> gshift)];
                let mut dq1 = vec![0.0f32; n_exp * hid * lat];
                for r in 0..(n_exp * hid) {
                    encode_row_absvq4096(
                        &w1_f32[r * lat..(r + 1) * lat],
                        &cb,
                        gshift,
                        &mut p1[r * r1b..(r + 1) * r1b],
                        &mut s1[r * (lat >> gshift)..(r + 1) * (lat >> gshift)],
                    );
                    let row = dequant_row_absvq4096(
                        &p1[r * r1b..(r + 1) * r1b],
                        &s1[r * (lat >> gshift)..(r + 1) * (lat >> gshift)],
                        ABSVQ_4096_CB,
                        gshift,
                    );
                    dq1[r * lat..(r + 1) * lat].copy_from_slice(&row);
                }
                let r2b = (hid / 256) * 80;
                let mut p2 = vec![0u8; n_exp * lat * r2b];
                let mut s2 = vec![f16::ZERO; n_exp * lat * (hid >> gshift)];
                let mut dq2 = vec![0.0f32; n_exp * lat * hid];
                for r in 0..(n_exp * lat) {
                    encode_row_absvq4096(
                        &w2_f32[r * hid..(r + 1) * hid],
                        &cb,
                        gshift,
                        &mut p2[r * r2b..(r + 1) * r2b],
                        &mut s2[r * (hid >> gshift)..(r + 1) * (hid >> gshift)],
                    );
                    let row = dequant_row_absvq4096(
                        &p2[r * r2b..(r + 1) * r2b],
                        &s2[r * (hid >> gshift)..(r + 1) * (hid >> gshift)],
                        ABSVQ_4096_CB,
                        gshift,
                    );
                    dq2[r * hid..(r + 1) * hid].copy_from_slice(&row);
                }
                (
                    ABSVQ_4096_CB.as_slice(),
                    p1,
                    s1.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
                    p2,
                    s2.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
                    dq1,
                    dq2,
                )
            } else {
                let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_256_CB);
                let mut c1 = vec![0u16; n_exp * hid * (lat / 8)];
                let mut s1 = vec![f16::ZERO; n_exp * hid * (lat >> gshift)];
                let mut dq1 = vec![0.0f32; n_exp * hid * lat];
                for r in 0..(n_exp * hid) {
                    encode_row_absvq256(
                        &w1_f32[r * lat..(r + 1) * lat],
                        &cb,
                        gshift,
                        &mut c1[r * (lat / 8)..(r + 1) * (lat / 8)],
                        &mut s1[r * (lat >> gshift)..(r + 1) * (lat >> gshift)],
                    );
                    let row = dequant_row_absvq256(
                        &c1[r * (lat / 8)..(r + 1) * (lat / 8)],
                        &s1[r * (lat >> gshift)..(r + 1) * (lat >> gshift)],
                        ABSVQ_256_CB,
                        gshift,
                    );
                    dq1[r * lat..(r + 1) * lat].copy_from_slice(&row);
                }
                let mut c2 = vec![0u16; n_exp * lat * (hid / 8)];
                let mut s2 = vec![f16::ZERO; n_exp * lat * (hid >> gshift)];
                let mut dq2 = vec![0.0f32; n_exp * lat * hid];
                for r in 0..(n_exp * lat) {
                    encode_row_absvq256(
                        &w2_f32[r * hid..(r + 1) * hid],
                        &cb,
                        gshift,
                        &mut c2[r * (hid / 8)..(r + 1) * (hid / 8)],
                        &mut s2[r * (hid >> gshift)..(r + 1) * (hid >> gshift)],
                    );
                    let row = dequant_row_absvq256(
                        &c2[r * (hid / 8)..(r + 1) * (hid / 8)],
                        &s2[r * (hid >> gshift)..(r + 1) * (hid >> gshift)],
                        ABSVQ_256_CB,
                        gshift,
                    );
                    dq2[r * hid..(r + 1) * hid].copy_from_slice(&row);
                }
                (
                    ABSVQ_256_CB.as_slice(),
                    c1.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
                    s1.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
                    c2.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
                    s2.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
                    dq1,
                    dq2,
                )
            };

            let b_cb = dev.buffer_from_bytes(cb_bytes).expect("cb");
            let b_w1q = dev.buffer_from_bytes(&q1_b).expect("w1q");
            let b_w1s = dev.buffer_from_bytes(&s1_b).expect("w1s");
            let b_w2q = dev.buffer_from_bytes(&q2_b).expect("w2q");
            let b_w2s = dev.buffer_from_bytes(&s2_b).expect("w2s");
            let w1_p = MoeAbsVqW1Params {
                num_tokens: m_moe as u32,
                topk: topk as u32,
                latent_dim: lat as u32,
                hidden_dim: hid as u32,
                group_shift: gshift,
                clamp_scale,
                inv_clamp_scale: clamp_scale.recip(),
            };
            let w2_p = MoeAbsVqW2Params {
                num_tokens: m_moe as u32,
                topk: topk as u32,
                latent_dim: lat as u32,
                hidden_dim: hid as u32,
                group_shift: gshift,
            };
            let b_rot = dev
                .alloc_buffer(m_moe * (topk * hid).max(lat) * 4)
                .expect("rot256");
            let mut cmd = dev.begin_cmd().expect("cmd");
            if is_4096 {
                cmd.dispatch(
                    &pipes.moe_absvq4096_w1_act,
                    ((hid as u32).div_ceil(4), topk as u32, m_moe as u32),
                    (128, 1, 1),
                    &[
                        (&b_lat, 0),
                        (&b_ids, 0),
                        (&b_w1q, 0),
                        (&b_w1s, 0),
                        (&b_cb, 0),
                        (&b_hid, 0),
                    ],
                    Some(&w1_p),
                );
                cmd.dispatch(
                    &pipes.moe_absvq4096_w2_combine,
                    ((lat as u32).div_ceil(4), m_moe as u32, 1),
                    (128, 1, 1),
                    &[
                        (&b_hid, 0),
                        (&b_ids, 0),
                        (&b_tw, 0),
                        (&b_w2q, 0),
                        (&b_w2s, 0),
                        (&b_cb, 0),
                        (&b_out, 0),
                    ],
                    Some(&w2_p),
                );
            } else {
                let rot1_p = Fwht256Params {
                    rows: m_moe as u32,
                    k: lat as u32,
                };
                let rot2_p = Fwht256Params {
                    rows: (m_moe * topk) as u32,
                    k: hid as u32,
                };
                cmd.dispatch(
                    &pipes.fwht256_bf16_to_f32,
                    ((lat / 256) as u32, m_moe as u32, 1),
                    (32, 1, 1),
                    &[(&b_lat, 0), (&b_rot, 0)],
                    Some(&rot1_p),
                );
                cmd.dispatch(
                    &pipes.moe_absvq256_w1_act_rot,
                    ((hid as u32).div_ceil(4), topk as u32, m_moe as u32),
                    (128, 1, 1),
                    &[
                        (&b_rot, 0),
                        (&b_ids, 0),
                        (&b_w1q, 0),
                        (&b_w1s, 0),
                        (&b_cb, 0),
                        (&b_hid, 0),
                    ],
                    Some(&w1_p),
                );
                cmd.dispatch(
                    &pipes.fwht256_bf16_to_f32,
                    ((hid / 256) as u32, (m_moe * topk) as u32, 1),
                    (32, 1, 1),
                    &[(&b_hid, 0), (&b_rot, 0)],
                    Some(&rot2_p),
                );
                cmd.dispatch(
                    &pipes.moe_absvq256_w2_combine_rot,
                    (lat as u32, m_moe as u32, 1),
                    (160, 1, 1),
                    &[
                        (&b_rot, 0),
                        (&b_ids, 0),
                        (&b_tw, 0),
                        (&b_w2q, 0),
                        (&b_w2s, 0),
                        (&b_cb, 0),
                        (&b_out, 0),
                    ],
                    Some(&w2_p),
                );
            }
            cmd.commit_and_wait().expect("absvq gpu");

            let got_out = from_bf16_buf(&b_out);
            let mut max_err = 0.0f32;
            for r in 0..m_moe {
                let mut h_ref = vec![0.0f32; topk * hid];
                for s in 0..topk {
                    let e = topk_ids[r * topk + s] as usize;
                    for j in 0..hid {
                        let mut acc = 0.0f64;
                        for c in 0..lat {
                            let xv = bf16::from_f32(x_lat[r * lat + c]).to_f32();
                            acc += f64::from(xv) * f64::from(w1_dq[(e * hid + j) * lat + c]);
                        }
                        let sc = ((acc as f32) / clamp_scale).clamp(-10.0, 10.0);
                        let cl = bf16::from_f32(clamp_scale * sc.tanh()).to_f32().max(0.0);
                        h_ref[s * hid + j] = bf16::from_f32(cl * cl).to_f32();
                    }
                }
                for d in 0..lat {
                    let mut tot = 0.0f64;
                    for s in 0..topk {
                        let e = topk_ids[r * topk + s] as usize;
                        let mut acc = 0.0f64;
                        for j in 0..hid {
                            acc += f64::from(h_ref[s * hid + j])
                                * f64::from(w2_dq[(e * lat + d) * hid + j]);
                        }
                        tot += f64::from(topk_w[r * topk + s]) * acc;
                    }
                    let rv = bf16::from_f32(tot as f32).to_f32();
                    max_err = max_err.max((got_out[r * lat + d] - rv).abs());
                }
            }
            assert!(
                max_err < 0.08,
                "AbsVQ-8D (4096={is_4096}) Metal parity max_err={max_err}"
            );
        }

        // 4. AbsVQ-4D-256 (W1) + AbsVQ-8D-16 (W2) mixed-format parity against CPU dequant reference.
        {
            use crate::absvq::{
                AbsVq4dCodebook, dequant_nvfp4_row, dequant_row_absvq4d256, dequant_row_absvq8d16,
                encode_row_absvq4d256, encode_row_absvq8d16, repack_mxfp4_to_nvfp4,
            };
            let gshift_mix = 8u32;
            let cb4d = AbsVq4dCodebook::from_u8_bytes(ABSVQ_4D256_CB);
            let cb16 = AbsVqCodebook::from_u8_bytes(ABSVQ_8D16_CB);
            let r1b = (lat / 256) * 96;
            let mut p1 = vec![0u8; n_exp * hid * r1b];
            let mut s1 = vec![f16::ZERO; n_exp * hid * (lat >> gshift_mix)];
            let mut dq1 = vec![0.0f32; n_exp * hid * lat];
            for r in 0..(n_exp * hid) {
                encode_row_absvq4d256(
                    &w1_f32[r * lat..(r + 1) * lat],
                    &cb4d,
                    gshift_mix,
                    &mut p1[r * r1b..(r + 1) * r1b],
                    &mut s1[r * (lat >> gshift_mix)..(r + 1) * (lat >> gshift_mix)],
                );
                let row = dequant_row_absvq4d256(
                    &p1[r * r1b..(r + 1) * r1b],
                    &s1[r * (lat >> gshift_mix)..(r + 1) * (lat >> gshift_mix)],
                    ABSVQ_4D256_CB,
                    gshift_mix,
                );
                dq1[r * lat..(r + 1) * lat].copy_from_slice(&row);
            }
            let r2b = (hid / 256) * 48;
            let mut p2 = vec![0u8; n_exp * lat * r2b];
            let mut s2 = vec![f16::ZERO; n_exp * lat * (hid >> gshift_mix)];
            let mut dq2 = vec![0.0f32; n_exp * lat * hid];
            for r in 0..(n_exp * lat) {
                encode_row_absvq8d16(
                    &w2_f32[r * hid..(r + 1) * hid],
                    &cb16,
                    gshift_mix,
                    &mut p2[r * r2b..(r + 1) * r2b],
                    &mut s2[r * (hid >> gshift_mix)..(r + 1) * (hid >> gshift_mix)],
                );
                let row = dequant_row_absvq8d16(
                    &p2[r * r2b..(r + 1) * r2b],
                    &s2[r * (hid >> gshift_mix)..(r + 1) * (hid >> gshift_mix)],
                    ABSVQ_8D16_CB,
                    gshift_mix,
                );
                dq2[r * hid..(r + 1) * hid].copy_from_slice(&row);
            }
            let b_cb4 = dev.buffer_from_bytes(ABSVQ_4D256_CB).expect("cb4");
            let b_cb16 = dev.buffer_from_bytes(ABSVQ_8D16_CB).expect("cb16");
            let b_w1q = dev.buffer_from_bytes(&p1).expect("w1q");
            let b_w1s = dev
                .buffer_from_bytes(&s1.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
                .expect("w1s");
            let b_w2q = dev.buffer_from_bytes(&p2).expect("w2q");
            let b_w2s = dev
                .buffer_from_bytes(&s2.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
                .expect("w2s");
            let w1_p = MoeAbsVqW1Params {
                num_tokens: m_moe as u32,
                topk: topk as u32,
                latent_dim: lat as u32,
                hidden_dim: hid as u32,
                group_shift: gshift_mix,
                clamp_scale,
                inv_clamp_scale: clamp_scale.recip(),
            };
            let w2_p = MoeAbsVqW2Params {
                num_tokens: m_moe as u32,
                topk: topk as u32,
                latent_dim: lat as u32,
                hidden_dim: hid as u32,
                group_shift: gshift_mix,
            };
            let b_rot = dev
                .alloc_buffer(m_moe * (topk * hid).max(lat) * 4)
                .expect("rot");
            let rot1_p = Fwht256Params {
                rows: m_moe as u32,
                k: lat as u32,
            };
            let rot2_p = Fwht256Params {
                rows: (m_moe * topk) as u32,
                k: hid as u32,
            };
            let mut cmd = dev.begin_cmd().expect("cmd");
            cmd.dispatch(
                &pipes.fwht256_bf16_to_f32,
                ((lat / 256) as u32, m_moe as u32, 1),
                (32, 1, 1),
                &[(&b_lat, 0), (&b_rot, 0)],
                Some(&rot1_p),
            );
            cmd.dispatch(
                &pipes.moe_absvq4d256_w1_act_rot,
                ((hid as u32).div_ceil(4), topk as u32, m_moe as u32),
                (128, 1, 1),
                &[
                    (&b_rot, 0),
                    (&b_ids, 0),
                    (&b_w1q, 0),
                    (&b_w1s, 0),
                    (&b_cb4, 0),
                    (&b_hid, 0),
                ],
                Some(&w1_p),
            );
            cmd.dispatch(
                &pipes.fwht256_bf16_to_f32,
                ((hid / 256) as u32, (m_moe * topk) as u32, 1),
                (32, 1, 1),
                &[(&b_hid, 0), (&b_rot, 0)],
                Some(&rot2_p),
            );
            cmd.dispatch(
                &pipes.moe_absvq8d16_w2_combine_rot,
                (lat as u32, m_moe as u32, 1),
                (160, 1, 1),
                &[
                    (&b_rot, 0),
                    (&b_ids, 0),
                    (&b_tw, 0),
                    (&b_w2q, 0),
                    (&b_w2s, 0),
                    (&b_cb16, 0),
                    (&b_out, 0),
                ],
                Some(&w2_p),
            );
            cmd.commit_and_wait().expect("mixed absvq gpu");
            let got_out = from_bf16_buf(&b_out);
            let mut max_err = 0.0f32;
            for r in 0..m_moe {
                let mut h_ref = vec![0.0f32; topk * hid];
                for s in 0..topk {
                    let e = topk_ids[r * topk + s] as usize;
                    for j in 0..hid {
                        let mut acc = 0.0f64;
                        for c in 0..lat {
                            let xv = bf16::from_f32(x_lat[r * lat + c]).to_f32();
                            acc += f64::from(xv) * f64::from(dq1[(e * hid + j) * lat + c]);
                        }
                        let sc = ((acc as f32) / clamp_scale).clamp(-10.0, 10.0);
                        let cl = bf16::from_f32(clamp_scale * sc.tanh()).to_f32().max(0.0);
                        h_ref[s * hid + j] = bf16::from_f32(cl * cl).to_f32();
                    }
                }
                for d in 0..lat {
                    let mut tot = 0.0f64;
                    for s in 0..topk {
                        let e = topk_ids[r * topk + s] as usize;
                        let mut acc = 0.0f64;
                        for j in 0..hid {
                            acc += f64::from(h_ref[s * hid + j])
                                * f64::from(dq2[(e * lat + d) * hid + j]);
                        }
                        tot += f64::from(topk_w[r * topk + s]) * acc;
                    }
                    let rv = bf16::from_f32(tot as f32).to_f32();
                    max_err = max_err.max((got_out[r * lat + d] - rv).abs());
                }
            }
            assert!(
                max_err < 0.08,
                "AbsVQ-4D-256 + AbsVQ-8D-16 Metal parity max_err={max_err}"
            );

            // 5. NVFP4 MoE W1 + W2 parity against CPU reference.
            let m1_q = vec![0x23u8; n_exp * hid * (lat / 2)];
            let m1_s = vec![123u8; n_exp * hid * (lat / 32)];
            let m2_q = vec![0x41u8; n_exp * lat * (hid / 2)];
            let m2_s = vec![124u8; n_exp * lat * (hid / 32)];
            let (nv1_q, nv1_s, gs1) = repack_mxfp4_to_nvfp4(&m1_q, &m1_s, n_exp * hid, lat);
            let (nv2_q, nv2_s, gs2) = repack_mxfp4_to_nvfp4(&m2_q, &m2_s, n_exp * lat, hid);
            let b_nv1q = dev.buffer_from_bytes(&nv1_q).expect("nv1q");
            let b_nv1s = dev.buffer_from_bytes(&nv1_s).expect("nv1s");
            let b_nv2q = dev.buffer_from_bytes(&nv2_q).expect("nv2q");
            let b_nv2s = dev.buffer_from_bytes(&nv2_s).expect("nv2s");
            let nv_w1_p = MoeNvfp4W1Params {
                num_tokens: m_moe as u32,
                topk: topk as u32,
                latent_dim: lat as u32,
                hidden_dim: hid as u32,
                global_scale: gs1,
                clamp_scale,
                inv_clamp_scale: clamp_scale.recip(),
            };
            let nv_w2_p = MoeNvfp4W2Params {
                num_tokens: m_moe as u32,
                topk: topk as u32,
                latent_dim: lat as u32,
                hidden_dim: hid as u32,
                global_scale: gs2,
            };
            let mut cmd = dev.begin_cmd().expect("cmd");
            cmd.dispatch(
                &pipes.moe_nvfp4_w1_act,
                ((hid as u32).div_ceil(4), topk as u32, m_moe as u32),
                (128, 1, 1),
                &[
                    (&b_lat, 0),
                    (&b_ids, 0),
                    (&b_nv1q, 0),
                    (&b_nv1s, 0),
                    (&b_hid, 0),
                ],
                Some(&nv_w1_p),
            );
            cmd.dispatch(
                &pipes.moe_nvfp4_w2_combine,
                ((lat as u32).div_ceil(4), m_moe as u32, 1),
                (128, 1, 1),
                &[
                    (&b_hid, 0),
                    (&b_ids, 0),
                    (&b_tw, 0),
                    (&b_nv2q, 0),
                    (&b_nv2s, 0),
                    (&b_out, 0),
                ],
                Some(&nv_w2_p),
            );
            cmd.commit_and_wait().expect("nvfp4 gpu");
            let got_nv = from_bf16_buf(&b_out);
            let mut w1_nv_dq = vec![0.0f32; n_exp * hid * lat];
            for r in 0..(n_exp * hid) {
                dequant_nvfp4_row(
                    &nv1_q[r * (lat / 2)..(r + 1) * (lat / 2)],
                    &nv1_s[r * (lat / 16)..(r + 1) * (lat / 16)],
                    gs1,
                    &mut w1_nv_dq[r * lat..(r + 1) * lat],
                );
            }
            let mut w2_nv_dq = vec![0.0f32; n_exp * lat * hid];
            for r in 0..(n_exp * lat) {
                dequant_nvfp4_row(
                    &nv2_q[r * (hid / 2)..(r + 1) * (hid / 2)],
                    &nv2_s[r * (hid / 16)..(r + 1) * (hid / 16)],
                    gs2,
                    &mut w2_nv_dq[r * hid..(r + 1) * hid],
                );
            }
            let mut max_nv_err = 0.0f32;
            for r in 0..m_moe {
                let mut h_ref = vec![0.0f32; topk * hid];
                for s in 0..topk {
                    let e = topk_ids[r * topk + s] as usize;
                    for j in 0..hid {
                        let mut acc = 0.0f64;
                        for c in 0..lat {
                            let xv = bf16::from_f32(x_lat[r * lat + c]).to_f32();
                            acc += f64::from(xv) * f64::from(w1_nv_dq[(e * hid + j) * lat + c]);
                        }
                        let sc = ((acc as f32) / clamp_scale).clamp(-10.0, 10.0);
                        let cl = bf16::from_f32(clamp_scale * sc.tanh()).to_f32().max(0.0);
                        h_ref[s * hid + j] = bf16::from_f32(cl * cl).to_f32();
                    }
                }
                for d in 0..lat {
                    let mut tot = 0.0f64;
                    for s in 0..topk {
                        let e = topk_ids[r * topk + s] as usize;
                        let mut acc = 0.0f64;
                        for j in 0..hid {
                            acc += f64::from(h_ref[s * hid + j])
                                * f64::from(w2_nv_dq[(e * lat + d) * hid + j]);
                        }
                        tot += f64::from(topk_w[r * topk + s]) * acc;
                    }
                    let rv = bf16::from_f32(tot as f32).to_f32();
                    max_nv_err = max_nv_err.max((got_nv[r * lat + d] - rv).abs());
                }
            }
            assert!(
                max_nv_err < 0.08,
                "NVFP4 MoE Metal parity max_err={max_nv_err}"
            );
        }
    }
}
