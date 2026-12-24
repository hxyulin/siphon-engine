//! Live NVIDIA CUDA [`DecoderBackend`] for [`GenericDecoderEngine`].
//!
//! Runs any dense GQA/MHA [`DecoderArchSpec`] checkpoint (`Llama 3`, `Qwen 2/3`, `Gemma 2/3`,
//! `Mistral`, and `Muse Glimmer 1.5`) in `W4A16_NVFP4` or `BF16` weights on NVIDIA GPUs using
//! Laminar's canonical `laminar_*` CUDA kernels, with:
//! - Persistent CUDA Graph capture (`B = 1..=16` decode + `M = 16` DFlash-2 verify, opt-out via
//!   `SIPHON_NO_CUDA_GRAPH=1`),
//! - Hybrid BF16 SWA / 1M-context unit-scale NVFP4 global KV cache (Split-K),
//! - Fused 4-way QKVG & `post_norm_add_rmsnorm` fast paths,
//! - Blackwell `sm_120a` W4A4 and Ada `sm_89+` W4A8 prefill/decode GEMM fast paths,
//! - Optional `DFlash-2` speculative drafter with GPU coupled rejection sampling,
//! - Optional `MuseGlimmerVisionCuda` multimodal perception attachment.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
    time::Instant,
};

use anyhow::{Context as _, Result, bail, ensure};
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr as _, LaunchConfig,
};
use siphon::{
    DecoderArchSpec, DecoderKvMode, FfnSpec, MAX_ATTN_PART_SLOTS, MixerSpec, MoeActivation,
    MuseGlimmerConfig, MuseGlimmerVramBudget, PosEncSpec, QkNormSpec, RouterKind, SamplingParams,
    SparseAttnKind, arch_spec::TpShard, vision::PreparedImage,
};
use siphon_kernels::{
    CanonicalBundleSpec, CanonicalWeightPrecision, KernelJitCache,
    canonical_bundle_spec_for_generic_decoder_with_options,
};

use crate::{
    decoder_engine::{
        DEFAULT_DECODER_PREFILL_CHUNK, DecoderBackend, DecoderKvAddressing, DecoderLoadOptions,
        EncodedVisionBatch, GenericDecoderEngine, MAX_DECODER_LOGIT_ROWS, StageInput, StageRange,
        apply_rope_and_kv_append_host, bf16_logits_to_f32_host, cpu::sigmoid_bias_grouped_topk_cpu,
        detect_loaded_weight_precisions, is_plus_one_norm, norm_plus_one_flag, run_gqa_attn_host,
    },
    dflash2_generic::{Dflash2DraftStep, Dflash2Spec, Dflash2VerifyOutcome},
    gpu::{Gpu, GraphCache, KernelArgs, capture_graph, load_module},
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{
        GenericAttnWeights, GenericDenseFfnWeights, GenericFfnWeights, GenericLayerWeights,
        GenericMixerWeights, LayerKvCache, LinearWeight, Nvfp4Linear, StackedExpertWeights,
    },
    lora::{LoraAdapter, LoraTargetModule, active_mask_runs},
    muse_glimmer_vision::MuseGlimmerVisionCuda,
    weight_loader::{HostEmbedTable, load_nvfp4_linear},
};

use super::common::{
    AttnGeom, DecoderDimSummary, DecoderScratchSizes, LoadedDecoderWeights,
    allocate_layer_kv_caches, can_use_gpu_nvfp4_embed, copy_layer_kv_snapshot_to_host,
    decoder_weight_bytes, first_of_slot_run, load_and_validate_dense_gqa_spec,
    load_decoder_core_weights_sharded, mamba_snapshot_layout, need_sep_mlp,
    open_decoder_checkpoint, resolve_stage, restore_layer_kv_snapshot_from_host,
    swa_snapshot_layout,
};
use super::dflash_cuda::{Dflash2CudaState, DflashCudaCtx, DflashCudaKernels, DflashVerifyScratch};
use super::mistral5_cpu::embed_wide_init_cpu;
use super::mistral5_cuda::Mistral5CudaOps;
use super::tp_cuda::TpCudaComm;

/// Maximum concurrent request slots supported by [`CudaDecoderBackend`].
pub const MAX_GENERIC_CUDA_BATCH: usize = MAX_DECODER_LOGIT_ROWS;

/// Prefill GEMM activation quantization path selected for `M >= 32` NVFP4 target layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefillPrecision {
    /// Unquantized BF16 activations (W4A16 MMA, universal fallback).
    W4a16,
    /// Ada `sm_89+` FP8 E4M3 activations (W4A8 FP16-accum MMA + FP32 outer accum).
    W4a8,
    /// Blackwell `sm_120a` NVFP4 block-scaled activations (W4A4 MMA).
    W4a4,
}

/// Target embedding table residency on CUDA (host-resident by default for 0 B VRAM).
pub(super) enum CudaEmbedTable {
    Host(HostEmbedTable),
    GpuNvfp4(Nvfp4Linear<CudaSlice<u8>>),
}

/// Cache key for persistent CUDA graphs covering the full decode/verify forward pass +
/// final RMSNorm + LM head + optional argmax.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct DecodeGraphKey {
    /// Number of tokens processed in this step (`1..=MAX_DECODER_LOGIT_ROWS`).
    batch: usize,
    /// `true` when all tokens address one slot (`slot_kv_stride = 0`, covering `B = 1` plain
    /// decode and `M = 16` DFlash-2 verify); `false` for a run of `batch` consecutive slots.
    single_slot_kv: bool,
    /// Slot of the first row.
    first_slot: usize,
    /// Split-K partition count for global NVFP4 attention (`0` for `GlobalBf16`).
    n_splits_global: u32,
    /// Whether to pack the 5 `DFlash-2` target hidden taps via `cuMemcpy2DAsync_v2`.
    capture_taps: bool,
    /// Whether to launch `laminar_argmax_f32` after `lm_head`.
    run_argmax: bool,
}

pub(super) struct Nvfp4CudaKernels {
    pub(super) gemv_nvfp4: CudaFunction,
    pub(super) gemv_nvfp4_qkvg: CudaFunction,
    pub(super) gemv_nvfp4_gate_up_swiglu: CudaFunction,
    pub(super) gemm_nvfp4: CudaFunction,
    pub(super) gemm_nvfp4_qkvg: CudaFunction,
    pub(super) gemm_nvfp4_gate_up_swiglu: CudaFunction,
    pub(super) gemm_nvfp4_prefill: CudaFunction,
    pub(super) gemm_nvfp4_prefill_qkvg: CudaFunction,
    pub(super) gemm_nvfp4_prefill_gate_up_swiglu: CudaFunction,
    pub(super) lm_head_nvfp4: CudaFunction,
}

pub(super) struct W4a4CudaKernels {
    pub(super) quant_act_nvfp4: CudaFunction,
    pub(super) gemm_nvfp4_w4a4: CudaFunction,
    pub(super) gemm_nvfp4_w4a4_qkvg: CudaFunction,
    pub(super) gemm_nvfp4_w4a4_gate_up_swiglu: CudaFunction,
    pub(super) gemm_nvfp4_w4a4_prefill: CudaFunction,
    pub(super) gemm_nvfp4_w4a4_prefill_qkvg: CudaFunction,
    pub(super) gemm_nvfp4_w4a4_prefill_gate_up_swiglu: CudaFunction,
    pub(super) lm_head_nvfp4_w4a4: CudaFunction,
}

pub(super) struct W4a8CudaKernels {
    pub(super) quant_act_fp8_e4m3: CudaFunction,
    pub(super) gemm_nvfp4_w4a8_prefill: CudaFunction,
    pub(super) gemm_nvfp4_w4a8_prefill_qkvg: CudaFunction,
    pub(super) gemm_nvfp4_w4a8_prefill_gate_up_swiglu: CudaFunction,
}

pub(super) struct GenericCudaKernels {
    _module: Arc<CudaModule>,
    pub(super) rmsnorm_bf16: CudaFunction,
    pub(super) post_norm_add_rmsnorm: CudaFunction,
    pub(super) embed_nvfp4: Option<CudaFunction>,
    pub(super) nvfp4: Option<Nvfp4CudaKernels>,
    pub(super) w4a4: Option<W4a4CudaKernels>,
    pub(super) w4a8: Option<W4a8CudaKernels>,
    pub(super) gemm_bf16: Option<CudaFunction>,
    pub(super) qk_norm_rope_kv_bf16: Option<CudaFunction>,
    pub(super) qk_norm_kv_nvfp4: Option<CudaFunction>,
    pub(super) dflash_qk_norm_rope_kv: Option<CudaFunction>,
    pub(super) gqa_attn_bf16: Option<CudaFunction>,
    pub(super) gqa_attn_nvfp4_splitk: Option<CudaFunction>,
    pub(super) gqa_attn_splitk_reduce: Option<CudaFunction>,
    pub(super) qk_norm_rope_kv_bf16_batched: Option<CudaFunction>,
    pub(super) qk_norm_kv_nvfp4_batched: Option<CudaFunction>,
    pub(super) gqa_attn_bf16_batched: Option<CudaFunction>,
    pub(super) gqa_attn_nvfp4_splitk_batched: Option<CudaFunction>,
    pub(super) swiglu_bf16: CudaFunction,
    pub(super) relu2_bf16: CudaFunction,
    pub(super) add_inplace_bf16: CudaFunction,
    pub(super) argmax_f32: CudaFunction,
    pub(super) router_gemm_bf16_f32: Option<CudaFunction>,
    pub(super) moe_router_sigmoid_bias: Option<CudaFunction>,
    pub(super) moe_bf16_w1_relu2: Option<CudaFunction>,
    pub(super) moe_nvfp4_w1_relu2: Option<CudaFunction>,
    pub(super) moe_bf16_down_combine: Option<CudaFunction>,
    pub(super) moe_nvfp4_w2_combine: Option<CudaFunction>,
    pub(super) mamba2_conv1d_silu: Option<CudaFunction>,
    pub(super) mamba2_ssd_scan: Option<CudaFunction>,
    pub(super) mamba_rmsnorm_gated: Option<CudaFunction>,
    pub(super) dflash: Option<DflashCudaKernels>,
}

impl GenericCudaKernels {
    #[expect(
        clippy::too_many_lines,
        reason = "loads all selected canonical CUDA kernels for the model bundle"
    )]
    fn load(
        _ctx: &Arc<cudarc::driver::CudaContext>,
        module: Arc<CudaModule>,
        bundle_spec: &CanonicalBundleSpec,
    ) -> Result<Self> {
        let selected: BTreeSet<&str> = bundle_spec.selected_kernel_names().into_iter().collect();
        let f = |name: &str| {
            module
                .load_function(name)
                .with_context(|| format!("loading canonical CUDA kernel `{name}`"))
        };
        let opt = |name: &str| -> Result<Option<CudaFunction>> {
            if selected.contains(name) {
                Ok(Some(f(name)?))
            } else {
                Ok(None)
            }
        };
        let has_nvfp4 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A16);
        let has_w4a4 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A4);
        let has_w4a8 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A8);
        let router_gemm_bf16_f32 = opt("laminar_moe_router_gemm_bf16_f32")?;
        let nvfp4 = if has_nvfp4 {
            Some(Nvfp4CudaKernels {
                gemv_nvfp4: f("laminar_gemv_nvfp4_bf16")?,
                gemv_nvfp4_qkvg: f("laminar_gemv_nvfp4_qkvg_bf16")?,
                gemv_nvfp4_gate_up_swiglu: f("laminar_gemv_nvfp4_gate_up_swiglu_bf16")?,
                gemm_nvfp4: f("laminar_gemm_nvfp4_bf16")?,
                gemm_nvfp4_qkvg: f("laminar_gemm_nvfp4_qkvg_bf16")?,
                gemm_nvfp4_gate_up_swiglu: f("laminar_gemm_nvfp4_gate_up_swiglu_bf16")?,
                gemm_nvfp4_prefill: f("laminar_gemm_nvfp4_prefill_bf16")?,
                gemm_nvfp4_prefill_qkvg: f("laminar_gemm_nvfp4_prefill_qkvg_bf16")?,
                gemm_nvfp4_prefill_gate_up_swiglu: f(
                    "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
                )?,
                lm_head_nvfp4: f("laminar_lm_head_nvfp4_f32")?,
            })
        } else {
            None
        };
        let w4a4 = if has_w4a4 {
            Some(W4a4CudaKernels {
                quant_act_nvfp4: f("laminar_quant_act_nvfp4")?,
                gemm_nvfp4_w4a4: f("laminar_gemm_nvfp4_w4a4_bf16")?,
                gemm_nvfp4_w4a4_qkvg: f("laminar_gemm_nvfp4_w4a4_qkvg_bf16")?,
                gemm_nvfp4_w4a4_gate_up_swiglu: f("laminar_gemm_nvfp4_w4a4_gate_up_swiglu_bf16")?,
                gemm_nvfp4_w4a4_prefill: f("laminar_gemm_nvfp4_w4a4_prefill_bf16")?,
                gemm_nvfp4_w4a4_prefill_qkvg: f("laminar_gemm_nvfp4_w4a4_prefill_qkvg_bf16")?,
                gemm_nvfp4_w4a4_prefill_gate_up_swiglu: f(
                    "laminar_gemm_nvfp4_w4a4_prefill_gate_up_swiglu_bf16",
                )?,
                lm_head_nvfp4_w4a4: f("laminar_lm_head_nvfp4_w4a4_f32")?,
            })
        } else {
            None
        };
        let w4a8 = if has_w4a8 {
            Some(W4a8CudaKernels {
                quant_act_fp8_e4m3: f("laminar_quant_act_fp8_e4m3")?,
                gemm_nvfp4_w4a8_prefill: f("laminar_gemm_nvfp4_w4a8_prefill_bf16")?,
                gemm_nvfp4_w4a8_prefill_qkvg: f("laminar_gemm_nvfp4_w4a8_prefill_qkvg_bf16")?,
                gemm_nvfp4_w4a8_prefill_gate_up_swiglu: f(
                    "laminar_gemm_nvfp4_w4a8_prefill_gate_up_swiglu_bf16",
                )?,
            })
        } else {
            None
        };
        let dflash = if bundle_spec.include_dflash {
            Some(DflashCudaKernels::load(&module)?)
        } else {
            None
        };
        Ok(Self {
            rmsnorm_bf16: f("laminar_rmsnorm_bf16")?,
            post_norm_add_rmsnorm: f("laminar_post_norm_add_rmsnorm_bf16")?,
            embed_nvfp4: opt("laminar_embed_nvfp4_bf16")?,
            nvfp4,
            w4a4,
            w4a8,
            gemm_bf16: opt("laminar_gemm_bf16")?,
            qk_norm_rope_kv_bf16: opt("laminar_qk_norm_rope_kv_append_bf16")?,
            qk_norm_kv_nvfp4: opt("laminar_qk_norm_kv_append_nvfp4")?,
            dflash_qk_norm_rope_kv: opt("laminar_dflash_qk_norm_rope_kv_append")?,
            gqa_attn_bf16: opt("laminar_gqa_attn_bf16")?,
            gqa_attn_nvfp4_splitk: opt("laminar_gqa_attn_nvfp4_splitk")?,
            gqa_attn_splitk_reduce: opt("laminar_gqa_attn_splitk_reduce")?,
            qk_norm_rope_kv_bf16_batched: opt("laminar_qk_norm_rope_kv_append_bf16_batched")?,
            qk_norm_kv_nvfp4_batched: opt("laminar_qk_norm_kv_append_nvfp4_batched")?,
            gqa_attn_bf16_batched: opt("laminar_gqa_attn_bf16_batched")?,
            gqa_attn_nvfp4_splitk_batched: opt("laminar_gqa_attn_nvfp4_splitk_batched")?,
            swiglu_bf16: f("laminar_swiglu_bf16")?,
            relu2_bf16: f("laminar_relu2_bf16")?,
            add_inplace_bf16: f("laminar_add_inplace_bf16")?,
            argmax_f32: f("laminar_argmax_f32")?,
            router_gemm_bf16_f32,
            moe_router_sigmoid_bias: opt("laminar_moe_router_sigmoid_bias_topk")?,
            moe_bf16_w1_relu2: opt("laminar_moe_bf16_w1_relu2")?,
            moe_nvfp4_w1_relu2: opt("laminar_moe_nvfp4_w1_relu2")?,
            moe_bf16_down_combine: opt("laminar_moe_bf16_down_combine")?,
            moe_nvfp4_w2_combine: opt("laminar_moe_nvfp4_w2_combine")?,
            mamba2_conv1d_silu: opt("laminar_mamba2_conv1d_silu")?,
            mamba2_ssd_scan: opt("laminar_mamba2_ssd_scan")?,
            mamba_rmsnorm_gated: opt("laminar_mamba_rmsnorm_gated_bf16")?,
            dflash,
            _module: module,
        })
    }
}

struct CudaLoraPair {
    a: CudaSlice<u8>,
    b_scaled: CudaSlice<u8>,
    in_features: usize,
    out_features: usize,
    padded_rank: usize,
    scale: f32,
}

struct CudaLoraState {
    pairs: BTreeMap<(usize, LoraTargetModule), CudaLoraPair>,
    mid: CudaSlice<u8>,
    delta: CudaSlice<u8>,
    total_bytes: usize,
}

impl CudaLoraState {
    fn from_adapter(
        stream: &Arc<CudaStream>,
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
            let a = stream.clone_htod(&a_bytes)?;
            let b_scaled = stream.clone_htod(&b_bytes)?;
            weight_bytes += a_bytes.len() + b_bytes.len();
            max_padded_rank = max_padded_rank.max(padded_rank);
            max_out_dim = max_out_dim.max(pair.out_features);
            pairs.insert(
                (*layer, module.clone()),
                CudaLoraPair {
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
        let mid = stream.alloc_zeros::<u8>(mid_bytes)?;
        let delta = stream.alloc_zeros::<u8>(delta_bytes)?;
        stream.synchronize()?;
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

/// Live NVIDIA CUDA backend for [`GenericDecoderEngine`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent runtime dispatch switches for W4A4, LM head precision, and CUDA graph capture"
)]
pub struct CudaDecoderBackend {
    gpu: Gpu,
    spec: DecoderArchSpec,
    stage: StageRange,
    mg_cfg: Option<MuseGlimmerConfig>,
    kernels: GenericCudaKernels,
    ml5: Option<Mistral5CudaOps>,
    embed_tokens: Option<CudaEmbedTable>,
    layers: Vec<GenericLayerWeights<CudaSlice<u8>>>,
    final_norm: Option<CudaSlice<u8>>,
    final_read_logit: Option<[f32; 4]>,
    lm_head: Option<LinearWeight<CudaSlice<u8>>>,
    target_weight_bytes: usize,
    total_weight_bytes: usize,
    kv_mode: DecoderKvMode,
    capacity: usize,
    swa_ring_cap: usize,
    swa_slot_bytes: usize,
    kv_caches: Vec<LayerKvCache<CudaSlice<u8>>>,
    embed_staging: Vec<u8>,
    tok_buf: Option<CudaSlice<u32>>,
    residual: CudaSlice<u8>,
    normed: CudaSlice<u8>,
    q_buf: CudaSlice<u8>,
    k_buf: CudaSlice<u8>,
    v_buf: CudaSlice<u8>,
    gate_buf: CudaSlice<u8>,
    attn_out: CudaSlice<u8>,
    sub_out: CudaSlice<u8>,
    mlp_gate_buf: Option<CudaSlice<u8>>,
    mlp_up_buf: Option<CudaSlice<u8>>,
    mlp_act: CudaSlice<u8>,
    mamba_proj_buf: Option<CudaSlice<u8>>,
    mamba_conv_out: Option<CudaSlice<u8>>,
    mamba_ssm_out: Option<CudaSlice<u8>>,
    mamba_norm_out: Option<CudaSlice<u8>>,
    moe_router_logits: Option<CudaSlice<u8>>,
    moe_topk_ids: Option<CudaSlice<u8>>,
    moe_topk_weights: Option<CudaSlice<u8>>,
    moe_expert_hidden: Option<CudaSlice<u8>>,
    moe_shared_out: Option<CudaSlice<u8>>,
    moe_latent_in: Option<CudaSlice<u8>>,
    moe_latent_out: Option<CudaSlice<u8>>,
    wide_streams: Option<CudaSlice<u8>>,
    wide_normed2: Option<CudaSlice<u8>>,
    gdp_qkv_buf: Option<CudaSlice<u8>>,
    gdp_db_buf: Option<CudaSlice<u8>>,
    mixer_tmp: Option<CudaSlice<u8>>,
    dsa_idx_q_norm: Option<CudaSlice<u8>>,
    dsa_idx_q: Option<CudaSlice<u8>>,
    dsa_idx_kw: Option<CudaSlice<u8>>,
    dsa_idx_scores: Option<CudaSlice<u8>>,
    dsa_topk: Option<CudaSlice<u8>>,
    part_o: CudaSlice<f32>,
    part_ml: CudaSlice<f32>,
    logits_bf16: Option<CudaSlice<u8>>,
    logits_f32: CudaSlice<f32>,
    argmax_ids: CudaSlice<u32>,
    act_q_u8: CudaSlice<u8>,
    act_q_sc: CudaSlice<u8>,
    act_q_outer: CudaSlice<f32>,
    verify_scratch: DflashVerifyScratch,
    batch_pos_ids: CudaSlice<u32>,
    batch_slot_offsets: CudaSlice<u32>,
    host_logits_f32: Vec<f32>,
    host_argmax_ids: Vec<u32>,
    host_logits_valid: bool,
    use_w4a4: bool,
    prefill_prec: PrefillPrecision,
    lm_head_w4a4: bool,
    can_cuda_graph: bool,
    no_cuda_graph: bool,
    decode_graphs: GraphCache<DecodeGraphKey>,
    tp_comm: Option<(usize, Arc<TpCudaComm>)>,
    dflash: Option<Dflash2CudaState>,
    vision: Option<MuseGlimmerVisionCuda>,
    lora: Option<CudaLoraState>,
    lora_token_mask: Option<Vec<bool>>,
}

/// Complete NVIDIA CUDA runtime for any dense [`DecoderArchSpec`] checkpoint.
pub type GenericCudaDecoderModel = GenericDecoderEngine<CudaDecoderBackend>;

impl GenericCudaDecoderModel {
    /// Auto-detects `config.json`, loads weights (`NVFP4` or `BF16`) with BF16 KV cache and no
    /// external drafter, and constructs a ready-to-run [`GenericCudaDecoderModel`].
    pub fn load(model_dir: impl AsRef<Path>, capacity: usize, max_batch: usize) -> Result<Self> {
        Self::load_with_options(model_dir, DecoderLoadOptions::bf16(capacity, max_batch))
    }

    /// Auto-detects `config.json`, loads weights, hybrid BF16/NVFP4 KV caches, and optional
    /// `DFlash-2` drafter according to `opts`, returning a ready-to-run [`GenericCudaDecoderModel`].
    pub fn load_with_options(
        model_dir: impl AsRef<Path>,
        opts: DecoderLoadOptions<'_>,
    ) -> Result<Self> {
        let max_batch = opts.max_batch.clamp(1, MAX_GENERIC_CUDA_BATCH);
        let backend = CudaDecoderBackend::load_with_options(model_dir.as_ref(), opts)?;
        let cap = backend.capacity;
        let model = Self::from_backend(backend, cap, max_batch, DEFAULT_DECODER_PREFILL_CHUNK)?;
        model.verify_vram_budget()?;
        Ok(model)
    }

    /// Formal static VRAM budget for `muse_glimmer` deployments (`None` for other architectures).
    #[must_use]
    pub fn vram_budget(&self) -> Option<MuseGlimmerVramBudget> {
        let b = self.backend();
        let cfg = b.mg_cfg.as_ref()?;
        Some(MuseGlimmerVramBudget::compute(
            cfg,
            b.dflash.as_ref().map(|d| &d.cfg),
            b.vision.as_ref().map(MuseGlimmerVisionCuda::config),
            self.capacity(),
            self.max_batch(),
            self.kv_mode(),
        ))
    }

    /// Exact sum of currently allocated persistent GPU device bytes across weights, KV, and scratch.
    #[must_use]
    pub fn actual_allocated_vram_bytes(&self) -> usize {
        self.backend().actual_allocated_vram_bytes()
    }

    /// Loads and attaches the Muse Glimmer 1.5 CUDA perception (vision) encoder from `model_dir`.
    pub fn attach_vision(&mut self, model_dir: impl AsRef<Path>) -> Result<()> {
        let vis = MuseGlimmerVisionCuda::load(&self.backend().gpu, model_dir.as_ref())?;
        self.backend_mut().vision = Some(vis);
        self.verify_vram_budget()?;
        Ok(())
    }

    /// Whether a CUDA vision encoder is attached.
    #[must_use]
    pub const fn has_vision(&self) -> bool {
        self.backend().vision.is_some()
    }

    fn verify_vram_budget(&self) -> Result<()> {
        let Some(budget) = self.vram_budget() else {
            return Ok(());
        };
        let b = self.backend();
        // Only check static Muse Glimmer budget on full single-GPU deployments with host embeddings.
        if !b.stage.is_full()
            || b.tp_comm.is_some()
            || matches!(b.embed_tokens, Some(CudaEmbedTable::GpuNvfp4(_)))
        {
            return Ok(());
        }
        let actual_target_w = b.target_weight_bytes;
        let actual_df_w = b.dflash.as_ref().map_or(0, Dflash2CudaState::total_bytes);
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
            "[generic-cuda] VRAM budget verified: actual_idle={:.3} GiB <= static_alloc={:.3} GiB | idle_bound={:.3} GiB | worst_case_4k_peak_bound={:.3} GiB",
            actual_total as f64 / gib,
            budget.allocated_idle_vram_bytes() as f64 / gib,
            budget.idle_vram_bytes() as f64 / gib,
            budget.worst_case_peak_vram_bytes() as f64 / gib,
        );
        Ok(())
    }
}

impl CudaDecoderBackend {
    /// Loads a dense Hugging Face checkpoint onto NVIDIA CUDA with BF16 KV cache.
    pub fn load(model_dir: &Path, capacity: usize, max_batch: usize) -> Result<Self> {
        Self::load_with_options(model_dir, DecoderLoadOptions::bf16(capacity, max_batch))
    }

    /// Loads a dense Hugging Face checkpoint onto NVIDIA CUDA with explicit KV cache precision
    /// and optional `DFlash-2` speculative drafter.
    pub fn load_with_options(model_dir: &Path, opts: DecoderLoadOptions<'_>) -> Result<Self> {
        let gpu = Gpu::new(opts.device_ordinal)?;
        Self::load_with_gpu_and_tp(model_dir, opts, gpu, TpShard::NONE, None)
    }

    /// Loads one tensor-parallel shard onto a pre-opened CUDA `gpu` paired with shared
    /// communicator `tp_comm`.
    pub(crate) fn load_tp_rank(
        model_dir: &Path,
        opts: DecoderLoadOptions<'_>,
        gpu: Gpu,
        tp: TpShard,
        tp_comm: Arc<TpCudaComm>,
    ) -> Result<Self> {
        tp.validate()?;
        ensure!(
            tp.world_size == tp_comm.world_size(),
            "TpShard.world_size ({}) != TpCudaComm.world_size ({})",
            tp.world_size,
            tp_comm.world_size()
        );
        Self::load_with_gpu_and_tp(model_dir, opts, gpu, tp, Some((tp.rank, tp_comm)))
    }

    /// Configured global KV token capacity for this backend.
    #[inline]
    #[must_use]
    pub(super) const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Synchronizes this backend's CUDA stream with the host.
    pub(super) fn synchronize_stream(&self) -> Result<()> {
        self.gpu.stream().synchronize()?;
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "loads DecoderArchSpec, canonical CUDA kernels, weights, hybrid KV caches, DFlash-2, and scratch buffers"
    )]
    fn load_with_gpu_and_tp(
        model_dir: &Path,
        opts: DecoderLoadOptions<'_>,
        gpu: Gpu,
        tp: TpShard,
        tp_comm: Option<(usize, Arc<TpCudaComm>)>,
    ) -> Result<Self> {
        let t0 = Instant::now();
        tp.validate()?;
        gpu.context()
            .bind_to_thread()
            .with_context(|| format!("binding CUDA device {} context", gpu.ordinal()))?;
        let full_spec = load_and_validate_dense_gqa_spec(model_dir)?;
        let stage = resolve_stage(&full_spec, opts.stage)?;
        ensure!(
            opts.dflash_dir.is_none() || (stage.is_full() && !tp.is_sharded()),
            "DFlash-2 speculative drafter requires a full single-GPU model"
        );
        let spec = full_spec.shard_for_tp(tp)?;
        let mg_cfg = if full_spec.arch_name == "muse_glimmer" {
            MuseGlimmerConfig::load(model_dir).ok()
        } else {
            None
        };

        let stream = gpu.stream();

        let (index, scheme) = open_decoder_checkpoint(model_dir, &full_spec)?;

        let h = spec.hidden;
        let embed_name = scheme.embed_name();
        let want_gpu_embed = std::env::var("SIPHON_CUDA_GPU_EMBED").ok().as_deref() == Some("1");
        let embed_tokens = if stage.has_embed {
            if want_gpu_embed && can_use_gpu_nvfp4_embed(&index, &full_spec, &embed_name) {
                Some(CudaEmbedTable::GpuNvfp4(load_nvfp4_linear(
                    &index,
                    stream,
                    &embed_name,
                    spec.vocab,
                    h,
                )?))
            } else {
                Some(CudaEmbedTable::Host(HostEmbedTable::load(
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
        } = load_decoder_core_weights_sharded(&index, stream, &full_spec, &scheme, stage, tp)?;
        stream.synchronize()?;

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
        let include_nvfp4_embed = matches!(embed_tokens, Some(CudaEmbedTable::GpuNvfp4(_)));
        let has_nvfp4 = layers_nvfp4 || include_nvfp4_embed;

        // Exact k256 Split-K W4A16 is default for decode on both sm_120a and sm_89; Blackwell
        // QAT-exact W4A4 prefill is default on sm_120a (opt-out via SIPHON_MG_W4A4_PREFILL=0);
        // Ada W4A8 FP8-accum prefill is default on sm_89+ when W4A4 prefill is off (opt-out via
        // SIPHON_MG_W4A8_PREFILL=0); full W4A4 remains opt-in via SIPHON_MG_W4A4=1.
        let caps = gpu.arch_caps();
        let supports_fp8 = caps.cc_major > 8 || (caps.cc_major == 8 && caps.cc_minor >= 9);
        let use_w4a4 = has_nvfp4
            && caps.block_scaled_mma
            && std::env::var("SIPHON_MG_W4A4").ok().as_deref() == Some("1");
        let use_w4a4_mlp_prefill = has_nvfp4
            && caps.block_scaled_mma
            && std::env::var("SIPHON_MG_W4A4_PREFILL").ok().as_deref() != Some("0");
        let use_w4a8_prefill = has_nvfp4
            && supports_fp8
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

        let max_batch = opts.max_batch.clamp(1, MAX_GENERIC_CUDA_BATCH);
        let include_splitk = dims.has_nvfp4_kv;
        let include_batched = dims.has_nvfp4_kv || dims.has_weightless_128;
        let mut bundle_spec = canonical_bundle_spec_for_generic_decoder_with_options(
            &spec,
            has_nvfp4,
            has_bf16 || lora_adapter.is_some(),
            dims.kv_precision(),
            include_splitk,
            include_batched,
            include_nvfp4_embed,
            opts.dflash_dir.is_some(),
        );
        if use_w4a4 || prefill_prec == PrefillPrecision::W4a4 {
            bundle_spec
                .weight_precisions
                .push(CanonicalWeightPrecision::Nvfp4W4A4);
        }
        if prefill_prec == PrefillPrecision::W4a8 {
            bundle_spec
                .weight_precisions
                .push(CanonicalWeightPrecision::Nvfp4W4A8);
        }
        let kernel_count = bundle_spec.selected_kernel_names().len();
        let target = caps.to_engine_target();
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
        let kernels = GenericCudaKernels::load(gpu.context(), module, &bundle_spec)?;
        let ml5 = if dims.has_mistral5_ops() {
            Some(Mistral5CudaOps::load(gpu.context(), &target)?)
        } else {
            None
        };

        let sizing = dims.kv_sizing(opts.capacity);
        let effective_kv_mode = dims.effective_kv_mode();
        let (kv_caches, kv_bytes) =
            allocate_layer_kv_caches(&spec, stream, sizing, max_batch, opts.kv_mode, stage)?;

        let max_chunk = DEFAULT_DECODER_PREFILL_CHUNK;
        if let Some((_, comm)) = &tp_comm {
            ensure!(
                comm.max_elems() >= max_chunk * h,
                "TpCudaComm max_elems ({}) < required ({})",
                comm.max_elems(),
                max_chunk * h
            );
        }
        let need_bf16_logits = matches!(lm_head, Some(LinearWeight::Bf16 { .. }));
        let sep_mlp = need_sep_mlp(&layers) || lora_needs_sep_mlp;
        let scratch = DecoderScratchSizes::from_dims(
            &spec,
            &dims,
            max_chunk,
            sep_mlp,
            need_bf16_logits,
            stage.has_lm_head,
            16,
        );
        let logit_rows = scratch.logit_rows;
        let dflash = opts
            .dflash_dir
            .map(|dir| Dflash2CudaState::load(stream, dir, &spec, max_chunk, max_batch))
            .transpose()?;
        let lora = lora_adapter
            .as_ref()
            .map(|adapter| CudaLoraState::from_adapter(stream, adapter, stage, max_chunk))
            .transpose()?;
        if let Some(df) = dflash.as_ref() {
            ensure!(
                df.cfg.block_size <= logit_rows,
                "DFlash-2 block_size ({}) exceeds MAX_DECODER_LOGIT_ROWS ({logit_rows})",
                df.cfg.block_size
            );
        }

        let embed_gpu_bytes = match embed_tokens.as_ref() {
            Some(CudaEmbedTable::GpuNvfp4(e)) => e.byte_len(),
            Some(CudaEmbedTable::Host(_)) | None => 0,
        };
        let embed_host_bytes = match embed_tokens.as_ref() {
            Some(CudaEmbedTable::Host(t)) => t.host_byte_len(),
            Some(CudaEmbedTable::GpuNvfp4(_)) | None => 0,
        };
        let target_weight_bytes = decoder_weight_bytes(
            embed_gpu_bytes,
            &layers,
            final_norm.as_ref(),
            lm_head.as_ref(),
        );
        let total_weight_bytes = target_weight_bytes
            + dflash.as_ref().map_or(0, Dflash2CudaState::total_bytes)
            + lora.as_ref().map_or(0, |l| l.total_bytes);

        let logits_bf16 = if stage.has_lm_head && need_bf16_logits {
            Some(stream.alloc_zeros::<u8>(scratch.logits_bf16_bytes)?)
        } else {
            None
        };
        let (mlp_gate_buf, mlp_up_buf) = if sep_mlp && dims.max_inter > 0 {
            (
                Some(stream.alloc_zeros::<u8>(scratch.mlp_sep_bytes)?),
                Some(stream.alloc_zeros::<u8>(scratch.mlp_sep_bytes)?),
            )
        } else {
            (None, None)
        };
        let (mamba_proj_buf, mamba_conv_out, mamba_ssm_out, mamba_norm_out) = if dims.has_mamba2 {
            (
                Some(stream.alloc_zeros::<u8>(scratch.mamba_proj_bytes)?),
                Some(stream.alloc_zeros::<u8>(scratch.mamba_conv_bytes)?),
                Some(stream.alloc_zeros::<u8>(scratch.mamba_din_bytes)?),
                Some(stream.alloc_zeros::<u8>(scratch.mamba_din_bytes)?),
            )
        } else {
            (None, None, None, None)
        };
        let (moe_router_logits, moe_topk_ids, moe_topk_weights, moe_expert_hidden, moe_shared_out) =
            if dims.has_moe {
                (
                    Some(stream.alloc_zeros::<u8>(scratch.moe_router_logits_bytes)?),
                    Some(stream.alloc_zeros::<u8>(scratch.moe_topk_bytes)?),
                    Some(stream.alloc_zeros::<u8>(scratch.moe_topk_bytes)?),
                    Some(stream.alloc_zeros::<u8>(scratch.moe_expert_hidden_bytes)?),
                    if dims.max_shared_inter > 0 {
                        Some(stream.alloc_zeros::<u8>(scratch.moe_shared_bytes)?)
                    } else {
                        None
                    },
                )
            } else {
                (None, None, None, None, None)
            };
        let tok_buf = if include_nvfp4_embed {
            Some(stream.alloc_zeros::<u32>(max_chunk)?)
        } else {
            None
        };

        let part_slots = MAX_ATTN_PART_SLOTS.max(max_chunk);
        let (part_o_len, part_ml_len) = if dims.has_nvfp4_kv {
            (
                part_slots * dims.max_n_q * dims.max_hd,
                part_slots * dims.max_n_q * 2,
            )
        } else {
            (1, 1)
        };

        let (act_q_u8_len, act_q_sc_len, act_q_outer_len) = if use_w4a4 {
            let max_k = (5 * h).max(dims.max_inter);
            (
                (max_chunk * (max_k / 2)).max(if prefill_prec == PrefillPrecision::W4a8 {
                    max_chunk * dims.max_inter.max(h)
                } else {
                    0
                }),
                max_chunk * (max_k / 16),
                max_chunk,
            )
        } else {
            match prefill_prec {
                PrefillPrecision::W4a4 => {
                    let max_k = dims.max_inter.max(h);
                    (max_chunk * (max_k / 2), max_chunk * (max_k / 16), max_chunk)
                }
                PrefillPrecision::W4a8 => (max_chunk * dims.max_inter.max(h), 1, max_chunk),
                PrefillPrecision::W4a16 => (1, 1, 1),
            }
        };

        let max_df_blk = dflash.as_ref().map_or(16, |d| d.cfg.block_size.max(16));
        let max_df_slots = max_df_blk.saturating_sub(1).max(1);
        let max_df_cand = dflash.as_ref().map_or(16, |d| d.cfg.selector_top_k.max(16));
        let verify_scratch =
            DflashVerifyScratch::alloc(stream, max_df_blk, max_df_slots, max_df_cand)?;

        let tp_graph_ok = tp_comm.as_ref().is_none_or(|(_, c)| c.is_p2p());
        let can_cuda_graph = tp_graph_ok
            && (!stage.has_lm_head || matches!(lm_head, Some(LinearWeight::Nvfp4(_))))
            && kernels.qk_norm_rope_kv_bf16_batched.is_some()
            && kernels.gqa_attn_bf16_batched.is_some()
            && (!dims.has_nvfp4_kv
                || (kernels.qk_norm_kv_nvfp4_batched.is_some()
                    && kernels.gqa_attn_nvfp4_splitk_batched.is_some()
                    && kernels.gqa_attn_splitk_reduce.is_some()))
            && spec.layers[stage.start_layer..stage.end_layer]
                .iter()
                .all(|lspec| {
                    let MixerSpec::GqaAttn {
                        n_q,
                        n_kv,
                        head_dim,
                        ref pos_enc,
                        qk_norm,
                        ..
                    } = lspec.mixer
                    else {
                        return false;
                    };
                    if !matches!(lspec.ffn, Some(FfnSpec::DenseSwiGlu { .. })) {
                        return false;
                    }
                    let full_rope = matches!(
                        *pos_enc,
                        PosEncSpec::Rope {
                            partial_rotary_factor,
                            ..
                        } if (partial_rotary_factor - 1.0).abs() < 1e-6
                    );
                    head_dim == 128
                        && (n_q / n_kv) <= 16
                        && matches!(qk_norm, QkNormSpec::Weightless { .. })
                        && (matches!(pos_enc, PosEncSpec::None) || full_rope)
                });

        let tp_note = if tp.is_sharded() {
            let mode = if tp_comm.as_ref().is_some_and(|(_, c)| c.is_p2p()) {
                "P2P"
            } else {
                "HostPinned"
            };
            format!("tp={}/{} ({mode}), ", tp.rank, tp.world_size)
        } else {
            String::new()
        };
        eprintln!(
            "[generic-cuda] loaded {} on GPU {} ({tp_note}layers {}..{}/{}, {} canonical laminar_* kernels, kv={:?} {:.2} GiB, {:.2} GiB VRAM weights, {:.1} MiB host embed, prefill={:?}, graph={}) in {:.2}s",
            spec.arch_name,
            gpu.ordinal(),
            stage.start_layer,
            stage.end_layer,
            stage.total_layers,
            kernel_count,
            effective_kv_mode,
            kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            embed_host_bytes as f64 / (1024.0 * 1024.0),
            prefill_prec,
            can_cuda_graph && !no_cuda_graph,
            t0.elapsed().as_secs_f64(),
        );

        let logits_f32_len = if stage.has_lm_head {
            logit_rows * spec.vocab
        } else {
            1
        };

        Ok(Self {
            embed_staging: vec![0u8; scratch.hidden_bytes],
            tok_buf,
            residual: stream.alloc_zeros::<u8>(scratch.hidden_bytes)?,
            normed: stream.alloc_zeros::<u8>(scratch.hidden_bytes)?,
            q_buf: stream.alloc_zeros::<u8>(scratch.q_bytes)?,
            k_buf: stream.alloc_zeros::<u8>(scratch.kv_bytes)?,
            v_buf: stream.alloc_zeros::<u8>(scratch.kv_bytes)?,
            gate_buf: stream.alloc_zeros::<u8>(scratch.q_bytes)?,
            attn_out: stream.alloc_zeros::<u8>(scratch.q_bytes)?,
            sub_out: stream.alloc_zeros::<u8>(scratch.hidden_bytes)?,
            mlp_gate_buf,
            mlp_up_buf,
            mlp_act: stream.alloc_zeros::<u8>(scratch.mlp_act_bytes)?,
            mamba_proj_buf,
            mamba_conv_out,
            mamba_ssm_out,
            mamba_norm_out,
            moe_router_logits,
            moe_topk_ids,
            moe_topk_weights,
            moe_expert_hidden,
            moe_shared_out,
            moe_latent_in: dims
                .max_moe_latent
                .gt(&0)
                .then(|| stream.alloc_zeros::<u8>(scratch.moe_latent_bytes))
                .transpose()?,
            moe_latent_out: dims
                .max_moe_latent
                .gt(&0)
                .then(|| stream.alloc_zeros::<u8>(scratch.moe_latent_bytes))
                .transpose()?,
            wide_streams: dims
                .has_wide_residual
                .then(|| stream.alloc_zeros::<u8>(scratch.wide_streams_bytes))
                .transpose()?,
            wide_normed2: dims
                .has_wide_residual
                .then(|| stream.alloc_zeros::<u8>(scratch.wide_normed2_bytes))
                .transpose()?,
            gdp_qkv_buf: (dims.has_gdp || dims.has_dsa)
                .then(|| stream.alloc_zeros::<u8>(scratch.gdp_qkv_bytes))
                .transpose()?,
            gdp_db_buf: dims
                .has_gdp
                .then(|| stream.alloc_zeros::<u8>(scratch.gdp_db_bytes))
                .transpose()?,
            mixer_tmp: (dims.has_gdp || dims.has_dsa)
                .then(|| stream.alloc_zeros::<u8>(scratch.mixer_tmp_bytes))
                .transpose()?,
            dsa_idx_q_norm: dims
                .has_dsa
                .then(|| stream.alloc_zeros::<u8>(scratch.dsa_idx_q_norm_bytes))
                .transpose()?,
            dsa_idx_q: dims
                .has_dsa
                .then(|| stream.alloc_zeros::<u8>(scratch.dsa_idx_q_bytes))
                .transpose()?,
            dsa_idx_kw: dims
                .has_dsa
                .then(|| stream.alloc_zeros::<u8>(scratch.dsa_idx_kw_bytes))
                .transpose()?,
            dsa_idx_scores: dims
                .has_dsa
                .then(|| stream.alloc_zeros::<u8>((max_chunk * sizing.capacity * 4).max(16)))
                .transpose()?,
            dsa_topk: dims
                .has_dsa
                .then(|| stream.alloc_zeros::<u8>(scratch.dsa_topk_bytes))
                .transpose()?,
            part_o: stream.alloc_zeros::<f32>(part_o_len)?,
            part_ml: stream.alloc_zeros::<f32>(part_ml_len)?,
            logits_bf16,
            logits_f32: stream.alloc_zeros::<f32>(logits_f32_len)?,
            argmax_ids: stream.alloc_zeros::<u32>(logit_rows)?,
            act_q_u8: stream.alloc_zeros::<u8>(act_q_u8_len)?,
            act_q_sc: stream.alloc_zeros::<u8>(act_q_sc_len)?,
            act_q_outer: stream.alloc_zeros::<f32>(act_q_outer_len)?,
            verify_scratch,
            batch_pos_ids: stream.alloc_zeros::<u32>(logit_rows)?,
            batch_slot_offsets: stream.alloc_zeros::<u32>(logit_rows)?,
            host_logits_f32: if stage.has_lm_head {
                vec![0.0_f32; logit_rows * spec.vocab]
            } else {
                Vec::new()
            },
            host_argmax_ids: vec![0u32; logit_rows],
            host_logits_valid: false,
            use_w4a4,
            prefill_prec,
            lm_head_w4a4,
            can_cuda_graph,
            no_cuda_graph,
            decode_graphs: GraphCache::default(),
            tp_comm,
            dflash,
            vision: None,
            lora,
            lora_token_mask: None,
            gpu,
            spec,
            stage,
            mg_cfg,
            kernels,
            ml5,
            embed_tokens,
            layers,
            final_norm,
            final_read_logit,
            lm_head,
            target_weight_bytes,
            total_weight_bytes,
            kv_mode: effective_kv_mode,
            capacity: sizing.capacity,
            swa_ring_cap: sizing.swa_ring_cap,
            swa_slot_bytes: sizing.swa_slot_bytes,
            kv_caches,
        })
    }

    /// Commits `slot`'s tap backlog, if it has one, into its drafter KV rings.
    fn flush_dflash_backlog(&mut self, slot: usize) -> Result<()> {
        match self.dflash.as_mut().and_then(|df| df.take_backlog(slot)) {
            Some((pos0, n_toks)) => self.commit_dflash_taps(true, slot, pos0, n_toks),
            None => Ok(()),
        }
    }

    fn commit_dflash_taps(
        &mut self,
        from_backlog: bool,
        slot: usize,
        pos0: usize,
        n_toks: usize,
    ) -> Result<()> {
        let Some(df) = self.dflash.as_mut() else {
            return Ok(());
        };
        let df_kernels = self
            .kernels
            .dflash
            .as_ref()
            .context("DFlash-2 CUDA kernels not loaded")?;
        let stream = self.gpu.stream();
        // Target scratch buffers (`residual`, `normed`, `q_buf`, `gate_buf`) are dead here and
        // reused for `ctx_hidden`, `fc` output, `ctx_k_tmp`, and `ctx_v_tmp`.
        df.commit_context(
            stream,
            &self.kernels,
            df_kernels,
            self.residual.device_ptr(stream).0,
            self.normed.device_ptr(stream).0,
            self.q_buf.device_ptr(stream).0,
            self.gate_buf.device_ptr(stream).0,
            self.use_w4a4,
            &self.act_q_u8,
            &self.act_q_sc,
            &self.act_q_outer,
            from_backlog,
            slot,
            pos0,
            n_toks,
        )
    }

    fn actual_allocated_vram_bytes(&self) -> usize {
        self.total_weight_bytes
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
            + self.mlp_gate_buf.as_ref().map_or(0, CudaSlice::len)
            + self.mlp_up_buf.as_ref().map_or(0, CudaSlice::len)
            + self.mlp_act.len()
            + self.mamba_proj_buf.as_ref().map_or(0, CudaSlice::len)
            + self.mamba_conv_out.as_ref().map_or(0, CudaSlice::len)
            + self.mamba_ssm_out.as_ref().map_or(0, CudaSlice::len)
            + self.mamba_norm_out.as_ref().map_or(0, CudaSlice::len)
            + self.moe_router_logits.as_ref().map_or(0, CudaSlice::len)
            + self.moe_topk_ids.as_ref().map_or(0, CudaSlice::len)
            + self.moe_topk_weights.as_ref().map_or(0, CudaSlice::len)
            + self.moe_expert_hidden.as_ref().map_or(0, CudaSlice::len)
            + self.moe_shared_out.as_ref().map_or(0, CudaSlice::len)
            + self.part_o.len() * 4
            + self.part_ml.len() * 4
            + self.logits_bf16.as_ref().map_or(0, CudaSlice::len)
            + self.logits_f32.len() * 4
            + self.argmax_ids.len() * 4
            + self.act_q_u8.len()
            + self.act_q_sc.len()
            + self.act_q_outer.len() * 4
            + self.verify_scratch.byte_len()
            + self.batch_pos_ids.len() * 4
            + self.batch_slot_offsets.len() * 4
            + self.tok_buf.as_ref().map_or(0, |b| b.len() * 4)
    }

    fn upload_embeddings(&mut self, tokens: &[u32]) -> Result<()> {
        let n_toks = tokens.len();
        let h = self.spec.hidden;
        let stream = self.gpu.stream();
        let embed = self
            .embed_tokens
            .as_ref()
            .context("StageInput::Tokens sent to a CUDA stage without embed_tokens")?;
        match embed {
            CudaEmbedTable::Host(host_embed) => {
                let emb_bytes = n_toks * h * 2;
                host_embed.gather_rows_to_bf16_bytes(
                    tokens,
                    self.spec.embed.norm,
                    self.spec.embed.scale,
                    &mut self.embed_staging[..emb_bytes],
                )?;
                stream.memcpy_htod(
                    &self.embed_staging[..emb_bytes],
                    &mut self.residual.slice_mut(0..emb_bytes),
                )?;
            }
            CudaEmbedTable::GpuNvfp4(emb) => {
                let func = self
                    .kernels
                    .embed_nvfp4
                    .as_ref()
                    .context("laminar_embed_nvfp4_bf16 compiled for GPU NVFP4 embed")?;
                let tok_buf = self
                    .tok_buf
                    .as_mut()
                    .context("tok_buf allocated for GPU NVFP4 embed")?;
                stream.memcpy_htod(tokens, &mut tok_buf.slice_mut(0..n_toks))?;
                let (apply_norm, eps) = self
                    .spec
                    .embed
                    .norm
                    .map_or((false, self.spec.final_norm.eps), |n| (true, n.eps));
                launch_embed_nvfp4(
                    stream,
                    func,
                    tok_buf.device_ptr(stream).0,
                    emb,
                    self.residual.device_ptr(stream).0,
                    eps,
                    h,
                    n_toks,
                    apply_norm,
                )?;
            }
        }
        Ok(())
    }

    fn upload_stage_input(&mut self, input: StageInput<'_>, n_toks: usize) -> Result<()> {
        match input {
            StageInput::Tokens(tokens) => {
                ensure!(
                    tokens.len() == n_toks,
                    "StageInput::Tokens len {} != n_toks {n_toks}",
                    tokens.len()
                );
                self.upload_embeddings(tokens)
            }
            StageInput::HiddenBf16(hidden) => {
                let expected = n_toks * self.spec.hidden * 2;
                ensure!(
                    hidden.len() == expected,
                    "StageInput::HiddenBf16 byte len {} != expected {expected}",
                    hidden.len()
                );
                self.gpu
                    .stream()
                    .memcpy_htod(hidden, &mut self.residual.slice_mut(0..expected))?;
                Ok(())
            }
        }
    }

    /// Performs an in-place tensor-parallel BF16 AllReduce across all TP ranks on
    /// `self.sub_out[..n_toks * hidden]`. Zero-cost no-op when `self.tp_comm` is `None`.
    #[inline]
    fn maybe_tp_all_reduce_sub_out(&mut self, n_toks: usize) -> Result<()> {
        if let Some((rank, comm)) = &self.tp_comm {
            let stream = self.gpu.stream();
            let n_elems = n_toks * self.spec.hidden;
            comm.all_reduce_bf16_in_place(*rank, stream, &mut self.sub_out, n_elems)?;
        }
        Ok(())
    }

    /// Checks whether this forward call can execute via a persistent CUDA graph, returning the
    /// graph cache key plus stack-resident `pos_ids` and `slot_offsets` arrays.
    fn try_plan_decode_graph(
        &self,
        n_toks: usize,
        kv_mode: DecoderKvAddressing<'_>,
        run_argmax: bool,
    ) -> Option<(
        DecodeGraphKey,
        [u32; MAX_DECODER_LOGIT_ROWS],
        [u32; MAX_DECODER_LOGIT_ROWS],
    )> {
        if !self.can_cuda_graph
            || self.lora_token_mask.is_some()
            || self.tp_comm.as_ref().is_some_and(|(_, c)| !c.is_p2p())
            || n_toks == 0
            || n_toks > MAX_DECODER_LOGIT_ROWS
        {
            return None;
        }
        let mut pos_host = [0u32; MAX_DECODER_LOGIT_ROWS];
        let mut off_host = [0u32; MAX_DECODER_LOGIT_ROWS];

        match kv_mode {
            DecoderKvAddressing::SingleSlot {
                slot: 0,
                pos0,
                global_base,
                ..
            } => {
                if self.kv_mode == DecoderKvMode::Bf16 && global_base != 0 {
                    return None;
                }
                for i in 0..n_toks {
                    pos_host[i] = (pos0 + i) as u32;
                    off_host[i] = global_base as u32;
                }
                let n_splits_global = match self.kv_mode {
                    DecoderKvMode::Nvfp4 => choose_attn_splits(pos0 + n_toks, n_toks),
                    DecoderKvMode::Bf16 => 0,
                };
                Some((
                    DecodeGraphKey {
                        batch: n_toks,
                        single_slot_kv: true,
                        first_slot: 0,
                        n_splits_global,
                        capture_taps: self.dflash.is_some(),
                        run_argmax,
                    },
                    pos_host,
                    off_host,
                ))
            }
            DecoderKvAddressing::BatchedSlots {
                slots,
                positions,
                global_bases,
                ..
            } => {
                let first_slot = first_of_slot_run(slots)?;
                if slots.len() != n_toks {
                    return None;
                }
                if self.kv_mode == DecoderKvMode::Bf16 && (n_toks != 1 || global_bases[0] != 0) {
                    return None;
                }
                let mut max_seq_end = 1usize;
                for i in 0..n_toks {
                    pos_host[i] = positions[i] as u32;
                    off_host[i] = global_bases[i] as u32;
                    max_seq_end = max_seq_end.max(positions[i] + 1);
                }
                let n_splits_global = match self.kv_mode {
                    DecoderKvMode::Nvfp4 => choose_attn_splits(max_seq_end, n_toks),
                    DecoderKvMode::Bf16 => 0,
                };
                Some((
                    DecodeGraphKey {
                        batch: n_toks,
                        single_slot_kv: n_toks == 1,
                        first_slot,
                        n_splits_global,
                        capture_taps: self.dflash.is_some(),
                        run_argmax,
                    },
                    pos_host,
                    off_host,
                ))
            }
            DecoderKvAddressing::SingleSlot { .. } => None,
        }
    }

    /// Enqueues the full decoder decode/verify body + final RMSNorm + LM head + optional argmax
    /// into the active CUDA stream for persistent CUDA graph capture.
    fn enqueue_decode_graph_body(&mut self, key: DecodeGraphKey) -> Result<()> {
        let n_toks = key.batch;
        let h = self.spec.hidden;
        let w4a4_on = self.use_w4a4 && n_toks > 1 && self.kernels.w4a4.is_some();
        let mut pre_normed_ready = false;

        for local_l in 0..self.layers.len() {
            let global_l = self.stage.start_layer + local_l;
            if key.capture_taps
                && let Some(df) = self.dflash.as_ref()
            {
                let stream = self.gpu.stream();
                let res_ptr = self.residual.device_ptr(stream).0;
                df.capture_tap_2d(stream, global_l, res_ptr, h, n_toks)?;
            }

            let pre_mixer = self.spec.layers[global_l]
                .pre_mixer_norm
                .unwrap_or(self.spec.final_norm);
            let g = AttnGeom::from_mixer(&self.spec.layers[global_l].mixer);
            let kv_w = g.n_kv * g.head_dim;

            if !pre_normed_ready {
                let stream = self.gpu.stream();
                let input_norm = self.layers[local_l]
                    .input_norm
                    .as_ref()
                    .context("GQA layer requires input_norm")?;
                launch_rmsnorm(
                    stream,
                    &self.kernels.rmsnorm_bf16,
                    self.residual.device_ptr(stream).0,
                    input_norm.device_ptr(stream).0,
                    self.normed.device_ptr(stream).0,
                    pre_mixer.eps,
                    h as u32,
                    n_toks as u32,
                    norm_plus_one_flag(pre_mixer.kind),
                )?;
            }

            {
                let GenericMixerWeights::GqaAttn(ref attn) = self.layers[local_l].mixer else {
                    unreachable!("can_cuda_graph guarantees GQA attention");
                };
                self.launch_qkv_projections(global_l, attn, n_toks, w4a4_on, false, false)?;
            }
            self.launch_layer_kv_attn_graph(local_l, g, key, kv_w)?;
            {
                let stream = self.gpu.stream();
                let GenericMixerWeights::GqaAttn(ref attn) = self.layers[local_l].mixer else {
                    unreachable!("can_cuda_graph guarantees GQA attention");
                };
                self.launch_single_linear(
                    self.attn_out.device_ptr(stream).0,
                    &attn.o_proj,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                    w4a4_on,
                    false,
                    false,
                )?;
                self.launch_lora_module(
                    global_l,
                    &LoraTargetModule::OProj,
                    self.attn_out.device_ptr(stream).0,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            }
            self.maybe_tp_all_reduce_sub_out(n_toks)?;
            self.launch_post_attn_and_pre_ffn_norm(local_l, n_toks)?;

            let Some(&FfnSpec::DenseSwiGlu { intermediate_size }) =
                self.spec.layers[global_l].ffn.as_ref()
            else {
                unreachable!("validated dense SwiGLU");
            };
            {
                let Some(GenericFfnWeights::Dense(ref ffn)) = self.layers[local_l].ffn else {
                    unreachable!("validated dense FFN weights");
                };
                self.launch_mlp_projections(
                    global_l,
                    ffn,
                    intermediate_size,
                    false,
                    n_toks,
                    w4a4_on,
                    false,
                    false,
                )?;
            }
            self.maybe_tp_all_reduce_sub_out(n_toks)?;
            pre_normed_ready = self.launch_post_ffn_and_next_norm(local_l, n_toks)?;
        }

        if self.stage.has_lm_head {
            self.enqueue_decode_graph_tail(n_toks, key.run_argmax)?;
        }
        Ok(())
    }

    fn enqueue_decode_graph_tail(&self, n_toks: usize, run_argmax: bool) -> Result<()> {
        let stream = self.gpu.stream();
        let final_norm = self
            .final_norm
            .as_ref()
            .context("CUDA tail stage missing final_norm")?;
        launch_rmsnorm(
            stream,
            &self.kernels.rmsnorm_bf16,
            self.residual.device_ptr(stream).0,
            final_norm.device_ptr(stream).0,
            self.normed.device_ptr(stream).0,
            self.spec.final_norm.eps,
            self.spec.hidden as u32,
            n_toks as u32,
            norm_plus_one_flag(self.spec.final_norm.kind),
        )?;
        let Some(LinearWeight::Nvfp4(lm)) = self.lm_head.as_ref() else {
            unreachable!("can_cuda_graph guarantees NVFP4 lm_head");
        };
        self.launch_nvfp4_lm_head(lm, n_toks, run_argmax)
    }

    fn launch_post_attn_and_pre_ffn_norm(&self, local_l: usize, n_toks: usize) -> Result<()> {
        let stream = self.gpu.stream();
        let h = self.spec.hidden;
        let n_elems_h = (n_toks * h) as u32;
        let global_l = self.stage.start_layer + local_l;
        let lspec = &self.spec.layers[global_l];
        let lw = &self.layers[local_l];
        let has_ffn = lspec.ffn.is_some();
        let pre_ffn_spec = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
        let pre_ffn_w = lw.pre_ffn_norm.as_ref().or(lw.post_attn_norm.as_ref());

        if has_ffn
            && let (Some(post_attn), Some(post_attn_w), Some(pre_ffn_w_buf)) = (
                lspec.post_mixer_norm,
                lw.post_attn_norm.as_ref(),
                lw.pre_ffn_norm.as_ref(),
            )
            && is_plus_one_norm(post_attn.kind)
            && is_plus_one_norm(pre_ffn_spec.kind)
        {
            return launch_post_norm_add_rmsnorm(
                stream,
                &self.kernels.post_norm_add_rmsnorm,
                self.residual.device_ptr(stream).0,
                self.sub_out.device_ptr(stream).0,
                post_attn_w.device_ptr(stream).0,
                pre_ffn_w_buf.device_ptr(stream).0,
                self.normed.device_ptr(stream).0,
                post_attn.eps,
                pre_ffn_spec.eps,
                h as u32,
                n_toks as u32,
                1,
            );
        }
        if let (Some(post_attn), Some(post_attn_w)) =
            (lspec.post_mixer_norm, lw.post_attn_norm.as_ref())
        {
            launch_rmsnorm(
                stream,
                &self.kernels.rmsnorm_bf16,
                self.sub_out.device_ptr(stream).0,
                post_attn_w.device_ptr(stream).0,
                self.normed.device_ptr(stream).0,
                post_attn.eps,
                h as u32,
                n_toks as u32,
                norm_plus_one_flag(post_attn.kind),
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
        if has_ffn {
            let pre_ffn_w =
                pre_ffn_w.context("FFN layer requires pre_ffn_norm or post_attn_norm")?;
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
        }
        Ok(())
    }

    fn launch_post_ffn_and_next_norm(&self, local_l: usize, n_toks: usize) -> Result<bool> {
        let stream = self.gpu.stream();
        let h = self.spec.hidden;
        let n_elems_h = (n_toks * h) as u32;
        let global_l = self.stage.start_layer + local_l;
        let lspec = &self.spec.layers[global_l];
        let lw = &self.layers[local_l];
        let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
        // Never fuse across pipeline stage boundaries: only fuse when `local_l + 1 < self.layers.len()`.
        let has_next_mixer_norm =
            local_l + 1 < self.layers.len() && self.layers[local_l + 1].input_norm.is_some();
        let next_pre_mixer = has_next_mixer_norm.then(|| {
            self.spec.layers[global_l + 1]
                .pre_mixer_norm
                .unwrap_or(self.spec.final_norm)
        });
        if let (Some(post_ffn), Some(post_ffn_w)) = (lspec.post_ffn_norm, lw.post_ffn_norm.as_ref())
            && is_plus_one_norm(post_ffn.kind)
            && next_pre_mixer.is_none_or(|n| is_plus_one_norm(n.kind))
        {
            let next_w = if let Some(nw) = self
                .layers
                .get(local_l + 1)
                .and_then(|x| x.input_norm.as_ref())
            {
                nw.device_ptr(stream).0
            } else {
                post_ffn_w.device_ptr(stream).0
            };
            let next_eps = next_pre_mixer.map_or(pre_mixer.eps, |n| n.eps);
            launch_post_norm_add_rmsnorm(
                stream,
                &self.kernels.post_norm_add_rmsnorm,
                self.residual.device_ptr(stream).0,
                self.sub_out.device_ptr(stream).0,
                post_ffn_w.device_ptr(stream).0,
                next_w,
                self.normed.device_ptr(stream).0,
                post_ffn.eps,
                next_eps,
                h as u32,
                n_toks as u32,
                u32::from(has_next_mixer_norm),
            )?;
            return Ok(has_next_mixer_norm);
        }
        if let (Some(post_ffn), Some(post_ffn_w)) = (lspec.post_ffn_norm, lw.post_ffn_norm.as_ref())
        {
            launch_rmsnorm(
                stream,
                &self.kernels.rmsnorm_bf16,
                self.sub_out.device_ptr(stream).0,
                post_ffn_w.device_ptr(stream).0,
                self.normed.device_ptr(stream).0,
                post_ffn.eps,
                h as u32,
                n_toks as u32,
                norm_plus_one_flag(post_ffn.kind),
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
        Ok(false)
    }

    fn launch_nvfp4_lm_head(
        &self,
        lm: &Nvfp4Linear<CudaSlice<u8>>,
        rows: usize,
        run_argmax: bool,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        let h = self.spec.hidden;
        let vocab = self.spec.vocab;
        if rows > 1
            && self.lm_head_w4a4
            && let Some(w4a4) = self.kernels.w4a4.as_ref()
        {
            let aq_u8 = self.act_q_u8.device_ptr(stream).0;
            let aq_sc = self.act_q_sc.device_ptr(stream).0;
            let aq_out = self.act_q_outer.device_ptr(stream).0;
            launch_quant_act_nvfp4(
                stream,
                &w4a4.quant_act_nvfp4,
                self.normed.device_ptr(stream).0,
                aq_u8,
                aq_sc,
                aq_out,
                rows,
                h,
            )?;
            let mut a = KernelArgs::default();
            a.arg(aq_u8)
                .arg(aq_sc)
                .arg(aq_out)
                .arg(lm.w_u8.device_ptr(stream).0)
                .arg(lm.sc_u8.device_ptr(stream).0)
                .arg(self.logits_f32.device_ptr(stream).0)
                .arg(lm.gs2)
                .arg(self.spec.lm_head.output_multiplier)
                .arg(self.spec.lm_head.logit_softcap.unwrap_or(0.0))
                .arg(rows as u32)
                .arg(vocab as u32)
                .arg(h as u32);
            // SAFETY: matches `laminar_lm_head_nvfp4_w4a4_f32`.
            unsafe {
                a.launch(
                    stream,
                    &w4a4.lm_head_nvfp4_w4a4,
                    lcfg(
                        ((vocab as u32).div_ceil(32), (rows as u32).div_ceil(16), 1),
                        (128, 1, 1),
                    ),
                )?;
            }
        } else {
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
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "batched BF16 QK+GQA attention ABI"
    )]
    fn launch_batched_bf16_attn(
        &self,
        kv_k: &CudaSlice<u8>,
        kv_v: &CudaSlice<u8>,
        g: AttnGeom,
        batch: u32,
        window: u32,
        kv_cap: u32,
        is_ring: u32,
        slot_kv_stride: u32,
        kv_offset: usize,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        let keys_ptr = kv_k.device_ptr(stream).0 + kv_offset as u64;
        let values_ptr = kv_v.device_ptr(stream).0 + kv_offset as u64;
        let qk_fn = self
            .kernels
            .qk_norm_rope_kv_bf16_batched
            .as_ref()
            .context("laminar_qk_norm_rope_kv_append_bf16_batched required")?;
        let attn_fn = self
            .kernels
            .gqa_attn_bf16_batched
            .as_ref()
            .context("laminar_gqa_attn_bf16_batched required")?;
        let q_ptr = self.q_buf.device_ptr(stream).0;
        let pos_ptr = self.batch_pos_ids.device_ptr(stream).0;
        let eps = g.weightless_eps(self.spec.final_norm.eps);

        let mut a = KernelArgs::default();
        a.arg(q_ptr)
            .arg(self.k_buf.device_ptr(stream).0)
            .arg(self.v_buf.device_ptr(stream).0)
            .arg(keys_ptr)
            .arg(values_ptr)
            .arg(pos_ptr)
            .arg(batch)
            .arg(g.n_q as u32)
            .arg(g.n_kv as u32)
            .arg(g.head_dim as u32)
            .arg(eps)
            .arg(g.rope_theta)
            .arg(g.use_rope)
            .arg(kv_cap)
            .arg(is_ring)
            .arg(slot_kv_stride);
        // SAFETY: matches `laminar_qk_norm_rope_kv_append_bf16_batched`.
        unsafe {
            a.launch(
                stream,
                qk_fn,
                lcfg(((g.n_q + g.n_kv) as u32, batch, 1), (64, 1, 1)),
            )?;
        }
        let mut b = KernelArgs::default();
        b.arg(q_ptr)
            .arg(keys_ptr)
            .arg(values_ptr)
            .arg(self.gate_buf.device_ptr(stream).0)
            .arg(self.attn_out.device_ptr(stream).0)
            .arg(pos_ptr)
            .arg(batch)
            .arg(g.n_q as u32)
            .arg(g.n_kv as u32)
            .arg(g.head_dim as u32)
            .arg(g.scale)
            .arg(window)
            .arg(kv_cap)
            .arg(is_ring)
            .arg(u32::from(g.output_gate))
            .arg(slot_kv_stride);
        // SAFETY: matches `laminar_gqa_attn_bf16_batched`.
        unsafe {
            b.launch(
                stream,
                attn_fn,
                lcfg((g.n_kv as u32, batch, 1), (128, 1, 1)),
            )
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "batched NVFP4 Split-K attention ABI"
    )]
    fn launch_batched_global_nvfp4_attn(
        &self,
        k_u8: &CudaSlice<u8>,
        k_sc: &CudaSlice<u8>,
        v_u8: &CudaSlice<u8>,
        v_sc: &CudaSlice<u8>,
        g: AttnGeom,
        batch: u32,
        n_splits: u32,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        let qk_fn = self
            .kernels
            .qk_norm_kv_nvfp4_batched
            .as_ref()
            .context("laminar_qk_norm_kv_append_nvfp4_batched required")?;
        let attn_fn = self
            .kernels
            .gqa_attn_nvfp4_splitk_batched
            .as_ref()
            .context("laminar_gqa_attn_nvfp4_splitk_batched required")?;
        let reduce_fn = self
            .kernels
            .gqa_attn_splitk_reduce
            .as_ref()
            .context("laminar_gqa_attn_splitk_reduce required")?;
        let q_ptr = self.q_buf.device_ptr(stream).0;
        let pos_ptr = self.batch_pos_ids.device_ptr(stream).0;
        let off_ptr = self.batch_slot_offsets.device_ptr(stream).0;
        let eps = g.weightless_eps(self.spec.final_norm.eps);

        let mut a = KernelArgs::default();
        a.arg(q_ptr)
            .arg(self.k_buf.device_ptr(stream).0)
            .arg(self.v_buf.device_ptr(stream).0)
            .arg(k_u8.device_ptr(stream).0)
            .arg(k_sc.device_ptr(stream).0)
            .arg(v_u8.device_ptr(stream).0)
            .arg(v_sc.device_ptr(stream).0)
            .arg(pos_ptr)
            .arg(off_ptr)
            .arg(batch)
            .arg(g.n_q as u32)
            .arg(g.n_kv as u32)
            .arg(g.head_dim as u32)
            .arg(eps);
        // SAFETY: matches `laminar_qk_norm_kv_append_nvfp4_batched`.
        unsafe {
            a.launch(
                stream,
                qk_fn,
                lcfg(((g.n_q + g.n_kv) as u32, batch, 1), (128, 1, 1)),
            )?;
        }
        let mut b = KernelArgs::default();
        b.arg(q_ptr)
            .arg(k_u8.device_ptr(stream).0)
            .arg(k_sc.device_ptr(stream).0)
            .arg(v_u8.device_ptr(stream).0)
            .arg(v_sc.device_ptr(stream).0)
            .arg(self.part_o.device_ptr(stream).0)
            .arg(self.part_ml.device_ptr(stream).0)
            .arg(pos_ptr)
            .arg(off_ptr)
            .arg(batch)
            .arg(g.n_q as u32)
            .arg(g.n_kv as u32)
            .arg(g.head_dim as u32)
            .arg(g.scale)
            .arg(n_splits);
        // SAFETY: matches `laminar_gqa_attn_nvfp4_splitk_batched`.
        unsafe {
            b.launch(
                stream,
                attn_fn,
                lcfg((g.n_kv as u32, batch, n_splits), (128, 1, 1)),
            )?;
        }
        let mut r = KernelArgs::default();
        r.arg(self.part_o.device_ptr(stream).0)
            .arg(self.part_ml.device_ptr(stream).0)
            .arg(self.gate_buf.device_ptr(stream).0)
            .arg(self.attn_out.device_ptr(stream).0)
            .arg(batch)
            .arg(g.n_q as u32)
            .arg(g.head_dim as u32)
            .arg(n_splits)
            .arg(u32::from(g.output_gate));
        // SAFETY: matches `laminar_gqa_attn_splitk_reduce`.
        unsafe {
            r.launch(
                stream,
                reduce_fn,
                lcfg((g.n_q as u32, batch, 1), (128, 1, 1)),
            )
        }
    }

    fn launch_layer_kv_attn_graph(
        &self,
        layer: usize,
        g: AttnGeom,
        key: DecodeGraphKey,
        kv_w: usize,
    ) -> Result<()> {
        let batch = key.batch as u32;
        match &self.kv_caches[layer] {
            LayerKvCache::SwaBf16 { k, v } => {
                let slot_len = self.swa_ring_cap * kv_w;
                let stride = if key.single_slot_kv { 0 } else { slot_len };
                self.launch_batched_bf16_attn(
                    k,
                    v,
                    g,
                    batch,
                    g.window as u32,
                    self.swa_ring_cap as u32,
                    1,
                    stride as u32,
                    key.first_slot * slot_len * 2,
                )
            }
            LayerKvCache::GlobalBf16 { k, v } => {
                // Only reached when `single_slot_kv && global_base == 0`; `is_ring = 0` ignores `kv_cap`.
                self.launch_batched_bf16_attn(k, v, g, batch, 0, 1, 0, 0, 0)
            }
            LayerKvCache::GlobalNvfp4 {
                k_u8,
                k_sc,
                v_u8,
                v_sc,
            } => self.launch_batched_global_nvfp4_attn(
                k_u8,
                k_sc,
                v_u8,
                v_sc,
                g,
                batch,
                key.n_splits_global,
            ),
            LayerKvCache::None
            | LayerKvCache::Mamba2State { .. }
            | LayerKvCache::GdpState { .. }
            | LayerKvCache::DsaBf16 { .. } => {
                unreachable!("CUDA graph only runs on GQA layers")
            }
        }
    }

    fn launch_lora_module(
        &self,
        global_l: usize,
        module: &LoraTargetModule,
        input_ptr: u64,
        output_ptr: u64,
        n_toks: usize,
    ) -> Result<()> {
        let Some(lora) = self.lora.as_ref() else {
            return Ok(());
        };
        let Some(pair) = lora.pairs.get(&(global_l, module.clone())) else {
            return Ok(());
        };
        if n_toks == 0 || pair.scale == 0.0 {
            return Ok(());
        }
        let runs = active_mask_runs(n_toks, self.lora_token_mask.as_deref());
        if runs.is_empty() {
            return Ok(());
        }
        let gemm = self
            .kernels
            .gemm_bf16
            .as_ref()
            .context("laminar_gemm_bf16 kernel required for CUDA LoRA")?;
        let stream = self.gpu.stream();
        let mid_ptr = lora.mid.device_ptr(stream).0;
        let delta_ptr = lora.delta.device_ptr(stream).0;
        launch_bf16_gemm(
            stream,
            gemm,
            input_ptr,
            pair.a.device_ptr(stream).0,
            mid_ptr,
            n_toks,
            pair.padded_rank,
            pair.in_features,
        )?;
        launch_bf16_gemm(
            stream,
            gemm,
            mid_ptr,
            pair.b_scaled.device_ptr(stream).0,
            delta_ptr,
            n_toks,
            pair.out_features,
            pair.padded_rank,
        )?;
        for run in runs {
            let byte_off = (run.start * pair.out_features * 2) as u64;
            let n_elems = ((run.end - run.start) * pair.out_features) as u32;
            launch_add_inplace(
                stream,
                &self.kernels.add_inplace_bf16,
                output_ptr + byte_off,
                delta_ptr + byte_off,
                n_elems,
            )?;
        }
        Ok(())
    }

    fn launch_qkv_projections(
        &self,
        global_l: usize,
        attn: &GenericAttnWeights<CudaSlice<u8>>,
        n_toks: usize,
        w4a4_on: bool,
        w4a4_prefill_on: bool,
        w4a8_prefill_on: bool,
    ) -> Result<()> {
        self.launch_qkv_projections_base(attn, n_toks, w4a4_on, w4a4_prefill_on, w4a8_prefill_on)?;
        let stream = self.gpu.stream();
        let normed_ptr = self.normed.device_ptr(stream).0;
        self.launch_lora_module(
            global_l,
            &LoraTargetModule::QProj,
            normed_ptr,
            self.q_buf.device_ptr(stream).0,
            n_toks,
        )?;
        self.launch_lora_module(
            global_l,
            &LoraTargetModule::KProj,
            normed_ptr,
            self.k_buf.device_ptr(stream).0,
            n_toks,
        )?;
        self.launch_lora_module(
            global_l,
            &LoraTargetModule::VProj,
            normed_ptr,
            self.v_buf.device_ptr(stream).0,
            n_toks,
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches fused QKVG or unfused Q/K/V/G across W4A4, W4A8, W4A16, and BF16"
    )]
    fn launch_qkv_projections_base(
        &self,
        attn: &GenericAttnWeights<CudaSlice<u8>>,
        n_toks: usize,
        w4a4_on: bool,
        w4a4_prefill_on: bool,
        w4a8_prefill_on: bool,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        let h = self.spec.hidden;
        let aq_u8 = self.act_q_u8.device_ptr(stream).0;
        let aq_sc = self.act_q_sc.device_ptr(stream).0;
        let aq_out = self.act_q_outer.device_ptr(stream).0;

        if let (
            Some(nvfp4),
            LinearWeight::Nvfp4(qp),
            LinearWeight::Nvfp4(kp),
            LinearWeight::Nvfp4(vp),
            Some(LinearWeight::Nvfp4(gp)),
        ) = (
            self.kernels.nvfp4.as_ref(),
            &attn.q_proj,
            &attn.k_proj,
            &attn.v_proj,
            attn.attn_gate_proj.as_ref(),
        ) {
            if n_toks == 1 {
                return launch_nvfp4_qkvg_gemv(
                    stream,
                    nvfp4,
                    self.normed.device_ptr(stream).0,
                    qp,
                    kp,
                    vp,
                    gp,
                    self.q_buf.device_ptr(stream).0,
                    self.k_buf.device_ptr(stream).0,
                    self.v_buf.device_ptr(stream).0,
                    self.gate_buf.device_ptr(stream).0,
                );
            }
            if (w4a4_on || w4a4_prefill_on)
                && h.is_multiple_of(128)
                && let Some(w4a4) = self.kernels.w4a4.as_ref()
            {
                launch_quant_act_nvfp4(
                    stream,
                    &w4a4.quant_act_nvfp4,
                    self.normed.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    h,
                )?;
                return launch_nvfp4_w4a4_qkvg(
                    stream,
                    w4a4,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    qp,
                    kp,
                    vp,
                    gp,
                    self.q_buf.device_ptr(stream).0,
                    self.k_buf.device_ptr(stream).0,
                    self.v_buf.device_ptr(stream).0,
                    self.gate_buf.device_ptr(stream).0,
                    n_toks,
                );
            }
            if w4a8_prefill_on
                && h.is_multiple_of(64)
                && let Some(w4a8) = self.kernels.w4a8.as_ref()
            {
                launch_quant_act_fp8_e4m3(
                    stream,
                    &w4a8.quant_act_fp8_e4m3,
                    self.normed.device_ptr(stream).0,
                    aq_u8,
                    aq_out,
                    n_toks,
                    h,
                )?;
                return launch_nvfp4_w4a8_prefill_qkvg(
                    stream,
                    w4a8,
                    aq_u8,
                    aq_out,
                    qp,
                    kp,
                    vp,
                    gp,
                    self.q_buf.device_ptr(stream).0,
                    self.k_buf.device_ptr(stream).0,
                    self.v_buf.device_ptr(stream).0,
                    self.gate_buf.device_ptr(stream).0,
                    n_toks,
                );
            }
            return launch_nvfp4_qkvg(
                stream,
                nvfp4,
                self.normed.device_ptr(stream).0,
                qp,
                kp,
                vp,
                gp,
                self.q_buf.device_ptr(stream).0,
                self.k_buf.device_ptr(stream).0,
                self.v_buf.device_ptr(stream).0,
                self.gate_buf.device_ptr(stream).0,
                n_toks,
            );
        }

        // Generic unfused fallback (BF16 or ungated NVFP4).
        let normed_ptr = self.normed.device_ptr(stream).0;
        self.launch_single_linear(
            normed_ptr,
            &attn.q_proj,
            self.q_buf.device_ptr(stream).0,
            n_toks,
            w4a4_on,
            w4a4_prefill_on,
            w4a8_prefill_on,
        )?;
        self.launch_single_linear(
            normed_ptr,
            &attn.k_proj,
            self.k_buf.device_ptr(stream).0,
            n_toks,
            w4a4_on,
            w4a4_prefill_on,
            w4a8_prefill_on,
        )?;
        self.launch_single_linear(
            normed_ptr,
            &attn.v_proj,
            self.v_buf.device_ptr(stream).0,
            n_toks,
            w4a4_on,
            w4a4_prefill_on,
            w4a8_prefill_on,
        )?;
        if let Some(ref gp) = attn.attn_gate_proj {
            self.launch_single_linear(
                normed_ptr,
                gp,
                self.gate_buf.device_ptr(stream).0,
                n_toks,
                w4a4_on,
                w4a4_prefill_on,
                w4a8_prefill_on,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches single linear across W4A4, W4A8, W4A16 NVFP4, and BF16 kernels"
    )]
    fn launch_single_linear(
        &self,
        input: u64,
        weight: &LinearWeight<CudaSlice<u8>>,
        output: u64,
        n_toks: usize,
        w4a4_on: bool,
        w4a4_prefill_on: bool,
        w4a8_prefill_on: bool,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        let aq_u8 = self.act_q_u8.device_ptr(stream).0;
        let aq_sc = self.act_q_sc.device_ptr(stream).0;
        let aq_out = self.act_q_outer.device_ptr(stream).0;
        if let LinearWeight::Nvfp4(w) = weight {
            if (w4a4_on || w4a4_prefill_on)
                && w.in_dim.is_multiple_of(128)
                && let Some(w4a4) = self.kernels.w4a4.as_ref()
            {
                launch_quant_act_nvfp4(
                    stream,
                    &w4a4.quant_act_nvfp4,
                    input,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    w.in_dim,
                )?;
                return launch_nvfp4_w4a4_linear(
                    stream, w4a4, aq_u8, aq_sc, aq_out, w, output, n_toks,
                );
            }
            if w4a8_prefill_on
                && w.in_dim.is_multiple_of(64)
                && let Some(w4a8) = self.kernels.w4a8.as_ref()
            {
                launch_quant_act_fp8_e4m3(
                    stream,
                    &w4a8.quant_act_fp8_e4m3,
                    input,
                    aq_u8,
                    aq_out,
                    n_toks,
                    w.in_dim,
                )?;
                return launch_nvfp4_w4a8_prefill_linear(
                    stream, w4a8, aq_u8, aq_out, w, output, n_toks,
                );
            }
        }
        launch_linear(stream, &self.kernels, input, weight, output, n_toks)
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::fn_params_excessive_bools,
        reason = "dispatches SwiGLU and ReLU^2 dense MLPs across W4A4, W4A8, W4A16 NVFP4, and BF16 kernels"
    )]
    fn launch_mlp_projections(
        &self,
        global_l: usize,
        ffn: &GenericDenseFfnWeights<CudaSlice<u8>>,
        intermediate_size: usize,
        is_relu2: bool,
        n_toks: usize,
        w4a4_on: bool,
        w4a4_prefill_on: bool,
        w4a8_prefill_on: bool,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        let h = self.spec.hidden;
        let aq_u8 = self.act_q_u8.device_ptr(stream).0;
        let aq_sc = self.act_q_sc.device_ptr(stream).0;
        let aq_out = self.act_q_outer.device_ptr(stream).0;

        if is_relu2 {
            let up_buf = self
                .mlp_up_buf
                .as_ref()
                .context("mlp_up_buf allocated for DenseRelu2")?;
            self.launch_single_linear(
                self.normed.device_ptr(stream).0,
                &ffn.up,
                up_buf.device_ptr(stream).0,
                n_toks,
                w4a4_on,
                w4a4_prefill_on,
                w4a8_prefill_on,
            )?;
            self.launch_lora_module(
                global_l,
                &LoraTargetModule::UpProj,
                self.normed.device_ptr(stream).0,
                up_buf.device_ptr(stream).0,
                n_toks,
            )?;
            let n_inter = (n_toks * intermediate_size) as u32;
            let mut r2 = KernelArgs::default();
            r2.arg(up_buf.device_ptr(stream).0)
                .arg(self.mlp_act.device_ptr(stream).0)
                .arg(n_inter);
            // SAFETY: matches `laminar_relu2_bf16`.
            unsafe {
                r2.launch(
                    stream,
                    &self.kernels.relu2_bf16,
                    lcfg((n_inter.div_ceil(256), 1, 1), (256, 1, 1)),
                )?;
            }
            self.launch_single_linear(
                self.mlp_act.device_ptr(stream).0,
                &ffn.down,
                self.sub_out.device_ptr(stream).0,
                n_toks,
                w4a4_on,
                w4a4_prefill_on,
                w4a8_prefill_on,
            )?;
            return self.launch_lora_module(
                global_l,
                &LoraTargetModule::DownProj,
                self.mlp_act.device_ptr(stream).0,
                self.sub_out.device_ptr(stream).0,
                n_toks,
            );
        }

        let has_gate_or_up_lora = self.lora.as_ref().is_some_and(|la| {
            la.has_module(global_l, &LoraTargetModule::GateProj)
                || la.has_module(global_l, &LoraTargetModule::UpProj)
        });
        if !has_gate_or_up_lora
            && let (
                Some(nvfp4),
                Some(LinearWeight::Nvfp4(gp)),
                LinearWeight::Nvfp4(up),
                LinearWeight::Nvfp4(dp),
            ) = (
                self.kernels.nvfp4.as_ref(),
                ffn.gate.as_ref(),
                &ffn.up,
                &ffn.down,
            )
        {
            if n_toks == 1 {
                launch_nvfp4_gate_up_swiglu(
                    stream,
                    nvfp4,
                    self.normed.device_ptr(stream).0,
                    gp,
                    up,
                    self.mlp_act.device_ptr(stream).0,
                    1,
                )?;
                launch_nvfp4_linear(
                    stream,
                    nvfp4,
                    self.mlp_act.device_ptr(stream).0,
                    dp,
                    self.sub_out.device_ptr(stream).0,
                    1,
                )?;
            } else if (w4a4_on || w4a4_prefill_on)
                && h.is_multiple_of(128)
                && dp.in_dim.is_multiple_of(128)
                && let Some(w4a4) = self.kernels.w4a4.as_ref()
            {
                launch_quant_act_nvfp4(
                    stream,
                    &w4a4.quant_act_nvfp4,
                    self.normed.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    h,
                )?;
                launch_nvfp4_w4a4_gate_up_swiglu(
                    stream,
                    w4a4,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    gp,
                    up,
                    self.mlp_act.device_ptr(stream).0,
                    n_toks,
                )?;
                launch_quant_act_nvfp4(
                    stream,
                    &w4a4.quant_act_nvfp4,
                    self.mlp_act.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    dp.in_dim,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    w4a4,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    dp,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            } else if w4a8_prefill_on
                && h.is_multiple_of(64)
                && dp.in_dim.is_multiple_of(64)
                && let Some(w4a8) = self.kernels.w4a8.as_ref()
            {
                launch_quant_act_fp8_e4m3(
                    stream,
                    &w4a8.quant_act_fp8_e4m3,
                    self.normed.device_ptr(stream).0,
                    aq_u8,
                    aq_out,
                    n_toks,
                    h,
                )?;
                launch_nvfp4_w4a8_prefill_gate_up_swiglu(
                    stream,
                    w4a8,
                    aq_u8,
                    aq_out,
                    gp,
                    up,
                    self.mlp_act.device_ptr(stream).0,
                    n_toks,
                )?;
                launch_quant_act_fp8_e4m3(
                    stream,
                    &w4a8.quant_act_fp8_e4m3,
                    self.mlp_act.device_ptr(stream).0,
                    aq_u8,
                    aq_out,
                    n_toks,
                    dp.in_dim,
                )?;
                launch_nvfp4_w4a8_prefill_linear(
                    stream,
                    w4a8,
                    aq_u8,
                    aq_out,
                    dp,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            } else {
                launch_nvfp4_gate_up_swiglu(
                    stream,
                    nvfp4,
                    self.normed.device_ptr(stream).0,
                    gp,
                    up,
                    self.mlp_act.device_ptr(stream).0,
                    n_toks,
                )?;
                launch_nvfp4_linear(
                    stream,
                    nvfp4,
                    self.mlp_act.device_ptr(stream).0,
                    dp,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            }
            return self.launch_lora_module(
                global_l,
                &LoraTargetModule::DownProj,
                self.mlp_act.device_ptr(stream).0,
                self.sub_out.device_ptr(stream).0,
                n_toks,
            );
        }

        // Generic unfused fallback (BF16, mixed precision, or gate/up LoRA active).
        let mlp_gate = ffn
            .gate
            .as_ref()
            .context("DenseSwiGlu requires mlp_gate weight")?;
        let gate_buf = self
            .mlp_gate_buf
            .as_ref()
            .context("mlp_gate_buf allocated for non-fused SwiGLU")?;
        let up_buf = self
            .mlp_up_buf
            .as_ref()
            .context("mlp_up_buf allocated for non-fused SwiGLU")?;
        launch_linear(
            stream,
            &self.kernels,
            self.normed.device_ptr(stream).0,
            mlp_gate,
            gate_buf.device_ptr(stream).0,
            n_toks,
        )?;
        self.launch_lora_module(
            global_l,
            &LoraTargetModule::GateProj,
            self.normed.device_ptr(stream).0,
            gate_buf.device_ptr(stream).0,
            n_toks,
        )?;
        launch_linear(
            stream,
            &self.kernels,
            self.normed.device_ptr(stream).0,
            &ffn.up,
            up_buf.device_ptr(stream).0,
            n_toks,
        )?;
        self.launch_lora_module(
            global_l,
            &LoraTargetModule::UpProj,
            self.normed.device_ptr(stream).0,
            up_buf.device_ptr(stream).0,
            n_toks,
        )?;
        let n_inter = (n_toks * intermediate_size) as u32;
        let mut sw = KernelArgs::default();
        sw.arg(gate_buf.device_ptr(stream).0)
            .arg(up_buf.device_ptr(stream).0)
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
        launch_linear(
            stream,
            &self.kernels,
            self.mlp_act.device_ptr(stream).0,
            &ffn.down,
            self.sub_out.device_ptr(stream).0,
            n_toks,
        )?;
        self.launch_lora_module(
            global_l,
            &LoraTargetModule::DownProj,
            self.mlp_act.device_ptr(stream).0,
            self.sub_out.device_ptr(stream).0,
            n_toks,
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "runs Mamba-2 in_proj, conv1d+SiLU, SSD scan, gated RMSNorm, and out_proj on CUDA"
    )]
    fn launch_mamba2_mixer(
        &mut self,
        local_l: usize,
        kv_mode: DecoderKvAddressing<'_>,
        n_toks: usize,
        w4a4_on: bool,
        w4a4_prefill_on: bool,
        w4a8_prefill_on: bool,
    ) -> Result<()> {
        let global_l = self.stage.start_layer + local_l;
        let MixerSpec::Mamba2 {
            num_heads: n_heads,
            head_dim,
            ssm_state_size: d_state,
            n_groups,
            conv_kernel,
            norm_group_size,
            time_step_limit,
            ..
        } = self.spec.layers[global_l].mixer
        else {
            unreachable!("validated Mamba2 mixer");
        };
        let norm_eps = self.spec.layers[global_l]
            .pre_mixer_norm
            .unwrap_or(self.spec.final_norm)
            .eps;
        let d_inner = n_heads * head_dim;
        let conv_dim = d_inner + 2 * n_groups * d_state;
        let in_proj_dim = d_inner + conv_dim + n_heads;
        let group_size = norm_group_size;

        let (
            proj_ptr,
            conv_out_ptr,
            ssm_out_ptr,
            norm_out_ptr,
            conv_weight_ptr,
            conv_bias_ptr,
            has_bias,
            dt_bias_ptr,
            a_neg_ptr,
            d_skip_ptr,
            norm_w_ptr,
            normed_ptr,
            sub_out_ptr,
        ) = {
            let stream = self.gpu.stream();
            let proj_buf = self
                .mamba_proj_buf
                .as_ref()
                .context("mamba_proj_buf allocated")?;
            let conv_out = self
                .mamba_conv_out
                .as_ref()
                .context("mamba_conv_out allocated")?;
            let ssm_out = self
                .mamba_ssm_out
                .as_ref()
                .context("mamba_ssm_out allocated")?;
            let norm_out = self
                .mamba_norm_out
                .as_ref()
                .context("mamba_norm_out allocated")?;
            let GenericMixerWeights::Mamba2(ref m) = self.layers[local_l].mixer else {
                unreachable!("validated Mamba2 weights");
            };
            let cw = m.conv1d_w.device_ptr(stream).0;
            let cb = m.conv1d_b.device_ptr(stream).0;
            (
                proj_buf.device_ptr(stream).0,
                conv_out.device_ptr(stream).0,
                ssm_out.device_ptr(stream).0,
                norm_out.device_ptr(stream).0,
                cw,
                cb,
                u32::from(m.has_conv_bias),
                m.dt_bias.device_ptr(stream).0,
                m.a_neg.device_ptr(stream).0,
                m.d_skip.device_ptr(stream).0,
                m.norm_w.device_ptr(stream).0,
                self.normed.device_ptr(stream).0,
                self.sub_out.device_ptr(stream).0,
            )
        };

        let GenericMixerWeights::Mamba2(ref m) = self.layers[local_l].mixer else {
            unreachable!("validated Mamba2 weights");
        };
        self.launch_single_linear(
            normed_ptr,
            &m.in_proj,
            proj_ptr,
            n_toks,
            w4a4_on,
            w4a4_prefill_on,
            w4a8_prefill_on,
        )?;

        let mut slices = [(0usize, 0usize, 0usize, 0usize); MAX_DECODER_LOGIT_ROWS];
        let n_slices = match kv_mode {
            DecoderKvAddressing::SingleSlot { slot, pos0, .. } => {
                slices[0] = (slot, pos0, 0, n_toks);
                1
            }
            DecoderKvAddressing::BatchedSlots {
                slots, positions, ..
            } => {
                for (i, (&s, &p)) in slots.iter().zip(positions.iter()).enumerate() {
                    slices[i] = (s, p, i, 1);
                }
                slots.len()
            }
        };

        let conv_fn = self
            .kernels
            .mamba2_conv1d_silu
            .as_ref()
            .context("laminar_mamba2_conv1d_silu required")?;
        let ssd_fn = self
            .kernels
            .mamba2_ssd_scan
            .as_ref()
            .context("laminar_mamba2_ssd_scan required")?;
        let norm_fn = self
            .kernels
            .mamba_rmsnorm_gated
            .as_ref()
            .context("laminar_mamba_rmsnorm_gated_bf16 required")?;
        let stream = self.gpu.stream();
        let LayerKvCache::Mamba2State {
            ref mut conv,
            ref mut ssm,
            conv_slot_bytes,
            ssm_slot_bytes,
        } = self.kv_caches[local_l]
        else {
            unreachable!("validated Mamba2State cache");
        };

        for &(slot, pos0, row_off, rows) in &slices[..n_slices] {
            let conv_off = slot * conv_slot_bytes;
            let ssm_off = slot * ssm_slot_bytes;
            if pos0 == 0 {
                stream.memset_zeros(&mut conv.slice_mut(conv_off..conv_off + conv_slot_bytes))?;
                stream.memset_zeros(&mut ssm.slice_mut(ssm_off..ssm_off + ssm_slot_bytes))?;
            }
            let slice_proj_ptr = proj_ptr + (row_off * in_proj_dim * 2) as u64;
            let slice_conv_out_ptr = conv_out_ptr + (row_off * conv_dim * 2) as u64;
            let slice_ssm_out_ptr = ssm_out_ptr + (row_off * d_inner * 2) as u64;
            let slice_norm_out_ptr = norm_out_ptr + (row_off * d_inner * 2) as u64;
            let conv_state_ptr = conv.device_ptr(stream).0 + conv_off as u64;
            let ssm_state_ptr = ssm.device_ptr(stream).0 + ssm_off as u64;

            let mut ca = KernelArgs::default();
            ca.arg(slice_proj_ptr)
                .arg(conv_weight_ptr)
                .arg(conv_bias_ptr)
                .arg(conv_state_ptr)
                .arg(slice_conv_out_ptr)
                .arg(rows as u32)
                .arg(conv_dim as u32)
                .arg(conv_kernel as u32)
                .arg(in_proj_dim as u32)
                .arg(d_inner as u32)
                .arg(has_bias);
            // SAFETY: matches `laminar_mamba2_conv1d_silu`.
            unsafe {
                ca.launch(
                    stream,
                    conv_fn,
                    lcfg(((conv_dim as u32).div_ceil(256), 1, 1), (256, 1, 1)),
                )?;
            }

            let mut sa = KernelArgs::default();
            sa.arg(slice_conv_out_ptr)
                .arg(slice_proj_ptr)
                .arg(dt_bias_ptr)
                .arg(a_neg_ptr)
                .arg(d_skip_ptr)
                .arg(ssm_state_ptr)
                .arg(slice_ssm_out_ptr)
                .arg(rows as u32)
                .arg(n_heads as u32)
                .arg(head_dim as u32)
                .arg(d_state as u32)
                .arg(n_groups as u32)
                .arg(in_proj_dim as u32)
                .arg((d_inner + conv_dim) as u32)
                .arg(time_step_limit.0)
                .arg(time_step_limit.1);
            // SAFETY: matches `laminar_mamba2_ssd_scan`.
            unsafe {
                sa.launch(
                    stream,
                    ssd_fn,
                    lcfg(
                        ((head_dim as u32).div_ceil(4), n_heads as u32, 1),
                        (128, 1, 1),
                    ),
                )?;
            }

            let mut na = KernelArgs::default();
            na.arg(slice_ssm_out_ptr)
                .arg(slice_proj_ptr)
                .arg(norm_w_ptr)
                .arg(slice_norm_out_ptr)
                .arg(rows as u32)
                .arg(n_groups as u32)
                .arg(group_size as u32)
                .arg(in_proj_dim as u32)
                .arg(0u32)
                .arg(norm_eps);
            // SAFETY: matches `laminar_mamba_rmsnorm_gated_bf16`.
            unsafe {
                na.launch(
                    stream,
                    norm_fn,
                    lcfg((n_groups as u32, rows as u32, 1), (256, 1, 1)),
                )?;
            }
        }

        let GenericMixerWeights::Mamba2(ref m) = self.layers[local_l].mixer else {
            unreachable!("validated Mamba2 weights");
        };
        self.launch_single_linear(
            norm_out_ptr,
            &m.out_proj,
            sub_out_ptr,
            n_toks,
            w4a4_on,
            w4a4_prefill_on,
            w4a8_prefill_on,
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "executes Mistral 5 GDP mixer on CUDA via Mistral5CudaOps"
    )]
    fn launch_gdp_mixer(
        &mut self,
        local_l: usize,
        kv_mode: DecoderKvAddressing<'_>,
        n_toks: usize,
        w4a4_on: bool,
        w4a4_prefill_on: bool,
        w4a8_prefill_on: bool,
    ) -> Result<()> {
        let global_l = self.stage.start_layer + local_l;
        let MixerSpec::Gdp {
            n_qk_heads,
            n_v_heads,
            qk_head_dim,
            v_head_dim,
            num_householder,
            ..
        } = self.spec.layers[global_l].mixer
        else {
            unreachable!("validated Gdp mixer");
        };
        let pre_mixer = self.spec.layers[global_l]
            .pre_mixer_norm
            .unwrap_or(self.spec.final_norm);
        let q_dim = n_qk_heads * qk_head_dim;
        let k_dim = n_qk_heads * num_householder * qk_head_dim;
        let v_dim = n_v_heads * num_householder * v_head_dim;
        let conv_dim = q_dim + k_dim + v_dim;
        let out_dim = n_v_heads * v_head_dim;
        let qkv_stride = conv_dim + out_dim;
        let db_stride = n_v_heads * (1 + num_householder);

        {
            let stream = self.gpu.stream();
            let qkv_buf = self.gdp_qkv_buf.as_ref().context("gdp_qkv_buf allocated")?;
            let db_buf = self.gdp_db_buf.as_ref().context("gdp_db_buf allocated")?;
            let GenericMixerWeights::Gdp(ref gw) = self.layers[local_l].mixer else {
                unreachable!("validated Gdp weights");
            };
            self.launch_single_linear(
                self.normed.device_ptr(stream).0,
                &gw.wqkv_gate,
                qkv_buf.device_ptr(stream).0,
                n_toks,
                w4a4_on,
                w4a4_prefill_on,
                w4a8_prefill_on,
            )?;
            self.launch_single_linear(
                self.normed.device_ptr(stream).0,
                &gw.w_decay_beta,
                db_buf.device_ptr(stream).0,
                n_toks,
                w4a4_on,
                w4a4_prefill_on,
                w4a8_prefill_on,
            )?;
        }

        let mut slot_slices_buf = [(0usize, 0usize, 0usize); MAX_DECODER_LOGIT_ROWS];
        let (n_slices, rows_per_slice) = match kv_mode {
            DecoderKvAddressing::SingleSlot { slot, pos0, .. } => {
                slot_slices_buf[0] = (slot, pos0, 0);
                (1, n_toks)
            }
            DecoderKvAddressing::BatchedSlots {
                slots, positions, ..
            } => {
                for (i, &s) in slots.iter().enumerate() {
                    slot_slices_buf[i] = (s, positions[i], i);
                }
                (slots.len(), 1)
            }
        };

        let stream = self.gpu.stream();
        for &(slot, pos0, _) in &slot_slices_buf[..n_slices] {
            if pos0 == 0
                && let LayerKvCache::GdpState {
                    conv,
                    ssm,
                    conv_slot_bytes,
                    ssm_slot_bytes,
                } = &mut self.kv_caches[local_l]
            {
                let cs = slot * *conv_slot_bytes;
                let ss = slot * *ssm_slot_bytes;
                stream.memset_zeros(&mut conv.slice_mut(cs..cs + *conv_slot_bytes))?;
                stream.memset_zeros(&mut ssm.slice_mut(ss..ss + *ssm_slot_bytes))?;
            }
        }

        {
            let ml5 = self.ml5.as_ref().context("GDP requires Mistral5CudaOps")?;
            let qkv_buf = self.gdp_qkv_buf.as_ref().context("gdp_qkv_buf allocated")?;
            let db_buf = self.gdp_db_buf.as_ref().context("gdp_db_buf allocated")?;
            let mixer_tmp = self.mixer_tmp.as_ref().context("mixer_tmp allocated")?;
            let GenericMixerWeights::Gdp(ref gw) = self.layers[local_l].mixer else {
                unreachable!("validated Gdp weights");
            };
            let LayerKvCache::GdpState {
                conv,
                ssm,
                conv_slot_bytes,
                ssm_slot_bytes,
            } = &self.kv_caches[local_l]
            else {
                unreachable!("GDP layer missing GdpState");
            };
            for &(slot, _, row_idx) in &slot_slices_buf[..n_slices] {
                ml5.launch_gdp_slice(
                    stream,
                    qkv_buf,
                    (row_idx * qkv_stride * 2) as u64,
                    db_buf,
                    (row_idx * db_stride * 2) as u64,
                    &gw.conv_w,
                    &gw.a_log,
                    &gw.dt_bias,
                    &gw.o_norm_w,
                    conv,
                    (slot * *conv_slot_bytes) as u64,
                    ssm,
                    (slot * *ssm_slot_bytes) as u64,
                    mixer_tmp,
                    (row_idx * out_dim * 2) as u64,
                    rows_per_slice as u32,
                    n_v_heads as u32,
                    qk_head_dim as u32,
                    v_head_dim as u32,
                    num_householder as u32,
                    conv_dim as u32,
                    qkv_stride as u32,
                    db_stride as u32,
                    pre_mixer.eps,
                )?;
            }
            self.launch_single_linear(
                mixer_tmp.device_ptr(stream).0,
                &gw.o_proj,
                self.sub_out.device_ptr(stream).0,
                n_toks,
                w4a4_on,
                w4a4_prefill_on,
                w4a8_prefill_on,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "executes Mistral 5 DSA sparse MQA mixer on CUDA via Mistral5CudaOps"
    )]
    fn launch_dsa_mixer(
        &mut self,
        local_l: usize,
        kv_mode: DecoderKvAddressing<'_>,
        n_toks: usize,
        w4a4_on: bool,
        w4a4_prefill_on: bool,
        w4a8_prefill_on: bool,
    ) -> Result<()> {
        let global_l = self.stage.start_layer + local_l;
        let MixerSpec::SparseAttn {
            n_q,
            n_kv,
            head_dim,
            top_k,
            indexer_heads,
            indexer_head_dim,
            ..
        } = self.spec.layers[global_l].mixer
        else {
            unreachable!("validated DSA mixer");
        };
        let h = self.spec.hidden;
        let q_w = n_q * head_dim;
        let kv_w = n_kv * head_dim;
        let qkv_stride = q_w + 2 * kv_w;
        let kw_stride = indexer_head_dim + indexer_heads;

        let stream = self.gpu.stream();
        let ml5 = self.ml5.as_ref().context("DSA requires Mistral5CudaOps")?;
        let qkv_buf = self.gdp_qkv_buf.as_ref().context("gdp_qkv_buf allocated")?;
        let mixer_tmp = self.mixer_tmp.as_ref().context("mixer_tmp allocated")?;
        let GenericMixerWeights::SparseDsa(ref dw) = self.layers[local_l].mixer else {
            unreachable!("validated DSA weights");
        };
        self.launch_single_linear(
            self.normed.device_ptr(stream).0,
            &dw.wqkv,
            qkv_buf.device_ptr(stream).0,
            n_toks,
            w4a4_on,
            w4a4_prefill_on,
            w4a8_prefill_on,
        )?;
        if let Some(ref idx_w) = dw.indexer {
            let idx_kw = self.dsa_idx_kw.as_ref().context("dsa_idx_kw allocated")?;
            let idx_q_norm = self
                .dsa_idx_q_norm
                .as_ref()
                .context("dsa_idx_q_norm allocated")?;
            let idx_q = self.dsa_idx_q.as_ref().context("dsa_idx_q allocated")?;
            self.launch_single_linear(
                self.normed.device_ptr(stream).0,
                &idx_w.wk_weights_proj,
                idx_kw.device_ptr(stream).0,
                n_toks,
                w4a4_on,
                w4a4_prefill_on,
                w4a8_prefill_on,
            )?;
            ml5.launch_layernorm(
                stream,
                &self.normed,
                0,
                &idx_w.q_input_norm_w,
                &idx_w.q_input_norm_b,
                idx_q_norm,
                0,
                n_toks as u32,
                h as u32,
                1e-6,
            )?;
            self.launch_single_linear(
                idx_q_norm.device_ptr(stream).0,
                &idx_w.wq_b,
                idx_q.device_ptr(stream).0,
                n_toks,
                w4a4_on,
                w4a4_prefill_on,
                w4a8_prefill_on,
            )?;
        }

        let mut slot_slices_buf = [(0usize, 0usize, 0usize); MAX_DECODER_LOGIT_ROWS];
        let (n_slices, rows_per_slice) = match kv_mode {
            DecoderKvAddressing::SingleSlot {
                pos0, global_base, ..
            } => {
                slot_slices_buf[0] = (pos0, global_base, 0);
                (1, n_toks)
            }
            DecoderKvAddressing::BatchedSlots {
                positions,
                global_bases,
                ..
            } => {
                for i in 0..positions.len() {
                    slot_slices_buf[i] = (positions[i], global_bases[i], i);
                }
                (positions.len(), 1)
            }
        };

        let LayerKvCache::DsaBf16 { k, v, idx_k } = &self.kv_caches[local_l] else {
            unreachable!("DSA layer missing DsaBf16 cache");
        };
        let topk_buf = self.dsa_topk.as_ref().context("dsa_topk allocated")?;
        for &(pos0, global_base, row_idx) in &slot_slices_buf[..n_slices] {
            let kv_base = (global_base * kv_w * 2) as u64;
            let qkv_off = (row_idx * qkv_stride * 2) as u64;
            ml5.launch_dsa_kv_append(
                stream,
                qkv_buf,
                qkv_off,
                k,
                kv_base,
                v,
                kv_base,
                rows_per_slice as u32,
                pos0 as u32,
                head_dim as u32,
                qkv_stride as u32,
                q_w as u32,
                (q_w + kv_w) as u32,
            )?;
            if let (Some(idx_w), Some(idx_k_buf)) = (dw.indexer.as_ref(), idx_k.as_ref()) {
                let idx_kw = self.dsa_idx_kw.as_ref().context("dsa_idx_kw allocated")?;
                let idx_q = self.dsa_idx_q.as_ref().context("dsa_idx_q allocated")?;
                let idx_scores = self
                    .dsa_idx_scores
                    .as_ref()
                    .context("dsa_idx_scores allocated")?;
                let ik_base = (global_base * indexer_head_dim * 2) as u64;
                let kw_off = (row_idx * kw_stride * 2) as u64;
                ml5.launch_dsa_idx_k_append(
                    stream,
                    idx_kw,
                    kw_off,
                    &idx_w.k_norm_w,
                    &idx_w.k_norm_b,
                    idx_k_buf,
                    ik_base,
                    rows_per_slice as u32,
                    pos0 as u32,
                    indexer_head_dim as u32,
                    kw_stride as u32,
                    1e-6,
                )?;
                if pos0 + rows_per_slice > top_k {
                    ml5.launch_dsa_indexer_topk(
                        stream,
                        idx_q,
                        (row_idx * indexer_heads * indexer_head_dim * 2) as u64,
                        idx_kw,
                        kw_off,
                        idx_k_buf,
                        ik_base,
                        idx_scores,
                        topk_buf,
                        (row_idx * top_k * 4) as u64,
                        rows_per_slice as u32,
                        pos0 as u32,
                        indexer_heads as u32,
                        indexer_head_dim as u32,
                        top_k as u32,
                        self.capacity as u32,
                    )?;
                }
            }
            let eff_topk = if dw.indexer.is_some() {
                top_k as u32
            } else {
                self.capacity as u32
            };
            ml5.launch_dsa_mqa_attention(
                stream,
                qkv_buf,
                qkv_off,
                k,
                kv_base,
                v,
                kv_base,
                topk_buf,
                (row_idx * top_k * 4) as u64,
                mixer_tmp,
                (row_idx * q_w * 2) as u64,
                rows_per_slice as u32,
                pos0 as u32,
                n_q as u32,
                head_dim as u32,
                qkv_stride as u32,
                eff_topk,
            )?;
        }
        self.launch_single_linear(
            mixer_tmp.device_ptr(stream).0,
            &dw.o_proj,
            self.sub_out.device_ptr(stream).0,
            n_toks,
            w4a4_on,
            w4a4_prefill_on,
            w4a8_prefill_on,
        )?;
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        clippy::fn_params_excessive_bools,
        reason = "launches MoE router, optional latent bottleneck, routed experts, and shared expert on CUDA"
    )]
    fn launch_moe_ffn(
        &mut self,
        local_l: usize,
        n_toks: usize,
        w4a4_on: bool,
        w4a4_prefill_on: bool,
        w4a8_prefill_on: bool,
        has_wide: bool,
    ) -> Result<bool> {
        let global_l = self.stage.start_layer + local_l;
        let Some(FfnSpec::Moe {
            num_experts,
            top_k,
            expert_intermediate_size: intermediate_size,
            shared_intermediate_size,
            latent_dim,
            activation,
            router:
                RouterKind::SigmoidBias {
                    n_group,
                    topk_group,
                },
            norm_topk_prob,
            route_scale: routed_scaling_factor,
            ..
        }) = self.spec.layers[global_l].ffn
        else {
            bail!("CUDA generic MoE currently supports SigmoidBias + ReLU^2/ClampedRelu2 only");
        };
        let clamp_scale = match activation {
            MoeActivation::Relu2 => None,
            MoeActivation::ClampedRelu2 { tanh_clamp } => Some(tanh_clamp),
            other => bail!("CUDA generic MoE unsupported activation {other:?}"),
        };

        let stream = self.gpu.stream();
        let h = self.spec.hidden;
        let pre_ffn_spec = self.spec.layers[global_l]
            .pre_ffn_norm
            .unwrap_or(self.spec.final_norm);
        let router_logits = self
            .moe_router_logits
            .as_ref()
            .context("moe_router_logits allocated")?;
        let use_shortcut = matches!(
            self.layers[local_l].ffn,
            Some(GenericFfnWeights::Moe(ref m)) if m.shortcut_read.is_some()
        );
        let routed_in_ptr = if use_shortcut {
            self.wide_normed2
                .as_ref()
                .context("wide_normed2 allocated")?
                .device_ptr(stream)
                .0
        } else {
            self.normed.device_ptr(stream).0
        };

        let router_gemm = self
            .kernels
            .router_gemm_bf16_f32
            .as_ref()
            .context("laminar_moe_router_gemm_bf16_f32 required for MoE")?;
        {
            let Some(GenericFfnWeights::Moe(ref moe)) = self.layers[local_l].ffn else {
                unreachable!("validated MoE weights");
            };
            let LinearWeight::Bf16 { w: router_w, .. } = &moe.router_w else {
                bail!("MoE router_w must be BF16 on CUDA");
            };
            let mut rg = KernelArgs::default();
            rg.arg(routed_in_ptr)
                .arg(router_w.device_ptr(stream).0)
                .arg(router_logits.device_ptr(stream).0)
                .arg(n_toks as u32)
                .arg(num_experts as u32)
                .arg(h as u32);
            // SAFETY: matches `laminar_moe_router_gemm_bf16_f32`.
            unsafe {
                rg.launch(
                    stream,
                    router_gemm,
                    lcfg((num_experts as u32, n_toks as u32, 1), (32, 1, 1)),
                )?;
            }
        }

        let use_gpu_router = n_group <= 1 && (norm_topk_prob || top_k == 1);
        if use_gpu_router {
            let Some(GenericFfnWeights::Moe(ref moe)) = self.layers[local_l].ffn else {
                unreachable!("validated MoE weights");
            };
            let topk_ids = self
                .moe_topk_ids
                .as_ref()
                .context("moe_topk_ids allocated")?;
            let topk_w = self
                .moe_topk_weights
                .as_ref()
                .context("moe_topk_weights allocated")?;
            let router_fn = self
                .kernels
                .moe_router_sigmoid_bias
                .as_ref()
                .context("laminar_moe_router_sigmoid_bias_topk required")?;
            let bias_ptr = moe.router_bias.device_ptr(stream).0;
            let mut ra = KernelArgs::default();
            ra.arg(router_logits.device_ptr(stream).0)
                .arg(bias_ptr)
                .arg(topk_ids.device_ptr(stream).0)
                .arg(topk_w.device_ptr(stream).0)
                .arg(n_toks as u32)
                .arg(num_experts as u32)
                .arg(top_k as u32)
                .arg(0u32)
                .arg(routed_scaling_factor);
            // SAFETY: matches `laminar_moe_router_sigmoid_bias_topk`.
            unsafe {
                ra.launch(stream, router_fn, lcfg((n_toks as u32, 1, 1), (128, 1, 1)))?;
            }
        } else {
            let logits_bytes = n_toks * num_experts * 4;
            let mut h_logits_bytes = vec![0u8; logits_bytes];
            stream.memcpy_dtoh(&router_logits.slice(0..logits_bytes), &mut h_logits_bytes)?;
            let Some(GenericFfnWeights::Moe(ref moe)) = self.layers[local_l].ffn else {
                unreachable!("validated MoE weights");
            };
            let h_bias_bytes = stream.clone_dtoh(&moe.router_bias)?;
            let tk_bytes = n_toks * top_k * 4;
            let mut ids_bytes = vec![0u8; tk_bytes];
            let mut ws_bytes = vec![0u8; tk_bytes];
            sigmoid_bias_grouped_topk_cpu(
                &h_logits_bytes,
                &h_bias_bytes,
                &mut ids_bytes,
                &mut ws_bytes,
                n_toks,
                num_experts,
                top_k,
                n_group,
                topk_group,
                routed_scaling_factor,
                norm_topk_prob,
            );
            let topk_ids_mut = self
                .moe_topk_ids
                .as_mut()
                .context("moe_topk_ids allocated")?;
            let topk_w_mut = self
                .moe_topk_weights
                .as_mut()
                .context("moe_topk_weights allocated")?;
            stream.memcpy_htod(&ids_bytes, &mut topk_ids_mut.slice_mut(0..tk_bytes))?;
            stream.memcpy_htod(&ws_bytes, &mut topk_w_mut.slice_mut(0..tk_bytes))?;
        }

        let Some(GenericFfnWeights::Moe(ref moe)) = self.layers[local_l].ffn else {
            unreachable!("validated MoE weights");
        };
        let exp_in_dim = if let (Some(ld), Some(ldown)) = (latent_dim, moe.latent_down.as_ref()) {
            let lat_in = self
                .moe_latent_in
                .as_ref()
                .context("moe_latent_in allocated")?;
            self.launch_single_linear(
                routed_in_ptr,
                ldown,
                lat_in.device_ptr(stream).0,
                n_toks,
                w4a4_on,
                w4a4_prefill_on,
                w4a8_prefill_on,
            )?;
            ld
        } else {
            h
        };
        let exp_in_buf = if latent_dim.is_some() {
            self.moe_latent_in
                .as_ref()
                .context("moe_latent_in allocated")?
        } else if use_shortcut {
            self.wide_normed2
                .as_ref()
                .context("wide_normed2 allocated")?
        } else {
            &self.normed
        };
        let exp_out_ptr = if latent_dim.is_some() {
            self.moe_latent_out
                .as_ref()
                .context("moe_latent_out allocated")?
                .device_ptr(stream)
                .0
        } else {
            self.sub_out.device_ptr(stream).0
        };

        let topk_ids = self
            .moe_topk_ids
            .as_ref()
            .context("moe_topk_ids allocated")?;
        let topk_w = self
            .moe_topk_weights
            .as_ref()
            .context("moe_topk_weights allocated")?;
        let expert_hidden = self
            .moe_expert_hidden
            .as_ref()
            .context("moe_expert_hidden allocated")?;

        match (&moe.expert_up_slab, &moe.expert_down_slab) {
            (
                StackedExpertWeights::Bf16 { w: w1, .. },
                StackedExpertWeights::Bf16 { w: w2, .. },
            ) => {
                if let Some(cs) = clamp_scale {
                    let ml5 = self
                        .ml5
                        .as_ref()
                        .context("ClampedRelu2 BF16 MoE requires Mistral5CudaOps")?;
                    let gemm = self
                        .kernels
                        .gemm_bf16
                        .as_ref()
                        .context("laminar_gemm_bf16 required for BF16 ClampedRelu2 MoE")?;
                    let tk_bytes = n_toks * top_k * 4;
                    let mut h_ids = vec![0u8; tk_bytes];
                    stream.memcpy_dtoh(&topk_ids.slice(0..tk_bytes), &mut h_ids)?;
                    let x_base = exp_in_buf.device_ptr(stream).0;
                    let w_base = w1.device_ptr(stream).0;
                    let y_base = expert_hidden.device_ptr(stream).0;
                    for t in 0..n_toks {
                        let x_ptr = x_base + (t * exp_in_dim * 2) as u64;
                        for k in 0..top_k {
                            let off = (t * top_k + k) * 4;
                            let eid = u32::from_le_bytes([
                                h_ids[off],
                                h_ids[off + 1],
                                h_ids[off + 2],
                                h_ids[off + 3],
                            ]) as usize;
                            let w_ptr = w_base + (eid * intermediate_size * exp_in_dim * 2) as u64;
                            let y_ptr = y_base + ((t * top_k + k) * intermediate_size * 2) as u64;
                            launch_bf16_gemm(
                                stream,
                                gemm,
                                x_ptr,
                                w_ptr,
                                y_ptr,
                                1,
                                intermediate_size,
                                exp_in_dim,
                            )?;
                        }
                    }
                    ml5.launch_clamped_relu2_inplace(
                        stream,
                        expert_hidden,
                        (n_toks * top_k * intermediate_size) as u32,
                        cs,
                    )?;
                } else {
                    let w1_fn = self
                        .kernels
                        .moe_bf16_w1_relu2
                        .as_ref()
                        .context("laminar_moe_bf16_w1_relu2 required")?;
                    let mut a1 = KernelArgs::default();
                    a1.arg(exp_in_buf.device_ptr(stream).0)
                        .arg(topk_ids.device_ptr(stream).0)
                        .arg(w1.device_ptr(stream).0)
                        .arg(expert_hidden.device_ptr(stream).0)
                        .arg(n_toks as u32)
                        .arg(top_k as u32)
                        .arg(exp_in_dim as u32)
                        .arg(intermediate_size as u32);
                    // SAFETY: matches `laminar_moe_bf16_w1_relu2`.
                    unsafe {
                        a1.launch(
                            stream,
                            w1_fn,
                            lcfg(
                                (
                                    (intermediate_size as u32).div_ceil(4),
                                    top_k as u32,
                                    n_toks as u32,
                                ),
                                (128, 1, 1),
                            ),
                        )?;
                    }
                }
                let w2_fn = self
                    .kernels
                    .moe_bf16_down_combine
                    .as_ref()
                    .context("laminar_moe_bf16_down_combine required")?;
                let mut a2 = KernelArgs::default();
                a2.arg(expert_hidden.device_ptr(stream).0)
                    .arg(topk_ids.device_ptr(stream).0)
                    .arg(topk_w.device_ptr(stream).0)
                    .arg(w2.device_ptr(stream).0)
                    .arg(exp_out_ptr)
                    .arg(n_toks as u32)
                    .arg(top_k as u32)
                    .arg(exp_in_dim as u32)
                    .arg(intermediate_size as u32);
                // SAFETY: matches `laminar_moe_bf16_down_combine`.
                unsafe {
                    a2.launch(
                        stream,
                        w2_fn,
                        lcfg(
                            ((exp_in_dim as u32).div_ceil(4), n_toks as u32, 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            }
            (
                StackedExpertWeights::Nvfp4 {
                    w_u8: w1_q,
                    sc_u8: w1_sc,
                    gs2: w1_global_scale,
                    ..
                },
                StackedExpertWeights::Nvfp4 {
                    w_u8: w2_q,
                    sc_u8: w2_sc,
                    gs2: w2_global_scale,
                    ..
                },
            ) => {
                if let Some(cs) = clamp_scale {
                    let ml5 = self
                        .ml5
                        .as_ref()
                        .context("ClampedRelu2 NVFP4 MoE requires Mistral5CudaOps")?;
                    ml5.launch_moe_nvfp4_w1_clamped(
                        stream,
                        exp_in_buf,
                        topk_ids,
                        w1_q,
                        w1_sc,
                        expert_hidden,
                        n_toks as u32,
                        top_k as u32,
                        exp_in_dim as u32,
                        intermediate_size as u32,
                        *w1_global_scale,
                        cs,
                    )?;
                } else {
                    let w1_fn = self
                        .kernels
                        .moe_nvfp4_w1_relu2
                        .as_ref()
                        .context("laminar_moe_nvfp4_w1_relu2 required")?;
                    let mut a1 = KernelArgs::default();
                    a1.arg(exp_in_buf.device_ptr(stream).0)
                        .arg(topk_ids.device_ptr(stream).0)
                        .arg(w1_q.device_ptr(stream).0)
                        .arg(w1_sc.device_ptr(stream).0)
                        .arg(expert_hidden.device_ptr(stream).0)
                        .arg(n_toks as u32)
                        .arg(top_k as u32)
                        .arg(exp_in_dim as u32)
                        .arg(intermediate_size as u32)
                        .arg(*w1_global_scale);
                    // SAFETY: matches `laminar_moe_nvfp4_w1_relu2`.
                    unsafe {
                        a1.launch(
                            stream,
                            w1_fn,
                            lcfg(
                                (
                                    (intermediate_size as u32).div_ceil(4),
                                    top_k as u32,
                                    n_toks as u32,
                                ),
                                (128, 1, 1),
                            ),
                        )?;
                    }
                }
                let w2_fn = self
                    .kernels
                    .moe_nvfp4_w2_combine
                    .as_ref()
                    .context("laminar_moe_nvfp4_w2_combine required")?;
                let mut a2 = KernelArgs::default();
                a2.arg(expert_hidden.device_ptr(stream).0)
                    .arg(topk_ids.device_ptr(stream).0)
                    .arg(topk_w.device_ptr(stream).0)
                    .arg(w2_q.device_ptr(stream).0)
                    .arg(w2_sc.device_ptr(stream).0)
                    .arg(exp_out_ptr)
                    .arg(n_toks as u32)
                    .arg(top_k as u32)
                    .arg(exp_in_dim as u32)
                    .arg(intermediate_size as u32)
                    .arg(*w2_global_scale);
                // SAFETY: matches `laminar_moe_nvfp4_w2_combine`.
                unsafe {
                    a2.launch(
                        stream,
                        w2_fn,
                        lcfg(
                            ((exp_in_dim as u32).div_ceil(4), n_toks as u32, 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            }
            _ => bail!("mismatched MoE expert up/down weight formats"),
        }

        if let (Some(ld), Some(lnorm), Some(lup)) = (
            latent_dim,
            moe.latent_norm_w.as_ref(),
            moe.latent_up.as_ref(),
        ) {
            let lat_in = self
                .moe_latent_in
                .as_ref()
                .context("moe_latent_in allocated")?;
            let lat_out = self
                .moe_latent_out
                .as_ref()
                .context("moe_latent_out allocated")?;
            launch_rmsnorm(
                stream,
                &self.kernels.rmsnorm_bf16,
                lat_out.device_ptr(stream).0,
                lnorm.device_ptr(stream).0,
                lat_in.device_ptr(stream).0,
                pre_ffn_spec.eps,
                ld as u32,
                n_toks as u32,
                norm_plus_one_flag(pre_ffn_spec.kind),
            )?;
            self.launch_single_linear(
                lat_in.device_ptr(stream).0,
                lup,
                self.sub_out.device_ptr(stream).0,
                n_toks,
                w4a4_on,
                w4a4_prefill_on,
                w4a8_prefill_on,
            )?;
        }

        let mut wide_has_shared = false;
        if let (Some(sh_up), Some(sh_down), Some(sh_out)) = (
            moe.shared_up.as_ref(),
            moe.shared_down.as_ref(),
            self.moe_shared_out.as_ref(),
        ) {
            let up_buf = self
                .mlp_up_buf
                .as_ref()
                .context("mlp_up_buf allocated for MoE shared expert")?;
            self.launch_single_linear(
                self.normed.device_ptr(stream).0,
                sh_up,
                up_buf.device_ptr(stream).0,
                n_toks,
                w4a4_on,
                w4a4_prefill_on,
                w4a8_prefill_on,
            )?;
            let n_sh = (n_toks * shared_intermediate_size) as u32;
            let sh_act_ptr = if let Some(cs) = clamp_scale {
                let ml5 = self
                    .ml5
                    .as_ref()
                    .context("ClampedRelu2 shared expert requires Mistral5CudaOps")?;
                ml5.launch_clamped_relu2_inplace(stream, up_buf, n_sh, cs)?;
                up_buf.device_ptr(stream).0
            } else {
                let mut r2 = KernelArgs::default();
                r2.arg(up_buf.device_ptr(stream).0)
                    .arg(self.mlp_act.device_ptr(stream).0)
                    .arg(n_sh);
                // SAFETY: matches `laminar_relu2_bf16`.
                unsafe {
                    r2.launch(
                        stream,
                        &self.kernels.relu2_bf16,
                        lcfg((n_sh.div_ceil(256), 1, 1), (256, 1, 1)),
                    )?;
                }
                self.mlp_act.device_ptr(stream).0
            };
            self.launch_single_linear(
                sh_act_ptr,
                sh_down,
                sh_out.device_ptr(stream).0,
                n_toks,
                w4a4_on,
                w4a4_prefill_on,
                w4a8_prefill_on,
            )?;
            if has_wide {
                wide_has_shared = true;
            } else {
                launch_add_inplace(
                    stream,
                    &self.kernels.add_inplace_bf16,
                    self.sub_out.device_ptr(stream).0,
                    sh_out.device_ptr(stream).0,
                    (n_toks * h) as u32,
                )?;
            }
        }

        Ok(wide_has_shared)
    }

    #[expect(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "executes one full CUDA forward chunk across all stage layers with optional CUDA graph and vision splicing"
    )]
    fn forward_chunk_impl(
        &mut self,
        input: StageInput<'_>,
        n_toks: usize,
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        vision_spans: &[(usize, &CudaSlice<u8>, usize)],
    ) -> Result<()> {
        let h = self.spec.hidden;
        let vocab = self.spec.vocab;
        self.host_logits_valid = false;

        // Fast persistent CUDA graph path for plain/batched decode (`B = 1..=16`) and DFlash-2 verify.
        // Works for both full single-GPU models and staged pipeline workers (non-tail stages capture
        // layers without `lm_head`).
        let graph_tail_ok = !self.stage.has_lm_head || (compute_logits && all_rows_logits);
        if !self.no_cuda_graph
            && vision_spans.is_empty()
            && graph_tail_ok
            && let Some((key, pos_host, off_host)) =
                self.try_plan_decode_graph(n_toks, kv_mode, run_argmax && self.stage.has_lm_head)
        {
            self.upload_stage_input(input, n_toks)?;
            let stream = Arc::clone(self.gpu.stream());
            stream.memcpy_htod(
                &pos_host[..n_toks],
                &mut self.batch_pos_ids.slice_mut(0..n_toks),
            )?;
            if self.kv_mode == DecoderKvMode::Nvfp4 {
                stream.memcpy_htod(
                    &off_host[..n_toks],
                    &mut self.batch_slot_offsets.slice_mut(0..n_toks),
                )?;
            }
            if !self.decode_graphs.contains_key(&key) {
                let label = format!(
                    "decoder_{}_s{}_{}_b{}_ss{}_f{}_sp{}_tap{}_am{}",
                    self.spec.arch_name,
                    self.stage.start_layer,
                    self.stage.end_layer,
                    key.batch,
                    usize::from(key.single_slot_kv),
                    key.first_slot,
                    key.n_splits_global,
                    usize::from(key.capture_taps),
                    usize::from(key.run_argmax),
                );
                let graph = capture_graph(&stream, &label, || self.enqueue_decode_graph_body(key))?;
                self.decode_graphs.insert(key, graph);
            }
            self.decode_graphs.launch(&key)?;
            return Ok(());
        }

        let w4a4_on = self.use_w4a4 && n_toks > 1 && self.kernels.w4a4.is_some();
        let w4a4_prefill_on = w4a4_on
            || (self.prefill_prec == PrefillPrecision::W4a4
                && n_toks >= 32
                && self.kernels.w4a4.is_some());
        let w4a8_prefill_on = !w4a4_prefill_on
            && self.prefill_prec == PrefillPrecision::W4a8
            && n_toks >= 32
            && self.kernels.w4a8.is_some();

        // Upload per-slot positions & global KV offsets once for batched decode steps.
        if let DecoderKvAddressing::BatchedSlots {
            positions,
            global_bases,
            ..
        } = kv_mode
        {
            let mut pos_host = [0u32; MAX_DECODER_LOGIT_ROWS];
            let mut off_host = [0u32; MAX_DECODER_LOGIT_ROWS];
            for i in 0..positions.len() {
                pos_host[i] = positions[i] as u32;
                off_host[i] = global_bases[i] as u32;
            }
            let stream = self.gpu.stream();
            stream.memcpy_htod(
                &pos_host[..positions.len()],
                &mut self.batch_pos_ids.slice_mut(0..positions.len()),
            )?;
            stream.memcpy_htod(
                &off_host[..global_bases.len()],
                &mut self.batch_slot_offsets.slice_mut(0..global_bases.len()),
            )?;
        }

        // 1. Embedding gather/lookup (stage 0) or hidden-state upload (stage > 0) -> `residual`.
        self.upload_stage_input(input, n_toks)?;
        let num_streams = self.spec.residual_streams;
        let max_forget = self.spec.wide_residual_max_forget();
        if num_streams > 1 {
            let emb_bytes = n_toks * h * 2;
            let st_bytes = n_toks * num_streams * h * 4;
            let mut h_emb = vec![0u8; emb_bytes];
            self.gpu
                .stream()
                .memcpy_dtoh(&self.residual.slice(0..emb_bytes), &mut h_emb)?;
            let mut h_streams = vec![0u8; st_bytes];
            embed_wide_init_cpu(&h_emb, &mut h_streams, n_toks, h, num_streams);
            let ws = self
                .wide_streams
                .as_mut()
                .context("wide_streams allocated")?;
            self.gpu
                .stream()
                .memcpy_htod(&h_streams, &mut ws.slice_mut(0..st_bytes))?;
        }

        // 2. Splice encoded vision patch embeddings over overlapping `<|patch|>` token positions.
        if !vision_spans.is_empty()
            && let DecoderKvAddressing::SingleSlot { pos0, .. } = kv_mode
        {
            let stream = self.gpu.stream();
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
                    stream.memcpy_dtod(
                        &emb_buf.slice(src_b..src_b + copy_b),
                        &mut self.residual.slice_mut(dst_b..dst_b + copy_b),
                    )?;
                }
            }
        }

        let capture_taps = self.dflash.is_some();
        let mut pre_normed_ready = false;

        for local_l in 0..self.layers.len() {
            let global_l = self.stage.start_layer + local_l;
            if capture_taps && let Some(df) = self.dflash.as_ref() {
                let stream = self.gpu.stream();
                df.capture_tap_2d(
                    stream,
                    global_l,
                    self.residual.device_ptr(stream).0,
                    h,
                    n_toks,
                )?;
            }

            let lspec = self.spec.layers[global_l].clone();
            let has_mixer = !matches!(lspec.mixer, MixerSpec::None);
            let has_ffn = lspec.ffn.is_some();
            let has_wide = self.layers[local_l].attn_wide.is_some();

            if let Some(attn_wide) = self.layers[local_l].attn_wide {
                let ml5 = self
                    .ml5
                    .as_ref()
                    .context("wide-residual layer requires Mistral5CudaOps")?;
                let ws = self
                    .wide_streams
                    .as_ref()
                    .context("wide_streams allocated")?;
                let wn2 = self
                    .wide_normed2
                    .as_ref()
                    .context("wide_normed2 allocated")?;
                let pre_mixer_eps = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm).eps;
                let input_norm = self.layers[local_l]
                    .input_norm
                    .as_ref()
                    .context("wide-residual layer missing input_norm")?;
                let shortcut = match &self.layers[local_l].ffn {
                    Some(GenericFfnWeights::Moe(mw)) => {
                        mw.shortcut_read.zip(mw.shortcut_norm_w.as_ref())
                    }
                    _ => None,
                };
                let stream = self.gpu.stream();
                if let Some((sr, sn)) = shortcut {
                    ml5.launch_wide_residual(
                        stream,
                        ws,
                        0,
                        &self.sub_out,
                        self.moe_shared_out.as_ref().unwrap_or(&self.sub_out),
                        input_norm,
                        &self.normed,
                        sn,
                        wn2,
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
                    )?;
                } else {
                    ml5.launch_wide_residual(
                        stream,
                        ws,
                        0,
                        &self.sub_out,
                        &self.sub_out,
                        input_norm,
                        &self.normed,
                        input_norm,
                        wn2,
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
                    )?;
                }
                pre_normed_ready = true;
            }

            if has_mixer {
                let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
                if !pre_normed_ready {
                    let input_norm = self.layers[local_l]
                        .input_norm
                        .as_ref()
                        .context("mixer layer requires input_norm")?;
                    let stream = self.gpu.stream();
                    launch_rmsnorm(
                        stream,
                        &self.kernels.rmsnorm_bf16,
                        self.residual.device_ptr(stream).0,
                        input_norm.device_ptr(stream).0,
                        self.normed.device_ptr(stream).0,
                        pre_mixer.eps,
                        h as u32,
                        n_toks as u32,
                        norm_plus_one_flag(pre_mixer.kind),
                    )?;
                }

                match lspec.mixer {
                    MixerSpec::GqaAttn { ref pos_enc, .. } => {
                        let g = AttnGeom::from_mixer(&lspec.mixer);
                        let q_w = g.n_q * g.head_dim;
                        let kv_w = g.n_kv * g.head_dim;
                        let GenericMixerWeights::GqaAttn(ref attn) = self.layers[local_l].mixer
                        else {
                            unreachable!("validated GQA weights");
                        };
                        self.launch_qkv_projections(
                            global_l,
                            attn,
                            n_toks,
                            w4a4_on,
                            w4a4_prefill_on,
                            w4a8_prefill_on,
                        )?;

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
                                QkNormSpec::RmsNorm { .. } => {
                                    self.kernels.dflash_qk_norm_rope_kv.is_some()
                                }
                                _ => false,
                            }
                            && (matches!(pos_enc, PosEncSpec::None) || full_rope);

                        if use_gpu_qk && use_gpu_attn {
                            match kv_mode {
                                DecoderKvAddressing::SingleSlot {
                                    slot,
                                    pos0,
                                    global_base,
                                    global_limit,
                                } => {
                                    self.launch_layer_kv_attn_single(
                                        local_l,
                                        g,
                                        slot,
                                        pos0,
                                        global_base,
                                        global_limit,
                                        n_toks,
                                        0,
                                        q_w,
                                        kv_w,
                                    )?;
                                }
                                DecoderKvAddressing::BatchedSlots {
                                    slots,
                                    positions,
                                    global_bases,
                                    global_limits,
                                } => {
                                    self.launch_layer_kv_attn_batched(
                                        local_l,
                                        g,
                                        slots,
                                        positions,
                                        global_bases,
                                        global_limits,
                                        q_w,
                                        kv_w,
                                    )?;
                                }
                            }
                        } else {
                            let mut slot_slices =
                                [(0usize, 0usize, 0usize, 0usize, 0usize); MAX_DECODER_LOGIT_ROWS];
                            let (n_slices, rows_per_slice) = match kv_mode {
                                DecoderKvAddressing::SingleSlot {
                                    slot,
                                    pos0,
                                    global_base,
                                    global_limit,
                                } => {
                                    slot_slices[0] = (slot, pos0, global_base, global_limit, 0);
                                    (1, n_toks)
                                }
                                DecoderKvAddressing::BatchedSlots {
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
                            let stream = self.gpu.stream();
                            let GenericMixerWeights::GqaAttn(ref attn) = self.layers[local_l].mixer
                            else {
                                unreachable!("validated GQA weights");
                            };
                            for &(slot, pos0, global_base, global_limit, row_idx) in
                                &slot_slices[..n_slices]
                            {
                                let q_off = row_idx * q_w * 2;
                                let kv_off = row_idx * kv_w * 2;
                                let (kv_k, kv_v, kv_base_bytes, kv_cap, is_ring) =
                                    match &mut self.kv_caches[local_l] {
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
                                            unreachable!("NVFP4 KV always uses GPU QK+attn")
                                        }
                                        LayerKvCache::None
                                        | LayerKvCache::Mamba2State { .. }
                                        | LayerKvCache::GdpState { .. }
                                        | LayerKvCache::DsaBf16 { .. } => {
                                            unreachable!("GQA layer must have KV cache")
                                        }
                                    };
                                let kv_span_bytes = kv_cap * kv_w * 2;
                                let q_bytes_len = rows_per_slice * q_w * 2;
                                let kv_bytes_len = rows_per_slice * kv_w * 2;
                                let mut h_q = vec![0u8; q_bytes_len];
                                let mut h_k = vec![0u8; kv_bytes_len];
                                let mut h_v = vec![0u8; kv_bytes_len];
                                let mut h_kv_k = vec![0u8; kv_span_bytes];
                                let mut h_kv_v = vec![0u8; kv_span_bytes];
                                stream.memcpy_dtoh(
                                    &self.q_buf.slice(q_off..q_off + q_bytes_len),
                                    &mut h_q,
                                )?;
                                stream.memcpy_dtoh(
                                    &self.k_buf.slice(kv_off..kv_off + kv_bytes_len),
                                    &mut h_k,
                                )?;
                                stream.memcpy_dtoh(
                                    &self.v_buf.slice(kv_off..kv_off + kv_bytes_len),
                                    &mut h_v,
                                )?;
                                stream.memcpy_dtoh(
                                    &kv_k.slice(kv_base_bytes..kv_base_bytes + kv_span_bytes),
                                    &mut h_kv_k,
                                )?;
                                stream.memcpy_dtoh(
                                    &kv_v.slice(kv_base_bytes..kv_base_bytes + kv_span_bytes),
                                    &mut h_kv_v,
                                )?;

                                let qnw_host = match &attn.q_norm {
                                    Some(buf) => Some(stream.clone_dtoh(buf)?),
                                    None => None,
                                };
                                let knw_host = match &attn.k_norm {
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
                                    g.n_q,
                                    g.n_kv,
                                    g.head_dim,
                                    g.qk_norm,
                                    qnw_host.as_deref(),
                                    knw_host.as_deref(),
                                    pos_enc,
                                    kv_cap,
                                    is_ring,
                                );
                                stream.memcpy_htod(
                                    &h_q,
                                    &mut self.q_buf.slice_mut(q_off..q_off + q_bytes_len),
                                )?;
                                stream.memcpy_htod(
                                    &h_kv_k,
                                    &mut kv_k
                                        .slice_mut(kv_base_bytes..kv_base_bytes + kv_span_bytes),
                                )?;
                                stream.memcpy_htod(
                                    &h_kv_v,
                                    &mut kv_v
                                        .slice_mut(kv_base_bytes..kv_base_bytes + kv_span_bytes),
                                )?;

                                if use_gpu_attn
                                    && let Some(attn_fn) = self.kernels.gqa_attn_bf16.as_ref()
                                {
                                    launch_gqa_attn_bf16(
                                        stream,
                                        attn_fn,
                                        self.q_buf.device_ptr(stream).0 + q_off as u64,
                                        kv_k.device_ptr(stream).0 + kv_base_bytes as u64,
                                        kv_v.device_ptr(stream).0 + kv_base_bytes as u64,
                                        self.gate_buf.device_ptr(stream).0 + q_off as u64,
                                        self.attn_out.device_ptr(stream).0 + q_off as u64,
                                        pos0,
                                        rows_per_slice,
                                        g.n_q,
                                        g.n_kv,
                                        g.head_dim,
                                        g.scale,
                                        g.window,
                                        kv_cap,
                                        is_ring,
                                        g.output_gate,
                                    )?;
                                } else {
                                    let h_gate = if g.output_gate {
                                        let mut gb = vec![0u8; q_bytes_len];
                                        stream.memcpy_dtoh(
                                            &self.gate_buf.slice(q_off..q_off + q_bytes_len),
                                            &mut gb,
                                        )?;
                                        Some(gb)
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
                                        g.n_q,
                                        g.n_kv,
                                        g.head_dim,
                                        g.scale,
                                        g.window,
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

                        // O proj.
                        {
                            let stream = self.gpu.stream();
                            let GenericMixerWeights::GqaAttn(ref attn) = self.layers[local_l].mixer
                            else {
                                unreachable!("validated GQA weights");
                            };
                            self.launch_single_linear(
                                self.attn_out.device_ptr(stream).0,
                                &attn.o_proj,
                                self.sub_out.device_ptr(stream).0,
                                n_toks,
                                w4a4_on,
                                w4a4_prefill_on,
                                w4a8_prefill_on,
                            )?;
                            self.launch_lora_module(
                                global_l,
                                &LoraTargetModule::OProj,
                                self.attn_out.device_ptr(stream).0,
                                self.sub_out.device_ptr(stream).0,
                                n_toks,
                            )?;
                        }
                        self.maybe_tp_all_reduce_sub_out(n_toks)?;
                    }
                    MixerSpec::Mamba2 { .. } => {
                        self.launch_mamba2_mixer(
                            local_l,
                            kv_mode,
                            n_toks,
                            w4a4_on,
                            w4a4_prefill_on,
                            w4a8_prefill_on,
                        )?;
                    }
                    MixerSpec::Gdp { .. } => {
                        self.launch_gdp_mixer(
                            local_l,
                            kv_mode,
                            n_toks,
                            w4a4_on,
                            w4a4_prefill_on,
                            w4a8_prefill_on,
                        )?;
                    }
                    MixerSpec::SparseAttn {
                        kind: SparseAttnKind::Dsa,
                        ..
                    } => {
                        self.launch_dsa_mixer(
                            local_l,
                            kv_mode,
                            n_toks,
                            w4a4_on,
                            w4a4_prefill_on,
                            w4a8_prefill_on,
                        )?;
                    }
                    _ => unreachable!("validated generic decoder mixer"),
                }

                if let Some(attn_wide) = self.layers[local_l].attn_wide {
                    let ml5 = self
                        .ml5
                        .as_ref()
                        .context("wide-residual layer requires Mistral5CudaOps")?;
                    let ws = self
                        .wide_streams
                        .as_ref()
                        .context("wide_streams allocated")?;
                    let wn2 = self
                        .wide_normed2
                        .as_ref()
                        .context("wide_normed2 allocated")?;
                    let stream = self.gpu.stream();
                    if let Some(ffn_wide) = self.layers[local_l].ffn_wide {
                        let pre_ffn_eps = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm).eps;
                        let pre_ffn_w = self.layers[local_l]
                            .pre_ffn_norm
                            .as_ref()
                            .or(self.layers[local_l].post_attn_norm.as_ref())
                            .context("wide-residual FFN layer missing pre_ffn_norm")?;
                        ml5.launch_wide_residual(
                            stream,
                            ws,
                            0,
                            &self.sub_out,
                            self.moe_shared_out.as_ref().unwrap_or(&self.sub_out),
                            pre_ffn_w,
                            &self.normed,
                            pre_ffn_w,
                            self.moe_shared_out.as_ref().unwrap_or(wn2),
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
                        )?;
                        pre_normed_ready = true;
                    } else {
                        let dummy_w = self.layers[local_l]
                            .input_norm
                            .as_ref()
                            .context("wide-residual mixer-only layer missing input_norm")?;
                        ml5.launch_wide_residual(
                            stream,
                            ws,
                            0,
                            &self.sub_out,
                            &self.sub_out,
                            dummy_w,
                            &self.normed,
                            dummy_w,
                            wn2,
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
                        )?;
                        pre_normed_ready = false;
                    }
                } else {
                    // Post-mixer norm + residual add + optional pre-FFN norm.
                    self.launch_post_attn_and_pre_ffn_norm(local_l, n_toks)?;
                    pre_normed_ready = false;
                }
            } else if has_ffn {
                // FFN-only layer (e.g. Nemotron-H `E` layer): run pre-FFN norm on residual.
                let pre_ffn_spec = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
                let pre_ffn_w = self.layers[local_l]
                    .pre_ffn_norm
                    .as_ref()
                    .or(self.layers[local_l].post_attn_norm.as_ref())
                    .or(self.layers[local_l].input_norm.as_ref())
                    .context("FFN-only layer requires pre_ffn_norm")?;
                let stream = self.gpu.stream();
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
                pre_normed_ready = false;
            }

            if let Some(ffn_spec) = self.spec.layers[global_l].ffn.clone() {
                let mut wide_has_shared = false;
                match ffn_spec {
                    FfnSpec::DenseSwiGlu { intermediate_size } => {
                        let Some(GenericFfnWeights::Dense(ref ffn)) = self.layers[local_l].ffn
                        else {
                            unreachable!("validated dense FFN weights");
                        };
                        self.launch_mlp_projections(
                            global_l,
                            ffn,
                            intermediate_size,
                            false,
                            n_toks,
                            w4a4_on,
                            w4a4_prefill_on,
                            w4a8_prefill_on,
                        )?;
                    }
                    FfnSpec::DenseRelu2 {
                        intermediate_size,
                        tanh_clamp,
                    } => {
                        let Some(GenericFfnWeights::Dense(ref ffn)) = self.layers[local_l].ffn
                        else {
                            unreachable!("validated dense FFN weights");
                        };
                        if let Some(cs) = tanh_clamp {
                            let stream = self.gpu.stream();
                            let up_buf = self
                                .mlp_up_buf
                                .as_ref()
                                .context("mlp_up_buf allocated for DenseRelu2")?;
                            self.launch_single_linear(
                                self.normed.device_ptr(stream).0,
                                &ffn.up,
                                up_buf.device_ptr(stream).0,
                                n_toks,
                                w4a4_on,
                                w4a4_prefill_on,
                                w4a8_prefill_on,
                            )?;
                            let ml5 = self
                                .ml5
                                .as_ref()
                                .context("clamped DenseRelu2 requires Mistral5CudaOps")?;
                            ml5.launch_clamped_relu2_inplace(
                                stream,
                                up_buf,
                                (n_toks * intermediate_size) as u32,
                                cs,
                            )?;
                            self.launch_single_linear(
                                up_buf.device_ptr(stream).0,
                                &ffn.down,
                                self.sub_out.device_ptr(stream).0,
                                n_toks,
                                w4a4_on,
                                w4a4_prefill_on,
                                w4a8_prefill_on,
                            )?;
                        } else {
                            self.launch_mlp_projections(
                                global_l,
                                ffn,
                                intermediate_size,
                                true,
                                n_toks,
                                w4a4_on,
                                w4a4_prefill_on,
                                w4a8_prefill_on,
                            )?;
                        }
                    }
                    FfnSpec::Moe { .. } => {
                        wide_has_shared = self.launch_moe_ffn(
                            local_l,
                            n_toks,
                            w4a4_on,
                            w4a4_prefill_on,
                            w4a8_prefill_on,
                            has_wide,
                        )?;
                    }
                }
                self.maybe_tp_all_reduce_sub_out(n_toks)?;
                if let Some(ffn_wide) = self.layers[local_l].ffn_wide {
                    let ml5 = self
                        .ml5
                        .as_ref()
                        .context("wide-residual FFN layer requires Mistral5CudaOps")?;
                    let ws = self
                        .wide_streams
                        .as_ref()
                        .context("wide_streams allocated")?;
                    let wn2 = self
                        .wide_normed2
                        .as_ref()
                        .context("wide_normed2 allocated")?;
                    let dummy_w = self.layers[local_l]
                        .input_norm
                        .as_ref()
                        .context("wide-residual FFN layer missing input_norm")?;
                    let stream = self.gpu.stream();
                    ml5.launch_wide_residual(
                        stream,
                        ws,
                        0,
                        &self.sub_out,
                        self.moe_shared_out.as_ref().unwrap_or(&self.sub_out),
                        dummy_w,
                        &self.normed,
                        dummy_w,
                        wn2,
                        n_toks as u32,
                        h as u32,
                        num_streams as u32,
                        if wide_has_shared { 1 | 2 } else { 1 },
                        self.spec.layers[global_l]
                            .pre_ffn_norm
                            .unwrap_or(self.spec.final_norm)
                            .eps,
                        max_forget,
                        ffn_wide.write,
                        ffn_wide.retention,
                        [0.0; 4],
                        [0.0; 4],
                    )?;
                    pre_normed_ready = false;
                } else {
                    pre_normed_ready = self.launch_post_ffn_and_next_norm(local_l, n_toks)?;
                }
            }
        }

        if compute_logits && self.stage.has_lm_head {
            let final_norm = self
                .final_norm
                .as_ref()
                .context("CUDA tail stage missing final_norm")?;
            let lm_head = self
                .lm_head
                .as_ref()
                .context("CUDA tail stage missing lm_head")?;
            let stream = self.gpu.stream();
            let (rows, row_idx_start) = if all_rows_logits {
                (n_toks, 0usize)
            } else {
                (1usize, n_toks - 1)
            };
            if let Some(final_read) = self.final_read_logit {
                let ml5 = self
                    .ml5
                    .as_ref()
                    .context("wide-residual final readout requires Mistral5CudaOps")?;
                let ws = self
                    .wide_streams
                    .as_ref()
                    .context("wide_streams allocated")?;
                let wn2 = self
                    .wide_normed2
                    .as_ref()
                    .context("wide_normed2 allocated")?;
                let stream_off = (row_idx_start * num_streams * h * 4) as u64;
                ml5.launch_wide_residual(
                    stream,
                    ws,
                    stream_off,
                    &self.sub_out,
                    &self.sub_out,
                    final_norm,
                    &self.normed,
                    final_norm,
                    wn2,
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
                )?;
            } else {
                let row_byte_off = (row_idx_start * h * 2) as u64;
                launch_rmsnorm(
                    stream,
                    &self.kernels.rmsnorm_bf16,
                    self.residual.device_ptr(stream).0 + row_byte_off,
                    final_norm.device_ptr(stream).0,
                    self.normed.device_ptr(stream).0,
                    self.spec.final_norm.eps,
                    h as u32,
                    rows as u32,
                    norm_plus_one_flag(self.spec.final_norm.kind),
                )?;
            }

            match lm_head {
                LinearWeight::Nvfp4(lm) => {
                    self.launch_nvfp4_lm_head(lm, rows, run_argmax)?;
                }
                LinearWeight::Bf16 { w, out_dim, in_dim } => {
                    let gemm_bf16 = self
                        .kernels
                        .gemm_bf16
                        .as_ref()
                        .context("BF16 lm_head requires BF16 canonical GEMM kernel")?;
                    let logits_bf16 = self
                        .logits_bf16
                        .as_ref()
                        .context("logits_bf16 allocated for BF16 lm_head")?;
                    launch_bf16_gemm(
                        stream,
                        gemm_bf16,
                        self.normed.device_ptr(stream).0,
                        w.device_ptr(stream).0,
                        logits_bf16.device_ptr(stream).0,
                        rows,
                        *out_dim,
                        *in_dim,
                    )?;
                    let mut raw_bf16 = vec![0u8; rows * vocab * 2];
                    stream.memcpy_dtoh(&logits_bf16.slice(0..rows * vocab * 2), &mut raw_bf16)?;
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

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "launches per-layer KV append and GQA attention for one slot slice across BF16 and NVFP4 caches"
    )]
    fn launch_layer_kv_attn_single(
        &self,
        layer: usize,
        g: AttnGeom,
        slot: usize,
        pos0: usize,
        global_base: usize,
        global_limit: usize,
        n_toks: usize,
        row_offset: usize,
        q_w: usize,
        kv_w: usize,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        let GenericMixerWeights::GqaAttn(ref attn) = self.layers[layer].mixer else {
            unreachable!("validated GQA weights");
        };
        let q_ptr = self.q_buf.device_ptr(stream).0 + (row_offset * q_w * 2) as u64;
        let k_ptr = self.k_buf.device_ptr(stream).0 + (row_offset * kv_w * 2) as u64;
        let v_ptr = self.v_buf.device_ptr(stream).0 + (row_offset * kv_w * 2) as u64;
        let g_ptr = self.gate_buf.device_ptr(stream).0 + (row_offset * q_w * 2) as u64;
        let o_ptr = self.attn_out.device_ptr(stream).0 + (row_offset * q_w * 2) as u64;
        let slot_limit = global_limit.max(pos0 + n_toks);

        match &self.kv_caches[layer] {
            LayerKvCache::SwaBf16 { k: kv_k, v: kv_v } => {
                let swa_off = (slot * self.swa_slot_bytes) as u64;
                self.launch_bf16_qk_append_single(
                    attn,
                    g,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    kv_k.device_ptr(stream).0 + swa_off,
                    kv_v.device_ptr(stream).0 + swa_off,
                    pos0,
                    n_toks,
                    self.swa_ring_cap,
                    true,
                )?;
                let attn_fn = self
                    .kernels
                    .gqa_attn_bf16
                    .as_ref()
                    .context("laminar_gqa_attn_bf16 required for SWA BF16 KV")?;
                launch_gqa_attn_bf16(
                    stream,
                    attn_fn,
                    q_ptr,
                    kv_k.device_ptr(stream).0 + swa_off,
                    kv_v.device_ptr(stream).0 + swa_off,
                    g_ptr,
                    o_ptr,
                    pos0,
                    n_toks,
                    g.n_q,
                    g.n_kv,
                    g.head_dim,
                    g.scale,
                    g.window,
                    self.swa_ring_cap,
                    true,
                    g.output_gate,
                )?;
            }
            LayerKvCache::GlobalBf16 { k: kv_k, v: kv_v } => {
                let g_off = (global_base * kv_w * 2) as u64;
                self.launch_bf16_qk_append_single(
                    attn,
                    g,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    kv_k.device_ptr(stream).0 + g_off,
                    kv_v.device_ptr(stream).0 + g_off,
                    pos0,
                    n_toks,
                    slot_limit,
                    false,
                )?;
                let attn_fn = self
                    .kernels
                    .gqa_attn_bf16
                    .as_ref()
                    .context("laminar_gqa_attn_bf16 required for Global BF16 KV")?;
                launch_gqa_attn_bf16(
                    stream,
                    attn_fn,
                    q_ptr,
                    kv_k.device_ptr(stream).0 + g_off,
                    kv_v.device_ptr(stream).0 + g_off,
                    g_ptr,
                    o_ptr,
                    pos0,
                    n_toks,
                    g.n_q,
                    g.n_kv,
                    g.head_dim,
                    g.scale,
                    0,
                    slot_limit,
                    false,
                    g.output_gate,
                )?;
            }
            LayerKvCache::GlobalNvfp4 {
                k_u8,
                k_sc,
                v_u8,
                v_sc,
            } => {
                let qk_fn = self
                    .kernels
                    .qk_norm_kv_nvfp4
                    .as_ref()
                    .context("laminar_qk_norm_kv_append_nvfp4 required for Global NVFP4 KV")?;
                let attn_fn = self
                    .kernels
                    .gqa_attn_nvfp4_splitk
                    .as_ref()
                    .context("laminar_gqa_attn_nvfp4_splitk required for Global NVFP4 KV")?;
                let reduce_fn = self
                    .kernels
                    .gqa_attn_splitk_reduce
                    .as_ref()
                    .context("laminar_gqa_attn_splitk_reduce required for Global NVFP4 KV")?;
                let data_off = (global_base * g.n_kv * 64) as u64;
                let sc_off = (global_base * g.n_kv * 8) as u64;
                let eps = g.weightless_eps(self.spec.final_norm.eps);
                let mut a = KernelArgs::default();
                a.arg(q_ptr)
                    .arg(k_ptr)
                    .arg(v_ptr)
                    .arg(k_u8.device_ptr(stream).0 + data_off)
                    .arg(k_sc.device_ptr(stream).0 + sc_off)
                    .arg(v_u8.device_ptr(stream).0 + data_off)
                    .arg(v_sc.device_ptr(stream).0 + sc_off)
                    .arg(pos0 as u32)
                    .arg(n_toks as u32)
                    .arg(g.n_q as u32)
                    .arg(g.n_kv as u32)
                    .arg(g.head_dim as u32)
                    .arg(eps);
                // SAFETY: matches `laminar_qk_norm_kv_append_nvfp4`.
                unsafe {
                    a.launch(
                        stream,
                        qk_fn,
                        lcfg(((g.n_q + g.n_kv) as u32, n_toks as u32, 1), (128, 1, 1)),
                    )?;
                }
                let n_splits = choose_attn_splits(pos0 + n_toks, n_toks);
                let mut b = KernelArgs::default();
                b.arg(q_ptr)
                    .arg(k_u8.device_ptr(stream).0 + data_off)
                    .arg(k_sc.device_ptr(stream).0 + sc_off)
                    .arg(v_u8.device_ptr(stream).0 + data_off)
                    .arg(v_sc.device_ptr(stream).0 + sc_off)
                    .arg(self.part_o.device_ptr(stream).0)
                    .arg(self.part_ml.device_ptr(stream).0)
                    .arg(pos0 as u32)
                    .arg(n_toks as u32)
                    .arg(g.n_q as u32)
                    .arg(g.n_kv as u32)
                    .arg(g.head_dim as u32)
                    .arg(g.scale)
                    .arg(n_splits);
                // SAFETY: matches `laminar_gqa_attn_nvfp4_splitk`.
                unsafe {
                    b.launch(
                        stream,
                        attn_fn,
                        lcfg((g.n_kv as u32, n_toks as u32, n_splits), (128, 1, 1)),
                    )?;
                }
                let mut r = KernelArgs::default();
                r.arg(self.part_o.device_ptr(stream).0)
                    .arg(self.part_ml.device_ptr(stream).0)
                    .arg(g_ptr)
                    .arg(o_ptr)
                    .arg(n_toks as u32)
                    .arg(g.n_q as u32)
                    .arg(g.head_dim as u32)
                    .arg(n_splits)
                    .arg(u32::from(g.output_gate));
                // SAFETY: matches `laminar_gqa_attn_splitk_reduce`.
                unsafe {
                    r.launch(
                        stream,
                        reduce_fn,
                        lcfg((g.n_q as u32, n_toks as u32, 1), (128, 1, 1)),
                    )?;
                }
            }
            LayerKvCache::None
            | LayerKvCache::Mamba2State { .. }
            | LayerKvCache::GdpState { .. }
            | LayerKvCache::DsaBf16 { .. } => {
                unreachable!("GQA layer must have KV cache");
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::similar_names,
        reason = "BF16 QK-norm + RoPE + KV append ABI"
    )]
    fn launch_bf16_qk_append_single(
        &self,
        attn: &GenericAttnWeights<CudaSlice<u8>>,
        g: AttnGeom,
        q_ptr: u64,
        k_ptr: u64,
        v_ptr: u64,
        kv_k_ptr: u64,
        kv_v_ptr: u64,
        pos0: usize,
        n_toks: usize,
        kv_cap: usize,
        is_ring: bool,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        match g.qk_norm {
            QkNormSpec::Weightless { eps, .. } => {
                let func = self
                    .kernels
                    .qk_norm_rope_kv_bf16
                    .as_ref()
                    .context("laminar_qk_norm_rope_kv_append_bf16 required")?;
                let mut a = KernelArgs::default();
                a.arg(q_ptr)
                    .arg(k_ptr)
                    .arg(v_ptr)
                    .arg(kv_k_ptr)
                    .arg(kv_v_ptr)
                    .arg(pos0 as u32)
                    .arg(n_toks as u32)
                    .arg(g.n_q as u32)
                    .arg(g.n_kv as u32)
                    .arg(g.head_dim as u32)
                    .arg(eps)
                    .arg(g.rope_theta)
                    .arg(g.use_rope)
                    .arg(kv_cap as u32)
                    .arg(u32::from(is_ring));
                // SAFETY: matches `laminar_qk_norm_rope_kv_append_bf16`.
                unsafe {
                    a.launch(
                        stream,
                        func,
                        lcfg(((g.n_q + g.n_kv) as u32, n_toks as u32, 1), (64, 1, 1)),
                    )
                }
            }
            QkNormSpec::RmsNorm { eps, .. } => {
                let qnw = attn.q_norm.as_ref().expect("q_norm loaded");
                let knw = attn.k_norm.as_ref().expect("k_norm loaded");
                let func = self
                    .kernels
                    .dflash_qk_norm_rope_kv
                    .as_ref()
                    .expect("guarded by use_gpu_qk");
                let mut a = KernelArgs::default();
                a.arg(q_ptr)
                    .arg(k_ptr)
                    .arg(v_ptr)
                    .arg(qnw.device_ptr(stream).0)
                    .arg(knw.device_ptr(stream).0)
                    .arg(kv_k_ptr)
                    .arg(kv_v_ptr)
                    .arg(pos0 as u32)
                    .arg(n_toks as u32)
                    .arg(g.n_q as u32)
                    .arg(g.n_kv as u32)
                    .arg(g.head_dim as u32)
                    .arg(eps)
                    .arg(g.rope_theta)
                    .arg(kv_cap as u32)
                    .arg(1u32)
                    .arg(1u32);
                // SAFETY: matches `laminar_dflash_qk_norm_rope_kv_append`.
                unsafe {
                    a.launch(
                        stream,
                        func,
                        lcfg(((g.n_q + g.n_kv) as u32, n_toks as u32, 1), (64, 1, 1)),
                    )
                }
            }
            _ => unreachable!("guarded by use_gpu_qk"),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches single-launch batched SWA BF16 and Global NVFP4 Split-K attention with generic fallback"
    )]
    fn launch_layer_kv_attn_batched(
        &self,
        layer: usize,
        g: AttnGeom,
        slots: &[usize],
        positions: &[usize],
        global_bases: &[usize],
        global_limits: &[usize],
        q_w: usize,
        kv_w: usize,
    ) -> Result<()> {
        let batch = slots.len();
        let first_slot = first_of_slot_run(slots);
        let weightless = matches!(g.qk_norm, QkNormSpec::Weightless { .. });

        match &self.kv_caches[layer] {
            LayerKvCache::SwaBf16 { k, v }
                if weightless
                    && let Some(first_slot) = first_slot
                    && self.kernels.qk_norm_rope_kv_bf16_batched.is_some()
                    && self.kernels.gqa_attn_bf16_batched.is_some() =>
            {
                let slot_len = self.swa_ring_cap * kv_w;
                self.launch_batched_bf16_attn(
                    k,
                    v,
                    g,
                    batch as u32,
                    g.window as u32,
                    self.swa_ring_cap as u32,
                    1,
                    slot_len as u32,
                    first_slot * slot_len * 2,
                )
            }
            LayerKvCache::GlobalNvfp4 {
                k_u8,
                k_sc,
                v_u8,
                v_sc,
            } if weightless
                && self.kernels.qk_norm_kv_nvfp4_batched.is_some()
                && self.kernels.gqa_attn_nvfp4_splitk_batched.is_some()
                && self.kernels.gqa_attn_splitk_reduce.is_some() =>
            {
                let max_seq_end = positions.iter().map(|&p| p + 1).max().unwrap_or(1);
                let n_splits = choose_attn_splits(max_seq_end, batch);
                self.launch_batched_global_nvfp4_attn(
                    k_u8,
                    k_sc,
                    v_u8,
                    v_sc,
                    g,
                    batch as u32,
                    n_splits,
                )
            }
            _ => {
                for (bi, (((&slot, &pos0), &g_base), &g_limit)) in slots
                    .iter()
                    .zip(positions.iter())
                    .zip(global_bases.iter())
                    .zip(global_limits.iter())
                    .enumerate()
                {
                    self.launch_layer_kv_attn_single(
                        layer, g, slot, pos0, g_base, g_limit, 1, bi, q_w, kv_w,
                    )?;
                }
                Ok(())
            }
        }
    }
}

impl DecoderBackend for CudaDecoderBackend {
    type VisionSpan = CudaSlice<u8>;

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

    fn kv_mode(&self) -> DecoderKvMode {
        self.kv_mode
    }

    fn stage_range(&self) -> StageRange {
        self.stage
    }

    fn dflash_spec(&self) -> Option<Dflash2Spec> {
        self.dflash.as_ref().map(Dflash2CudaState::spec)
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
        for (row, (&slot, &pos)) in slots.iter().zip(positions).enumerate() {
            let Some(df) = self.dflash.as_ref() else {
                return Ok(());
            };
            if df.must_flush_before(slot, pos) {
                self.flush_dflash_backlog(slot)?;
            }
            let stream = self.gpu.stream();
            if let Some(df) = self.dflash.as_mut() {
                df.stash_tap_row(stream, row, slot, pos)?;
            }
        }
        Ok(())
    }

    fn commit_dflash_context(&mut self, slot: usize, pos0: usize, n_toks: usize) -> Result<()> {
        self.flush_dflash_backlog(slot)?;
        self.commit_dflash_taps(false, slot, pos0, n_toks)
    }

    fn draft_dflash_block(
        &mut self,
        slot: usize,
        anchor: u32,
        temp: f32,
        rng: &mut u64,
    ) -> Result<Dflash2DraftStep> {
        self.flush_dflash_backlog(slot)?;
        let df = self
            .dflash
            .as_mut()
            .context("draft_dflash_block called without an attached DFlash-2 drafter")?;
        let df_kernels = self
            .kernels
            .dflash
            .as_ref()
            .context("DFlash-2 CUDA kernels not loaded")?;
        let ctx = DflashCudaCtx {
            stream: self.gpu.stream(),
            kernels: &self.kernels,
            df_kernels,
            target_spec: &self.spec,
            target_embed: self
                .embed_tokens
                .as_ref()
                .context("DFlash-2 requires full-stage embed_tokens")?,
            target_lm_head: self
                .lm_head
                .as_ref()
                .context("DFlash-2 requires full-stage lm_head")?,
            logits_f32: &self.logits_f32,
            use_w4a4: self.use_w4a4,
            lm_head_w4a4: self.lm_head_w4a4,
            act_q_u8: &self.act_q_u8,
            act_q_sc: &self.act_q_sc,
            act_q_outer: &self.act_q_outer,
        };
        df.draft_block(
            &ctx,
            &mut self.embed_staging,
            self.tok_buf.as_mut(),
            slot,
            anchor,
            temp,
            rng,
        )
    }

    fn read_dflash_cand_ids(&self) -> Result<Vec<u32>> {
        match self.dflash.as_ref() {
            Some(df) => df.read_cand_ids(self.gpu.stream()),
            None => Ok(Vec::new()),
        }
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
        let df_kernels = self
            .kernels
            .dflash
            .as_ref()
            .context("DFlash-2 CUDA kernels not loaded")?;
        df.verify_stochastic(
            self.gpu.stream(),
            df_kernels,
            &self.logits_f32,
            &mut self.verify_scratch,
            self.spec.vocab,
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

    fn wait_idle(&mut self) -> Result<()> {
        Ok(self.gpu.stream().synchronize()?)
    }

    fn after_vision_prefill(&mut self) {
        let _ = self.gpu.trim_mem_pool();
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
        let bytes = n_toks * self.spec.hidden * 2;
        ensure!(
            dst.len() == bytes,
            "read_hidden_bf16 dst len {} != expected {bytes}",
            dst.len()
        );
        self.gpu
            .stream()
            .memcpy_dtoh(&self.residual.slice(0..bytes), dst)?;
        Ok(())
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

    fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
        ensure!(self.stage.has_lm_head, "CUDA stage has no lm_head");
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
        ensure!(self.stage.has_lm_head, "CUDA stage has no lm_head");
        if self.host_logits_valid {
            return Ok(self.host_argmax_ids[..rows].to_vec());
        }
        let mut out = vec![0u32; rows];
        self.gpu
            .stream()
            .memcpy_dtoh(&self.argmax_ids.slice(0..rows), &mut out)?;
        Ok(out)
    }

    fn read_argmax_one(&self) -> Result<u32> {
        ensure!(self.stage.has_lm_head, "CUDA stage has no lm_head");
        if self.host_logits_valid {
            return Ok(self.host_argmax_ids[0]);
        }
        let mut out = [0u32; 1];
        self.gpu
            .stream()
            .memcpy_dtoh(&self.argmax_ids.slice(0..1), &mut out)?;
        Ok(out[0])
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
            .map_or_else(Vec::new, Dflash2CudaState::snapshot_layer_bytes)
    }

    fn copy_swa_snapshot_to_host(
        &mut self,
        slot: usize,
        snap: &mut SwaPrefixSnapshot,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        copy_layer_kv_snapshot_to_host(
            &self.kv_caches,
            self.swa_slot_bytes,
            slot,
            snap,
            |buf, start, end, dst| stream.memcpy_dtoh(&buf.slice(start..end), dst),
        )?;
        self.flush_dflash_backlog(slot)?;
        if let Some(df) = self.dflash.as_ref() {
            df.copy_snapshot_to_host(self.gpu.stream(), slot, snap)?;
        }
        Ok(())
    }

    fn restore_swa_snapshot_from_host(
        &mut self,
        slot: usize,
        snap: &SwaPrefixSnapshot,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        restore_layer_kv_snapshot_from_host(
            &mut self.kv_caches,
            self.swa_slot_bytes,
            slot,
            snap,
            |src, buf, start, end| stream.memcpy_htod(src, &mut buf.slice_mut(start..end)),
        )?;
        if let Some(df) = self.dflash.as_mut() {
            df.restore_snapshot_from_host(stream, slot, snap)?;
        }
        Ok(())
    }
}

const fn choose_attn_splits(seq_end: usize, n_toks: usize) -> u32 {
    if seq_end <= 512 {
        return 1;
    }
    let max_fit = (MAX_ATTN_PART_SLOTS / n_toks) as u32;
    let max_fit = if max_fit == 0 {
        1
    } else if max_fit > 64 {
        64
    } else {
        max_fit
    };
    let desired = if n_toks >= 128 {
        if seq_end >= 32_768 { 2 } else { 1 }
    } else if seq_end <= 2048 {
        4
    } else if seq_end <= 8192 {
        8
    } else if seq_end <= 32_768 {
        16
    } else if seq_end <= 131_072 {
        32
    } else {
        64
    };
    if desired < max_fit { desired } else { max_fit }
}

pub(super) const fn lcfg(grid_dim: (u32, u32, u32), block_dim: (u32, u32, u32)) -> LaunchConfig {
    LaunchConfig {
        grid_dim,
        block_dim,
        shared_mem_bytes: 0,
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
pub(super) fn launch_embed_nvfp4(
    stream: &CudaStream,
    func: &CudaFunction,
    toks_ptr: u64,
    emb: &Nvfp4Linear<CudaSlice<u8>>,
    out_ptr: u64,
    eps: f32,
    hidden: usize,
    n_toks: usize,
    apply_norm: bool,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(toks_ptr)
        .arg(emb.w_u8.device_ptr(stream).0)
        .arg(emb.sc_u8.device_ptr(stream).0)
        .arg(out_ptr)
        .arg(emb.gs2)
        .arg(eps)
        .arg(hidden as u32)
        .arg(n_toks as u32)
        .arg(u32::from(apply_norm));
    // SAFETY: matches `laminar_embed_nvfp4_bf16`.
    unsafe { a.launch(stream, func, lcfg((n_toks as u32, 1, 1), (256, 1, 1))) }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
pub(super) fn launch_rmsnorm(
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

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
fn launch_post_norm_add_rmsnorm(
    stream: &CudaStream,
    func: &CudaFunction,
    residual: u64,
    sub_out: u64,
    w_post: u64,
    w_next: u64,
    out_normed: u64,
    post_eps: f32,
    next_eps: f32,
    dim: u32,
    rows: u32,
    do_next: u32,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(residual)
        .arg(sub_out)
        .arg(w_post)
        .arg(w_next)
        .arg(out_normed)
        .arg(post_eps)
        .arg(next_eps)
        .arg(dim)
        .arg(rows)
        .arg(do_next);
    // SAFETY: matches `laminar_post_norm_add_rmsnorm_bf16`.
    unsafe { a.launch(stream, func, lcfg((rows, 1, 1), (256, 1, 1))) }
}

pub(super) fn launch_add_inplace(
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
            let nvfp4 = kernels
                .nvfp4
                .as_ref()
                .context("NVFP4 linear weight requires NVFP4 canonical kernels")?;
            launch_nvfp4_linear(stream, nvfp4, input, linear, output, rows)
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

pub(super) fn launch_nvfp4_linear(
    stream: &CudaStream,
    nvfp4: &Nvfp4CudaKernels,
    x: u64,
    w: &Nvfp4Linear<CudaSlice<u8>>,
    y: u64,
    m: usize,
) -> Result<()> {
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

#[expect(clippy::too_many_arguments, reason = "fused 4-way Q/K/V/Gate ABI")]
fn launch_nvfp4_qkvg_gemv(
    stream: &CudaStream,
    nvfp4: &Nvfp4CudaKernels,
    x: u64,
    wq: &Nvfp4Linear<CudaSlice<u8>>,
    wk: &Nvfp4Linear<CudaSlice<u8>>,
    wv: &Nvfp4Linear<CudaSlice<u8>>,
    wg: &Nvfp4Linear<CudaSlice<u8>>,
    yq: u64,
    yk: u64,
    yv: u64,
    yg: u64,
) -> Result<()> {
    let n_q = wq.out_dim as u32;
    let n_kv = wk.out_dim as u32;
    let total_blks = n_q.div_ceil(8) * 2 + n_kv.div_ceil(8) * 2;
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wg.w_u8.device_ptr(stream).0)
        .arg(wg.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yg)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wg.gs2)
        .arg(n_q)
        .arg(n_kv)
        .arg(wq.in_dim as u32);
    // SAFETY: matches `laminar_gemv_nvfp4_qkvg_bf16`.
    unsafe {
        a.launch(
            stream,
            &nvfp4.gemv_nvfp4_qkvg,
            lcfg((total_blks, 1, 1), (128, 1, 1)),
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "fused 4-way W4A16 Q/K/V/Gate ABI"
)]
fn launch_nvfp4_qkvg(
    stream: &CudaStream,
    nvfp4: &Nvfp4CudaKernels,
    x: u64,
    wq: &Nvfp4Linear<CudaSlice<u8>>,
    wk: &Nvfp4Linear<CudaSlice<u8>>,
    wv: &Nvfp4Linear<CudaSlice<u8>>,
    wg: &Nvfp4Linear<CudaSlice<u8>>,
    yq: u64,
    yk: u64,
    yv: u64,
    yg: u64,
    m: usize,
) -> Result<()> {
    let n_q = wq.out_dim as u32;
    let n_kv = wk.out_dim as u32;
    let total_blks = (n_q * 2 + n_kv * 2).div_ceil(16);
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wg.w_u8.device_ptr(stream).0)
        .arg(wg.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yg)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wg.gs2)
        .arg(m as u32)
        .arg(n_q)
        .arg(n_kv)
        .arg(wq.in_dim as u32);
    if m >= 32 {
        let prefill_blks = n_q.div_ceil(64) * 2 + n_kv.div_ceil(64) * 2;
        // SAFETY: matches `laminar_gemm_nvfp4_prefill_qkvg_bf16`.
        unsafe {
            a.launch(
                stream,
                &nvfp4.gemm_nvfp4_prefill_qkvg,
                lcfg((prefill_blks, (m as u32).div_ceil(64), 1), (128, 1, 1)),
            )
        }
    } else {
        // SAFETY: matches `laminar_gemm_nvfp4_qkvg_bf16` (2-warp 64t k256 Split-K).
        unsafe {
            a.launch(
                stream,
                &nvfp4.gemm_nvfp4_qkvg,
                lcfg((total_blks, (m as u32).div_ceil(16), 1), (64, 1, 1)),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "fused 3-way W4A16 Q/K/V ABI")]
pub(super) fn launch_nvfp4_qkv(
    stream: &CudaStream,
    nvfp4: &Nvfp4CudaKernels,
    x: u64,
    wq: &Nvfp4Linear<CudaSlice<u8>>,
    wk: &Nvfp4Linear<CudaSlice<u8>>,
    wv: &Nvfp4Linear<CudaSlice<u8>>,
    yq: u64,
    yk: u64,
    yv: u64,
    m: usize,
) -> Result<()> {
    let n_q = wq.out_dim as u32;
    let n_kv = wk.out_dim as u32;
    let total_blks = (n_q + n_kv * 2).div_ceil(16);
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yq)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wq.gs2)
        .arg(m as u32)
        .arg(n_q)
        .arg(n_kv)
        .arg(wq.in_dim as u32);
    // SAFETY: matches `laminar_gemm_nvfp4_qkvg_bf16`; grid.x covers only [0..n_q + 2*n_kv).
    unsafe {
        a.launch(
            stream,
            &nvfp4.gemm_nvfp4_qkvg,
            lcfg((total_blks, (m as u32).div_ceil(16), 1), (64, 1, 1)),
        )
    }
}

pub(super) fn launch_nvfp4_gate_up_swiglu(
    stream: &CudaStream,
    nvfp4: &Nvfp4CudaKernels,
    x: u64,
    w_gate: &Nvfp4Linear<CudaSlice<u8>>,
    w_up: &Nvfp4Linear<CudaSlice<u8>>,
    y: u64,
    m: usize,
) -> Result<()> {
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

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
pub(super) fn launch_quant_act_nvfp4(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    m: usize,
    k: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(x_u8)
        .arg(x_sc)
        .arg(x_outer)
        .arg(m as u32)
        .arg(k as u32);
    // SAFETY: matches `laminar_quant_act_nvfp4`.
    unsafe { a.launch(stream, func, lcfg((m as u32, 1, 1), (256, 1, 1))) }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
pub(super) fn launch_nvfp4_w4a4_linear(
    stream: &CudaStream,
    w4a4: &W4a4CudaKernels,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    w: &Nvfp4Linear<CudaSlice<u8>>,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x_u8)
        .arg(x_sc)
        .arg(x_outer)
        .arg(w.w_u8.device_ptr(stream).0)
        .arg(w.sc_u8.device_ptr(stream).0)
        .arg(y)
        .arg(w.gs2)
        .arg(m as u32)
        .arg(w.out_dim as u32)
        .arg(w.in_dim as u32);
    if m >= 32 {
        // SAFETY: matches `laminar_gemm_nvfp4_w4a4_prefill_bf16` (BM=128, BN=128, BK=128, 256t).
        unsafe {
            a.launch(
                stream,
                &w4a4.gemm_nvfp4_w4a4_prefill,
                lcfg(
                    (
                        (w.out_dim as u32).div_ceil(128),
                        (m as u32).div_ceil(128),
                        1,
                    ),
                    (256, 1, 1),
                ),
            )
        }
    } else {
        // SAFETY: matches `laminar_gemm_nvfp4_w4a4_bf16`.
        unsafe {
            a.launch(
                stream,
                &w4a4.gemm_nvfp4_w4a4,
                lcfg(
                    ((w.out_dim as u32).div_ceil(32), (m as u32).div_ceil(16), 1),
                    (128, 1, 1),
                ),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "fused 4-way W4A4 Q/K/V/Gate ABI")]
fn launch_nvfp4_w4a4_qkvg(
    stream: &CudaStream,
    w4a4: &W4a4CudaKernels,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    wq: &Nvfp4Linear<CudaSlice<u8>>,
    wk: &Nvfp4Linear<CudaSlice<u8>>,
    wv: &Nvfp4Linear<CudaSlice<u8>>,
    wg: &Nvfp4Linear<CudaSlice<u8>>,
    yq: u64,
    yk: u64,
    yv: u64,
    yg: u64,
    m: usize,
) -> Result<()> {
    let n_q = wq.out_dim as u32;
    let n_kv = wk.out_dim as u32;
    let total_blks = n_q.div_ceil(32) * 2 + n_kv.div_ceil(32) * 2;
    let mut a = KernelArgs::default();
    a.arg(x_u8)
        .arg(x_sc)
        .arg(x_outer)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wg.w_u8.device_ptr(stream).0)
        .arg(wg.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yg)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wg.gs2)
        .arg(m as u32)
        .arg(n_q)
        .arg(n_kv)
        .arg(wq.in_dim as u32);
    if m >= 32 {
        let prefill_blks = n_q.div_ceil(128) * 2 + n_kv.div_ceil(128) * 2;
        // SAFETY: matches `laminar_gemm_nvfp4_w4a4_prefill_qkvg_bf16`.
        unsafe {
            a.launch(
                stream,
                &w4a4.gemm_nvfp4_w4a4_prefill_qkvg,
                lcfg((prefill_blks, (m as u32).div_ceil(128), 1), (256, 1, 1)),
            )
        }
    } else {
        // SAFETY: matches `laminar_gemm_nvfp4_w4a4_qkvg_bf16`.
        unsafe {
            a.launch(
                stream,
                &w4a4.gemm_nvfp4_w4a4_qkvg,
                lcfg((total_blks, (m as u32).div_ceil(16), 1), (128, 1, 1)),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "fused W4A4 gate+up+SwiGLU ABI")]
pub(super) fn launch_nvfp4_w4a4_gate_up_swiglu(
    stream: &CudaStream,
    w4a4: &W4a4CudaKernels,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    w_gate: &Nvfp4Linear<CudaSlice<u8>>,
    w_up: &Nvfp4Linear<CudaSlice<u8>>,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x_u8)
        .arg(x_sc)
        .arg(x_outer)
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
    if m >= 32 {
        // SAFETY: matches `laminar_gemm_nvfp4_w4a4_prefill_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &w4a4.gemm_nvfp4_w4a4_prefill_gate_up_swiglu,
                lcfg(
                    (
                        (w_gate.out_dim as u32).div_ceil(64),
                        (m as u32).div_ceil(128),
                        1,
                    ),
                    (256, 1, 1),
                ),
            )
        }
    } else {
        // SAFETY: matches `laminar_gemm_nvfp4_w4a4_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &w4a4.gemm_nvfp4_w4a4_gate_up_swiglu,
                lcfg(
                    (
                        (w_gate.out_dim as u32).div_ceil(32),
                        (m as u32).div_ceil(16),
                        1,
                    ),
                    (128, 1, 1),
                ),
            )
        }
    }
}

fn launch_quant_act_fp8_e4m3(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    x_fp8: u64,
    x_scale: u64,
    m: usize,
    k: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x).arg(x_fp8).arg(x_scale).arg(m as u32).arg(k as u32);
    // SAFETY: matches `laminar_quant_act_fp8_e4m3`.
    unsafe { a.launch(stream, func, lcfg((m as u32, 1, 1), (256, 1, 1))) }
}

fn launch_nvfp4_w4a8_prefill_linear(
    stream: &CudaStream,
    w4a8: &W4a8CudaKernels,
    x_fp8: u64,
    x_scale: u64,
    w: &Nvfp4Linear<CudaSlice<u8>>,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x_fp8)
        .arg(x_scale)
        .arg(w.w_u8.device_ptr(stream).0)
        .arg(w.sc_u8.device_ptr(stream).0)
        .arg(y)
        .arg(w.gs2)
        .arg(m as u32)
        .arg(w.out_dim as u32)
        .arg(w.in_dim as u32);
    // SAFETY: matches `laminar_gemm_nvfp4_w4a8_prefill_bf16` (BM=128, BN=128, BK=64, 256t).
    unsafe {
        a.launch(
            stream,
            &w4a8.gemm_nvfp4_w4a8_prefill,
            lcfg(
                (
                    (w.out_dim as u32).div_ceil(128),
                    (m as u32).div_ceil(128),
                    1,
                ),
                (256, 1, 1),
            ),
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
fn launch_nvfp4_w4a8_prefill_qkvg(
    stream: &CudaStream,
    w4a8: &W4a8CudaKernels,
    x_fp8: u64,
    x_scale: u64,
    wq: &Nvfp4Linear<CudaSlice<u8>>,
    wk: &Nvfp4Linear<CudaSlice<u8>>,
    wv: &Nvfp4Linear<CudaSlice<u8>>,
    wg: &Nvfp4Linear<CudaSlice<u8>>,
    yq: u64,
    yk: u64,
    yv: u64,
    yg: u64,
    m: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x_fp8)
        .arg(x_scale)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wg.w_u8.device_ptr(stream).0)
        .arg(wg.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yg)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wg.gs2)
        .arg(m as u32)
        .arg(wq.out_dim as u32)
        .arg(wk.out_dim as u32)
        .arg(wq.in_dim as u32);
    let gx = (wq.out_dim as u32).div_ceil(128) * 2 + (wk.out_dim as u32).div_ceil(128) * 2;
    // SAFETY: matches `laminar_gemm_nvfp4_w4a8_prefill_qkvg_bf16`.
    unsafe {
        a.launch(
            stream,
            &w4a8.gemm_nvfp4_w4a8_prefill_qkvg,
            lcfg((gx, (m as u32).div_ceil(128), 1), (256, 1, 1)),
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
fn launch_nvfp4_w4a8_prefill_gate_up_swiglu(
    stream: &CudaStream,
    w4a8: &W4a8CudaKernels,
    x_fp8: u64,
    x_scale: u64,
    w_gate: &Nvfp4Linear<CudaSlice<u8>>,
    w_up: &Nvfp4Linear<CudaSlice<u8>>,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x_fp8)
        .arg(x_scale)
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
    // SAFETY: matches `laminar_gemm_nvfp4_w4a8_prefill_gate_up_swiglu_bf16`.
    unsafe {
        a.launch(
            stream,
            &w4a8.gemm_nvfp4_w4a8_prefill_gate_up_swiglu,
            lcfg(
                (
                    (w_gate.out_dim as u32).div_ceil(64),
                    (m as u32).div_ceil(128),
                    1,
                ),
                (256, 1, 1),
            ),
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "kernel ABI parameters"
)]
pub(super) fn launch_bf16_gemm_small_n(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    w: u64,
    y: u64,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(w)
        .arg(y)
        .arg(m as u32)
        .arg(n as u32)
        .arg(k as u32);
    // SAFETY: matches `laminar_gemm_bf16_small_n`.
    unsafe {
        a.launch(
            stream,
            func,
            lcfg(
                ((n as u32).div_ceil(4), (m as u32).div_ceil(2), 1),
                (256, 1, 1),
            ),
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "kernel ABI parameters"
)]
pub(super) fn launch_bf16_gemm(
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

#[cfg(test)]
mod tests {
    use std::{path::PathBuf, time::Instant};

    use cudarc::driver::sys;
    use siphon::{Checkpoint, MuseGlimmerConfig, SamplingParams};
    use siphon_kernels::canonical_bundle_spec_for_muse_glimmer;

    use crate::{
        host_sampling::sample_logits_host, nvfp4_host::HostNvfp4Table, weight_loader::ShardIndex,
    };

    use super::*;

    fn cuda_mem_used_bytes() -> Result<(usize, usize)> {
        let mut free = 0usize;
        let mut total = 0usize;
        // SAFETY: valid mutable pointers for CUDA driver memory query.
        unsafe { sys::cuMemGetInfo_v2(&raw mut free, &raw mut total) }
            .result()
            .context("cuMemGetInfo_v2")?;
        Ok((total.saturating_sub(free), total))
    }

    #[test]
    #[ignore = "requires CUDA GPU and SIPHON_MODEL pointing to Muse-Glimmer-1.5-30B-NVFP4"]
    fn cuda_host_embed_bit_exact_vs_gpu_kernel() -> Result<()> {
        let model_dir = PathBuf::from(
            std::env::var("SIPHON_MODEL")
                .context("set SIPHON_MODEL to Muse-Glimmer-1.5-30B-NVFP4 directory")?,
        );
        let cfg = MuseGlimmerConfig::load(&model_dir)?;
        let gpu = Gpu::new(0)?;
        let target = gpu.arch_caps().to_engine_target();
        let bundle_spec = canonical_bundle_spec_for_muse_glimmer();
        let cache = KernelJitCache::default_root();
        let artifact =
            cache.compile_canonical_cuda_bundle(&target, "laminar_embed_parity", &bundle_spec)?;
        let cubin_bytes = std::fs::read(&artifact.artifact_path)?;
        let module = load_module(gpu.context(), "laminar_embed_parity", &cubin_bytes)?;
        let embed_fn = module.load_function("laminar_embed_nvfp4_bf16")?;

        let ckpt = Checkpoint::open(&model_dir)?;
        let index = ShardIndex::from_checkpoint(ckpt);
        let pfx = cfg.weight_prefix();
        let h = cfg.hidden_size;
        let host_tbl = HostNvfp4Table::load(
            index.checkpoint(),
            &format!("{pfx}embed_tokens"),
            cfg.vocab_size,
            h,
        )?;
        let gpu_tbl = load_nvfp4_linear(
            &index,
            gpu.stream(),
            &format!("{pfx}embed_tokens"),
            cfg.vocab_size,
            h,
        )?;

        let test_toks: Vec<u32> = vec![
            0, 1, 42, 1024, 50_000, 100_000, 199_999, 200_000, 200_001, 200_008, 200_092, 201_818,
            201_818, 201_818, 202_047,
        ];
        let n = test_toks.len();
        let stream = gpu.stream();
        let d_toks = stream.clone_htod(&test_toks)?;
        let d_out = stream.alloc_zeros::<u8>(n * h * 2)?;

        for apply_norm in [false, true] {
            let mut host_out = vec![0u8; n * h * 2];
            host_tbl.dequant_rows_to_bf16_bytes(
                &test_toks,
                apply_norm,
                cfg.rms_norm_eps,
                &mut host_out,
            )?;

            launch_embed_nvfp4(
                stream,
                &embed_fn,
                d_toks.device_ptr(stream).0,
                &gpu_tbl,
                d_out.device_ptr(stream).0,
                cfg.rms_norm_eps,
                h,
                n,
                apply_norm,
            )?;
            let mut gpu_out = vec![0u8; n * h * 2];
            stream.memcpy_dtoh(&d_out, &mut gpu_out)?;

            let mut mismatches = 0usize;
            let mut max_ulp = 0u32;
            for (hc, gc) in host_out
                .as_chunks::<2>()
                .0
                .iter()
                .zip(gpu_out.as_chunks::<2>().0.iter())
            {
                let hb = u16::from_le_bytes(*hc);
                let gb = u16::from_le_bytes(*gc);
                if hb != gb {
                    mismatches += 1;
                    max_ulp = max_ulp.max(u32::from(hb.abs_diff(gb)));
                }
            }
            eprintln!(
                "[embed-parity] apply_norm={apply_norm}: mismatches={mismatches}/{}, max_bf16_ulp={max_ulp}",
                n * h
            );
            if apply_norm {
                assert!(
                    max_ulp <= 1,
                    "normed embed_tokens differed by >1 BF16 ULP ({max_ulp})"
                );
            } else {
                assert_eq!(mismatches, 0, "raw embed_tokens must be 100% bit-exact");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA GPU, SIPHON_MODEL, and SIPHON_DFLASH"]
    fn cuda_dflash2_4096_swa_wrap_64_token_greedy_parity() -> Result<()> {
        let model_dir = PathBuf::from(
            std::env::var("SIPHON_MODEL")
                .context("set SIPHON_MODEL to Muse-Glimmer-1.5-30B-NVFP4 directory")?,
        );
        let dflash_dir = PathBuf::from(
            std::env::var("SIPHON_DFLASH")
                .context("set SIPHON_DFLASH to Muse-Glimmer-1.5-30B-NVFP4-assistant directory")?,
        );
        let cfg = MuseGlimmerConfig::load(&model_dir)?;
        let mut model = GenericCudaDecoderModel::load_with_options(
            &model_dir,
            DecoderLoadOptions {
                capacity: 8192,
                max_batch: 1,
                kv_mode: DecoderKvMode::Nvfp4,
                dflash_dir: Some(&dflash_dir),
                device_ordinal: 0,
                stage: None,
                lora_dir: None,
                lora_scale: 1.0,
            },
        )?;

        // Build a deterministic 4096-token prompt (> 2048 so SWA ring wraps!).
        let base_prompt: Vec<u32> = vec![
            200_000, 128_000, 200_006, 9125, 200_007, 1500, 220, 330, 440, 550, 660, 770, 880, 990,
            1100, 1200,
        ];
        let mut prompt_ids = Vec::with_capacity(4096);
        prompt_ids.push(cfg.bos_token_id);
        while prompt_ids.len() < 4096 {
            let idx = prompt_ids.len();
            prompt_ids.push(base_prompt[idx % base_prompt.len()] % 50_000 + 100);
        }

        let greedy = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            seed: 42,
        };

        // 1. Plain M=1 greedy baseline (64 tokens)
        let mut rng_a = 42u64;
        let first_logits = model.prefill(&prompt_ids)?;
        let mut next = sample_logits_host(&first_logits, &greedy, &mut rng_a);
        let mut plain_toks = Vec::with_capacity(64);
        plain_toks.push(next);
        for _ in 1..64 {
            next = model.step_greedy(next)?;
            plain_toks.push(next);
        }

        // 2. DFlash-2 greedy speculative decode (64 tokens) starting at pos = 4096!
        model.reset();
        let mut rng_b = 42u64;
        let first_logits_s = model.prefill(&prompt_ids)?;
        let mut anchor = sample_logits_host(&first_logits_s, &greedy, &mut rng_b);
        let mut spec_toks = Vec::with_capacity(64);
        spec_toks.push(anchor);
        let mut total_acc = 0usize;
        let mut total_prop = 0usize;
        let mut rounds = 0usize;
        let t_dec = Instant::now();
        while spec_toks.len() < 64 {
            let res = model.step_dflash2(anchor, &greedy, &mut rng_b)?;
            total_acc += res.accepted_drafts;
            total_prop += res.proposed_drafts;
            rounds += 1;
            for &t in &res.emitted {
                if spec_toks.len() < 64 {
                    spec_toks.push(t);
                }
                anchor = t;
            }
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let matches = plain_toks
            .iter()
            .zip(&spec_toks)
            .filter(|(a, b)| a == b)
            .count();
        eprintln!(
            "[swa-wrap-4096-parity] matched={matches}/64 | rounds={rounds} | accept={total_acc}/{total_prop} ({:.2} tok/round) | speed={:.1} tok/s",
            63.0 / rounds.max(1) as f64,
            63.0 / dec_s.max(1e-9),
        );
        assert_eq!(
            plain_toks, spec_toks,
            "DFlash-2 diverged from plain M=1 decode after SWA-2048 wrap (matched {matches}/64)"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA GPU (>= 24 GiB), SIPHON_MODEL, and SIPHON_DFLASH"]
    fn cuda_1m_dflash2_vision_vram_and_4k_peak_proof() -> Result<()> {
        let model_dir = PathBuf::from(
            std::env::var("SIPHON_MODEL")
                .context("set SIPHON_MODEL to Muse-Glimmer-1.5-30B-NVFP4 directory")?,
        );
        let dflash_dir = PathBuf::from(
            std::env::var("SIPHON_DFLASH")
                .context("set SIPHON_DFLASH to Muse-Glimmer-1.5-30B-NVFP4-assistant directory")?,
        );
        let mut model = GenericCudaDecoderModel::load_with_options(
            &model_dir,
            DecoderLoadOptions {
                capacity: 1_048_576,
                max_batch: 1,
                kv_mode: DecoderKvMode::Nvfp4,
                dflash_dir: Some(&dflash_dir),
                device_ordinal: 0,
                stage: None,
                lora_dir: None,
                lora_scale: 1.0,
            },
        )?;
        model.attach_vision(&model_dir)?;

        let budget = model.vram_budget().expect("muse_glimmer vram budget");
        let idle_mem = model.backend().gpu.memory()?;
        let (idle_used, total_vram) = cuda_mem_used_bytes()?;
        let gib = 1024.0 * 1024.0 * 1024.0;
        let mib = 1024.0 * 1024.0;
        eprintln!(
            "[vram-1m-proof] IDLE: driver_used={:.3} GiB ({:.1} MiB) / {:.2} GiB | pool_used={:.3} GiB ({:.1} MiB) | actual_alloc={:.3} GiB | idle_bound={:.3} GiB | peak_4k_bound={:.3} GiB",
            idle_used as f64 / gib,
            idle_used as f64 / mib,
            total_vram as f64 / gib,
            idle_mem.pool_used as f64 / gib,
            idle_mem.pool_used as f64 / mib,
            model.actual_allocated_vram_bytes() as f64 / gib,
            budget.idle_vram_bytes() as f64 / gib,
            budget.worst_case_peak_vram_bytes() as f64 / gib,
        );

        // Synthesize a worst-case 4K (128x128 patches = 4096 merged tokens) image and monitor peak VRAM.
        let grid_h = 128usize;
        let grid_w = 128usize;
        let n_patches = grid_h * grid_w;
        let patches = vec![0.25_f32; n_patches * 1176];
        let img = siphon::muse_glimmer_vision::MuseGlimmerPreparedImage {
            grid_h,
            grid_w,
            merged_tokens: 4096,
            patches,
            hash: [7u8; 32],
        };

        // Measure VRAM right after reserving 16,384 patches + encoding 4K image.
        let vis = model
            .backend_mut()
            .vision
            .as_mut()
            .expect("vision attached");
        vis.reserve(n_patches)?;
        let (reserved_used, _) = cuda_mem_used_bytes()?;
        let out_emb = vis.encode_image_bf16(&img)?;
        let (post_encode_with_out_used, _) = cuda_mem_used_bytes()?;
        let post_encode_mem = model.backend().gpu.memory()?;
        drop(out_emb);
        model.backend().gpu.trim_mem_pool()?;
        let (after_drop_used, _) = cuda_mem_used_bytes()?;
        let after_drop_mem = model.backend().gpu.memory()?;

        let observed_peak = reserved_used.max(post_encode_with_out_used).max(idle_used);
        eprintln!(
            "[vram-1m-proof] 4K ENCODE: reserved_used={:.3} GiB ({:.1} MiB), post_encode_with_out={:.3} GiB ({:.1} MiB, pool_used={:.1} MiB), after_drop={:.3} GiB ({:.1} MiB, pool_used={:.1} MiB), peak_delta={:.1} MiB",
            reserved_used as f64 / gib,
            reserved_used as f64 / mib,
            post_encode_with_out_used as f64 / gib,
            post_encode_with_out_used as f64 / mib,
            post_encode_mem.pool_used as f64 / mib,
            after_drop_used as f64 / gib,
            after_drop_used as f64 / mib,
            after_drop_mem.pool_used as f64 / mib,
            observed_peak.saturating_sub(idle_used) as f64 / mib,
        );
        assert_eq!(
            after_drop_mem.pool_used, idle_mem.pool_used,
            "VisionScratch + output must return pool_used to exact idle level after drop"
        );
        let max_allowed_bytes: usize = 23_347 * 1024 * 1024; // 22.80 GiB
        assert!(
            observed_peak < max_allowed_bytes,
            "1M + DFlash-2 + 4K vision peak ({:.3} GiB) exceeded 22.8 GiB!",
            observed_peak as f64 / gib,
        );
        Ok(())
    }
}
