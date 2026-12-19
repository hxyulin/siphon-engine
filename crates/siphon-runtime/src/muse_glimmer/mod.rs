//! Native NVIDIA CUDA inference runtime for Meta Muse Glimmer 1.5 (`30B` dense
//! 3:1 SWA-2048 / global NoPE) with ModelOpt `W4A16_NVFP4` weights, 1M-context unit-scale
//! NVFP4 global KV cache (Split-K), and `DFlash-2` speculative decoding (NVFP4 & BF16 drafters).

use std::{path::Path, sync::Arc, time::Instant};

use anyhow::{Context as _, Result, bail, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr as _, LaunchConfig,
};
use safetensors::Dtype;
use siphon::{
    Checkpoint, MuseGlimmerConfig, MuseGlimmerDflashConfig, SamplingParams, vision::PreparedImage,
};
use siphon_kernels::{ModelKernelProfile, MuseGlimmerProfile};

use crate::{
    gpu::{Cubins, Gpu, KernelArgs},
    muse_glimmer_vision::MuseGlimmerVisionCuda,
};

/// Default prefill chunk size on NVIDIA CUDA GPUs.
pub const DEFAULT_MG_CUDA_PREFILL_CHUNK: usize = 512;

/// Maximum rows held simultaneously in the `[rows, vocab]` FP32 logits scratch buffer.
const MAX_MG_LOGIT_ROWS: usize = 64;

/// Maximum `n_toks * n_splits` slots allocated in the Split-K attention partial buffers.
const MAX_MG_ATTN_PART_SLOTS: usize = 1024;

/// Global NoPE KV cache precision for the 13 full-attention layers (39 SWA-2048 layers stay BF16).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MuseGlimmerKvMode {
    /// QAT-trained unit-scale NVFP4 (`block_size=16`, `global_scale=1.0`, `3,744 B/tok`, `3.66 GiB @ 1M`).
    #[default]
    Nvfp4,
    /// Unquantized BF16 global KV cache (`13,312 B/tok`).
    Bf16,
}

/// Result of one DFlash-2 speculative draft + target verify round.
#[derive(Debug, Clone)]
pub struct Dflash2StepResult {
    /// Committed tokens emitted in this round (`1..=16`: accepted drafts + 1 bonus/correction token).
    pub emitted: Vec<u32>,
    /// Number of draft tokens accepted (`0..=15`).
    pub accepted_drafts: usize,
    /// Number of draft tokens proposed (`15`).
    pub proposed_drafts: usize,
}

trait MgArg {
    fn push_arg(self, args: &mut KernelArgs);
}
impl MgArg for u64 {
    #[inline]
    fn push_arg(self, args: &mut KernelArgs) {
        args.u64(self);
    }
}
impl MgArg for u32 {
    #[inline]
    fn push_arg(self, args: &mut KernelArgs) {
        args.u32(self);
    }
}
impl MgArg for i32 {
    #[inline]
    fn push_arg(self, args: &mut KernelArgs) {
        args.i32(self);
    }
}
impl MgArg for f32 {
    #[inline]
    fn push_arg(self, args: &mut KernelArgs) {
        args.f32(self);
    }
}
trait KernelArgsExt {
    fn arg<T: MgArg>(&mut self, v: T) -> &mut Self;
}
impl KernelArgsExt for KernelArgs {
    #[inline]
    fn arg<T: MgArg>(&mut self, v: T) -> &mut Self {
        v.push_arg(self);
        self
    }
}

struct MgKernels {
    _module: Arc<CudaModule>,
    embed_nvfp4: CudaFunction,
    rmsnorm_bf16: CudaFunction,
    post_norm_add_rmsnorm: CudaFunction,
    gemv_nvfp4: CudaFunction,
    gemv_nvfp4_qkvg: CudaFunction,
    gemv_nvfp4_gate_up_swiglu: CudaFunction,
    gemm_nvfp4: CudaFunction,
    gemm_nvfp4_qkvg: CudaFunction,
    gemm_nvfp4_gate_up_swiglu: CudaFunction,
    gemm_nvfp4_prefill: CudaFunction,
    gemm_nvfp4_prefill_qkvg: CudaFunction,
    gemm_nvfp4_prefill_gate_up_swiglu: CudaFunction,
    quant_act_nvfp4: CudaFunction,
    gemm_nvfp4_w4a4: CudaFunction,
    gemm_nvfp4_w4a4_qkvg: CudaFunction,
    gemm_nvfp4_w4a4_gate_up_swiglu: CudaFunction,
    gemm_nvfp4_w4a4_prefill: CudaFunction,
    gemm_nvfp4_w4a4_prefill_qkvg: CudaFunction,
    gemm_nvfp4_w4a4_prefill_gate_up_swiglu: CudaFunction,
    lm_head_nvfp4_w4a4: CudaFunction,
    lm_head_nvfp4: CudaFunction,
    gemm_bf16: CudaFunction,
    qk_norm_rope_kv_bf16: CudaFunction,
    qk_norm_kv_nvfp4: CudaFunction,
    gqa_attn_bf16: CudaFunction,
    gqa_attn_nvfp4_splitk: CudaFunction,
    gqa_attn_splitk_reduce: CudaFunction,
    swiglu_bf16: CudaFunction,
    add_inplace_bf16: CudaFunction,
    argmax_f32: CudaFunction,
    sample_topkp_dflash: CudaFunction,
    dflash_qk_norm_rope_kv: CudaFunction,
    dflash_conv_apply: CudaFunction,
    dflash_attn_bf16: CudaFunction,
    dflash_topk_vocab: CudaFunction,
    dflash_selector_score: CudaFunction,
    dflash_pack_taps: CudaFunction,
}

impl MgKernels {
    fn load(ctx: &Arc<CudaContext>, modules: &Cubins<'_>) -> Result<Self> {
        let module = modules.load(ctx, "muse_glimmer", None)?;
        let f = |name: &str| modules.load_function(ctx, &module, name);
        Ok(Self {
            embed_nvfp4: f("mg_embed_nvfp4")?,
            rmsnorm_bf16: f("mg_rmsnorm_bf16")?,
            post_norm_add_rmsnorm: f("mg_post_norm_add_rmsnorm_bf16")?,
            gemv_nvfp4: f("mg_gemv_nvfp4_bf16")?,
            gemv_nvfp4_qkvg: f("mg_gemv_nvfp4_qkvg_bf16")?,
            gemv_nvfp4_gate_up_swiglu: f("mg_gemv_nvfp4_gate_up_swiglu_bf16")?,
            gemm_nvfp4: f("mg_gemm_nvfp4_bf16")?,
            gemm_nvfp4_qkvg: f("mg_gemm_nvfp4_qkvg_bf16")?,
            gemm_nvfp4_gate_up_swiglu: f("mg_gemm_nvfp4_gate_up_swiglu_bf16")?,
            gemm_nvfp4_prefill: f("mg_gemm_nvfp4_prefill_bf16")?,
            gemm_nvfp4_prefill_qkvg: f("mg_gemm_nvfp4_prefill_qkvg_bf16")?,
            gemm_nvfp4_prefill_gate_up_swiglu: f("mg_gemm_nvfp4_prefill_gate_up_swiglu_bf16")?,
            quant_act_nvfp4: f("mg_quant_act_nvfp4")?,
            gemm_nvfp4_w4a4: f("mg_gemm_nvfp4_w4a4_bf16")?,
            gemm_nvfp4_w4a4_qkvg: f("mg_gemm_nvfp4_w4a4_qkvg_bf16")?,
            gemm_nvfp4_w4a4_gate_up_swiglu: f("mg_gemm_nvfp4_w4a4_gate_up_swiglu_bf16")?,
            gemm_nvfp4_w4a4_prefill: f("mg_gemm_nvfp4_w4a4_prefill_bf16")?,
            gemm_nvfp4_w4a4_prefill_qkvg: f("mg_gemm_nvfp4_w4a4_prefill_qkvg_bf16")?,
            gemm_nvfp4_w4a4_prefill_gate_up_swiglu: f(
                "mg_gemm_nvfp4_w4a4_prefill_gate_up_swiglu_bf16",
            )?,
            lm_head_nvfp4_w4a4: f("mg_lm_head_nvfp4_w4a4_f32")?,
            lm_head_nvfp4: f("mg_lm_head_nvfp4_f32")?,
            gemm_bf16: f("mg_gemm_bf16")?,
            qk_norm_rope_kv_bf16: f("mg_qk_norm_rope_kv_append_bf16")?,
            qk_norm_kv_nvfp4: f("mg_qk_norm_kv_append_nvfp4")?,
            gqa_attn_bf16: f("mg_gqa_attn_bf16")?,
            gqa_attn_nvfp4_splitk: f("mg_gqa_attn_nvfp4_splitk")?,
            gqa_attn_splitk_reduce: f("mg_gqa_attn_splitk_reduce")?,
            swiglu_bf16: f("mg_swiglu_bf16")?,
            add_inplace_bf16: f("mg_add_inplace_bf16")?,
            argmax_f32: f("mg_argmax_f32")?,
            sample_topkp_dflash: f("mg_sample_topkp_dflash_f32")?,
            dflash_qk_norm_rope_kv: f("mg_dflash_qk_norm_rope_kv_append")?,
            dflash_conv_apply: f("mg_dflash_conv_apply")?,
            dflash_attn_bf16: f("mg_dflash_attn_bf16")?,
            dflash_topk_vocab: f("mg_dflash_topk_vocab")?,
            dflash_selector_score: f("mg_dflash_selector_score")?,
            dflash_pack_taps: f("mg_dflash_pack_taps")?,
            _module: module,
        })
    }
}

struct Nvfp4Linear {
    w_u8: CudaSlice<u8>,
    sc_u8: CudaSlice<u8>,
    gs2: f32,
    out_dim: usize,
    in_dim: usize,
}

impl Nvfp4Linear {
    fn byte_len(&self) -> usize {
        self.w_u8.len() + self.sc_u8.len()
    }
}

enum DflashLinear {
    Nvfp4(Nvfp4Linear),
    Bf16 {
        w: CudaSlice<u8>,
        out_dim: usize,
        in_dim: usize,
    },
}

impl DflashLinear {
    fn byte_len(&self) -> usize {
        match self {
            Self::Nvfp4(l) => l.byte_len(),
            Self::Bf16 { w, .. } => w.len(),
        }
    }
}

struct TargetLayerWeights {
    input_norm: CudaSlice<u8>,
    post_attn_norm: CudaSlice<u8>,
    pre_ffn_norm: CudaSlice<u8>,
    post_ffn_norm: CudaSlice<u8>,
    q_proj: Nvfp4Linear,
    k_proj: Nvfp4Linear,
    v_proj: Nvfp4Linear,
    gate_proj: Nvfp4Linear,
    o_proj: Nvfp4Linear,
    mlp_gate: Nvfp4Linear,
    mlp_up: Nvfp4Linear,
    mlp_down: Nvfp4Linear,
}

impl TargetLayerWeights {
    fn byte_len(&self) -> usize {
        self.input_norm.len()
            + self.post_attn_norm.len()
            + self.pre_ffn_norm.len()
            + self.post_ffn_norm.len()
            + self.q_proj.byte_len()
            + self.k_proj.byte_len()
            + self.v_proj.byte_len()
            + self.gate_proj.byte_len()
            + self.o_proj.byte_len()
            + self.mlp_gate.byte_len()
            + self.mlp_up.byte_len()
            + self.mlp_down.byte_len()
    }
}

struct TargetWeights {
    embed_tokens: Nvfp4Linear,
    layers: Vec<TargetLayerWeights>,
    final_norm: CudaSlice<u8>,
    lm_head: Nvfp4Linear,
    total_bytes: usize,
}

impl TargetWeights {
    fn load(stream: &Arc<CudaStream>, model_dir: &Path, cfg: &MuseGlimmerConfig) -> Result<Self> {
        let t0 = Instant::now();
        let ckpt = Checkpoint::open(model_dir)?;
        let pfx = cfg.weight_prefix();
        let h = cfg.hidden_size;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;

        let embed_tokens = load_nvfp4(
            stream,
            &ckpt,
            &format!("{pfx}embed_tokens"),
            cfg.vocab_size,
            h,
        )?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("{pfx}layers.{l}.");
            layers.push(TargetLayerWeights {
                input_norm: load_bf16(stream, &ckpt, &format!("{lp}input_layernorm.weight"), &[h])?,
                post_attn_norm: load_bf16(
                    stream,
                    &ckpt,
                    &format!("{lp}post_attention_layernorm.weight"),
                    &[h],
                )?,
                pre_ffn_norm: load_bf16(
                    stream,
                    &ckpt,
                    &format!("{lp}pre_feedforward_layernorm.weight"),
                    &[h],
                )?,
                post_ffn_norm: load_bf16(
                    stream,
                    &ckpt,
                    &format!("{lp}post_feedforward_layernorm.weight"),
                    &[h],
                )?,
                q_proj: load_nvfp4(stream, &ckpt, &format!("{lp}self_attn.q_proj"), q_w, h)?,
                k_proj: load_nvfp4(stream, &ckpt, &format!("{lp}self_attn.k_proj"), kv_w, h)?,
                v_proj: load_nvfp4(stream, &ckpt, &format!("{lp}self_attn.v_proj"), kv_w, h)?,
                gate_proj: load_nvfp4(stream, &ckpt, &format!("{lp}self_attn.gate_proj"), q_w, h)?,
                o_proj: load_nvfp4(stream, &ckpt, &format!("{lp}self_attn.o_proj"), h, q_w)?,
                mlp_gate: load_nvfp4(stream, &ckpt, &format!("{lp}mlp.gate_proj"), inter, h)?,
                mlp_up: load_nvfp4(stream, &ckpt, &format!("{lp}mlp.up_proj"), inter, h)?,
                mlp_down: load_nvfp4(stream, &ckpt, &format!("{lp}mlp.down_proj"), h, inter)?,
            });
        }
        let final_norm = load_bf16(stream, &ckpt, &format!("{pfx}norm.weight"), &[h])?;
        let lm_head = load_nvfp4(stream, &ckpt, "lm_head", cfg.vocab_size, h)?;
        stream.synchronize()?;

        let total_bytes = embed_tokens.byte_len()
            + layers
                .iter()
                .map(TargetLayerWeights::byte_len)
                .sum::<usize>()
            + final_norm.len()
            + lm_head.byte_len();
        eprintln!(
            "[muse-glimmer-cuda] loaded {} layers ({:.2} GiB W4A16_NVFP4 text weights) in {:.2}s",
            cfg.num_hidden_layers,
            total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );
        Ok(Self {
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            total_bytes,
        })
    }
}

struct DflashConvWeights {
    base_kernel: CudaSlice<u8>,
    kernel_projection: CudaSlice<u8>,
    proj_out_dim: usize,
}

struct DflashLayerWeights {
    input_norm: CudaSlice<u8>,
    post_attn_norm: CudaSlice<u8>,
    q_norm: CudaSlice<u8>,
    k_norm: CudaSlice<u8>,
    q_proj: DflashLinear,
    k_proj: DflashLinear,
    v_proj: DflashLinear,
    o_proj: DflashLinear,
    mlp_gate: DflashLinear,
    mlp_up: DflashLinear,
    mlp_down: DflashLinear,
    attn_conv: DflashConvWeights,
    mlp_conv: DflashConvWeights,
}

struct Dflash2CudaState {
    cfg: MuseGlimmerDflashConfig,
    fc: DflashLinear,
    hidden_norm: CudaSlice<u8>,
    final_norm: CudaSlice<u8>,
    layers: Vec<DflashLayerWeights>,
    sel_hidden_proj: CudaSlice<u8>,
    sel_pred_cb: CudaSlice<u8>,
    sel_succ_cb: CudaSlice<u8>,
    kv_k: Vec<CudaSlice<u8>>,
    kv_v: Vec<CudaSlice<u8>>,
    tap_bufs: Vec<CudaSlice<u8>>,
    packed_taps: CudaSlice<u8>,
    ctx_hidden: CudaSlice<u8>,
    ctx_k_tmp: CudaSlice<u8>,
    ctx_v_tmp: CudaSlice<u8>,
    blk_toks: CudaSlice<u32>,
    blk_h: CudaSlice<u8>,
    blk_norm: CudaSlice<u8>,
    blk_conv_delta: CudaSlice<u8>,
    blk_conv_in: CudaSlice<u8>,
    blk_conv_out: CudaSlice<u8>,
    blk_q: CudaSlice<u8>,
    blk_k: CudaSlice<u8>,
    blk_v: CudaSlice<u8>,
    blk_attn_out: CudaSlice<u8>,
    blk_o_out: CudaSlice<u8>,
    blk_gate: CudaSlice<u8>,
    blk_up: CudaSlice<u8>,
    blk_swiglu: CudaSlice<u8>,
    blk_down: CudaSlice<u8>,
    draft_logits: CudaSlice<f32>,
    top_ids: CudaSlice<u32>,
    top_vals: CudaSlice<f32>,
    h_proj: CudaSlice<u8>,
    sel_scores: CudaSlice<f32>,
    ctx_len: usize,
    total_bytes: usize,
}

impl Dflash2CudaState {
    #[expect(
        clippy::too_many_lines,
        reason = "loads all DFlash-2 weights and allocates block + SWA ring GPU buffers"
    )]
    fn load(
        stream: &Arc<CudaStream>,
        dir: &Path,
        target_cfg: &MuseGlimmerConfig,
        max_chunk: usize,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let cfg = MuseGlimmerDflashConfig::load(dir, target_cfg)?;
        let ckpt = Checkpoint::open(dir)?;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let num_groups = h / cfg.conv_group_size;
        let conv_coeffs = 2 * cfg.conv_kernel_size * num_groups;

        let fc = load_dflash_linear(stream, &ckpt, "fc", h, 5 * h, cfg.is_nvfp4)?;
        let hidden_norm = load_bf16(stream, &ckpt, "hidden_norm.weight", &[h])?;
        let final_norm = load_bf16(stream, &ckpt, "norm.weight", &[h])?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut w_bytes = fc.byte_len() + hidden_norm.len() + final_norm.len();
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("layers.{l}.");
            let load_conv = |name: &str| -> Result<DflashConvWeights> {
                Ok(DflashConvWeights {
                    base_kernel: load_bf16(
                        stream,
                        &ckpt,
                        &format!("{lp}{name}.base_kernel"),
                        &[2, cfg.conv_kernel_size, h],
                    )?,
                    kernel_projection: load_bf16(
                        stream,
                        &ckpt,
                        &format!("{lp}{name}.kernel_projection.weight"),
                        &[conv_coeffs, h],
                    )?,
                    proj_out_dim: conv_coeffs,
                })
            };
            let layer = DflashLayerWeights {
                input_norm: load_bf16(stream, &ckpt, &format!("{lp}input_layernorm.weight"), &[h])?,
                post_attn_norm: load_bf16(
                    stream,
                    &ckpt,
                    &format!("{lp}post_attention_layernorm.weight"),
                    &[h],
                )?,
                q_norm: load_bf16(
                    stream,
                    &ckpt,
                    &format!("{lp}self_attn.q_norm.weight"),
                    &[cfg.head_dim],
                )?,
                k_norm: load_bf16(
                    stream,
                    &ckpt,
                    &format!("{lp}self_attn.k_norm.weight"),
                    &[cfg.head_dim],
                )?,
                q_proj: load_dflash_linear(
                    stream,
                    &ckpt,
                    &format!("{lp}self_attn.q_proj"),
                    q_w,
                    h,
                    cfg.is_nvfp4,
                )?,
                k_proj: load_dflash_linear(
                    stream,
                    &ckpt,
                    &format!("{lp}self_attn.k_proj"),
                    kv_w,
                    h,
                    cfg.is_nvfp4,
                )?,
                v_proj: load_dflash_linear(
                    stream,
                    &ckpt,
                    &format!("{lp}self_attn.v_proj"),
                    kv_w,
                    h,
                    cfg.is_nvfp4,
                )?,
                o_proj: load_dflash_linear(
                    stream,
                    &ckpt,
                    &format!("{lp}self_attn.o_proj"),
                    h,
                    q_w,
                    cfg.is_nvfp4,
                )?,
                mlp_gate: load_dflash_linear(
                    stream,
                    &ckpt,
                    &format!("{lp}mlp.gate_proj"),
                    inter,
                    h,
                    cfg.is_nvfp4,
                )?,
                mlp_up: load_dflash_linear(
                    stream,
                    &ckpt,
                    &format!("{lp}mlp.up_proj"),
                    inter,
                    h,
                    cfg.is_nvfp4,
                )?,
                mlp_down: load_dflash_linear(
                    stream,
                    &ckpt,
                    &format!("{lp}mlp.down_proj"),
                    h,
                    inter,
                    cfg.is_nvfp4,
                )?,
                attn_conv: load_conv("attention_conv")?,
                mlp_conv: load_conv("mlp_conv")?,
            };
            w_bytes += layer.input_norm.len()
                + layer.post_attn_norm.len()
                + layer.q_norm.len()
                + layer.k_norm.len()
                + layer.q_proj.byte_len()
                + layer.k_proj.byte_len()
                + layer.v_proj.byte_len()
                + layer.o_proj.byte_len()
                + layer.mlp_gate.byte_len()
                + layer.mlp_up.byte_len()
                + layer.mlp_down.byte_len()
                + layer.attn_conv.base_kernel.len()
                + layer.attn_conv.kernel_projection.len()
                + layer.mlp_conv.base_kernel.len()
                + layer.mlp_conv.kernel_projection.len();
            layers.push(layer);
        }

        let sel_hidden_proj = load_bf16(
            stream,
            &ckpt,
            "candidate_selector.hidden_projection.weight",
            &[cfg.selector_rank, h],
        )?;
        let sel_pred_cb = load_bf16(
            stream,
            &ckpt,
            "candidate_selector.predecessor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;
        let sel_succ_cb = load_bf16(
            stream,
            &ckpt,
            "candidate_selector.successor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;
        w_bytes += sel_hidden_proj.len() + sel_pred_cb.len() + sel_succ_cb.len();

        let ring_bytes = cfg.sliding_window * kv_w * 2;
        let mut kv_k = Vec::with_capacity(cfg.num_hidden_layers);
        let mut kv_v = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            kv_k.push(stream.alloc_zeros::<u8>(ring_bytes)?);
            kv_v.push(stream.alloc_zeros::<u8>(ring_bytes)?);
        }
        let mut tap_bufs = Vec::with_capacity(5);
        for _ in 0..5 {
            tap_bufs.push(stream.alloc_zeros::<u8>(max_chunk * h * 2)?);
        }
        let b = cfg.block_size;
        let n_slots = cfg.num_draft_tokens();
        stream.synchronize()?;

        eprintln!(
            "[muse-glimmer-cuda] loaded DFlash-2 drafter ({} layers, {}, block={}, {:.2} GiB) in {:.2}s",
            cfg.num_hidden_layers,
            if cfg.is_nvfp4 { "W4A16_NVFP4" } else { "BF16" },
            cfg.block_size,
            w_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );

        Ok(Self {
            cfg,
            fc,
            hidden_norm,
            final_norm,
            layers,
            sel_hidden_proj,
            sel_pred_cb,
            sel_succ_cb,
            kv_k,
            kv_v,
            tap_bufs,
            packed_taps: stream.alloc_zeros::<u8>(max_chunk * 5 * h * 2)?,
            ctx_hidden: stream.alloc_zeros::<u8>(max_chunk * h * 2)?,
            ctx_k_tmp: stream.alloc_zeros::<u8>(max_chunk * kv_w * 2)?,
            ctx_v_tmp: stream.alloc_zeros::<u8>(max_chunk * kv_w * 2)?,
            blk_toks: stream.alloc_zeros::<u32>(b)?,
            blk_h: stream.alloc_zeros::<u8>(b * h * 2)?,
            blk_norm: stream.alloc_zeros::<u8>(b * h * 2)?,
            blk_conv_delta: stream.alloc_zeros::<u8>(b * conv_coeffs * 2)?,
            blk_conv_in: stream.alloc_zeros::<u8>(b * h * 2)?,
            blk_conv_out: stream.alloc_zeros::<u8>(b * h * 2)?,
            blk_q: stream.alloc_zeros::<u8>(b * q_w * 2)?,
            blk_k: stream.alloc_zeros::<u8>(b * kv_w * 2)?,
            blk_v: stream.alloc_zeros::<u8>(b * kv_w * 2)?,
            blk_attn_out: stream.alloc_zeros::<u8>(b * q_w * 2)?,
            blk_o_out: stream.alloc_zeros::<u8>(b * h * 2)?,
            blk_gate: stream.alloc_zeros::<u8>(b * inter * 2)?,
            blk_up: stream.alloc_zeros::<u8>(b * inter * 2)?,
            blk_swiglu: stream.alloc_zeros::<u8>(b * inter * 2)?,
            blk_down: stream.alloc_zeros::<u8>(b * h * 2)?,
            draft_logits: stream.alloc_zeros::<f32>(n_slots * target_cfg.vocab_size)?,
            top_ids: stream.alloc_zeros::<u32>(n_slots * 16)?,
            top_vals: stream.alloc_zeros::<f32>(n_slots * 16)?,
            h_proj: stream.alloc_zeros::<u8>(n_slots * 256 * 2)?,
            sel_scores: stream.alloc_zeros::<f32>(n_slots * 16 * 16)?,
            ctx_len: 0,
            total_bytes: w_bytes,
        })
    }
}

enum LayerKvCache {
    SwaBf16 {
        k: CudaSlice<u8>,
        v: CudaSlice<u8>,
    },
    GlobalBf16 {
        k: CudaSlice<u8>,
        v: CudaSlice<u8>,
    },
    GlobalNvfp4 {
        k_u8: CudaSlice<u8>,
        k_sc: CudaSlice<u8>,
        v_u8: CudaSlice<u8>,
        v_sc: CudaSlice<u8>,
    },
}

/// Exact GPU snapshot of the 39 SWA-2048 target rings and optional 5 DFlash-2 SWA rings
/// (~90 MiB VRAM total), enabling O(1) bit-exact multi-turn prefix reuse up to 1M tokens while
/// the 13 global linear KV layers stay untouched in place.
struct SwaPrefixSnapshot {
    tokens: Vec<u32>,
    swa_k: Vec<CudaSlice<u8>>,
    swa_v: Vec<CudaSlice<u8>>,
    dflash_k: Vec<CudaSlice<u8>>,
    dflash_v: Vec<CudaSlice<u8>>,
}

/// Complete NVIDIA CUDA runtime for Meta Muse Glimmer 1.5 (+ optional DFlash-2 & 1M NVFP4 KV).
pub struct MuseGlimmerCudaModel {
    gpu: Gpu,
    cfg: MuseGlimmerConfig,
    weights: TargetWeights,
    kernels: MgKernels,
    kv_mode: MuseGlimmerKvMode,
    capacity: usize,
    max_chunk: usize,
    pos: usize,
    live_tokens: Vec<u32>,
    swa_snap: Option<SwaPrefixSnapshot>,
    kv_caches: Vec<LayerKvCache>,
    tok_buf: CudaSlice<u32>,
    residual: CudaSlice<u8>,
    normed: CudaSlice<u8>,
    q_buf: CudaSlice<u8>,
    k_buf: CudaSlice<u8>,
    v_buf: CudaSlice<u8>,
    gate_buf: CudaSlice<u8>,
    attn_out: CudaSlice<u8>,
    sub_out: CudaSlice<u8>,
    mlp_act: CudaSlice<u8>,
    part_o: CudaSlice<f32>,
    part_ml: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    argmax_ids: CudaSlice<u32>,
    act_q_u8: CudaSlice<u8>,
    act_q_sc: CudaSlice<u8>,
    act_q_outer: CudaSlice<f32>,
    sample_draft_toks: CudaSlice<u32>,
    sample_q_rows: CudaSlice<f32>,
    sample_rng_u: CudaSlice<f32>,
    sample_out_accept: CudaSlice<u32>,
    sample_out_corr: CudaSlice<u32>,
    sample_out_bonus: CudaSlice<u32>,
    use_w4a4: bool,
    use_w4a4_mlp_prefill: bool,
    lm_head_w4a4: bool,
    dflash: Option<Dflash2CudaState>,
    vision: Option<MuseGlimmerVisionCuda>,
}

impl MuseGlimmerCudaModel {
    /// Creates a CUDA Muse Glimmer 1.5 engine with optional DFlash-2 drafter directory.
    #[expect(
        clippy::too_many_lines,
        reason = "loads Muse Glimmer config, weights, KV caches, and scratch buffers"
    )]
    pub fn new(
        model_dir: impl AsRef<Path>,
        dflash_dir: Option<&Path>,
        kv_mode: MuseGlimmerKvMode,
        capacity: usize,
    ) -> Result<Self> {
        let cfg = MuseGlimmerConfig::load(model_dir.as_ref())?;
        let gpu = Gpu::new(0)?;
        let profile = ModelKernelProfile::MuseGlimmer(MuseGlimmerProfile {
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            n_layers: cfg.num_hidden_layers,
            rms_norm_eps: cfg.rms_norm_eps,
        });
        let modules = Cubins::for_profile(&profile)?;
        let kernels = MgKernels::load(gpu.context(), &modules)?;
        let stream = gpu.stream();
        let weights = TargetWeights::load(stream, model_dir.as_ref(), &cfg)?;
        let max_chunk = DEFAULT_MG_CUDA_PREFILL_CHUNK;
        let cap = capacity.max(cfg.sliding_window);

        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;

        let mut kv_caches = Vec::with_capacity(cfg.num_hidden_layers);
        let mut kv_bytes = 0usize;
        for &is_swa in &cfg.is_sliding {
            if is_swa {
                let bytes = cfg.sliding_window * kv_w * 2;
                kv_bytes += bytes * 2;
                kv_caches.push(LayerKvCache::SwaBf16 {
                    k: stream.alloc_zeros::<u8>(bytes)?,
                    v: stream.alloc_zeros::<u8>(bytes)?,
                });
            } else {
                match kv_mode {
                    MuseGlimmerKvMode::Bf16 => {
                        let bytes = cap * kv_w * 2;
                        kv_bytes += bytes * 2;
                        kv_caches.push(LayerKvCache::GlobalBf16 {
                            k: stream.alloc_zeros::<u8>(bytes)?,
                            v: stream.alloc_zeros::<u8>(bytes)?,
                        });
                    }
                    MuseGlimmerKvMode::Nvfp4 => {
                        let data_bytes = cap * cfg.num_key_value_heads * 64;
                        let sc_bytes = cap * cfg.num_key_value_heads * 8;
                        kv_bytes += (data_bytes + sc_bytes) * 2;
                        kv_caches.push(LayerKvCache::GlobalNvfp4 {
                            k_u8: stream.alloc_zeros::<u8>(data_bytes)?,
                            k_sc: stream.alloc_zeros::<u8>(sc_bytes)?,
                            v_u8: stream.alloc_zeros::<u8>(data_bytes)?,
                            v_sc: stream.alloc_zeros::<u8>(sc_bytes)?,
                        });
                    }
                }
            }
        }
        eprintln!(
            "[muse-glimmer-cuda] allocated KV caches (cap={}, mode={:?}): {:.2} GiB VRAM",
            cap,
            kv_mode,
            kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        let part_slots = MAX_MG_ATTN_PART_SLOTS.max(max_chunk);
        let max_k = (5 * h).max(inter);
        // Exact k256 Split-K W4A16 (0-ULP, 1.58-1.61 TB/s on RTX 5090) is default for decode on
        // both sm_120a and sm_89; Blackwell QAT-exact W4A4 MLP prefill (601 TFLOPS) is default
        // on sm_120a (opt-out via SIPHON_MG_W4A4_PREFILL=0); full W4A4 remains opt-in via
        // SIPHON_MG_W4A4=1.
        let use_w4a4 = gpu.arch_caps().block_scaled_mma
            && std::env::var("SIPHON_MG_W4A4").ok().as_deref() == Some("1");
        let use_w4a4_mlp_prefill = gpu.arch_caps().block_scaled_mma
            && std::env::var("SIPHON_MG_W4A4_PREFILL").ok().as_deref() != Some("0");
        let lm_head_w4a4 =
            use_w4a4 && std::env::var("SIPHON_MG_LMHEAD_W4A16").ok().as_deref() != Some("1");
        let dflash = match dflash_dir {
            Some(dir) => Some(Dflash2CudaState::load(stream, dir, &cfg, max_chunk)?),
            None => None,
        };
        let logit_rows = MAX_MG_LOGIT_ROWS.min(max_chunk);
        let max_df_blk = dflash.as_ref().map_or(16, |d| d.cfg.block_size.max(16));
        let max_df_slots = max_df_blk.saturating_sub(1).max(1);
        let max_df_cand = dflash.as_ref().map_or(16, |d| d.cfg.selector_top_k.max(16));

        Ok(Self {
            tok_buf: stream.alloc_zeros::<u32>(max_chunk)?,
            residual: stream.alloc_zeros::<u8>(max_chunk * h * 2)?,
            normed: stream.alloc_zeros::<u8>(max_chunk * h * 2)?,
            q_buf: stream.alloc_zeros::<u8>(max_chunk * q_w * 2)?,
            k_buf: stream.alloc_zeros::<u8>(max_chunk * kv_w * 2)?,
            v_buf: stream.alloc_zeros::<u8>(max_chunk * kv_w * 2)?,
            gate_buf: stream.alloc_zeros::<u8>(max_chunk * q_w * 2)?,
            attn_out: stream.alloc_zeros::<u8>(max_chunk * q_w * 2)?,
            sub_out: stream.alloc_zeros::<u8>(max_chunk * h * 2)?,
            mlp_act: stream.alloc_zeros::<u8>(max_chunk * inter * 2)?,
            part_o: stream
                .alloc_zeros::<f32>(part_slots * cfg.num_attention_heads * cfg.head_dim)?,
            part_ml: stream.alloc_zeros::<f32>(part_slots * cfg.num_attention_heads * 2)?,
            logits: stream.alloc_zeros::<f32>(logit_rows * cfg.vocab_size)?,
            argmax_ids: stream.alloc_zeros::<u32>(logit_rows)?,
            act_q_u8: stream.alloc_zeros::<u8>(max_chunk * (max_k / 2))?,
            act_q_sc: stream.alloc_zeros::<u8>(max_chunk * (max_k / 16))?,
            act_q_outer: stream.alloc_zeros::<f32>(max_chunk)?,
            sample_draft_toks: stream.alloc_zeros::<u32>(max_df_slots)?,
            sample_q_rows: stream.alloc_zeros::<f32>(max_df_slots * max_df_cand)?,
            sample_rng_u: stream.alloc_zeros::<f32>(max_df_blk * 2)?,
            sample_out_accept: stream.alloc_zeros::<u32>(max_df_slots)?,
            sample_out_corr: stream.alloc_zeros::<u32>(max_df_slots)?,
            sample_out_bonus: stream.alloc_zeros::<u32>(1)?,
            use_w4a4,
            use_w4a4_mlp_prefill,
            lm_head_w4a4,
            gpu,
            cfg,
            weights,
            kernels,
            kv_mode,
            capacity: cap,
            max_chunk,
            pos: 0,
            live_tokens: Vec::new(),
            swa_snap: None,
            kv_caches,
            dflash,
            vision: None,
        })
    }

    /// GPU marketing name.
    #[must_use]
    pub fn device_name(&self) -> String {
        self.gpu
            .context()
            .name()
            .unwrap_or_else(|_| "CUDA GPU".to_owned())
    }

    /// Model configuration.
    #[must_use]
    pub const fn config(&self) -> &MuseGlimmerConfig {
        &self.cfg
    }

    /// Global KV mode.
    #[must_use]
    pub const fn kv_mode(&self) -> MuseGlimmerKvMode {
        self.kv_mode
    }

    /// Target + optional drafter weight bytes.
    #[must_use]
    pub fn total_weight_bytes(&self) -> usize {
        self.weights.total_bytes + self.dflash.as_ref().map_or(0, |d| d.total_bytes)
    }

    /// Whether a DFlash-2 speculative drafter is attached.
    #[must_use]
    pub const fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    /// Loads and attaches the Muse Glimmer 1.5 CUDA perception (vision) encoder from `model_dir`.
    pub fn attach_vision(&mut self, model_dir: impl AsRef<Path>) -> Result<()> {
        let vis = MuseGlimmerVisionCuda::load(&self.gpu, model_dir.as_ref())?;
        self.vision = Some(vis);
        Ok(())
    }

    /// Whether the Muse Glimmer 1.5 vision encoder is attached.
    #[must_use]
    pub const fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Current sequence position.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// Resets KV positions for a fresh sequence.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.live_tokens.clear();
        if let Some(df) = self.dflash.as_mut() {
            df.ctx_len = 0;
        }
    }

    /// Captures the 39 SWA-2048 target rings and optional 5 DFlash-2 SWA rings into the
    /// reusable GPU prefix snapshot (`~90 MiB` VRAM, `<0.1 ms` DtoD).
    fn capture_swa_snapshot(&mut self) -> Result<()> {
        let stream = self.gpu.stream();
        let swa_layers = self
            .kv_caches
            .iter()
            .filter(|c| matches!(c, LayerKvCache::SwaBf16 { .. }))
            .count();
        let df_layers = self.dflash.as_ref().map_or(0, |d| d.kv_k.len());

        if self.swa_snap.is_none() {
            let mut swa_k = Vec::with_capacity(swa_layers);
            let mut swa_v = Vec::with_capacity(swa_layers);
            for cache in &self.kv_caches {
                if let LayerKvCache::SwaBf16 { k, v } = cache {
                    swa_k.push(stream.alloc_zeros::<u8>(k.len())?);
                    swa_v.push(stream.alloc_zeros::<u8>(v.len())?);
                }
            }
            let mut dflash_k = Vec::with_capacity(df_layers);
            let mut dflash_v = Vec::with_capacity(df_layers);
            if let Some(df) = self.dflash.as_ref() {
                for (k, v) in df.kv_k.iter().zip(df.kv_v.iter()) {
                    dflash_k.push(stream.alloc_zeros::<u8>(k.len())?);
                    dflash_v.push(stream.alloc_zeros::<u8>(v.len())?);
                }
            }
            self.swa_snap = Some(SwaPrefixSnapshot {
                tokens: Vec::new(),
                swa_k,
                swa_v,
                dflash_k,
                dflash_v,
            });
        }

        let snap = self.swa_snap.as_mut().expect("initialized");
        snap.tokens.clear();
        snap.tokens.extend_from_slice(&self.live_tokens);
        let mut s_idx = 0usize;
        for cache in &self.kv_caches {
            if let LayerKvCache::SwaBf16 { k, v } = cache {
                stream.memcpy_dtod(k, &mut snap.swa_k[s_idx])?;
                stream.memcpy_dtod(v, &mut snap.swa_v[s_idx])?;
                s_idx += 1;
            }
        }
        if let Some(df) = self.dflash.as_ref() {
            for (i, (k, v)) in df.kv_k.iter().zip(df.kv_v.iter()).enumerate() {
                stream.memcpy_dtod(k, &mut snap.dflash_k[i])?;
                stream.memcpy_dtod(v, &mut snap.dflash_v[i])?;
            }
        }
        Ok(())
    }

    /// Restores the SWA target and DFlash-2 rings from `swa_snap` to rewind `self.pos` to
    /// `snap.tokens.len()` while keeping the 13 global linear KV layers intact in place.
    fn restore_swa_snapshot(&mut self) -> Result<usize> {
        let Some(snap) = self.swa_snap.as_ref() else {
            return Ok(0);
        };
        let snap_len = snap.tokens.len();
        let stream = self.gpu.stream();
        let mut s_idx = 0usize;
        for cache in &mut self.kv_caches {
            if let LayerKvCache::SwaBf16 { k, v } = cache {
                stream.memcpy_dtod(&snap.swa_k[s_idx], k)?;
                stream.memcpy_dtod(&snap.swa_v[s_idx], v)?;
                s_idx += 1;
            }
        }
        if let Some(df) = self.dflash.as_mut() {
            for (i, (k, v)) in df.kv_k.iter_mut().zip(df.kv_v.iter_mut()).enumerate() {
                stream.memcpy_dtod(&snap.dflash_k[i], k)?;
                stream.memcpy_dtod(&snap.dflash_v[i], v)?;
            }
            df.ctx_len = snap_len;
        }
        self.pos = snap_len;
        self.live_tokens.truncate(snap_len);
        Ok(snap_len)
    }

    /// Prefills `tokens` with exact in-place prefix caching (reusing the live KV state or the
    /// SWA+DFlash prefix snapshot whenever `tokens` strictly extends a cached prefix) and
    /// returns `(last_logits, cached_tokens)`.
    pub fn prefill_cached(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, usize)> {
        self.prefill_cached_with_images(tokens, tokens, &[])
    }

    /// Prefills `tokens` with optional multimodal images (`(prompt_offset, &PreparedImage)`) and
    /// exact prefix caching keyed by `cache_key` (same length as `tokens`, with `<|patch|>`
    /// tokens replaced by per-image hashes when images are present). Returns
    /// `(last_logits, cached_tokens)`.
    #[expect(
        clippy::too_many_lines,
        reason = "prefix cache lookup, selective vision encoding, and chunked prefill with SWA snapshot"
    )]
    pub fn prefill_cached_with_images(
        &mut self,
        tokens: &[u32],
        cache_key: &[u32],
        images: &[(usize, &PreparedImage)],
    ) -> Result<(Vec<f32>, usize)> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            cache_key.len() == tokens.len(),
            "cache_key length {} != tokens length {}",
            cache_key.len(),
            tokens.len()
        );
        ensure!(
            tokens.len() <= self.capacity,
            "prefill exceeds capacity {}",
            self.capacity
        );

        let swa_win = self.cfg.sliding_window;
        let lcp_live = self
            .live_tokens
            .iter()
            .zip(cache_key.iter())
            .take_while(|(a, b)| a == b)
            .count();

        // Exact reuse from live KV state:
        // - Always exact when `lcp_live == live_tokens.len()` (strict extension of live state).
        // - Also exact for any `lcp_live < tokens.len()` if `live_tokens.len() <= swa_win`
        //   (no SWA ring slot in `0..lcp_live` has been overwritten by wrap-around).
        let live_usable = if lcp_live > 0
            && lcp_live < tokens.len()
            && (lcp_live == self.live_tokens.len() || self.live_tokens.len() <= swa_win)
        {
            lcp_live
        } else {
            0
        };

        // Exact reuse from the 90 MiB SWA+DFlash snapshot:
        // Valid whenever `cache_key` strictly extends `snap.tokens` AND the 13 global linear KV
        // layers still hold `snap.tokens` untouched (`live_tokens[..snap_len] == snap.tokens`).
        let snap_usable = self.swa_snap.as_ref().map_or(0, |snap| {
            let n = snap.tokens.len();
            if n > 0
                && n < tokens.len()
                && self.live_tokens.len() >= n
                && self.live_tokens[..n] == snap.tokens[..]
                && cache_key[..n] == snap.tokens[..]
            {
                n
            } else {
                0
            }
        });

        let cached_tokens = if live_usable >= snap_usable && live_usable > 0 {
            self.pos = live_usable;
            self.live_tokens.truncate(live_usable);
            if let Some(df) = self.dflash.as_mut() {
                df.ctx_len = live_usable;
            }
            live_usable
        } else if snap_usable > 0 {
            self.restore_swa_snapshot()?
        } else {
            self.reset();
            0
        };

        // Encode only images that overlap the uncached suffix `[cached_tokens..tokens.len())`.
        let mut encoded_images: Vec<(usize, CudaSlice<u8>, usize)> = Vec::new();
        if !images.is_empty() {
            let need_any = images
                .iter()
                .any(|(off, img)| off.saturating_add(img.tokens()) > cached_tokens);
            if need_any {
                let vis = self.vision.as_mut().context(
                    "prompt contains images, but Muse Glimmer vision encoder is not loaded (start with --vision)",
                )?;
                for &(off, img) in images {
                    let n_vis = img.tokens();
                    if off.saturating_add(n_vis) > cached_tokens {
                        let emb = vis.encode_prepared_image_bf16(img)?;
                        encoded_images.push((off, emb, n_vis));
                    }
                }
            }
        }
        let vis_spans: Vec<(usize, &CudaSlice<u8>, usize)> = encoded_images
            .iter()
            .map(|(off, buf, n)| (*off, buf, *n))
            .collect();

        let suffix = &tokens[cached_tokens..];
        let key_suffix = &cache_key[cached_tokens..];
        // Capture a fresh SWA+DFlash snapshot at `tokens.len() - 1` (just before the final
        // prompt token, so retries and multi-turn continuations that alter or extend the
        // assistant turn header still get a full `(prompt_len - 1)` prefix cache hit!).
        if suffix.len() >= 2 {
            let split = suffix.len() - 1;
            self.prefill_chunks_with_vision(
                &suffix[..split],
                &key_suffix[..split],
                &vis_spans,
                false,
            )?;
            self.capture_swa_snapshot()?;
            let last_logits = self.prefill_chunks_with_vision(
                &suffix[split..],
                &key_suffix[split..],
                &vis_spans,
                true,
            )?;
            Ok((last_logits, cached_tokens))
        } else {
            if self.pos > 0
                && self
                    .swa_snap
                    .as_ref()
                    .is_none_or(|s| s.tokens.len() != self.pos)
            {
                self.capture_swa_snapshot()?;
            }
            let last_logits =
                self.prefill_chunks_with_vision(suffix, key_suffix, &vis_spans, true)?;
            Ok((last_logits, cached_tokens))
        }
    }

    fn prefill_chunks_with_vision(
        &mut self,
        tokens: &[u32],
        cache_keys: &[u32],
        vision_spans: &[(usize, &CudaSlice<u8>, usize)],
        return_last_logits: bool,
    ) -> Result<Vec<f32>> {
        let mut last_logits = Vec::new();
        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + self.max_chunk).min(tokens.len());
            let chunk = &tokens[offset..end];
            let key_chunk = &cache_keys[offset..end];
            let is_last = return_last_logits && end == tokens.len();
            let pos0 = self.pos;
            self.forward_target_chunk_with_vision(
                chunk,
                pos0,
                is_last,
                false,
                false,
                vision_spans,
            )?;
            if self.dflash.is_some() {
                self.commit_dflash_context(pos0, chunk.len())?;
            }
            self.pos += chunk.len();
            self.live_tokens.extend_from_slice(key_chunk);
            if is_last {
                let v = self.cfg.vocab_size;
                let mut host = vec![0.0_f32; v];
                self.gpu
                    .stream()
                    .memcpy_dtoh(&self.logits.slice(0..v), &mut host)?;
                last_logits = host;
            }
            offset = end;
        }
        Ok(last_logits)
    }

    /// Prefills `tokens` in chunks, committing DFlash-2 context KV if attached, and returns
    /// the last token's FP32 logits (`[vocab_size]`).
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            self.pos + tokens.len() <= self.capacity,
            "prefill exceeds capacity {}",
            self.capacity
        );
        let mut last_logits = Vec::new();
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = &tokens[offset..(offset + self.max_chunk).min(tokens.len())];
            let is_last = offset + chunk.len() == tokens.len();
            let pos0 = self.pos;
            self.forward_target_chunk(chunk, pos0, is_last, false, false)?;
            if self.dflash.is_some() {
                self.commit_dflash_context(pos0, chunk.len())?;
            }
            self.pos += chunk.len();
            self.live_tokens.extend_from_slice(chunk);
            if is_last {
                let v = self.cfg.vocab_size;
                let mut host = vec![0.0_f32; v];
                self.gpu
                    .stream()
                    .memcpy_dtoh(&self.logits.slice(0..v), &mut host)?;
                last_logits = host;
            }
            offset += chunk.len();
        }
        Ok(last_logits)
    }

    /// Prefills `tokens` and returns logits for EVERY position (`[tokens.len() * vocab_size]`).
    pub fn prefill_all_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            self.pos + tokens.len() <= self.capacity,
            "prefill exceeds capacity {}",
            self.capacity
        );
        let v = self.cfg.vocab_size;
        let logit_chunk = self.max_chunk.min(MAX_MG_LOGIT_ROWS);
        let mut all = Vec::with_capacity(tokens.len() * v);
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = &tokens[offset..(offset + logit_chunk).min(tokens.len())];
            let pos0 = self.pos;
            self.forward_target_chunk(chunk, pos0, true, true, false)?;
            self.pos += chunk.len();
            self.live_tokens.extend_from_slice(chunk);
            let mut host = vec![0.0_f32; chunk.len() * v];
            self.gpu
                .stream()
                .memcpy_dtoh(&self.logits.slice(0..chunk.len() * v), &mut host)?;
            all.extend_from_slice(&host);
            offset += chunk.len();
        }
        Ok(all)
    }

    /// Runs a single target decode step at `self.pos` and returns the FP32 logits vector.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        ensure!(self.pos < self.capacity, "KV capacity exceeded");
        let pos0 = self.pos;
        self.forward_target_chunk(&[token], pos0, true, true, false)?;
        if self.dflash.is_some() {
            self.commit_dflash_context(pos0, 1)?;
        }
        self.pos += 1;
        self.live_tokens.push(token);
        let v = self.cfg.vocab_size;
        let mut host = vec![0.0_f32; v];
        self.gpu
            .stream()
            .memcpy_dtoh(&self.logits.slice(0..v), &mut host)?;
        Ok(host)
    }

    /// Runs a single target decode step with GPU-side greedy argmax (copies only 4 bytes DtoH).
    pub fn step_greedy(&mut self, token: u32) -> Result<u32> {
        ensure!(self.pos < self.capacity, "KV capacity exceeded");
        let pos0 = self.pos;
        self.forward_target_chunk(&[token], pos0, true, true, true)?;
        if self.dflash.is_some() {
            self.commit_dflash_context(pos0, 1)?;
        }
        self.pos += 1;
        self.live_tokens.push(token);
        let mut out = [0u32; 1];
        self.gpu
            .stream()
            .memcpy_dtoh(&self.argmax_ids.slice(0..1), &mut out)?;
        Ok(out[0])
    }

    /// Runs one DFlash-2 speculative draft + target verify round anchored at `anchor_tok`.
    #[expect(
        clippy::too_many_lines,
        reason = "complete DFlash-2 draft, selector walk, target verify, and GPU top-k/top-p sampling round"
    )]
    pub fn step_dflash2(
        &mut self,
        anchor_tok: u32,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2StepResult> {
        let Some(df) = self.dflash.as_ref() else {
            bail!("step_dflash2 called without an attached DFlash-2 drafter");
        };
        let blk_size = df.cfg.block_size;
        let n_slots = df.cfg.num_draft_tokens();
        let top_k = df.cfg.selector_top_k;
        let vocab = self.cfg.vocab_size;

        if self.pos + blk_size > self.capacity {
            let logits = self.step(anchor_tok)?;
            let next = sample_logits_host(&logits, sampling, rng);
            return Ok(Dflash2StepResult {
                emitted: vec![next],
                accepted_drafts: 0,
                proposed_drafts: 0,
            });
        }

        self.run_dflash_draft_gpu(anchor_tok)?;

        let (cand_ids, scores) = {
            let df = self.dflash.as_ref().expect("checked");
            let mut ids = vec![0u32; n_slots * top_k];
            let mut sc = vec![0.0_f32; n_slots * top_k * top_k];
            let stream = self.gpu.stream();
            stream.memcpy_dtoh(&df.top_ids, &mut ids)?;
            stream.memcpy_dtoh(&df.sel_scores, &mut sc)?;
            (ids, sc)
        };
        let (draft_toks, draft_q_rows) = walk_selector_lattice(
            &cand_ids,
            &scores,
            n_slots,
            top_k,
            sampling.temperature,
            rng,
        );

        let mut verify_toks = Vec::with_capacity(blk_size);
        verify_toks.push(anchor_tok);
        verify_toks.extend_from_slice(&draft_toks);
        let pos0 = self.pos;
        let greedy = sampling.temperature <= 0.0;
        self.forward_target_chunk(&verify_toks, pos0, true, true, greedy)?;

        let mut emitted = Vec::with_capacity(blk_size);
        let mut accepted = 0usize;

        if greedy {
            let mut gpu_argmax = vec![0u32; blk_size];
            self.gpu
                .stream()
                .memcpy_dtoh(&self.argmax_ids.slice(0..blk_size), &mut gpu_argmax)?;
            for (e, &cand) in draft_toks.iter().enumerate() {
                let target_tok = gpu_argmax[e];
                if target_tok == cand {
                    emitted.push(cand);
                    accepted += 1;
                } else {
                    emitted.push(target_tok);
                    break;
                }
            }
            if accepted == n_slots {
                emitted.push(gpu_argmax[n_slots]);
            }
        } else {
            // GPU-side exact top-k/top-p/min-p coupled rejection sampling (124 B DtoH vs 12.93 MB).
            let mut flat_q = Vec::with_capacity(n_slots * top_k);
            for row in &draft_q_rows {
                flat_q.extend_from_slice(&row[..top_k]);
            }
            let mut rng_u = Vec::with_capacity(blk_size * 2);
            for _ in 0..(blk_size * 2) {
                rng_u.push(splitmix64_f32(rng));
            }
            let cand_ids_ptr = {
                let df = self.dflash.as_ref().expect("checked");
                df.top_ids.device_ptr(self.gpu.stream()).0
            };
            let stream = self.gpu.stream();
            stream.memcpy_htod(
                &draft_toks,
                &mut self.sample_draft_toks.slice_mut(0..n_slots),
            )?;
            stream.memcpy_htod(
                &flat_q,
                &mut self.sample_q_rows.slice_mut(0..n_slots * top_k),
            )?;
            stream.memcpy_htod(&rng_u, &mut self.sample_rng_u.slice_mut(0..blk_size * 2))?;

            let mut sa = KernelArgs::default();
            sa.arg(self.logits.device_ptr(stream).0)
                .arg(cand_ids_ptr)
                .arg(self.sample_draft_toks.device_ptr(stream).0)
                .arg(self.sample_q_rows.device_ptr(stream).0)
                .arg(self.sample_rng_u.device_ptr(stream).0)
                .arg(self.sample_out_accept.device_ptr(stream).0)
                .arg(self.sample_out_corr.device_ptr(stream).0)
                .arg(self.sample_out_bonus.device_ptr(stream).0)
                .arg(blk_size as u32)
                .arg(n_slots as u32)
                .arg(vocab as u32)
                .arg(top_k as u32)
                .arg(sampling.temperature)
                .arg(sampling.top_k)
                .arg(sampling.top_p)
                .arg(sampling.min_p);
            // SAFETY: matches `mg_sample_topkp_dflash_f32` in `stdlib/muse_glimmer.lam`.
            unsafe {
                sa.launch(
                    stream,
                    &self.kernels.sample_topkp_dflash,
                    lcfg((blk_size as u32, 1, 1), (256, 1, 1)),
                )?;
            }

            let mut acc_flags = vec![0u32; n_slots];
            let mut corr_toks = vec![0u32; n_slots];
            let mut bonus_tok = [0u32; 1];
            stream.memcpy_dtoh(&self.sample_out_accept.slice(0..n_slots), &mut acc_flags)?;
            stream.memcpy_dtoh(&self.sample_out_corr.slice(0..n_slots), &mut corr_toks)?;
            stream.memcpy_dtoh(&self.sample_out_bonus.slice(0..1), &mut bonus_tok)?;

            for (e, &cand) in draft_toks.iter().enumerate() {
                if acc_flags[e] != 0 {
                    emitted.push(cand);
                    accepted += 1;
                } else {
                    emitted.push(corr_toks[e]);
                    break;
                }
            }
            if accepted == n_slots {
                emitted.push(bonus_tok[0]);
            }
        }

        let n_commit = accepted + 1;
        self.commit_dflash_context(pos0, n_commit)?;
        self.pos += n_commit;
        self.live_tokens.extend_from_slice(&verify_toks[..n_commit]);

        Ok(Dflash2StepResult {
            emitted,
            accepted_drafts: accepted,
            proposed_drafts: n_slots,
        })
    }

    fn forward_target_chunk(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        self.forward_target_chunk_with_vision(
            tokens,
            pos0,
            compute_logits,
            all_rows_logits,
            run_argmax,
            &[],
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "launches full 52-layer Muse Glimmer CUDA forward pass on one stream"
    )]
    fn forward_target_chunk_with_vision(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        vision_spans: &[(usize, &CudaSlice<u8>, usize)],
    ) -> Result<()> {
        let n_toks = tokens.len();
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let stream = self.gpu.stream();
        let w4a4_on = self.use_w4a4 && n_toks > 1;
        let aq_u8 = self.act_q_u8.device_ptr(stream).0;
        let aq_sc = self.act_q_sc.device_ptr(stream).0;
        let aq_out = self.act_q_outer.device_ptr(stream).0;

        stream.memcpy_htod(tokens, &mut self.tok_buf.slice_mut(0..n_toks))?;

        // 1. NVFP4 embed_tokens + weightless RMSNorm (apply_norm = 1)
        let mut args = KernelArgs::default();
        args.arg(self.tok_buf.device_ptr(stream).0)
            .arg(self.weights.embed_tokens.w_u8.device_ptr(stream).0)
            .arg(self.weights.embed_tokens.sc_u8.device_ptr(stream).0)
            .arg(self.residual.device_ptr(stream).0)
            .arg(self.weights.embed_tokens.gs2)
            .arg(self.cfg.rms_norm_eps)
            .arg(h as u32)
            .arg(n_toks as u32)
            .arg(1u32);
        // SAFETY: arguments match `mg_embed_nvfp4` signature in `stdlib/muse_glimmer.lam`.
        unsafe {
            args.launch(
                stream,
                &self.kernels.embed_nvfp4,
                lcfg((n_toks as u32, 1, 1), (256, 1, 1)),
            )?;
        }

        // Splice encoded vision patch embeddings (already weightless-RMSNormed BF16) over any
        // `<|patch|>` token positions overlapping `[pos0, pos0 + n_toks)`.
        if !vision_spans.is_empty() {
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

        // Initial input_layernorm for layer 0 (centered +1)
        launch_rmsnorm(
            stream,
            &self.kernels.rmsnorm_bf16,
            self.residual.device_ptr(stream).0,
            self.weights.layers[0].input_norm.device_ptr(stream).0,
            self.normed.device_ptr(stream).0,
            self.cfg.rms_norm_eps,
            h as u32,
            n_toks as u32,
            1,
        )?;

        let tap_ids: Vec<usize> = self
            .dflash
            .as_ref()
            .map(|d| d.cfg.target_layer_ids.clone())
            .unwrap_or_default();

        for l in 0..self.cfg.num_hidden_layers {
            if let Some(tap_idx) = tap_ids.iter().position(|&id| id == l)
                && let Some(df) = self.dflash.as_mut()
            {
                let bytes = n_toks * h * 2;
                stream.memcpy_dtod(
                    &self.residual.slice(0..bytes),
                    &mut df.tap_bufs[tap_idx].slice_mut(0..bytes),
                )?;
            }

            let lw = &self.weights.layers[l];
            let is_swa = self.cfg.is_sliding[l];

            if n_toks == 1 {
                launch_nvfp4_qkvg_gemv(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    &lw.q_proj,
                    &lw.k_proj,
                    &lw.v_proj,
                    &lw.gate_proj,
                    self.q_buf.device_ptr(stream).0,
                    self.k_buf.device_ptr(stream).0,
                    self.v_buf.device_ptr(stream).0,
                    self.gate_buf.device_ptr(stream).0,
                )?;
            } else if w4a4_on {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.normed.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    h,
                )?;
                launch_nvfp4_w4a4_qkvg(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    &lw.q_proj,
                    &lw.k_proj,
                    &lw.v_proj,
                    &lw.gate_proj,
                    self.q_buf.device_ptr(stream).0,
                    self.k_buf.device_ptr(stream).0,
                    self.v_buf.device_ptr(stream).0,
                    self.gate_buf.device_ptr(stream).0,
                    n_toks,
                )?;
            } else {
                launch_nvfp4_qkvg(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    &lw.q_proj,
                    &lw.k_proj,
                    &lw.v_proj,
                    &lw.gate_proj,
                    self.q_buf.device_ptr(stream).0,
                    self.k_buf.device_ptr(stream).0,
                    self.v_buf.device_ptr(stream).0,
                    self.gate_buf.device_ptr(stream).0,
                    n_toks,
                )?;
            }

            match &self.kv_caches[l] {
                LayerKvCache::SwaBf16 { k: kv_k, v: kv_v } => {
                    let mut a = KernelArgs::default();
                    a.arg(self.q_buf.device_ptr(stream).0)
                        .arg(self.k_buf.device_ptr(stream).0)
                        .arg(self.v_buf.device_ptr(stream).0)
                        .arg(kv_k.device_ptr(stream).0)
                        .arg(kv_v.device_ptr(stream).0)
                        .arg(pos0 as u32)
                        .arg(n_toks as u32)
                        .arg(self.cfg.num_attention_heads as u32)
                        .arg(self.cfg.num_key_value_heads as u32)
                        .arg(self.cfg.head_dim as u32)
                        .arg(self.cfg.rms_norm_eps)
                        .arg(self.cfg.rope_theta)
                        .arg(u32::from(is_swa))
                        .arg(self.cfg.sliding_window as u32)
                        .arg(1u32);
                    // SAFETY: matches `mg_qk_norm_rope_kv_append_bf16`.
                    unsafe {
                        a.launch(
                            stream,
                            &self.kernels.qk_norm_rope_kv_bf16,
                            lcfg(
                                (
                                    (self.cfg.num_attention_heads + self.cfg.num_key_value_heads)
                                        as u32,
                                    n_toks as u32,
                                    1,
                                ),
                                (64, 1, 1),
                            ),
                        )?;
                    }
                    let mut b = KernelArgs::default();
                    b.arg(self.q_buf.device_ptr(stream).0)
                        .arg(kv_k.device_ptr(stream).0)
                        .arg(kv_v.device_ptr(stream).0)
                        .arg(self.gate_buf.device_ptr(stream).0)
                        .arg(self.attn_out.device_ptr(stream).0)
                        .arg(pos0 as u32)
                        .arg(n_toks as u32)
                        .arg(self.cfg.num_attention_heads as u32)
                        .arg(self.cfg.num_key_value_heads as u32)
                        .arg(self.cfg.head_dim as u32)
                        .arg(self.cfg.attn_scale())
                        .arg(self.cfg.sliding_window as u32)
                        .arg(self.cfg.sliding_window as u32)
                        .arg(1u32)
                        .arg(1u32);
                    // SAFETY: matches `mg_gqa_attn_bf16` (4-warp GQA-16 Tensor Core).
                    unsafe {
                        b.launch(
                            stream,
                            &self.kernels.gqa_attn_bf16,
                            lcfg(
                                (self.cfg.num_key_value_heads as u32, n_toks as u32, 1),
                                (128, 1, 1),
                            ),
                        )?;
                    }
                }
                LayerKvCache::GlobalBf16 { k: kv_k, v: kv_v } => {
                    let mut a = KernelArgs::default();
                    a.arg(self.q_buf.device_ptr(stream).0)
                        .arg(self.k_buf.device_ptr(stream).0)
                        .arg(self.v_buf.device_ptr(stream).0)
                        .arg(kv_k.device_ptr(stream).0)
                        .arg(kv_v.device_ptr(stream).0)
                        .arg(pos0 as u32)
                        .arg(n_toks as u32)
                        .arg(self.cfg.num_attention_heads as u32)
                        .arg(self.cfg.num_key_value_heads as u32)
                        .arg(self.cfg.head_dim as u32)
                        .arg(self.cfg.rms_norm_eps)
                        .arg(self.cfg.rope_theta)
                        .arg(0u32)
                        .arg(self.capacity as u32)
                        .arg(0u32);
                    // SAFETY: matches `mg_qk_norm_rope_kv_append_bf16`.
                    unsafe {
                        a.launch(
                            stream,
                            &self.kernels.qk_norm_rope_kv_bf16,
                            lcfg(
                                (
                                    (self.cfg.num_attention_heads + self.cfg.num_key_value_heads)
                                        as u32,
                                    n_toks as u32,
                                    1,
                                ),
                                (64, 1, 1),
                            ),
                        )?;
                    }
                    let mut b = KernelArgs::default();
                    b.arg(self.q_buf.device_ptr(stream).0)
                        .arg(kv_k.device_ptr(stream).0)
                        .arg(kv_v.device_ptr(stream).0)
                        .arg(self.gate_buf.device_ptr(stream).0)
                        .arg(self.attn_out.device_ptr(stream).0)
                        .arg(pos0 as u32)
                        .arg(n_toks as u32)
                        .arg(self.cfg.num_attention_heads as u32)
                        .arg(self.cfg.num_key_value_heads as u32)
                        .arg(self.cfg.head_dim as u32)
                        .arg(self.cfg.attn_scale())
                        .arg(0u32)
                        .arg(self.capacity as u32)
                        .arg(0u32)
                        .arg(1u32);
                    // SAFETY: matches `mg_gqa_attn_bf16` (4-warp GQA-16 Tensor Core).
                    unsafe {
                        b.launch(
                            stream,
                            &self.kernels.gqa_attn_bf16,
                            lcfg(
                                (self.cfg.num_key_value_heads as u32, n_toks as u32, 1),
                                (128, 1, 1),
                            ),
                        )?;
                    }
                }
                LayerKvCache::GlobalNvfp4 {
                    k_u8,
                    k_sc,
                    v_u8,
                    v_sc,
                } => {
                    let mut a = KernelArgs::default();
                    a.arg(self.q_buf.device_ptr(stream).0)
                        .arg(self.k_buf.device_ptr(stream).0)
                        .arg(self.v_buf.device_ptr(stream).0)
                        .arg(k_u8.device_ptr(stream).0)
                        .arg(k_sc.device_ptr(stream).0)
                        .arg(v_u8.device_ptr(stream).0)
                        .arg(v_sc.device_ptr(stream).0)
                        .arg(pos0 as u32)
                        .arg(n_toks as u32)
                        .arg(self.cfg.num_attention_heads as u32)
                        .arg(self.cfg.num_key_value_heads as u32)
                        .arg(self.cfg.head_dim as u32)
                        .arg(self.cfg.rms_norm_eps);
                    // SAFETY: matches `mg_qk_norm_kv_append_nvfp4`.
                    unsafe {
                        a.launch(
                            stream,
                            &self.kernels.qk_norm_kv_nvfp4,
                            lcfg(
                                (
                                    (self.cfg.num_attention_heads + self.cfg.num_key_value_heads)
                                        as u32,
                                    n_toks as u32,
                                    1,
                                ),
                                (128, 1, 1),
                            ),
                        )?;
                    }
                    let seq_end = pos0 + n_toks;
                    let n_splits = choose_attn_splits(seq_end, n_toks);
                    let mut b = KernelArgs::default();
                    b.arg(self.q_buf.device_ptr(stream).0)
                        .arg(k_u8.device_ptr(stream).0)
                        .arg(k_sc.device_ptr(stream).0)
                        .arg(v_u8.device_ptr(stream).0)
                        .arg(v_sc.device_ptr(stream).0)
                        .arg(self.part_o.device_ptr(stream).0)
                        .arg(self.part_ml.device_ptr(stream).0)
                        .arg(pos0 as u32)
                        .arg(n_toks as u32)
                        .arg(self.cfg.num_attention_heads as u32)
                        .arg(self.cfg.num_key_value_heads as u32)
                        .arg(self.cfg.head_dim as u32)
                        .arg(self.cfg.attn_scale())
                        .arg(n_splits);
                    // SAFETY: matches `mg_gqa_attn_nvfp4_splitk` (4-warp GQA-16 Tensor Core).
                    unsafe {
                        b.launch(
                            stream,
                            &self.kernels.gqa_attn_nvfp4_splitk,
                            lcfg(
                                (self.cfg.num_key_value_heads as u32, n_toks as u32, n_splits),
                                (128, 1, 1),
                            ),
                        )?;
                    }
                    let mut r = KernelArgs::default();
                    r.arg(self.part_o.device_ptr(stream).0)
                        .arg(self.part_ml.device_ptr(stream).0)
                        .arg(self.gate_buf.device_ptr(stream).0)
                        .arg(self.attn_out.device_ptr(stream).0)
                        .arg(n_toks as u32)
                        .arg(self.cfg.num_attention_heads as u32)
                        .arg(self.cfg.head_dim as u32)
                        .arg(n_splits)
                        .arg(1u32);
                    // SAFETY: matches `mg_gqa_attn_splitk_reduce`.
                    unsafe {
                        r.launch(
                            stream,
                            &self.kernels.gqa_attn_splitk_reduce,
                            lcfg(
                                (self.cfg.num_attention_heads as u32, n_toks as u32, 1),
                                (128, 1, 1),
                            ),
                        )?;
                    }
                }
            }

            if w4a4_on {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.attn_out.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    lw.o_proj.in_dim,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    &lw.o_proj,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            } else {
                launch_nvfp4_linear(
                    stream,
                    &self.kernels,
                    self.attn_out.device_ptr(stream).0,
                    &lw.o_proj,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            }

            launch_post_norm_add_rmsnorm(
                stream,
                &self.kernels.post_norm_add_rmsnorm,
                self.residual.device_ptr(stream).0,
                self.sub_out.device_ptr(stream).0,
                lw.post_attn_norm.device_ptr(stream).0,
                lw.pre_ffn_norm.device_ptr(stream).0,
                self.normed.device_ptr(stream).0,
                self.cfg.post_norm_eps,
                self.cfg.rms_norm_eps,
                h as u32,
                n_toks as u32,
                1,
            )?;

            if n_toks == 1 {
                launch_nvfp4_gate_up_swiglu(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    &lw.mlp_gate,
                    &lw.mlp_up,
                    self.mlp_act.device_ptr(stream).0,
                    1,
                )?;
                launch_nvfp4_linear(
                    stream,
                    &self.kernels,
                    self.mlp_act.device_ptr(stream).0,
                    &lw.mlp_down,
                    self.sub_out.device_ptr(stream).0,
                    1,
                )?;
            } else if w4a4_on || (self.use_w4a4_mlp_prefill && n_toks >= 32) {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.normed.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    h,
                )?;
                launch_nvfp4_w4a4_gate_up_swiglu(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    &lw.mlp_gate,
                    &lw.mlp_up,
                    self.mlp_act.device_ptr(stream).0,
                    n_toks,
                )?;
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.mlp_act.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    lw.mlp_down.in_dim,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    &lw.mlp_down,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            } else {
                launch_nvfp4_gate_up_swiglu(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    &lw.mlp_gate,
                    &lw.mlp_up,
                    self.mlp_act.device_ptr(stream).0,
                    n_toks,
                )?;
                launch_nvfp4_linear(
                    stream,
                    &self.kernels,
                    self.mlp_act.device_ptr(stream).0,
                    &lw.mlp_down,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            }

            let has_next = l + 1 < self.cfg.num_hidden_layers;
            let next_w = if has_next {
                self.weights.layers[l + 1].input_norm.device_ptr(stream).0
            } else {
                lw.input_norm.device_ptr(stream).0
            };
            launch_post_norm_add_rmsnorm(
                stream,
                &self.kernels.post_norm_add_rmsnorm,
                self.residual.device_ptr(stream).0,
                self.sub_out.device_ptr(stream).0,
                lw.post_ffn_norm.device_ptr(stream).0,
                next_w,
                self.normed.device_ptr(stream).0,
                self.cfg.post_norm_eps,
                self.cfg.rms_norm_eps,
                h as u32,
                n_toks as u32,
                u32::from(has_next),
            )?;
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
                self.weights.final_norm.device_ptr(stream).0,
                self.normed.device_ptr(stream).0,
                self.cfg.rms_norm_eps,
                h as u32,
                rows as u32,
                0,
            )?;
            if rows > 1 && self.lm_head_w4a4 {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.normed.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    rows,
                    h,
                )?;
                let mut lm = KernelArgs::default();
                lm.arg(aq_u8)
                    .arg(aq_sc)
                    .arg(aq_out)
                    .arg(self.weights.lm_head.w_u8.device_ptr(stream).0)
                    .arg(self.weights.lm_head.sc_u8.device_ptr(stream).0)
                    .arg(self.logits.device_ptr(stream).0)
                    .arg(self.weights.lm_head.gs2)
                    .arg(self.cfg.output_multiplier)
                    .arg(self.cfg.final_logit_softcapping)
                    .arg(rows as u32)
                    .arg(vocab as u32)
                    .arg(h as u32);
                // SAFETY: matches `mg_lm_head_nvfp4_w4a4_f32`.
                unsafe {
                    lm.launch(
                        stream,
                        &self.kernels.lm_head_nvfp4_w4a4,
                        lcfg(
                            ((vocab as u32).div_ceil(32), (rows as u32).div_ceil(16), 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            } else {
                let grid_x = if rows == 1 {
                    (vocab as u32).div_ceil(8)
                } else {
                    (vocab as u32).div_ceil(16)
                };
                let grid_y = if rows == 1 {
                    1
                } else {
                    (rows as u32).div_ceil(16)
                };
                let mut lm = KernelArgs::default();
                lm.arg(self.normed.device_ptr(stream).0)
                    .arg(self.weights.lm_head.w_u8.device_ptr(stream).0)
                    .arg(self.weights.lm_head.sc_u8.device_ptr(stream).0)
                    .arg(self.logits.device_ptr(stream).0)
                    .arg(self.weights.lm_head.gs2)
                    .arg(self.cfg.output_multiplier)
                    .arg(self.cfg.final_logit_softcapping)
                    .arg(rows as u32)
                    .arg(vocab as u32)
                    .arg(h as u32);
                let block_x = if rows == 1 { 128 } else { 64 };
                // SAFETY: matches `mg_lm_head_nvfp4_f32` (128t for M=1 GEMV, 64t for M>1 k256 Split-K).
                unsafe {
                    lm.launch(
                        stream,
                        &self.kernels.lm_head_nvfp4,
                        lcfg((grid_x, grid_y, 1), (block_x, 1, 1)),
                    )?;
                }
            }
            if run_argmax {
                let mut am = KernelArgs::default();
                am.arg(self.logits.device_ptr(stream).0)
                    .arg(self.argmax_ids.device_ptr(stream).0)
                    .arg(rows as u32)
                    .arg(vocab as u32);
                // SAFETY: matches `mg_argmax_f32`.
                unsafe {
                    am.launch(
                        stream,
                        &self.kernels.argmax_f32,
                        lcfg((rows as u32, 1, 1), (256, 1, 1)),
                    )?;
                }
            }
        }

        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "commits packed target taps through DFlash-2 FC and 5 layer KV rings"
    )]
    fn commit_dflash_context(&mut self, pos0: usize, n_toks: usize) -> Result<()> {
        let Some(df) = self.dflash.as_mut() else {
            return Ok(());
        };
        let stream = self.gpu.stream();
        let h = df.cfg.hidden_size;

        let mut pk = KernelArgs::default();
        pk.arg(df.tap_bufs[0].device_ptr(stream).0)
            .arg(df.tap_bufs[1].device_ptr(stream).0)
            .arg(df.tap_bufs[2].device_ptr(stream).0)
            .arg(df.tap_bufs[3].device_ptr(stream).0)
            .arg(df.tap_bufs[4].device_ptr(stream).0)
            .arg(df.packed_taps.device_ptr(stream).0)
            .arg(n_toks as u32)
            .arg(h as u32);
        // SAFETY: matches `mg_dflash_pack_taps`.
        unsafe {
            pk.launch(
                stream,
                &self.kernels.dflash_pack_taps,
                lcfg(((h as u32).div_ceil(256), n_toks as u32, 1), (256, 1, 1)),
            )?;
        }

        let w4a4_ctx = self.use_w4a4 && n_toks > 1 && df.cfg.is_nvfp4;
        let aq_u8 = self.act_q_u8.device_ptr(stream).0;
        let aq_sc = self.act_q_sc.device_ptr(stream).0;
        let aq_out = self.act_q_outer.device_ptr(stream).0;
        if w4a4_ctx && let DflashLinear::Nvfp4(fc_l) = &df.fc {
            launch_quant_act_nvfp4(
                stream,
                &self.kernels.quant_act_nvfp4,
                df.packed_taps.device_ptr(stream).0,
                aq_u8,
                aq_sc,
                aq_out,
                n_toks,
                5 * h,
            )?;
            launch_nvfp4_w4a4_linear(
                stream,
                &self.kernels,
                aq_u8,
                aq_sc,
                aq_out,
                fc_l,
                self.normed.device_ptr(stream).0,
                n_toks,
            )?;
        } else {
            launch_dflash_linear(
                stream,
                &self.kernels,
                df.packed_taps.device_ptr(stream).0,
                &df.fc,
                self.normed.device_ptr(stream).0,
                n_toks,
            )?;
        }
        launch_rmsnorm(
            stream,
            &self.kernels.rmsnorm_bf16,
            self.normed.device_ptr(stream).0,
            df.hidden_norm.device_ptr(stream).0,
            df.ctx_hidden.device_ptr(stream).0,
            df.cfg.rms_norm_eps,
            h as u32,
            n_toks as u32,
            0,
        )?;

        if w4a4_ctx {
            launch_quant_act_nvfp4(
                stream,
                &self.kernels.quant_act_nvfp4,
                df.ctx_hidden.device_ptr(stream).0,
                aq_u8,
                aq_sc,
                aq_out,
                n_toks,
                h,
            )?;
        }

        for (l, lw) in df.layers.iter().enumerate() {
            if w4a4_ctx
                && let (DflashLinear::Nvfp4(kp), DflashLinear::Nvfp4(vp)) = (&lw.k_proj, &lw.v_proj)
            {
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    kp,
                    df.ctx_k_tmp.device_ptr(stream).0,
                    n_toks,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    vp,
                    df.ctx_v_tmp.device_ptr(stream).0,
                    n_toks,
                )?;
            } else {
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    df.ctx_hidden.device_ptr(stream).0,
                    &lw.k_proj,
                    df.ctx_k_tmp.device_ptr(stream).0,
                    n_toks,
                )?;
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    df.ctx_hidden.device_ptr(stream).0,
                    &lw.v_proj,
                    df.ctx_v_tmp.device_ptr(stream).0,
                    n_toks,
                )?;
            }
            let mut a = KernelArgs::default();
            a.arg(df.blk_q.device_ptr(stream).0)
                .arg(df.ctx_k_tmp.device_ptr(stream).0)
                .arg(df.ctx_v_tmp.device_ptr(stream).0)
                .arg(lw.q_norm.device_ptr(stream).0)
                .arg(lw.k_norm.device_ptr(stream).0)
                .arg(df.kv_k[l].device_ptr(stream).0)
                .arg(df.kv_v[l].device_ptr(stream).0)
                .arg(pos0 as u32)
                .arg(n_toks as u32)
                .arg(df.cfg.num_attention_heads as u32)
                .arg(df.cfg.num_key_value_heads as u32)
                .arg(df.cfg.head_dim as u32)
                .arg(df.cfg.rms_norm_eps)
                .arg(df.cfg.rope_theta)
                .arg(df.cfg.sliding_window as u32)
                .arg(0u32)
                .arg(1u32);
            // SAFETY: matches `mg_dflash_qk_norm_rope_kv_append`.
            unsafe {
                a.launch(
                    stream,
                    &self.kernels.dflash_qk_norm_rope_kv,
                    lcfg(
                        (df.cfg.num_key_value_heads as u32, n_toks as u32, 1),
                        (64, 1, 1),
                    ),
                )?;
            }
        }

        df.ctx_len = pos0 + n_toks;
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "launches complete 5-layer DFlash-2 draft + lm_head + selector lattice on CUDA stream"
    )]
    fn run_dflash_draft_gpu(&mut self, anchor_tok: u32) -> Result<()> {
        let df = self.dflash.as_mut().expect("dflash present");
        let stream = self.gpu.stream();
        let b = df.cfg.block_size;
        let n_slots = df.cfg.num_draft_tokens();
        let h = df.cfg.hidden_size;
        let inter = df.cfg.intermediate_size;
        let vocab = self.cfg.vocab_size;

        let mut toks = vec![df.cfg.mask_token_id; b];
        toks[0] = anchor_tok;
        stream.memcpy_htod(&toks, &mut df.blk_toks)?;

        let norm_embed = std::env::var("SIPHON_DFLASH_NORM_EMBED").ok().as_deref() == Some("1");
        let apply_target_softcap =
            std::env::var("SIPHON_DFLASH_SOFTCAP").ok().as_deref() == Some("1");

        // 1. Target embed_tokens (RAW un-normed by default)
        let mut em = KernelArgs::default();
        em.arg(df.blk_toks.device_ptr(stream).0)
            .arg(self.weights.embed_tokens.w_u8.device_ptr(stream).0)
            .arg(self.weights.embed_tokens.sc_u8.device_ptr(stream).0)
            .arg(df.blk_h.device_ptr(stream).0)
            .arg(self.weights.embed_tokens.gs2)
            .arg(self.cfg.rms_norm_eps)
            .arg(h as u32)
            .arg(b as u32)
            .arg(u32::from(norm_embed));
        // SAFETY: matches `mg_embed_nvfp4`.
        unsafe {
            em.launch(
                stream,
                &self.kernels.embed_nvfp4,
                lcfg((b as u32, 1, 1), (256, 1, 1)),
            )?;
        }

        let dflash_scale = 1.0_f32 / (df.cfg.head_dim as f32).sqrt();
        let n_blk_h = (b * h) as u32;
        let n_blk_inter = (b * inter) as u32;
        let w4a4_df = self.use_w4a4 && df.cfg.is_nvfp4;
        let aq_u8 = self.act_q_u8.device_ptr(stream).0;
        let aq_sc = self.act_q_sc.device_ptr(stream).0;
        let aq_out = self.act_q_outer.device_ptr(stream).0;

        for (l, lw) in df.layers.iter().enumerate() {
            launch_rmsnorm(
                stream,
                &self.kernels.rmsnorm_bf16,
                df.blk_h.device_ptr(stream).0,
                lw.input_norm.device_ptr(stream).0,
                df.blk_norm.device_ptr(stream).0,
                df.cfg.rms_norm_eps,
                h as u32,
                b as u32,
                0,
            )?;
            launch_bf16_gemm(
                stream,
                &self.kernels.gemm_bf16,
                df.blk_norm.device_ptr(stream).0,
                lw.attn_conv.kernel_projection.device_ptr(stream).0,
                df.blk_conv_delta.device_ptr(stream).0,
                b,
                lw.attn_conv.proj_out_dim,
                h,
            )?;
            launch_dflash_conv(
                stream,
                &self.kernels.dflash_conv_apply,
                df.blk_norm.device_ptr(stream).0,
                lw.attn_conv.base_kernel.device_ptr(stream).0,
                df.blk_conv_delta.device_ptr(stream).0,
                df.blk_conv_in.device_ptr(stream).0,
                b as u32,
                h as u32,
                df.cfg.conv_group_size as u32,
                0,
            )?;
            if w4a4_df
                && let (DflashLinear::Nvfp4(qp), DflashLinear::Nvfp4(kp), DflashLinear::Nvfp4(vp)) =
                    (&lw.q_proj, &lw.k_proj, &lw.v_proj)
            {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    df.blk_conv_in.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    b,
                    h,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    qp,
                    df.blk_q.device_ptr(stream).0,
                    b,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    kp,
                    df.blk_k.device_ptr(stream).0,
                    b,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    vp,
                    df.blk_v.device_ptr(stream).0,
                    b,
                )?;
            } else if let (
                DflashLinear::Nvfp4(qp),
                DflashLinear::Nvfp4(kp),
                DflashLinear::Nvfp4(vp),
            ) = (&lw.q_proj, &lw.k_proj, &lw.v_proj)
            {
                launch_nvfp4_qkv(
                    stream,
                    &self.kernels,
                    df.blk_conv_in.device_ptr(stream).0,
                    qp,
                    kp,
                    vp,
                    df.blk_q.device_ptr(stream).0,
                    df.blk_k.device_ptr(stream).0,
                    df.blk_v.device_ptr(stream).0,
                    b,
                )?;
            } else {
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    df.blk_conv_in.device_ptr(stream).0,
                    &lw.q_proj,
                    df.blk_q.device_ptr(stream).0,
                    b,
                )?;
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    df.blk_conv_in.device_ptr(stream).0,
                    &lw.k_proj,
                    df.blk_k.device_ptr(stream).0,
                    b,
                )?;
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    df.blk_conv_in.device_ptr(stream).0,
                    &lw.v_proj,
                    df.blk_v.device_ptr(stream).0,
                    b,
                )?;
            }
            let mut qk = KernelArgs::default();
            qk.arg(df.blk_q.device_ptr(stream).0)
                .arg(df.blk_k.device_ptr(stream).0)
                .arg(df.blk_v.device_ptr(stream).0)
                .arg(lw.q_norm.device_ptr(stream).0)
                .arg(lw.k_norm.device_ptr(stream).0)
                .arg(df.kv_k[l].device_ptr(stream).0)
                .arg(df.kv_v[l].device_ptr(stream).0)
                .arg(df.ctx_len as u32)
                .arg(b as u32)
                .arg(df.cfg.num_attention_heads as u32)
                .arg(df.cfg.num_key_value_heads as u32)
                .arg(df.cfg.head_dim as u32)
                .arg(df.cfg.rms_norm_eps)
                .arg(df.cfg.rope_theta)
                .arg(df.cfg.sliding_window as u32)
                .arg(1u32)
                .arg(0u32);
            // SAFETY: matches `mg_dflash_qk_norm_rope_kv_append`.
            unsafe {
                qk.launch(
                    stream,
                    &self.kernels.dflash_qk_norm_rope_kv,
                    lcfg(
                        (
                            (df.cfg.num_attention_heads + df.cfg.num_key_value_heads) as u32,
                            b as u32,
                            1,
                        ),
                        (64, 1, 1),
                    ),
                )?;
            }
            let mut at = KernelArgs::default();
            at.arg(df.blk_q.device_ptr(stream).0)
                .arg(df.blk_k.device_ptr(stream).0)
                .arg(df.blk_v.device_ptr(stream).0)
                .arg(df.kv_k[l].device_ptr(stream).0)
                .arg(df.kv_v[l].device_ptr(stream).0)
                .arg(df.blk_attn_out.device_ptr(stream).0)
                .arg(df.ctx_len as u32)
                .arg(b as u32)
                .arg(df.cfg.num_attention_heads as u32)
                .arg(df.cfg.num_key_value_heads as u32)
                .arg(df.cfg.head_dim as u32)
                .arg(dflash_scale)
                .arg(df.cfg.sliding_window as u32)
                .arg(df.cfg.sliding_window as u32);
            // SAFETY: matches `mg_dflash_attn_bf16` (4-warp GQA Tensor Core).
            unsafe {
                at.launch(
                    stream,
                    &self.kernels.dflash_attn_bf16,
                    lcfg(
                        (df.cfg.num_key_value_heads as u32, b as u32, 1),
                        (128, 1, 1),
                    ),
                )?;
            }
            if w4a4_df && let DflashLinear::Nvfp4(op) = &lw.o_proj {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    df.blk_attn_out.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    b,
                    op.in_dim,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    op,
                    df.blk_o_out.device_ptr(stream).0,
                    b,
                )?;
            } else {
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    df.blk_attn_out.device_ptr(stream).0,
                    &lw.o_proj,
                    df.blk_o_out.device_ptr(stream).0,
                    b,
                )?;
            }
            launch_dflash_conv(
                stream,
                &self.kernels.dflash_conv_apply,
                df.blk_o_out.device_ptr(stream).0,
                lw.attn_conv.base_kernel.device_ptr(stream).0,
                df.blk_conv_delta.device_ptr(stream).0,
                df.blk_conv_out.device_ptr(stream).0,
                b as u32,
                h as u32,
                df.cfg.conv_group_size as u32,
                1,
            )?;
            launch_add_inplace(
                stream,
                &self.kernels.add_inplace_bf16,
                df.blk_h.device_ptr(stream).0,
                df.blk_conv_out.device_ptr(stream).0,
                n_blk_h,
            )?;

            // MLP sublayer
            launch_rmsnorm(
                stream,
                &self.kernels.rmsnorm_bf16,
                df.blk_h.device_ptr(stream).0,
                lw.post_attn_norm.device_ptr(stream).0,
                df.blk_norm.device_ptr(stream).0,
                df.cfg.rms_norm_eps,
                h as u32,
                b as u32,
                0,
            )?;
            launch_bf16_gemm(
                stream,
                &self.kernels.gemm_bf16,
                df.blk_norm.device_ptr(stream).0,
                lw.mlp_conv.kernel_projection.device_ptr(stream).0,
                df.blk_conv_delta.device_ptr(stream).0,
                b,
                lw.mlp_conv.proj_out_dim,
                h,
            )?;
            launch_dflash_conv(
                stream,
                &self.kernels.dflash_conv_apply,
                df.blk_norm.device_ptr(stream).0,
                lw.mlp_conv.base_kernel.device_ptr(stream).0,
                df.blk_conv_delta.device_ptr(stream).0,
                df.blk_conv_in.device_ptr(stream).0,
                b as u32,
                h as u32,
                df.cfg.conv_group_size as u32,
                0,
            )?;
            if w4a4_df
                && let (DflashLinear::Nvfp4(gp), DflashLinear::Nvfp4(up), DflashLinear::Nvfp4(dp)) =
                    (&lw.mlp_gate, &lw.mlp_up, &lw.mlp_down)
            {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    df.blk_conv_in.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    b,
                    h,
                )?;
                launch_nvfp4_w4a4_gate_up_swiglu(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    gp,
                    up,
                    df.blk_swiglu.device_ptr(stream).0,
                    b,
                )?;
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    df.blk_swiglu.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    b,
                    dp.in_dim,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    dp,
                    df.blk_down.device_ptr(stream).0,
                    b,
                )?;
            } else {
                if let (DflashLinear::Nvfp4(gp), DflashLinear::Nvfp4(up)) =
                    (&lw.mlp_gate, &lw.mlp_up)
                {
                    launch_nvfp4_gate_up_swiglu(
                        stream,
                        &self.kernels,
                        df.blk_conv_in.device_ptr(stream).0,
                        gp,
                        up,
                        df.blk_swiglu.device_ptr(stream).0,
                        b,
                    )?;
                } else {
                    launch_dflash_linear(
                        stream,
                        &self.kernels,
                        df.blk_conv_in.device_ptr(stream).0,
                        &lw.mlp_gate,
                        df.blk_gate.device_ptr(stream).0,
                        b,
                    )?;
                    launch_dflash_linear(
                        stream,
                        &self.kernels,
                        df.blk_conv_in.device_ptr(stream).0,
                        &lw.mlp_up,
                        df.blk_up.device_ptr(stream).0,
                        b,
                    )?;
                    let mut sw = KernelArgs::default();
                    sw.arg(df.blk_gate.device_ptr(stream).0)
                        .arg(df.blk_up.device_ptr(stream).0)
                        .arg(df.blk_swiglu.device_ptr(stream).0)
                        .arg(n_blk_inter);
                    // SAFETY: matches `mg_swiglu_bf16`.
                    unsafe {
                        sw.launch(
                            stream,
                            &self.kernels.swiglu_bf16,
                            lcfg((n_blk_inter.div_ceil(256), 1, 1), (256, 1, 1)),
                        )?;
                    }
                }
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    df.blk_swiglu.device_ptr(stream).0,
                    &lw.mlp_down,
                    df.blk_down.device_ptr(stream).0,
                    b,
                )?;
            }
            launch_dflash_conv(
                stream,
                &self.kernels.dflash_conv_apply,
                df.blk_down.device_ptr(stream).0,
                lw.mlp_conv.base_kernel.device_ptr(stream).0,
                df.blk_conv_delta.device_ptr(stream).0,
                df.blk_conv_out.device_ptr(stream).0,
                b as u32,
                h as u32,
                df.cfg.conv_group_size as u32,
                1,
            )?;
            launch_add_inplace(
                stream,
                &self.kernels.add_inplace_bf16,
                df.blk_h.device_ptr(stream).0,
                df.blk_conv_out.device_ptr(stream).0,
                n_blk_h,
            )?;
        }

        // 3. Final norm on rows 1..b -> target lm_head -> top-16 -> selector lattice
        let mask_row_byte_off = (h * 2) as u64;
        launch_rmsnorm(
            stream,
            &self.kernels.rmsnorm_bf16,
            df.blk_h.device_ptr(stream).0 + mask_row_byte_off,
            df.final_norm.device_ptr(stream).0,
            df.blk_norm.device_ptr(stream).0,
            df.cfg.rms_norm_eps,
            h as u32,
            n_slots as u32,
            0,
        )?;
        let (out_mul, softcap) = if apply_target_softcap {
            (self.cfg.output_multiplier, self.cfg.final_logit_softcapping)
        } else {
            (df.cfg.output_multiplier, df.cfg.final_logit_softcapping)
        };
        if self.lm_head_w4a4 {
            launch_quant_act_nvfp4(
                stream,
                &self.kernels.quant_act_nvfp4,
                df.blk_norm.device_ptr(stream).0,
                aq_u8,
                aq_sc,
                aq_out,
                n_slots,
                h,
            )?;
            let mut lm = KernelArgs::default();
            lm.arg(aq_u8)
                .arg(aq_sc)
                .arg(aq_out)
                .arg(self.weights.lm_head.w_u8.device_ptr(stream).0)
                .arg(self.weights.lm_head.sc_u8.device_ptr(stream).0)
                .arg(df.draft_logits.device_ptr(stream).0)
                .arg(self.weights.lm_head.gs2)
                .arg(out_mul)
                .arg(softcap)
                .arg(n_slots as u32)
                .arg(vocab as u32)
                .arg(h as u32);
            // SAFETY: matches `mg_lm_head_nvfp4_w4a4_f32`.
            unsafe {
                lm.launch(
                    stream,
                    &self.kernels.lm_head_nvfp4_w4a4,
                    lcfg(
                        (
                            (vocab as u32).div_ceil(32),
                            (n_slots as u32).div_ceil(16),
                            1,
                        ),
                        (128, 1, 1),
                    ),
                )?;
            }
        } else {
            let mut lm = KernelArgs::default();
            lm.arg(df.blk_norm.device_ptr(stream).0)
                .arg(self.weights.lm_head.w_u8.device_ptr(stream).0)
                .arg(self.weights.lm_head.sc_u8.device_ptr(stream).0)
                .arg(df.draft_logits.device_ptr(stream).0)
                .arg(self.weights.lm_head.gs2)
                .arg(out_mul)
                .arg(softcap)
                .arg(n_slots as u32)
                .arg(vocab as u32)
                .arg(h as u32);
            // SAFETY: matches `mg_lm_head_nvfp4_f32` (64t for M>1 k256 Split-K).
            unsafe {
                lm.launch(
                    stream,
                    &self.kernels.lm_head_nvfp4,
                    lcfg(
                        (
                            (vocab as u32).div_ceil(16),
                            (n_slots as u32).div_ceil(16),
                            1,
                        ),
                        (64, 1, 1),
                    ),
                )?;
            }
        }
        let mut tk = KernelArgs::default();
        tk.arg(df.draft_logits.device_ptr(stream).0)
            .arg(df.top_ids.device_ptr(stream).0)
            .arg(df.top_vals.device_ptr(stream).0)
            .arg(n_slots as u32)
            .arg(vocab as u32)
            .arg(df.cfg.selector_top_k as u32);
        // SAFETY: matches `mg_dflash_topk_vocab`.
        unsafe {
            tk.launch(
                stream,
                &self.kernels.dflash_topk_vocab,
                lcfg((n_slots as u32, 1, 1), (256, 1, 1)),
            )?;
        }
        launch_bf16_gemm(
            stream,
            &self.kernels.gemm_bf16,
            df.blk_norm.device_ptr(stream).0,
            df.sel_hidden_proj.device_ptr(stream).0,
            df.h_proj.device_ptr(stream).0,
            n_slots,
            df.cfg.selector_rank,
            h,
        )?;
        let mut sc = KernelArgs::default();
        sc.arg(df.top_ids.device_ptr(stream).0)
            .arg(df.top_vals.device_ptr(stream).0)
            .arg(df.h_proj.device_ptr(stream).0)
            .arg(df.sel_pred_cb.device_ptr(stream).0)
            .arg(df.sel_succ_cb.device_ptr(stream).0)
            .arg(df.sel_scores.device_ptr(stream).0)
            .arg(anchor_tok)
            .arg(n_slots as u32)
            .arg(df.cfg.selector_top_k as u32)
            .arg(df.cfg.selector_rank as u32);
        // SAFETY: matches `mg_dflash_selector_score`.
        unsafe {
            sc.launch(
                stream,
                &self.kernels.dflash_selector_score,
                lcfg(
                    (df.cfg.selector_top_k as u32, n_slots as u32, 1),
                    (256, 1, 1),
                ),
            )?;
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

const fn choose_attn_splits(seq_end: usize, n_toks: usize) -> u32 {
    if seq_end <= 512 {
        return 1;
    }
    let max_fit = (MAX_MG_ATTN_PART_SLOTS / n_toks) as u32;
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
    // SAFETY: matches `mg_rmsnorm_bf16`.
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
    // SAFETY: matches `mg_post_norm_add_rmsnorm_bf16`.
    unsafe { a.launch(stream, func, lcfg((rows, 1, 1), (256, 1, 1))) }
}

#[expect(
    clippy::many_single_char_names,
    reason = "standard linear (x, w, y, m) parameters"
)]
fn launch_nvfp4_linear(
    stream: &CudaStream,
    kernels: &MgKernels,
    x: u64,
    w: &Nvfp4Linear,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    if m == 1 {
        a.arg(x)
            .arg(w.w_u8.device_ptr(stream).0)
            .arg(w.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w.gs2)
            .arg(w.out_dim as u32)
            .arg(w.in_dim as u32);
        // SAFETY: matches `mg_gemv_nvfp4_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemv_nvfp4,
                lcfg(((w.out_dim as u32).div_ceil(8), 1, 1), (128, 1, 1)),
            )
        }
    } else if m >= 32 {
        a.arg(x)
            .arg(w.w_u8.device_ptr(stream).0)
            .arg(w.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w.gs2)
            .arg(m as u32)
            .arg(w.out_dim as u32)
            .arg(w.in_dim as u32);
        // SAFETY: matches `mg_gemm_nvfp4_prefill_bf16` (BM=64, BN=64, 128t).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_prefill,
                lcfg(
                    ((w.out_dim as u32).div_ceil(64), (m as u32).div_ceil(64), 1),
                    (128, 1, 1),
                ),
            )
        }
    } else {
        a.arg(x)
            .arg(w.w_u8.device_ptr(stream).0)
            .arg(w.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w.gs2)
            .arg(m as u32)
            .arg(w.out_dim as u32)
            .arg(w.in_dim as u32);
        // SAFETY: matches `mg_gemm_nvfp4_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4,
                lcfg(
                    ((w.out_dim as u32).div_ceil(16), (m as u32).div_ceil(16), 1),
                    (128, 1, 1),
                ),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
fn launch_quant_act_nvfp4(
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
    // SAFETY: matches `mg_quant_act_nvfp4`.
    unsafe { a.launch(stream, func, lcfg((m as u32, 1, 1), (256, 1, 1))) }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
fn launch_nvfp4_w4a4_linear(
    stream: &CudaStream,
    kernels: &MgKernels,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    w: &Nvfp4Linear,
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
        // SAFETY: matches `mg_gemm_nvfp4_w4a4_prefill_bf16` (BM=64, BN=64, BK=128, 128t).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_w4a4_prefill,
                lcfg(
                    ((w.out_dim as u32).div_ceil(64), (m as u32).div_ceil(64), 1),
                    (128, 1, 1),
                ),
            )
        }
    } else {
        // SAFETY: matches `mg_gemm_nvfp4_w4a4_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_w4a4,
                lcfg(
                    ((w.out_dim as u32).div_ceil(32), (m as u32).div_ceil(16), 1),
                    (128, 1, 1),
                ),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "fused 4-way Q/K/V/Gate ABI")]
fn launch_nvfp4_qkvg_gemv(
    stream: &CudaStream,
    kernels: &MgKernels,
    x: u64,
    wq: &Nvfp4Linear,
    wk: &Nvfp4Linear,
    wv: &Nvfp4Linear,
    wg: &Nvfp4Linear,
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
    // SAFETY: matches `mg_gemv_nvfp4_qkvg_bf16`.
    unsafe {
        a.launch(
            stream,
            &kernels.gemv_nvfp4_qkvg,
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
    kernels: &MgKernels,
    x: u64,
    wq: &Nvfp4Linear,
    wk: &Nvfp4Linear,
    wv: &Nvfp4Linear,
    wg: &Nvfp4Linear,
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
        // SAFETY: matches `mg_gemm_nvfp4_prefill_qkvg_bf16` (BM=64, BN=64, 128t).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_prefill_qkvg,
                lcfg((prefill_blks, (m as u32).div_ceil(64), 1), (128, 1, 1)),
            )
        }
    } else {
        // SAFETY: matches `mg_gemm_nvfp4_qkvg_bf16` (2-warp 64t k256 Split-K).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_qkvg,
                lcfg((total_blks, (m as u32).div_ceil(16), 1), (64, 1, 1)),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "fused 3-way W4A16 Q/K/V ABI")]
fn launch_nvfp4_qkv(
    stream: &CudaStream,
    kernels: &MgKernels,
    x: u64,
    wq: &Nvfp4Linear,
    wk: &Nvfp4Linear,
    wv: &Nvfp4Linear,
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
    // SAFETY: matches `mg_gemm_nvfp4_qkvg_bf16`; grid.x covers only [0..n_q + 2*n_kv).
    unsafe {
        a.launch(
            stream,
            &kernels.gemm_nvfp4_qkvg,
            lcfg((total_blks, (m as u32).div_ceil(16), 1), (64, 1, 1)),
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "fused 4-way W4A4 Q/K/V/Gate ABI")]
fn launch_nvfp4_w4a4_qkvg(
    stream: &CudaStream,
    kernels: &MgKernels,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    wq: &Nvfp4Linear,
    wk: &Nvfp4Linear,
    wv: &Nvfp4Linear,
    wg: &Nvfp4Linear,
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
        let prefill_blks = n_q.div_ceil(64) * 2 + n_kv.div_ceil(64) * 2;
        // SAFETY: matches `mg_gemm_nvfp4_w4a4_prefill_qkvg_bf16` (BM=64, BN=64, BK=128, 128t).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_w4a4_prefill_qkvg,
                lcfg((prefill_blks, (m as u32).div_ceil(64), 1), (128, 1, 1)),
            )
        }
    } else {
        // SAFETY: matches `mg_gemm_nvfp4_w4a4_qkvg_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_w4a4_qkvg,
                lcfg((total_blks, (m as u32).div_ceil(16), 1), (128, 1, 1)),
            )
        }
    }
}

fn launch_nvfp4_gate_up_swiglu(
    stream: &CudaStream,
    kernels: &MgKernels,
    x: u64,
    w_gate: &Nvfp4Linear,
    w_up: &Nvfp4Linear,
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
        // SAFETY: matches `mg_gemv_nvfp4_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemv_nvfp4_gate_up_swiglu,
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
        // SAFETY: matches `mg_gemm_nvfp4_prefill_gate_up_swiglu_bf16` (BM=64, BN=64, 256t).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_prefill_gate_up_swiglu,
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
        // SAFETY: matches `mg_gemm_nvfp4_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_gate_up_swiglu,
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

#[expect(clippy::too_many_arguments, reason = "fused W4A4 gate+up+SwiGLU ABI")]
fn launch_nvfp4_w4a4_gate_up_swiglu(
    stream: &CudaStream,
    kernels: &MgKernels,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    w_gate: &Nvfp4Linear,
    w_up: &Nvfp4Linear,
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
        // SAFETY: matches `mg_gemm_nvfp4_w4a4_prefill_gate_up_swiglu_bf16` (BM=64, BN=64, 256t).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_w4a4_prefill_gate_up_swiglu,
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
        // SAFETY: matches `mg_gemm_nvfp4_w4a4_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_w4a4_gate_up_swiglu,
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
    // SAFETY: matches `mg_gemm_bf16`.
    unsafe { a.launch(stream, func, lcfg((grid_x, grid_y, 1), (128, 1, 1))) }
}

#[expect(
    clippy::many_single_char_names,
    reason = "standard linear (x, w, y, m) parameters"
)]
fn launch_dflash_linear(
    stream: &CudaStream,
    kernels: &MgKernels,
    x: u64,
    w: &DflashLinear,
    y: u64,
    m: usize,
) -> Result<()> {
    match w {
        DflashLinear::Nvfp4(l) => launch_nvfp4_linear(stream, kernels, x, l, y, m),
        DflashLinear::Bf16 {
            w: buf,
            out_dim,
            in_dim,
        } => launch_bf16_gemm(
            stream,
            &kernels.gemm_bf16,
            x,
            buf.device_ptr(stream).0,
            y,
            m,
            *out_dim,
            *in_dim,
        ),
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
fn launch_dflash_conv(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    base_k: u64,
    delta: u64,
    y: u64,
    block_len: u32,
    hidden: u32,
    group_size: u32,
    side: u32,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(base_k)
        .arg(delta)
        .arg(y)
        .arg(block_len)
        .arg(hidden)
        .arg(group_size)
        .arg(side);
    // SAFETY: matches `mg_dflash_conv_apply`.
    unsafe {
        a.launch(
            stream,
            func,
            lcfg((hidden.div_ceil(256), block_len, 1), (256, 1, 1)),
        )
    }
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
    // SAFETY: matches `mg_add_inplace_bf16`.
    unsafe {
        a.launch(
            stream,
            func,
            lcfg((n_elems.div_ceil(256), 1, 1), (256, 1, 1)),
        )
    }
}

fn load_bf16(
    stream: &Arc<CudaStream>,
    ckpt: &Checkpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<CudaSlice<u8>> {
    let entry = ckpt
        .get(name)
        .with_context(|| format!("missing tensor `{name}`"))?;
    ensure!(
        entry.dtype == Dtype::BF16,
        "expected BF16 for `{name}`, got {:?}",
        entry.dtype
    );
    ensure!(
        entry.shape == expected_shape,
        "shape mismatch for `{name}`: got {:?}, expected {expected_shape:?}",
        entry.shape
    );
    Ok(stream.clone_htod(ckpt.bytes(entry))?)
}

fn load_nvfp4(
    stream: &Arc<CudaStream>,
    ckpt: &Checkpoint,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<Nvfp4Linear> {
    let weight_name = format!("{prefix}.weight");
    let scale_name = format!("{prefix}.weight_scale");
    let global_scale_name = format!("{prefix}.weight_scale_2");

    let weight_entry = ckpt
        .get(&weight_name)
        .with_context(|| format!("missing `{weight_name}`"))?;
    let scale_entry = ckpt
        .get(&scale_name)
        .with_context(|| format!("missing `{scale_name}`"))?;
    let global_scale_entry = ckpt
        .get(&global_scale_name)
        .with_context(|| format!("missing `{global_scale_name}`"))?;

    ensure!(
        weight_entry.dtype == Dtype::U8 && weight_entry.shape == [out_dim, in_dim / 2],
        "unexpected weight `{weight_name}`: {:?} {:?}",
        weight_entry.dtype,
        weight_entry.shape
    );
    ensure!(
        (scale_entry.dtype == Dtype::F8_E4M3 || scale_entry.dtype == Dtype::U8)
            && scale_entry.shape == [out_dim, in_dim / 16],
        "unexpected scale `{scale_name}`: {:?} {:?}",
        scale_entry.dtype,
        scale_entry.shape
    );
    let global_scale_bytes = ckpt.bytes(global_scale_entry);
    ensure!(
        global_scale_entry.dtype == Dtype::F32 && global_scale_bytes.len() == 4,
        "unexpected `{global_scale_name}`: {:?} ({} bytes)",
        global_scale_entry.dtype,
        global_scale_bytes.len()
    );
    let gs2 = f32::from_le_bytes(global_scale_bytes.try_into().expect("4 bytes"));

    Ok(Nvfp4Linear {
        w_u8: stream.clone_htod(ckpt.bytes(weight_entry))?,
        sc_u8: stream.clone_htod(ckpt.bytes(scale_entry))?,
        gs2,
        out_dim,
        in_dim,
    })
}

fn load_dflash_linear(
    stream: &Arc<CudaStream>,
    ckpt: &Checkpoint,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    is_nvfp4: bool,
) -> Result<DflashLinear> {
    if is_nvfp4 {
        Ok(DflashLinear::Nvfp4(load_nvfp4(
            stream, ckpt, prefix, out_dim, in_dim,
        )?))
    } else {
        let w = load_bf16(
            stream,
            ckpt,
            &format!("{prefix}.weight"),
            &[out_dim, in_dim],
        )?;
        Ok(DflashLinear::Bf16 { w, out_dim, in_dim })
    }
}

fn walk_selector_lattice(
    cand_ids: &[u32],
    scores: &[f32],
    n_slots: usize,
    top_k: usize,
    temperature: f32,
    rng: &mut u64,
) -> (Vec<u32>, Vec<[f32; 16]>) {
    let mut toks = Vec::with_capacity(n_slots);
    let mut qs = Vec::with_capacity(n_slots);
    let greedy = temperature <= 0.0;
    let mut prev_idx = 0usize;

    for e in 0..n_slots {
        let p_row = if e == 0 { 0 } else { prev_idx };
        let base = (e * top_k + p_row) * top_k;
        let row = &scores[base..base + top_k];
        let mut q_row = [0.0_f32; 16];
        let chosen_c = if greedy {
            let mut best_c = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for (c, &s) in row.iter().enumerate() {
                if s > best_s {
                    best_s = s;
                    best_c = c;
                }
            }
            q_row[best_c] = 1.0;
            best_c
        } else {
            let inv_t = 1.0_f32 / temperature;
            let mut m = f32::NEG_INFINITY;
            for &s in row {
                m = m.max(s * inv_t);
            }
            let mut sum = 0.0_f32;
            for (c, &s) in row.iter().enumerate() {
                let w = (s * inv_t - m).exp();
                q_row[c] = w;
                sum += w;
            }
            let inv_sum = 1.0_f32 / sum.max(1e-30);
            for p in &mut q_row[..top_k] {
                *p *= inv_sum;
            }
            let u = splitmix64_f32(rng);
            let mut cdf = 0.0_f32;
            let mut chosen = top_k - 1;
            for (c, &p) in q_row[..top_k].iter().enumerate() {
                cdf += p;
                if u < cdf {
                    chosen = c;
                    break;
                }
            }
            chosen
        };
        toks.push(cand_ids[e * top_k + chosen_c]);
        qs.push(q_row);
        prev_idx = chosen_c;
    }
    (toks, qs)
}

/// Samples a token from host FP32 logits (greedy when `temperature <= 0.0`, otherwise top-k / top-p).
#[must_use]
pub fn sample_logits_host(logits: &[f32], sampling: &SamplingParams, rng: &mut u64) -> u32 {
    if sampling.temperature <= 0.0 {
        return argmax_f32(logits);
    }
    let probs = softmax_with_sampling(logits, sampling);
    let u = splitmix64_f32(rng);
    let mut cdf = 0.0_f32;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p;
        if u < cdf {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}

fn argmax_f32(xs: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn splitmix64_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
}

#[expect(
    clippy::too_many_lines,
    reason = "host top-k/top-p/min-p filtered softmax fallback"
)]
fn softmax_with_sampling(logits: &[f32], sampling: &SamplingParams) -> Vec<f32> {
    let inv_t = 1.0_f32 / sampling.temperature.max(1e-6);
    let n = logits.len();
    let mut probs = vec![0.0_f32; n];
    if n == 0 {
        return probs;
    }

    let top_k = if sampling.top_k > 0 && (sampling.top_k as usize) < n {
        sampling.top_k as usize
    } else {
        0
    };
    let use_top_p = sampling.top_p > 0.0 && sampling.top_p < 1.0;
    let use_min_p = sampling.min_p > 0.0 && sampling.min_p < 1.0;

    if top_k > 0 {
        let mut idx: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        let kth = top_k - 1;
        idx.select_nth_unstable_by(kth, |a, b| b.1.total_cmp(&a.1));
        let top = &mut idx[..top_k];
        top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let max_v = top[0].1 * inv_t;
        let mut weights = Vec::with_capacity(top_k);
        let mut sum = 0.0_f32;
        for &(id, l) in top.iter() {
            let w = (l * inv_t - max_v).exp();
            weights.push((id, w));
            sum += w;
        }
        let inv_sum = 1.0_f32 / sum.max(1e-30);
        let p_max = weights[0].1 * inv_sum;
        let min_p_thresh = if use_min_p {
            p_max * sampling.min_p
        } else {
            0.0
        };
        let mut kept_sum = 0.0_f32;
        let mut cum = 0.0_f32;
        for (rank, &(id, w)) in weights.iter().enumerate() {
            let p = w * inv_sum;
            if rank > 0 && p < min_p_thresh {
                break;
            }
            probs[id as usize] = w;
            kept_sum += w;
            cum += p;
            if use_top_p && cum >= sampling.top_p {
                break;
            }
        }
        let norm = 1.0_f32 / kept_sum.max(1e-30);
        for &(id, _) in &weights {
            let p = &mut probs[id as usize];
            if *p > 0.0 {
                *p *= norm;
            }
        }
        return probs;
    }

    let mut max_v = f32::NEG_INFINITY;
    for &l in logits {
        let v = l * inv_t;
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0_f32;
    for (p, &l) in probs.iter_mut().zip(logits) {
        let w = (l * inv_t - max_v).exp();
        *p = w;
        sum += w;
    }
    let inv_sum = 1.0_f32 / sum.max(1e-30);
    for p in &mut probs {
        *p *= inv_sum;
    }
    if use_top_p || use_min_p {
        let mut active: Vec<(u32, f32)> = probs
            .iter()
            .enumerate()
            .filter(|&(_, &p)| p > 1e-9)
            .map(|(i, &p)| (i as u32, p))
            .collect();
        active.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        if !active.is_empty() {
            let min_p_thresh = if use_min_p {
                active[0].1 * sampling.min_p
            } else {
                0.0
            };
            probs.fill(0.0);
            let mut kept_sum = 0.0_f32;
            let mut cum = 0.0_f32;
            for (rank, &(id, p)) in active.iter().enumerate() {
                if rank > 0 && p < min_p_thresh {
                    break;
                }
                probs[id as usize] = p;
                kept_sum += p;
                cum += p;
                if use_top_p && cum >= sampling.top_p {
                    break;
                }
            }
            let norm = 1.0_f32 / kept_sum.max(1e-30);
            for &(id, _) in &active {
                let p = &mut probs[id as usize];
                if *p > 0.0 {
                    *p *= norm;
                }
            }
        }
    }
    probs
}
