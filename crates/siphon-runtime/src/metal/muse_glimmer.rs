//! Native Apple Silicon Metal inference runtime for Meta Muse Glimmer 1.5 (`30B` dense
//! 3:1 SWA-2048 / global NoPE) with native ModelOpt `W4A16_NVFP4` weights, unit-scale NVFP4
//! global KV cache, and `DFlash-2` speculative decoding (both NVFP4 and BF16 drafters).

use std::{path::Path, time::Instant};

use anyhow::{Context as _, Result, ensure};
use safetensors::Dtype;
use siphon::{Checkpoint, MuseGlimmerConfig, MuseGlimmerDflashConfig, SamplingParams};
use siphon_kernels::emit_muse_glimmer_metal_source;

use super::device::{MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline};
use super::mistral5::sample_logits;

/// Default prefill chunk size on Apple Silicon Metal.
pub const DEFAULT_MG_PREFILL_CHUNK: usize = 64;

/// Global NoPE KV cache precision for the 13 full-attention layers (39 SWA-2048 layers stay BF16).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MuseGlimmerKvMode {
    /// QAT-trained unit-scale NVFP4 (`block_size=16`, `global_scale=1.0`, `3,744 B/tok`, `3.66 GiB @ 1M`).
    #[default]
    Nvfp4,
    /// Unquantized BF16 global KV cache (`13,312 B/tok`, useful for exact reference parity checks).
    Bf16,
}

/// ModelOpt `W4A16_NVFP4` linear weight matrix (`[out_dim, in_dim]`).
struct Nvfp4Linear {
    w_u8: MetalBuffer,
    sc_u8: MetalBuffer,
    gs2: f32,
    out_dim: usize,
    in_dim: usize,
}

impl Nvfp4Linear {
    const fn byte_len(&self) -> usize {
        self.w_u8.len() + self.sc_u8.len()
    }
}

/// Linear weight for DFlash-2 drafter (supports both `W4A16_NVFP4` and `BF16` checkpoints).
enum DflashLinear {
    Nvfp4(Nvfp4Linear),
    Bf16 {
        w: MetalBuffer,
        out_dim: usize,
        in_dim: usize,
    },
}

impl DflashLinear {
    const fn byte_len(&self) -> usize {
        match self {
            Self::Nvfp4(l) => l.byte_len(),
            Self::Bf16 { w, .. } => w.len(),
        }
    }
}

struct TargetLayerWeights {
    input_norm: MetalBuffer,
    post_attn_norm: MetalBuffer,
    pre_ffn_norm: MetalBuffer,
    post_ffn_norm: MetalBuffer,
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
    const fn byte_len(&self) -> usize {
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

/// Target Muse Glimmer 1.5 text-decoder weights resident in Apple Silicon unified memory.
pub struct MuseGlimmerMetalWeights {
    embed_tokens: Nvfp4Linear,
    layers: Vec<TargetLayerWeights>,
    final_norm: MetalBuffer,
    lm_head: Nvfp4Linear,
    total_bytes: usize,
}

impl MuseGlimmerMetalWeights {
    /// Loads all text-decoder ModelOpt `W4A16_NVFP4` weights from `model_dir` (skipping vision tensors).
    pub fn load(
        dev: &MetalDevice,
        model_dir: impl AsRef<Path>,
        cfg: &MuseGlimmerConfig,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let ckpt = Checkpoint::open(model_dir.as_ref())?;
        let pfx = cfg.weight_prefix();
        let h = cfg.hidden_size;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;

        let embed_tokens =
            load_nvfp4(dev, &ckpt, &format!("{pfx}embed_tokens"), cfg.vocab_size, h)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("{pfx}layers.{l}.");
            layers.push(TargetLayerWeights {
                input_norm: load_bf16(dev, &ckpt, &format!("{lp}input_layernorm.weight"), &[h])?,
                post_attn_norm: load_bf16(
                    dev,
                    &ckpt,
                    &format!("{lp}post_attention_layernorm.weight"),
                    &[h],
                )?,
                pre_ffn_norm: load_bf16(
                    dev,
                    &ckpt,
                    &format!("{lp}pre_feedforward_layernorm.weight"),
                    &[h],
                )?,
                post_ffn_norm: load_bf16(
                    dev,
                    &ckpt,
                    &format!("{lp}post_feedforward_layernorm.weight"),
                    &[h],
                )?,
                q_proj: load_nvfp4(dev, &ckpt, &format!("{lp}self_attn.q_proj"), q_w, h)?,
                k_proj: load_nvfp4(dev, &ckpt, &format!("{lp}self_attn.k_proj"), kv_w, h)?,
                v_proj: load_nvfp4(dev, &ckpt, &format!("{lp}self_attn.v_proj"), kv_w, h)?,
                gate_proj: load_nvfp4(dev, &ckpt, &format!("{lp}self_attn.gate_proj"), q_w, h)?,
                o_proj: load_nvfp4(dev, &ckpt, &format!("{lp}self_attn.o_proj"), h, q_w)?,
                mlp_gate: load_nvfp4(dev, &ckpt, &format!("{lp}mlp.gate_proj"), inter, h)?,
                mlp_up: load_nvfp4(dev, &ckpt, &format!("{lp}mlp.up_proj"), inter, h)?,
                mlp_down: load_nvfp4(dev, &ckpt, &format!("{lp}mlp.down_proj"), h, inter)?,
            });
        }
        let final_norm = load_bf16(dev, &ckpt, &format!("{pfx}norm.weight"), &[h])?;
        let lm_head = load_nvfp4(dev, &ckpt, "lm_head", cfg.vocab_size, h)?;

        let total_bytes = embed_tokens.byte_len()
            + layers
                .iter()
                .map(TargetLayerWeights::byte_len)
                .sum::<usize>()
            + final_norm.len()
            + lm_head.byte_len();
        eprintln!(
            "[muse-glimmer-metal] loaded {} layers ({:.2} GiB W4A16_NVFP4 text weights) in {:.2}s",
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

    /// Total unified-memory weight footprint in bytes.
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }
}

struct DflashConvWeights {
    base_kernel: MetalBuffer,
    kernel_projection: MetalBuffer,
    proj_out_dim: usize,
}

struct DflashLayerWeights {
    input_norm: MetalBuffer,
    post_attn_norm: MetalBuffer,
    q_norm: MetalBuffer,
    k_norm: MetalBuffer,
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

struct Dflash2State {
    cfg: MuseGlimmerDflashConfig,
    fc: DflashLinear,
    hidden_norm: MetalBuffer,
    final_norm: MetalBuffer,
    layers: Vec<DflashLayerWeights>,
    sel_hidden_proj: MetalBuffer,
    sel_pred_cb: MetalBuffer,
    sel_succ_cb: MetalBuffer,
    /// SWA-2048 ring KV cache per draft layer (`[sliding_window, n_kv, head_dim]` BF16).
    kv_k: Vec<MetalBuffer>,
    kv_v: Vec<MetalBuffer>,
    /// 5 target tap capture buffers (`[max_chunk, H]` BF16).
    tap_bufs: Vec<MetalBuffer>,
    /// Concatenated taps (`[max_chunk, 5 * H]` BF16) and projected context (`[max_chunk, H]` BF16).
    packed_taps: MetalBuffer,
    ctx_hidden: MetalBuffer,
    ctx_k_tmp: MetalBuffer,
    ctx_v_tmp: MetalBuffer,
    /// Draft block scratch (`block_size = 16`).
    blk_toks: MetalBuffer,
    blk_h: MetalBuffer,
    blk_norm: MetalBuffer,
    blk_conv_delta: MetalBuffer,
    blk_conv_in: MetalBuffer,
    blk_conv_out: MetalBuffer,
    blk_q: MetalBuffer,
    blk_k: MetalBuffer,
    blk_v: MetalBuffer,
    blk_attn_out: MetalBuffer,
    blk_o_out: MetalBuffer,
    blk_gate: MetalBuffer,
    blk_up: MetalBuffer,
    blk_swiglu: MetalBuffer,
    blk_down: MetalBuffer,
    /// Draft LM head + selector buffers (`15` mask slots).
    draft_logits: MetalBuffer,
    top_ids: MetalBuffer,
    top_vals: MetalBuffer,
    h_proj: MetalBuffer,
    sel_scores: MetalBuffer,
    ctx_len: usize,
    total_bytes: usize,
}

impl Dflash2State {
    #[expect(
        clippy::too_many_lines,
        reason = "loads all DFlash-2 weights and allocates block + SWA ring buffers"
    )]
    fn load(
        dev: &MetalDevice,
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

        let fc = load_dflash_linear(dev, &ckpt, "fc", h, 5 * h, cfg.is_nvfp4)?;
        let hidden_norm = load_bf16(dev, &ckpt, "hidden_norm.weight", &[h])?;
        let final_norm = load_bf16(dev, &ckpt, "norm.weight", &[h])?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut w_bytes = fc.byte_len() + hidden_norm.len() + final_norm.len();
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("layers.{l}.");
            let load_conv = |name: &str| -> Result<DflashConvWeights> {
                Ok(DflashConvWeights {
                    base_kernel: load_bf16(
                        dev,
                        &ckpt,
                        &format!("{lp}{name}.base_kernel"),
                        &[2, cfg.conv_kernel_size, h],
                    )?,
                    kernel_projection: load_bf16(
                        dev,
                        &ckpt,
                        &format!("{lp}{name}.kernel_projection.weight"),
                        &[conv_coeffs, h],
                    )?,
                    proj_out_dim: conv_coeffs,
                })
            };
            let layer = DflashLayerWeights {
                input_norm: load_bf16(dev, &ckpt, &format!("{lp}input_layernorm.weight"), &[h])?,
                post_attn_norm: load_bf16(
                    dev,
                    &ckpt,
                    &format!("{lp}post_attention_layernorm.weight"),
                    &[h],
                )?,
                q_norm: load_bf16(
                    dev,
                    &ckpt,
                    &format!("{lp}self_attn.q_norm.weight"),
                    &[cfg.head_dim],
                )?,
                k_norm: load_bf16(
                    dev,
                    &ckpt,
                    &format!("{lp}self_attn.k_norm.weight"),
                    &[cfg.head_dim],
                )?,
                q_proj: load_dflash_linear(
                    dev,
                    &ckpt,
                    &format!("{lp}self_attn.q_proj"),
                    q_w,
                    h,
                    cfg.is_nvfp4,
                )?,
                k_proj: load_dflash_linear(
                    dev,
                    &ckpt,
                    &format!("{lp}self_attn.k_proj"),
                    kv_w,
                    h,
                    cfg.is_nvfp4,
                )?,
                v_proj: load_dflash_linear(
                    dev,
                    &ckpt,
                    &format!("{lp}self_attn.v_proj"),
                    kv_w,
                    h,
                    cfg.is_nvfp4,
                )?,
                o_proj: load_dflash_linear(
                    dev,
                    &ckpt,
                    &format!("{lp}self_attn.o_proj"),
                    h,
                    q_w,
                    cfg.is_nvfp4,
                )?,
                mlp_gate: load_dflash_linear(
                    dev,
                    &ckpt,
                    &format!("{lp}mlp.gate_proj"),
                    inter,
                    h,
                    cfg.is_nvfp4,
                )?,
                mlp_up: load_dflash_linear(
                    dev,
                    &ckpt,
                    &format!("{lp}mlp.up_proj"),
                    inter,
                    h,
                    cfg.is_nvfp4,
                )?,
                mlp_down: load_dflash_linear(
                    dev,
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
            dev,
            &ckpt,
            "candidate_selector.hidden_projection.weight",
            &[cfg.selector_rank, h],
        )?;
        let sel_pred_cb = load_bf16(
            dev,
            &ckpt,
            "candidate_selector.predecessor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;
        let sel_succ_cb = load_bf16(
            dev,
            &ckpt,
            "candidate_selector.successor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;
        w_bytes += sel_hidden_proj.len() + sel_pred_cb.len() + sel_succ_cb.len();

        let ring_bytes = cfg.sliding_window * kv_w * 2;
        let mut kv_k = Vec::with_capacity(cfg.num_hidden_layers);
        let mut kv_v = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            kv_k.push(dev.alloc_buffer(ring_bytes)?);
            kv_v.push(dev.alloc_buffer(ring_bytes)?);
        }

        let mut tap_bufs = Vec::with_capacity(5);
        for _ in 0..5 {
            tap_bufs.push(dev.alloc_buffer(max_chunk * h * 2)?);
        }
        let b = cfg.block_size;
        let n_slots = cfg.num_draft_tokens();

        eprintln!(
            "[muse-glimmer-metal] loaded DFlash-2 drafter ({} layers, {}, block={}, {:.2} GiB) in {:.2}s",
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
            packed_taps: dev.alloc_buffer(max_chunk * 5 * h * 2)?,
            ctx_hidden: dev.alloc_buffer(max_chunk * h * 2)?,
            ctx_k_tmp: dev.alloc_buffer(max_chunk * kv_w * 2)?,
            ctx_v_tmp: dev.alloc_buffer(max_chunk * kv_w * 2)?,
            blk_toks: dev.alloc_buffer(b * 4)?,
            blk_h: dev.alloc_buffer(b * h * 2)?,
            blk_norm: dev.alloc_buffer(b * h * 2)?,
            blk_conv_delta: dev.alloc_buffer(b * conv_coeffs * 2)?,
            blk_conv_in: dev.alloc_buffer(b * h * 2)?,
            blk_conv_out: dev.alloc_buffer(b * h * 2)?,
            blk_q: dev.alloc_buffer(b * q_w * 2)?,
            blk_k: dev.alloc_buffer(b * kv_w * 2)?,
            blk_v: dev.alloc_buffer(b * kv_w * 2)?,
            blk_attn_out: dev.alloc_buffer(b * q_w * 2)?,
            blk_o_out: dev.alloc_buffer(b * h * 2)?,
            blk_gate: dev.alloc_buffer(b * inter * 2)?,
            blk_up: dev.alloc_buffer(b * inter * 2)?,
            blk_swiglu: dev.alloc_buffer(b * inter * 2)?,
            blk_down: dev.alloc_buffer(b * h * 2)?,
            draft_logits: dev.alloc_buffer(n_slots * target_cfg.vocab_size * 4)?,
            top_ids: dev.alloc_buffer(n_slots * 16 * 4)?,
            top_vals: dev.alloc_buffer(n_slots * 16 * 4)?,
            h_proj: dev.alloc_buffer(n_slots * 256 * 2)?,
            sel_scores: dev.alloc_buffer(n_slots * 16 * 16 * 4)?,
            ctx_len: 0,
            total_bytes: w_bytes,
        })
    }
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

enum LayerKvCache {
    SwaBf16 {
        k: MetalBuffer,
        v: MetalBuffer,
    },
    GlobalBf16 {
        k: MetalBuffer,
        v: MetalBuffer,
    },
    GlobalNvfp4 {
        k_u8: MetalBuffer,
        k_sc: MetalBuffer,
        v_u8: MetalBuffer,
        v_sc: MetalBuffer,
    },
}

struct MgPipelines {
    _lib: MetalLibrary,
    embed_nvfp4: MetalPipeline,
    rmsnorm_bf16: MetalPipeline,
    post_norm_add_rmsnorm: MetalPipeline,
    gemv_nvfp4: MetalPipeline,
    gemv_nvfp4_qkvg: MetalPipeline,
    gemv_nvfp4_gate_up_swiglu: MetalPipeline,
    gemm_nvfp4: MetalPipeline,
    gemm_nvfp4_qkvg: MetalPipeline,
    gemm_nvfp4_gate_up_swiglu: MetalPipeline,
    lm_head_nvfp4: MetalPipeline,
    gemm_bf16: MetalPipeline,
    qk_norm_rope_kv_bf16: MetalPipeline,
    qk_norm_kv_nvfp4: MetalPipeline,
    gqa_attn_bf16: MetalPipeline,
    gqa_attn_nvfp4_splitk: MetalPipeline,
    gqa_attn_splitk_reduce: MetalPipeline,
    swiglu_bf16: MetalPipeline,
    add_inplace_bf16: MetalPipeline,
    argmax_f32: MetalPipeline,
    dflash_qk_norm_rope_kv: MetalPipeline,
    dflash_conv_apply: MetalPipeline,
    dflash_attn_bf16: MetalPipeline,
    dflash_topk_vocab: MetalPipeline,
    dflash_selector_score: MetalPipeline,
    dflash_pack_taps: MetalPipeline,
}

impl MgPipelines {
    fn compile(dev: &MetalDevice) -> Result<Self> {
        let src = emit_muse_glimmer_metal_source()?;
        let lib = dev.compile_source(&src)?;
        Ok(Self {
            embed_nvfp4: dev.create_pipeline(&lib, "mg_embed_nvfp4")?,
            rmsnorm_bf16: dev.create_pipeline(&lib, "mg_rmsnorm_bf16")?,
            post_norm_add_rmsnorm: dev.create_pipeline(&lib, "mg_post_norm_add_rmsnorm_bf16")?,
            gemv_nvfp4: dev.create_pipeline(&lib, "mg_gemv_nvfp4_bf16")?,
            gemv_nvfp4_qkvg: dev.create_pipeline(&lib, "mg_gemv_nvfp4_qkvg_bf16")?,
            gemv_nvfp4_gate_up_swiglu: dev
                .create_pipeline(&lib, "mg_gemv_nvfp4_gate_up_swiglu_bf16")?,
            gemm_nvfp4: dev.create_pipeline(&lib, "mg_gemm_nvfp4_bf16")?,
            gemm_nvfp4_qkvg: dev.create_pipeline(&lib, "mg_gemm_nvfp4_qkvg_bf16")?,
            gemm_nvfp4_gate_up_swiglu: dev
                .create_pipeline(&lib, "mg_gemm_nvfp4_gate_up_swiglu_bf16")?,
            lm_head_nvfp4: dev.create_pipeline(&lib, "mg_lm_head_nvfp4_f32")?,
            gemm_bf16: dev.create_pipeline(&lib, "mg_gemm_bf16")?,
            qk_norm_rope_kv_bf16: dev.create_pipeline(&lib, "mg_qk_norm_rope_kv_append_bf16")?,
            qk_norm_kv_nvfp4: dev.create_pipeline(&lib, "mg_qk_norm_kv_append_nvfp4")?,
            gqa_attn_bf16: dev.create_pipeline(&lib, "mg_gqa_attn_bf16")?,
            gqa_attn_nvfp4_splitk: dev.create_pipeline(&lib, "mg_gqa_attn_nvfp4_splitk")?,
            gqa_attn_splitk_reduce: dev.create_pipeline(&lib, "mg_gqa_attn_splitk_reduce")?,
            swiglu_bf16: dev.create_pipeline(&lib, "mg_swiglu_bf16")?,
            add_inplace_bf16: dev.create_pipeline(&lib, "mg_add_inplace_bf16")?,
            argmax_f32: dev.create_pipeline(&lib, "mg_argmax_f32")?,
            dflash_qk_norm_rope_kv: dev
                .create_pipeline(&lib, "mg_dflash_qk_norm_rope_kv_append")?,
            dflash_conv_apply: dev.create_pipeline(&lib, "mg_dflash_conv_apply")?,
            dflash_attn_bf16: dev.create_pipeline(&lib, "mg_dflash_attn_bf16")?,
            dflash_topk_vocab: dev.create_pipeline(&lib, "mg_dflash_topk_vocab")?,
            dflash_selector_score: dev.create_pipeline(&lib, "mg_dflash_selector_score")?,
            dflash_pack_taps: dev.create_pipeline(&lib, "mg_dflash_pack_taps")?,
            _lib: lib,
        })
    }
}

/// Complete Apple Silicon Metal runtime for Meta Muse Glimmer 1.5 (+ optional DFlash-2).
pub struct MuseGlimmerMetalModel {
    dev: MetalDevice,
    cfg: MuseGlimmerConfig,
    weights: MuseGlimmerMetalWeights,
    pipes: MgPipelines,
    kv_mode: MuseGlimmerKvMode,
    capacity: usize,
    max_chunk: usize,
    pos: usize,
    kv_caches: Vec<LayerKvCache>,
    /// Target scratch buffers (sized for `max_chunk`).
    tok_buf: MetalBuffer,
    residual: MetalBuffer,
    normed: MetalBuffer,
    q_buf: MetalBuffer,
    k_buf: MetalBuffer,
    v_buf: MetalBuffer,
    gate_buf: MetalBuffer,
    attn_out: MetalBuffer,
    sub_out: MetalBuffer,
    mlp_act: MetalBuffer,
    part_o: MetalBuffer,
    part_ml: MetalBuffer,
    logits: MetalBuffer,
    argmax_ids: MetalBuffer,
    /// Optional attached DFlash-2 speculative drafter (NVFP4 or BF16).
    dflash: Option<Dflash2State>,
}

impl MuseGlimmerMetalModel {
    /// Creates a Metal Muse Glimmer 1.5 engine with optional DFlash-2 drafter directory.
    pub fn new(
        model_dir: impl AsRef<Path>,
        dflash_dir: Option<&Path>,
        kv_mode: MuseGlimmerKvMode,
        capacity: usize,
    ) -> Result<Self> {
        let dev = MetalDevice::system_default()?;
        let cfg = MuseGlimmerConfig::load(model_dir.as_ref())?;
        let pipes = MgPipelines::compile(&dev)?;
        let weights = MuseGlimmerMetalWeights::load(&dev, model_dir.as_ref(), &cfg)?;
        let max_chunk = DEFAULT_MG_PREFILL_CHUNK;
        let cap = capacity.max(cfg.sliding_window);

        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;

        let mut kv_caches = Vec::with_capacity(cfg.num_hidden_layers);
        for &is_swa in &cfg.is_sliding {
            if is_swa {
                let bytes = cfg.sliding_window * kv_w * 2;
                kv_caches.push(LayerKvCache::SwaBf16 {
                    k: dev.alloc_buffer(bytes)?,
                    v: dev.alloc_buffer(bytes)?,
                });
            } else {
                match kv_mode {
                    MuseGlimmerKvMode::Bf16 => {
                        let bytes = cap * kv_w * 2;
                        kv_caches.push(LayerKvCache::GlobalBf16 {
                            k: dev.alloc_buffer(bytes)?,
                            v: dev.alloc_buffer(bytes)?,
                        });
                    }
                    MuseGlimmerKvMode::Nvfp4 => {
                        let data_bytes = cap * cfg.num_key_value_heads * 64;
                        let sc_bytes = cap * cfg.num_key_value_heads * 8;
                        kv_caches.push(LayerKvCache::GlobalNvfp4 {
                            k_u8: dev.alloc_buffer(data_bytes)?,
                            k_sc: dev.alloc_buffer(sc_bytes)?,
                            v_u8: dev.alloc_buffer(data_bytes)?,
                            v_sc: dev.alloc_buffer(sc_bytes)?,
                        });
                    }
                }
            }
        }

        let max_splits = 64usize;
        let dflash = match dflash_dir {
            Some(dir) => Some(Dflash2State::load(&dev, dir, &cfg, max_chunk)?),
            None => None,
        };

        Ok(Self {
            tok_buf: dev.alloc_buffer(max_chunk * 4)?,
            residual: dev.alloc_buffer(max_chunk * h * 2)?,
            normed: dev.alloc_buffer(max_chunk * h * 2)?,
            q_buf: dev.alloc_buffer(max_chunk * q_w * 2)?,
            k_buf: dev.alloc_buffer(max_chunk * kv_w * 2)?,
            v_buf: dev.alloc_buffer(max_chunk * kv_w * 2)?,
            gate_buf: dev.alloc_buffer(max_chunk * q_w * 2)?,
            attn_out: dev.alloc_buffer(max_chunk * q_w * 2)?,
            sub_out: dev.alloc_buffer(max_chunk * h * 2)?,
            mlp_act: dev.alloc_buffer(max_chunk * inter * 2)?,
            part_o: dev.alloc_buffer(
                max_chunk * cfg.num_attention_heads * max_splits * cfg.head_dim * 4,
            )?,
            part_ml: dev.alloc_buffer(max_chunk * cfg.num_attention_heads * max_splits * 2 * 4)?,
            logits: dev.alloc_buffer(max_chunk * cfg.vocab_size * 4)?,
            argmax_ids: dev.alloc_buffer(max_chunk * 4)?,
            dev,
            cfg,
            weights,
            pipes,
            kv_mode,
            capacity: cap,
            max_chunk,
            pos: 0,
            kv_caches,
            dflash,
        })
    }

    /// GPU marketing name (e.g. `"Apple M5 Max"`).
    #[must_use]
    pub fn device_name(&self) -> String {
        self.dev.name()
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
        self.weights.total_bytes() + self.dflash.as_ref().map_or(0, |d| d.total_bytes)
    }

    /// Whether a DFlash-2 speculative drafter is attached.
    #[must_use]
    pub const fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    /// Current sequence position.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// Resets KV positions for a fresh sequence.
    pub fn reset(&mut self) {
        self.pos = 0;
        if let Some(df) = self.dflash.as_mut() {
            df.ctx_len = 0;
        }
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
            if is_last {
                let v = self.cfg.vocab_size;
                last_logits = self.logits.as_f32()[..v].to_vec();
            }
            offset += chunk.len();
        }
        Ok(last_logits)
    }

    /// Prefills `tokens` and returns logits for EVERY position (`[tokens.len() * vocab_size]`),
    /// for `--eval-ppl` and exact reference comparison.
    pub fn prefill_all_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            self.pos + tokens.len() <= self.capacity,
            "prefill exceeds capacity {}",
            self.capacity
        );
        let v = self.cfg.vocab_size;
        let mut all = Vec::with_capacity(tokens.len() * v);
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = &tokens[offset..(offset + self.max_chunk).min(tokens.len())];
            let pos0 = self.pos;
            self.forward_target_chunk(chunk, pos0, true, true, false)?;
            self.pos += chunk.len();
            all.extend_from_slice(&self.logits.as_f32()[..chunk.len() * v]);
            offset += chunk.len();
        }
        Ok(all)
    }

    /// Runs a single target decode step at `self.pos` and returns the FP32 logits slice.
    pub fn step(&mut self, token: u32) -> Result<&[f32]> {
        ensure!(self.pos < self.capacity, "KV capacity exceeded");
        let pos0 = self.pos;
        self.forward_target_chunk(&[token], pos0, true, true, false)?;
        if self.dflash.is_some() {
            self.commit_dflash_context(pos0, 1)?;
        }
        self.pos += 1;
        Ok(&self.logits.as_f32()[..self.cfg.vocab_size])
    }

    /// Runs a single target decode step with GPU-side greedy argmax (avoids CPU scan over 202K logits).
    pub fn step_greedy(&mut self, token: u32) -> Result<u32> {
        ensure!(self.pos < self.capacity, "KV capacity exceeded");
        let pos0 = self.pos;
        self.forward_target_chunk(&[token], pos0, true, true, true)?;
        if self.dflash.is_some() {
            self.commit_dflash_context(pos0, 1)?;
        }
        self.pos += 1;
        Ok(self.argmax_ids.as_u32()[0])
    }

    /// Runs one DFlash-2 speculative round anchored at `anchor_tok` (position `self.pos`):
    /// 1. Drafts 15 tokens via DFlash-2 + target `lm_head` + `CandidateSelector`.
    /// 2. Verifies all 16 tokens (`[anchor_tok, d1..d15]`) in one target forward pass.
    /// 3. Accepts lossless prefix + 1 bonus token, commits accepted target taps to DFlash-2 KV.
    pub fn step_dflash2(
        &mut self,
        anchor_tok: u32,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2StepResult> {
        let Some(df) = self.dflash.as_ref() else {
            anyhow::bail!("step_dflash2 called without an attached DFlash-2 drafter");
        };
        let blk_size = df.cfg.block_size;
        let n_slots = df.cfg.num_draft_tokens();
        let top_k = df.cfg.selector_top_k;
        let vocab = self.cfg.vocab_size;

        if self.pos + blk_size > self.capacity {
            let logits = self.step(anchor_tok)?.to_vec();
            let next = sample_logits(
                &logits,
                sampling.temperature,
                sampling.top_p,
                sampling.min_p,
                rng,
            );
            return Ok(Dflash2StepResult {
                emitted: vec![next],
                accepted_drafts: 0,
                proposed_drafts: 0,
            });
        }

        // 1. Run 5-layer DFlash-2 block + target lm_head + top-16 + selector score lattice on GPU.
        self.run_dflash_draft_gpu(anchor_tok)?;

        // 2. Walk the 15-slot transition lattice on CPU (~2 µs).
        let (draft_toks, draft_q_rows) = {
            let df = self.dflash.as_ref().expect("checked");
            let cand_ids = df.top_ids.as_u32();
            let scores = df.sel_scores.as_f32();
            walk_selector_lattice(cand_ids, scores, n_slots, top_k, sampling.temperature, rng)
        };

        // 3. Verify all 16 tokens `[anchor_tok, draft_toks[0..15]]` in one batched target forward pass.
        let mut verify_toks = Vec::with_capacity(blk_size);
        verify_toks.push(anchor_tok);
        verify_toks.extend_from_slice(&draft_toks);
        let pos0 = self.pos;
        let greedy = sampling.temperature <= 0.0;
        self.forward_target_chunk(&verify_toks, pos0, true, true, greedy)?;

        // 4. Lossless verification against target logits for rows 0..16.
        let mut emitted = Vec::with_capacity(blk_size);
        let mut accepted = 0usize;

        if greedy {
            let gpu_argmax = self.argmax_ids.as_u32();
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
            let target_logits = self.logits.as_f32();
            for (e, &cand) in draft_toks.iter().enumerate() {
                let row_logits = &target_logits[e * vocab..(e + 1) * vocab];
                let target_probs = softmax_with_sampling(row_logits, sampling);
                let df = self.dflash.as_ref().expect("checked");
                let cand_ids_e = &df.top_ids.as_u32()[e * top_k..(e + 1) * top_k];
                let q_row = &draft_q_rows[e];
                let c_pos = cand_ids_e.iter().position(|&id| id == cand).unwrap_or(0);
                let p_cand = target_probs[cand as usize];
                let q_cand = q_row[c_pos];
                let u = splitmix64_f32(rng);
                if q_cand > 0.0 && u * q_cand <= p_cand {
                    emitted.push(cand);
                    accepted += 1;
                } else {
                    let corr = sample_residual(&target_probs, cand_ids_e, q_row, rng);
                    emitted.push(corr);
                    break;
                }
            }
            if accepted == n_slots {
                let bonus_logits = &target_logits[n_slots * vocab..(n_slots + 1) * vocab];
                let bonus = sample_logits(
                    bonus_logits,
                    sampling.temperature,
                    sampling.top_p,
                    sampling.min_p,
                    rng,
                );
                emitted.push(bonus);
            }
        }

        // 5. Commit the `accepted + 1` verified target taps (`pos0 .. pos0 + accepted + 1`) to DFlash-2 KV.
        let n_commit = accepted + 1;
        self.commit_dflash_context(pos0, n_commit)?;
        self.pos += n_commit;

        Ok(Dflash2StepResult {
            emitted,
            accepted_drafts: accepted,
            proposed_drafts: n_slots,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "encodes full 52-layer Muse Glimmer forward pass in one Metal command buffer"
    )]
    fn forward_target_chunk(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        let n_toks = tokens.len();
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;

        write_u32s(&mut self.tok_buf, tokens);
        self.zero_tap_bufs(n_toks);
        let mut cmd = self.dev.begin_cmd()?;

        // 1. NVFP4 embed_tokens + weightless RMSNorm (apply_norm = 1)
        metal_dispatch(
            &mut cmd,
            &self.pipes.embed_nvfp4,
            [n_toks as u32, 1, 1],
            [256, 1, 1],
            &[
                (&self.tok_buf, 0),
                (&self.weights.embed_tokens.w_u8, 0),
                (&self.weights.embed_tokens.sc_u8, 0),
                (&self.residual, 0),
            ],
            &EmbedParams {
                gs2: self.weights.embed_tokens.gs2,
                eps: self.cfg.rms_norm_eps,
                hidden: h as u32,
                n_toks: n_toks as u32,
                apply_norm: 1,
            },
        );

        // Initial input_layernorm for layer 0
        metal_dispatch(
            &mut cmd,
            &self.pipes.rmsnorm_bf16,
            [n_toks as u32, 1, 1],
            [256, 1, 1],
            &[
                (&self.residual, 0),
                (&self.weights.layers[0].input_norm, 0),
                (&self.normed, 0),
            ],
            &RmsNormParams {
                eps: self.cfg.rms_norm_eps,
                dim: h as u32,
                rows: n_toks as u32,
                plus_one: 1,
            },
        );

        let tap_ids: Vec<usize> = self
            .dflash
            .as_ref()
            .map(|d| d.cfg.target_layer_ids.clone())
            .unwrap_or_default();

        for l in 0..self.cfg.num_hidden_layers {
            // Capture target hidden tap ENTERING layer `l` (matching SGLang / DFlash-2 convention)
            if let Some(tap_idx) = tap_ids.iter().position(|&id| id == l)
                && let Some(df) = self.dflash.as_ref()
            {
                // Copy `residual` -> `df.tap_bufs[tap_idx]` via zero-overhead GPU kernel
                // (we reuse `mg_rmsnorm_bf16`? No, copy via `mg_add_inplace_bf16` or zero-clear?
                // Even cleaner: use a tiny dedicated blit or copy on GPU? Actually, wait: let's
                // check `mg_dflash_pack_taps` — if we dispatch `mg_add_inplace` on zeroed tap buf,
                // wait: we can copy directly using `mg_dflash_conv_apply` or add a simple copy,
                // OR even simpler: in `forward_target_chunk`, since Metal unified memory is shared,
                // wait — we're inside a single `MetalCmdEncoder`! Let's zero+add? No, we shouldn't
                // assume zero! Let's copy via `mg_rmsnorm_bf16`? No, that normalizes!
                // Wait: `mg_dflash_pack_taps` packs 5 taps; for copying residual -> tap_bufs[tap_idx]
                // on GPU inside the command buffer, we can call `mg_add_inplace_bf16` ONLY if zeroed,
                // OR call `mg_swiglu_bf16`? No! Let's check `MetalCmdEncoder` — does it have `copy_buffer`?)
                // Let's zero `tap_bufs[tap_idx]` on CPU BEFORE `begin_cmd()` since unified memory is
                // zero-cost (~50 µs for 16*6656*2 = 208 KB!), then `mg_add_inplace_bf16(tap_buf, residual)`
                // copies `residual` cleanly inside the single command buffer with 0 extra syncs!
                let n_elems = (n_toks * h) as u32;
                metal_dispatch(
                    &mut cmd,
                    &self.pipes.add_inplace_bf16,
                    [n_elems.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &[(&df.tap_bufs[tap_idx], 0), (&self.residual, 0)],
                    &ElemParams { n_elems },
                );
            }

            let lw = &self.weights.layers[l];
            let is_swa = self.cfg.is_sliding[l];

            // Q, K, V, Gate projections (fused 4-way launch for M=1!)
            if n_toks == 1 {
                let q_w = lw.q_proj.out_dim as u32;
                let kv_w = lw.k_proj.out_dim as u32;
                let total_blks = q_w.div_ceil(8) * 2 + kv_w.div_ceil(8) * 2;
                metal_dispatch(
                    &mut cmd,
                    &self.pipes.gemv_nvfp4_qkvg,
                    [total_blks, 1, 1],
                    [128, 1, 1],
                    &[
                        (&self.normed, 0),
                        (&lw.q_proj.w_u8, 0),
                        (&lw.q_proj.sc_u8, 0),
                        (&lw.k_proj.w_u8, 0),
                        (&lw.k_proj.sc_u8, 0),
                        (&lw.v_proj.w_u8, 0),
                        (&lw.v_proj.sc_u8, 0),
                        (&lw.gate_proj.w_u8, 0),
                        (&lw.gate_proj.sc_u8, 0),
                        (&self.q_buf, 0),
                        (&self.k_buf, 0),
                        (&self.v_buf, 0),
                        (&self.gate_buf, 0),
                    ],
                    &GemvQkvgParams {
                        gs2_q: lw.q_proj.gs2,
                        gs2_k: lw.k_proj.gs2,
                        gs2_v: lw.v_proj.gs2,
                        gs2_g: lw.gate_proj.gs2,
                        n_q: q_w,
                        n_kv: kv_w,
                        k: h as u32,
                    },
                );
            } else {
                let q_w = lw.q_proj.out_dim as u32;
                let kv_w = lw.k_proj.out_dim as u32;
                let total_blks = (q_w * 2 + kv_w * 2).div_ceil(32);
                metal_dispatch(
                    &mut cmd,
                    &self.pipes.gemm_nvfp4_qkvg,
                    [total_blks, (n_toks as u32).div_ceil(16), 1],
                    [128, 1, 1],
                    &[
                        (&self.normed, 0),
                        (&lw.q_proj.w_u8, 0),
                        (&lw.q_proj.sc_u8, 0),
                        (&lw.k_proj.w_u8, 0),
                        (&lw.k_proj.sc_u8, 0),
                        (&lw.v_proj.w_u8, 0),
                        (&lw.v_proj.sc_u8, 0),
                        (&lw.gate_proj.w_u8, 0),
                        (&lw.gate_proj.sc_u8, 0),
                        (&self.q_buf, 0),
                        (&self.k_buf, 0),
                        (&self.v_buf, 0),
                        (&self.gate_buf, 0),
                    ],
                    &GemmQkvgParams {
                        gs2_q: lw.q_proj.gs2,
                        gs2_k: lw.k_proj.gs2,
                        gs2_v: lw.v_proj.gs2,
                        gs2_g: lw.gate_proj.gs2,
                        m: n_toks as u32,
                        n_q: q_w,
                        n_kv: kv_w,
                        k: h as u32,
                    },
                );
            }

            // QK-Norm (+ RoPE on SWA) + KV append + GQA Attention + fused sigmoid(gate)
            match &self.kv_caches[l] {
                LayerKvCache::SwaBf16 { k: kv_k, v: kv_v } => {
                    metal_dispatch(
                        &mut cmd,
                        &self.pipes.qk_norm_rope_kv_bf16,
                        [
                            (self.cfg.num_attention_heads + self.cfg.num_key_value_heads) as u32,
                            n_toks as u32,
                            1,
                        ],
                        [64, 1, 1],
                        &[
                            (&self.q_buf, 0),
                            (&self.k_buf, 0),
                            (&self.v_buf, 0),
                            (kv_k, 0),
                            (kv_v, 0),
                        ],
                        &QkNormRopeKvBf16Params {
                            pos0: pos0 as u32,
                            n_toks: n_toks as u32,
                            n_q: self.cfg.num_attention_heads as u32,
                            n_kv: self.cfg.num_key_value_heads as u32,
                            head_dim: self.cfg.head_dim as u32,
                            eps: self.cfg.rms_norm_eps,
                            rope_theta: self.cfg.rope_theta,
                            use_rope: u32::from(is_swa),
                            kv_cap: self.cfg.sliding_window as u32,
                            is_ring: 1,
                        },
                    );
                    metal_dispatch(
                        &mut cmd,
                        &self.pipes.gqa_attn_bf16,
                        [self.cfg.num_attention_heads as u32, n_toks as u32, 1],
                        [32, 1, 1],
                        &[
                            (&self.q_buf, 0),
                            (kv_k, 0),
                            (kv_v, 0),
                            (&self.gate_buf, 0),
                            (&self.attn_out, 0),
                        ],
                        &GqaAttnBf16Params {
                            pos0: pos0 as u32,
                            n_toks: n_toks as u32,
                            n_q: self.cfg.num_attention_heads as u32,
                            n_kv: self.cfg.num_key_value_heads as u32,
                            head_dim: self.cfg.head_dim as u32,
                            scale: self.cfg.attn_scale(),
                            window: self.cfg.sliding_window as u32,
                            kv_cap: self.cfg.sliding_window as u32,
                            is_ring: 1,
                            use_gate: 1,
                        },
                    );
                }
                LayerKvCache::GlobalBf16 { k: kv_k, v: kv_v } => {
                    metal_dispatch(
                        &mut cmd,
                        &self.pipes.qk_norm_rope_kv_bf16,
                        [
                            (self.cfg.num_attention_heads + self.cfg.num_key_value_heads) as u32,
                            n_toks as u32,
                            1,
                        ],
                        [64, 1, 1],
                        &[
                            (&self.q_buf, 0),
                            (&self.k_buf, 0),
                            (&self.v_buf, 0),
                            (kv_k, 0),
                            (kv_v, 0),
                        ],
                        &QkNormRopeKvBf16Params {
                            pos0: pos0 as u32,
                            n_toks: n_toks as u32,
                            n_q: self.cfg.num_attention_heads as u32,
                            n_kv: self.cfg.num_key_value_heads as u32,
                            head_dim: self.cfg.head_dim as u32,
                            eps: self.cfg.rms_norm_eps,
                            rope_theta: self.cfg.rope_theta,
                            use_rope: 0,
                            kv_cap: self.capacity as u32,
                            is_ring: 0,
                        },
                    );
                    metal_dispatch(
                        &mut cmd,
                        &self.pipes.gqa_attn_bf16,
                        [self.cfg.num_attention_heads as u32, n_toks as u32, 1],
                        [32, 1, 1],
                        &[
                            (&self.q_buf, 0),
                            (kv_k, 0),
                            (kv_v, 0),
                            (&self.gate_buf, 0),
                            (&self.attn_out, 0),
                        ],
                        &GqaAttnBf16Params {
                            pos0: pos0 as u32,
                            n_toks: n_toks as u32,
                            n_q: self.cfg.num_attention_heads as u32,
                            n_kv: self.cfg.num_key_value_heads as u32,
                            head_dim: self.cfg.head_dim as u32,
                            scale: self.cfg.attn_scale(),
                            window: 0,
                            kv_cap: self.capacity as u32,
                            is_ring: 0,
                            use_gate: 1,
                        },
                    );
                }
                LayerKvCache::GlobalNvfp4 {
                    k_u8,
                    k_sc,
                    v_u8,
                    v_sc,
                } => {
                    metal_dispatch(
                        &mut cmd,
                        &self.pipes.qk_norm_kv_nvfp4,
                        [
                            (self.cfg.num_attention_heads + self.cfg.num_key_value_heads) as u32,
                            n_toks as u32,
                            1,
                        ],
                        [128, 1, 1],
                        &[
                            (&self.q_buf, 0),
                            (&self.k_buf, 0),
                            (&self.v_buf, 0),
                            (k_u8, 0),
                            (k_sc, 0),
                            (v_u8, 0),
                            (v_sc, 0),
                        ],
                        &QkNormKvNvfp4Params {
                            pos0: pos0 as u32,
                            n_toks: n_toks as u32,
                            n_q: self.cfg.num_attention_heads as u32,
                            n_kv: self.cfg.num_key_value_heads as u32,
                            head_dim: self.cfg.head_dim as u32,
                            eps: self.cfg.rms_norm_eps,
                        },
                    );
                    let seq_end = pos0 + n_toks;
                    let n_splits = choose_attn_splits(seq_end, n_toks);
                    metal_dispatch(
                        &mut cmd,
                        &self.pipes.gqa_attn_nvfp4_splitk,
                        [self.cfg.num_attention_heads as u32, n_toks as u32, n_splits],
                        [32, 1, 1],
                        &[
                            (&self.q_buf, 0),
                            (k_u8, 0),
                            (k_sc, 0),
                            (v_u8, 0),
                            (v_sc, 0),
                            (&self.part_o, 0),
                            (&self.part_ml, 0),
                        ],
                        &GqaAttnNvfp4SplitkParams {
                            pos0: pos0 as u32,
                            n_toks: n_toks as u32,
                            n_q: self.cfg.num_attention_heads as u32,
                            n_kv: self.cfg.num_key_value_heads as u32,
                            head_dim: self.cfg.head_dim as u32,
                            scale: self.cfg.attn_scale(),
                            n_splits,
                        },
                    );
                    metal_dispatch(
                        &mut cmd,
                        &self.pipes.gqa_attn_splitk_reduce,
                        [self.cfg.num_attention_heads as u32, n_toks as u32, 1],
                        [128, 1, 1],
                        &[
                            (&self.part_o, 0),
                            (&self.part_ml, 0),
                            (&self.gate_buf, 0),
                            (&self.attn_out, 0),
                        ],
                        &GqaAttnSplitkReduceParams {
                            n_toks: n_toks as u32,
                            n_q: self.cfg.num_attention_heads as u32,
                            head_dim: self.cfg.head_dim as u32,
                            n_splits,
                            use_gate: 1,
                        },
                    );
                }
            }

            // O projection
            dispatch_nvfp4_linear(
                &mut cmd,
                &self.pipes,
                &self.attn_out,
                &lw.o_proj,
                &self.sub_out,
                n_toks,
            );

            // Fused post_attention_layernorm + residual add + pre_feedforward_layernorm
            metal_dispatch(
                &mut cmd,
                &self.pipes.post_norm_add_rmsnorm,
                [n_toks as u32, 1, 1],
                [256, 1, 1],
                &[
                    (&self.residual, 0),
                    (&self.sub_out, 0),
                    (&lw.post_attn_norm, 0),
                    (&lw.pre_ffn_norm, 0),
                    (&self.normed, 0),
                ],
                &PostNormAddRmsNormParams {
                    post_eps: self.cfg.post_norm_eps,
                    next_eps: self.cfg.rms_norm_eps,
                    dim: h as u32,
                    rows: n_toks as u32,
                    do_next: 1,
                },
            );

            // Fused SwiGLU MLP: gate_proj + up_proj + SwiGLU in 1 launch (both M=1 and M>1!)
            dispatch_nvfp4_gate_up_swiglu(
                &mut cmd,
                &self.pipes,
                &self.normed,
                &lw.mlp_gate,
                &lw.mlp_up,
                &self.mlp_act,
                n_toks,
            );
            dispatch_nvfp4_linear(
                &mut cmd,
                &self.pipes,
                &self.mlp_act,
                &lw.mlp_down,
                &self.sub_out,
                n_toks,
            );

            // Fused post_feedforward_layernorm + residual add (+ next layer's input_layernorm!)
            let has_next = l + 1 < self.cfg.num_hidden_layers;
            let next_w = if has_next {
                &self.weights.layers[l + 1].input_norm
            } else {
                &lw.input_norm
            };
            metal_dispatch(
                &mut cmd,
                &self.pipes.post_norm_add_rmsnorm,
                [n_toks as u32, 1, 1],
                [256, 1, 1],
                &[
                    (&self.residual, 0),
                    (&self.sub_out, 0),
                    (&lw.post_ffn_norm, 0),
                    (next_w, 0),
                    (&self.normed, 0),
                ],
                &PostNormAddRmsNormParams {
                    post_eps: self.cfg.post_norm_eps,
                    next_eps: self.cfg.rms_norm_eps,
                    dim: h as u32,
                    rows: n_toks as u32,
                    do_next: u32::from(has_next),
                },
            );
        }

        if compute_logits {
            let (rows, row_byte_off) = if all_rows_logits {
                (n_toks, 0u64)
            } else {
                (1usize, ((n_toks - 1) * h * 2) as u64)
            };
            // Final standard RMSNorm (NO +1!)
            metal_dispatch(
                &mut cmd,
                &self.pipes.rmsnorm_bf16,
                [rows as u32, 1, 1],
                [256, 1, 1],
                &[
                    (&self.residual, row_byte_off),
                    (&self.weights.final_norm, 0),
                    (&self.normed, 0),
                ],
                &RmsNormParams {
                    eps: self.cfg.rms_norm_eps,
                    dim: h as u32,
                    rows: rows as u32,
                    plus_one: 0,
                },
            );
            let grid_x = if rows == 1 {
                (vocab as u32).div_ceil(8)
            } else {
                (vocab as u32).div_ceil(64)
            };
            let grid_y = if rows == 1 {
                1
            } else {
                (rows as u32).div_ceil(16)
            };
            metal_dispatch(
                &mut cmd,
                &self.pipes.lm_head_nvfp4,
                [grid_x, grid_y, 1],
                [128, 1, 1],
                &[
                    (&self.normed, 0),
                    (&self.weights.lm_head.w_u8, 0),
                    (&self.weights.lm_head.sc_u8, 0),
                    (&self.logits, 0),
                ],
                &LmHeadParams {
                    gs2: self.weights.lm_head.gs2,
                    out_mul: self.cfg.output_multiplier,
                    softcap: self.cfg.final_logit_softcapping,
                    m: rows as u32,
                    vocab: vocab as u32,
                    k: h as u32,
                },
            );
            if run_argmax {
                metal_dispatch(
                    &mut cmd,
                    &self.pipes.argmax_f32,
                    [rows as u32, 1, 1],
                    [256, 1, 1],
                    &[(&self.logits, 0), (&self.argmax_ids, 0)],
                    &ArgmaxParams {
                        n_rows: rows as u32,
                        vocab: vocab as u32,
                    },
                );
            }
        }

        // Zero tap buffers right before submit? Wait: we wrote into tap_bufs via `add_inplace`!
        // So we MUST zero `tap_bufs` BEFORE `begin_cmd()`! Let's make sure we zero them at entry!
        cmd.commit_and_wait()
    }

    fn zero_tap_bufs(&mut self, n_toks: usize) {
        let h = self.cfg.hidden_size;
        let bytes = n_toks * h * 2;
        if let Some(df) = self.dflash.as_mut() {
            for buf in &mut df.tap_bufs {
                buf.as_bytes_mut()[..bytes].fill(0);
            }
        }
    }

    /// Commits `n_toks` target taps (`pos0 .. pos0 + n_toks`) into DFlash-2's SWA-2048 context KV ring.
    fn commit_dflash_context(&mut self, pos0: usize, n_toks: usize) -> Result<()> {
        let Some(df) = self.dflash.as_mut() else {
            return Ok(());
        };
        let h = df.cfg.hidden_size;
        let mut cmd = self.dev.begin_cmd()?;

        // 1. Pack 5 taps [n_toks, H] -> [n_toks, 5 * H]
        metal_dispatch(
            &mut cmd,
            &self.pipes.dflash_pack_taps,
            [(h as u32).div_ceil(256), n_toks as u32, 1],
            [256, 1, 1],
            &[
                (&df.tap_bufs[0], 0),
                (&df.tap_bufs[1], 0),
                (&df.tap_bufs[2], 0),
                (&df.tap_bufs[3], 0),
                (&df.tap_bufs[4], 0),
                (&df.packed_taps, 0),
            ],
            &PackTapsParams {
                n_toks: n_toks as u32,
                hidden: h as u32,
            },
        );

        // 2. fc(packed_taps) -> ctx_hidden, then hidden_norm(ctx_hidden) in-place via blk_h?
        // Use `self.normed` as temp so `ctx_hidden` receives normed output cleanly.
        dispatch_dflash_linear(
            &mut cmd,
            &self.pipes,
            &df.packed_taps,
            &df.fc,
            &self.normed,
            n_toks,
        );
        metal_dispatch(
            &mut cmd,
            &self.pipes.rmsnorm_bf16,
            [n_toks as u32, 1, 1],
            [256, 1, 1],
            &[(&self.normed, 0), (&df.hidden_norm, 0), (&df.ctx_hidden, 0)],
            &RmsNormParams {
                eps: df.cfg.rms_norm_eps,
                dim: h as u32,
                rows: n_toks as u32,
                plus_one: 0,
            },
        );

        // 3. Project context K, V for each of the 5 draft layers and append to SWA-2048 ring
        for (l, lw) in df.layers.iter().enumerate() {
            dispatch_dflash_linear(
                &mut cmd,
                &self.pipes,
                &df.ctx_hidden,
                &lw.k_proj,
                &df.ctx_k_tmp,
                n_toks,
            );
            dispatch_dflash_linear(
                &mut cmd,
                &self.pipes,
                &df.ctx_hidden,
                &lw.v_proj,
                &df.ctx_v_tmp,
                n_toks,
            );
            metal_dispatch(
                &mut cmd,
                &self.pipes.dflash_qk_norm_rope_kv,
                [df.cfg.num_key_value_heads as u32, n_toks as u32, 1],
                [64, 1, 1],
                &[
                    (&df.blk_q, 0),
                    (&df.ctx_k_tmp, 0),
                    (&df.ctx_v_tmp, 0),
                    (&lw.q_norm, 0),
                    (&lw.k_norm, 0),
                    (&df.kv_k[l], 0),
                    (&df.kv_v[l], 0),
                ],
                &DflashQkNormRopeKvParams {
                    pos0: pos0 as u32,
                    n_toks: n_toks as u32,
                    n_q: df.cfg.num_attention_heads as u32,
                    n_kv: df.cfg.num_key_value_heads as u32,
                    head_dim: df.cfg.head_dim as u32,
                    eps: df.cfg.rms_norm_eps,
                    rope_theta: df.cfg.rope_theta,
                    kv_cap: df.cfg.sliding_window as u32,
                    do_q: 0,
                    write_kv: 1,
                },
            );
        }

        cmd.commit_and_wait()?;
        df.ctx_len = pos0 + n_toks;
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "encodes complete 5-layer DFlash-2 draft + lm_head + selector lattice in one Metal command buffer"
    )]
    fn run_dflash_draft_gpu(&mut self, anchor_tok: u32) -> Result<()> {
        let df = self.dflash.as_mut().expect("dflash present");
        let b = df.cfg.block_size;
        let n_slots = df.cfg.num_draft_tokens();
        let h = df.cfg.hidden_size;
        let inter = df.cfg.intermediate_size;
        let vocab = self.cfg.vocab_size;

        // Fill block token IDs: [anchor_tok, mask_tok, ..., mask_tok]
        {
            let mut toks = vec![df.cfg.mask_token_id; b];
            toks[0] = anchor_tok;
            write_u32s(&mut df.blk_toks, &toks);
        }

        let norm_embed = std::env::var("SIPHON_DFLASH_NORM_EMBED").ok().as_deref() == Some("1");
        let apply_target_softcap =
            std::env::var("SIPHON_DFLASH_SOFTCAP").ok().as_deref() == Some("1");

        let mut cmd = self.dev.begin_cmd()?;

        // 1. Target embed_tokens (RAW un-normed by default for Muse Glimmer DFlash-2)
        metal_dispatch(
            &mut cmd,
            &self.pipes.embed_nvfp4,
            [b as u32, 1, 1],
            [256, 1, 1],
            &[
                (&df.blk_toks, 0),
                (&self.weights.embed_tokens.w_u8, 0),
                (&self.weights.embed_tokens.sc_u8, 0),
                (&df.blk_h, 0),
            ],
            &EmbedParams {
                gs2: self.weights.embed_tokens.gs2,
                eps: self.cfg.rms_norm_eps,
                hidden: h as u32,
                n_toks: b as u32,
                apply_norm: u32::from(norm_embed),
            },
        );

        let dflash_scale = 1.0_f32 / (df.cfg.head_dim as f32).sqrt();
        let n_blk_h = (b * h) as u32;
        let n_blk_inter = (b * inter) as u32;

        // 2. Five Qwen3-style DFlash-2 layers with grouped 2-tap dynamic convs
        for (l, lw) in df.layers.iter().enumerate() {
            // input_layernorm (plain RMSNorm, plus_one = 0)
            metal_dispatch(
                &mut cmd,
                &self.pipes.rmsnorm_bf16,
                [b as u32, 1, 1],
                [256, 1, 1],
                &[(&df.blk_h, 0), (&lw.input_norm, 0), (&df.blk_norm, 0)],
                &RmsNormParams {
                    eps: df.cfg.rms_norm_eps,
                    dim: h as u32,
                    rows: b as u32,
                    plus_one: 0,
                },
            );

            // attention_conv prepare
            dispatch_bf16_gemm(
                &mut cmd,
                &self.pipes,
                &df.blk_norm,
                &lw.attn_conv.kernel_projection,
                &df.blk_conv_delta,
                b,
                lw.attn_conv.proj_out_dim,
                h,
            );
            metal_dispatch(
                &mut cmd,
                &self.pipes.dflash_conv_apply,
                [(h as u32).div_ceil(256), b as u32, 1],
                [256, 1, 1],
                &[
                    (&df.blk_norm, 0),
                    (&lw.attn_conv.base_kernel, 0),
                    (&df.blk_conv_delta, 0),
                    (&df.blk_conv_in, 0),
                ],
                &DflashConvParams {
                    block_len: b as u32,
                    hidden: h as u32,
                    group_size: df.cfg.conv_group_size as u32,
                    side: 0,
                },
            );

            // q/k/v projections (fused 3-way QKV when NVFP4, reusing mg_gemm_nvfp4_qkvg_bf16)
            if let (DflashLinear::Nvfp4(qp), DflashLinear::Nvfp4(kp), DflashLinear::Nvfp4(vp)) =
                (&lw.q_proj, &lw.k_proj, &lw.v_proj)
            {
                let n_q = qp.out_dim as u32;
                let n_kv = kp.out_dim as u32;
                let total_blks = (n_q + n_kv * 2).div_ceil(32);
                metal_dispatch(
                    &mut cmd,
                    &self.pipes.gemm_nvfp4_qkvg,
                    [total_blks, (b as u32).div_ceil(16), 1],
                    [128, 1, 1],
                    &[
                        (&df.blk_conv_in, 0),
                        (&qp.w_u8, 0),
                        (&qp.sc_u8, 0),
                        (&kp.w_u8, 0),
                        (&kp.sc_u8, 0),
                        (&vp.w_u8, 0),
                        (&vp.sc_u8, 0),
                        (&qp.w_u8, 0),
                        (&qp.sc_u8, 0),
                        (&df.blk_q, 0),
                        (&df.blk_k, 0),
                        (&df.blk_v, 0),
                        (&df.blk_q, 0),
                    ],
                    &GemmQkvgParams {
                        gs2_q: qp.gs2,
                        gs2_k: kp.gs2,
                        gs2_v: vp.gs2,
                        gs2_g: qp.gs2,
                        m: b as u32,
                        n_q,
                        n_kv,
                        k: h as u32,
                    },
                );
            } else {
                dispatch_dflash_linear(
                    &mut cmd,
                    &self.pipes,
                    &df.blk_conv_in,
                    &lw.q_proj,
                    &df.blk_q,
                    b,
                );
                dispatch_dflash_linear(
                    &mut cmd,
                    &self.pipes,
                    &df.blk_conv_in,
                    &lw.k_proj,
                    &df.blk_k,
                    b,
                );
                dispatch_dflash_linear(
                    &mut cmd,
                    &self.pipes,
                    &df.blk_conv_in,
                    &lw.v_proj,
                    &df.blk_v,
                    b,
                );
            }

            // Weighted QK-norm + RoPE at positions [ctx_len .. ctx_len + b) (no KV cache write!)
            metal_dispatch(
                &mut cmd,
                &self.pipes.dflash_qk_norm_rope_kv,
                [
                    (df.cfg.num_attention_heads + df.cfg.num_key_value_heads) as u32,
                    b as u32,
                    1,
                ],
                [64, 1, 1],
                &[
                    (&df.blk_q, 0),
                    (&df.blk_k, 0),
                    (&df.blk_v, 0),
                    (&lw.q_norm, 0),
                    (&lw.k_norm, 0),
                    (&df.kv_k[l], 0),
                    (&df.kv_v[l], 0),
                ],
                &DflashQkNormRopeKvParams {
                    pos0: df.ctx_len as u32,
                    n_toks: b as u32,
                    n_q: df.cfg.num_attention_heads as u32,
                    n_kv: df.cfg.num_key_value_heads as u32,
                    head_dim: df.cfg.head_dim as u32,
                    eps: df.cfg.rms_norm_eps,
                    rope_theta: df.cfg.rope_theta,
                    kv_cap: df.cfg.sliding_window as u32,
                    do_q: 1,
                    write_kv: 0,
                },
            );

            // Hybrid context SWA + bidirectional block attention (1 simdgroup = 32 threads, zero barriers)
            metal_dispatch(
                &mut cmd,
                &self.pipes.dflash_attn_bf16,
                [df.cfg.num_attention_heads as u32, b as u32, 1],
                [32, 1, 1],
                &[
                    (&df.blk_q, 0),
                    (&df.blk_k, 0),
                    (&df.blk_v, 0),
                    (&df.kv_k[l], 0),
                    (&df.kv_v[l], 0),
                    (&df.blk_attn_out, 0),
                ],
                &DflashAttnParams {
                    ctx_len: df.ctx_len as u32,
                    blk_len: b as u32,
                    n_q: df.cfg.num_attention_heads as u32,
                    n_kv: df.cfg.num_key_value_heads as u32,
                    head_dim: df.cfg.head_dim as u32,
                    scale: dflash_scale,
                    window: df.cfg.sliding_window as u32,
                    kv_cap: df.cfg.sliding_window as u32,
                },
            );

            // o_proj -> attention_conv finish -> residual add
            dispatch_dflash_linear(
                &mut cmd,
                &self.pipes,
                &df.blk_attn_out,
                &lw.o_proj,
                &df.blk_o_out,
                b,
            );
            metal_dispatch(
                &mut cmd,
                &self.pipes.dflash_conv_apply,
                [(h as u32).div_ceil(256), b as u32, 1],
                [256, 1, 1],
                &[
                    (&df.blk_o_out, 0),
                    (&lw.attn_conv.base_kernel, 0),
                    (&df.blk_conv_delta, 0),
                    (&df.blk_conv_out, 0),
                ],
                &DflashConvParams {
                    block_len: b as u32,
                    hidden: h as u32,
                    group_size: df.cfg.conv_group_size as u32,
                    side: 1,
                },
            );
            metal_dispatch(
                &mut cmd,
                &self.pipes.add_inplace_bf16,
                [n_blk_h.div_ceil(256), 1, 1],
                [256, 1, 1],
                &[(&df.blk_h, 0), (&df.blk_conv_out, 0)],
                &ElemParams { n_elems: n_blk_h },
            );

            // post_attention_layernorm -> mlp_conv prepare -> SwiGLU MLP -> mlp_conv finish -> residual add
            metal_dispatch(
                &mut cmd,
                &self.pipes.rmsnorm_bf16,
                [b as u32, 1, 1],
                [256, 1, 1],
                &[(&df.blk_h, 0), (&lw.post_attn_norm, 0), (&df.blk_norm, 0)],
                &RmsNormParams {
                    eps: df.cfg.rms_norm_eps,
                    dim: h as u32,
                    rows: b as u32,
                    plus_one: 0,
                },
            );
            dispatch_bf16_gemm(
                &mut cmd,
                &self.pipes,
                &df.blk_norm,
                &lw.mlp_conv.kernel_projection,
                &df.blk_conv_delta,
                b,
                lw.mlp_conv.proj_out_dim,
                h,
            );
            metal_dispatch(
                &mut cmd,
                &self.pipes.dflash_conv_apply,
                [(h as u32).div_ceil(256), b as u32, 1],
                [256, 1, 1],
                &[
                    (&df.blk_norm, 0),
                    (&lw.mlp_conv.base_kernel, 0),
                    (&df.blk_conv_delta, 0),
                    (&df.blk_conv_in, 0),
                ],
                &DflashConvParams {
                    block_len: b as u32,
                    hidden: h as u32,
                    group_size: df.cfg.conv_group_size as u32,
                    side: 0,
                },
            );
            if let (DflashLinear::Nvfp4(wg), DflashLinear::Nvfp4(wu)) = (&lw.mlp_gate, &lw.mlp_up) {
                dispatch_nvfp4_gate_up_swiglu(
                    &mut cmd,
                    &self.pipes,
                    &df.blk_conv_in,
                    wg,
                    wu,
                    &df.blk_swiglu,
                    b,
                );
            } else {
                dispatch_dflash_linear(
                    &mut cmd,
                    &self.pipes,
                    &df.blk_conv_in,
                    &lw.mlp_gate,
                    &df.blk_gate,
                    b,
                );
                dispatch_dflash_linear(
                    &mut cmd,
                    &self.pipes,
                    &df.blk_conv_in,
                    &lw.mlp_up,
                    &df.blk_up,
                    b,
                );
                metal_dispatch(
                    &mut cmd,
                    &self.pipes.swiglu_bf16,
                    [n_blk_inter.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &[(&df.blk_gate, 0), (&df.blk_up, 0), (&df.blk_swiglu, 0)],
                    &ElemParams {
                        n_elems: n_blk_inter,
                    },
                );
            }
            dispatch_dflash_linear(
                &mut cmd,
                &self.pipes,
                &df.blk_swiglu,
                &lw.mlp_down,
                &df.blk_down,
                b,
            );
            metal_dispatch(
                &mut cmd,
                &self.pipes.dflash_conv_apply,
                [(h as u32).div_ceil(256), b as u32, 1],
                [256, 1, 1],
                &[
                    (&df.blk_down, 0),
                    (&lw.mlp_conv.base_kernel, 0),
                    (&df.blk_conv_delta, 0),
                    (&df.blk_conv_out, 0),
                ],
                &DflashConvParams {
                    block_len: b as u32,
                    hidden: h as u32,
                    group_size: df.cfg.conv_group_size as u32,
                    side: 1,
                },
            );
            metal_dispatch(
                &mut cmd,
                &self.pipes.add_inplace_bf16,
                [n_blk_h.div_ceil(256), 1, 1],
                [256, 1, 1],
                &[(&df.blk_h, 0), (&df.blk_conv_out, 0)],
                &ElemParams { n_elems: n_blk_h },
            );
        }

        // 3. Final norm on rows 1..b (the 15 mask slots) -> target lm_head -> top-16 -> selector lattice
        let mask_row_byte_off = (h * 2) as u64;
        metal_dispatch(
            &mut cmd,
            &self.pipes.rmsnorm_bf16,
            [n_slots as u32, 1, 1],
            [256, 1, 1],
            &[
                (&df.blk_h, mask_row_byte_off),
                (&df.final_norm, 0),
                (&df.blk_norm, 0),
            ],
            &RmsNormParams {
                eps: df.cfg.rms_norm_eps,
                dim: h as u32,
                rows: n_slots as u32,
                plus_one: 0,
            },
        );
        let (out_mul, softcap) = if apply_target_softcap {
            (self.cfg.output_multiplier, self.cfg.final_logit_softcapping)
        } else {
            (df.cfg.output_multiplier, df.cfg.final_logit_softcapping)
        };
        metal_dispatch(
            &mut cmd,
            &self.pipes.lm_head_nvfp4,
            [
                (vocab as u32).div_ceil(64),
                (n_slots as u32).div_ceil(16),
                1,
            ],
            [128, 1, 1],
            &[
                (&df.blk_norm, 0),
                (&self.weights.lm_head.w_u8, 0),
                (&self.weights.lm_head.sc_u8, 0),
                (&df.draft_logits, 0),
            ],
            &LmHeadParams {
                gs2: self.weights.lm_head.gs2,
                out_mul,
                softcap,
                m: n_slots as u32,
                vocab: vocab as u32,
                k: h as u32,
            },
        );
        metal_dispatch(
            &mut cmd,
            &self.pipes.dflash_topk_vocab,
            [n_slots as u32, 1, 1],
            [256, 1, 1],
            &[(&df.draft_logits, 0), (&df.top_ids, 0), (&df.top_vals, 0)],
            &TopkVocabParams {
                n_rows: n_slots as u32,
                vocab: vocab as u32,
                k_top: df.cfg.selector_top_k as u32,
            },
        );
        dispatch_bf16_gemm(
            &mut cmd,
            &self.pipes,
            &df.blk_norm,
            &df.sel_hidden_proj,
            &df.h_proj,
            n_slots,
            df.cfg.selector_rank,
            h,
        );
        metal_dispatch(
            &mut cmd,
            &self.pipes.dflash_selector_score,
            [df.cfg.selector_top_k as u32, n_slots as u32, 1],
            [256, 1, 1],
            &[
                (&df.top_ids, 0),
                (&df.top_vals, 0),
                (&df.h_proj, 0),
                (&df.sel_pred_cb, 0),
                (&df.sel_succ_cb, 0),
                (&df.sel_scores, 0),
            ],
            &SelectorScoreParams {
                anchor_tok,
                n_slots: n_slots as u32,
                top_k: df.cfg.selector_top_k as u32,
                rank: df.cfg.selector_rank as u32,
            },
        );

        cmd.commit_and_wait()
    }
}

/// Walks the DFlash-2 `[n_slots, top_k, top_k]` transition lattice to emit `n_slots` draft tokens
/// and their full realized top-K proposal distributions `q_rows[e][0..top_k]`.
pub(crate) fn walk_selector_lattice(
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

pub(crate) fn argmax_f32(xs: &[f32]) -> u32 {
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

pub(crate) fn splitmix64_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
}

pub(crate) fn softmax_with_sampling(logits: &[f32], sampling: &SamplingParams) -> Vec<f32> {
    let inv_t = 1.0_f32 / sampling.temperature.max(1e-6);
    let mut max_v = f32::NEG_INFINITY;
    for &l in logits {
        let v = l * inv_t;
        if v > max_v {
            max_v = v;
        }
    }
    let mut probs = vec![0.0_f32; logits.len()];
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
    probs
}

pub(crate) fn sample_residual(
    target_probs: &[f32],
    cand_ids: &[u32],
    q_row: &[f32; 16],
    rng: &mut u64,
) -> u32 {
    let mut res = target_probs.to_vec();
    for (&cid, &q) in cand_ids.iter().zip(q_row.iter()) {
        if let Some(p) = res.get_mut(cid as usize) {
            *p = (*p - q).max(0.0);
        }
    }
    let sum: f32 = res.iter().sum();
    if sum <= 1e-12 {
        return argmax_f32(target_probs);
    }
    let target = splitmix64_f32(rng) * sum;
    let mut acc = 0.0_f32;
    for (i, &p) in res.iter().enumerate() {
        acc += p;
        if target < acc {
            return i as u32;
        }
    }
    (res.len() - 1) as u32
}

const fn choose_attn_splits(seq_end: usize, n_toks: usize) -> u32 {
    if n_toks >= 8 || seq_end <= 512 {
        1
    } else if seq_end <= 4096 {
        4
    } else if seq_end <= 32_768 {
        16
    } else {
        64
    }
}

fn dispatch_nvfp4_linear(
    cmd: &mut MetalCmdEncoder,
    pipes: &MgPipelines,
    x: &MetalBuffer,
    w: &Nvfp4Linear,
    y: &MetalBuffer,
    m: usize,
) {
    if m == 1 {
        metal_dispatch(
            cmd,
            &pipes.gemv_nvfp4,
            [(w.out_dim as u32).div_ceil(8), 1, 1],
            [128, 1, 1],
            &[(x, 0), (&w.w_u8, 0), (&w.sc_u8, 0), (y, 0)],
            &GemvNvfp4Params {
                gs2: w.gs2,
                n: w.out_dim as u32,
                k: w.in_dim as u32,
            },
        );
    } else {
        metal_dispatch(
            cmd,
            &pipes.gemm_nvfp4,
            [(w.out_dim as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
            [64, 1, 1],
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
    pipes: &MgPipelines,
    x: &MetalBuffer,
    w_gate: &Nvfp4Linear,
    w_up: &Nvfp4Linear,
    y: &MetalBuffer,
    m: usize,
) {
    if m == 1 {
        metal_dispatch(
            cmd,
            &pipes.gemv_nvfp4_gate_up_swiglu,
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
    } else {
        metal_dispatch(
            cmd,
            &pipes.gemm_nvfp4_gate_up_swiglu,
            [
                (w_gate.out_dim as u32).div_ceil(32),
                (m as u32).div_ceil(16),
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
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "standard GEMM (x, w, y, m, n, k) parameters"
)]
fn dispatch_bf16_gemm(
    cmd: &mut MetalCmdEncoder,
    pipes: &MgPipelines,
    x: &MetalBuffer,
    w: &MetalBuffer,
    y: &MetalBuffer,
    m: usize,
    n: usize,
    k: usize,
) {
    let (grid_x, grid_y) = if m == 1 {
        ((n as u32).div_ceil(4), 1)
    } else if m <= 16 && n <= 512 && k >= 1024 {
        (n as u32, m as u32)
    } else {
        ((n as u32).div_ceil(32), (m as u32).div_ceil(16))
    };
    metal_dispatch(
        cmd,
        &pipes.gemm_bf16,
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

#[expect(
    clippy::many_single_char_names,
    reason = "standard linear (x, w, y, m) parameters"
)]
fn dispatch_dflash_linear(
    cmd: &mut MetalCmdEncoder,
    pipes: &MgPipelines,
    x: &MetalBuffer,
    w: &DflashLinear,
    y: &MetalBuffer,
    m: usize,
) {
    match w {
        DflashLinear::Nvfp4(l) => dispatch_nvfp4_linear(cmd, pipes, x, l, y, m),
        DflashLinear::Bf16 {
            w: buf,
            out_dim,
            in_dim,
        } => dispatch_bf16_gemm(cmd, pipes, x, buf, y, m, *out_dim, *in_dim),
    }
}

fn load_bf16(
    dev: &MetalDevice,
    ckpt: &Checkpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<MetalBuffer> {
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
    dev.buffer_from_bytes(ckpt.bytes(entry))
}

fn load_nvfp4(
    dev: &MetalDevice,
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
        w_u8: dev.buffer_from_bytes(ckpt.bytes(weight_entry))?,
        sc_u8: dev.buffer_from_bytes(ckpt.bytes(scale_entry))?,
        gs2,
        out_dim,
        in_dim,
    })
}

fn load_dflash_linear(
    dev: &MetalDevice,
    ckpt: &Checkpoint,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    is_nvfp4: bool,
) -> Result<DflashLinear> {
    if is_nvfp4 {
        Ok(DflashLinear::Nvfp4(load_nvfp4(
            dev, ckpt, prefix, out_dim, in_dim,
        )?))
    } else {
        let w = load_bf16(dev, ckpt, &format!("{prefix}.weight"), &[out_dim, in_dim])?;
        Ok(DflashLinear::Bf16 { w, out_dim, in_dim })
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedParams {
    gs2: f32,
    eps: f32,
    hidden: u32,
    n_toks: u32,
    apply_norm: u32,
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
struct PostNormAddRmsNormParams {
    post_eps: f32,
    next_eps: f32,
    dim: u32,
    rows: u32,
    do_next: u32,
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
struct GemmBf16Params {
    m: u32,
    n: u32,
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
struct QkNormKvNvfp4Params {
    pos0: u32,
    n_toks: u32,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    eps: f32,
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
struct GqaAttnNvfp4SplitkParams {
    pos0: u32,
    n_toks: u32,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    scale: f32,
    n_splits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GqaAttnSplitkReduceParams {
    n_toks: u32,
    n_q: u32,
    head_dim: u32,
    n_splits: u32,
    use_gate: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ElemParams {
    n_elems: u32,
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
struct DflashConvParams {
    block_len: u32,
    hidden: u32,
    group_size: u32,
    side: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DflashAttnParams {
    ctx_len: u32,
    blk_len: u32,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    scale: f32,
    window: u32,
    kv_cap: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TopkVocabParams {
    n_rows: u32,
    vocab: u32,
    k_top: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SelectorScoreParams {
    anchor_tok: u32,
    n_slots: u32,
    top_k: u32,
    rank: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PackTapsParams {
    n_toks: u32,
    hidden: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ArgmaxParams {
    n_rows: u32,
    vocab: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemvQkvgParams {
    gs2_q: f32,
    gs2_k: f32,
    gs2_v: f32,
    gs2_g: f32,
    n_q: u32,
    n_kv: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmQkvgParams {
    gs2_q: f32,
    gs2_k: f32,
    gs2_v: f32,
    gs2_g: f32,
    m: u32,
    n_q: u32,
    n_kv: u32,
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

fn write_u32s(buf: &mut MetalBuffer, xs: &[u32]) {
    let dst = buf.as_bytes_mut();
    for (i, &v) in xs.iter().enumerate() {
        dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
}
