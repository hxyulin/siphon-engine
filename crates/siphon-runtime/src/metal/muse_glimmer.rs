//! Native Apple Silicon Metal inference runtime for Meta Muse Glimmer 1.5 (`30B` dense
//! 3:1 SWA-2048 / global NoPE) with native ModelOpt `W4A16_NVFP4` weights, unit-scale NVFP4
//! global KV cache, and `DFlash-2` speculative decoding (both NVFP4 and BF16 drafters).

use std::{path::Path, time::Instant};

use anyhow::{Context as _, Result, bail, ensure};
use safetensors::Dtype;
pub use siphon::muse_glimmer::{Dflash2StepResult, MuseGlimmerKvMode};
use siphon::{
    BatchMedia, BatchModel, BatchPrefillResult, Checkpoint, MuseGlimmerConfig,
    MuseGlimmerDflashConfig, SamplingParams, SpecStepOutput,
    muse_glimmer::{MG_MAX_ATTN_PART_SLOTS, MG_MAX_LOGIT_ROWS, MG_SWA_RING_EXTRA},
};
use siphon_kernels::emit_muse_glimmer_metal_source;

use super::device::{MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline};
use super::mistral5::sample_logits;
pub(crate) use crate::host_sampling::{argmax_f32, softmax_with_sampling, splitmix64_f32};

/// Default prefill chunk size on Apple Silicon Metal (`BM=128` Metal 4 NA prefill peaks at `M=512`).
pub const DEFAULT_MG_PREFILL_CHUNK: usize = 512;

/// Maximum concurrent request slots supported on Metal (`B = 1..=8`).
pub const MAX_MG_METAL_BATCH: usize = 8;

/// Maximum number of host-RAM SWA (+ DFlash) prefix snapshots retained per slot (6-entry LRU).
const MAX_SWA_SNAPSHOTS: usize = 6;

/// Preferred unused token headroom retained for active slots when admitting a new concurrent stream.
const SHARED_KV_ACTIVE_HEADROOM: usize = 2048;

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

/// Host-RAM snapshot of the 39 SWA-2048 (+32 slack) target rings and optional 5 DFlash-2 SWA rings
/// (`~119 MiB` per entry), enabling O(1) bit-exact multi-turn prefix reuse while the 13 global
/// linear KV layers stay untouched in place.
struct SwaPrefixSnapshot {
    tokens: Vec<u32>,
    swa_k: Vec<Vec<u8>>,
    swa_v: Vec<Vec<u8>>,
    dflash_k: Vec<Vec<u8>>,
    dflash_v: Vec<Vec<u8>>,
}

/// Per-slot KV position, dynamic global-KV slab reservation, and host-RAM prefix cache state.
struct SlotKvState {
    /// Whether a request is currently running in this slot (`false` once released, though
    /// `live_tokens` and `swa_snaps` remain warm for prefix reuse until overwritten).
    active: bool,
    /// Current token count stored in this slot (`0..=global_limit()`).
    pos: usize,
    /// Start token offset inside the shared global KV pool (`0..capacity`).
    global_base: usize,
    /// Exclusive end token offset reserved for this slot inside `[0..capacity]`.
    global_end: usize,
    /// Cache keys currently stored in this slot's KV (`len == pos`).
    live_tokens: Vec<u32>,
    /// Host-RAM 6-entry LRU of SWA (+ DFlash for slot 0) prefix snapshots.
    swa_snaps: Vec<SwaPrefixSnapshot>,
    /// Per-slot PRNG state used by `BatchModel` sampling.
    rng_state: u64,
}

impl SlotKvState {
    fn new(global_base: usize, global_end: usize) -> Self {
        Self {
            active: false,
            pos: 0,
            global_base,
            global_end,
            live_tokens: Vec::new(),
            swa_snaps: Vec::with_capacity(MAX_SWA_SNAPSHOTS),
            rng_state: 0,
        }
    }

    fn invalidate(&mut self) {
        self.pos = 0;
        self.live_tokens.clear();
        self.swa_snaps.clear();
    }
}

#[derive(Clone, Copy)]
enum ForwardKvMode<'a> {
    SingleSlot { slot: usize, pos0: usize },
    BatchedSlots { slots: &'a [usize] },
}

struct MgPipelines {
    _lib: MetalLibrary,
    is_metal4: bool,
    embed_nvfp4: MetalPipeline,
    rmsnorm_bf16: MetalPipeline,
    post_norm_add_rmsnorm: MetalPipeline,
    gemv_nvfp4: MetalPipeline,
    gemv_nvfp4_qkvg: MetalPipeline,
    gemv_nvfp4_gate_up_swiglu: MetalPipeline,
    gemm_nvfp4: MetalPipeline,
    gemm_nvfp4_qkvg: MetalPipeline,
    gemm_nvfp4_gate_up_swiglu: MetalPipeline,
    gemm_nvfp4_prefill: MetalPipeline,
    gemm_nvfp4_prefill_qkvg: MetalPipeline,
    gemm_nvfp4_prefill_gate_up_swiglu: MetalPipeline,
    lm_head_nvfp4: MetalPipeline,
    gemm_bf16: MetalPipeline,
    gemm_bf16_small_n: MetalPipeline,
    qk_norm_rope_kv_bf16: MetalPipeline,
    qk_norm_kv_nvfp4: MetalPipeline,
    gqa_attn_bf16: MetalPipeline,
    gqa_attn_nvfp4_splitk: MetalPipeline,
    gqa_attn_splitk_reduce: MetalPipeline,
    qk_norm_rope_kv_bf16_batched: MetalPipeline,
    qk_norm_kv_nvfp4_batched: MetalPipeline,
    gqa_attn_bf16_batched: MetalPipeline,
    gqa_attn_nvfp4_splitk_batched: MetalPipeline,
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
        let is_metal4 = lib.is_metal4();
        Ok(Self {
            is_metal4,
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
            gemm_nvfp4_prefill: dev.create_pipeline(&lib, "mg_gemm_nvfp4_prefill_bf16")?,
            gemm_nvfp4_prefill_qkvg: dev
                .create_pipeline(&lib, "mg_gemm_nvfp4_prefill_qkvg_bf16")?,
            gemm_nvfp4_prefill_gate_up_swiglu: dev
                .create_pipeline(&lib, "mg_gemm_nvfp4_prefill_gate_up_swiglu_bf16")?,
            lm_head_nvfp4: dev.create_pipeline(&lib, "mg_lm_head_nvfp4_f32")?,
            gemm_bf16: dev.create_pipeline(&lib, "mg_gemm_bf16")?,
            gemm_bf16_small_n: dev.create_pipeline(&lib, "mg_gemm_bf16_small_n")?,
            qk_norm_rope_kv_bf16: dev.create_pipeline(&lib, "mg_qk_norm_rope_kv_append_bf16")?,
            qk_norm_kv_nvfp4: dev.create_pipeline(&lib, "mg_qk_norm_kv_append_nvfp4")?,
            gqa_attn_bf16: dev.create_pipeline(&lib, "mg_gqa_attn_bf16")?,
            gqa_attn_nvfp4_splitk: dev.create_pipeline(&lib, "mg_gqa_attn_nvfp4_splitk")?,
            gqa_attn_splitk_reduce: dev.create_pipeline(&lib, "mg_gqa_attn_splitk_reduce")?,
            qk_norm_rope_kv_bf16_batched: dev
                .create_pipeline(&lib, "mg_qk_norm_rope_kv_append_bf16_batched")?,
            qk_norm_kv_nvfp4_batched: dev
                .create_pipeline(&lib, "mg_qk_norm_kv_append_nvfp4_batched")?,
            gqa_attn_bf16_batched: dev.create_pipeline(&lib, "mg_gqa_attn_bf16_batched")?,
            gqa_attn_nvfp4_splitk_batched: dev
                .create_pipeline(&lib, "mg_gqa_attn_nvfp4_splitk_batched")?,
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

/// Complete Apple Silicon Metal runtime for Meta Muse Glimmer 1.5 (+ optional DFlash-2,
/// multi-slot continuous batching `B = 1..=8`, and 6-entry host-RAM prefix caching).
pub struct MuseGlimmerMetalModel {
    dev: MetalDevice,
    cfg: MuseGlimmerConfig,
    weights: MuseGlimmerMetalWeights,
    pipes: MgPipelines,
    kv_mode: MuseGlimmerKvMode,
    capacity: usize,
    max_batch: usize,
    swa_ring_cap: usize,
    swa_slot_bytes: usize,
    max_chunk: usize,
    slots: Vec<SlotKvState>,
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
    batch_pos_ids: MetalBuffer,
    batch_slot_offsets: MetalBuffer,
    /// Optional attached DFlash-2 speculative drafter (NVFP4 or BF16).
    dflash: Option<Dflash2State>,
}

impl MuseGlimmerMetalModel {
    /// Creates a single-stream Metal Muse Glimmer 1.5 engine with optional DFlash-2 drafter.
    pub fn new(
        model_dir: impl AsRef<Path>,
        dflash_dir: Option<&Path>,
        kv_mode: MuseGlimmerKvMode,
        capacity: usize,
    ) -> Result<Self> {
        Self::new_batched(model_dir, dflash_dir, kv_mode, capacity, 1)
    }

    /// Creates a Metal Muse Glimmer 1.5 engine with up to `max_batch` concurrent request slots
    /// (`1..=8`) sharing a contiguous `capacity`-token global KV pool (with dedicated per-slot
    /// SWA-2048+32 rings and optional solo DFlash-2 drafter on slot 0).
    pub fn new_batched(
        model_dir: impl AsRef<Path>,
        dflash_dir: Option<&Path>,
        kv_mode: MuseGlimmerKvMode,
        capacity: usize,
        max_batch: usize,
    ) -> Result<Self> {
        let max_batch = max_batch.clamp(1, MAX_MG_METAL_BATCH);
        let dev = MetalDevice::system_default()?;
        let cfg = MuseGlimmerConfig::load(model_dir.as_ref())?;
        let pipes = MgPipelines::compile(&dev)?;
        let weights = MuseGlimmerMetalWeights::load(&dev, model_dir.as_ref(), &cfg)?;
        let max_chunk = DEFAULT_MG_PREFILL_CHUNK;
        let cap = capacity.max(cfg.sliding_window);
        let swa_ring_cap = cfg.sliding_window + MG_SWA_RING_EXTRA;

        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let swa_slot_bytes = swa_ring_cap * kv_w * 2;

        let mut kv_caches = Vec::with_capacity(cfg.num_hidden_layers);
        let mut kv_bytes = 0usize;
        for &is_swa in &cfg.is_sliding {
            if is_swa {
                let bytes = swa_slot_bytes * max_batch;
                kv_bytes += bytes * 2;
                kv_caches.push(LayerKvCache::SwaBf16 {
                    k: dev.alloc_buffer(bytes)?,
                    v: dev.alloc_buffer(bytes)?,
                });
            } else {
                match kv_mode {
                    MuseGlimmerKvMode::Bf16 => {
                        let bytes = cap * kv_w * 2;
                        kv_bytes += bytes * 2;
                        kv_caches.push(LayerKvCache::GlobalBf16 {
                            k: dev.alloc_buffer(bytes)?,
                            v: dev.alloc_buffer(bytes)?,
                        });
                    }
                    MuseGlimmerKvMode::Nvfp4 => {
                        let data_bytes = cap * cfg.num_key_value_heads * 64;
                        let sc_bytes = cap * cfg.num_key_value_heads * 8;
                        kv_bytes += (data_bytes + sc_bytes) * 2;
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
        eprintln!(
            "[muse-glimmer-metal] allocated KV caches (cap={}, streams={}, swa_ring={}, mode={:?}): {:.2} GiB",
            cap,
            max_batch,
            swa_ring_cap,
            kv_mode,
            kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        let part_slots = MG_MAX_ATTN_PART_SLOTS.max(max_chunk);
        let logit_rows = MG_MAX_LOGIT_ROWS.min(max_chunk);
        let dflash = match dflash_dir {
            Some(dir) => Some(Dflash2State::load(&dev, dir, &cfg, max_chunk)?),
            None => None,
        };

        let mut slots = Vec::with_capacity(max_batch);
        slots.push(SlotKvState::new(0, cap));
        for _ in 1..max_batch {
            slots.push(SlotKvState::new(0, 0));
        }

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
            part_o: dev.alloc_buffer(part_slots * cfg.num_attention_heads * cfg.head_dim * 4)?,
            part_ml: dev.alloc_buffer(part_slots * cfg.num_attention_heads * 2 * 4)?,
            logits: dev.alloc_buffer(logit_rows * cfg.vocab_size * 4)?,
            argmax_ids: dev.alloc_buffer(logit_rows * 4)?,
            batch_pos_ids: dev.alloc_buffer(MAX_MG_METAL_BATCH * 4)?,
            batch_slot_offsets: dev.alloc_buffer(MAX_MG_METAL_BATCH * 4)?,
            dev,
            cfg,
            weights,
            pipes,
            kv_mode,
            capacity: cap,
            max_batch,
            swa_ring_cap,
            swa_slot_bytes,
            max_chunk,
            slots,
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

    /// Maximum concurrent request slots allocated on this engine.
    #[must_use]
    pub const fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// Aggregate global KV token capacity shared across all slots.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Current sequence position of slot 0.
    #[must_use]
    pub fn position(&self) -> usize {
        self.slots[0].pos
    }

    /// Resets KV positions for a fresh sequence on slot 0.
    pub fn reset(&mut self) {
        self.reset_slot(0);
    }

    fn reset_slot(&mut self, slot: usize) {
        self.slots[slot].pos = 0;
        self.slots[slot].live_tokens.clear();
        if slot == 0
            && let Some(df) = self.dflash.as_mut()
        {
            df.ctx_len = 0;
        }
    }

    /// Returns sorted, non-overlapping `[start, end)` intervals currently held by active slots
    /// other than `exclude_slot`.
    fn other_active_intervals(
        &self,
        exclude_slot: usize,
        headroom: Option<usize>,
    ) -> Vec<(usize, usize)> {
        let mut ivs: Vec<(usize, usize)> = self
            .slots
            .iter()
            .enumerate()
            .filter(|&(i, s)| i != exclude_slot && s.active && s.global_end > s.global_base)
            .map(|(_, s)| {
                let end = match headroom {
                    Some(h) => (s.global_base + s.pos + h).min(s.global_end),
                    None => s.global_end,
                };
                (s.global_base, end)
            })
            .collect();
        ivs.sort_unstable_by_key(|&(lo, _)| lo);
        ivs
    }

    /// Computes free contiguous intervals `[lo, hi)` in `[0, self.capacity)` outside `occupied`.
    fn free_intervals(&self, occupied: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::with_capacity(occupied.len() + 1);
        let mut cursor = 0usize;
        for &(lo, hi) in occupied {
            if lo > cursor {
                free.push((cursor, lo));
            }
            cursor = cursor.max(hi);
        }
        if cursor < self.capacity {
            free.push((cursor, self.capacity));
        }
        free
    }

    /// Trims excess unused global KV reservations on active slots other than `exclude_slot`
    /// down to `pos + headroom`.
    fn trim_other_active_reservations(&mut self, exclude_slot: usize, headroom: usize) {
        for (i, s) in self.slots.iter_mut().enumerate() {
            if i != exclude_slot && s.active && s.global_end > s.global_base {
                s.global_end = (s.global_base + s.pos + headroom).min(s.global_end);
            }
        }
    }

    fn span_is_free(&self, lo: usize, hi: usize, occupied: &[(usize, usize)]) -> bool {
        hi <= self.capacity && occupied.iter().all(|&(a, b)| hi <= a || lo >= b)
    }

    fn invalidate_overlapped_idle_slots(&mut self, keep_slot: usize, lo: usize, hi: usize) {
        for (i, s) in self.slots.iter_mut().enumerate() {
            if i == keep_slot || s.active {
                continue;
            }
            let s_hi = s.global_base + s.live_tokens.len();
            if s_hi > s.global_base && !(hi <= s.global_base || lo >= s_hi) {
                s.invalidate();
                s.global_base = 0;
                s.global_end = 0;
            }
        }
    }

    /// Ensures `slot` has room in the shared global KV pool to append `extra` tokens beyond
    /// its current `pos`, extending `global_end` into adjacent free space when available.
    fn ensure_slot_growth(&mut self, slot: usize, extra: usize) -> Result<()> {
        let needed_end = self.slots[slot].global_base + self.slots[slot].pos + extra;
        if needed_end <= self.slots[slot].global_end {
            return Ok(());
        }
        let occupied = self.other_active_intervals(slot, None);
        let cur_end = self.slots[slot].global_end;
        if self.span_is_free(cur_end, needed_end, &occupied) {
            self.slots[slot].global_end = needed_end;
            self.invalidate_overlapped_idle_slots(slot, cur_end, needed_end);
            return Ok(());
        }
        for headroom in [SHARED_KV_ACTIVE_HEADROOM, 256, 32, 0] {
            self.trim_other_active_reservations(slot, headroom);
            let occupied = self.other_active_intervals(slot, None);
            if self.span_is_free(cur_end, needed_end, &occupied) {
                self.slots[slot].global_end = needed_end;
                self.invalidate_overlapped_idle_slots(slot, cur_end, needed_end);
                return Ok(());
            }
        }
        bail!(
            "slot {slot} exhausted shared global KV span [{}, {}) while growing by {extra} tokens (pos={})",
            self.slots[slot].global_base,
            self.slots[slot].global_end,
            self.slots[slot].pos
        )
    }

    /// Returns `true` if `slot` can be admitted for `need_tokens` tokens in the shared global
    /// KV pool without evicting any active slot.
    #[must_use]
    pub fn can_admit_slot(&self, slot: usize, need_tokens: usize) -> bool {
        if slot >= self.max_batch || need_tokens > self.capacity {
            return false;
        }
        let occupied = self.other_active_intervals(slot, Some(32));
        let free = self.free_intervals(&occupied);
        free.iter().any(|&(lo, hi)| hi - lo >= need_tokens)
    }

    fn reserve_slot_global_span(
        &mut self,
        slot: usize,
        need_tokens: usize,
        has_warm_prefix: bool,
    ) -> Result<bool> {
        ensure!(
            need_tokens <= self.capacity,
            "prompt ({need_tokens} tokens) exceeds aggregate KV capacity ({})",
            self.capacity
        );
        let fair_headroom =
            (self.capacity / (self.max_batch * 2).max(2)).clamp(32, SHARED_KV_ACTIVE_HEADROOM);
        let headrooms = [fair_headroom, fair_headroom.min(256), 32];
        let mut chosen_occupied = Vec::new();
        let mut preserved_ok = false;
        let mut best_gap: Option<(usize, usize)> = None;
        for headroom in headrooms {
            self.trim_other_active_reservations(slot, headroom);
            let occupied = self.other_active_intervals(slot, None);
            if has_warm_prefix {
                let base = self.slots[slot].global_base;
                if self.span_is_free(base, base + need_tokens, &occupied) {
                    chosen_occupied = occupied;
                    preserved_ok = true;
                    break;
                }
            }
            let free = self.free_intervals(&occupied);
            if let Some(&(lo, hi)) = free
                .iter()
                .filter(|&&(lo, hi)| hi - lo >= need_tokens)
                .max_by_key(|&&(lo, hi)| hi - lo)
            {
                best_gap = Some((lo, hi));
                break;
            }
        }

        if preserved_ok {
            let base = self.slots[slot].global_base;
            let req_end = base + need_tokens;
            let max_end = chosen_occupied
                .iter()
                .find(|&&(lo, _)| lo >= base)
                .map_or(self.capacity, |&(lo, _)| lo);
            self.slots[slot].global_end = max_end;
            self.slots[slot].active = true;
            self.invalidate_overlapped_idle_slots(slot, base, req_end);
            return Ok(true);
        }

        let Some((gap_lo, gap_hi)) = best_gap else {
            bail!(
                "no contiguous free global KV span of {need_tokens} tokens available for slot {slot} (capacity={})",
                self.capacity
            );
        };

        let base = gap_lo;
        self.slots[slot].invalidate();
        self.slots[slot].global_base = base;
        self.slots[slot].global_end = gap_hi;
        self.slots[slot].active = true;
        if slot == 0
            && let Some(df) = self.dflash.as_mut()
        {
            df.ctx_len = 0;
        }
        self.invalidate_overlapped_idle_slots(slot, base, base + need_tokens);
        Ok(false)
    }

    /// Captures the 39 SWA-2048 (+32 slack) target rings of `slot` and (for slot 0) optional
    /// 5 DFlash-2 SWA rings into `slot`'s 6-entry host-RAM LRU snapshot cache.
    fn capture_swa_snapshot_for_slot(&mut self, slot: usize) {
        let swa_layers = self
            .kv_caches
            .iter()
            .filter(|c| matches!(c, LayerKvCache::SwaBf16 { .. }))
            .count();
        let df_layers = if slot == 0 {
            self.dflash.as_ref().map_or(0, |d| d.kv_k.len())
        } else {
            0
        };
        let swa_off = slot * self.swa_slot_bytes;
        let swa_end = swa_off + self.swa_slot_bytes;

        let mut snap = if let Some(idx) = self.slots[slot]
            .swa_snaps
            .iter()
            .position(|s| s.tokens == self.slots[slot].live_tokens)
        {
            self.slots[slot].swa_snaps.remove(idx)
        } else if self.slots[slot].swa_snaps.len() >= MAX_SWA_SNAPSHOTS {
            self.slots[slot].swa_snaps.remove(0)
        } else {
            let mut swa_k = Vec::with_capacity(swa_layers);
            let mut swa_v = Vec::with_capacity(swa_layers);
            for _ in 0..swa_layers {
                swa_k.push(vec![0u8; self.swa_slot_bytes]);
                swa_v.push(vec![0u8; self.swa_slot_bytes]);
            }
            let mut dflash_k = Vec::with_capacity(df_layers);
            let mut dflash_v = Vec::with_capacity(df_layers);
            if slot == 0
                && let Some(df) = self.dflash.as_ref()
            {
                for (k, v) in df.kv_k.iter().zip(df.kv_v.iter()) {
                    dflash_k.push(vec![0u8; k.len()]);
                    dflash_v.push(vec![0u8; v.len()]);
                }
            }
            SwaPrefixSnapshot {
                tokens: Vec::new(),
                swa_k,
                swa_v,
                dflash_k,
                dflash_v,
            }
        };

        snap.tokens.clear();
        snap.tokens.extend_from_slice(&self.slots[slot].live_tokens);
        let mut s_idx = 0usize;
        for cache in &self.kv_caches {
            if let LayerKvCache::SwaBf16 { k, v } = cache {
                snap.swa_k[s_idx].copy_from_slice(&k.as_bytes()[swa_off..swa_end]);
                snap.swa_v[s_idx].copy_from_slice(&v.as_bytes()[swa_off..swa_end]);
                s_idx += 1;
            }
        }
        if slot == 0
            && let Some(df) = self.dflash.as_ref()
        {
            for (i, (k, v)) in df.kv_k.iter().zip(df.kv_v.iter()).enumerate() {
                snap.dflash_k[i].copy_from_slice(k.as_bytes());
                snap.dflash_v[i].copy_from_slice(v.as_bytes());
            }
        }
        self.slots[slot].swa_snaps.push(snap);
    }

    /// Restores `slot`'s SWA target rings (and DFlash-2 rings for slot 0) from `swa_snaps[idx]`
    /// (promoting it to MRU) to rewind `slot.pos` to `snap.tokens.len()` while keeping the 13
    /// global linear KV layers intact.
    fn restore_swa_snapshot_for_slot(&mut self, slot: usize, idx: usize) -> usize {
        let snap = self.slots[slot].swa_snaps.remove(idx);
        let snap_len = snap.tokens.len();
        let swa_off = slot * self.swa_slot_bytes;
        let swa_end = swa_off + self.swa_slot_bytes;
        let mut s_idx = 0usize;
        for cache in &mut self.kv_caches {
            if let LayerKvCache::SwaBf16 { k, v } = cache {
                k.as_bytes_mut()[swa_off..swa_end].copy_from_slice(&snap.swa_k[s_idx]);
                v.as_bytes_mut()[swa_off..swa_end].copy_from_slice(&snap.swa_v[s_idx]);
                s_idx += 1;
            }
        }
        if slot == 0
            && let Some(df) = self.dflash.as_mut()
        {
            for (i, (k, v)) in df.kv_k.iter_mut().zip(df.kv_v.iter_mut()).enumerate() {
                k.as_bytes_mut().copy_from_slice(&snap.dflash_k[i]);
                v.as_bytes_mut().copy_from_slice(&snap.dflash_v[i]);
            }
            df.ctx_len = snap_len;
        }
        self.slots[slot].pos = snap_len;
        self.slots[slot].live_tokens.truncate(snap_len);
        self.slots[slot].swa_snaps.push(snap);
        snap_len
    }

    /// Prefills `tokens` with exact in-place prefix caching on slot 0 and returns
    /// `(last_logits, cached_tokens)`.
    pub fn prefill_cached(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, usize)> {
        self.prefill_slot_cached_internal(0, tokens, tokens, &[])
    }

    #[expect(
        clippy::too_many_lines,
        reason = "shared-KV reservation, prefix cache lookup, and multi-savepoint prefill"
    )]
    fn prefill_slot_cached_internal(
        &mut self,
        slot: usize,
        tokens: &[u32],
        cache_key: &[u32],
        save_points: &[usize],
    ) -> Result<(Vec<f32>, usize)> {
        ensure!(
            slot < self.max_batch,
            "slot {slot} out of bounds (max_batch={})",
            self.max_batch
        );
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

        let has_warm_prefix = !self.slots[slot].live_tokens.is_empty()
            && self.slots[slot]
                .live_tokens
                .first()
                .zip(cache_key.first())
                .is_some_and(|(a, b)| a == b);
        let preserved = self.reserve_slot_global_span(slot, tokens.len(), has_warm_prefix)?;

        let cached_tokens = if preserved {
            let swa_win = self.cfg.sliding_window;
            let live_len = self.slots[slot].live_tokens.len();
            let lcp_live = self.slots[slot]
                .live_tokens
                .iter()
                .zip(cache_key.iter())
                .take_while(|(a, b)| a == b)
                .count();

            let live_usable = if lcp_live > 0
                && lcp_live < tokens.len()
                && (lcp_live == live_len || live_len <= swa_win)
            {
                lcp_live
            } else {
                0
            };

            let best_snap = self.slots[slot]
                .swa_snaps
                .iter()
                .enumerate()
                .filter_map(|(idx, snap)| {
                    let n = snap.tokens.len();
                    if n > 0
                        && n < tokens.len()
                        && live_len >= n
                        && self.slots[slot].live_tokens[..n] == snap.tokens[..]
                        && cache_key[..n] == snap.tokens[..]
                    {
                        Some((idx, n))
                    } else {
                        None
                    }
                })
                .max_by_key(|&(_, n)| n);
            let snap_usable = best_snap.map_or(0, |(_, n)| n);

            if live_usable >= snap_usable && live_usable > 0 {
                self.slots[slot].pos = live_usable;
                self.slots[slot].live_tokens.truncate(live_usable);
                if slot == 0
                    && let Some(df) = self.dflash.as_mut()
                {
                    df.ctx_len = live_usable;
                }
                live_usable
            } else if let Some((snap_idx, _)) = best_snap {
                self.restore_swa_snapshot_for_slot(slot, snap_idx)
            } else {
                self.reset_slot(slot);
                0
            }
        } else {
            0
        };

        let mut snap_cuts: Vec<usize> = save_points
            .iter()
            .copied()
            .filter(|&p| p > cached_tokens && p < tokens.len() - 1)
            .collect();
        snap_cuts.sort_unstable();
        snap_cuts.dedup();
        if snap_cuts.len() > 2 {
            let keep_from = snap_cuts.len() - 2;
            snap_cuts.drain(..keep_from);
        }
        if tokens.len() - 1 > cached_tokens {
            snap_cuts.push(tokens.len() - 1);
        }

        let mut cursor = cached_tokens;
        for cut in snap_cuts {
            if cut > cursor {
                self.prefill_chunks_for_slot(
                    slot,
                    &tokens[cursor..cut],
                    &cache_key[cursor..cut],
                    false,
                )?;
                self.capture_swa_snapshot_for_slot(slot);
                cursor = cut;
            }
        }
        if cursor == tokens.len() - 1
            && self.slots[slot].pos > 0
            && !self.slots[slot]
                .swa_snaps
                .iter()
                .any(|s| s.tokens == self.slots[slot].live_tokens)
        {
            self.capture_swa_snapshot_for_slot(slot);
        }
        let last_logits =
            self.prefill_chunks_for_slot(slot, &tokens[cursor..], &cache_key[cursor..], true)?;
        Ok((last_logits, cached_tokens))
    }

    fn prefill_chunks_for_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        cache_keys: &[u32],
        return_last_logits: bool,
    ) -> Result<Vec<f32>> {
        let mut last_logits = Vec::new();
        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + self.max_chunk).min(tokens.len());
            let chunk = &tokens[offset..end];
            let key_chunk = &cache_keys[offset..end];
            let is_last = return_last_logits && end == tokens.len();
            let pos0 = self.slots[slot].pos;
            self.forward_target_chunk(
                chunk,
                ForwardKvMode::SingleSlot { slot, pos0 },
                is_last,
                false,
                false,
            )?;
            if slot == 0 && self.dflash.is_some() {
                self.commit_dflash_context(pos0, chunk.len())?;
            }
            self.slots[slot].pos += chunk.len();
            self.slots[slot].live_tokens.extend_from_slice(key_chunk);
            if is_last {
                let v = self.cfg.vocab_size;
                last_logits = self.logits.as_f32()[..v].to_vec();
            }
            offset = end;
        }
        Ok(last_logits)
    }

    /// Prefills `tokens` in chunks on slot 0, committing DFlash-2 context KV if attached, and
    /// returns the last token's FP32 logits (`[vocab_size]`).
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        self.ensure_slot_growth(0, tokens.len())?;
        self.slots[0].active = true;
        self.prefill_chunks_for_slot(0, tokens, tokens, true)
    }

    /// Prefills `tokens` on slot 0 and returns logits for EVERY position (`[tokens.len() * vocab_size]`),
    /// for `--eval-ppl` and exact reference comparison.
    pub fn prefill_all_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        self.ensure_slot_growth(0, tokens.len())?;
        self.slots[0].active = true;
        let v = self.cfg.vocab_size;
        let mut all = Vec::with_capacity(tokens.len() * v);
        let chunk_lim = MG_MAX_LOGIT_ROWS.min(self.max_chunk);
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = &tokens[offset..(offset + chunk_lim).min(tokens.len())];
            let pos0 = self.slots[0].pos;
            self.forward_target_chunk(
                chunk,
                ForwardKvMode::SingleSlot { slot: 0, pos0 },
                true,
                true,
                false,
            )?;
            self.slots[0].pos += chunk.len();
            self.slots[0].live_tokens.extend_from_slice(chunk);
            all.extend_from_slice(&self.logits.as_f32()[..chunk.len() * v]);
            offset += chunk.len();
        }
        Ok(all)
    }

    /// Runs a single target decode step at slot 0's `pos` and returns the FP32 logits slice.
    pub fn step(&mut self, token: u32) -> Result<&[f32]> {
        self.ensure_slot_growth(0, 1)?;
        let pos0 = self.slots[0].pos;
        self.forward_target_chunk(
            &[token],
            ForwardKvMode::SingleSlot { slot: 0, pos0 },
            true,
            true,
            false,
        )?;
        if self.dflash.is_some() {
            self.commit_dflash_context(pos0, 1)?;
        }
        self.slots[0].pos += 1;
        self.slots[0].live_tokens.push(token);
        Ok(&self.logits.as_f32()[..self.cfg.vocab_size])
    }

    /// Runs a single target decode step on slot 0 with GPU-side greedy argmax.
    pub fn step_greedy(&mut self, token: u32) -> Result<u32> {
        self.ensure_slot_growth(0, 1)?;
        let pos0 = self.slots[0].pos;
        self.forward_target_chunk(
            &[token],
            ForwardKvMode::SingleSlot { slot: 0, pos0 },
            true,
            true,
            true,
        )?;
        if self.dflash.is_some() {
            self.commit_dflash_context(pos0, 1)?;
        }
        self.slots[0].pos += 1;
        self.slots[0].live_tokens.push(token);
        Ok(self.argmax_ids.as_u32()[0])
    }

    /// Runs one batched plain decode step across `slots` (`1..=max_batch`), reading all 52 dense
    /// layers + `lm_head` once for the entire batch, and returns one next token ID per slot.
    pub fn step_batch_tokens(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        samplings: &[SamplingParams],
    ) -> Result<Vec<u32>> {
        ensure!(
            !slots.is_empty() && slots.len() == tokens.len() && slots.len() == samplings.len(),
            "step_batch_tokens requires equal non-empty slots/tokens/samplings lengths"
        );
        ensure!(
            slots.len() <= MAX_MG_METAL_BATCH,
            "batch size {} exceeds MAX_MG_METAL_BATCH ({MAX_MG_METAL_BATCH})",
            slots.len()
        );
        for &s in slots {
            ensure!(
                s < self.max_batch,
                "slot {s} out of bounds (max_batch={})",
                self.max_batch
            );
            self.ensure_slot_growth(s, 1)?;
        }

        let all_greedy = samplings.iter().all(|s| s.temperature <= 0.0);
        self.forward_target_chunk(
            tokens,
            ForwardKvMode::BatchedSlots { slots },
            true,
            true,
            all_greedy,
        )?;

        for (&s, &tok) in slots.iter().zip(tokens.iter()) {
            self.slots[s].pos += 1;
            self.slots[s].live_tokens.push(tok);
        }

        let b = slots.len();
        if all_greedy {
            Ok(self.argmax_ids.as_u32()[..b].to_vec())
        } else {
            let v = self.cfg.vocab_size;
            let all_logits = self.logits.as_f32()[..b * v].to_vec();
            let mut out = Vec::with_capacity(b);
            for (bi, (&s, samp)) in slots.iter().zip(samplings.iter()).enumerate() {
                let row = &all_logits[bi * v..(bi + 1) * v];
                out.push(sample_logits(
                    row,
                    samp.temperature,
                    samp.top_p,
                    samp.min_p,
                    &mut self.slots[s].rng_state,
                ));
            }
            Ok(out)
        }
    }

    /// Runs one DFlash-2 speculative round anchored at `anchor_tok` (position `self.slots[0].pos`):
    /// 1. Drafts 15 tokens via DFlash-2 + target `lm_head` + `CandidateSelector`.
    /// 2. Verifies all 16 tokens (`[anchor_tok, d1..d15]`) in one target forward pass.
    /// 3. Accepts lossless prefix + 1 bonus token, commits accepted target taps to DFlash-2 KV.
    #[expect(
        clippy::too_many_lines,
        reason = "complete DFlash-2 draft, selector lattice walk, target verify, and KV commit round"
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

        if self.ensure_slot_growth(0, blk_size).is_err() {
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
        let pos0 = self.slots[0].pos;
        let greedy = sampling.temperature <= 0.0;
        self.forward_target_chunk(
            &verify_toks,
            ForwardKvMode::SingleSlot { slot: 0, pos0 },
            true,
            true,
            greedy,
        )?;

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
        self.slots[0].pos += n_commit;
        self.slots[0]
            .live_tokens
            .extend_from_slice(&verify_toks[..n_commit]);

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
        kv_mode: ForwardKvMode<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        let n_toks = tokens.len();
        let h = self.cfg.hidden_size;
        let q_w = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let vocab = self.cfg.vocab_size;

        write_u32s(&mut self.tok_buf, tokens);
        let capture_taps = matches!(kv_mode, ForwardKvMode::SingleSlot { slot: 0, .. });
        if capture_taps {
            self.zero_tap_bufs(n_toks);
        }
        if let ForwardKvMode::BatchedSlots { slots } = kv_mode {
            let pos_ids: Vec<u32> = slots.iter().map(|&s| self.slots[s].pos as u32).collect();
            let slot_offs: Vec<u32> = slots
                .iter()
                .map(|&s| self.slots[s].global_base as u32)
                .collect();
            write_u32s(&mut self.batch_pos_ids, &pos_ids);
            write_u32s(&mut self.batch_slot_offsets, &slot_offs);
        }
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

        let tap_ids: Vec<usize> = if capture_taps {
            self.dflash
                .as_ref()
                .map(|d| d.cfg.target_layer_ids.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        for l in 0..self.cfg.num_hidden_layers {
            // Capture target hidden tap ENTERING layer `l` (slot 0 solo path only)
            if let Some(tap_idx) = tap_ids.iter().position(|&id| id == l)
                && let Some(df) = self.dflash.as_ref()
            {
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

            // Q, K, V, Gate projections (fused 4-way launch for M=1 and M>1)
            if n_toks == 1 {
                let q_w_u = lw.q_proj.out_dim as u32;
                let kv_w_u = lw.k_proj.out_dim as u32;
                let total_blks = q_w_u.div_ceil(8) * 2 + kv_w_u.div_ceil(8) * 2;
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
                        n_q: q_w_u,
                        n_kv: kv_w_u,
                        k: h as u32,
                    },
                );
            } else {
                let q_w_u = lw.q_proj.out_dim as u32;
                let kv_w_u = lw.k_proj.out_dim as u32;
                let (pipe, grid, tg) = if self.pipes.is_metal4 && n_toks >= 64 {
                    (
                        &self.pipes.gemm_nvfp4_prefill_qkvg,
                        [
                            q_w_u.div_ceil(64) * 2 + kv_w_u.div_ceil(64) * 2,
                            (n_toks as u32).div_ceil(128),
                            1,
                        ],
                        [128, 1, 1],
                    )
                } else if self.pipes.is_metal4 {
                    (
                        &self.pipes.gemm_nvfp4_qkvg,
                        [
                            q_w_u.div_ceil(16) * 2 + kv_w_u.div_ceil(16) * 2,
                            (n_toks as u32).div_ceil(16),
                            1,
                        ],
                        [256, 1, 1],
                    )
                } else {
                    (
                        &self.pipes.gemm_nvfp4_qkvg,
                        [
                            (q_w_u * 2 + kv_w_u * 2).div_ceil(32),
                            (n_toks as u32).div_ceil(16),
                            1,
                        ],
                        [128, 1, 1],
                    )
                };
                metal_dispatch(
                    &mut cmd,
                    pipe,
                    grid,
                    tg,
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
                        n_q: q_w_u,
                        n_kv: kv_w_u,
                        k: h as u32,
                    },
                );
            }

            // QK-Norm (+ RoPE on SWA) + KV append + GQA Attention + fused sigmoid(gate)
            match kv_mode {
                ForwardKvMode::SingleSlot { slot, pos0 } => {
                    self.encode_layer_kv_attn_single(
                        &mut cmd, l, is_swa, slot, pos0, n_toks, 0, q_w, kv_w,
                    );
                }
                ForwardKvMode::BatchedSlots { slots } => {
                    self.encode_layer_kv_attn_batched(&mut cmd, l, is_swa, slots, q_w, kv_w);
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
            let (grid_x, grid_y, tg_x) = if rows == 1 {
                ((vocab as u32).div_ceil(8), 1, 128)
            } else if self.pipes.is_metal4 {
                ((vocab as u32).div_ceil(16), (rows as u32).div_ceil(16), 256)
            } else {
                ((vocab as u32).div_ceil(64), (rows as u32).div_ceil(16), 128)
            };
            metal_dispatch(
                &mut cmd,
                &self.pipes.lm_head_nvfp4,
                [grid_x, grid_y, 1],
                [tg_x, 1, 1],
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

        // Zero tap buffers right before submit? Done at entry before `begin_cmd()`.
        cmd.commit_and_wait()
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
        is_swa: bool,
        slot: usize,
        pos0: usize,
        n_toks: usize,
        row_idx: usize,
        q_w: usize,
        kv_w: usize,
    ) {
        let q_off = (row_idx * q_w * 2) as u64;
        let kv_off = (row_idx * kv_w * 2) as u64;
        match &self.kv_caches[layer] {
            LayerKvCache::SwaBf16 { k: kv_k, v: kv_v } => {
                let swa_off = (slot * self.swa_slot_bytes) as u64;
                metal_dispatch(
                    cmd,
                    &self.pipes.qk_norm_rope_kv_bf16,
                    [
                        (self.cfg.num_attention_heads + self.cfg.num_key_value_heads) as u32,
                        n_toks as u32,
                        1,
                    ],
                    [64, 1, 1],
                    &[
                        (&self.q_buf, q_off),
                        (&self.k_buf, kv_off),
                        (&self.v_buf, kv_off),
                        (kv_k, swa_off),
                        (kv_v, swa_off),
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
                        kv_cap: self.swa_ring_cap as u32,
                        is_ring: 1,
                    },
                );
                metal_dispatch(
                    cmd,
                    &self.pipes.gqa_attn_bf16,
                    [self.cfg.num_attention_heads as u32, n_toks as u32, 1],
                    [32, 1, 1],
                    &[
                        (&self.q_buf, q_off),
                        (kv_k, swa_off),
                        (kv_v, swa_off),
                        (&self.gate_buf, q_off),
                        (&self.attn_out, q_off),
                    ],
                    &GqaAttnBf16Params {
                        pos0: pos0 as u32,
                        n_toks: n_toks as u32,
                        n_q: self.cfg.num_attention_heads as u32,
                        n_kv: self.cfg.num_key_value_heads as u32,
                        head_dim: self.cfg.head_dim as u32,
                        scale: self.cfg.attn_scale(),
                        window: self.cfg.sliding_window as u32,
                        kv_cap: self.swa_ring_cap as u32,
                        is_ring: 1,
                        use_gate: 1,
                    },
                );
            }
            LayerKvCache::GlobalBf16 { k: kv_k, v: kv_v } => {
                let g_base = self.slots[slot].global_base;
                let g_off = (g_base * kv_w * 2) as u64;
                let slot_cap = self.capacity.saturating_sub(g_base);
                metal_dispatch(
                    cmd,
                    &self.pipes.qk_norm_rope_kv_bf16,
                    [
                        (self.cfg.num_attention_heads + self.cfg.num_key_value_heads) as u32,
                        n_toks as u32,
                        1,
                    ],
                    [64, 1, 1],
                    &[
                        (&self.q_buf, q_off),
                        (&self.k_buf, kv_off),
                        (&self.v_buf, kv_off),
                        (kv_k, g_off),
                        (kv_v, g_off),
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
                        kv_cap: slot_cap as u32,
                        is_ring: 0,
                    },
                );
                metal_dispatch(
                    cmd,
                    &self.pipes.gqa_attn_bf16,
                    [self.cfg.num_attention_heads as u32, n_toks as u32, 1],
                    [32, 1, 1],
                    &[
                        (&self.q_buf, q_off),
                        (kv_k, g_off),
                        (kv_v, g_off),
                        (&self.gate_buf, q_off),
                        (&self.attn_out, q_off),
                    ],
                    &GqaAttnBf16Params {
                        pos0: pos0 as u32,
                        n_toks: n_toks as u32,
                        n_q: self.cfg.num_attention_heads as u32,
                        n_kv: self.cfg.num_key_value_heads as u32,
                        head_dim: self.cfg.head_dim as u32,
                        scale: self.cfg.attn_scale(),
                        window: 0,
                        kv_cap: slot_cap as u32,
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
                let g_base = self.slots[slot].global_base;
                let data_off = (g_base * self.cfg.num_key_value_heads * 64) as u64;
                let sc_off = (g_base * self.cfg.num_key_value_heads * 8) as u64;
                metal_dispatch(
                    cmd,
                    &self.pipes.qk_norm_kv_nvfp4,
                    [
                        (self.cfg.num_attention_heads + self.cfg.num_key_value_heads) as u32,
                        n_toks as u32,
                        1,
                    ],
                    [128, 1, 1],
                    &[
                        (&self.q_buf, q_off),
                        (&self.k_buf, kv_off),
                        (&self.v_buf, kv_off),
                        (k_u8, data_off),
                        (k_sc, sc_off),
                        (v_u8, data_off),
                        (v_sc, sc_off),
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
                    cmd,
                    &self.pipes.gqa_attn_nvfp4_splitk,
                    [self.cfg.num_attention_heads as u32, n_toks as u32, n_splits],
                    [32, 1, 1],
                    &[
                        (&self.q_buf, q_off),
                        (k_u8, data_off),
                        (k_sc, sc_off),
                        (v_u8, data_off),
                        (v_sc, sc_off),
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
                    cmd,
                    &self.pipes.gqa_attn_splitk_reduce,
                    [self.cfg.num_attention_heads as u32, n_toks as u32, 1],
                    [128, 1, 1],
                    &[
                        (&self.part_o, 0),
                        (&self.part_ml, 0),
                        (&self.gate_buf, q_off),
                        (&self.attn_out, q_off),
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
    }

    #[expect(
        clippy::too_many_lines,
        reason = "encodes batched multi-slot SWA/Global BF16/NVFP4 KV append and GQA attention"
    )]
    fn encode_layer_kv_attn_batched(
        &self,
        cmd: &mut MetalCmdEncoder,
        layer: usize,
        is_swa: bool,
        slots: &[usize],
        q_w: usize,
        kv_w: usize,
    ) {
        let batch = slots.len();
        let contiguous_prefix = slots.iter().enumerate().all(|(i, &s)| i == s);
        match &self.kv_caches[layer] {
            LayerKvCache::SwaBf16 { k: kv_k, v: kv_v } if contiguous_prefix => {
                let slot_kv_stride = (self.swa_ring_cap * kv_w) as u32;
                metal_dispatch(
                    cmd,
                    &self.pipes.qk_norm_rope_kv_bf16_batched,
                    [
                        (self.cfg.num_attention_heads + self.cfg.num_key_value_heads) as u32,
                        batch as u32,
                        1,
                    ],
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
                        n_q: self.cfg.num_attention_heads as u32,
                        n_kv: self.cfg.num_key_value_heads as u32,
                        head_dim: self.cfg.head_dim as u32,
                        eps: self.cfg.rms_norm_eps,
                        rope_theta: self.cfg.rope_theta,
                        use_rope: u32::from(is_swa),
                        kv_cap: self.swa_ring_cap as u32,
                        is_ring: 1,
                        slot_kv_stride,
                    },
                );
                metal_dispatch(
                    cmd,
                    &self.pipes.gqa_attn_bf16_batched,
                    [self.cfg.num_attention_heads as u32, batch as u32, 1],
                    [32, 1, 1],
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
                        n_q: self.cfg.num_attention_heads as u32,
                        n_kv: self.cfg.num_key_value_heads as u32,
                        head_dim: self.cfg.head_dim as u32,
                        scale: self.cfg.attn_scale(),
                        window: self.cfg.sliding_window as u32,
                        kv_cap: self.swa_ring_cap as u32,
                        is_ring: 1,
                        use_gate: 1,
                        slot_kv_stride,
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
                    cmd,
                    &self.pipes.qk_norm_kv_nvfp4_batched,
                    [
                        (self.cfg.num_attention_heads + self.cfg.num_key_value_heads) as u32,
                        batch as u32,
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
                        (&self.batch_pos_ids, 0),
                        (&self.batch_slot_offsets, 0),
                    ],
                    &QkNormKvNvfp4BatchedParams {
                        batch: batch as u32,
                        n_q: self.cfg.num_attention_heads as u32,
                        n_kv: self.cfg.num_key_value_heads as u32,
                        head_dim: self.cfg.head_dim as u32,
                        eps: self.cfg.rms_norm_eps,
                    },
                );
                let max_seq_end = slots
                    .iter()
                    .map(|&s| self.slots[s].pos + 1)
                    .max()
                    .unwrap_or(1);
                let n_splits = choose_attn_splits(max_seq_end, batch);
                metal_dispatch(
                    cmd,
                    &self.pipes.gqa_attn_nvfp4_splitk_batched,
                    [self.cfg.num_attention_heads as u32, batch as u32, n_splits],
                    [32, 1, 1],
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
                        n_q: self.cfg.num_attention_heads as u32,
                        n_kv: self.cfg.num_key_value_heads as u32,
                        head_dim: self.cfg.head_dim as u32,
                        scale: self.cfg.attn_scale(),
                        n_splits,
                    },
                );
                metal_dispatch(
                    cmd,
                    &self.pipes.gqa_attn_splitk_reduce,
                    [self.cfg.num_attention_heads as u32, batch as u32, 1],
                    [128, 1, 1],
                    &[
                        (&self.part_o, 0),
                        (&self.part_ml, 0),
                        (&self.gate_buf, 0),
                        (&self.attn_out, 0),
                    ],
                    &GqaAttnSplitkReduceParams {
                        n_toks: batch as u32,
                        n_q: self.cfg.num_attention_heads as u32,
                        head_dim: self.cfg.head_dim as u32,
                        n_splits,
                        use_gate: 1,
                    },
                );
            }
            LayerKvCache::SwaBf16 { .. } | LayerKvCache::GlobalBf16 { .. } => {
                for (bi, &slot) in slots.iter().enumerate() {
                    let pos0 = self.slots[slot].pos;
                    self.encode_layer_kv_attn_single(
                        cmd, layer, is_swa, slot, pos0, 1, bi, q_w, kv_w,
                    );
                }
            }
        }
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
                let (grid_x, tg_x) = if self.pipes.is_metal4 {
                    (n_q.div_ceil(16) + n_kv.div_ceil(16) * 2, 256)
                } else {
                    ((n_q + n_kv * 2).div_ceil(32), 128)
                };
                metal_dispatch(
                    &mut cmd,
                    &self.pipes.gemm_nvfp4_qkvg,
                    [grid_x, (b as u32).div_ceil(16), 1],
                    [tg_x, 1, 1],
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
        let (lm_gx, lm_tg) = if self.pipes.is_metal4 {
            ((vocab as u32).div_ceil(16), 256)
        } else {
            ((vocab as u32).div_ceil(64), 128)
        };
        metal_dispatch(
            &mut cmd,
            &self.pipes.lm_head_nvfp4,
            [lm_gx, (n_slots as u32).div_ceil(16), 1],
            [lm_tg, 1, 1],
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

impl BatchModel for MuseGlimmerMetalModel {
    type Sampling = SamplingParams;

    fn name(&self) -> &'static str {
        "muse_glimmer_metal"
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn has_spec(&self) -> bool {
        self.dflash.is_some()
    }

    fn make_sampling(&self, sampling: SamplingParams) -> Result<Self::Sampling> {
        Ok(sampling)
    }

    fn prefill_slot(
        &mut self,
        slot: usize,
        prompt: &[u32],
        sampling: Self::Sampling,
    ) -> Result<u32> {
        Ok(self
            .prefill_slot_cached(slot, prompt, prompt, &[], &[], sampling)?
            .first_token)
    }

    fn prefill_slot_cached(
        &mut self,
        slot: usize,
        prompt: &[u32],
        key: &[u32],
        media: &[BatchMedia<'_>],
        save_points: &[usize],
        sampling: Self::Sampling,
    ) -> Result<BatchPrefillResult> {
        ensure!(
            media.is_empty(),
            "multimodal inputs are not yet supported by the muse_glimmer_metal backend"
        );
        ensure!(
            slot < self.max_batch,
            "slot {slot} out of bounds (max_batch={})",
            self.max_batch
        );
        self.slots[slot].rng_state = sampling.seed;
        let (logits, cached_tokens) =
            self.prefill_slot_cached_internal(slot, prompt, key, save_points)?;
        let first_token = sample_logits(
            &logits,
            sampling.temperature,
            sampling.top_p,
            sampling.min_p,
            &mut self.slots[slot].rng_state,
        );
        Ok(BatchPrefillResult {
            first_token,
            cached_tokens,
            vision_seconds: 0.0,
            vision_cached: 0,
        })
    }

    fn slot_position(&self, slot: usize) -> usize {
        self.slots.get(slot).map_or(0, |s| s.pos)
    }

    fn spec_step_slot0(
        &mut self,
        token: u32,
        max_remaining: usize,
        sampling: Self::Sampling,
    ) -> Result<SpecStepOutput> {
        if max_remaining <= 1 || self.dflash.is_none() {
            let toks = self.step_batch_tokens(&[0], &[token], &[sampling])?;
            return Ok(SpecStepOutput {
                tokens: toks,
                drafted: 0,
            });
        }
        let mut rng = self.slots[0].rng_state;
        let round = self.step_dflash2(token, &sampling, &mut rng)?;
        self.slots[0].rng_state = rng;
        Ok(SpecStepOutput {
            tokens: round.emitted,
            drafted: round.proposed_drafts,
        })
    }

    fn step_batch(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        samplings: &[Self::Sampling],
    ) -> Result<Vec<u32>> {
        self.step_batch_tokens(slots, tokens, samplings)
    }

    fn can_admit(&self, slot: usize, prompt_tokens: usize) -> bool {
        self.can_admit_slot(slot, prompt_tokens)
    }

    fn release_slot(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.active = false;
        }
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
    } else if pipes.is_metal4 && m >= 64 {
        metal_dispatch(
            cmd,
            &pipes.gemm_nvfp4_prefill,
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
            &pipes.gemm_nvfp4,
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
    } else if pipes.is_metal4 && m >= 64 {
        metal_dispatch(
            cmd,
            &pipes.gemm_nvfp4_prefill_gate_up_swiglu,
            [
                (w_gate.out_dim as u32).div_ceil(64),
                (m as u32).div_ceil(128),
                1,
            ],
            [256, 1, 1],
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
        let (bn, tg_x) = if pipes.is_metal4 {
            (16, 256)
        } else {
            (32, 128)
        };
        metal_dispatch(
            cmd,
            &pipes.gemm_nvfp4_gate_up_swiglu,
            [
                (w_gate.out_dim as u32).div_ceil(bn),
                (m as u32).div_ceil(16),
                1,
            ],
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
    pipes: &MgPipelines,
    x: &MetalBuffer,
    w: &MetalBuffer,
    y: &MetalBuffer,
    m: usize,
    n: usize,
    k: usize,
) {
    if m > 1 && m <= 16 && n <= 2048 && k >= 1024 {
        metal_dispatch(
            cmd,
            &pipes.gemm_bf16_small_n,
            [(n as u32).div_ceil(4), (m as u32).div_ceil(2), 1],
            [256, 1, 1],
            &[(x, 0), (w, 0), (y, 0)],
            &GemmBf16Params {
                m: m as u32,
                n: n as u32,
                k: k as u32,
            },
        );
        return;
    }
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
struct QkNormRopeKvBf16BatchedParams {
    batch: u32,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    eps: f32,
    rope_theta: f32,
    use_rope: u32,
    kv_cap: u32,
    is_ring: u32,
    slot_kv_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QkNormKvNvfp4BatchedParams {
    batch: u32,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GqaAttnBf16BatchedParams {
    batch: u32,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    scale: f32,
    window: u32,
    kv_cap: u32,
    is_ring: u32,
    use_gate: u32,
    slot_kv_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GqaAttnNvfp4SplitkBatchedParams {
    batch: u32,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    scale: f32,
    n_splits: u32,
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

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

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
        let mut model = MuseGlimmerMetalModel::new_batched(
            &model_dir,
            None,
            MuseGlimmerKvMode::Nvfp4,
            4096,
            2,
        )?;
        let greedy = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            seed: 42,
        };

        // Turn 1: 40 tokens with savepoint at 24.
        let p1: Vec<u32> = (100..140).collect();
        let r1 = model.prefill_slot_cached(0, &p1, &p1, &[], &[24], greedy)?;
        assert_eq!(r1.cached_tokens, 0);

        // Turn 2: strictly extends p1 -> full prefix hit on p1!
        let mut p2 = p1.clone();
        p2.extend(200..216);
        let r2 = model.prefill_slot_cached(0, &p2, &p2, &[], &[24, 40], greedy)?;
        assert_eq!(r2.cached_tokens, p1.len());

        // Turn 3: forks from savepoint 24 -> snapshot restore hit at 24!
        let mut p3 = p1[..24].to_vec();
        p3.extend(300..312);
        let r3 = model.prefill_slot_cached(0, &p3, &p3, &[], &[], greedy)?;
        assert_eq!(r3.cached_tokens, 24);

        // Cold reference for p3 must match first_token bit-exactly!
        model.reset();
        let cold_logits = model.prefill(&p3)?;
        let mut rng = 42u64;
        let cold_tok = sample_logits(&cold_logits, 0.0, 1.0, 0.0, &mut rng);
        assert_eq!(r3.first_token, cold_tok);

        eprintln!(
            "[prefix-cache-metal] PASS: turn1_cached={} turn2_cached={} turn3_savepoint_cached={} tok_match={}=={}",
            r1.cached_tokens, r2.cached_tokens, r3.cached_tokens, r3.first_token, cold_tok
        );
        Ok(())
    }
}
