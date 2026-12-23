//! Meta Muse Glimmer 1.5 (`muse_glimmer` / `muse_glimmer_text`) configuration,
//! DFlash-2 speculative drafter config, and chat-template helpers.

use std::{fmt::Write as _, fs, path::Path};

use anyhow::{Context as _, ensure};
use serde::Deserialize;
use serde_json::Value;

use crate::muse_glimmer_vision::MuseGlimmerVisionConfig;

/// Default prefill chunk size for Muse Glimmer 1.5 CUDA inference.
pub const MG_DEFAULT_PREFILL_CHUNK: usize = 512;

/// Maximum rows held simultaneously in the `[rows, vocab]` FP32 logits scratch buffer.
pub const MG_MAX_LOGIT_ROWS: usize = 16;

/// Maximum `n_toks * n_splits` slots allocated in the Split-K attention partial buffers.
pub const MG_MAX_ATTN_PART_SLOTS: usize = crate::arch_spec::MAX_ATTN_PART_SLOTS;

/// Extra SWA ring slots beyond `sliding_window` (`2048 -> 2080`) so speculative verify blocks
/// (up to 16 draft tokens) never overwrite live historical SWA KV entries on rejection.
pub const MG_SWA_RING_EXTRA: usize = crate::arch_spec::SWA_RING_EXTRA;

/// Rows of target hidden taps each slot collects during batched decode before they are committed
/// to its DFlash-2 context. Must not exceed the smallest prefill chunk (64), whose scratch buffers
/// the commit reuses.
pub const MG_DFLASH_BACKLOG_ROWS: usize = 64;

/// Maximum ViT patch chunk size processed simultaneously through the wide MLP / projection scratch.
pub const MG_VIT_MLP_CHUNK_PATCHES: usize = 2048;

/// Conservative reserve for CUDA driver context, cuBLASLt workspace, and allocator fragmentation.
pub const MG_CUDA_RUNTIME_OVERHEAD_BYTES: usize = 512 * 1024 * 1024;

/// Backwards-compatible alias for [`crate::DecoderKvMode`].
pub type MuseGlimmerKvMode = crate::DecoderKvMode;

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

/// Parsed text-decoder configuration for Meta Muse Glimmer 1.5 (`30B` dense hybrid SWA + global NoPE).
#[derive(Debug, Clone, PartialEq)]
pub struct MuseGlimmerConfig {
    /// Decoder hidden dimension (`6656`).
    pub hidden_size: usize,
    /// SwiGLU intermediate dimension (`19968`).
    pub intermediate_size: usize,
    /// Number of decoder layers (`52`).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (`32`).
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (`2`, GQA 16:1).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// Vocabulary size (`202048`).
    pub vocab_size: usize,
    /// Maximum supported position (`1048576`).
    pub max_position_embeddings: usize,
    /// Local sliding-window size (`2048`).
    pub sliding_window: usize,
    /// Pre-norm / embed-norm / qk-norm / final-norm epsilon (`1e-5`).
    pub rms_norm_eps: f32,
    /// Post-attention / post-FFN centered RMSNorm epsilon (`1e-8`).
    pub post_norm_eps: f32,
    /// QK-norm multiplier applied to queries (`3.87`, folded into attention scale `qk_scale_factor / sqrt(head_dim)`).
    pub qk_scale_factor: f32,
    /// Output logit multiplier (`0.19611613513818404`).
    pub output_multiplier: f32,
    /// Final tanh logit softcapping (`20.0`).
    pub final_logit_softcapping: f32,
    /// RoPE base frequency on local sliding-window layers (`500000.0`).
    pub rope_theta: f32,
    /// Per-layer boolean: `true` for local sliding-window + RoPE layers (`layer % 4 != 3`),
    /// `false` for global full-attention NoPE layers (`layer % 4 == 3`).
    pub is_sliding: Vec<bool>,
    /// BOS token ID (`200000`, `<|begin_of_text|>`).
    pub bos_token_id: u32,
    /// Primary EOS token ID (`200001`, `<|end_of_text|>`).
    pub eos_token_id: u32,
    /// Stop token IDs (includes `<|end_of_text|>` and `<|eot|>`).
    pub stop_token_ids: Vec<u32>,
    /// Whether checkpoint uses `model.language_model.*` prefix (multimodal HF export) vs `model.*`.
    pub uses_language_model_prefix: bool,
}

impl MuseGlimmerConfig {
    /// Loads and validates a Muse Glimmer 1.5 checkpoint `config.json`.
    pub fn load(model_dir: impl AsRef<Path>) -> anyhow::Result<Self> {
        let path = model_dir.as_ref().join("config.json");
        let text =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json_str(&text).with_context(|| format!("parsing {}", path.display()))
    }

    /// Parses raw `config.json` text into a validated [`MuseGlimmerConfig`].
    pub fn from_json_str(text: &str) -> anyhow::Result<Self> {
        let root: Value = serde_json::from_str(text).context("parsing config.json")?;
        let has_nested = root.get("text_config").is_some();
        let tc = root.get("text_config").unwrap_or(&root);

        let hidden_size = get_usize(tc, "hidden_size", 6656);
        let intermediate_size = get_usize(tc, "intermediate_size", 19968);
        let num_hidden_layers = get_usize(tc, "num_hidden_layers", 52);
        let num_attention_heads = get_usize(tc, "num_attention_heads", 32);
        let num_key_value_heads = get_usize(tc, "num_key_value_heads", 2);
        let head_dim = get_usize(tc, "head_dim", 128);
        let vocab_size = get_usize(tc, "vocab_size", 202_048);
        let max_position_embeddings = get_usize(tc, "max_position_embeddings", 1_048_576);
        let sliding_window = get_usize(tc, "sliding_window", 2048);
        let rms_norm_eps = get_f32(tc, "rms_norm_eps", 1e-5);
        let post_norm_eps = get_f32(tc, "post_norm_eps", 1e-8);
        let qk_scale_factor = get_f32(tc, "qk_scale_factor", 3.87);
        let output_multiplier = get_f32(tc, "output_multiplier", 0.196_116_13);
        let final_logit_softcapping = get_f32(tc, "final_logit_softcapping", 20.0);
        let rope_theta = tc
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(Value::as_f64)
            .or_else(|| tc.get("rope_theta").and_then(Value::as_f64))
            .map_or(500_000.0, |v| v as f32);

        let is_sliding: Vec<bool> =
            if let Some(arr) = tc.get("layer_types").and_then(Value::as_array) {
                arr.iter()
                    .map(|v| v.as_str() == Some("sliding_attention"))
                    .collect()
            } else {
                (0..num_hidden_layers).map(|i| i % 4 != 3).collect()
            };
        ensure!(
            is_sliding.len() == num_hidden_layers,
            "layer_types len {} != num_hidden_layers {num_hidden_layers}",
            is_sliding.len()
        );

        let bos_token_id = get_u32(tc, "bos_token_id", 200_000);
        let eos_token_id = get_u32(tc, "eos_token_id", 200_001);
        let mut stop_token_ids = vec![eos_token_id];
        // <|eot|> is token 200008 in Muse Glimmer 1.5 tokenizer.
        if !stop_token_ids.contains(&200_008) {
            stop_token_ids.push(200_008);
        }

        let cfg = Self {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            max_position_embeddings,
            sliding_window,
            rms_norm_eps,
            post_norm_eps,
            qk_scale_factor,
            output_multiplier,
            final_logit_softcapping,
            rope_theta,
            is_sliding,
            bos_token_id,
            eos_token_id,
            stop_token_ids,
            uses_language_model_prefix: has_nested,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates invariants required by the Laminar Muse Glimmer 1.5 kernel suite.
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(self.hidden_size > 0 && self.hidden_size.is_multiple_of(16));
        ensure!(self.intermediate_size > 0 && self.intermediate_size.is_multiple_of(16));
        ensure!(self.head_dim == 128, "head_dim must be 128");
        ensure!(
            self.num_attention_heads > 0
                && self.num_key_value_heads > 0
                && self
                    .num_attention_heads
                    .is_multiple_of(self.num_key_value_heads)
        );
        Ok(())
    }

    /// Number of local sliding-window layers (`39`).
    #[must_use]
    pub fn num_sliding_layers(&self) -> usize {
        self.is_sliding.iter().filter(|&&s| s).count()
    }

    /// Number of global full-attention NoPE layers (`13`).
    #[must_use]
    pub fn num_global_layers(&self) -> usize {
        self.is_sliding.iter().filter(|&&s| !s).count()
    }

    /// Effective attention dot-product scale (`qk_scale_factor / sqrt(head_dim)`).
    #[must_use]
    pub fn attn_scale(&self) -> f32 {
        self.qk_scale_factor / (self.head_dim as f32).sqrt()
    }

    /// Tensor prefix for decoder weights (`"model.language_model."` or `"model."`).
    #[must_use]
    pub const fn weight_prefix(&self) -> &'static str {
        if self.uses_language_model_prefix {
            "model.language_model."
        } else {
            "model."
        }
    }

    /// Human-readable one-line summary for `siphon inspect` and `siphon bench`.
    #[must_use]
    pub fn summary_line(&self) -> String {
        format!(
            "arch muse_glimmer | hidden {} | layers {} ({} SWA-{} + {} global NoPE) | heads {}Q/{}KVx{} | ffn {} | vocab {}",
            self.hidden_size,
            self.num_hidden_layers,
            self.num_sliding_layers(),
            self.sliding_window,
            self.num_global_layers(),
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.intermediate_size,
            self.vocab_size,
        )
    }
}

/// Configuration for Muse Glimmer 1.5's DFlash-2 speculative drafter
/// (`Muse-Glimmer-1.5-30B-NVFP4-assistant` or BF16 `Muse-Glimmer-1.5-30B-assistant`).
#[derive(Debug, Clone, PartialEq)]
pub struct MuseGlimmerDflashConfig {
    /// Number of Qwen3 draft layers (`5`).
    pub num_hidden_layers: usize,
    /// Hidden width (`6656`).
    pub hidden_size: usize,
    /// FFN intermediate width (`19968`).
    pub intermediate_size: usize,
    /// Query heads (`32`).
    pub num_attention_heads: usize,
    /// KV heads (`8`).
    pub num_key_value_heads: usize,
    /// Per-head dim (`128`).
    pub head_dim: usize,
    /// Sliding window (`2048`).
    pub sliding_window: usize,
    /// RoPE theta (`500000.0`).
    pub rope_theta: f32,
    /// RMSNorm epsilon (`1e-5`).
    pub rms_norm_eps: f32,
    /// Vocabulary size (`202048`).
    pub vocab_size: usize,
    /// Draft block length (`16`: 1 anchor + 15 mask slots).
    pub block_size: usize,
    /// Mask token ID (`201818`).
    pub mask_token_id: u32,
    /// Target layer inputs tapped (`[1, 13, 25, 37, 49]`).
    pub target_layer_ids: Vec<usize>,
    /// Dynamic grouped conv tap count (`2`).
    pub conv_kernel_size: usize,
    /// Dynamic grouped conv channel group size (`16`).
    pub conv_group_size: usize,
    /// Candidate selector bilinear rank (`256`).
    pub selector_rank: usize,
    /// Candidate selector top-k (`16`).
    pub selector_top_k: usize,
    /// Optional logit output multiplier (defaults to `1.0` for Muse Glimmer DFlash-2).
    pub output_multiplier: f32,
    /// Optional final logit softcap (`0.0` = disabled for Muse Glimmer DFlash-2).
    pub final_logit_softcapping: f32,
    /// `true` if backbone linears (`fc`, `q/k/v/o_proj`, `gate/up/down_proj`) are ModelOpt `W4A16_NVFP4`.
    pub is_nvfp4: bool,
}

#[derive(Deserialize)]
struct RawDflashSubConfig {
    block_size: usize,
    mask_token_id: u32,
    target_layer_ids: Vec<usize>,
    #[serde(default = "default_two")]
    conv_kernel_size: usize,
    #[serde(default = "default_sixteen")]
    conv_group_size: usize,
    #[serde(default = "default_256")]
    selector_rank: usize,
    #[serde(default = "default_sixteen")]
    selector_top_k: usize,
    #[serde(default = "default_one_f32")]
    output_multiplier: f32,
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
}

const fn default_two() -> usize {
    2
}
const fn default_sixteen() -> usize {
    16
}
const fn default_256() -> usize {
    256
}
const fn default_one_f32() -> f32 {
    1.0
}

impl MuseGlimmerDflashConfig {
    /// Loads and validates a Muse Glimmer 1.5 DFlash-2 drafter `config.json` against a target
    /// [`MuseGlimmerConfig`].
    pub fn load(dir: impl AsRef<Path>, target: &MuseGlimmerConfig) -> anyhow::Result<Self> {
        Self::load_for_target(
            dir,
            target.hidden_size,
            target.num_hidden_layers,
            target.vocab_size,
        )
    }

    /// Loads and validates a DFlash-2 drafter `config.json` against any target [`crate::DecoderArchSpec`].
    pub fn load_for_spec(
        dir: impl AsRef<Path>,
        spec: &crate::DecoderArchSpec,
    ) -> anyhow::Result<Self> {
        Self::load_for_target(dir, spec.hidden, spec.layers.len(), spec.vocab)
    }

    fn load_for_target(
        dir: impl AsRef<Path>,
        target_hidden: usize,
        target_layers: usize,
        target_vocab: usize,
    ) -> anyhow::Result<Self> {
        let path = dir.as_ref().join("config.json");
        let text =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let root: Value = serde_json::from_str(&text).context("parsing dflash config.json")?;
        let arch = root.pointer("/architectures/0").and_then(Value::as_str);
        ensure!(
            arch == Some("DFlash2DraftModel"),
            "expected DFlash2DraftModel drafter, got {arch:?}"
        );
        let dc_val = root
            .get("dflash_config")
            .context("dflash config.json missing dflash_config")?;
        let dc: RawDflashSubConfig =
            serde_json::from_value(dc_val.clone()).context("parsing dflash_config")?;
        let is_nvfp4 = root
            .pointer("/quantization_config/quant_algo")
            .and_then(Value::as_str)
            .is_some_and(|a| a.contains("NVFP4"));

        let cfg = Self {
            num_hidden_layers: get_usize(&root, "num_hidden_layers", 5),
            hidden_size: get_usize(&root, "hidden_size", 6656),
            intermediate_size: get_usize(&root, "intermediate_size", 19968),
            num_attention_heads: get_usize(&root, "num_attention_heads", 32),
            num_key_value_heads: get_usize(&root, "num_key_value_heads", 8),
            head_dim: get_usize(&root, "head_dim", 128),
            sliding_window: get_usize(&root, "sliding_window", 2048),
            rope_theta: root
                .pointer("/rope_parameters/rope_theta")
                .and_then(Value::as_f64)
                .or_else(|| root.get("rope_theta").and_then(Value::as_f64))
                .map_or(500_000.0, |v| v as f32),
            rms_norm_eps: get_f32(&root, "rms_norm_eps", 1e-5),
            vocab_size: get_usize(&root, "vocab_size", target_vocab),
            block_size: dc.block_size,
            mask_token_id: dc.mask_token_id,
            target_layer_ids: dc.target_layer_ids,
            conv_kernel_size: dc.conv_kernel_size,
            conv_group_size: dc.conv_group_size,
            selector_rank: dc.selector_rank,
            selector_top_k: dc.selector_top_k,
            output_multiplier: dc.output_multiplier,
            final_logit_softcapping: dc.final_logit_softcapping.unwrap_or(0.0),
            is_nvfp4,
        };
        ensure!(
            cfg.hidden_size == target_hidden,
            "drafter hidden_size {} != target {target_hidden}",
            cfg.hidden_size,
        );
        ensure!(
            cfg.target_layer_ids.len() == 5,
            "expected 5 DFlash-2 target taps, got {}",
            cfg.target_layer_ids.len()
        );
        ensure!(
            cfg.target_layer_ids.iter().all(|&id| id < target_layers),
            "target_layer_ids {:?} out of range for {target_layers} layers",
            cfg.target_layer_ids,
        );
        ensure!(cfg.block_size >= 2 && cfg.block_size <= 16);
        ensure!(cfg.conv_kernel_size == 2 && cfg.conv_group_size == 16);
        ensure!(cfg.selector_rank == 256 && cfg.selector_top_k == 16);
        Ok(cfg)
    }

    /// Number of speculative draft tokens proposed per round (`block_size - 1 = 15`).
    #[must_use]
    pub const fn num_draft_tokens(&self) -> usize {
        self.block_size - 1
    }
}

const fn nvfp4_linear_bytes(out_dim: usize, in_dim: usize) -> usize {
    out_dim * (in_dim / 2) + out_dim * (in_dim / 16)
}

const fn mxfp8_linear_bytes(out_dim: usize, in_dim: usize) -> usize {
    out_dim * in_dim + out_dim * (in_dim / 32)
}

/// Exact closed-form GPU weight + BF16 dequantization scratch bytes for the Muse Glimmer 1.5
/// vision encoder (50 ViT layers + 2-layer adapter + projection + `w_bf16_scratch`).
#[must_use]
pub fn muse_glimmer_vision_weight_vram_bytes(cfg: &MuseGlimmerVisionConfig) -> usize {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let patch_vals = cfg.patch_values();

    let non_layer_bf16 = (h * patch_vals
        + cfg.max_position_embeddings * h
        + 4 * h
        + cfg.projector_hidden_size * cfg.out_hidden_size
        + cfg.projector_hidden_size * cfg.projector_hidden_size
        + cfg.text_hidden_size * cfg.projector_hidden_size)
        * 2;

    let per_layer_norms_biases = (4 * h + 4 * h + inter + h) * 2;
    let per_layer_attn_mxfp8 = 4 * mxfp8_linear_bytes(h, h);
    let per_layer_fc1_nvfp4 = nvfp4_linear_bytes(inter, h);
    let per_layer_fc2_mxfp8 = mxfp8_linear_bytes(h, inter);
    let layers_bytes = cfg.num_hidden_layers
        * (per_layer_norms_biases
            + per_layer_attn_mxfp8
            + per_layer_fc1_nvfp4
            + per_layer_fc2_mxfp8);

    // Quantized ViT linears dequantize into a single reusable BF16 scratch (`max(fc1, fc2) = inter * h`).
    let dequant_scratch_bytes = (inter * h) * 2;
    non_layer_bf16 + layers_bytes + dequant_scratch_bytes
}

/// Exact closed-form worst-case transient GPU scratch + output bytes during vision encoding
/// at `max_patches = cfg.max_image_tokens * cfg.merge_size^2` (4K: `16,384` patches, `4,096` tokens).
#[must_use]
pub fn muse_glimmer_vision_worst_case_scratch_bytes(cfg: &MuseGlimmerVisionConfig) -> usize {
    let max_tokens = cfg.max_image_tokens;
    let max_patches = max_tokens * cfg.merge_size * cfg.merge_size;
    let h = cfg.hidden_size;
    let chunk_patches = max_patches.min(MG_VIT_MLP_CHUNK_PATCHES);
    let chunk_tokens = max_tokens.min(MG_VIT_MLP_CHUNK_PATCHES);

    // 5 aliased `[max_patches, h]` buffers: `x`, `aux` (`xn`/`attn_out`), `q`, `k`, `v`.
    let x_elems = max_patches * h;
    let aux_elems = max_patches * h;
    let q_elems = (max_patches * h).max(max_tokens * cfg.out_hidden_size);
    let kv_elems = (max_patches * h).max(max_tokens * cfg.projector_hidden_size);
    let wide_elems = (chunk_patches * cfg.intermediate_size)
        .max(chunk_patches * cfg.patch_values())
        .max(chunk_tokens * cfg.text_hidden_size);
    let scratch_bf16_bytes = (x_elems + aux_elems + q_elems + 2 * kv_elems + wide_elems) * 2;

    // Final output tensor `[max_tokens, text_hidden_size]` BF16.
    let out_bytes = max_tokens * cfg.text_hidden_size * 2;

    // Per-encode metadata tensors (`interp_idx`, `interp_w`, `win_idx`, `rev_idx`, `cos`, `sin`,
    // `full_tiles`, and worst-case `win_tiles`).
    let interp_bytes = max_patches * 4 * 4 * 2;
    let perm_bytes = max_patches * 4 * 2;
    let rope_bytes = max_patches * (cfg.head_dim / 2) * 4 * 2;
    let full_tile_bytes = max_patches.div_ceil(8) * 16;
    let win_tile_bytes =
        (max_patches.div_ceil(8) + max_patches.div_ceil(cfg.window_patches().max(1) * 2)) * 16;
    let meta_bytes = interp_bytes + perm_bytes + rope_bytes + full_tile_bytes + win_tile_bytes;

    scratch_bf16_bytes + out_bytes + meta_bytes
}

/// Formal static GPU VRAM upper bound for Muse Glimmer 1.5 (`target` + optional `DFlash-2` +
/// optional `vision`), accounting for every persistent and transient device allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseGlimmerVramBudget {
    /// Target decoder GPU weights (52 layers + `lm_head` + `final_norm`; excludes host `embed_tokens`).
    pub target_weights_vram: usize,
    /// DFlash-2 drafter GPU weights (5 layers + `fc` + `sel_hidden_proj` + norms; excludes host codebooks).
    pub dflash_weights_vram: usize,
    /// Vision encoder GPU weights + reusable BF16 weight dequantization scratch.
    pub vision_weights_vram: usize,
    /// KV cache GPU bytes (`39 * streams` SWA BF16 rings + `13` Global layers × `aggregate_capacity` + `5 * streams` DFlash SWA rings and tap backlogs).
    pub kv_cache_vram: usize,
    /// Target decoder persistent activation & sampling scratch buffers.
    pub target_scratch_vram: usize,
    /// DFlash-2 persistent tap & block scratch buffers.
    pub dflash_scratch_vram: usize,
    /// Transient worst-case vision scratch + output peak (`0 B` while idle).
    pub vision_peak_scratch_vram: usize,
    /// Conservative reserve for CUDA driver context, cuBLASLt workspace, and allocator fragmentation.
    pub cuda_runtime_overhead_budget: usize,
}

impl MuseGlimmerVramBudget {
    /// Exact bytes per token across all global NoPE layers (`13` layers for Muse Glimmer 1.5).
    #[must_use]
    pub fn global_kv_bytes_per_token(
        target: &MuseGlimmerConfig,
        kv_mode: MuseGlimmerKvMode,
    ) -> usize {
        let n_global = target.num_global_layers();
        let kv_heads = target.num_key_value_heads;
        let head_dim = target.head_dim;
        let per_layer = match kv_mode {
            MuseGlimmerKvMode::Nvfp4 => 2 * kv_heads * (head_dim / 2 + head_dim / 16),
            MuseGlimmerKvMode::Bf16 => 2 * kv_heads * head_dim * 2,
        };
        n_global * per_layer
    }

    /// Computes the exact closed-form GPU VRAM upper bound for a Muse Glimmer 1.5 deployment.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "computes exact closed-form VRAM upper bound across all 7 allocation categories"
    )]
    pub fn compute(
        target: &MuseGlimmerConfig,
        dflash: Option<&MuseGlimmerDflashConfig>,
        vision: Option<&MuseGlimmerVisionConfig>,
        aggregate_capacity: usize,
        streams: usize,
        kv_mode: MuseGlimmerKvMode,
    ) -> Self {
        let streams = streams.max(1);
        let h = target.hidden_size;
        let inter = target.intermediate_size;
        let q_w = target.num_attention_heads * target.head_dim;
        let kv_w = target.num_key_value_heads * target.head_dim;
        let max_chunk = MG_DEFAULT_PREFILL_CHUNK;

        // 1. Target GPU weights (embed_tokens is host-resident).
        let target_layer_bytes = 4 * h * 2
            + nvfp4_linear_bytes(q_w, h)
            + 2 * nvfp4_linear_bytes(kv_w, h)
            + nvfp4_linear_bytes(q_w, h)
            + nvfp4_linear_bytes(h, q_w)
            + 2 * nvfp4_linear_bytes(inter, h)
            + nvfp4_linear_bytes(h, inter);
        let target_weights_vram = target.num_hidden_layers * target_layer_bytes
            + h * 2
            + nvfp4_linear_bytes(target.vocab_size, h);

        // 2. DFlash-2 GPU weights (sel_pred_cb and sel_succ_cb are host-resident).
        let dflash_weights_vram = dflash.map_or(0, |df| {
            let dh = df.hidden_size;
            let dinter = df.intermediate_size;
            let dq_w = df.num_attention_heads * df.head_dim;
            let dkv_w = df.num_key_value_heads * df.head_dim;
            let conv_coeffs = 2 * df.conv_kernel_size * (dh / df.conv_group_size);
            let lin = |out_d: usize, in_d: usize| {
                if df.is_nvfp4 {
                    nvfp4_linear_bytes(out_d, in_d)
                } else {
                    out_d * in_d * 2
                }
            };
            let conv_bytes = 2 * df.conv_kernel_size * dh * 2 + conv_coeffs * dh * 2;
            let layer_bytes = 2 * dh * 2
                + 2 * df.head_dim * 2
                + lin(dq_w, dh)
                + 2 * lin(dkv_w, dh)
                + lin(dh, dq_w)
                + 2 * lin(dinter, dh)
                + lin(dh, dinter)
                + 2 * conv_bytes;
            lin(dh, 5 * dh)
                + 2 * dh * 2
                + df.selector_rank * dh * 2
                + df.num_hidden_layers * layer_bytes
        });

        // 3. Vision GPU weights + dequantization scratch.
        let vision_weights_vram = vision.map_or(0, muse_glimmer_vision_weight_vram_bytes);

        // 4. KV cache GPU VRAM: 39*streams SWA rings (window + MG_SWA_RING_EXTRA) +
        //    13 Global layers * aggregate_capacity + streams * (5 DFlash SWA rings + tap backlog).
        let swa_ring_cap = target.sliding_window + MG_SWA_RING_EXTRA;
        let target_swa_bytes = target.num_sliding_layers() * streams * 2 * swa_ring_cap * kv_w * 2;
        let global_kv_bytes =
            Self::global_kv_bytes_per_token(target, kv_mode).saturating_mul(aggregate_capacity);
        let dflash_kv_bytes = dflash.map_or(0, |df| {
            let dkv_w = df.num_key_value_heads * df.head_dim;
            streams
                * (df.num_hidden_layers * 2 * df.sliding_window * dkv_w * 2
                    + MG_DFLASH_BACKLOG_ROWS * 5 * df.hidden_size * 2)
        });
        let kv_cache_vram = target_swa_bytes + global_kv_bytes + dflash_kv_bytes;

        // 5. Target persistent scratch buffers (conservative upper bound including W4A4 act quant).
        let part_slots = MG_MAX_ATTN_PART_SLOTS.max(max_chunk);
        let logit_rows = MG_MAX_LOGIT_ROWS.min(max_chunk);
        let max_k = (5 * h).max(inter);
        let max_df_blk = dflash.map_or(16, |d| d.block_size.max(16));
        let max_df_slots = max_df_blk.saturating_sub(1).max(1);
        let max_df_cand = dflash.map_or(16, |d| d.selector_top_k.max(16));
        let target_scratch_vram = 3 * max_chunk * h * 2
            + 3 * max_chunk * q_w * 2
            + 2 * max_chunk * kv_w * 2
            + max_chunk * inter * 2
            + part_slots * target.num_attention_heads * target.head_dim * 4
            + part_slots * target.num_attention_heads * 2 * 4
            + logit_rows * target.vocab_size * 4
            + logit_rows * 4
            + (max_chunk * (max_k / 2) + max_chunk * (max_k / 16))
                .max(max_chunk * inter.max(h) + 1)
            + max_chunk * 4
            + (max_df_slots
                + max_df_slots * max_df_cand
                + max_df_blk * 2
                + max_df_slots
                + max_df_slots
                + 1
                + 2 * logit_rows)
                * 4;

        // 6. DFlash-2 persistent scratch buffers (`tap_bufs`, `draft_logits`, `ctx_*`, `sel_scores` eliminated).
        let dflash_scratch_vram = dflash.map_or(0, |df| {
            let dh = df.hidden_size;
            let dinter = df.intermediate_size;
            let dq_w = df.num_attention_heads * df.head_dim;
            let dkv_w = df.num_key_value_heads * df.head_dim;
            let conv_coeffs = 2 * df.conv_kernel_size * (dh / df.conv_group_size);
            let b = df.block_size;
            let n_slots = df.num_draft_tokens();
            let mlp_gate_up_bytes = if df.is_nvfp4 { 2 } else { 2 * b * dinter * 2 };
            max_chunk * 5 * dh * 2
                + 6 * b * dh * 2
                + b * conv_coeffs * 2
                + 2 * b * dq_w * 2
                + 2 * b * dkv_w * 2
                + b * dinter * 2
                + mlp_gate_up_bytes
                + n_slots * df.selector_top_k * 4
                + n_slots * df.selector_top_k * 4
                + n_slots * df.selector_rank * 2
        });

        // 7. Worst-case transient vision scratch + output peak (`0 B` while idle).
        let vision_peak_scratch_vram =
            vision.map_or(0, muse_glimmer_vision_worst_case_scratch_bytes);

        Self {
            target_weights_vram,
            dflash_weights_vram,
            vision_weights_vram,
            kv_cache_vram,
            target_scratch_vram,
            dflash_scratch_vram,
            vision_peak_scratch_vram,
            cuda_runtime_overhead_budget: MG_CUDA_RUNTIME_OVERHEAD_BYTES,
        }
    }

    /// Exact sum of persistent GPU tensor allocations when idle (excluding CUDA runtime reserve).
    #[must_use]
    pub const fn allocated_idle_vram_bytes(&self) -> usize {
        self.target_weights_vram
            + self.dflash_weights_vram
            + self.vision_weights_vram
            + self.kv_cache_vram
            + self.target_scratch_vram
            + self.dflash_scratch_vram
    }

    /// Upper bound on total GPU VRAM while idle (persistent allocations + CUDA runtime reserve).
    #[must_use]
    pub const fn idle_vram_bytes(&self) -> usize {
        self.allocated_idle_vram_bytes() + self.cuda_runtime_overhead_budget
    }

    /// Upper bound on total GPU VRAM at worst-case peak (idle + worst-case 4K vision encode).
    #[must_use]
    pub const fn worst_case_peak_vram_bytes(&self) -> usize {
        self.idle_vram_bytes() + self.vision_peak_scratch_vram
    }

    /// Computes the provably safe maximum aggregate global KV context tokens fitting within
    /// `usable_vram_bytes` even at worst-case 4K vision peak.
    #[must_use]
    pub fn max_aggregate_context_tokens(
        target: &MuseGlimmerConfig,
        dflash: Option<&MuseGlimmerDflashConfig>,
        vision: Option<&MuseGlimmerVisionConfig>,
        usable_vram_bytes: usize,
        streams: usize,
        kv_mode: MuseGlimmerKvMode,
    ) -> usize {
        let zero_ctx = Self::compute(target, dflash, vision, 0, streams, kv_mode);
        let fixed_peak = zero_ctx.worst_case_peak_vram_bytes();
        let per_tok = Self::global_kv_bytes_per_token(target, kv_mode);
        if usable_vram_bytes <= fixed_peak || per_tok == 0 {
            return 0;
        }
        (usable_vram_bytes - fixed_peak) / per_tok
    }
}

/// Maps `reasoning_effort` (`low|medium|high|xhigh|none`) to Muse Glimmer 1.5's
/// `Reasoning strength: <N>.` system directive (matching `chat_template.jinja`).
#[must_use]
pub fn reasoning_strength_value(effort: Option<&str>) -> Option<u32> {
    match effort.map(str::to_ascii_lowercase).as_deref() {
        Some("none" | "off" | "0") => None,
        Some("low") => Some(8),
        Some("medium") => Some(32),
        Some("high") => Some(256),
        Some("xhigh") | None => Some(512),
        Some(other) => other.parse::<u32>().ok().or(Some(512)),
    }
}

/// Formats a simple single-turn user prompt with Muse Glimmer 1.5's chat template tokens.
#[must_use]
pub fn format_single_turn_prompt(
    system: Option<&str>,
    user_prompt: &str,
    reasoning_effort: Option<&str>,
) -> String {
    let mut out = String::from("<|begin_of_text|><|start|>system<|message|>");
    if let Some(strength) = reasoning_strength_value(reasoning_effort) {
        let _ = write!(out, "Reasoning strength: {strength}.");
        if let Some(sys) = system
            && !sys.is_empty()
        {
            out.push_str("\n\n");
            out.push_str(sys);
        }
    } else if let Some(sys) = system
        && !sys.is_empty()
    {
        out.push_str(sys);
    }
    out.push_str("<|eot|><|start|>user<|message|>");
    out.push_str(user_prompt);
    out.push_str("<|eot|>");
    if reasoning_strength_value(reasoning_effort).is_none() {
        out.push_str("<|start|>assistant to=user<|message|>");
    } else {
        out.push_str("<|start|>assistant to=self<|message|>");
    }
    out
}

fn get_usize(val: &Value, key: &str, default: usize) -> usize {
    val.get(key)
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(default)
}

fn get_u32(val: &Value, key: &str, default: u32) -> u32 {
    val.get(key)
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(default)
}

fn get_f32(val: &Value, key: &str, default: f32) -> f32 {
    val.get(key)
        .and_then(Value::as_f64)
        .map_or(default, |v| v as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_muse_glimmer_15_config_and_hybrid_pattern() {
        let json = r#"{
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": 6656,
                "intermediate_size": 19968,
                "num_hidden_layers": 52,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "vocab_size": 202048,
                "max_position_embeddings": 1048576,
                "sliding_window": 2048,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "rope_parameters": { "rope_theta": 500000.0 },
                "bos_token_id": 200000,
                "eos_token_id": 200001
            }
        }"#;
        let cfg = MuseGlimmerConfig::from_json_str(json).expect("parse MuseGlimmerConfig");
        assert_eq!(cfg.num_sliding_layers(), 39);
        assert_eq!(cfg.num_global_layers(), 13);
        assert!(cfg.uses_language_model_prefix);
        assert!((cfg.attn_scale() - 3.87 / 128.0_f32.sqrt()).abs() < 1e-6);
    }

    fn muse_glimmer_15_configs() -> (
        MuseGlimmerConfig,
        MuseGlimmerDflashConfig,
        MuseGlimmerVisionConfig,
    ) {
        let cfg_json = r#"{
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "out_hidden_size": 6144,
            "projector_hidden_size": 4096,
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": 6656,
                "intermediate_size": 19968,
                "num_hidden_layers": 52,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "vocab_size": 202048,
                "max_position_embeddings": 1048576,
                "sliding_window": 2048,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "rope_parameters": { "rope_theta": 500000.0 },
                "bos_token_id": 200000,
                "eos_token_id": 200001
            },
            "vision_config": {
                "hidden_size": 1536,
                "intermediate_size": 8960,
                "num_hidden_layers": 50,
                "num_attention_heads": 16,
                "patch_size": 14,
                "patch_temporal": 2,
                "merge_size": 2,
                "pos_emb_height": 32,
                "pos_emb_width": 32,
                "max_position_embeddings": 1024,
                "layer_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "use_ij_pos_encoding": true
            }
        }"#;
        let target = MuseGlimmerConfig::from_json_str(cfg_json).expect("target config");
        let vision =
            MuseGlimmerVisionConfig::from_json_str(cfg_json, None, None).expect("vision config");
        let dflash = MuseGlimmerDflashConfig {
            num_hidden_layers: 5,
            hidden_size: 6656,
            intermediate_size: 19968,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            sliding_window: 2048,
            rope_theta: 500_000.0,
            rms_norm_eps: 1e-5,
            vocab_size: 202_048,
            block_size: 16,
            mask_token_id: 201_818,
            target_layer_ids: vec![1, 13, 25, 37, 49],
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: 256,
            selector_top_k: 16,
            output_multiplier: 1.0,
            final_logit_softcapping: 0.0,
            is_nvfp4: true,
        };
        (target, dflash, vision)
    }

    #[test]
    fn proves_rtx4090_1m_dflash2_4k_vision_fits_with_over_1_5_gib_margin() {
        let (target, dflash, vision) = muse_glimmer_15_configs();
        assert_eq!(vision.max_image_tokens, 4096);

        let budget = MuseGlimmerVramBudget::compute(
            &target,
            Some(&dflash),
            Some(&vision),
            1_048_576,
            1,
            MuseGlimmerKvMode::Nvfp4,
        );

        let mib = 1024.0 * 1024.0;
        let gib = 1024.0 * mib;
        let rtx4090_usable: usize = 24_127 * 1024 * 1024;
        let peak = budget.worst_case_peak_vram_bytes();
        assert!(
            peak < rtx4090_usable,
            "1M + DFlash-2 + 4K vision peak ({:.2} MiB) exceeds RTX 4090 usable ({:.2} MiB)",
            peak as f64 / mib,
            rtx4090_usable as f64 / mib,
        );
        let spare = rtx4090_usable - peak;
        assert!(
            spare as f64 >= 1.5 * gib,
            "expected >= 1.50 GiB spare margin on RTX 4090, got {:.3} GiB ({:.1} MiB)",
            spare as f64 / gib,
            spare as f64 / mib,
        );

        // Verify exact vision weight bytes match released ModelOpt checkpoint + 26.25 MiB dequant scratch.
        assert_eq!(budget.vision_weights_vram, 1_730_769_920 + 8960 * 1536 * 2);
        assert!(budget.vision_peak_scratch_vram < 340 * 1024 * 1024);
    }

    #[test]
    fn proves_max_aggregate_context_table_4090_and_5090() {
        let (target, dflash, vision) = muse_glimmer_15_configs();
        let rtx4090_usable: usize = 24_127 * 1024 * 1024;
        let rtx5090_usable: usize = 32_147 * 1024 * 1024;

        for (gpu_name, usable) in [
            ("RTX 4090 (24 GB)", rtx4090_usable),
            ("RTX 5090 (32 GB)", rtx5090_usable),
        ] {
            for streams in [1usize, 2, 4, 8] {
                let max_ctx = MuseGlimmerVramBudget::max_aggregate_context_tokens(
                    &target,
                    Some(&dflash),
                    Some(&vision),
                    usable,
                    streams,
                    MuseGlimmerKvMode::Nvfp4,
                );
                let at_max = MuseGlimmerVramBudget::compute(
                    &target,
                    Some(&dflash),
                    Some(&vision),
                    max_ctx,
                    streams,
                    MuseGlimmerKvMode::Nvfp4,
                );
                let over = MuseGlimmerVramBudget::compute(
                    &target,
                    Some(&dflash),
                    Some(&vision),
                    max_ctx + 1,
                    streams,
                    MuseGlimmerKvMode::Nvfp4,
                );
                assert!(at_max.worst_case_peak_vram_bytes() <= usable);
                assert!(over.worst_case_peak_vram_bytes() > usable);
                assert!(
                    max_ctx >= 1_048_576,
                    "{gpu_name} B={streams} expected >= 1M tokens, got {max_ctx}"
                );
                eprintln!(
                    "{gpu_name} | B={streams} | max_aggregate_ctx={max_ctx} ({:.2}M) | peak={:.2} GiB",
                    max_ctx as f64 / 1_000_000.0,
                    at_max.worst_case_peak_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            }
        }
    }
}
