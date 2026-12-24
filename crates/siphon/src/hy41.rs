//! Declarative Hugging Face config parsers for `tencent/Hy4.1-flash-INT4` (`hy_v4_flash`)
//! and `DFly2.1` KV-share / Index-share speculative drafters (`dfly2`).
//!
//! Translates official `transformers` `HYV4FlashConfig` / `HYV4FlashTextConfig` (PR #50903)
//! and `angelspec` `DFly2Config` JSON files into Siphon's composable [`DecoderArchSpec`] and
//! [`Dfly2Spec`] descriptors with zero architecture-specific engine silos.

use std::path::Path;

use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    DecoderArchSpec, EmbedSpec, EngramSpec, FfnSpec, KvCacheEncSpec, LayerSpec, LmHeadSpec,
    MixerSpec, MoeActivation, NormSpec, PosEncSpec, ResidualSpec, RouterKind, SpeculatorSpec,
};

const fn default_kpool() -> usize {
    4
}

const fn default_index_topk() -> usize {
    512
}

/// Compressed gated lightning-indexer geometry for `MixerSpec::Mla` (e.g. `Hy4.1-flash` 4× key pooler).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CompressedIndexerSpec {
    /// Number of indexer query heads (`index_n_heads`, e.g. `32`).
    pub n_heads: usize,
    /// Indexer head dimension (`index_head_dim`, e.g. `128`).
    pub head_dim: usize,
    /// Number of consecutive tokens pooled per compressed group key (`index_kpool`, e.g. `4`).
    #[serde(default = "default_kpool")]
    pub kpool: usize,
    /// Total sparse token budget per query (`index_topk`, e.g. `512`).
    #[serde(default = "default_index_topk")]
    pub topk: usize,
}

/// Declarative specification for a `DFly2.1` KV-share / Index-share parallel block speculative
/// drafter paired with an MLA target decoder (`Hy4.1-flash` / `DeepSeek-V4.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "matches flat HF DFly2Config JSON boolean flags"
)]
pub struct Dfly2Spec {
    /// Draft block length including the anchor slot (`block_size`, e.g. `6`).
    pub block_size: usize,
    /// Number of draft MLA transformer layers.
    pub num_layers: usize,
    /// Target decoder layer indices whose compressed MLA KV caches are shared by each draft layer.
    pub target_kv_layers: Vec<usize>,
    /// Target decoder layer indices whose sparse indexer top-K lists are shared by each draft layer.
    pub target_index_layers: Vec<usize>,
    /// Sparse indexer top-K context budget.
    pub index_topk: usize,
    /// Mask / noise token id placed in draft slots `1..block_size`.
    pub mask_token_id: u32,
    /// Residual stream hidden width (`hidden_size`; must match target hidden width).
    pub hidden_size: usize,
    /// Vocabulary size (`vocab_size`; must match target vocab).
    pub vocab_size: usize,
    /// RMSNorm numerical stability epsilon.
    pub rms_norm_eps: f32,
    /// Number of attention heads per draft MLA layer.
    pub num_attention_heads: usize,
    /// Optional query LoRA rank (`q_lora_rank`).
    pub q_lora_rank: Option<usize>,
    /// Shared compressed KV latent rank (`kv_lora_rank`).
    pub kv_lora_rank: usize,
    /// Non-rotary Q/K head dimension (`qk_nope_head_dim`).
    pub qk_nope_head_dim: usize,
    /// Rotary Q/K head dimension (`qk_rope_head_dim`).
    pub qk_rope_head_dim: usize,
    /// Value head dimension (`v_head_dim`).
    pub v_head_dim: usize,
    /// Whether draft MLA layers apply an elementwise sigmoid output gate (`gated_mla`).
    pub gated_mla: bool,
    /// Whether draft MLA layers include per-head learnable attention sinks (`learnable_sink`).
    pub learnable_sink: bool,
    /// Interleaved RoPE base frequency (`rope_theta`).
    pub rope_theta: f64,
    /// Dense FFN intermediate width inside each draft layer.
    pub intermediate_size: usize,
    /// Whether the drafter includes `logit_correction` (`slot_scale` + correction projection).
    pub has_logit_correction: bool,
    /// Whether the drafter includes a scalar per-slot `confidence_head`.
    pub has_confidence_head: bool,
    /// Whether intra-block draft attention is causal (`causal_block`).
    pub causal_block: bool,
    /// Whether the drafter ships its own `lm_head` (`dfly_has_own_lm_head`).
    #[serde(default)]
    pub has_own_lm_head: bool,
    /// Whether draft predictions start at slot 0 (anchor) instead of slot 1 (`dfly_sample_from_anchor`).
    #[serde(default)]
    pub sample_from_anchor: bool,
    /// MTP fusion mode (`"fuse012"`, `"slot0"`, `"slot1"`, `"broadcast"`, or `""` for legacy).
    #[serde(default)]
    pub mtp_fusion_mode: String,
    /// Low-rank logit correction SwiGLU intermediate width (`dfly_logit_correction_intermediate_size`).
    #[serde(default)]
    pub logit_correction_intermediate_size: usize,
    /// Low-rank logit correction bottleneck rank (`dfly_logit_correction_rank`, e.g. `128`).
    #[serde(default)]
    pub logit_correction_rank: usize,
    /// Number of draft slots corrected by `logit_correction` (`dfly_logit_correction_num_slots`).
    #[serde(default)]
    pub logit_correction_num_slots: usize,
    /// Whether `confidence_head` takes `concat(hidden, lc_feat)` (`dfly_confidence_head_with_lc`).
    #[serde(default)]
    pub confidence_head_with_lc: bool,
}

impl Dfly2Spec {
    /// Loads and parses `<dir>/config.json` (local or remote `http://...`) into a validated [`Dfly2Spec`].
    pub fn load(dir: &Path) -> Result<Self> {
        let bytes = crate::http_client::read_file_or_http(dir, "config.json")?
            .ok_or_else(|| anyhow::anyhow!("missing DFly2.1 config in {}", dir.display()))?;
        let text = String::from_utf8(bytes).context("decoding DFly2.1 config.json as UTF-8")?;
        Self::from_hf_config_str(&text)
    }

    /// Parses a `DFly2.1` `config.json` string (`dfly2` / `dfly_config` / `text_config`).
    #[expect(
        clippy::similar_names,
        clippy::too_many_lines,
        reason = "maps all flat and nested HF DFly2Config fields into Dfly2Spec"
    )]
    pub fn from_hf_config_str(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(text).context("parsing DFly2.1 config JSON")?;
        let text_cfg = root.get("text_config").unwrap_or(&root);
        let dfly = root.get("dfly_config").unwrap_or(&root);

        let target_kv_layers = json_opt_usize_vec(
            dfly,
            text_cfg,
            &["target_kv_layers", "dfly_target_kv_layers"],
        );
        let mut target_index_layers = json_opt_usize_vec(
            dfly,
            text_cfg,
            &[
                "target_index_layers",
                "dfly_target_index_layers",
                "dfly_target_index_layer",
            ],
        );
        if target_index_layers.is_empty() {
            target_index_layers.clone_from(&target_kv_layers);
        }
        let num_layers = json_opt_usize(
            dfly,
            text_cfg,
            &[
                "dfly_num_hidden_layers",
                "num_hidden_layers",
                "num_nextn_predict_layers",
            ],
        )
        .unwrap_or_else(|| target_kv_layers.len().max(1));
        ensure!(num_layers > 0, "Dfly2Spec.num_layers must be positive");
        ensure!(
            target_kv_layers.len() == num_layers,
            "Dfly2Spec.target_kv_layers len ({}) must equal num_layers ({num_layers})",
            target_kv_layers.len()
        );
        ensure!(
            target_index_layers.len() == num_layers,
            "Dfly2Spec.target_index_layers len ({}) must equal num_layers ({num_layers})",
            target_index_layers.len()
        );

        let block_size =
            json_opt_usize(dfly, text_cfg, &["block_size", "dfly_block_size"]).unwrap_or(6);
        ensure!(block_size >= 2, "Dfly2Spec.block_size must be >= 2");

        let hidden_size = json_req_usize(text_cfg, &root, &["hidden_size"])?;
        let vocab_size = json_req_usize(text_cfg, &root, &["vocab_size"])?;
        let num_attention_heads =
            json_opt_usize(text_cfg, &root, &["num_attention_heads"]).unwrap_or(32);
        let q_lora_rank = json_opt_usize(text_cfg, &root, &["q_lora_rank"]).filter(|&r| r > 0);
        let kv_lora_rank = json_opt_usize(text_cfg, &root, &["kv_lora_rank"]).unwrap_or(512);
        let qk_nope_head_dim =
            json_opt_usize(text_cfg, &root, &["qk_nope_head_dim"]).unwrap_or(128);
        let qk_rope_head_dim = json_opt_usize(text_cfg, &root, &["qk_rope_head_dim"]).unwrap_or(64);
        let v_head_dim = json_opt_usize(text_cfg, &root, &["v_head_dim"]).unwrap_or(128);
        let intermediate_size = json_opt_usize(
            dfly,
            text_cfg,
            &["dfly_intermediate_size", "intermediate_size"],
        )
        .unwrap_or(hidden_size * 2);
        let rms_norm_eps =
            json_opt_f32(dfly, text_cfg, &["dfly_rms_norm_eps", "rms_norm_eps"]).unwrap_or(1e-6);
        let rope_theta = dfly
            .get("rope")
            .and_then(|r| r.get("theta").or_else(|| r.get("rope_theta")))
            .and_then(Value::as_f64)
            .or_else(|| {
                text_cfg
                    .get("rope_parameters")
                    .or_else(|| dfly.get("rope_parameters"))
                    .and_then(|rp| {
                        rp.get("deepseek_sparse_attention")
                            .and_then(|dsa| dsa.get("rope_theta"))
                            .or_else(|| rp.get("rope_theta"))
                            .and_then(Value::as_f64)
                    })
            })
            .or_else(|| json_opt_f64(text_cfg, &root, &["rope_theta"]))
            .unwrap_or(1_000_000.0);
        let index_topk = json_opt_usize(dfly, text_cfg, &["index_topk", "dfly_target_index_topk"])
            .unwrap_or(512);
        let mask_token_id = json_opt_usize(
            dfly,
            text_cfg,
            &["mask_token_id", "dfly_mask_token_id", "noise_token_id"],
        )
        .unwrap_or(0) as u32;
        let gated_mla = json_opt_bool(dfly, text_cfg, &["gated_mla"]).unwrap_or(true);
        let learnable_sink = json_opt_bool(dfly, text_cfg, &["learnable_sink"]).unwrap_or(true);
        let has_logit_correction = json_opt_bool(
            dfly,
            text_cfg,
            &[
                "enable_logit_correction",
                "dfly_enable_logit_correction",
                "enable_hidden_correction",
                "dfly_enable_hidden_correction",
            ],
        )
        .unwrap_or_else(|| {
            dfly.get("logit_correction").is_some() || dfly.get("hidden_correction").is_some()
        });
        let has_confidence_head = json_opt_bool(
            dfly,
            text_cfg,
            &[
                "enable_confidence_head",
                "dfly_enable_confidence_head",
                "confidence_head",
            ],
        )
        .unwrap_or(true);
        let causal_block =
            json_opt_bool(dfly, text_cfg, &["causal_block", "dfly_attn_causal"]).unwrap_or(false);
        let has_own_lm_head =
            json_opt_bool(dfly, text_cfg, &["dfly_has_own_lm_head", "has_own_lm_head"])
                .unwrap_or(false);
        let sample_from_anchor = json_opt_bool(
            dfly,
            text_cfg,
            &["dfly_sample_from_anchor", "sample_from_anchor"],
        )
        .unwrap_or(false);
        let mtp_fusion_mode = dfly
            .get("dfly_mtp_fusion")
            .or_else(|| dfly.get("mtp_fusion"))
            .or_else(|| text_cfg.get("dfly_mtp_fusion"))
            .and_then(Value::as_str)
            .map_or_else(
                || {
                    if json_opt_bool(dfly, text_cfg, &["dfly_use_mtp_fuse012"]).unwrap_or(false) {
                        "fuse012".to_owned()
                    } else {
                        String::new()
                    }
                },
                ToOwned::to_owned,
            );
        let logit_correction_intermediate_size = json_opt_usize(
            dfly,
            text_cfg,
            &[
                "dfly_logit_correction_intermediate_size",
                "logit_correction_intermediate_size",
            ],
        )
        .unwrap_or(0);
        let logit_correction_rank = json_opt_usize(
            dfly,
            text_cfg,
            &["dfly_logit_correction_rank", "logit_correction_rank"],
        )
        .unwrap_or(0);
        let logit_correction_num_slots = json_opt_usize(
            dfly,
            text_cfg,
            &[
                "dfly_logit_correction_num_slots",
                "logit_correction_num_slots",
            ],
        )
        .unwrap_or(block_size.saturating_sub(1));
        let confidence_head_with_lc = json_opt_bool(
            dfly,
            text_cfg,
            &["dfly_confidence_head_with_lc", "confidence_head_with_lc"],
        )
        .unwrap_or(false);

        Ok(Self {
            block_size,
            num_layers,
            target_kv_layers,
            target_index_layers,
            index_topk,
            mask_token_id,
            hidden_size,
            vocab_size,
            rms_norm_eps,
            num_attention_heads,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            gated_mla,
            learnable_sink,
            rope_theta,
            intermediate_size,
            has_logit_correction,
            has_confidence_head,
            causal_block,
            has_own_lm_head,
            sample_from_anchor,
            mtp_fusion_mode,
            logit_correction_intermediate_size,
            logit_correction_rank,
            logit_correction_num_slots,
            confidence_head_with_lc,
        })
    }

    /// Returns `true` if `dir/config.json` (local or remote `http://...`) describes a `DFly2` /
    /// `DFly2.1` drafter checkpoint.
    #[must_use]
    pub fn is_dfly2_dir(dir: &Path) -> bool {
        let Ok(Some(bytes)) = crate::http_client::read_file_or_http(dir, "config.json") else {
            return false;
        };
        let Ok(text) = String::from_utf8(bytes) else {
            return false;
        };
        let Ok(root) = serde_json::from_str::<Value>(&text) else {
            return false;
        };
        let mt = root
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        if mt == "dfly2"
            || mt == "dfly2.1"
            || root.get("dfly_config").is_some()
            || root.get("dfly_target_kv_layers").is_some()
        {
            return true;
        }
        root.get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                arr.iter().filter_map(Value::as_str).any(|a| {
                    let lo = a.to_ascii_lowercase();
                    lo.starts_with("dfly2") || lo.contains("dfly2draft")
                })
            })
    }
}

/// Parses a `tencent/Hy4.1-flash-INT4` (`hy_v4_flash` / `HYV4FlashForConditionalGeneration` /
/// `HYV4FlashForCausalLM`) Hugging Face `config.json` into a validated [`DecoderArchSpec`].
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "maps all HYV4FlashTextConfig fields: per_layer_config, iHC, SWA/Indexed Gated MLA, 4x indexer, LatentMoE, Engram, and DFly2.1"
)]
pub fn parse_hy_v4_flash_json(inner: &Value, root: &Value) -> Result<DecoderArchSpec> {
    let hidden = json_req_usize(inner, root, &["hidden_size"])?;
    let num_layers = json_req_usize(inner, root, &["num_hidden_layers"])?;
    let vocab = json_req_usize(inner, root, &["vocab_size"])?;
    let max_pos = json_opt_usize(
        inner,
        root,
        &["max_position_embeddings", "model_max_length"],
    )
    .unwrap_or(262_144);
    let rms_eps = json_opt_f32(inner, root, &["rms_norm_eps"]).unwrap_or(1e-6);
    let tied_embeddings = json_opt_bool(inner, root, &["tie_word_embeddings"]).unwrap_or(false);

    // 1. iHC 4-stream independent hyper-connections.
    let hc_mult = json_opt_usize(inner, root, &["hc_mult"]).unwrap_or(4);
    let hc_eps = json_opt_f32(inner, root, &["hc_eps"]).unwrap_or(1e-6);
    let hc_magnitude = json_opt_f32(inner, root, &["hc_magnitude"]).unwrap_or(2.0);
    let residual = if hc_mult > 1 {
        ResidualSpec::Ihc {
            streams: hc_mult,
            eps: hc_eps,
            magnitude: hc_magnitude,
        }
    } else {
        ResidualSpec::Standard
    };

    // 2. Default MLA & compressed indexer parameters (overridable per layer via `per_layer_config`
    // or HF `swa_*` keys on `sliding_attention` layers).
    let default_n_q = json_opt_usize(inner, root, &["num_attention_heads"]).unwrap_or(32);
    let swa_n_q = json_opt_usize(inner, root, &["swa_num_attention_heads"]).unwrap_or(default_n_q);
    let default_q_lora = json_opt_usize(inner, root, &["q_lora_rank"]).filter(|&r| r > 0);
    let default_kv_lora = json_opt_usize(inner, root, &["kv_lora_rank"]).unwrap_or(512);
    let default_qk_nope = json_opt_usize(inner, root, &["qk_nope_head_dim"]).unwrap_or(128);
    let swa_qk_nope =
        json_opt_usize(inner, root, &["swa_qk_nope_head_dim"]).unwrap_or(default_qk_nope);
    let default_qk_rope = json_opt_usize(inner, root, &["qk_rope_head_dim"]).unwrap_or(64);
    let swa_qk_rope =
        json_opt_usize(inner, root, &["swa_qk_rope_head_dim"]).unwrap_or(default_qk_rope);
    let default_v_head = json_opt_usize(inner, root, &["v_head_dim"]).unwrap_or(128);
    let swa_v_head = json_opt_usize(inner, root, &["swa_v_head_dim"]).unwrap_or(default_v_head);
    let default_window = json_opt_usize(inner, root, &["sliding_window"]).unwrap_or(512);

    let index_n_heads = json_opt_usize(
        inner,
        root,
        &["index_n_heads", "compressed_indexer_num_attention_heads"],
    )
    .unwrap_or(32);
    let index_head_dim = json_opt_usize(
        inner,
        root,
        &["index_head_dim", "compressed_indexer_head_dim"],
    )
    .unwrap_or(128);
    let index_kpool = json_opt_usize(
        inner,
        root,
        &["index_kpool", "compressed_indexer_compress_ratio"],
    )
    .unwrap_or(4);
    let index_topk = json_opt_usize(
        inner,
        root,
        &["index_topk", "compressed_indexer_candidate_topk"],
    )
    .unwrap_or(512);

    let layer_types: Vec<String> = inner
        .get("layer_types")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_ascii_lowercase)
                .collect()
        })
        .unwrap_or_default();
    let mlp_layer_types: Vec<String> = inner
        .get("mlp_layer_types")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_ascii_lowercase)
                .collect()
        })
        .unwrap_or_default();
    let per_layer_cfg = inner
        .get("per_layer_config")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    // 3. Dense MLP & LatentMoE parameters.
    let dense_inter = json_opt_usize(inner, root, &["intermediate_size"]).unwrap_or(hidden * 3);
    let first_k_dense = json_opt_usize(inner, root, &["first_k_dense_replace"]).unwrap_or(1);
    let num_experts = json_opt_usize(
        inner,
        root,
        &["num_local_experts", "num_experts", "n_routed_experts"],
    )
    .unwrap_or(0);
    let top_k = json_opt_usize(inner, root, &["num_experts_per_tok"]).unwrap_or(16);
    let moe_hidden = json_opt_usize(
        inner,
        root,
        &["moe_hidden_size", "routed_expert_hidden_size"],
    )
    .filter(|&d| d > 0);
    let moe_inter = json_opt_usize(inner, root, &["moe_intermediate_size"]).unwrap_or(dense_inter);
    let n_shared = json_opt_usize(inner, root, &["n_shared_experts"]).unwrap_or(1);
    let shared_inter = if n_shared > 0 {
        json_opt_usize(inner, root, &["shared_expert_intermediate_size"])
            .unwrap_or(moe_inter * n_shared)
    } else {
        0
    };
    let n_group = json_opt_usize(inner, root, &["n_group"]).unwrap_or(1);
    let topk_group = json_opt_usize(inner, root, &["topk_group"]).unwrap_or(1);
    let norm_topk_prob = json_opt_bool(inner, root, &["norm_topk_prob"]).unwrap_or(true);
    let routed_scaling_factor =
        json_opt_f32(inner, root, &["routed_scaling_factor"]).unwrap_or(1.0);
    let swiglu_limit = json_opt_f32(inner, root, &["swiglu_limit"]).unwrap_or(10.0);

    // 4. Per-layer construction.
    let norm = NormSpec::standard(rms_eps);
    let mut layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let pl = per_layer_cfg.get(l);
        let ltype = layer_types.get(l).map_or(
            if l % 2 == 0 {
                "sliding_attention"
            } else {
                "indexed_attention"
            },
            String::as_str,
        );
        let is_indexed = matches!(
            ltype,
            "indexed_attention" | "full_attention" | "deepseek_sparse_attention"
        );

        let n_q = pl
            .and_then(|p| json_opt_usize(p, p, &["num_attention_heads"]))
            .unwrap_or(if is_indexed { default_n_q } else { swa_n_q });
        let q_lora_rank = pl
            .and_then(|p| json_opt_usize(p, p, &["q_lora_rank"]))
            .filter(|&r| r > 0)
            .or(default_q_lora);
        let kv_lora_rank = pl
            .and_then(|p| json_opt_usize(p, p, &["kv_lora_rank"]))
            .unwrap_or(default_kv_lora);
        let qk_nope_head_dim = pl
            .and_then(|p| json_opt_usize(p, p, &["qk_nope_head_dim"]))
            .unwrap_or(if is_indexed {
                default_qk_nope
            } else {
                swa_qk_nope
            });
        let qk_rope_head_dim = pl
            .and_then(|p| json_opt_usize(p, p, &["qk_rope_head_dim"]))
            .unwrap_or(if is_indexed {
                default_qk_rope
            } else {
                swa_qk_rope
            });
        let v_head_dim = pl
            .and_then(|p| json_opt_usize(p, p, &["v_head_dim"]))
            .unwrap_or(if is_indexed {
                default_v_head
            } else {
                swa_v_head
            });
        let window = if is_indexed {
            None
        } else {
            Some(
                pl.and_then(|p| json_opt_usize(p, p, &["sliding_window"]))
                    .unwrap_or(default_window),
            )
        };

        let rope_theta = resolve_hy41_rope_theta(inner, root, ltype);
        let mrope_section = resolve_hy41_mrope_section(inner, ltype);
        let partial =
            (qk_rope_head_dim as f64) / ((qk_nope_head_dim + qk_rope_head_dim).max(1) as f64);
        let pos_enc = if let Some(section) = mrope_section {
            PosEncSpec::MRope {
                theta: rope_theta,
                partial_rotary_factor: partial,
                section,
                interleaved: true,
            }
        } else {
            PosEncSpec::Rope {
                theta: rope_theta,
                partial_rotary_factor: partial,
            }
        };

        let indexer = is_indexed.then_some(CompressedIndexerSpec {
            n_heads: index_n_heads,
            head_dim: index_head_dim,
            kpool: index_kpool,
            topk: index_topk,
        });

        let mixer = MixerSpec::Mla {
            n_q,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            pos_enc,
            kv_enc: KvCacheEncSpec::Bf16,
            window,
            output_gate: true,
            learnable_sink: true,
            interleaved_rope: true,
            indexer,
        };

        let is_sparse_mlp = match mlp_layer_types.get(l).map(String::as_str) {
            Some("sparse" | "moe") => num_experts > 0,
            Some("dense") => false,
            _ => num_experts > 0 && l >= first_k_dense,
        };
        let ffn = if is_sparse_mlp {
            FfnSpec::Moe {
                num_experts,
                top_k: top_k.min(num_experts),
                expert_intermediate_size: moe_inter,
                shared_experts: n_shared,
                shared_intermediate_size: shared_inter,
                latent_dim: moe_hidden,
                activation: if swiglu_limit > 0.0 {
                    MoeActivation::ClippedSwiGlu {
                        limit: swiglu_limit,
                    }
                } else {
                    MoeActivation::SwiGlu
                },
                router: RouterKind::SigmoidBias {
                    n_group: n_group.max(1),
                    topk_group: topk_group.clamp(1, n_group.max(1)),
                },
                route_scale: routed_scaling_factor,
                norm_topk_prob,
            }
        } else {
            FfnSpec::DenseSwiGlu {
                intermediate_size: dense_inter,
            }
        };

        layers.push(LayerSpec {
            pre_mixer_norm: Some(norm),
            post_mixer_norm: Some(norm),
            mixer,
            pre_ffn_norm: Some(norm),
            post_ffn_norm: Some(norm),
            ffn: Some(ffn),
            kv_source_layer: None,
            candidate_source_layer: None,
        });
    }

    // 5. Optional PLE / Engram metadata (`ple_layer_ids` / `engram_layer_ids` are 1-indexed in HF).
    let ple_layer_ids_1based =
        json_opt_usize_vec(inner, root, &["ple_layer_ids", "engram_layer_ids"]);
    let per_layer_embed_layers: Vec<usize> = ple_layer_ids_1based
        .iter()
        .filter_map(|&id| id.checked_sub(1))
        .filter(|&l| l < num_layers)
        .collect();
    let engram = if per_layer_embed_layers.is_empty() {
        None
    } else {
        let max_ngram_size =
            json_opt_usize(inner, root, &["ngram_size", "engram_max_ngram_size"]).unwrap_or(3);
        let heads_per_ngram =
            json_opt_usize(inner, root, &["heads_per_ngram", "engram_n_head_per_ngram"])
                .unwrap_or(8);
        let embed_dim_per_ngram = json_opt_usize(
            inner,
            root,
            &["ple_embed_dim_per_ngram", "engram_n_embed_per_ngram"],
        )
        .unwrap_or(1280);
        let head_dim = (embed_dim_per_ngram / heads_per_ngram.max(1)).max(1);
        let mut num_embeddings = Vec::with_capacity(ple_layer_ids_1based.len());
        let mut max_head_vocab = 0u64;
        if let Some(map) = inner
            .get("ple_layer_head_vocab_sizes")
            .or_else(|| inner.get("engram_layer_head_vocab_sizes"))
            .and_then(Value::as_object)
        {
            for &id1 in &ple_layer_ids_1based {
                let mut total_rows = 0u64;
                if let Some(orders) = map.get(&id1.to_string()).and_then(Value::as_array) {
                    for order in orders {
                        if let Some(heads) = order.as_array() {
                            for hsz in heads.iter().filter_map(Value::as_u64) {
                                total_rows = total_rows.saturating_add(hsz);
                                max_head_vocab = max_head_vocab.max(hsz);
                            }
                        }
                    }
                }
                num_embeddings.push(total_rows);
            }
        }
        Some(EngramSpec {
            layer_ids: per_layer_embed_layers.clone(),
            max_ngram_size,
            vocab_size: max_head_vocab.max(1),
            n_heads: heads_per_ngram,
            head_dim,
            num_embeddings,
            kernel_size: 1,
        })
    };

    // 6. Optional bundled / attached DFly2.1 speculator metadata (nested `dfly_config` or flat
    // top-level `dfly_*` keys on published `tencent/Hy4.1-flash-INT4`).
    let speculator = if let Some(dfly) = root
        .get("dfly_config")
        .or_else(|| inner.get("dfly_config"))
        .or_else(|| root.get("dfly_target_kv_layers").map(|_| root))
    {
        let kv_layers =
            json_opt_usize_vec(dfly, inner, &["target_kv_layers", "dfly_target_kv_layers"]);
        let mut idx_layers = json_opt_usize_vec(
            dfly,
            inner,
            &[
                "target_index_layers",
                "dfly_target_index_layers",
                "dfly_target_index_layer",
            ],
        );
        if idx_layers.is_empty() {
            idx_layers.clone_from(&kv_layers);
        }
        let n_draft_layers = json_opt_usize(
            dfly,
            inner,
            &[
                "dfly_num_hidden_layers",
                "num_hidden_layers",
                "num_nextn_predict_layers",
            ],
        )
        .unwrap_or_else(|| kv_layers.len().max(1));
        SpeculatorSpec::DFly2 {
            block_size: json_opt_usize(dfly, inner, &["block_size", "dfly_block_size"])
                .unwrap_or(6),
            num_layers: n_draft_layers,
            target_kv_layers: kv_layers,
            target_index_layers: idx_layers,
            index_topk: json_opt_usize(dfly, inner, &["index_topk", "dfly_target_index_topk"])
                .unwrap_or(index_topk),
            mask_token_id: json_opt_usize(dfly, inner, &["mask_token_id", "dfly_mask_token_id"])
                .unwrap_or(0) as u32,
        }
    } else if let Some(mtp_layers) =
        json_opt_usize(inner, root, &["num_nextn_predict_layers"]).filter(|&n| n > 0)
    {
        SpeculatorSpec::Mtp {
            num_layers: mtp_layers,
            depth: mtp_layers,
            is_moe: num_experts > 0,
        }
    } else {
        SpeculatorSpec::None
    };

    let spec = DecoderArchSpec {
        arch_name: "hy_v4_flash".to_owned(),
        hidden,
        vocab,
        max_position_embeddings: max_pos,
        residual_streams: hc_mult.max(1),
        residual,
        loop_config: None,
        embed: EmbedSpec {
            norm: None,
            scale: None,
            per_layer_embed_layers,
            per_layer_table_bytes: Vec::new(),
            engram,
        },
        layers,
        final_norm: norm,
        lm_head: LmHeadSpec {
            tied_embeddings,
            output_multiplier: 1.0,
            logit_softcap: None,
        },
        speculator,
    };
    spec.validate()?;
    Ok(spec)
}

fn resolve_hy41_rope_theta(inner: &Value, root: &Value, layer_type: &str) -> f64 {
    if let Some(rp) = inner.get("rope_parameters") {
        if let Some(lt) = rp.get(layer_type)
            && let Some(t) = lt.get("rope_theta").and_then(Value::as_f64)
        {
            return t;
        }
        if let Some(t) = rp.get("rope_theta").and_then(Value::as_f64) {
            return t;
        }
    }
    json_opt_f64(inner, root, &["rope_theta"]).unwrap_or(1_000_000.0)
}

fn resolve_hy41_mrope_section(inner: &Value, layer_type: &str) -> Option<[usize; 3]> {
    let rp = inner.get("rope_parameters")?;
    let sec = rp
        .get(layer_type)
        .and_then(|lt| lt.get("mrope_section"))
        .or_else(|| rp.get("mrope_section"))
        .and_then(Value::as_array)?;
    if sec.len() == 3 {
        let a = usize::try_from(sec[0].as_u64()?).ok()?;
        let b = usize::try_from(sec[1].as_u64()?).ok()?;
        let c = usize::try_from(sec[2].as_u64()?).ok()?;
        return Some([a, b, c]);
    }
    None
}

fn json_opt_usize(a: &Value, b: &Value, keys: &[&str]) -> Option<usize> {
    for &k in keys {
        if let Some(v) = a
            .get(k)
            .or_else(|| b.get(k))
            .and_then(Value::as_u64)
            .and_then(|u| usize::try_from(u).ok())
        {
            return Some(v);
        }
    }
    None
}

fn json_req_usize(a: &Value, b: &Value, keys: &[&str]) -> Result<usize> {
    json_opt_usize(a, b, keys)
        .ok_or_else(|| anyhow::anyhow!("missing required integer key(s) {keys:?} in config JSON"))
}

fn json_opt_f32(a: &Value, b: &Value, keys: &[&str]) -> Option<f32> {
    json_opt_f64(a, b, keys).map(|v| v as f32)
}

fn json_opt_f64(a: &Value, b: &Value, keys: &[&str]) -> Option<f64> {
    for &k in keys {
        if let Some(v) = a.get(k).or_else(|| b.get(k)).and_then(Value::as_f64) {
            return Some(v);
        }
    }
    None
}

fn json_opt_bool(a: &Value, b: &Value, keys: &[&str]) -> Option<bool> {
    for &k in keys {
        if let Some(v) = a.get(k).or_else(|| b.get(k)).and_then(Value::as_bool) {
            return Some(v);
        }
    }
    None
}

fn json_opt_usize_vec(a: &Value, b: &Value, keys: &[&str]) -> Vec<usize> {
    for &k in keys {
        if let Some(arr) = a.get(k).or_else(|| b.get(k)).and_then(Value::as_array) {
            return arr
                .iter()
                .filter_map(|v| v.as_u64().and_then(|u| usize::try_from(u).ok()))
                .collect();
        }
    }
    Vec::new()
}
