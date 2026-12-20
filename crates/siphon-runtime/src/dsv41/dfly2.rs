//! Exact DFly-2 zero-KV-cache block-parallel drafter (`AngelSlim/DS-V4.1-Flash-DFly2-B6`,
//! `block_size = 6`) matching `/tmp/ds41_ref/angelspec/{dsv41_mhc.py,dsv41_mla.py,
//! dsv41_attentive_correction.py,dflash.py}`:
//! - Reads target `[28, 32, 36]` shared KV latents + top-512 indices (zero drafter KV cache!)
//! - `mtp_fusion` (`slot0`) injecting target post-final-norm hidden state + anchor embedding
//! - 3 mHC + `DSV41DraftAttention` + MoE layers (128 MXFP4 experts top-6 + BF16 shared expert)
//! - Slot-by-slot `hidden_correction` (SwiGLU) + gated `attentive_correction`!

use std::{fs, path::Path, sync::Arc};

use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use siphon::SamplingParams;

use crate::{
    dsv41::{
        Dsv41Config, Dsv41ScoringFunc,
        cpu::{
            apply_rope_inplace, grouped_wo_a_wo_b, hc_mixes, hc_post, hc_pre, moe_forward_token,
            precompute_rope_inv_freq, rms_norm_f32, silu_f32, sparse_attn_single_token,
        },
        weights::{
            Dsv41AttentionWeights, Dsv41HcWeights, Dsv41LinearWeight, Dsv41ModelWeights,
            Dsv41MoeWeights, SafetensorsShardIndex, synth_attention, synth_bf16, synth_f32,
            synth_f32_near_one, synth_hc, synth_moe,
        },
    },
    host_sampling::{argmax_f32, sample_logits_host},
};

/// Rotary configuration for DFly-2 (matches target's YaRN `compress_rope_theta = 160000`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Dfly2RopeConfig {
    pub theta: f32,
    pub original_seq_len: usize,
    pub factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
}

impl Default for Dfly2RopeConfig {
    fn default() -> Self {
        Self {
            theta: 160_000.0,
            original_seq_len: 65_536,
            factor: 16.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    }
}

/// Configuration for DFly-2's gated `attentive_correction` module.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dfly2AttentiveCorrectionConfig {
    /// Draft layer index whose target context is reused (`-1` = last draft layer).
    pub source_layer: isize,
    pub block_keys: bool,
    /// `"gated"` or `"shared"`.
    pub block_mode: String,
    /// `"hidden_embed"` or `"hidden"`.
    pub block_kv_in: String,
    pub max_block_slots: usize,
}

impl Default for Dfly2AttentiveCorrectionConfig {
    fn default() -> Self {
        Self {
            source_layer: -1,
            block_keys: true,
            block_mode: "gated".to_owned(),
            block_kv_in: "hidden_embed".to_owned(),
            max_block_slots: 16,
        }
    }
}

/// Complete DFly-2 draft model configuration parsed from `dfly2/config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dfly2Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_draft_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub rms_norm_eps: f32,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub scoring_func: Dsv41ScoringFunc,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub swiglu_limit: f32,
    pub block_size: usize,
    pub causal_block: bool,
    pub target_kv_layers: Vec<usize>,
    pub target_index_layers: Vec<usize>,
    pub index_topk: usize,
    pub mask_token_id: u32,
    pub rope: Dfly2RopeConfig,
    /// `"slot0"`, `"slot1"`, `"broadcast"`, or `None`.
    pub mtp_fusion: Option<String>,
    pub hidden_correction_intermediate_size: Option<usize>,
    pub attentive_correction: Option<Dfly2AttentiveCorrectionConfig>,
}

impl Dfly2Config {
    /// Parses a DFly-2 `config.json` string (`dfly_config` + `text_config`).
    #[expect(
        clippy::too_many_lines,
        reason = "parses dfly_config, text_config, YaRN rope, and attentive_correction JSON fields"
    )]
    pub fn from_hf_config_str(json: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(json).context("parsing DFly-2 config JSON")?;
        let text = root.get("text_config").unwrap_or(&root);
        let dfly = root
            .get("dfly_config")
            .ok_or_else(|| anyhow::anyhow!("missing `dfly_config` section in DFly-2 config"))?;

        let u_from = |obj: &Value, key: &str, default: usize| -> usize {
            obj.get(key)
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(default)
        };
        let f_from = |obj: &Value, key: &str, default: f32| -> f32 {
            obj.get(key)
                .and_then(Value::as_f64)
                .map_or(default, |v| v as f32)
        };
        let vec_from = |obj: &Value, key: &str| -> Vec<usize> {
            obj.get(key)
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_u64().and_then(|u| usize::try_from(u).ok()))
                        .collect()
                })
                .unwrap_or_default()
        };

        let target_kv_layers = vec_from(dfly, "target_kv_layers");
        let target_index_layers = vec_from(dfly, "target_index_layers");
        let num_draft_layers =
            target_kv_layers
                .len()
                .max(u_from(text, "num_nextn_predict_layers", 3));
        ensure!(
            num_draft_layers > 0,
            "DFly-2 requires at least 1 draft layer"
        );

        let rope = if let Some(r) = dfly.get("rope") {
            Dfly2RopeConfig {
                theta: f_from(r, "theta", 160_000.0),
                original_seq_len: u_from(r, "original_seq_len", 65_536),
                factor: f_from(r, "factor", 16.0),
                beta_fast: f_from(r, "beta_fast", 32.0),
                beta_slow: f_from(r, "beta_slow", 1.0),
            }
        } else {
            Dfly2RopeConfig::default()
        };

        let mtp_fusion = dfly
            .get("mtp_fusion")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let hidden_correction_intermediate_size = dfly
            .get("hidden_correction")
            .and_then(|hc| hc.get("intermediate_size"))
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok());
        let attentive_correction = dfly.get("attentive_correction").and_then(|ac| {
            ac.as_object().map(|obj| Dfly2AttentiveCorrectionConfig {
                source_layer: obj
                    .get("source_layer")
                    .and_then(Value::as_i64)
                    .map_or(-1, |v| v as isize),
                block_keys: obj
                    .get("block_keys")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                block_mode: obj
                    .get("block_mode")
                    .and_then(Value::as_str)
                    .unwrap_or("gated")
                    .to_owned(),
                block_kv_in: obj
                    .get("block_kv_in")
                    .and_then(Value::as_str)
                    .unwrap_or("hidden_embed")
                    .to_owned(),
                max_block_slots: obj
                    .get("max_block_slots")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(16),
            })
        });

        let scoring_str = text
            .get("scoring_func")
            .and_then(Value::as_str)
            .unwrap_or("sqrtsoftplus");

        Ok(Self {
            vocab_size: u_from(text, "vocab_size", 129_280),
            hidden_size: u_from(text, "hidden_size", 5120),
            moe_intermediate_size: u_from(text, "moe_intermediate_size", 2304),
            num_draft_layers,
            num_attention_heads: u_from(text, "num_attention_heads", 64),
            head_dim: u_from(text, "head_dim", 512),
            qk_rope_head_dim: u_from(text, "qk_rope_head_dim", 64),
            q_lora_rank: u_from(text, "q_lora_rank", 1280),
            o_lora_rank: u_from(text, "o_lora_rank", 1024),
            o_groups: u_from(text, "o_groups", 8),
            rms_norm_eps: f_from(text, "rms_norm_eps", 1e-20),
            hc_mult: u_from(text, "hc_mult", 4),
            hc_sinkhorn_iters: u_from(text, "hc_sinkhorn_iters", 20),
            hc_eps: f_from(text, "hc_eps", 1e-6),
            // DFly-2 checkpoint ships 128 routed experts per draft layer by default.
            n_routed_experts: u_from(dfly, "n_routed_experts", 128),
            num_experts_per_tok: u_from(text, "num_experts_per_tok", 6),
            scoring_func: Dsv41ScoringFunc::parse(scoring_str)?,
            norm_topk_prob: text
                .get("norm_topk_prob")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            routed_scaling_factor: f_from(text, "routed_scaling_factor", 1.5),
            swiglu_limit: f_from(text, "swiglu_limit", 10.0),
            block_size: u_from(dfly, "block_size", 6),
            causal_block: dfly
                .get("causal_block")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            target_kv_layers,
            target_index_layers,
            index_topk: u_from(dfly, "index_topk", 512),
            mask_token_id: dfly
                .get("mask_token_id")
                .and_then(Value::as_u64)
                .map_or(128_799, |v| v as u32),
            rope,
            mtp_fusion,
            hidden_correction_intermediate_size,
            attentive_correction,
        })
    }

    /// Loads `config.json` from a DFly-2 directory.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_hf_config_str(&text)
    }

    /// Builds a matching synthetic DFly-2 config paired with a target [`Dsv41Config`].
    #[must_use]
    pub fn synthetic_for_target(target: &Dsv41Config, target_layers: Vec<usize>) -> Self {
        Self {
            vocab_size: target.vocab_size,
            hidden_size: target.hidden_size,
            moe_intermediate_size: target.moe_intermediate_size,
            num_draft_layers: target_layers.len(),
            num_attention_heads: target.num_attention_heads,
            head_dim: target.head_dim,
            qk_rope_head_dim: target.qk_rope_head_dim,
            q_lora_rank: target.q_lora_rank,
            o_lora_rank: target.o_lora_rank,
            o_groups: target.o_groups,
            rms_norm_eps: target.rms_norm_eps,
            hc_mult: target.hc_mult,
            hc_sinkhorn_iters: target.hc_sinkhorn_iters,
            hc_eps: target.hc_eps,
            n_routed_experts: target.dspark_n_routed_experts.max(4),
            num_experts_per_tok: target.num_experts_per_tok,
            scoring_func: target.scoring_func,
            norm_topk_prob: target.norm_topk_prob,
            routed_scaling_factor: target.routed_scaling_factor,
            swiglu_limit: target.swiglu_limit,
            block_size: 6,
            causal_block: false,
            target_kv_layers: target_layers.clone(),
            target_index_layers: target_layers,
            index_topk: target.index_topk,
            mask_token_id: target.dspark_noise_token_id,
            rope: Dfly2RopeConfig {
                theta: target.compress_rope_theta,
                original_seq_len: target.rope_scaling.original_max_position_embeddings,
                factor: target.rope_scaling.factor,
                beta_fast: target.rope_scaling.beta_fast,
                beta_slow: target.rope_scaling.beta_slow,
            },
            mtp_fusion: Some("slot0".to_owned()),
            hidden_correction_intermediate_size: Some(target.hidden_size),
            attentive_correction: Some(Dfly2AttentiveCorrectionConfig::default()),
        }
    }
}

// ---------------------------------------------------------------------------
// DFly-2 Weight Structures & Loader
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Dfly2MtpFusionWeights {
    pub mode: String,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub eh_proj: Dsv41LinearWeight,
    pub gate: Vec<f32>,
    pub mask_gate: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct Dfly2LayerWeights {
    pub attn_norm: Vec<f32>,
    pub attn: Dsv41AttentionWeights,
    pub ffn_norm: Vec<f32>,
    pub ffn: Dsv41MoeWeights,
    pub hc_attn: Dsv41HcWeights,
    pub hc_ffn: Dsv41HcWeights,
}

#[derive(Debug, Clone)]
pub struct Dfly2AttentiveCorrectionWeights {
    pub cfg: Dfly2AttentiveCorrectionConfig,
    pub q_in: Dsv41LinearWeight,
    pub q_norm: Vec<f32>,
    pub wq_b: Dsv41LinearWeight,
    pub attn_sink: Vec<f32>,
    pub wo_a: Dsv41LinearWeight,
    pub wo_b: Dsv41LinearWeight,
    pub kv_in: Option<Dsv41LinearWeight>,
    pub kv_norm: Option<Vec<f32>>,
    pub block_sink: Option<Vec<f32>>,
    /// `[num_heads * max_block_slots]`.
    pub block_rel_bias: Option<Vec<f32>>,
    pub block_gate: Option<Dsv41LinearWeight>,
    /// `[num_heads * max_block_slots]`.
    pub block_gate_bias: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct Dfly2HiddenCorrectionWeights {
    pub hidden_norm: Vec<f32>,
    pub embed_norm: Vec<f32>,
    pub gate_proj: Dsv41LinearWeight,
    pub up_proj: Dsv41LinearWeight,
    pub down_proj: Dsv41LinearWeight,
    pub attention: Option<Dfly2AttentiveCorrectionWeights>,
}

/// Complete DFly-2 drafter weights (shares target `embed` & `head`).
#[derive(Debug, Clone)]
pub struct Dfly2Weights {
    pub config: Dfly2Config,
    pub mtp_fusion: Option<Dfly2MtpFusionWeights>,
    pub layers: Vec<Dfly2LayerWeights>,
    pub final_norm: Vec<f32>,
    pub hidden_correction: Option<Dfly2HiddenCorrectionWeights>,
}

impl Dfly2Weights {
    pub(crate) fn open_streaming_reader(
        dir: &Path,
    ) -> Result<(Dfly2Config, SafetensorsShardIndex)> {
        let mut config = Dfly2Config::from_dir(dir)?;
        let reader = SafetensorsShardIndex::open(dir)?;
        let mut max_exp: Option<usize> = None;
        for name in reader.tensors.keys() {
            if let Some(rest) = name.strip_prefix("model.layers.0.ffn.experts.")
                && let Some(dot) = rest.find('.')
                && let Ok(e) = rest[..dot].parse::<usize>()
            {
                max_exp = Some(max_exp.map_or(e, |m| m.max(e)));
            }
        }
        if let Some(m) = max_exp {
            config.n_routed_experts = m + 1;
        }
        Ok((config, reader))
    }

    pub(crate) fn load_mtp_fusion_from_reader(
        config: &Dfly2Config,
        reader: &mut SafetensorsShardIndex,
    ) -> Result<Option<Dfly2MtpFusionWeights>> {
        let Some(ref mode) = config.mtp_fusion else {
            return Ok(None);
        };
        let p = "model.mtp_fusion";
        Ok(Some(Dfly2MtpFusionWeights {
            mode: mode.clone(),
            enorm: reader.load_f32_vec(&format!("{p}.enorm.weight"))?,
            hnorm: reader.load_f32_vec(&format!("{p}.hnorm.weight"))?,
            eh_proj: reader.load_linear(&format!("{p}.eh_proj"))?,
            gate: reader.load_f32_vec(&format!("{p}.gate"))?,
            mask_gate: if reader.contains(&format!("{p}.mask_gate")) {
                Some(reader.load_f32_vec(&format!("{p}.mask_gate"))?)
            } else {
                None
            },
        }))
    }

    pub(crate) fn load_single_layer_from_reader(
        config: &Dfly2Config,
        reader: &mut SafetensorsShardIndex,
        l: usize,
    ) -> Result<Dfly2LayerWeights> {
        let p = format!("model.layers.{l}");
        Ok(Dfly2LayerWeights {
            attn_norm: reader.load_f32_vec(&format!("{p}.attn_norm.weight"))?,
            attn: reader.load_attention_core(&format!("{p}.attn"))?,
            ffn_norm: reader.load_f32_vec(&format!("{p}.ffn_norm.weight"))?,
            ffn: reader.load_moe(
                &format!("{p}.ffn"),
                config.n_routed_experts,
                config.hidden_size,
                config.moe_intermediate_size,
                None,
                true,
            )?,
            hc_attn: reader.load_hc(&format!("{p}.hc_attn"))?,
            hc_ffn: reader.load_hc(&format!("{p}.hc_ffn"))?,
        })
    }

    pub(crate) fn load_hidden_correction_from_reader(
        config: &Dfly2Config,
        reader: &mut SafetensorsShardIndex,
    ) -> Result<Option<Dfly2HiddenCorrectionWeights>> {
        if !(config.hidden_correction_intermediate_size.is_some()
            && reader.contains("model.hidden_correction.gate_proj.weight"))
        {
            return Ok(None);
        }
        let hp = "model.hidden_correction";
        let attention = if let Some(ref ac_cfg) = config.attentive_correction {
            let ap = format!("{hp}.attention");
            let gated = ac_cfg.block_keys && ac_cfg.block_mode == "gated";
            Some(Dfly2AttentiveCorrectionWeights {
                cfg: ac_cfg.clone(),
                q_in: reader.load_linear(&format!("{ap}.q_in"))?,
                q_norm: reader.load_f32_vec(&format!("{ap}.q_norm.weight"))?,
                wq_b: reader.load_linear(&format!("{ap}.wq_b"))?,
                attn_sink: reader.load_f32_vec(&format!("{ap}.attn_sink"))?,
                wo_a: reader.load_linear(&format!("{ap}.wo_a"))?,
                wo_b: reader.load_linear(&format!("{ap}.wo_b"))?,
                kv_in: if ac_cfg.block_keys {
                    Some(reader.load_linear(&format!("{ap}.kv_in"))?)
                } else {
                    None
                },
                kv_norm: if ac_cfg.block_keys {
                    Some(reader.load_f32_vec(&format!("{ap}.kv_norm.weight"))?)
                } else {
                    None
                },
                block_sink: if gated {
                    Some(reader.load_f32_vec(&format!("{ap}.block_sink"))?)
                } else {
                    None
                },
                block_rel_bias: if gated {
                    Some(reader.load_f32_vec(&format!("{ap}.block_rel_bias"))?)
                } else {
                    None
                },
                block_gate: if gated {
                    Some(reader.load_linear(&format!("{ap}.block_gate"))?)
                } else {
                    None
                },
                block_gate_bias: if gated {
                    Some(reader.load_f32_vec(&format!("{ap}.block_gate_bias"))?)
                } else {
                    None
                },
            })
        } else {
            None
        };
        Ok(Some(Dfly2HiddenCorrectionWeights {
            hidden_norm: reader.load_f32_vec(&format!("{hp}.hidden_norm.weight"))?,
            embed_norm: reader.load_f32_vec(&format!("{hp}.embed_norm.weight"))?,
            gate_proj: reader.load_linear(&format!("{hp}.gate_proj"))?,
            up_proj: reader.load_linear(&format!("{hp}.up_proj"))?,
            down_proj: reader.load_linear(&format!("{hp}.down_proj"))?,
            attention,
        }))
    }

    /// Loads a DFly-2 checkpoint directory (`AngelSlim/DS-V4.1-Flash-DFly2-B6`).
    pub fn load_dir(dir: &Path) -> Result<Self> {
        let (config, mut reader) = Self::open_streaming_reader(dir)?;
        let mtp_fusion = Self::load_mtp_fusion_from_reader(&config, &mut reader)?;
        let mut layers = Vec::with_capacity(config.num_draft_layers);
        for l in 0..config.num_draft_layers {
            layers.push(Self::load_single_layer_from_reader(
                &config,
                &mut reader,
                l,
            )?);
        }
        let final_norm = reader.load_f32_vec("model.final_norm.weight")?;
        let hidden_correction = Self::load_hidden_correction_from_reader(&config, &mut reader)?;

        Ok(Self {
            config,
            mtp_fusion,
            layers,
            final_norm,
            hidden_correction,
        })
    }

    /// Synthesizes deterministic DFly-2 weights for unit & speculative-equivalence tests.
    #[must_use]
    pub fn new_synthetic(cfg: &Dfly2Config, seed: u64) -> Self {
        let mut rng = seed.wrapping_add(0xbf58_476d_1ce4_e5b9);
        let d = cfg.hidden_size;
        let mi = cfg.moe_intermediate_size;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let qr = cfg.q_lora_rank;
        let or = cfg.o_lora_rank;
        let og = cfg.o_groups;
        let hc = cfg.hc_mult;
        let mix_hc = (2 + hc) * hc;

        let mtp_fusion = cfg.mtp_fusion.as_ref().map(|mode| Dfly2MtpFusionWeights {
            mode: mode.clone(),
            enorm: synth_f32_near_one(&mut rng, d),
            hnorm: synth_f32_near_one(&mut rng, d),
            eh_proj: synth_bf16(&mut rng, d, 2 * d, 0.25),
            gate: synth_f32(&mut rng, d, 0.3),
            mask_gate: (mode == "broadcast").then(|| synth_f32(&mut rng, d, 0.2)),
        });

        let mut layers = Vec::with_capacity(cfg.num_draft_layers);
        for _ in 0..cfg.num_draft_layers {
            layers.push(Dfly2LayerWeights {
                attn_norm: synth_f32_near_one(&mut rng, d),
                attn: synth_attention(&mut rng, d, nh, hd, qr, or, og),
                ffn_norm: synth_f32_near_one(&mut rng, d),
                ffn: synth_moe(&mut rng, cfg.n_routed_experts, d, mi),
                hc_attn: synth_hc(&mut rng, mix_hc, hc * d),
                hc_ffn: synth_hc(&mut rng, mix_hc, hc * d),
            });
        }

        let final_norm = synth_f32_near_one(&mut rng, d);

        let hidden_correction = cfg.hidden_correction_intermediate_size.map(|hc_inter| {
            let attention = cfg.attentive_correction.as_ref().map(|ac_cfg| {
                let gated = ac_cfg.block_keys && ac_cfg.block_mode == "gated";
                let kv_in_dim = if ac_cfg.block_kv_in == "hidden_embed" {
                    2 * d
                } else {
                    d
                };
                Dfly2AttentiveCorrectionWeights {
                    cfg: ac_cfg.clone(),
                    q_in: synth_bf16(&mut rng, qr, 2 * d, 0.25),
                    q_norm: synth_f32_near_one(&mut rng, qr),
                    wq_b: synth_bf16(&mut rng, nh * hd, qr, 0.25),
                    attn_sink: synth_f32(&mut rng, nh, 0.4),
                    wo_a: synth_bf16(&mut rng, og * or, (nh * hd) / og, 0.25),
                    wo_b: synth_bf16(&mut rng, d, og * or, 0.2),
                    kv_in: ac_cfg
                        .block_keys
                        .then(|| synth_bf16(&mut rng, hd, kv_in_dim, 0.25)),
                    kv_norm: ac_cfg.block_keys.then(|| synth_f32_near_one(&mut rng, hd)),
                    block_sink: gated.then(|| synth_f32(&mut rng, nh, 0.4)),
                    block_rel_bias: gated
                        .then(|| synth_f32(&mut rng, nh * ac_cfg.max_block_slots, 0.2)),
                    block_gate: gated.then(|| synth_bf16(&mut rng, nh, 2 * d, 0.2)),
                    block_gate_bias: gated
                        .then(|| synth_f32(&mut rng, nh * ac_cfg.max_block_slots, 0.2)),
                }
            });
            Dfly2HiddenCorrectionWeights {
                hidden_norm: synth_f32_near_one(&mut rng, d),
                embed_norm: synth_f32_near_one(&mut rng, d),
                gate_proj: synth_bf16(&mut rng, hc_inter, 2 * d, 0.2),
                up_proj: synth_bf16(&mut rng, hc_inter, 2 * d, 0.2),
                down_proj: synth_bf16(&mut rng, d, hc_inter, 0.2),
                attention,
            }
        });

        Self {
            config: cfg.clone(),
            mtp_fusion,
            layers,
            final_norm,
            hidden_correction,
        }
    }
}

// ---------------------------------------------------------------------------
// DFly-2 Drafter Runtime (Zero Drafter KV Cache!)
// ---------------------------------------------------------------------------

/// Shared target KV latents for one DFly-2 draft layer (`window_kv ++ selected_compress_kv`).
#[derive(Debug, Clone)]
pub struct Dfly2TargetLayerContext {
    /// Flat `[num_keys * head_dim]` post-RoPE target latents.
    pub keys: Vec<f32>,
    pub num_keys: usize,
    pub head_dim: usize,
}

/// Output of one DFly-2 draft round (`block_size - 1` draft tokens + their logits).
#[derive(Debug, Clone)]
pub struct Dfly2DraftOutput {
    pub tokens: Vec<u32>,
    pub logits: Vec<Vec<f32>>,
}

/// Zero-KV-cache DFly-2 drafter sharing target `embed` and `head`.
pub struct Dfly2Drafter {
    target_weights: Arc<Dsv41ModelWeights>,
    weights: Dfly2Weights,
    inv_freq: Vec<f32>,
}

impl Dfly2Drafter {
    /// Constructs a [`Dfly2Drafter`] paired with `target_weights` (for shared `embed` & `head`).
    pub fn new(target_weights: Arc<Dsv41ModelWeights>, weights: Dfly2Weights) -> Result<Self> {
        ensure!(
            target_weights.embed.is_some() && target_weights.head.is_some(),
            "Dfly2Drafter requires target embed & head weights"
        );
        ensure!(
            weights.config.block_size >= 2,
            "DFly-2 block_size ({}) must be >= 2",
            weights.config.block_size
        );
        let r = weights.config.rope;
        let inv_freq = precompute_rope_inv_freq(
            weights.config.qk_rope_head_dim,
            r.theta,
            r.original_seq_len,
            r.factor,
            r.beta_fast,
            r.beta_slow,
        );
        Ok(Self {
            target_weights,
            weights,
            inv_freq,
        })
    }

    #[must_use]
    pub const fn config(&self) -> &Dfly2Config {
        &self.weights.config
    }

    #[must_use]
    pub const fn weights(&self) -> &Dfly2Weights {
        &self.weights
    }

    /// Drafts `block_size - 1` tokens in one forward pass with **zero drafter KV cache**.
    ///
    /// - `anchor_tok`: last emitted token (placed at block slot `0`, position `anchor_pos`).
    /// - `target_last_hidden`: target post-`final_norm` hidden state from `anchor_pos - 1`.
    /// - `target_contexts`: one [`Dfly2TargetLayerContext`] per DFly-2 draft layer.
    #[expect(
        clippy::too_many_lines,
        reason = "runs mtp_fusion, 3 mHC+CSA2+MoE layers reading target KV, and slot-by-slot hidden_correction + gated attentive_correction"
    )]
    pub fn draft_block(
        &self,
        anchor_tok: u32,
        target_last_hidden: &[f32],
        target_contexts: &[Dfly2TargetLayerContext],
        anchor_pos: usize,
        temperature: f32,
        rng: &mut u64,
    ) -> Result<Dfly2DraftOutput> {
        let cfg = &self.weights.config;
        ensure!(
            target_contexts.len() == self.weights.layers.len(),
            "target_contexts len ({}) != num_draft_layers ({})",
            target_contexts.len(),
            self.weights.layers.len()
        );
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let qr_dim = cfg.q_lora_rank;
        let hc = cfg.hc_mult;
        let bsz = cfg.block_size;
        let scale = 1.0 / (hd as f32).sqrt();

        let embed = self.target_weights.embed.as_ref().expect("embed");
        let head = self.target_weights.head.as_ref().expect("head");

        // 1. Embed [anchor_tok, mask, mask, ...] -> [bsz, d].
        let mut draft_hidden = vec![0.0f32; bsz * d];
        for s in 0..bsz {
            let tok = if s == 0 {
                anchor_tok
            } else {
                cfg.mask_token_id
            };
            embed.embed_row(tok as usize, &mut draft_hidden[s * d..(s + 1) * d])?;
        }

        // 2. Apply MTPFusion (slot0 / slot1 / broadcast) using target's post-final_norm hidden.
        if let Some(ref mf) = self.weights.mtp_fusion {
            ensure!(
                target_last_hidden.len() == d,
                "target_last_hidden len ({}) != hidden_size ({d})",
                target_last_hidden.len()
            );
            let mut e_norm = vec![0.0f32; d];
            let mut h_norm = vec![0.0f32; d];
            rms_norm_f32(
                &draft_hidden[0..d],
                &mf.enorm,
                cfg.rms_norm_eps,
                &mut e_norm,
            );
            rms_norm_f32(target_last_hidden, &mf.hnorm, cfg.rms_norm_eps, &mut h_norm);
            let mut cat = Vec::with_capacity(2 * d);
            cat.extend_from_slice(&e_norm);
            cat.extend_from_slice(&h_norm);
            let fused = mf.eh_proj.matvec_vec(&cat);
            match mf.mode.as_str() {
                "slot0" => {
                    for j in 0..d {
                        draft_hidden[j] += mf.gate[j] * fused[j];
                    }
                }
                "slot1" if bsz > 1 => {
                    for j in 0..d {
                        draft_hidden[d + j] += mf.gate[j] * fused[j];
                    }
                }
                "broadcast" => {
                    for j in 0..d {
                        draft_hidden[j] += mf.gate[j] * fused[j];
                    }
                    if let Some(ref mg) = mf.mask_gate {
                        for s in 1..bsz {
                            for j in 0..d {
                                draft_hidden[s * d + j] += mg[j] * fused[j];
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // 3. Expand to hc_mult equal copies; collapsed starts as draft_hidden.
        let mut h = vec![0.0f32; bsz * hc * d];
        for s in 0..bsz {
            let src = &draft_hidden[s * d..(s + 1) * d];
            for c in 0..hc {
                h[(s * hc + c) * d..(s * hc + c + 1) * d].copy_from_slice(src);
            }
        }
        let mut collapsed = draft_hidden;
        let mut h_next = vec![0.0f32; bsz * hc * d];
        let mut x_in = vec![0.0f32; bsz * d];
        let mut q_all = vec![0.0f32; bsz * nh * hd];
        let mut draft_latents = vec![0.0f32; bsz * hd];
        let mut attn_o = vec![0.0f32; nh * hd];
        let mut sub_out = vec![0.0f32; d];
        let mut norm_tmp = vec![0.0f32; d];

        // 4. Draft transformer stack: mHC + DSV41DraftAttention + MoE.
        for (l_idx, layer) in self.weights.layers.iter().enumerate() {
            let ctx = &target_contexts[l_idx];
            let mut attn_pres = vec![0.0f32; bsz * hc];
            let mut attn_posts = vec![0.0f32; bsz * hc];
            let mut attn_combs = vec![0.0f32; bsz * hc * hc];
            let mut qr_raw = vec![0.0f32; qr_dim];
            let mut qr = vec![0.0f32; qr_dim];
            let mut dkv_raw = vec![0.0f32; hd];

            for s in 0..bsz {
                let pos = anchor_pos + s;
                let hs = &h[s * hc * d..(s + 1) * hc * d];
                let (ap, apo, ac) = hc_mixes(
                    hs,
                    hc,
                    &layer.hc_attn,
                    cfg.hc_sinkhorn_iters,
                    cfg.hc_eps,
                    cfg.rms_norm_eps,
                );
                attn_pres[s * hc..(s + 1) * hc].copy_from_slice(&ap);
                attn_posts[s * hc..(s + 1) * hc].copy_from_slice(&apo);
                attn_combs[s * hc * hc..(s + 1) * hc * hc].copy_from_slice(&ac);

                let xs = &mut x_in[s * d..(s + 1) * d];
                rms_norm_f32(
                    &collapsed[s * d..(s + 1) * d],
                    &layer.attn_norm,
                    cfg.rms_norm_eps,
                    xs,
                );

                layer.attn.wq_a.matvec(xs, &mut qr_raw);
                rms_norm_f32(&qr_raw, &layer.attn.q_norm, cfg.rms_norm_eps, &mut qr);
                let qs = &mut q_all[s * nh * hd..(s + 1) * nh * hd];
                layer.attn.wq_b.matvec(&qr, qs);
                for head_i in 0..nh {
                    apply_rope_inplace(
                        &mut qs[head_i * hd..(head_i + 1) * hd],
                        &self.inv_freq,
                        pos,
                        false,
                    );
                }

                layer.attn.wkv.matvec(xs, &mut dkv_raw);
                let dl = &mut draft_latents[s * hd..(s + 1) * hd];
                rms_norm_f32(&dkv_raw, &layer.attn.kv_norm, cfg.rms_norm_eps, dl);
                apply_rope_inplace(dl, &self.inv_freq, pos, false);
            }

            let mut key_slices: Vec<&[f32]> = Vec::with_capacity(ctx.num_keys + bsz);
            for ki in 0..ctx.num_keys {
                key_slices.push(&ctx.keys[ki * hd..(ki + 1) * hd]);
            }
            for s in 0..bsz {
                key_slices.push(&draft_latents[s * hd..(s + 1) * hd]);
            }

            for s in 0..bsz {
                let pos = anchor_pos + s;
                let active_keys = if cfg.causal_block {
                    &key_slices[..=(ctx.num_keys + s)]
                } else {
                    &key_slices[..]
                };
                sparse_attn_single_token(
                    &q_all[s * nh * hd..(s + 1) * nh * hd],
                    nh,
                    hd,
                    active_keys,
                    &layer.attn.attn_sink,
                    scale,
                    &mut attn_o,
                );
                grouped_wo_a_wo_b(
                    &mut attn_o,
                    nh,
                    hd,
                    &self.inv_freq,
                    pos,
                    cfg.o_groups,
                    cfg.o_lora_rank,
                    &layer.attn.wo_a,
                    &layer.attn.wo_b,
                    &mut sub_out,
                );
                hc_post(
                    &sub_out,
                    &h[s * hc * d..(s + 1) * hc * d],
                    &attn_posts[s * hc..(s + 1) * hc],
                    &attn_combs[s * hc * hc..(s + 1) * hc * hc],
                    hc,
                    d,
                    &mut h_next[s * hc * d..(s + 1) * hc * d],
                );
            }
            std::mem::swap(&mut h, &mut h_next);

            // FFN/MoE sub-block.
            for s in 0..bsz {
                let hs = &h[s * hc * d..(s + 1) * hc * d];
                let (fp, fpo, fc) = hc_mixes(
                    hs,
                    hc,
                    &layer.hc_ffn,
                    cfg.hc_sinkhorn_iters,
                    cfg.hc_eps,
                    cfg.rms_norm_eps,
                );
                hc_pre(hs, &attn_pres[s * hc..(s + 1) * hc], hc, d, &mut norm_tmp);
                let xs = &mut x_in[s * d..(s + 1) * d];
                rms_norm_f32(&norm_tmp, &layer.ffn_norm, cfg.rms_norm_eps, xs);
                moe_forward_token(
                    xs,
                    &layer.ffn,
                    cfg.num_experts_per_tok,
                    cfg.scoring_func,
                    1.0,
                    cfg.norm_topk_prob,
                    cfg.routed_scaling_factor,
                    cfg.swiglu_limit,
                    &mut sub_out,
                );
                let dst = &mut h_next[s * hc * d..(s + 1) * hc * d];
                hc_post(&sub_out, hs, &fpo, &fc, hc, d, dst);
                hc_pre(dst, &fp, hc, d, &mut collapsed[s * d..(s + 1) * d]);
            }
            std::mem::swap(&mut h, &mut h_next);
        }

        // 5. Final RMSNorm -> [bsz, d].
        let mut hidden = vec![0.0f32; bsz * d];
        for s in 0..bsz {
            rms_norm_f32(
                &collapsed[s * d..(s + 1) * d],
                &self.weights.final_norm,
                cfg.rms_norm_eps,
                &mut hidden[s * d..(s + 1) * d],
            );
        }

        // 6. Slot-by-slot hidden_correction + gated attentive_correction + LM head sampling.
        let n_draft = bsz - 1;
        let vocab = cfg.vocab_size;
        let sampling = SamplingParams {
            temperature,
            ..SamplingParams::default()
        };
        let mut tokens = Vec::with_capacity(n_draft);
        let mut logits_out = Vec::with_capacity(n_draft);

        let mut prev_tok = anchor_tok;
        let mut block_keys_buf: Vec<Vec<f32>> = Vec::with_capacity(n_draft);
        let mut prev_embed = vec![0.0f32; d];
        let mut h_norm_buf = vec![0.0f32; d];
        let mut e_norm_buf = vec![0.0f32; d];

        for s in 0..n_draft {
            let slot_pos = anchor_pos + 1 + s;
            let base_h = &hidden[(s + 1) * d..(s + 2) * d];
            let mut h_corr = base_h.to_vec();

            if let Some(ref hc_mod) = self.weights.hidden_correction {
                embed.embed_row(prev_tok as usize, &mut prev_embed)?;
                rms_norm_f32(
                    base_h,
                    &hc_mod.hidden_norm,
                    cfg.rms_norm_eps,
                    &mut h_norm_buf,
                );
                rms_norm_f32(
                    &prev_embed,
                    &hc_mod.embed_norm,
                    cfg.rms_norm_eps,
                    &mut e_norm_buf,
                );
                let mut inputs = Vec::with_capacity(2 * d);
                inputs.extend_from_slice(&h_norm_buf);
                inputs.extend_from_slice(&e_norm_buf);

                let gate_v = hc_mod.gate_proj.matvec_vec(&inputs);
                let up_v = hc_mod.up_proj.matvec_vec(&inputs);
                let act: Vec<f32> = gate_v
                    .iter()
                    .zip(&up_v)
                    .map(|(&gv, &uv)| silu_f32(gv) * uv)
                    .collect();
                let mut delta = hc_mod.down_proj.matvec_vec(&act);

                if let Some(ref ac) = hc_mod.attention {
                    let src_idx = if ac.cfg.source_layer < 0 {
                        (self.weights.layers.len().cast_signed() + ac.cfg.source_layer)
                            .cast_unsigned()
                    } else {
                        ac.cfg.source_layer.cast_unsigned()
                    };
                    let ctx = &target_contexts[src_idx];

                    let qr_raw = ac.q_in.matvec_vec(&inputs);
                    let mut qr = vec![0.0f32; qr_dim];
                    rms_norm_f32(&qr_raw, &ac.q_norm, cfg.rms_norm_eps, &mut qr);
                    let mut q_vec = ac.wq_b.matvec_vec(&qr);
                    for head_i in 0..nh {
                        apply_rope_inplace(
                            &mut q_vec[head_i * hd..(head_i + 1) * hd],
                            &self.inv_freq,
                            slot_pos,
                            false,
                        );
                    }

                    let gated = ac.cfg.block_keys && ac.cfg.block_mode == "gated";
                    if ac.cfg.block_keys {
                        let kv_in = ac.kv_in.as_ref().expect("kv_in");
                        let kv_norm = ac.kv_norm.as_ref().expect("kv_norm");
                        let bk_src = if ac.cfg.block_kv_in == "hidden_embed" {
                            inputs.as_slice()
                        } else {
                            h_norm_buf.as_slice()
                        };
                        let bk_raw = kv_in.matvec_vec(bk_src);
                        let mut bk = vec![0.0f32; hd];
                        rms_norm_f32(&bk_raw, kv_norm, cfg.rms_norm_eps, &mut bk);
                        apply_rope_inplace(&mut bk, &self.inv_freq, slot_pos, false);
                        block_keys_buf.push(bk);
                    }

                    let mut key_slices: Vec<&[f32]> =
                        Vec::with_capacity(ctx.num_keys + block_keys_buf.len());
                    for ki in 0..ctx.num_keys {
                        key_slices.push(&ctx.keys[ki * hd..(ki + 1) * hd]);
                    }
                    if ac.cfg.block_keys && !gated {
                        for bk in &block_keys_buf {
                            key_slices.push(bk.as_slice());
                        }
                    }

                    let mut read = vec![0.0f32; nh * hd];
                    sparse_attn_single_token(
                        &q_vec,
                        nh,
                        hd,
                        &key_slices,
                        &ac.attn_sink,
                        scale,
                        &mut read,
                    );

                    if gated {
                        let block_sink = ac.block_sink.as_ref().expect("block_sink");
                        let rel_bias = ac.block_rel_bias.as_ref().expect("block_rel_bias");
                        let block_gate = ac.block_gate.as_ref().expect("block_gate");
                        let gate_bias = ac.block_gate_bias.as_ref().expect("block_gate_bias");
                        let max_slots = ac.cfg.max_block_slots;
                        let gate_lin = block_gate.matvec_vec(&inputs);

                        let n_bk = block_keys_buf.len();
                        let mut b_scores = vec![0.0f32; n_bk];
                        for head_i in 0..nh {
                            let qh = &q_vec[head_i * hd..(head_i + 1) * hd];
                            let mut max_sc = block_sink[head_i];
                            for (k_idx, bk) in block_keys_buf.iter().enumerate() {
                                let back = s - k_idx;
                                let mut dot = 0.0f32;
                                for (&qv, &kv) in qh.iter().zip(bk) {
                                    dot = qv.mul_add(kv, dot);
                                }
                                let sc = dot * scale + rel_bias[head_i * max_slots + back];
                                b_scores[k_idx] = sc;
                                if sc > max_sc {
                                    max_sc = sc;
                                }
                            }
                            let mut sum_exp = (block_sink[head_i] - max_sc).exp();
                            let mut bread = vec![0.0f32; hd];
                            for (k_idx, bk) in block_keys_buf.iter().enumerate() {
                                let wt = (b_scores[k_idx] - max_sc).exp();
                                sum_exp += wt;
                                for (bd, &kv) in bread.iter_mut().zip(bk) {
                                    *bd = wt.mul_add(kv, *bd);
                                }
                            }
                            let inv = 1.0 / sum_exp;
                            let g_val =
                                (gate_lin[head_i] + gate_bias[head_i * max_slots + s]).tanh();
                            let dst = &mut read[head_i * hd..(head_i + 1) * hd];
                            for j in 0..hd {
                                dst[j] += (bread[j] * inv) * g_val;
                            }
                        }
                    }

                    let mut ac_out = vec![0.0f32; d];
                    grouped_wo_a_wo_b(
                        &mut read,
                        nh,
                        hd,
                        &self.inv_freq,
                        slot_pos,
                        cfg.o_groups,
                        cfg.o_lora_rank,
                        &ac.wo_a,
                        &ac.wo_b,
                        &mut ac_out,
                    );
                    for (dv, &av) in delta.iter_mut().zip(&ac_out) {
                        *dv += av;
                    }
                }

                for (hv, &dv) in h_corr.iter_mut().zip(&delta) {
                    *hv += dv;
                }
            }

            let mut slot_logits = vec![0.0f32; vocab];
            head.matvec(&h_corr, &mut slot_logits);
            let tok = if temperature <= 0.0 {
                argmax_f32(&slot_logits)
            } else {
                sample_logits_host(&slot_logits, &sampling, rng)
            };
            tokens.push(tok);
            logits_out.push(slot_logits);
            prev_tok = tok;
        }

        Ok(Dfly2DraftOutput {
            tokens,
            logits: logits_out,
        })
    }
}
