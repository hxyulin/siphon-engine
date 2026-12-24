//! Drafter quantization evaluators for DFly-2 and built-in DSpark.

use std::{path::Path, sync::Arc};

use anyhow::{Result, bail, ensure};

use super::{
    quant_sim::{quantize_expert_slab_on_the_fly, simulate_linear_int8_per_row},
    ref_logits::exact_kl_and_top_hits,
};
use crate::dsv41_pack::{
    AutoAbsVqQuantizer, DFLY2_DEFAULT_FP8_MIN_NUMEL, quantize_bf16_to_fp8_b32_ue8m0,
};
use siphon_runtime::{
    absvq::MoeMatrixFormat,
    dsv41::{
        Dsv41Config,
        dfly2::{Dfly2Drafter, Dfly2TargetLayerContext, Dfly2Weights},
        dspark::DSparkDrafter,
        weights::{Dsv41ExpertWeight, Dsv41LinearWeight, Dsv41ModelWeights, SafetensorsShardIndex},
    },
};

// ---------------------------------------------------------------------------
// Drafter Quantization Evaluator (DFly-2 & DSpark)
// ---------------------------------------------------------------------------

/// DFly-2 quantization variants supported by [`eval_dfly2_quant_in_memory`] and
/// [`eval_dfly2_quant_dirs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dfly2QuantEvalVariant {
    /// Dense BF16 linears -> FP8-B32 UE8M0 (`pack_dfly2_dir(..., false)`).
    Fp8DenseOnly,
    /// Dense BF16 linears -> FP8-B32 UE8M0 AND routed experts -> `AbsVq4d256` (`pack_dfly2_dir(..., true)`).
    Fp8DenseAndAbsVq4d256Experts,
    /// Routed experts -> `AbsVq4d256` only (dense BF16 untouched).
    AbsVq4d256ExpertsOnly,
}

impl Dfly2QuantEvalVariant {
    /// Parses a CLI `--drafter-variant` string for DFly-2.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "fp8" | "fp8-dense" => Ok(Self::Fp8DenseOnly),
            "fp8-absvq" | "fp8-dense-absvq" => Ok(Self::Fp8DenseAndAbsVq4d256Experts),
            "absvq" | "absvq-experts" => Ok(Self::AbsVq4d256ExpertsOnly),
            other => bail!(
                "unknown DFly-2 quant variant `{other}`; expected one of: fp8, fp8-absvq, absvq"
            ),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp8DenseOnly => "dfly2-fp8-b32-dense",
            Self::Fp8DenseAndAbsVq4d256Experts => "dfly2-fp8-b32+absvq4d256",
            Self::AbsVq4d256ExpertsOnly => "dfly2-absvq4d256-experts",
        }
    }
}

/// DSpark (`mtp.0..2`) quantization variants supported by [`eval_dspark_quant_in_memory`] and
/// [`eval_dspark_quant_from_dir`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DSparkQuantEvalVariant {
    /// Quantize `mtp.{m}.ffn.experts.{w1,w2,w3}` -> `AbsVq4d256` (g256).
    AbsVq4d256Experts,
    /// Quantize `markov_head.{embed,head}` -> per-row symmetric INT8.
    Int8MarkovHead,
    /// Both `AbsVq4d256` experts AND INT8 `markov_head`.
    AbsVq4d256ExpertsAndInt8MarkovHead,
}

impl DSparkQuantEvalVariant {
    /// Parses a CLI `--drafter-variant` string for DSpark.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "absvq" | "absvq-experts" => Ok(Self::AbsVq4d256Experts),
            "int8-markov" | "markov-int8" => Ok(Self::Int8MarkovHead),
            "absvq-int8-markov" | "both" => Ok(Self::AbsVq4d256ExpertsAndInt8MarkovHead),
            other => bail!(
                "unknown DSpark quant variant `{other}`; expected one of: \
                 absvq, int8-markov, absvq-int8-markov"
            ),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AbsVq4d256Experts => "dspark-absvq4d256-experts",
            Self::Int8MarkovHead => "dspark-int8-markov-head",
            Self::AbsVq4d256ExpertsAndInt8MarkovHead => "dspark-absvq4d256+int8-markov",
        }
    }
}

/// One evaluation probe for DFly-2 draft-logit parity.
#[derive(Debug, Clone)]
pub struct Dfly2EvalProbe {
    pub anchor_tok: u32,
    pub anchor_pos: usize,
    pub target_last_hidden: Vec<f32>,
    pub target_contexts: Vec<Dfly2TargetLayerContext>,
}

/// One evaluation probe for DSpark draft-logit parity.
#[derive(Debug, Clone)]
pub struct DSparkEvalProbe {
    pub anchor_tok: u32,
    pub last_pos: usize,
    pub anchor_main_hidden: Vec<f32>,
}

/// Exact KL-Divergence and draft-token agreement report for DFly-2 or DSpark quantization.
#[derive(Debug, Clone)]
pub struct DrafterQuantEvalReport {
    pub drafter_name: String,
    pub variant_label: String,
    pub num_rounds: usize,
    pub num_slots: usize,
    pub mean_kl: f64,
    pub max_kl: f64,
    pub per_slot_mean_kl: Vec<f64>,
    pub top1_agree_pct: f64,
    pub top5_agree_pct: f64,
    pub per_slot_top1_agree_pct: Vec<f64>,
    pub bytes_before: u64,
    pub bytes_after: u64,
    pub size_reduction_pct: f64,
}

fn linear_weight_bytes(lin: &Dsv41LinearWeight) -> u64 {
    match lin {
        Dsv41LinearWeight::Bf16 { data, .. } => (data.len() as u64) * 2,
        Dsv41LinearWeight::Fp32 { data, .. } => (data.len() as u64) * 4,
        Dsv41LinearWeight::Fp8B32Ue8m0 { weight, scale, .. } => (weight.len() + scale.len()) as u64,
        Dsv41LinearWeight::Nvfp4 { weight, scale, .. } => (weight.len() + scale.len() + 4) as u64,
    }
}

fn expert_weight_bytes(w: &Dsv41ExpertWeight) -> u64 {
    match w {
        Dsv41ExpertWeight::Bf16 { data, .. } => (data.len() as u64) * 2,
        Dsv41ExpertWeight::Nvfp4 {
            weight,
            weight_scale,
            weight_scale_2,
            ..
        } => (weight.len() + weight_scale.len() + weight_scale_2.len() * 4) as u64,
        Dsv41ExpertWeight::Mxfp4 { weight, scale, .. } => (weight.len() + scale.len()) as u64,
        Dsv41ExpertWeight::AbsVq4d256 { codes, scales, .. }
        | Dsv41ExpertWeight::AbsVq4096 { codes, scales, .. }
        | Dsv41ExpertWeight::AbsVq8d256 { codes, scales, .. }
        | Dsv41ExpertWeight::AbsVq8d16 { codes, scales, .. }
        | Dsv41ExpertWeight::QtipV2K3 { codes, scales, .. }
        | Dsv41ExpertWeight::QtipV2K4 { codes, scales, .. }
        | Dsv41ExpertWeight::QtipV2K5 { codes, scales, .. }
        | Dsv41ExpertWeight::QtipV2K6 { codes, scales, .. }
        | Dsv41ExpertWeight::QtipV2K7 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K2 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K3 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K4 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K5 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K6 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K7 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K8 { codes, scales, .. } => (codes.len() + scales.len() * 2) as u64,
    }
}

fn quantize_linear_bf16_to_fp8_if_qualifies(
    lin: &Dsv41LinearWeight,
    min_numel: usize,
) -> Result<Dsv41LinearWeight> {
    let Dsv41LinearWeight::Bf16 {
        data,
        out_dim,
        in_dim,
    } = lin
    else {
        return Ok(lin.clone());
    };
    if !in_dim.is_multiple_of(32) || out_dim.saturating_mul(*in_dim) < min_numel {
        return Ok(lin.clone());
    }
    let bytes: Vec<u8> = data.iter().flat_map(|b| b.to_le_bytes()).collect();
    let (q, s, _) = quantize_bf16_to_fp8_b32_ue8m0(&bytes, *out_dim, *in_dim)?;
    Ok(Dsv41LinearWeight::Fp8B32Ue8m0 {
        weight: q,
        scale: s,
        out_dim: *out_dim,
        in_dim: *in_dim,
    })
}

fn dfly2_weights_bytes(w: &Dfly2Weights) -> u64 {
    let mut total = 0u64;
    if let Some(ref mf) = w.mtp_fusion {
        total += linear_weight_bytes(&mf.eh_proj);
    }
    for l in &w.layers {
        total += linear_weight_bytes(&l.attn.wq_a)
            + linear_weight_bytes(&l.attn.wq_b)
            + linear_weight_bytes(&l.attn.wkv)
            + linear_weight_bytes(&l.attn.wo_a)
            + linear_weight_bytes(&l.attn.wo_b)
            + linear_weight_bytes(&l.ffn.gate_weight)
            + linear_weight_bytes(&l.ffn.shared_w1)
            + linear_weight_bytes(&l.ffn.shared_w2)
            + linear_weight_bytes(&l.ffn.shared_w3)
            + expert_weight_bytes(&l.ffn.experts_w1)
            + expert_weight_bytes(&l.ffn.experts_w2)
            + expert_weight_bytes(&l.ffn.experts_w3);
    }
    if let Some(ref hc) = w.hidden_correction {
        total += linear_weight_bytes(&hc.gate_proj)
            + linear_weight_bytes(&hc.up_proj)
            + linear_weight_bytes(&hc.down_proj);
        if let Some(ref a) = hc.attention {
            total += linear_weight_bytes(&a.q_in)
                + linear_weight_bytes(&a.wq_b)
                + linear_weight_bytes(&a.wo_a)
                + linear_weight_bytes(&a.wo_b);
            if let Some(ref kv) = a.kv_in {
                total += linear_weight_bytes(kv);
            }
            if let Some(ref bg) = a.block_gate {
                total += linear_weight_bytes(bg);
            }
        }
    }
    total
}

/// Applies `variant` in-memory to a cloned [`Dfly2Weights`].
pub fn quantize_dfly2_weights_in_memory(
    src: &Dfly2Weights,
    variant: Dfly2QuantEvalVariant,
    min_fp8_numel: usize,
) -> Result<Dfly2Weights> {
    let mut dst = src.clone();
    let do_fp8 = matches!(
        variant,
        Dfly2QuantEvalVariant::Fp8DenseOnly | Dfly2QuantEvalVariant::Fp8DenseAndAbsVq4d256Experts
    );
    let do_absvq = matches!(
        variant,
        Dfly2QuantEvalVariant::Fp8DenseAndAbsVq4d256Experts
            | Dfly2QuantEvalVariant::AbsVq4d256ExpertsOnly
    );
    let auto_quant = AutoAbsVqQuantizer::new(do_absvq);

    if do_fp8 {
        if let Some(ref mut mf) = dst.mtp_fusion {
            mf.eh_proj = quantize_linear_bf16_to_fp8_if_qualifies(&mf.eh_proj, min_fp8_numel)?;
        }
        if let Some(ref mut hc) = dst.hidden_correction {
            hc.gate_proj = quantize_linear_bf16_to_fp8_if_qualifies(&hc.gate_proj, min_fp8_numel)?;
            hc.up_proj = quantize_linear_bf16_to_fp8_if_qualifies(&hc.up_proj, min_fp8_numel)?;
            hc.down_proj = quantize_linear_bf16_to_fp8_if_qualifies(&hc.down_proj, min_fp8_numel)?;
            if let Some(ref mut a) = hc.attention {
                a.q_in = quantize_linear_bf16_to_fp8_if_qualifies(&a.q_in, min_fp8_numel)?;
                a.wq_b = quantize_linear_bf16_to_fp8_if_qualifies(&a.wq_b, min_fp8_numel)?;
                a.wo_a = quantize_linear_bf16_to_fp8_if_qualifies(&a.wo_a, min_fp8_numel)?;
                a.wo_b = quantize_linear_bf16_to_fp8_if_qualifies(&a.wo_b, min_fp8_numel)?;
                if let Some(ref mut kv) = a.kv_in {
                    *kv = quantize_linear_bf16_to_fp8_if_qualifies(kv, min_fp8_numel)?;
                }
                if let Some(ref mut bg) = a.block_gate {
                    *bg = quantize_linear_bf16_to_fp8_if_qualifies(bg, min_fp8_numel)?;
                }
            }
        }
    }

    for l in &mut dst.layers {
        if do_fp8 {
            l.attn.wq_a = quantize_linear_bf16_to_fp8_if_qualifies(&l.attn.wq_a, min_fp8_numel)?;
            l.attn.wq_b = quantize_linear_bf16_to_fp8_if_qualifies(&l.attn.wq_b, min_fp8_numel)?;
            l.attn.wkv = quantize_linear_bf16_to_fp8_if_qualifies(&l.attn.wkv, min_fp8_numel)?;
            l.attn.wo_a = quantize_linear_bf16_to_fp8_if_qualifies(&l.attn.wo_a, min_fp8_numel)?;
            l.attn.wo_b = quantize_linear_bf16_to_fp8_if_qualifies(&l.attn.wo_b, min_fp8_numel)?;
            l.ffn.shared_w1 =
                quantize_linear_bf16_to_fp8_if_qualifies(&l.ffn.shared_w1, min_fp8_numel)?;
            l.ffn.shared_w2 =
                quantize_linear_bf16_to_fp8_if_qualifies(&l.ffn.shared_w2, min_fp8_numel)?;
            l.ffn.shared_w3 =
                quantize_linear_bf16_to_fp8_if_qualifies(&l.ffn.shared_w3, min_fp8_numel)?;
        }
        if do_absvq {
            l.ffn.experts_w1 = quantize_expert_slab_on_the_fly(
                &l.ffn.experts_w1,
                MoeMatrixFormat::AbsVq4d256,
                8,
                &auto_quant,
                None,
                None,
            )?;
            l.ffn.experts_w2 = quantize_expert_slab_on_the_fly(
                &l.ffn.experts_w2,
                MoeMatrixFormat::AbsVq4d256,
                8,
                &auto_quant,
                None,
                None,
            )?;
            l.ffn.experts_w3 = quantize_expert_slab_on_the_fly(
                &l.ffn.experts_w3,
                MoeMatrixFormat::AbsVq4d256,
                8,
                &auto_quant,
                None,
                None,
            )?;
        }
    }
    Ok(dst)
}

/// Evaluates DFly-2 quantization (`KL(P_ref_draft || P_quant_draft)` and `Top-1 / Top-5` draft
/// token agreement) in memory against `ref_dfly2` across `probes`.
pub fn eval_dfly2_quant_in_memory(
    target_weights: Arc<Dsv41ModelWeights>,
    ref_dfly2: &Dfly2Weights,
    quant_dfly2_override: Option<Dfly2Weights>,
    variant: Dfly2QuantEvalVariant,
    probes: &[Dfly2EvalProbe],
    min_fp8_numel: usize,
) -> Result<DrafterQuantEvalReport> {
    ensure!(!probes.is_empty(), "probes must be non-empty");
    let bytes_before = dfly2_weights_bytes(ref_dfly2);
    let quant_dfly2 = match quant_dfly2_override {
        Some(w) => w,
        None => quantize_dfly2_weights_in_memory(ref_dfly2, variant, min_fp8_numel)?,
    };
    let bytes_after = dfly2_weights_bytes(&quant_dfly2);

    let ref_drafter = Dfly2Drafter::new(Arc::clone(&target_weights), ref_dfly2.clone())?;
    let quant_drafter = Dfly2Drafter::new(target_weights, quant_dfly2)?;
    let n_slots = ref_drafter.config().block_size - 1;

    let mut per_slot_kl_sum = vec![0.0_f64; n_slots];
    let mut per_slot_top1_hits = vec![0usize; n_slots];
    let mut total_kl = 0.0_f64;
    let mut max_kl = 0.0_f64;
    let mut total_top1 = 0usize;
    let mut total_top5 = 0usize;
    let mut total_preds = 0usize;

    for probe in probes {
        let mut rng_r = 0u64;
        let mut rng_q = 0u64;
        let out_r = ref_drafter.draft_block(
            probe.anchor_tok,
            &probe.target_last_hidden,
            &probe.target_contexts,
            probe.anchor_pos,
            0.0,
            &mut rng_r,
        )?;
        let out_q = quant_drafter.draft_block(
            probe.anchor_tok,
            &probe.target_last_hidden,
            &probe.target_contexts,
            probe.anchor_pos,
            0.0,
            &mut rng_q,
        )?;
        for s in 0..n_slots {
            let (kl, t1, t5) = exact_kl_and_top_hits(&out_r.logits[s], &out_q.logits[s])?;
            per_slot_kl_sum[s] += kl;
            if t1 {
                per_slot_top1_hits[s] += 1;
                total_top1 += 1;
            }
            if t5 {
                total_top5 += 1;
            }
            total_kl += kl;
            max_kl = max_kl.max(kl);
            total_preds += 1;
        }
    }

    let rounds_f = probes.len() as f64;
    let preds_f = total_preds as f64;
    let size_reduction_pct = if bytes_before > 0 {
        100.0 * (1.0 - (bytes_after as f64) / (bytes_before as f64))
    } else {
        0.0
    };
    Ok(DrafterQuantEvalReport {
        drafter_name: "DFly-2".to_owned(),
        variant_label: variant.as_str().to_owned(),
        num_rounds: probes.len(),
        num_slots: n_slots,
        mean_kl: total_kl / preds_f,
        max_kl,
        per_slot_mean_kl: per_slot_kl_sum.into_iter().map(|v| v / rounds_f).collect(),
        top1_agree_pct: 100.0 * (total_top1 as f64) / preds_f,
        top5_agree_pct: 100.0 * (total_top5 as f64) / preds_f,
        per_slot_top1_agree_pct: per_slot_top1_hits
            .into_iter()
            .map(|h| 100.0 * (h as f64) / rounds_f)
            .collect(),
        bytes_before,
        bytes_after,
        size_reduction_pct,
    })
}

/// Evaluates DFly-2 quantization directly from disk directories (`target_dir` supplies ONLY
/// `embed` + `head`, `< 1.5 GiB` RAM, zero backbone layers loaded!).
///
/// If `quant_dfly2_dir` is `Some(dir)`, compares `ref_dfly2_dir` against the pre-packed
/// `pack_dfly2_dir` directory; otherwise quantizes `ref_dfly2_dir` on-the-fly with `variant`.
pub fn eval_dfly2_quant_dirs(
    target_dir: &Path,
    ref_dfly2_dir: &Path,
    quant_dfly2_dir: Option<&Path>,
    variant: Dfly2QuantEvalVariant,
    tokens: &[u32],
) -> Result<DrafterQuantEvalReport> {
    let target_cfg = Dsv41Config::from_dir(target_dir)?;
    let mut reader = SafetensorsShardIndex::open(target_dir)?;
    let embed = reader.load_linear("embed")?;
    let head = reader.load_linear("head")?;
    let target_stub = Arc::new(Dsv41ModelWeights {
        config: target_cfg.clone(),
        stage_start: 0,
        stage_end: 0,
        embed: Some(embed),
        layers: Vec::new(),
        norm: None,
        head: Some(head),
        mtp: Vec::new(),
        engram_token_map: None,
    });

    let ref_dfly2 = Dfly2Weights::load_dir(ref_dfly2_dir)?;
    let quant_override = quant_dfly2_dir.map(Dfly2Weights::load_dir).transpose()?;

    // Build deterministic realistic target hidden/KV probes from `tokens` + `embed`.
    let n_probes = tokens.len().clamp(1, 8);
    let d = ref_dfly2.config.hidden_size;
    let hd = ref_dfly2.config.head_dim;
    let n_layers = ref_dfly2.layers.len();
    let mut probes = Vec::with_capacity(n_probes);
    let emb_ref = target_stub.embed.as_ref().expect("embed present");

    for (p_idx, &tok) in tokens.iter().take(n_probes).enumerate() {
        let mut hidden = vec![0.0_f32; d];
        emb_ref.embed_row(tok as usize, &mut hidden)?;
        let n_keys = (p_idx + 4).min(16);
        let mut contexts = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let mut keys = vec![0.0_f32; n_keys * hd];
            for k in 0..n_keys {
                let src_tok = tokens[(p_idx + k) % tokens.len()];
                let mut row = vec![0.0_f32; d];
                emb_ref.embed_row(src_tok as usize, &mut row)?;
                let phase = ((l + 1) as f32) * 0.17;
                for j in 0..hd {
                    keys[k * hd + j] = row[(j * 7 + l * 13) % d] * (1.0 + phase);
                }
            }
            contexts.push(Dfly2TargetLayerContext {
                keys,
                num_keys: n_keys,
                head_dim: hd,
            });
        }
        probes.push(Dfly2EvalProbe {
            anchor_tok: tok,
            anchor_pos: p_idx + 1,
            target_last_hidden: hidden,
            target_contexts: contexts,
        });
    }

    eval_dfly2_quant_in_memory(
        target_stub,
        &ref_dfly2,
        quant_override,
        variant,
        &probes,
        DFLY2_DEFAULT_FP8_MIN_NUMEL,
    )
}

fn dspark_mtp_bytes(model: &Dsv41ModelWeights) -> u64 {
    let mut total = 0u64;
    for m in &model.mtp {
        if let Some(ref mp) = m.main_proj {
            total += linear_weight_bytes(mp);
        }
        total += linear_weight_bytes(&m.attn.wq_a)
            + linear_weight_bytes(&m.attn.wq_b)
            + linear_weight_bytes(&m.attn.wkv)
            + linear_weight_bytes(&m.attn.wo_a)
            + linear_weight_bytes(&m.attn.wo_b)
            + linear_weight_bytes(&m.ffn.gate_weight)
            + linear_weight_bytes(&m.ffn.shared_w1)
            + linear_weight_bytes(&m.ffn.shared_w2)
            + linear_weight_bytes(&m.ffn.shared_w3)
            + expert_weight_bytes(&m.ffn.experts_w1)
            + expert_weight_bytes(&m.ffn.experts_w2)
            + expert_weight_bytes(&m.ffn.experts_w3);
        if let Some(ref mh) = m.markov_head {
            total += linear_weight_bytes(&mh.embed) + linear_weight_bytes(&mh.head);
        }
    }
    total
}

/// Evaluates DSpark (`mtp.0..2`) quantization (`AbsVq4d256` experts and/or INT8 `markov_head`)
/// in memory, returning exact `KL(P_ref_draft || P_quant_draft)` and `Top-1 / Top-5` agreement.
#[expect(
    clippy::too_many_lines,
    reason = "quantizes MTP experts/markov_head, runs reference and quantized DSparkDrafter across probes, and aggregates exact per-slot KL & Top-1/Top-5"
)]
pub fn eval_dspark_quant_in_memory(
    ref_weights: &Arc<Dsv41ModelWeights>,
    variant: DSparkQuantEvalVariant,
    probes: &[DSparkEvalProbe],
) -> Result<DrafterQuantEvalReport> {
    ensure!(!probes.is_empty(), "probes must be non-empty");
    let bytes_before = dspark_mtp_bytes(ref_weights);

    let do_absvq = matches!(
        variant,
        DSparkQuantEvalVariant::AbsVq4d256Experts
            | DSparkQuantEvalVariant::AbsVq4d256ExpertsAndInt8MarkovHead
    );
    let do_int8_markov = matches!(
        variant,
        DSparkQuantEvalVariant::Int8MarkovHead
            | DSparkQuantEvalVariant::AbsVq4d256ExpertsAndInt8MarkovHead
    );

    let mut q_weights = (**ref_weights).clone();
    let auto_quant = AutoAbsVqQuantizer::new(do_absvq);
    let mut markov_saved_bytes = 0u64;

    for mtp_layer in &mut q_weights.mtp {
        if do_absvq {
            mtp_layer.ffn.experts_w1 = quantize_expert_slab_on_the_fly(
                &mtp_layer.ffn.experts_w1,
                MoeMatrixFormat::AbsVq4d256,
                8,
                &auto_quant,
                None,
                None,
            )?;
            mtp_layer.ffn.experts_w2 = quantize_expert_slab_on_the_fly(
                &mtp_layer.ffn.experts_w2,
                MoeMatrixFormat::AbsVq4d256,
                8,
                &auto_quant,
                None,
                None,
            )?;
            mtp_layer.ffn.experts_w3 = quantize_expert_slab_on_the_fly(
                &mtp_layer.ffn.experts_w3,
                MoeMatrixFormat::AbsVq4d256,
                8,
                &auto_quant,
                None,
                None,
            )?;
        }
        if do_int8_markov && let Some(ref mut mh) = mtp_layer.markov_head {
            let orig_b = linear_weight_bytes(&mh.embed) + linear_weight_bytes(&mh.head);
            let int8_b = (mh.embed.out_dim() * mh.embed.in_dim()
                + mh.embed.out_dim() * 4
                + mh.head.out_dim() * mh.head.in_dim()
                + mh.head.out_dim() * 4) as u64;
            markov_saved_bytes += orig_b.saturating_sub(int8_b);
            mh.embed = simulate_linear_int8_per_row(&mh.embed);
            mh.head = simulate_linear_int8_per_row(&mh.head);
        }
    }

    // Compute realistic post-quant byte footprint (accounting for simulated INT8 markov_head being
    // stored as Fp32 in memory for exact dequantized evaluation).
    let raw_after = dspark_mtp_bytes(&q_weights);
    let bytes_after = if do_int8_markov {
        let mut markov_fp32_extra = 0u64;
        for (r_m, q_m) in ref_weights.mtp.iter().zip(&q_weights.mtp) {
            if let (Some(rmh), Some(qmh)) = (&r_m.markov_head, &q_m.markov_head) {
                let r_b = linear_weight_bytes(&rmh.embed) + linear_weight_bytes(&rmh.head);
                let q_b = linear_weight_bytes(&qmh.embed) + linear_weight_bytes(&qmh.head);
                markov_fp32_extra += q_b.saturating_sub(r_b);
            }
        }
        raw_after
            .saturating_sub(markov_fp32_extra)
            .saturating_sub(markov_saved_bytes)
    } else {
        raw_after
    };

    let ref_drafter = DSparkDrafter::new(Arc::clone(ref_weights))?;
    let quant_drafter = DSparkDrafter::new(Arc::new(q_weights))?;
    let mut ref_state = ref_drafter.new_state();
    let mut quant_state = quant_drafter.new_state();

    let n_slots = ref_weights.config.dspark_block_size;
    let mut per_slot_kl_sum = vec![0.0_f64; n_slots];
    let mut per_slot_top1_hits = vec![0usize; n_slots];
    let mut total_kl = 0.0_f64;
    let mut max_kl = 0.0_f64;
    let mut total_top1 = 0usize;
    let mut total_top5 = 0usize;
    let mut total_preds = 0usize;

    for probe in probes {
        let mut rng_r = 0u64;
        let mut rng_q = 0u64;
        let out_r = ref_drafter.draft_block(
            &mut ref_state,
            probe.anchor_tok,
            &probe.anchor_main_hidden,
            probe.last_pos,
            0.0,
            None,
            &mut rng_r,
        )?;
        let out_q = quant_drafter.draft_block(
            &mut quant_state,
            probe.anchor_tok,
            &probe.anchor_main_hidden,
            probe.last_pos,
            0.0,
            None,
            &mut rng_q,
        )?;
        for s in 0..n_slots {
            let (kl, t1, t5) = exact_kl_and_top_hits(&out_r.logits[s], &out_q.logits[s])?;
            per_slot_kl_sum[s] += kl;
            if t1 {
                per_slot_top1_hits[s] += 1;
                total_top1 += 1;
            }
            if t5 {
                total_top5 += 1;
            }
            total_kl += kl;
            max_kl = max_kl.max(kl);
            total_preds += 1;
        }
    }

    let rounds_f = probes.len() as f64;
    let preds_f = total_preds as f64;
    let size_reduction_pct = if bytes_before > 0 {
        100.0 * (1.0 - (bytes_after as f64) / (bytes_before as f64))
    } else {
        0.0
    };
    Ok(DrafterQuantEvalReport {
        drafter_name: "DSpark".to_owned(),
        variant_label: variant.as_str().to_owned(),
        num_rounds: probes.len(),
        num_slots: n_slots,
        mean_kl: total_kl / preds_f,
        max_kl,
        per_slot_mean_kl: per_slot_kl_sum.into_iter().map(|v| v / rounds_f).collect(),
        top1_agree_pct: 100.0 * (total_top1 as f64) / preds_f,
        top5_agree_pct: 100.0 * (total_top5 as f64) / preds_f,
        per_slot_top1_agree_pct: per_slot_top1_hits
            .into_iter()
            .map(|h| 100.0 * (h as f64) / rounds_f)
            .collect(),
        bytes_before,
        bytes_after,
        size_reduction_pct,
    })
}

/// Evaluates DSpark (`mtp.0..2`) quantization directly from `model_dir` by loading ONLY
/// `embed`, `head`, and `mtp.*` (`< 4 GiB` RAM, zero backbone layers loaded!).
pub fn eval_dspark_quant_from_dir(
    model_dir: &Path,
    variant: DSparkQuantEvalVariant,
    tokens: &[u32],
) -> Result<DrafterQuantEvalReport> {
    let cfg = Dsv41Config::from_dir(model_dir)?;
    ensure!(
        cfg.dspark_block_size > 0 && cfg.num_nextn_predict_layers > 0,
        "{} does not configure DSpark MTP layers",
        model_dir.display()
    );
    let mut reader = SafetensorsShardIndex::open(model_dir)?;
    let embed = reader.load_linear("embed")?;
    let head = reader.load_linear("head")?;
    let n_mtp = cfg.num_nextn_predict_layers;
    let mut mtp = Vec::with_capacity(n_mtp);
    for m in 0..n_mtp {
        mtp.push(reader.load_single_mtp_layer(m, n_mtp, &cfg)?);
    }

    let d = cfg.hidden_size;
    let n_targets = cfg.dspark_target_layer_ids.len().max(1);
    let n_probes = tokens.len().clamp(1, 8);
    let mut probes = Vec::with_capacity(n_probes);
    for (p_idx, &tok) in tokens.iter().take(n_probes).enumerate() {
        let mut emb_row = vec![0.0_f32; d];
        embed.embed_row(tok as usize, &mut emb_row)?;
        let mut main_hidden = vec![0.0_f32; n_targets * d];
        for ti in 0..n_targets {
            let scale = 1.0 + 0.1 * (ti as f32);
            for j in 0..d {
                main_hidden[ti * d + j] = emb_row[(j + ti * 11) % d] * scale;
            }
        }
        probes.push(DSparkEvalProbe {
            anchor_tok: tok,
            last_pos: p_idx,
            anchor_main_hidden: main_hidden,
        });
    }

    let stub = Arc::new(Dsv41ModelWeights {
        config: cfg,
        stage_start: 0,
        stage_end: 0,
        embed: Some(embed),
        layers: Vec::new(),
        norm: None,
        head: Some(head),
        mtp,
        engram_token_map: None,
    });
    eval_dspark_quant_in_memory(&stub, variant, &probes)
}
