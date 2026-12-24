//! Fast, sharded checkpoint packer for Mistral 5 (`NemoChonk`) producing ready-to-serve
//! Hugging Face directories (`*.safetensors` + `model.safetensors.index.json` + `siphon_quant.json`).

use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::Path,
    time::Instant,
};

use anyhow::{Context as _, Result, bail, ensure};
use safetensors::Dtype;
use siphon::{Checkpoint, Mistral5Config, Mistral5FfnType, canonicalize_weight_name};

use crate::{
    mistral5_ldlq::{
        ABSVQ_LDLQ_DAMP, ABSVQ_W1_SIGMA_DAMP, ABSVQ_W2_GH_DAMP, LatentCovCalib, NEMO_GH_W2_BLOCKS,
        NEMO_GH_W2_BLOCKS_8D256, NEMO_GH_W2_BLOCKS_V3C, NEMO_V3_W1_8D256_BLOCKS,
        NEMO_V3C_W1_4D256_BLOCKS, NEMO_V3C_W2_4D256_BLOCKS, compute_w1_row_norm4_from_mxfp4,
        quantize_mxfp4_slab_ldlq_diag,
    },
    streaming_io::StreamingShardWriter,
};
use siphon_runtime::absvq::{
    BlockMoeQuantSpec, Mistral5KvPrecision, Mistral5MoePrecision, MoeMatrixFormat,
    NEMO_EARLY_LDLQ_W2_BLOCKS, NEMO_LOW6_W1_BLOCKS, SiphonQuantManifest,
    quantize_bf16_slices_to_int8_host, quantize_mxfp4_slab,
};

/// Maximum uncompressed tensor bytes per output `.safetensors` shard (~4.2 GiB < 5 GB HF limit).
const MAX_SHARD_BYTES: usize = 4_500_000_000;

/// Supported Mistral 5 packing recipes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackRecipe {
    Siphon5090MaxQ,
    Siphon5090_1M,
    Siphon24G,
    Nvfp4,
}

impl PackRecipe {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "5090-maxq" | "siphon-5090" | "maxq" => Ok(Self::Siphon5090MaxQ),
            "5090-1m" | "1m" => Ok(Self::Siphon5090_1M),
            "24g" | "24gb" => Ok(Self::Siphon24G),
            "nvfp4" => Ok(Self::Nvfp4),
            other => bail!(
                "unknown Mistral 5 pack recipe `{other}`; expected one of: 5090-maxq, 5090-1m, 24g, nvfp4"
            ),
        }
    }

    const fn recipe_id(self, has_lat_calib: bool) -> &'static str {
        match (self, has_lat_calib) {
            (Self::Siphon5090MaxQ, true) => "5090-maxq-v3-g256",
            (Self::Siphon5090MaxQ, false) => "5090-maxq-v2-g256",
            (Self::Siphon5090_1M, true) => "5090-1m-v3-g256",
            (Self::Siphon5090_1M, false) => "5090-1m-r1-g256",
            (Self::Siphon24G, true) => "24g-v3-g256",
            (Self::Siphon24G, false) => "24g-s1-g256",
            (Self::Nvfp4, _) => "nvfp4-lossless-repack",
        }
    }

    const fn moe_precision(self) -> Mistral5MoePrecision {
        match self {
            Self::Siphon5090MaxQ => Mistral5MoePrecision::Asym5090MaxQ,
            Self::Siphon5090_1M => Mistral5MoePrecision::Asym5090_1M,
            Self::Siphon24G => Mistral5MoePrecision::Asym24G,
            Self::Nvfp4 => Mistral5MoePrecision::Nvfp4,
        }
    }

    const fn quantize_dense_int8(self) -> bool {
        !matches!(self, Self::Nvfp4)
    }

    const fn default_kv_precision(self) -> Mistral5KvPrecision {
        match self {
            Self::Nvfp4 => Mistral5KvPrecision::Bf16,
            _ => Mistral5KvPrecision::Nvfp4,
        }
    }

    const fn contiguous_moe_slabs(self) -> bool {
        !matches!(self, Self::Nvfp4)
    }
}

/// Summary statistics returned by [`pack_mistral5_checkpoint_with_calib`].
#[derive(Debug, Clone)]
pub struct PackSummary {
    pub recipe: String,
    pub num_shards: usize,
    pub num_tensors: usize,
    pub total_weight_bytes: u64,
    pub elapsed_secs: f64,
}

fn dtype_str(d: Dtype) -> Result<&'static str> {
    Ok(match d {
        Dtype::BF16 => "BF16",
        Dtype::F16 => "F16",
        Dtype::F32 => "F32",
        Dtype::U8 => "U8",
        Dtype::I8 => "I8",
        Dtype::F8_E4M3 => "F8_E4M3",
        Dtype::F8_E5M2 => "F8_E5M2",
        other => bail!("unsupported safetensors dtype {other:?} in Mistral 5 packer"),
    })
}

fn is_quantizable_dense_canon(canon: &str) -> bool {
    if canon == "lm_head.weight" {
        return true;
    }
    if canon.contains(".experts.") {
        return false;
    }
    if canon.starts_with("mtp_layers.") {
        return canon.ends_with(".weight")
            && !canon.ends_with("_norm.weight")
            && !canon.ends_with(".norm.weight")
            && !canon.ends_with(".gate.weight")
            && !canon.contains(".conv1d.");
    }
    if !canon.starts_with("blocks.") {
        return false;
    }
    [
        ".attn.q_a_proj.weight",
        ".attn.q_b_proj.weight",
        ".attn.kv_a_proj.weight",
        ".attn.kv_b_proj.weight",
        ".attn.o_proj.weight",
        ".attn.indexer.wq_b.weight",
        ".attn.indexer.wk.weight",
        ".mamba.in_proj.weight",
        ".mamba.out_proj.weight",
        ".mlp.down_proj.weight",
        ".mlp.up_proj.weight",
        ".mlp.shared_experts.gate_proj.weight",
        ".mlp.shared_experts.up_proj.weight",
        ".mlp.shared_experts.down_proj.weight",
        ".mlp.gate_proj.weight",
    ]
    .iter()
    .any(|s| canon.ends_with(s))
}

fn resolve_v3_formats(
    recipe: PackRecipe,
    v3_layout: &str,
    b: usize,
    w1_fmt: &mut MoeMatrixFormat,
    w2_fmt: &mut MoeMatrixFormat,
) {
    match recipe {
        PackRecipe::Siphon5090MaxQ => match v3_layout {
            "v2" => {}
            "v3c" => {
                *w1_fmt = if NEMO_V3C_W1_4D256_BLOCKS.contains(&b) {
                    MoeMatrixFormat::AbsVq4d256
                } else {
                    MoeMatrixFormat::AbsVq8d256
                };
                *w2_fmt = if NEMO_V3C_W2_4D256_BLOCKS.contains(&b) {
                    MoeMatrixFormat::AbsVq4d256
                } else {
                    MoeMatrixFormat::AbsVq8d256
                };
            }
            "all8d256" | "v3light" => {
                *w1_fmt = MoeMatrixFormat::AbsVq8d256;
                *w2_fmt = MoeMatrixFormat::AbsVq8d256;
            }
            _ => {
                *w1_fmt = if NEMO_V3_W1_8D256_BLOCKS.contains(&b) {
                    MoeMatrixFormat::AbsVq8d256
                } else {
                    MoeMatrixFormat::AbsVq4d256
                };
                *w2_fmt = MoeMatrixFormat::AbsVq8d256;
            }
        },
        PackRecipe::Siphon5090_1M => {
            *w1_fmt = MoeMatrixFormat::AbsVq8d256;
            *w2_fmt = MoeMatrixFormat::AbsVq8d256;
        }
        PackRecipe::Siphon24G => {
            *w1_fmt = if NEMO_LOW6_W1_BLOCKS.contains(&b) {
                MoeMatrixFormat::AbsVq8d16
            } else {
                MoeMatrixFormat::AbsVq8d256
            };
            *w2_fmt = MoeMatrixFormat::AbsVq8d16;
        }
        PackRecipe::Nvfp4 => {}
    }
}

/// Packs a raw Mistral 5 checkpoint directory with optional shared `Sigma_lat` calibration.
#[expect(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::similar_names,
    reason = "end-to-end sequential Mistral 5 checkpoint packer"
)]
pub fn pack_mistral5_checkpoint_with_calib(
    src_dir: impl AsRef<Path>,
    dst_dir: impl AsRef<Path>,
    recipe: PackRecipe,
    calib_lat_path: Option<&Path>,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    let (src_dir, dst_dir) = (src_dir.as_ref(), dst_dir.as_ref());
    ensure!(
        Mistral5Config::is_mistral5_dir(src_dir),
        "{} is not a Mistral 5 checkpoint (missing params.json with hybrid_layer_pattern)",
        src_dir.display()
    );
    let cfg = Mistral5Config::load(src_dir)?;
    let ckpt = Checkpoint::open(src_dir)?;
    let specs = cfg.block_specs()?;
    let sublayer_blocks = cfg.sublayer_blocks()?;
    let mc = cfg
        .moe
        .as_ref()
        .context("Mistral 5 packer requires `moe` config in params.json")?;
    let lat_calib: Option<LatentCovCalib> = calib_lat_path
        .map(|p| {
            eprintln!(
                "[pack] loading shared Sigma_lat calibration from {}...",
                p.display()
            );
            LatentCovCalib::load(p)
        })
        .transpose()?;
    let recipe_id = recipe.recipe_id(lat_calib.is_some());

    let mut by_canon: HashMap<String, String> = HashMap::new();
    let mut non_expert_raws: Vec<(String, String)> = Vec::new();
    for (raw_name, _) in ckpt.tensors() {
        let canon = canonicalize_weight_name(raw_name, &sublayer_blocks).or_else(|| {
            (raw_name.starts_with("mtp_") && !raw_name.ends_with(".qscale_weight"))
                .then(|| raw_name.to_owned())
        });
        if let Some(canon) = canon {
            by_canon.insert(canon.clone(), raw_name.to_owned());
            if !raw_name.contains(".experts.") {
                non_expert_raws.push((raw_name.to_owned(), canon));
            }
        }
    }
    non_expert_raws.sort_by(|a, b| a.0.cmp(&b.0));

    let mut writer = StreamingShardWriter::new(dst_dir)?;
    for fname in [
        "params.json",
        "tekken.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "LICENSE",
        "LICENSE.md",
    ] {
        let p = src_dir.join(fname);
        if p.is_file() {
            fs::copy(&p, dst_dir.join(fname))
                .with_context(|| format!("copying {fname} to {}", dst_dir.display()))?;
        }
    }

    eprintln!(
        "[pack] recipe={recipe_id} | processing {} non-expert text tensors (dense_int8={})...",
        non_expert_raws.len(),
        recipe.quantize_dense_int8()
    );
    for (raw_name, canon) in &non_expert_raws {
        let entry = ckpt
            .get(raw_name)
            .with_context(|| format!("missing tensor `{raw_name}`"))?;
        if recipe.quantize_dense_int8()
            && is_quantizable_dense_canon(canon)
            && entry.dtype == Dtype::BF16
            && entry.shape.len() == 2
        {
            let (rows, cols) = (entry.shape[0], entry.shape[1]);
            let (q_bytes, s_vec) =
                quantize_bf16_slices_to_int8_host(&[(ckpt.bytes(entry), rows)], cols);
            let s_bytes: Vec<u8> = s_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
            let scale_name = raw_name.strip_suffix(".weight").map_or_else(
                || format!("{raw_name}.int8_scale"),
                |stem| format!("{stem}.int8_scale"),
            );
            writer.push_with_limit(
                raw_name.clone(),
                "I8".to_owned(),
                vec![rows, cols],
                q_bytes,
                MAX_SHARD_BYTES,
            )?;
            writer.push_with_limit(
                scale_name,
                "F32".to_owned(),
                vec![rows],
                s_bytes,
                MAX_SHARD_BYTES,
            )?;
        } else {
            writer.push_with_limit(
                raw_name.clone(),
                dtype_str(entry.dtype)?.to_owned(),
                entry.shape.clone(),
                ckpt.bytes(entry).to_vec(),
                MAX_SHARD_BYTES,
            )?;
        }
    }

    let mut block_to_moe_sublayer: HashMap<usize, usize> = HashMap::new();
    for (sub_idx, &blk_idx) in sublayer_blocks.iter().enumerate() {
        if ckpt
            .get(&format!("layers.{sub_idx}.experts.0.w1.weight"))
            .is_some()
        {
            block_to_moe_sublayer.insert(blk_idx, sub_idx);
        }
    }

    let moe_prec = recipe.moe_precision();
    let n_exp = mc.num_experts;
    let w1_q_row = mc.expert_hidden_dim * (mc.expert_latent_dim / 2);
    let w1_s_row = mc.expert_hidden_dim * (mc.expert_latent_dim / 32);
    let w2_q_row = mc.expert_latent_dim * (mc.expert_hidden_dim / 2);
    let w2_s_row = mc.expert_latent_dim * (mc.expert_hidden_dim / 32);

    let v3_layout = std::env::var("SIPHON_V3_LAYOUT").unwrap_or_default();
    let w1_damp = std::env::var("SIPHON_W1_DAMP")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(ABSVQ_W1_SIGMA_DAMP);
    let w2_gh_damp = std::env::var("SIPHON_W2_DAMP")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(ABSVQ_W2_GH_DAMP);
    let w2_gh_all =
        std::env::var("SIPHON_W2_GH_ALL").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let clamp_scale = cfg.squared_relu_tanh_clamp_scale;

    let mut manifest_layers: BTreeMap<String, BlockMoeQuantSpec> = BTreeMap::new();
    let pack_one_moe = |writer: &mut StreamingShardWriter,
                        canon_prefix: &str,
                        raw_prefix: &str,
                        block_idx: Option<usize>|
     -> Result<BlockMoeQuantSpec> {
        let (mut w1_fmt, mut w2_fmt, gshift) = moe_prec.block_formats(block_idx);
        if let Some(b) = block_idx
            && lat_calib.is_some()
        {
            resolve_v3_formats(recipe, &v3_layout, b, &mut w1_fmt, &mut w2_fmt);
        }
        let mut h_w1_q = vec![0u8; n_exp * w1_q_row];
        let mut h_w1_s = vec![0u8; n_exp * w1_s_row];
        let mut h_w2_q = vec![0u8; n_exp * w2_q_row];
        let mut h_w2_s = vec![0u8; n_exp * w2_s_row];
        for e in 0..n_exp {
            let load = |suffix: &str| -> Result<&[u8]> {
                let raw_k = by_canon
                    .get(&format!("{canon_prefix}.{e}.{suffix}"))
                    .with_context(|| format!("missing {canon_prefix}.{e}.{suffix}"))?;
                Ok(ckpt.bytes(
                    ckpt.get(raw_k)
                        .with_context(|| format!("missing raw {raw_k}"))?,
                ))
            };
            h_w1_q[e * w1_q_row..(e + 1) * w1_q_row].copy_from_slice(load("w1.weight")?);
            h_w1_s[e * w1_s_row..(e + 1) * w1_s_row].copy_from_slice(load("w1.weight_scale")?);
            h_w2_q[e * w2_q_row..(e + 1) * w2_q_row].copy_from_slice(load("w2.weight")?);
            h_w2_s[e * w2_s_row..(e + 1) * w2_s_row].copy_from_slice(load("w2.weight_scale")?);
        }

        let lat_layer = block_idx.and_then(|b| lat_calib.as_ref().and_then(|c| c.layer_index(b)));
        let (q1, s1, gs1) = if gshift == 8
            && let (Some(cal), Some(li)) = (lat_calib.as_ref(), lat_layer)
            && matches!(
                w1_fmt,
                MoeMatrixFormat::AbsVq4d256
                    | MoeMatrixFormat::AbsVq8d256
                    | MoeMatrixFormat::AbsVq8d16
            ) {
            let full_cross = w1_fmt != MoeMatrixFormat::AbsVq8d16;
            let (q, s) = cal.quantize_w1_mxfp4_slab_ldlq(
                li,
                w1_fmt,
                &h_w1_q,
                &h_w1_s,
                n_exp * mc.expert_hidden_dim,
                w1_damp,
                full_cross,
            )?;
            (q, s, 1.0)
        } else {
            quantize_mxfp4_slab(
                &h_w1_q,
                &h_w1_s,
                n_exp * mc.expert_hidden_dim,
                mc.expert_latent_dim,
                w1_fmt,
                gshift,
            )
        };

        let use_w2_gh = gshift == 8
            && lat_layer.is_some()
            && matches!(
                w2_fmt,
                MoeMatrixFormat::AbsVq8d256 | MoeMatrixFormat::AbsVq8d16
            )
            && block_idx.is_some_and(|b| {
                w2_gh_all
                    || if v3_layout == "v3c" {
                        NEMO_GH_W2_BLOCKS_V3C.contains(&b)
                    } else if w2_fmt == MoeMatrixFormat::AbsVq8d256 {
                        NEMO_GH_W2_BLOCKS_8D256.contains(&b)
                    } else {
                        NEMO_GH_W2_BLOCKS.contains(&b)
                    }
            });
        let use_early_ldlq = !use_w2_gh
            && lat_calib.is_none()
            && w2_fmt == MoeMatrixFormat::AbsVq8d16
            && gshift == 8
            && block_idx.is_some_and(|b| NEMO_EARLY_LDLQ_W2_BLOCKS.contains(&b));
        let (q2, s2, gs2) =
            if use_w2_gh && let (Some(cal), Some(li)) = (lat_calib.as_ref(), lat_layer) {
                let d_gh = cal.compute_w2_gh_sqrt_weights(
                    li,
                    &h_w1_q,
                    &h_w1_s,
                    n_exp * mc.expert_hidden_dim,
                    clamp_scale,
                );
                let (q, s) = quantize_mxfp4_slab_ldlq_diag(
                    w2_fmt,
                    &h_w2_q,
                    &h_w2_s,
                    &d_gh,
                    n_exp,
                    mc.expert_latent_dim,
                    mc.expert_hidden_dim,
                    w2_gh_damp,
                );
                (q, s, 1.0)
            } else if use_early_ldlq {
                let w1_norm4 = compute_w1_row_norm4_from_mxfp4(
                    &h_w1_q,
                    &h_w1_s,
                    n_exp * mc.expert_hidden_dim,
                    mc.expert_latent_dim,
                );
                let (q, s) = quantize_mxfp4_slab_ldlq_diag(
                    MoeMatrixFormat::AbsVq8d16,
                    &h_w2_q,
                    &h_w2_s,
                    &w1_norm4,
                    n_exp,
                    mc.expert_latent_dim,
                    mc.expert_hidden_dim,
                    ABSVQ_LDLQ_DAMP,
                );
                (q, s, 1.0)
            } else {
                quantize_mxfp4_slab(
                    &h_w2_q,
                    &h_w2_s,
                    n_exp * mc.expert_latent_dim,
                    mc.expert_hidden_dim,
                    w2_fmt,
                    gshift,
                )
            };

        if recipe.contiguous_moe_slabs() {
            for (tag, fmt, rows, q, s) in [
                ("w1", w1_fmt, mc.expert_hidden_dim, q1, s1),
                ("w2", w2_fmt, mc.expert_latent_dim, q2, s2),
            ] {
                let s_dtype = match fmt {
                    MoeMatrixFormat::Mxfp4 => "U8",
                    MoeMatrixFormat::Nvfp4 => "F8_E4M3",
                    _ => "F16",
                };
                let q_cols = q.len() / (n_exp * rows);
                let s_cols = s.len() / (n_exp * rows * if s_dtype == "F16" { 2 } else { 1 });
                writer.push_with_limit(
                    format!("{raw_prefix}.{tag}.weight"),
                    "U8".to_owned(),
                    vec![n_exp, rows, q_cols],
                    q,
                    MAX_SHARD_BYTES,
                )?;
                writer.push_with_limit(
                    format!("{raw_prefix}.{tag}.scale"),
                    s_dtype.to_owned(),
                    vec![n_exp, rows, s_cols],
                    s,
                    MAX_SHARD_BYTES,
                )?;
            }
        } else {
            for (tag, rows, cols, q, s, gs) in [
                (
                    "w1",
                    mc.expert_hidden_dim,
                    mc.expert_latent_dim,
                    &q1,
                    &s1,
                    gs1,
                ),
                (
                    "w2",
                    mc.expert_latent_dim,
                    mc.expert_hidden_dim,
                    &q2,
                    &s2,
                    gs2,
                ),
            ] {
                let (qr, sr) = (rows * (cols / 2), rows * (cols / 16));
                for e in 0..n_exp {
                    writer.push_with_limit(
                        format!("{raw_prefix}.{e}.{tag}.weight"),
                        "U8".to_owned(),
                        vec![rows, cols / 2],
                        q[e * qr..(e + 1) * qr].to_vec(),
                        MAX_SHARD_BYTES,
                    )?;
                    writer.push_with_limit(
                        format!("{raw_prefix}.{e}.{tag}.weight_scale"),
                        "F8_E4M3".to_owned(),
                        vec![rows, cols / 16],
                        s[e * sr..(e + 1) * sr].to_vec(),
                        MAX_SHARD_BYTES,
                    )?;
                }
                writer.push_with_limit(
                    format!("{raw_prefix}.{tag}.weight_scale_2"),
                    "F32".to_owned(),
                    vec![1],
                    gs.to_le_bytes().to_vec(),
                    MAX_SHARD_BYTES,
                )?;
            }
        }

        let spec = BlockMoeQuantSpec {
            w1: w1_fmt,
            w2: w2_fmt,
            group_shift: Some(gshift),
            w1_global_scale: gs1,
            w2_global_scale: gs2,
        };
        eprintln!(
            "[pack]   {raw_prefix:<24} | W1={w1_fmt:?} (gs={gs1:.4e}) | W2={w2_fmt:?} (gs={gs2:.4e}) | {:.1}s",
            t0.elapsed().as_secs_f64()
        );
        Ok(spec)
    };

    for spec in &specs {
        if spec.ffn != Mistral5FfnType::Moe {
            continue;
        }
        let b = spec.block_idx;
        let &sub = block_to_moe_sublayer
            .get(&b)
            .with_context(|| format!("missing raw sublayer index for MoE block {b}"))?;
        let blk_spec = pack_one_moe(
            &mut writer,
            &format!("blocks.{b}.mlp.experts"),
            &format!("layers.{sub}.experts"),
            Some(b),
        )?;
        manifest_layers.insert(b.to_string(), blk_spec);
    }

    let mtp_moe = if by_canon.contains_key("mtp_layers.0.experts.0.w1.weight") {
        Some(pack_one_moe(
            &mut writer,
            "mtp_layers.0.experts",
            "mtp_layers.0.experts",
            None,
        )?)
    } else {
        None
    };

    let (num_shards, num_tensors, total_weight_bytes) = writer.finish()?;
    let manifest = SiphonQuantManifest {
        format: "siphon-mistral5-v1".to_owned(),
        recipe: recipe_id.to_owned(),
        dense_precision: if recipe.quantize_dense_int8() {
            "int8"
        } else {
            "bf16"
        }
        .to_owned(),
        default_kv_precision: recipe.default_kv_precision(),
        moe_group_shift: moe_prec.group_shift(),
        contiguous_moe_slabs: recipe.contiguous_moe_slabs(),
        moe_layers: manifest_layers,
        mtp_moe,
    };
    fs::write(
        dst_dir.join("siphon_quant.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;

    let elapsed = t0.elapsed().as_secs_f64();
    eprintln!(
        "[pack] DONE: {recipe_id} | {num_shards} shards, {num_tensors} tensors, {:.2} GiB total in {elapsed:.1}s -> {}",
        total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        dst_dir.display()
    );
    Ok(PackSummary {
        recipe: recipe_id.to_owned(),
        num_shards,
        num_tensors,
        total_weight_bytes,
        elapsed_secs: elapsed,
    })
}
