//! Ultra-light DFly-2 drafter FP8-B32-UE8M0 + optional AbsVQ expert checkpoint packer.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    time::Instant,
};

use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};

use super::{
    MAX_MISC_SHARD_BYTES, ShardReaderPool, StreamingShardWriter, StreamingSourceIndex,
    copy_metadata_assets,
};
use siphon_runtime::{
    absvq::quantize_mxfp4_slab_to_absvq4d256,
    decoder_engine::transport::f32_to_fp8_e4m3,
    nvfp4_host::{bf16_bits_to_f32, fp8_e4m3_to_f32, ue8m0_to_f32},
};

// ---------------------------------------------------------------------------
// Ultra-Light DFly-2 Dense FP8-B32 UE8M0 + Optional AbsVQ Expert Packer
// ---------------------------------------------------------------------------

/// Manifest format identifier stored in `siphon_dfly2_quant.json`.
pub const DFLY2_MANIFEST_FORMAT: &str = "siphon-dfly2-v1";
/// Manifest filename written into packed DFly-2 output directories.
pub const DFLY2_MANIFEST_FILENAME: &str = "siphon_dfly2_quant.json";
/// Default element-count threshold (`1,048,576` elements = `2 MiB` BF16) above which 2D `BF16`
/// DFly-2 linear weights with `cols % 32 == 0` are quantized to FP8-E4M3 block-32×32 UE8M0.
pub const DFLY2_DEFAULT_FP8_MIN_NUMEL: usize = 1_048_576;

/// Configuration controlling [`pack_dfly2_dir_with_config`] and [`pack_dfly2_dir`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dfly2QuantConfig {
    /// Minimum element count (`rows * cols`) for a 2D `BF16` linear `*.weight` matrix
    /// (with `cols % 32 == 0`) to be quantized to FP8-E4M3 block-32×32 UE8M0.
    pub dense_fp8_min_numel: usize,
    /// When `true`, converts MXFP4 routed experts (`*.ffn.experts.{E}.w{1,2,3}.{weight,scale}`)
    /// into contiguous `AbsVq4d256` slabs (`~25–28%` smaller footprint than MXFP4).
    pub quantize_experts_absvq: bool,
    /// Log2 scale group size for optional `AbsVq4d256` expert quantization (`8` = g256).
    pub absvq_group_shift: u32,
}

impl Default for Dfly2QuantConfig {
    fn default() -> Self {
        Self {
            dense_fp8_min_numel: DFLY2_DEFAULT_FP8_MIN_NUMEL,
            quantize_experts_absvq: false,
            absvq_group_shift: 8,
        }
    }
}

impl Dfly2QuantConfig {
    /// Dense FP8-E4M3 block-32 UE8M0 quantization only (preserves MXFP4 experts verbatim).
    #[must_use]
    pub const fn dense_fp8_only() -> Self {
        Self {
            dense_fp8_min_numel: DFLY2_DEFAULT_FP8_MIN_NUMEL,
            quantize_experts_absvq: false,
            absvq_group_shift: 8,
        }
    }

    /// Dense FP8-E4M3 block-32 UE8M0 quantization plus `AbsVq4d256` (g256) routed experts.
    #[must_use]
    pub const fn dense_fp8_with_absvq() -> Self {
        Self {
            dense_fp8_min_numel: DFLY2_DEFAULT_FP8_MIN_NUMEL,
            quantize_experts_absvq: true,
            absvq_group_shift: 8,
        }
    }
}

/// Manifest written to `siphon_dfly2_quant.json` describing a packed DFly-2 drafter directory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dfly2QuantManifest {
    /// Format version tag (`"siphon-dfly2-v1"`).
    pub format: String,
    /// Dense linear quantization format (`"fp8_e4m3_b32_ue8m0"`).
    pub dense_format: String,
    /// Scale tensor suffix paired with each quantized `{prefix}.weight` (`"scale"` — consumed
    /// natively by `Dsv41LinearWeight::Fp8B32Ue8m0` and `laminar_gemm_fp8_b32_ue8m0_bf16`).
    pub dense_scale_suffix: String,
    /// 2D block tiling `(rows, cols)` sharing one UE8M0 scale byte (`[32, 32]`).
    pub dense_block_size: [usize; 2],
    /// Minimum element count threshold applied when selecting dense BF16 matrices.
    pub dense_fp8_min_numel: usize,
    /// Routed expert format (`"mxfp4"` or `"absvq4d256"`).
    pub experts_format: String,
    /// Log2 scale group size when `experts_format == "absvq4d256"`.
    #[serde(default)]
    pub absvq_group_shift: Option<u32>,
    /// Whether routed experts are stored as contiguous per-layer slabs.
    pub contiguous_moe_slabs: bool,
    /// Sorted list of dense weight tensor names quantized to FP8-B32 UE8M0.
    pub quantized_dense_tensors: Vec<String>,
    /// Count of quantized dense linear matrices.
    pub num_quantized_dense: usize,
    /// Total original BF16 bytes across quantized dense matrices.
    pub dense_bf16_bytes_before: u64,
    /// Total packed FP8 + UE8M0 scale bytes across quantized dense matrices.
    pub dense_fp8_bytes_after: u64,
    /// Mean SQNR (dB) across all quantized dense matrices.
    pub mean_dense_sqnr_db: f64,
    /// Minimum SQNR (dB) across all quantized dense matrices.
    pub min_dense_sqnr_db: f64,
    /// Total source routed-expert bytes processed.
    pub expert_bytes_before: u64,
    /// Total output routed-expert bytes written.
    pub expert_bytes_after: u64,
}

impl Dfly2QuantManifest {
    /// Loads `siphon_dfly2_quant.json` from `model_dir`, returning `Ok(None)` if absent.
    pub fn load_optional(model_dir: &Path) -> Result<Option<Self>> {
        let path = model_dir.join(DFLY2_MANIFEST_FILENAME);
        if !path.is_file() {
            return Ok(None);
        }
        Self::load(model_dir).map(Some)
    }

    /// Loads and validates `siphon_dfly2_quant.json` from `model_dir`.
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join(DFLY2_MANIFEST_FILENAME);
        let text =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let parsed: Self =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        ensure!(
            parsed.format == DFLY2_MANIFEST_FORMAT,
            "unsupported DFly-2 quant manifest format `{}` (expected `{DFLY2_MANIFEST_FORMAT}`)",
            parsed.format
        );
        Ok(parsed)
    }
}

/// Summary returned by [`pack_dfly2_dir`] and [`pack_dfly2_dir_with_config`].
#[derive(Debug, Clone)]
pub struct Dfly2PackSummary {
    /// Number of `.safetensors` output shards written.
    pub num_shards: usize,
    /// Total tensors recorded in `model.safetensors.index.json`.
    pub num_tensors: usize,
    /// Number of 2D BF16 dense matrices quantized to FP8-E4M3 block-32×32 UE8M0.
    pub num_quantized_dense: usize,
    /// Number of contiguous `AbsVq4d256` routed-expert slabs written (`0` if MXFP4 kept verbatim).
    pub num_absvq_expert_slabs: usize,
    /// Total source tensor bytes across the input DFly-2 directory.
    pub src_total_bytes: u64,
    /// Total output tensor bytes written to `dst_dir`.
    pub dst_total_bytes: u64,
    /// Original BF16 byte footprint of quantized dense matrices.
    pub dense_bf16_bytes_before: u64,
    /// Packed FP8 + UE8M0 scale byte footprint of quantized dense matrices.
    pub dense_fp8_bytes_after: u64,
    /// Mean SQNR (dB) across quantized dense matrices (`0.0` if none quantized).
    pub mean_dense_sqnr_db: f64,
    /// Minimum SQNR (dB) across quantized dense matrices (`0.0` if none quantized).
    pub min_dense_sqnr_db: f64,
    /// Elapsed wall-clock seconds.
    pub elapsed_secs: f64,
}

/// Quantizes a row-major 2D `BF16` matrix (`[rows, cols]`, `cols % 32 == 0`) into DeepSeek-V4.1's
/// native **FP8-E4M3 block-32×32 UE8M0** format consumed directly by
/// `laminar_gemm_fp8_b32_ue8m0_bf16` (`weight`: `F8_E4M3 [rows, cols]`, `scale`: `F8_E8M0
/// [ceil(rows/32), cols/32]`).
///
/// Returns `(fp8_weights, ue8m0_scales, sqnr_db)`.
pub fn quantize_bf16_to_fp8_b32_ue8m0(
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u8>, f64)> {
    ensure!(
        rows > 0 && cols > 0 && cols.is_multiple_of(32),
        "quantize_bf16_to_fp8_b32_ue8m0 requires rows > 0 and cols > 0 multiple of 32 \
         (got [{rows}, {cols}])"
    );
    let expected_bytes = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| anyhow::anyhow!("BF16 byte size overflow for [{rows}, {cols}]"))?;
    ensure!(
        bf16_bytes.len() == expected_bytes,
        "BF16 buffer len ({}) != rows * cols * 2 ({expected_bytes})",
        bf16_bytes.len()
    );

    let s_rows = rows.div_ceil(32);
    let s_cols = cols / 32;
    let mut fp8_weights = vec![0u8; rows * cols];
    let mut ue8m0_scales = vec![127u8; s_rows * s_cols];
    let bf16_chunks = bf16_bytes.as_chunks::<2>().0;

    let mut sig_energy = 0.0_f64;
    let mut err_energy = 0.0_f64;

    for rb in 0..s_rows {
        let r0 = rb * 32;
        let r1 = (r0 + 32).min(rows);
        for cb in 0..s_cols {
            let c0 = cb * 32;
            let c1 = c0 + 32;

            // Pass 1: find 32x32 block absmax.
            let mut absmax = 0.0_f32;
            for r in r0..r1 {
                let row_off = r * cols;
                for c in c0..c1 {
                    let v = bf16_bits_to_f32(u16::from_le_bytes(bf16_chunks[row_off + c]));
                    let a = v.abs();
                    if a.is_finite() && a > absmax {
                        absmax = a;
                    }
                }
            }

            // Choose smallest power-of-2 UE8M0 scale = 2^e >= absmax / 448.0 so max |v / sc| <= 448.
            let (scale_byte, scale_f32, inv_scale) = if absmax <= 0.0 {
                (127u8, 1.0_f32, 1.0_f32)
            } else {
                let raw_exp = (absmax / 448.0_f32).log2().ceil();
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "clamped exponent fits cleanly into i32"
                )]
                let e = (raw_exp as i32).clamp(-127, 127);
                #[expect(clippy::cast_sign_loss, reason = "e + 127 is strictly in 0..=254")]
                let sb = (e + 127) as u8;
                let sc = ue8m0_to_f32(sb);
                (sb, sc, 1.0_f32 / sc)
            };
            ue8m0_scales[rb * s_cols + cb] = scale_byte;

            // Pass 2: quantize to FP8-E4M3FN and accumulate exact SQNR against BF16 input.
            for r in r0..r1 {
                let row_off = r * cols;
                for c in c0..c1 {
                    let v = bf16_bits_to_f32(u16::from_le_bytes(bf16_chunks[row_off + c]));
                    let q = f32_to_fp8_e4m3(v * inv_scale);
                    fp8_weights[row_off + c] = q;
                    let recon = fp8_e4m3_to_f32(q) * scale_f32;
                    let vf = f64::from(v);
                    let df = vf - f64::from(recon);
                    sig_energy += vf * vf;
                    err_energy += df * df;
                }
            }
        }
    }

    let sqnr_db = if sig_energy <= 0.0 {
        f64::INFINITY
    } else if err_energy <= 1e-30 {
        120.0
    } else {
        10.0 * (sig_energy / err_energy).log10()
    };

    Ok((fp8_weights, ue8m0_scales, sqnr_db))
}

/// Dequantizes a block-32×32 FP8-E4M3 + UE8M0 matrix back to `f32` (matching
/// `Dsv41LinearWeight::Fp8B32Ue8m0` bit-for-bit).
pub fn dequantize_fp8_b32_ue8m0_to_f32(
    weight: &[u8],
    scale: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    ensure!(
        weight.len() == rows * cols,
        "FP8 weight len ({}) != rows * cols ({})",
        weight.len(),
        rows * cols
    );
    let s_rows = rows.div_ceil(32);
    let s_cols = cols.div_ceil(32);
    ensure!(
        scale.len() == s_rows * s_cols,
        "UE8M0 scale len ({}) != ceil(rows/32) * ceil(cols/32) ({})",
        scale.len(),
        s_rows * s_cols
    );
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let s_row = (r / 32) * s_cols;
        let w_row = &weight[r * cols..(r + 1) * cols];
        let o_row = &mut out[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let sc = ue8m0_to_f32(scale[s_row + c / 32]);
            o_row[c] = fp8_e4m3_to_f32(w_row[c]) * sc;
        }
    }
    Ok(out)
}

/// Parses a DFly-2 routed expert tensor name such as
/// `model.layers.<L>.ffn.experts.<E>.w{1,2,3}.{weight,scale}` (or without the `model.` prefix),
/// returning `(layer_prefix, expert_idx, proj, suffix)`.
fn parse_dfly2_expert_tensor(name: &str) -> Option<(String, usize, String, String)> {
    let marker = ".ffn.experts.";
    let idx = name.find(marker)?;
    let layer_prefix = &name[..idx];
    let rest = &name[idx + marker.len()..];
    let dot1 = rest.find('.')?;
    let expert_idx: usize = rest[..dot1].parse().ok()?;
    let after_e = &rest[dot1 + 1..];
    let dot2 = after_e.find('.')?;
    let proj = &after_e[..dot2];
    if !matches!(proj, "w1" | "w2" | "w3") {
        return None;
    }
    let suffix = &after_e[dot2 + 1..];
    if !matches!(suffix, "weight" | "scale") {
        return None;
    }
    Some((
        layer_prefix.to_owned(),
        expert_idx,
        proj.to_owned(),
        suffix.to_owned(),
    ))
}

/// Packs a DFly-2 drafter directory (`AngelSlim/DS-V4.1-Flash-DFly2-B6`) with default FP8-B32
/// UE8M0 dense quantization (`numel >= 1_048_576`, `cols % 32 == 0`) and optional `AbsVq4d256`
/// routed-expert quantization (`quantize_experts_absvq`).
///
/// Cuts DFly-2 dense memory traffic by **`2.0×`** (`~1.616 GB -> 0.81 GB`) with **`> 30 dB` SQNR**
/// in the exact `{prefix}.weight` (`F8_E4M3`) + `{prefix}.scale` (`F8_E8M0`) layout consumed
/// natively by `Dsv41LinearWeight::Fp8B32Ue8m0` and `laminar_gemm_fp8_b32_ue8m0_bf16`.
pub fn pack_dfly2_dir(
    src_dir: &Path,
    dst_dir: &Path,
    quantize_experts_absvq: bool,
) -> Result<Dfly2PackSummary> {
    let cfg = Dfly2QuantConfig {
        quantize_experts_absvq,
        ..Dfly2QuantConfig::default()
    };
    pack_dfly2_dir_with_config(src_dir, dst_dir, &cfg)
}

/// Packs a DFly-2 drafter directory using an explicit [`Dfly2QuantConfig`].
#[expect(
    clippy::too_many_lines,
    reason = "streams dense FP8-B32 UE8M0 quantization, verbatim small tensors, optional MXFP4->AbsVq4d256 expert slabs, index, config, and manifest"
)]
pub fn pack_dfly2_dir_with_config(
    src_dir: &Path,
    dst_dir: &Path,
    cfg: &Dfly2QuantConfig,
) -> Result<Dfly2PackSummary> {
    let t0 = Instant::now();
    let src_index = StreamingSourceIndex::open(src_dir)?;
    let mut writer = StreamingShardWriter::new(dst_dir)?;
    let mut pool = ShardReaderPool::new();

    // Group MXFP4 routed experts if `quantize_experts_absvq` is requested.
    let mut expert_groups: BTreeMap<(String, String), BTreeMap<(usize, String), String>> =
        BTreeMap::new();
    let mut handled_expert_keys: BTreeSet<String> = BTreeSet::new();
    let mut src_total_bytes = 0u64;

    for (name, loc) in &src_index.tensors {
        src_total_bytes += loc.byte_len as u64;
        if let Some((layer_prefix, e, proj, suffix)) = parse_dfly2_expert_tensor(name)
            && cfg.quantize_experts_absvq
        {
            expert_groups
                .entry((layer_prefix, proj))
                .or_default()
                .insert((e, suffix), name.clone());
            handled_expert_keys.insert(name.clone());
        }
    }

    let mut quantized_dense_tensors: Vec<String> = Vec::new();
    let mut dense_bf16_bytes_before = 0u64;
    let mut dense_fp8_bytes_after = 0u64;
    let mut sqnr_sum = 0.0_f64;
    let mut min_dense_sqnr_db = f64::INFINITY;
    let mut expert_bytes_before = 0u64;
    let mut expert_bytes_after = 0u64;

    // 1. Stream all non-AbsVQ-grouped tensors: quantize qualifying 2D BF16 linears to FP8-B32
    //    UE8M0 and copy small tensors / norms / biases / verbatim MXFP4 experts unchanged.
    for (name, loc) in &src_index.tensors {
        if handled_expert_keys.contains(name) {
            continue;
        }
        let is_mxfp4_expert = parse_dfly2_expert_tensor(name).is_some();
        if is_mxfp4_expert {
            expert_bytes_before += loc.byte_len as u64;
            expert_bytes_after += loc.byte_len as u64;
        }

        let is_excluded_name = matches!(
            name.as_str(),
            "embed.weight"
                | "model.embed.weight"
                | "model.embed_tokens.weight"
                | "head.weight"
                | "lm_head.weight"
        );
        let maybe_prefix = name.strip_suffix(".weight");
        let qualifies_dense_fp8 = !is_mxfp4_expert
            && !is_excluded_name
            && loc.dtype == "BF16"
            && loc.shape.len() == 2
            && loc.shape[0] > 0
            && loc.shape[1] > 0
            && loc.shape[1].is_multiple_of(32)
            && loc.shape[0].saturating_mul(loc.shape[1]) >= cfg.dense_fp8_min_numel
            && maybe_prefix.is_some_and(|p| !src_index.tensors.contains_key(&format!("{p}.scale")));

        if qualifies_dense_fp8 {
            let prefix = maybe_prefix.expect("checked is_some");
            let rows = loc.shape[0];
            let cols = loc.shape[1];
            let bf16_bytes = pool.read_tensor_bytes(loc)?;
            let (fp8_q, ue8m0_s, sqnr_db) = quantize_bf16_to_fp8_b32_ue8m0(&bf16_bytes, rows, cols)
                .with_context(|| format!("quantizing DFly-2 dense weight `{name}`"))?;

            dense_bf16_bytes_before += bf16_bytes.len() as u64;
            dense_fp8_bytes_after += (fp8_q.len() + ue8m0_s.len()) as u64;
            if sqnr_db.is_finite() {
                sqnr_sum += sqnr_db;
                min_dense_sqnr_db = min_dense_sqnr_db.min(sqnr_db);
            }
            quantized_dense_tensors.push(name.clone());

            writer.push_with_limit(
                name.clone(),
                "F8_E4M3".to_owned(),
                vec![rows, cols],
                fp8_q,
                MAX_MISC_SHARD_BYTES,
            )?;
            writer.push_with_limit(
                format!("{prefix}.scale"),
                "F8_E8M0".to_owned(),
                vec![rows.div_ceil(32), cols / 32],
                ue8m0_s,
                MAX_MISC_SHARD_BYTES,
            )?;
        } else {
            let data = pool.read_tensor_bytes(loc)?;
            writer.push_with_limit(
                name.clone(),
                loc.dtype.clone(),
                loc.shape.clone(),
                data,
                MAX_MISC_SHARD_BYTES,
            )?;
        }
    }

    // 2. Optional MXFP4 -> AbsVq4d256 contiguous routed-expert slab conversion.
    let mut num_absvq_expert_slabs = 0usize;
    if cfg.quantize_experts_absvq {
        for ((layer_prefix, proj), exp_map) in &expert_groups {
            let n_experts = exp_map.keys().map(|(e, _)| *e).max().map_or(0, |m| m + 1);
            ensure!(
                n_experts > 0,
                "{layer_prefix}.{proj}: empty DFly-2 expert group"
            );
            let first_w_key = exp_map
                .get(&(0, "weight".to_owned()))
                .ok_or_else(|| anyhow::anyhow!("{layer_prefix}.{proj}: missing expert 0 weight"))?;
            let first_w_loc = &src_index.tensors[first_w_key];
            ensure!(
                first_w_loc.shape.len() == 2,
                "{first_w_key} must be 2D (got {:?})",
                first_w_loc.shape
            );
            let out_dim = first_w_loc.shape[0];
            let packed_k = first_w_loc.shape[1];
            let in_dim = packed_k * 2;
            let s_cols = in_dim / 32;
            ensure!(
                in_dim.is_multiple_of(256),
                "{layer_prefix}.{proj}: in_dim ({in_dim}) must be a multiple of 256 for AbsVq4d256"
            );

            let q_stride = out_dim * packed_k;
            let s_stride = out_dim * s_cols;
            let mut mxfp4_q = vec![0u8; n_experts * q_stride];
            let mut mxfp4_s = vec![0u8; n_experts * s_stride];

            for e in 0..n_experts {
                let wk = exp_map.get(&(e, "weight".to_owned())).ok_or_else(|| {
                    anyhow::anyhow!("{layer_prefix}.{proj}: missing expert {e} weight")
                })?;
                let sk = exp_map.get(&(e, "scale".to_owned())).ok_or_else(|| {
                    anyhow::anyhow!("{layer_prefix}.{proj}: missing expert {e} scale")
                })?;
                let weight_loc = &src_index.tensors[wk];
                let scale_loc = &src_index.tensors[sk];
                ensure!(
                    weight_loc.shape == [out_dim, packed_k],
                    "{wk} shape {:?} != [{out_dim}, {packed_k}]",
                    weight_loc.shape
                );
                ensure!(
                    scale_loc.shape == [out_dim, s_cols],
                    "{sk} shape {:?} != [{out_dim}, {s_cols}]",
                    scale_loc.shape
                );
                expert_bytes_before += (weight_loc.byte_len + scale_loc.byte_len) as u64;
                pool.read_tensor_into(weight_loc, &mut mxfp4_q[e * q_stride..(e + 1) * q_stride])?;
                pool.read_tensor_into(scale_loc, &mut mxfp4_s[e * s_stride..(e + 1) * s_stride])?;
            }

            let (q_bytes, s_bytes) = quantize_mxfp4_slab_to_absvq4d256(
                &mxfp4_q,
                &mxfp4_s,
                n_experts * out_dim,
                in_dim,
                cfg.absvq_group_shift,
            );
            expert_bytes_after += (q_bytes.len() + s_bytes.len()) as u64;

            writer.push_with_limit(
                format!("{layer_prefix}.ffn.experts.{proj}.weight"),
                "U8".to_owned(),
                vec![n_experts, out_dim, (in_dim / 256) * 96],
                q_bytes,
                MAX_MISC_SHARD_BYTES,
            )?;
            writer.push_with_limit(
                format!("{layer_prefix}.ffn.experts.{proj}.scale"),
                "F16".to_owned(),
                vec![n_experts, out_dim, in_dim >> cfg.absvq_group_shift],
                s_bytes,
                MAX_MISC_SHARD_BYTES,
            )?;
            num_absvq_expert_slabs += 1;
        }
    }

    let (num_shards, num_tensors, dst_total_bytes) = writer.finish()?;
    let num_quantized_dense = quantized_dense_tensors.len();
    let (mean_dense_sqnr_db, min_dense_sqnr_db) = if num_quantized_dense == 0 {
        (0.0, 0.0)
    } else {
        let min_val = if min_dense_sqnr_db.is_finite() {
            min_dense_sqnr_db
        } else {
            120.0
        };
        (sqnr_sum / (num_quantized_dense as f64), min_val)
    };

    let manifest = Dfly2QuantManifest {
        format: DFLY2_MANIFEST_FORMAT.to_owned(),
        dense_format: "fp8_e4m3_b32_ue8m0".to_owned(),
        dense_scale_suffix: "scale".to_owned(),
        dense_block_size: [32, 32],
        dense_fp8_min_numel: cfg.dense_fp8_min_numel,
        experts_format: if cfg.quantize_experts_absvq && num_absvq_expert_slabs > 0 {
            "absvq4d256".to_owned()
        } else {
            "mxfp4".to_owned()
        },
        absvq_group_shift: (cfg.quantize_experts_absvq && num_absvq_expert_slabs > 0)
            .then_some(cfg.absvq_group_shift),
        contiguous_moe_slabs: cfg.quantize_experts_absvq && num_absvq_expert_slabs > 0,
        quantized_dense_tensors,
        num_quantized_dense,
        dense_bf16_bytes_before,
        dense_fp8_bytes_after,
        mean_dense_sqnr_db,
        min_dense_sqnr_db,
        expert_bytes_before,
        expert_bytes_after,
    };
    fs::write(
        dst_dir.join(DFLY2_MANIFEST_FILENAME),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    copy_metadata_assets(src_dir, dst_dir)?;

    Ok(Dfly2PackSummary {
        num_shards,
        num_tensors,
        num_quantized_dense,
        num_absvq_expert_slabs,
        src_total_bytes,
        dst_total_bytes,
        dense_bf16_bytes_before,
        dense_fp8_bytes_after,
        mean_dense_sqnr_db,
        min_dense_sqnr_db,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}
