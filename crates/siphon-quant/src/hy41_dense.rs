//! Hardlink-preserving dense-trunk quantizer (`FP8-B128` and `NVFP4` Recipe A2) for
//! `Hy4.1-flash-INT4` checkpoints.
//!
//! Leaves all 41 layers of native `INT4-G128` routed experts, Engram tables, norms, routers,
//! `kv_b_proj`, and `embed_tokens` untouched — hardlinking unmodified `.safetensors` shards so
//! packing a 215 GiB checkpoint only writes the dense-trunk shards (~4–7 GiB real disk).

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    time::Instant,
};

use anyhow::{Context as _, Result, bail, ensure};
use half::f16;
use siphon_runtime::{
    decoder_engine::transport::f32_to_fp8_e4m3,
    dsv41::weights::{Dsv41LinearWeight, quantize_linear_to_nvfp4},
    nvfp4_host::{E2M1_LUT, bf16_bits_to_f32, fp8_e4m3_to_f32},
};

use crate::streaming_io::{
    IndexFile, IndexMetadata, PendingTensor, ShardReaderPool, SrcTensorLoc, StreamingSourceIndex,
    copy_metadata_assets, cpu_threads, sqnr_db, write_json_pretty, write_pending_to_shard_path,
};

/// Dense-trunk quantization preset for `Hy4.1-flash-INT4`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Hy41DensePreset {
    /// Ultra-safe / near-lossless: quantizes remaining BF16 dense-trunk matrices
    /// (`shared_experts`, `routed_expert_{down,up}_proj`, `q_a_proj`, `kv_a_proj_with_mqa`,
    /// L0 dense MLP, `lm_head`) to `FP8-B128`, keeping native `FP8-B128` (`linear_gate`,
    /// `o_proj`, `q_b_proj`, `DFly2.1`), `kv_b_proj`, routers, norms, `embed_tokens`, and all
    /// `INT4-G128` routed experts untouched.
    Fp8Dense,
    /// Recipe A2 (best speed/quality mix): quantizes large MLA projections (`linear_gate`,
    /// `o_proj`, `q_b_proj`), `shared_experts`, L0 dense MLP, and `DFly2.1` drafter body to
    /// ModelOpt `NVFP4`, quantizes `lm_head`, `q_a_proj`, `kv_a_proj_with_mqa`, and
    /// `routed_expert_{down,up}_proj` to `FP8-B128`, and keeps `kv_b_proj`, routers, norms,
    /// `embed_tokens`, `DFly2.1` `lm_head`/`logit_correction`, and all `INT4-G128` routed experts
    /// untouched.
    Nvfp4Dense,
}

impl Hy41DensePreset {
    /// Parses a CLI preset string (`"fp8-dense"` or `"nvfp4-dense"` / `"a2"`).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fp8-dense" | "fp8_dense" | "fp8" => Ok(Self::Fp8Dense),
            "nvfp4-dense" | "nvfp4_dense" | "nvfp4" | "a2" | "recipe-a2" => Ok(Self::Nvfp4Dense),
            other => {
                bail!("unknown hy41-dense preset `{other}` (expected `fp8-dense` or `nvfp4-dense`)")
            }
        }
    }

    /// Canonical kebab-case preset name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp8Dense => "fp8-dense",
            Self::Nvfp4Dense => "nvfp4-dense",
        }
    }
}

/// Target storage format for a single checkpoint weight tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DenseTargetFormat {
    /// Copy bytes verbatim (and hardlink the entire shard if every tensor in it is `Keep`).
    Keep,
    /// Quantize to block-128×128 FP8 E4M3fn (`weight` `F8_E4M3` + `weight_scale_inv` `F32`).
    Fp8B128,
    /// Quantize to ModelOpt NVFP4 (`weight` `U8` + `weight_scale` `F8_E4M3` + `weight_scale_2` `F32`).
    Nvfp4,
}

/// Summary report returned by [`pack_hy41_dense_checkpoint`].
#[derive(Debug, Clone)]
pub struct Hy41DensePackReport {
    /// Preset applied.
    pub preset: Hy41DensePreset,
    /// Number of untouched shards preserved via hardlink (or copy fallback).
    pub hardlinked_shards: usize,
    /// Number of shards rewritten with quantized dense tensors.
    pub rewritten_shards: usize,
    /// Number of dense tensors quantized to `FP8-B128`.
    pub fp8_tensors: usize,
    /// Number of dense tensors quantized to `NVFP4`.
    pub nvfp4_tensors: usize,
    /// Minimum per-tensor SQNR (dB) among quantized `FP8-B128` tensors (`None` if none).
    pub min_fp8_sqnr_db: Option<f64>,
    /// Minimum per-tensor SQNR (dB) among quantized `NVFP4` tensors (`None` if none).
    pub min_nvfp4_sqnr_db: Option<f64>,
    /// Total tensor payload bytes indexed in `model.safetensors.index.json`.
    pub total_indexed_bytes: u64,
    /// Newly written tensor bytes across rewritten shards only.
    pub rewritten_bytes: u64,
    /// Wall-clock packing duration in seconds.
    pub elapsed_secs: f64,
}

/// Classifies a `Hy4.1-flash` tensor key into its target quantization format under `preset`.
///
/// Only `*.weight` linear matrices belonging to the dense trunk (and `DFly2.1` body under
/// [`Hy41DensePreset::Nvfp4Dense`]) are selected; routed experts, Engram tables, ViT weights,
/// `kv_b_proj`, routers, norms, sinks, and `embed_tokens` always return [`DenseTargetFormat::Keep`].
#[must_use]
pub fn classify_hy41_dense_tensor(
    weight_key: &str,
    src_dtype: &str,
    preset: Hy41DensePreset,
) -> DenseTargetFormat {
    let Some(base) = weight_key.strip_suffix(".weight") else {
        return DenseTargetFormat::Keep;
    };
    let rel = base
        .strip_prefix("model.language_model.")
        .or_else(|| base.strip_prefix("language_model.model."))
        .or_else(|| base.strip_prefix("model."))
        .unwrap_or(base);

    // Explicitly skip vision, routed experts, Engram, indexer, norms, embeddings, kv_b, routers.
    if rel.starts_with("vit.")
        || rel.contains(".experts.")
        || rel.contains(".engram_layer.")
        || rel.contains(".compressed_indexer.")
        || rel.contains(".logit_correction.")
        || rel.contains(".confidence_head.")
        || rel.contains("layernorm")
        || rel.contains("embed_tokens")
        || rel.ends_with(".kv_b_proj")
        || rel.ends_with(".mlp.gate")
        || rel.rsplit('.').next() == Some("norm")
        || rel.ends_with("_norm")
    {
        return DenseTargetFormat::Keep;
    }

    // Target LM head (`lm_head.weight`; never `dfly_layers.lm_head.weight`).
    if rel == "lm_head" {
        return if src_dtype == "F8_E4M3" {
            DenseTargetFormat::Keep
        } else {
            DenseTargetFormat::Fp8B128
        };
    }

    // Target decoder layers: `layers.<L>.<subpath>`.
    if let Some(after_layers) = rel.strip_prefix("layers.")
        && let Some((_, subpath)) = after_layers.split_once('.')
    {
        return match subpath {
            // Small MLA input projections & MoE latent bottleneck projections -> FP8-B128 in both presets.
            "self_attn.q_a_proj"
            | "self_attn.kv_a_proj_with_mqa"
            | "mlp.routed_expert_down_proj"
            | "mlp.routed_expert_up_proj" => {
                if src_dtype == "F8_E4M3" {
                    DenseTargetFormat::Keep
                } else {
                    DenseTargetFormat::Fp8B128
                }
            }
            // Big MLA projections (`linear_gate`, `o_proj`, `q_b_proj`):
            // untouched in fp8-dense (41L are already native FP8-B128), NVFP4 in Recipe A2.
            "self_attn.linear_gate" | "self_attn.o_proj" | "self_attn.q_b_proj" => match preset {
                Hy41DensePreset::Fp8Dense => DenseTargetFormat::Keep,
                Hy41DensePreset::Nvfp4Dense => DenseTargetFormat::Nvfp4,
            },
            // Shared experts & Layer-0 dense MLP -> FP8-B128 in fp8-dense, NVFP4 in Recipe A2.
            "mlp.shared_experts.gate_proj"
            | "mlp.shared_experts.up_proj"
            | "mlp.shared_experts.down_proj"
            | "mlp.gate_proj"
            | "mlp.up_proj"
            | "mlp.down_proj" => match preset {
                Hy41DensePreset::Fp8Dense => {
                    if src_dtype == "F8_E4M3" {
                        DenseTargetFormat::Keep
                    } else {
                        DenseTargetFormat::Fp8B128
                    }
                }
                Hy41DensePreset::Nvfp4Dense => DenseTargetFormat::Nvfp4,
            },
            _ => DenseTargetFormat::Keep,
        };
    }

    // Bundled DFly2.1 drafter body: untouched in `fp8-dense`, NVFP4/FP8-B128 in Recipe A2.
    if let Some(after_dfly) = rel.strip_prefix("dfly_layers.") {
        if preset == Hy41DensePreset::Fp8Dense {
            return DenseTargetFormat::Keep;
        }
        if after_dfly == "mtp_fusion.eh_proj" {
            return DenseTargetFormat::Nvfp4;
        }
        if let Some((first, subpath)) = after_dfly.split_once('.')
            && first.bytes().all(|b| b.is_ascii_digit())
        {
            return match subpath {
                "self_attn.linear_gate"
                | "self_attn.o_proj"
                | "self_attn.q_b_proj"
                | "mlp.gate_proj"
                | "mlp.up_proj"
                | "mlp.down_proj" => DenseTargetFormat::Nvfp4,
                "self_attn.q_a_proj" | "self_attn.kv_a_proj_with_mqa" => {
                    if src_dtype == "F8_E4M3" {
                        DenseTargetFormat::Keep
                    } else {
                        DenseTargetFormat::Fp8B128
                    }
                }
                _ => DenseTargetFormat::Keep,
            };
        }
    }

    DenseTargetFormat::Keep
}

/// Quantizes a row-major FP32 matrix `[out_dim, in_dim]` into block-128×128 FP8 E4M3fn
/// (`q: [out_dim, in_dim]` `F8_E4M3` + `scale_inv: [ceil(out_dim/128), ceil(in_dim/128)]` `F32`),
/// returning `(q, scale_inv, sqnr_db)`.
#[must_use]
pub fn quantize_f32_to_fp8_b128(
    vals: &[f32],
    out_dim: usize,
    in_dim: usize,
) -> (Vec<u8>, Vec<f32>, f64) {
    debug_assert_eq!(vals.len(), out_dim * in_dim);
    let n_blk = out_dim.div_ceil(128);
    let k_blk = in_dim.div_ceil(128);
    let mut q = vec![0u8; out_dim * in_dim];
    let mut scales = vec![1.0_f32; n_blk * k_blk];

    let n_threads = cpu_threads(n_blk, usize::MAX);
    let blk_rows_per_t = n_blk.div_ceil(n_threads);

    let (sig_sq, err_sq) = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        let mut q_rem = q.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut br0 = 0usize;

        while br0 < n_blk {
            let take_br = blk_rows_per_t.min(n_blk - br0);
            let r0 = br0 * 128;
            let r1 = ((br0 + take_br) * 128).min(out_dim);
            let take_rows = r1 - r0;
            let (q_chunk, q_next) = q_rem.split_at_mut(take_rows * in_dim);
            let (s_chunk, s_next) = s_rem.split_at_mut(take_br * k_blk);
            let src_chunk = &vals[r0 * in_dim..r1 * in_dim];
            q_rem = q_next;
            s_rem = s_next;
            br0 += take_br;

            handles.push(scope.spawn(move || {
                let mut local_sig = 0.0_f64;
                let mut local_err = 0.0_f64;
                for lbr in 0..take_br {
                    let lr0 = lbr * 128;
                    let lr1 = (lr0 + 128).min(take_rows);
                    for bc in 0..k_blk {
                        let c0 = bc * 128;
                        let c1 = (c0 + 128).min(in_dim);
                        let mut amax = 0.0_f32;
                        for r in lr0..lr1 {
                            let row = &src_chunk[r * in_dim..r * in_dim + in_dim];
                            for &v in &row[c0..c1] {
                                let a = v.abs();
                                if a.is_finite() && a > amax {
                                    amax = a;
                                }
                            }
                        }
                        if amax <= 0.0 {
                            s_chunk[lbr * k_blk + bc] = 1.0_f32;
                            continue;
                        }
                        let scale = (amax / 448.0_f32).max(1e-12_f32);
                        let inv_scale = 1.0_f32 / scale;
                        s_chunk[lbr * k_blk + bc] = scale;
                        for r in lr0..lr1 {
                            let s_row = &src_chunk[r * in_dim..r * in_dim + in_dim];
                            let q_row = &mut q_chunk[r * in_dim..r * in_dim + in_dim];
                            for c in c0..c1 {
                                let v = s_row[c];
                                let qb = f32_to_fp8_e4m3(v * inv_scale);
                                q_row[c] = qb;
                                let recon = fp8_e4m3_to_f32(qb) * scale;
                                let vf = f64::from(v);
                                let diff = vf - f64::from(recon);
                                local_sig += vf * vf;
                                local_err += diff * diff;
                            }
                        }
                    }
                }
                (local_sig, local_err)
            }));
        }

        let mut total_sig = 0.0_f64;
        let mut total_err = 0.0_f64;
        for h in handles {
            let (s, e) = h.join().expect("fp8-b128 quant worker panicked");
            total_sig += s;
            total_err += e;
        }
        (total_sig, total_err)
    });

    (q, scales, sqnr_db(sig_sq, err_sq))
}

/// Computes SQNR (dB) of a ModelOpt NVFP4 matrix against its FP32 reference.
fn nvfp4_sqnr_db(
    vals: &[f32],
    weight: &[u8],
    scale: &[u8],
    gs2: f32,
    out_dim: usize,
    in_dim: usize,
) -> f64 {
    let w_stride = in_dim / 2;
    let s_stride = in_dim / 16;
    let mut sig_sq = 0.0_f64;
    let mut err_sq = 0.0_f64;
    for r in 0..out_dim {
        let src_row = &vals[r * in_dim..(r + 1) * in_dim];
        let w_row = &weight[r * w_stride..(r + 1) * w_stride];
        let s_row = &scale[r * s_stride..(r + 1) * s_stride];
        for (blk, &sb) in s_row.iter().enumerate() {
            let sc = fp8_e4m3_to_f32(sb) * gs2;
            let c0 = blk * 16;
            for p in 0..8 {
                let byte = w_row[blk * 8 + p];
                let v0 = f64::from(src_row[c0 + p * 2]);
                let v1 = f64::from(src_row[c0 + p * 2 + 1]);
                let r0 = f64::from(E2M1_LUT[usize::from(byte & 0x0F)] * sc);
                let r1 = f64::from(E2M1_LUT[usize::from((byte >> 4) & 0x0F)] * sc);
                sig_sq += v0 * v0 + v1 * v1;
                let d0 = v0 - r0;
                let d1 = v1 - r1;
                err_sq += d0 * d0 + d1 * d1;
            }
        }
    }
    sqnr_db(sig_sq, err_sq)
}

/// Finds an accompanying FP8-B128 scale tensor key for `base`, if present.
fn find_fp8_scale_sidecar(src_index: &StreamingSourceIndex, base: &str) -> Option<String> {
    ["weight_scale_inv", "weight_scale", "scale"]
        .iter()
        .map(|suf| format!("{base}.{suf}"))
        .find(|cand| src_index.tensors.contains_key(cand))
}

/// Decodes a raw floating-point byte slice (`BF16`, `F16`, or `F32`) into `Vec<f32>`.
fn decode_float_bytes_to_f32(dtype: &str, bytes: &[u8], name: &str) -> Result<Vec<f32>> {
    match dtype {
        "BF16" => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect()),
        "F16" => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c).to_f32())
            .collect()),
        "F32" => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        other => bail!("unsupported floating dtype `{other}` for `{name}`"),
    }
}

/// Reads and dequantizes a 2D source linear weight (`BF16`, `F16`, `F32`, or `F8_E4M3` +
/// block-128×128 scale in `BF16`/`F16`/`F32`) into row-major FP32 `[out_dim, in_dim]`.
fn read_source_linear_f32(
    weight_key: &str,
    src_index: &StreamingSourceIndex,
    pool: &mut ShardReaderPool,
) -> Result<(Vec<f32>, usize, usize)> {
    let loc = src_index
        .tensors
        .get(weight_key)
        .with_context(|| format!("missing source tensor `{weight_key}`"))?;
    ensure!(
        loc.shape.len() == 2,
        "dense linear `{weight_key}` must be 2D, got shape {:?}",
        loc.shape
    );
    let (out_dim, in_dim) = (loc.shape[0], loc.shape[1]);
    let raw = pool.read_tensor_bytes(loc)?;
    match loc.dtype.as_str() {
        "BF16" | "F16" | "F32" => {
            let vals = decode_float_bytes_to_f32(&loc.dtype, &raw, weight_key)?;
            Ok((vals, out_dim, in_dim))
        }
        "F8_E4M3" => {
            let base = weight_key
                .strip_suffix(".weight")
                .with_context(|| format!("expected `.weight` suffix on `{weight_key}`"))?;
            let sc_key = find_fp8_scale_sidecar(src_index, base)
                .with_context(|| format!("missing FP8-B128 scale tensor for `{weight_key}`"))?;
            let sc_loc = &src_index.tensors[&sc_key];
            let n_blk = out_dim.div_ceil(128);
            let k_blk = in_dim.div_ceil(128);
            ensure!(
                sc_loc.shape == [n_blk, k_blk],
                "FP8-B128 scale `{sc_key}` shape {:?} != [{n_blk}, {k_blk}]",
                sc_loc.shape
            );
            let sc_raw = pool.read_tensor_bytes(sc_loc)?;
            let scales = decode_float_bytes_to_f32(&sc_loc.dtype, &sc_raw, &sc_key)?;
            let mut vals = vec![0.0_f32; out_dim * in_dim];
            for r in 0..out_dim {
                let br = r >> 7;
                let w_row = &raw[r * in_dim..(r + 1) * in_dim];
                let dst_row = &mut vals[r * in_dim..(r + 1) * in_dim];
                for (c, (&qb, dst)) in w_row.iter().zip(dst_row.iter_mut()).enumerate() {
                    let sc = scales[br * k_blk + (c >> 7)];
                    *dst = fp8_e4m3_to_f32(qb) * sc;
                }
            }
            Ok((vals, out_dim, in_dim))
        }
        other => bail!("unsupported source dtype `{other}` for `{weight_key}`"),
    }
}

/// Hardlinks `src_path` to `dst_path`, falling back to a full copy across filesystems.
fn hardlink_or_copy_shard(src_path: &Path, dst_path: &Path) -> Result<()> {
    if dst_path.exists() || dst_path.symlink_metadata().is_ok() {
        let _ = fs::remove_file(dst_path);
    }
    if fs::hard_link(src_path, dst_path).is_ok() {
        return Ok(());
    }
    fs::copy(src_path, dst_path)
        .with_context(|| format!("copying {} -> {}", src_path.display(), dst_path.display()))?;
    Ok(())
}

/// Packs a `Hy4.1-flash-INT4` checkpoint at `src_dir` into `dst_dir` using `preset`, hardlinking
/// every `.safetensors` shard that contains zero modified dense tensors.
#[expect(
    clippy::too_many_lines,
    reason = "orchestrates shard classification, hardlinking untouched shards, dense quantization, and index rewrite"
)]
pub fn pack_hy41_dense_checkpoint(
    src_dir: &Path,
    dst_dir: &Path,
    preset: Hy41DensePreset,
) -> Result<Hy41DensePackReport> {
    let t0 = Instant::now();
    fs::create_dir_all(dst_dir)
        .with_context(|| format!("creating output directory {}", dst_dir.display()))?;

    let src_index = StreamingSourceIndex::open(src_dir)?;
    let had_index_json = src_dir.join("model.safetensors.index.json").is_file();

    // Group source tensors by shard filename and determine target format + consumed sidecars.
    let mut shard_tensors: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut shard_src_paths: BTreeMap<String, std::path::PathBuf> = BTreeMap::new();
    let mut plan: BTreeMap<String, DenseTargetFormat> = BTreeMap::new();
    let mut consumed_sidecars: BTreeSet<String> = BTreeSet::new();

    for (name, loc) in &src_index.tensors {
        let fname = loc
            .shard_path
            .file_name()
            .and_then(|s| s.to_str())
            .with_context(|| format!("invalid shard filename {}", loc.shard_path.display()))?
            .to_owned();
        shard_src_paths
            .entry(fname.clone())
            .or_insert_with(|| loc.shard_path.clone());
        shard_tensors.entry(fname).or_default().push(name.clone());

        let target = classify_hy41_dense_tensor(name, &loc.dtype, preset);
        if target != DenseTargetFormat::Keep {
            if let Some(base) = name.strip_suffix(".weight")
                && let Some(sc_key) = find_fp8_scale_sidecar(&src_index, base)
            {
                consumed_sidecars.insert(sc_key);
            }
            plan.insert(name.clone(), target);
        }
    }

    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();
    let mut hardlinked_shards = 0usize;
    let mut rewritten_shards = 0usize;
    let mut fp8_tensors = 0usize;
    let mut nvfp4_tensors = 0usize;
    let mut min_fp8_sqnr_db: Option<f64> = None;
    let mut min_nvfp4_sqnr_db: Option<f64> = None;
    let mut total_indexed_bytes = 0u64;
    let mut rewritten_bytes = 0u64;

    let mut pool = ShardReaderPool::new();

    for (shard_name, keys) in &shard_tensors {
        let modified = keys
            .iter()
            .any(|k| plan.contains_key(k) || consumed_sidecars.contains(k));
        let src_path = &shard_src_paths[shard_name];
        let dst_path = dst_dir.join(shard_name);

        if !modified {
            hardlink_or_copy_shard(src_path, &dst_path)?;
            hardlinked_shards += 1;
            for k in keys {
                let loc: &SrcTensorLoc = &src_index.tensors[k];
                total_indexed_bytes += u64::try_from(loc.byte_len)?;
                weight_map.insert(k.clone(), shard_name.clone());
            }
            continue;
        }

        let mut pending: Vec<PendingTensor> = Vec::with_capacity(keys.len() + 16);
        for k in keys {
            if consumed_sidecars.contains(k) {
                continue;
            }
            match plan.get(k).copied().unwrap_or(DenseTargetFormat::Keep) {
                DenseTargetFormat::Keep => {
                    let loc = &src_index.tensors[k];
                    let data = pool.read_tensor_bytes(loc)?;
                    pending.push(PendingTensor {
                        name: k.clone(),
                        dtype: loc.dtype.clone(),
                        shape: loc.shape.clone(),
                        data,
                    });
                }
                DenseTargetFormat::Fp8B128 => {
                    let base = k
                        .strip_suffix(".weight")
                        .with_context(|| format!("expected `.weight` suffix on `{k}`"))?;
                    let (vals, out_dim, in_dim) = read_source_linear_f32(k, &src_index, &mut pool)?;
                    let (q, scales, sqnr) = quantize_f32_to_fp8_b128(&vals, out_dim, in_dim);
                    let n_blk = out_dim.div_ceil(128);
                    let k_blk = in_dim.div_ceil(128);
                    let mut sc_bytes = Vec::with_capacity(scales.len() * 4);
                    for s in scales {
                        sc_bytes.extend_from_slice(&s.to_le_bytes());
                    }
                    pending.push(PendingTensor {
                        name: format!("{base}.weight"),
                        dtype: "F8_E4M3".to_owned(),
                        shape: vec![out_dim, in_dim],
                        data: q,
                    });
                    pending.push(PendingTensor {
                        name: format!("{base}.weight_scale_inv"),
                        dtype: "F32".to_owned(),
                        shape: vec![n_blk, k_blk],
                        data: sc_bytes,
                    });
                    fp8_tensors += 1;
                    min_fp8_sqnr_db = Some(min_fp8_sqnr_db.map_or(sqnr, |m| m.min(sqnr)));
                }
                DenseTargetFormat::Nvfp4 => {
                    let base = k
                        .strip_suffix(".weight")
                        .with_context(|| format!("expected `.weight` suffix on `{k}`"))?;
                    let (vals, out_dim, in_dim) = read_source_linear_f32(k, &src_index, &mut pool)?;
                    ensure!(
                        in_dim.is_multiple_of(16),
                        "NVFP4 target `{k}` in_dim ({in_dim}) must be a multiple of 16"
                    );
                    let lin = Dsv41LinearWeight::Fp32 {
                        data: vals,
                        out_dim,
                        in_dim,
                    };
                    let Dsv41LinearWeight::Nvfp4 {
                        weight,
                        scale,
                        gs2,
                        out_dim,
                        in_dim,
                    } = quantize_linear_to_nvfp4(&lin)?
                    else {
                        unreachable!("quantize_linear_to_nvfp4 always returns Nvfp4");
                    };
                    let Dsv41LinearWeight::Fp32 { data: orig, .. } = lin else {
                        unreachable!();
                    };
                    let sqnr = nvfp4_sqnr_db(&orig, &weight, &scale, gs2, out_dim, in_dim);
                    pending.push(PendingTensor {
                        name: format!("{base}.weight"),
                        dtype: "U8".to_owned(),
                        shape: vec![out_dim, in_dim / 2],
                        data: weight,
                    });
                    pending.push(PendingTensor {
                        name: format!("{base}.weight_scale"),
                        dtype: "F8_E4M3".to_owned(),
                        shape: vec![out_dim, in_dim / 16],
                        data: scale,
                    });
                    pending.push(PendingTensor {
                        name: format!("{base}.weight_scale_2"),
                        dtype: "F32".to_owned(),
                        shape: vec![1],
                        data: gs2.to_le_bytes().to_vec(),
                    });
                    nvfp4_tensors += 1;
                    min_nvfp4_sqnr_db = Some(min_nvfp4_sqnr_db.map_or(sqnr, |m| m.min(sqnr)));
                }
            }
        }

        let (shard_bytes, names) = write_pending_to_shard_path(&dst_path, &pending)?;
        rewritten_shards += 1;
        rewritten_bytes += shard_bytes;
        total_indexed_bytes += shard_bytes;
        for name in names {
            weight_map.insert(name, shard_name.clone());
        }
    }

    if had_index_json || shard_tensors.len() > 1 {
        let index = IndexFile {
            metadata: IndexMetadata {
                total_size: total_indexed_bytes,
            },
            weight_map,
        };
        write_json_pretty(&dst_dir.join("model.safetensors.index.json"), &index)?;
    }
    copy_metadata_assets(src_dir, dst_dir)?;

    Ok(Hy41DensePackReport {
        preset,
        hardlinked_shards,
        rewritten_shards,
        fp8_tensors,
        nvfp4_tensors,
        min_fp8_sqnr_db,
        min_nvfp4_sqnr_db,
        total_indexed_bytes,
        rewritten_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streaming_io::{SplitMix64, write_test_shard_owned};
    use half::bf16;
    use siphon_runtime::{
        linear_weights::LinearWeight,
        weight_loader::{HostAllocator, ShardIndex, load_weight_matrix},
    };

    fn make_gaussian_f32(seed: u64, len: usize, std: f32) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        (0..len).map(|_| rng.next_normal_f32() * std).collect()
    }

    fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    #[test]
    fn fp8_b128_round_trip_sqnr_exceeds_31db_aligned_and_unaligned() {
        for &(out_dim, in_dim) in &[(256usize, 512usize), (576, 384)] {
            let vals = make_gaussian_f32(0x11_2233, out_dim * in_dim, 0.05);
            let (q, scales, sqnr) = quantize_f32_to_fp8_b128(&vals, out_dim, in_dim);
            assert_eq!(q.len(), out_dim * in_dim);
            assert_eq!(scales.len(), out_dim.div_ceil(128) * in_dim.div_ceil(128));
            assert!(
                sqnr >= 31.0,
                "FP8-B128 SQNR for [{out_dim}, {in_dim}] was {sqnr:.2} dB (< 31.0 dB)"
            );
        }
    }

    #[test]
    fn nvfp4_round_trip_sqnr_exceeds_20db() {
        let (out_dim, in_dim) = (256usize, 512usize);
        let vals = make_gaussian_f32(0x44_5566, out_dim * in_dim, 0.04);
        let lin = Dsv41LinearWeight::Fp32 {
            data: vals.clone(),
            out_dim,
            in_dim,
        };
        let Dsv41LinearWeight::Nvfp4 {
            weight, scale, gs2, ..
        } = quantize_linear_to_nvfp4(&lin).unwrap()
        else {
            panic!("expected Nvfp4");
        };
        let sqnr = nvfp4_sqnr_db(&vals, &weight, &scale, gs2, out_dim, in_dim);
        assert!(
            sqnr >= 20.0,
            "NVFP4 SQNR for [{out_dim}, {in_dim}] was {sqnr:.2} dB (< 20.0 dB)"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive classification matrix covering both Hy4.1 dense presets"
    )]
    fn classify_hy41_dense_presets_match_spec() {
        use DenseTargetFormat as D;
        use Hy41DensePreset as P;

        // Untouched in both presets
        for untouched in [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "model.layers.1.self_attn.kv_b_proj.weight",
            "model.layers.1.mlp.gate.weight",
            "model.layers.1.mlp.experts.gate_up_proj_packed",
            "model.layers.1.engram_layer.value_proj.weight",
            "model.layers.5.self_attn.compressed_indexer.query_projection.weight",
            "model.dfly_layers.lm_head.weight",
            "model.dfly_layers.0.self_attn.kv_b_proj.weight",
            "model.dfly_layers.logit_correction.gate_proj.weight_packed",
            "vit.layers.0.self_attn.q_proj.weight",
        ] {
            assert_eq!(
                classify_hy41_dense_tensor(untouched, "BF16", P::Fp8Dense),
                D::Keep,
                "fp8-dense should keep {untouched}"
            );
            assert_eq!(
                classify_hy41_dense_tensor(untouched, "BF16", P::Nvfp4Dense),
                D::Keep,
                "nvfp4-dense should keep {untouched}"
            );
        }

        // FP8-B128 in both presets
        for fp8_both in [
            "lm_head.weight",
            "model.layers.3.self_attn.q_a_proj.weight",
            "model.layers.3.self_attn.kv_a_proj_with_mqa.weight",
            "model.layers.3.mlp.routed_expert_down_proj.weight",
            "model.layers.3.mlp.routed_expert_up_proj.weight",
        ] {
            assert_eq!(
                classify_hy41_dense_tensor(fp8_both, "BF16", P::Fp8Dense),
                D::Fp8B128
            );
            assert_eq!(
                classify_hy41_dense_tensor(fp8_both, "BF16", P::Nvfp4Dense),
                D::Fp8B128
            );
        }

        // Big MLA: Keep in fp8-dense, NVFP4 in nvfp4-dense
        for big_mla in [
            "model.layers.1.self_attn.linear_gate.weight",
            "model.layers.1.self_attn.o_proj.weight",
            "model.layers.1.self_attn.q_b_proj.weight",
        ] {
            assert_eq!(
                classify_hy41_dense_tensor(big_mla, "F8_E4M3", P::Fp8Dense),
                D::Keep
            );
            assert_eq!(
                classify_hy41_dense_tensor(big_mla, "F8_E4M3", P::Nvfp4Dense),
                D::Nvfp4
            );
        }

        // Shared experts & L0 dense MLP: FP8-B128 in fp8-dense, NVFP4 in nvfp4-dense
        for mlp in [
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.1.mlp.shared_experts.gate_proj.weight",
            "model.layers.1.mlp.shared_experts.up_proj.weight",
            "model.layers.1.mlp.shared_experts.down_proj.weight",
        ] {
            assert_eq!(
                classify_hy41_dense_tensor(mlp, "BF16", P::Fp8Dense),
                D::Fp8B128
            );
            assert_eq!(
                classify_hy41_dense_tensor(mlp, "BF16", P::Nvfp4Dense),
                D::Nvfp4
            );
        }

        // DFly2.1 body: Keep in fp8-dense, NVFP4/FP8 in nvfp4-dense
        assert_eq!(
            classify_hy41_dense_tensor(
                "model.dfly_layers.0.mlp.gate_proj.weight",
                "F8_E4M3",
                P::Fp8Dense
            ),
            D::Keep
        );
        assert_eq!(
            classify_hy41_dense_tensor(
                "model.dfly_layers.0.mlp.gate_proj.weight",
                "F8_E4M3",
                P::Nvfp4Dense
            ),
            D::Nvfp4
        );
        assert_eq!(
            classify_hy41_dense_tensor(
                "model.dfly_layers.mtp_fusion.eh_proj.weight",
                "BF16",
                P::Nvfp4Dense
            ),
            D::Nvfp4
        );
        assert_eq!(
            classify_hy41_dense_tensor(
                "model.dfly_layers.0.self_attn.q_a_proj.weight",
                "BF16",
                P::Nvfp4Dense
            ),
            D::Fp8B128
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end multi-shard hardlink, index rewrite, and ShardIndex reload test for both presets"
    )]
    fn pack_hy41_dense_hardlinks_untouched_shards_and_rewrites_index() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("src");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("config.json"), r#"{"model_type":"hunyuan_v4"}"#).unwrap();

        // Shard 1: untouched routed INT4 experts + norm (should be hardlinked in BOTH presets).
        let shard1_name = "model-00001-of-00002.safetensors";
        let (s1_bytes, s1_names) = write_test_shard_owned(
            &src.join(shard1_name),
            vec![
                (
                    "model.layers.1.mlp.experts.gate_up_proj_packed".to_owned(),
                    "I32",
                    vec![2, 16, 4],
                    vec![0x11u8; 2 * 16 * 4 * 4],
                ),
                (
                    "model.norm.weight".to_owned(),
                    "BF16",
                    vec![128],
                    f32_to_bf16_bytes(&vec![1.0_f32; 128]),
                ),
            ],
        );

        // Shard 2: mixed BF16 + native FP8-B128 (with BF16 weight_scale) dense trunk tensors.
        let shard2_name = "model-00002-of-00002.safetensors";
        let shared_w = make_gaussian_f32(101, 128 * 256, 0.05);
        let qa_w = make_gaussian_f32(102, 128 * 256, 0.05);
        let kva_w = make_gaussian_f32(103, 192 * 256, 0.05); // non-128-aligned rows
        let lm_w = make_gaussian_f32(104, 256 * 256, 0.04);
        let lg_f32 = make_gaussian_f32(105, 256 * 256, 0.05);
        let (lg_q, lg_sc, _) = quantize_f32_to_fp8_b128(&lg_f32, 256, 256);
        let lg_sc_bf16 = f32_to_bf16_bytes(&lg_sc);
        let dfly_f32 = make_gaussian_f32(106, 128 * 256, 0.05);
        let (dfly_q, dfly_sc, _) = quantize_f32_to_fp8_b128(&dfly_f32, 128, 256);
        let dfly_sc_bf16 = f32_to_bf16_bytes(&dfly_sc);

        let (s2_bytes, s2_names) = write_test_shard_owned(
            &src.join(shard2_name),
            vec![
                (
                    "model.layers.1.mlp.shared_experts.gate_proj.weight".to_owned(),
                    "BF16",
                    vec![128, 256],
                    f32_to_bf16_bytes(&shared_w),
                ),
                (
                    "model.layers.1.self_attn.q_a_proj.weight".to_owned(),
                    "BF16",
                    vec![128, 256],
                    f32_to_bf16_bytes(&qa_w),
                ),
                (
                    "model.layers.1.self_attn.kv_a_proj_with_mqa.weight".to_owned(),
                    "BF16",
                    vec![192, 256],
                    f32_to_bf16_bytes(&kva_w),
                ),
                (
                    "lm_head.weight".to_owned(),
                    "BF16",
                    vec![256, 256],
                    f32_to_bf16_bytes(&lm_w),
                ),
                (
                    "model.layers.1.self_attn.linear_gate.weight".to_owned(),
                    "F8_E4M3",
                    vec![256, 256],
                    lg_q,
                ),
                (
                    "model.layers.1.self_attn.linear_gate.weight_scale".to_owned(),
                    "BF16",
                    vec![2, 2],
                    lg_sc_bf16,
                ),
                (
                    "model.dfly_layers.0.mlp.gate_proj.weight".to_owned(),
                    "F8_E4M3",
                    vec![128, 256],
                    dfly_q,
                ),
                (
                    "model.dfly_layers.0.mlp.gate_proj.weight_scale".to_owned(),
                    "BF16",
                    vec![1, 2],
                    dfly_sc_bf16,
                ),
            ],
        );

        let mut wm = BTreeMap::new();
        for n in s1_names {
            wm.insert(n, shard1_name.to_owned());
        }
        for n in s2_names {
            wm.insert(n, shard2_name.to_owned());
        }
        write_json_pretty(
            &src.join("model.safetensors.index.json"),
            &IndexFile {
                metadata: IndexMetadata {
                    total_size: s1_bytes + s2_bytes,
                },
                weight_map: wm,
            },
        )
        .unwrap();

        // 1. Pack with `fp8-dense`
        let dst_fp8 = tmp.path().join("dst_fp8");
        let rep_fp8 =
            pack_hy41_dense_checkpoint(&src, &dst_fp8, Hy41DensePreset::Fp8Dense).unwrap();
        assert_eq!(rep_fp8.hardlinked_shards, 1);
        assert_eq!(rep_fp8.rewritten_shards, 1);
        assert_eq!(rep_fp8.fp8_tensors, 4);
        assert_eq!(rep_fp8.nvfp4_tensors, 0);
        assert!(rep_fp8.min_fp8_sqnr_db.unwrap() >= 31.0);
        assert!(dst_fp8.join("config.json").is_file());

        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            let src_ino = fs::metadata(src.join(shard1_name)).unwrap().ino();
            let dst_ino = fs::metadata(dst_fp8.join(shard1_name)).unwrap().ino();
            assert_eq!(src_ino, dst_ino, "untouched shard must be hardlinked");
        }

        // Verify real siphon-runtime ShardIndex loads every tensor cleanly.
        let idx_fp8 = ShardIndex::open(&dst_fp8).unwrap();
        let alloc = HostAllocator;
        assert!(matches!(
            load_weight_matrix(
                &idx_fp8,
                &alloc,
                "model.layers.1.mlp.shared_experts.gate_proj",
                128,
                256
            )
            .unwrap(),
            LinearWeight::Fp8B128 { .. }
        ));
        assert!(matches!(
            load_weight_matrix(
                &idx_fp8,
                &alloc,
                "model.layers.1.self_attn.kv_a_proj_with_mqa",
                192,
                256
            )
            .unwrap(),
            LinearWeight::Fp8B128 { .. }
        ));
        assert!(matches!(
            load_weight_matrix(&idx_fp8, &alloc, "lm_head", 256, 256).unwrap(),
            LinearWeight::Fp8B128 { .. }
        ));
        assert!(matches!(
            load_weight_matrix(
                &idx_fp8,
                &alloc,
                "model.layers.1.self_attn.linear_gate",
                256,
                256
            )
            .unwrap(),
            LinearWeight::Fp8B128 { .. }
        ));

        // 2. Pack with `nvfp4-dense` (Recipe A2)
        let dst_nv = tmp.path().join("dst_nvfp4");
        let rep_nv =
            pack_hy41_dense_checkpoint(&src, &dst_nv, Hy41DensePreset::Nvfp4Dense).unwrap();
        assert_eq!(rep_nv.hardlinked_shards, 1);
        assert_eq!(rep_nv.rewritten_shards, 1);
        assert_eq!(rep_nv.fp8_tensors, 3); // q_a, kv_a, lm_head
        assert_eq!(rep_nv.nvfp4_tensors, 3); // shared_experts.gate_proj, linear_gate, dfly.mlp.gate_proj
        assert!(rep_nv.min_fp8_sqnr_db.unwrap() >= 31.0);
        assert!(rep_nv.min_nvfp4_sqnr_db.unwrap() >= 20.0);

        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            let src_ino = fs::metadata(src.join(shard1_name)).unwrap().ino();
            let dst_ino = fs::metadata(dst_nv.join(shard1_name)).unwrap().ino();
            assert_eq!(src_ino, dst_ino, "untouched shard must be hardlinked");
        }

        let idx_nv = ShardIndex::open(&dst_nv).unwrap();
        assert!(matches!(
            load_weight_matrix(
                &idx_nv,
                &alloc,
                "model.layers.1.mlp.shared_experts.gate_proj",
                128,
                256
            )
            .unwrap(),
            LinearWeight::Nvfp4(_)
        ));
        assert!(matches!(
            load_weight_matrix(
                &idx_nv,
                &alloc,
                "model.layers.1.self_attn.linear_gate",
                256,
                256
            )
            .unwrap(),
            LinearWeight::Nvfp4(_)
        ));
        assert!(matches!(
            load_weight_matrix(
                &idx_nv,
                &alloc,
                "model.dfly_layers.0.mlp.gate_proj",
                128,
                256
            )
            .unwrap(),
            LinearWeight::Nvfp4(_)
        ));
        assert!(matches!(
            load_weight_matrix(&idx_nv, &alloc, "lm_head", 256, 256).unwrap(),
            LinearWeight::Fp8B128 { .. }
        ));
        assert!(
            !idx_nv.contains("model.layers.1.self_attn.linear_gate.weight_scale_inv"),
            "replaced FP8 scale must not linger"
        );
    }
}
