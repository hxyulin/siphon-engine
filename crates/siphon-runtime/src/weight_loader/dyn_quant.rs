//! Dynamic load-time dense linear quantization (`FP8-B128` and ModelOpt `NVFP4`) for
//! [`crate::weight_loader`].
//!
//! Converts eligible dense projections (`BF16`/`F16`/`F32` or native `F8_E4M3` + block/row/tensor
//! scales) on the fly during checkpoint loading, parallelizing large matrices across host threads
//! while preserving sensitive tensors (`kv_b_proj`, MoE routers, norms, embeddings, compressed
//! indexers, and already-quantized routed experts) in their native precision.

use std::ops::Range;

use anyhow::{Context as _, Result, bail, ensure};
use half::f16;
use laminar_runtime::cpu_rust::FP8_E4M3_LUT;
use safetensors::Dtype;
use siphon::arch_spec::TpShard;

use super::{
    DeviceAllocator, ShardAxis, ShardIndex, find_existing_scale, load_weight_matrix_sharded,
    resolve_shard_bounds,
};
use crate::{
    decoder_engine::transport::f32_to_fp8_e4m3,
    dsv41::weights::{Dsv41LinearWeight, quantize_linear_to_nvfp4},
    linear_weights::{LinearQuantFormat, LinearWeight, Nvfp4Linear},
    nvfp4_host::bf16_bits_to_f32,
};

/// Element-count threshold (`out_dim * in_dim`) above which host-side dequant/quantization fans
/// out across CPU threads with `std::thread::scope`.
const PARALLEL_QUANT_ELEMS: usize = 2_000_000;

/// Load-time dynamic quantization policy for dense linear projections.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DenseWeightQuant {
    /// Load every projection in its native checkpoint precision without re-quantizing.
    #[default]
    Native,
    /// Quantize BF16/F16 dense projections (`q/k/v/o`, `linear_gate`, `q_a`/`kv_a`, `q_b`,
    /// `shared_experts`, `routed_latent`, dense MLP, `lm_head`) to `FP8-B128` on load;
    /// keep sensitive `kv_b_proj`, router, norms, and embeddings native.
    Fp8,
    /// Recipe A2: quantize large dense trunk projections (`linear_gate`, `o_proj`, `q_b`,
    /// standard `q/k/v`, `shared_experts`, dense MLP) to `NVFP4`, and smaller/sensitive
    /// projections (`q_a`, `kv_a`, `routed_latent`, `lm_head`) to `FP8-B128`; keep
    /// `kv_b_proj`, router, norms, and embeddings native.
    Nvfp4,
    /// Quantize ALL eligible dense projections (including `q_a`, `kv_a`, `routed_latent`,
    /// `lm_head`) to `NVFP4`; keep `kv_b_proj`, router, norms, and embeddings native.
    Nvfp4All,
}

impl DenseWeightQuant {
    /// Resolves the per-tensor quantization target for a projection with structural `role`.
    #[inline]
    #[must_use]
    pub(crate) const fn resolve_target(self, role: DenseProjRole) -> DenseQuantTarget {
        match (self, role) {
            (Self::Native, _) => DenseQuantTarget::Native,
            (Self::Fp8, DenseProjRole::Trunk | DenseProjRole::Sensitive)
            | (Self::Nvfp4, DenseProjRole::Sensitive) => DenseQuantTarget::Fp8B128,
            (Self::Nvfp4, DenseProjRole::Trunk)
            | (Self::Nvfp4All, DenseProjRole::Trunk | DenseProjRole::Sensitive) => {
                DenseQuantTarget::Nvfp4
            }
        }
    }

    /// Resolves the target format for `lm_head`, honoring an explicit `lm_head_quant` override
    /// when present and otherwise applying Recipe A2 (`Nvfp4` -> `FP8-B128`).
    #[inline]
    #[must_use]
    pub(crate) const fn resolve_lm_head(self, lm_head_quant: Option<Self>) -> DenseQuantTarget {
        match lm_head_quant {
            Some(Self::Native) => DenseQuantTarget::Native,
            Some(Self::Fp8) => DenseQuantTarget::Fp8B128,
            Some(Self::Nvfp4 | Self::Nvfp4All) => DenseQuantTarget::Nvfp4,
            None => self.resolve_target(DenseProjRole::Sensitive),
        }
    }
}

/// Structural sensitivity class of an eligible dense linear projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DenseProjRole {
    /// Large trunk projections (`linear_gate`, `o_proj`, `q_b`, standard `q/k/v`,
    /// `shared_experts`, dense MLP, Mamba-2 `in_proj`/`out_proj`, GDP/DSA `o_proj`).
    Trunk,
    /// Smaller or higher-sensitivity bottleneck projections (`q_a`, `kv_a`, `routed_latent`).
    Sensitive,
}

/// Resolved target storage format for a single linear projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DenseQuantTarget {
    /// Keep native checkpoint precision.
    Native,
    /// Quantize to block-128×128 FP8 E4M3fn (`LinearWeight::Fp8B128`).
    Fp8B128,
    /// Quantize to ModelOpt NVFP4 (`LinearWeight::Nvfp4`).
    Nvfp4,
}

/// Accumulated statistics across all tensors dynamically quantized during one checkpoint load.
#[derive(Clone, Copy, Debug, Default)]
pub struct DenseQuantStats {
    /// Number of projections dynamically quantized to `FP8-B128`.
    pub fp8_b128_tensors: usize,
    /// Number of projections dynamically quantized to `NVFP4`.
    pub nvfp4_tensors: usize,
    /// Aggregate source payload bytes of dynamically quantized projections.
    pub src_bytes: u64,
    /// Aggregate post-quantization payload bytes of dynamically quantized projections.
    pub dst_bytes: u64,
}

impl DenseQuantStats {
    /// Total number of dynamically quantized tensors.
    #[inline]
    #[must_use]
    pub const fn total_tensors(self) -> usize {
        self.fp8_b128_tensors + self.nvfp4_tensors
    }

    #[inline]
    fn record_fp8_b128(&mut self, src_bytes: u64, dst_bytes: u64) {
        self.fp8_b128_tensors += 1;
        self.src_bytes = self.src_bytes.saturating_add(src_bytes);
        self.dst_bytes = self.dst_bytes.saturating_add(dst_bytes);
    }

    #[inline]
    fn record_nvfp4(&mut self, src_bytes: u64, dst_bytes: u64) {
        self.nvfp4_tensors += 1;
        self.src_bytes = self.src_bytes.saturating_add(src_bytes);
        self.dst_bytes = self.dst_bytes.saturating_add(dst_bytes);
    }
}

/// Loads a linear projection `[out_dim, in_dim]` onto `alloc`, applying dynamic load-time dense
/// quantization when `quant != DenseWeightQuant::Native`.
///
/// Treats `base_name` as a trunk projection (`Fp8` -> `FP8-B128`, `Nvfp4`/`Nvfp4All` -> `NVFP4`).
pub fn load_weight_matrix_quantized<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    base_name: &str,
    out_dim: usize,
    in_dim: usize,
    quant: DenseWeightQuant,
) -> Result<LinearWeight<A::Buf>> {
    load_weight_matrix_sharded_with_target(
        index,
        alloc,
        base_name,
        out_dim,
        in_dim,
        TpShard::NONE,
        ShardAxis::Replicated,
        quant.resolve_target(DenseProjRole::Trunk),
        None,
    )
}

/// Loads a sharded linear projection `[out_dim, in_dim]` onto `alloc`, applying dynamic load-time
/// dense quantization when `quant != DenseWeightQuant::Native`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors load_weight_matrix_sharded with an explicit DenseWeightQuant policy"
)]
pub fn load_weight_matrix_sharded_quantized<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    base: &str,
    out_dim: usize,
    in_dim: usize,
    tp: TpShard,
    axis: ShardAxis,
    quant: DenseWeightQuant,
) -> Result<LinearWeight<A::Buf>> {
    load_weight_matrix_sharded_with_target(
        index,
        alloc,
        base,
        out_dim,
        in_dim,
        tp,
        axis,
        quant.resolve_target(DenseProjRole::Trunk),
        None,
    )
}

/// Internal loader applying a resolved [`DenseQuantTarget`] to a (possibly TP-sharded) linear
/// projection and recording savings into `stats`.
#[expect(
    clippy::too_many_arguments,
    reason = "shared internal sharded linear loader with dynamic quantization target and stats"
)]
pub(crate) fn load_weight_matrix_sharded_with_target<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    base: &str,
    out_dim: usize,
    in_dim: usize,
    tp: TpShard,
    axis: ShardAxis,
    target: DenseQuantTarget,
    stats: Option<&mut DenseQuantStats>,
) -> Result<LinearWeight<A::Buf>> {
    if target == DenseQuantTarget::Native {
        return load_weight_matrix_sharded(index, alloc, base, out_dim, in_dim, tp, axis);
    }

    tp.validate()?;
    let (r0, r1, c0, c1) = if tp.is_sharded() && axis != ShardAxis::Replicated {
        resolve_shard_bounds(out_dim, in_dim, tp, axis)?
    } else {
        (0, out_dim, 0, in_dim)
    };
    let local_out = r1 - r0;
    let local_in = c1 - c0;

    let fmt = index
        .detect_quant_format(base)
        .with_context(|| format!("could not detect tensor format for `{base}.weight`"))?;

    // Never re-quantize already-4bit / MXFP8 / INT8 projections, and skip redundant FP8->FP8.
    let eff_target = match (fmt, target) {
        (LinearQuantFormat::Bf16, DenseQuantTarget::Fp8B128) => DenseQuantTarget::Fp8B128,
        (LinearQuantFormat::Bf16, DenseQuantTarget::Nvfp4) => {
            if local_in.is_multiple_of(16) {
                DenseQuantTarget::Nvfp4
            } else {
                DenseQuantTarget::Fp8B128
            }
        }
        (LinearQuantFormat::Fp8B128 | LinearQuantFormat::Fp8, DenseQuantTarget::Nvfp4)
            if local_in.is_multiple_of(16) =>
        {
            DenseQuantTarget::Nvfp4
        }
        _ => {
            return load_weight_matrix_sharded(index, alloc, base, out_dim, in_dim, tp, axis);
        }
    };

    let (vals, src_bytes) =
        read_linear_slice_as_f32(index, base, fmt, out_dim, in_dim, r0..r1, c0..c1)?;

    match eff_target {
        DenseQuantTarget::Native => unreachable!("handled above"),
        DenseQuantTarget::Fp8B128 => {
            let (q_bytes, s_bytes) = quantize_f32_to_fp8_b128_bytes(&vals, local_out, local_in);
            let dst_bytes = (q_bytes.len() + s_bytes.len()) as u64;
            if let Some(st) = stats {
                st.record_fp8_b128(src_bytes, dst_bytes);
            }
            Ok(LinearWeight::Fp8B128 {
                q: alloc.upload_bytes(&q_bytes)?,
                s: alloc.upload_bytes(&s_bytes)?,
                out_dim: local_out,
                in_dim: local_in,
            })
        }
        DenseQuantTarget::Nvfp4 => {
            let nv = quantize_f32_to_nvfp4_linear(alloc, vals, local_out, local_in)?;
            let dst_bytes = (local_out * (local_in / 2) + local_out * (local_in / 16)) as u64;
            if let Some(st) = stats {
                st.record_nvfp4(src_bytes, dst_bytes);
            }
            Ok(LinearWeight::Nvfp4(nv))
        }
    }
}

/// Quantizes a row-major `f32` matrix `[out_dim, in_dim]` into block-128×128 FP8 E4M3fn bytes
/// (`q: [out_dim, in_dim]` `F8_E4M3` and `s_bytes: [ceil(out_dim/128), ceil(in_dim/128)]` LE `f32`).
#[must_use]
pub(crate) fn quantize_f32_to_fp8_b128_bytes(
    vals: &[f32],
    out_dim: usize,
    in_dim: usize,
) -> (Vec<u8>, Vec<u8>) {
    debug_assert_eq!(vals.len(), out_dim * in_dim);
    let n_blk = out_dim.div_ceil(128);
    let k_blk = in_dim.div_ceil(128);
    let mut q = vec![0u8; out_dim * in_dim];
    let mut scales = vec![1.0_f32; n_blk * k_blk];

    let quant_block_rows = |src_chunk: &[f32],
                            q_chunk: &mut [u8],
                            s_chunk: &mut [f32],
                            take_br: usize,
                            take_rows: usize| {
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
                        q_row[c] = f32_to_fp8_e4m3(s_row[c] * inv_scale);
                    }
                }
            }
        }
    };

    let use_parallel = out_dim.saturating_mul(in_dim) >= PARALLEL_QUANT_ELEMS && n_blk > 1;
    if use_parallel {
        let n_threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(n_blk);
        let blk_rows_per_t = n_blk.div_ceil(n_threads);
        std::thread::scope(|scope| {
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
                scope.spawn(move || {
                    quant_block_rows(src_chunk, q_chunk, s_chunk, take_br, take_rows);
                });
            }
        });
    } else {
        quant_block_rows(vals, &mut q, &mut scales, n_blk, out_dim);
    }

    let mut s_bytes = Vec::with_capacity(scales.len() * 4);
    for sc in scales {
        s_bytes.extend_from_slice(&sc.to_le_bytes());
    }
    (q, s_bytes)
}

/// Quantizes a row-major `f32` matrix `[out_dim, in_dim]` (`in_dim % 16 == 0`) into a device
/// [`Nvfp4Linear`] by reusing [`quantize_linear_to_nvfp4`].
fn quantize_f32_to_nvfp4_linear<A: DeviceAllocator>(
    alloc: &A,
    vals: Vec<f32>,
    out_dim: usize,
    in_dim: usize,
) -> Result<Nvfp4Linear<A::Buf>> {
    let src = Dsv41LinearWeight::Fp32 {
        data: vals,
        out_dim,
        in_dim,
    };
    let Dsv41LinearWeight::Nvfp4 {
        weight, scale, gs2, ..
    } = quantize_linear_to_nvfp4(&src)?
    else {
        unreachable!("quantize_linear_to_nvfp4 always returns Dsv41LinearWeight::Nvfp4");
    };
    Ok(Nvfp4Linear {
        w_u8: alloc.upload_bytes(&weight)?,
        sc_u8: alloc.upload_bytes(&scale)?,
        gs2,
        out_dim,
        in_dim,
    })
}

/// Decodes a raw floating-point safetensors slice (`BF16`, `F16`, or `F32`) into `Vec<f32>`.
fn decode_float_slice_to_f32(dtype: Dtype, raw: &[u8], name: &str) -> Result<Vec<f32>> {
    match dtype {
        Dtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect()),
        Dtype::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c).to_f32())
            .collect()),
        Dtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        other => bail!("unsupported floating dtype {other:?} for `{name}`"),
    }
}

/// Scale layout for a source `F8_E4M3` linear weight tensor.
#[derive(Clone, Copy)]
enum Fp8ScaleLayout {
    Scalar,
    PerRow,
    Block128 { k_blk: usize },
}

/// Reads a `[rows, cols]` sub-matrix of a `BF16`/`F16`/`F32` or `F8_E4M3` (+ scale) linear
/// projection into a contiguous row-major `Vec<f32>`, returning `(vals, src_payload_bytes)`.
#[expect(
    clippy::too_many_lines,
    reason = "decodes BF16/F16/F32 and F8_E4M3 (block-128, per-row, scalar) with optional multi-threading"
)]
fn read_linear_slice_as_f32(
    index: &ShardIndex,
    base: &str,
    fmt: LinearQuantFormat,
    out_dim: usize,
    in_dim: usize,
    rows: Range<usize>,
    cols: Range<usize>,
) -> Result<(Vec<f32>, u64)> {
    let (r0, r1) = (rows.start, rows.end);
    let (c0, c1) = (cols.start, cols.end);
    let local_out = r1 - r0;
    let local_in = c1 - c0;
    let w_name = format!("{base}.weight");
    let w_entry = index
        .get(&w_name)
        .with_context(|| format!("missing `{w_name}`"))?;
    ensure!(
        w_entry.shape == [out_dim, in_dim],
        "shape mismatch for `{w_name}`: got {:?}, expected [{out_dim}, {in_dim}]",
        w_entry.shape
    );
    let raw = index.bytes(w_entry);
    let use_parallel = local_out.saturating_mul(local_in) >= PARALLEL_QUANT_ELEMS && local_out > 1;

    match fmt {
        LinearQuantFormat::Bf16 => {
            let dtype = w_entry.dtype;
            let elem_bytes = match dtype {
                Dtype::BF16 | Dtype::F16 => 2usize,
                Dtype::F32 => 4usize,
                other => bail!("unsupported floating dtype {other:?} for `{w_name}`"),
            };
            let src_bytes = (local_out * local_in * elem_bytes) as u64;
            let mut out = vec![0.0_f32; local_out * local_in];
            let decode_rows = |dst: &mut [f32], start_r: usize, take: usize| {
                let row_bytes = in_dim * elem_bytes;
                for lr in 0..take {
                    let gr = start_r + lr;
                    let src_row =
                        &raw[gr * row_bytes + c0 * elem_bytes..gr * row_bytes + c1 * elem_bytes];
                    let dst_row = &mut dst[lr * local_in..(lr + 1) * local_in];
                    match dtype {
                        Dtype::BF16 => {
                            for (chunk, d) in src_row.as_chunks::<2>().0.iter().zip(dst_row) {
                                *d = bf16_bits_to_f32(u16::from_le_bytes(*chunk));
                            }
                        }
                        Dtype::F16 => {
                            for (chunk, d) in src_row.as_chunks::<2>().0.iter().zip(dst_row) {
                                *d = f16::from_le_bytes(*chunk).to_f32();
                            }
                        }
                        Dtype::F32 => {
                            for (chunk, d) in src_row.as_chunks::<4>().0.iter().zip(dst_row) {
                                *d = f32::from_le_bytes(*chunk);
                            }
                        }
                        _ => unreachable!(),
                    }
                }
            };
            if use_parallel {
                let n_threads = std::thread::available_parallelism()
                    .map_or(1, std::num::NonZeroUsize::get)
                    .min(local_out);
                let rows_per_t = local_out.div_ceil(n_threads);
                std::thread::scope(|scope| {
                    let mut rem = out.as_mut_slice();
                    let mut done = 0usize;
                    while done < local_out {
                        let take = rows_per_t.min(local_out - done);
                        let (chunk, next) = rem.split_at_mut(take * local_in);
                        let start_r = r0 + done;
                        rem = next;
                        done += take;
                        scope.spawn(move || decode_rows(chunk, start_r, take));
                    }
                });
            } else {
                decode_rows(&mut out, r0, local_out);
            }
            Ok((out, src_bytes))
        }
        LinearQuantFormat::Fp8B128 | LinearQuantFormat::Fp8 => {
            ensure!(
                w_entry.dtype == Dtype::F8_E4M3,
                "FP8 `{w_name}` dtype {:?} must be F8_E4M3",
                w_entry.dtype
            );
            let s_name = find_existing_scale(
                index,
                base,
                &["weight_scale_inv", "weight_scale", "qscale_weight", "scale"],
            )?;
            let s_entry = index.get(&s_name).expect("scale found");
            let s_raw = index.bytes(s_entry);
            let scales = decode_float_slice_to_f32(s_entry.dtype, &s_raw, &s_name)?;
            let n_blk = out_dim.div_ceil(128);
            let k_blk = in_dim.div_ceil(128);
            let layout = if s_entry.shape.is_empty()
                || s_entry.shape == [1]
                || s_entry.shape == [1, 1]
            {
                Fp8ScaleLayout::Scalar
            } else if s_entry.shape == [out_dim] || s_entry.shape == [out_dim, 1] {
                Fp8ScaleLayout::PerRow
            } else if s_entry.shape == [n_blk, k_blk] {
                Fp8ScaleLayout::Block128 { k_blk }
            } else {
                bail!(
                    "unsupported FP8 scale shape {:?} for `{s_name}` (expected [{n_blk}, {k_blk}], [{out_dim}], or scalar)",
                    s_entry.shape
                );
            };
            let src_scale_bytes = match layout {
                Fp8ScaleLayout::Scalar => 4u64,
                Fp8ScaleLayout::PerRow => (local_out * 4) as u64,
                Fp8ScaleLayout::Block128 { .. } => {
                    (local_out.div_ceil(128) * local_in.div_ceil(128) * 4) as u64
                }
            };
            let src_bytes = (local_out * local_in) as u64 + src_scale_bytes;
            let scales_ref = scales.as_slice();
            let raw_ref: &[u8] = &raw;
            let mut out = vec![0.0_f32; local_out * local_in];

            let dequant_rows = |dst: &mut [f32], start_r: usize, take: usize| {
                for lr in 0..take {
                    let gr = start_r + lr;
                    let src_row = &raw_ref[gr * in_dim + c0..gr * in_dim + c1];
                    let dst_row = &mut dst[lr * local_in..(lr + 1) * local_in];
                    match layout {
                        Fp8ScaleLayout::Scalar => {
                            let sc = scales_ref[0];
                            for (&qb, d) in src_row.iter().zip(dst_row) {
                                *d = FP8_E4M3_LUT[usize::from(qb)] * sc;
                            }
                        }
                        Fp8ScaleLayout::PerRow => {
                            let sc = scales_ref[gr];
                            for (&qb, d) in src_row.iter().zip(dst_row) {
                                *d = FP8_E4M3_LUT[usize::from(qb)] * sc;
                            }
                        }
                        Fp8ScaleLayout::Block128 { k_blk } => {
                            let br_off = (gr >> 7) * k_blk;
                            for (lc, (&qb, d)) in src_row.iter().zip(dst_row.iter_mut()).enumerate()
                            {
                                let sc = scales_ref[br_off + ((c0 + lc) >> 7)];
                                *d = FP8_E4M3_LUT[usize::from(qb)] * sc;
                            }
                        }
                    }
                }
            };

            if use_parallel {
                let n_threads = std::thread::available_parallelism()
                    .map_or(1, std::num::NonZeroUsize::get)
                    .min(local_out);
                let rows_per_t = local_out.div_ceil(n_threads);
                std::thread::scope(|scope| {
                    let mut rem = out.as_mut_slice();
                    let mut done = 0usize;
                    while done < local_out {
                        let take = rows_per_t.min(local_out - done);
                        let (chunk, next) = rem.split_at_mut(take * local_in);
                        let start_r = r0 + done;
                        rem = next;
                        done += take;
                        scope.spawn(move || dequant_rows(chunk, start_r, take));
                    }
                });
            } else {
                dequant_rows(&mut out, r0, local_out);
            }
            Ok((out, src_bytes))
        }
        other => {
            bail!("dynamic dense quantizer cannot decode source format {other:?} for `{base}`")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        linear_weights::{GenericFfnWeights, GenericMixerWeights},
        nvfp4_host::{E2M1_LUT, fp8_e4m3_to_f32},
        weight_loader::{HostAllocator, load_target_layer_weights_sharded_quantized},
    };
    use half::bf16;
    use safetensors::tensor::TensorView;
    use siphon::{
        DecoderArchSpec, EmbedSpec, FfnSpec, KvCacheEncSpec, LayerSpec, LmHeadSpec, MixerSpec,
        MoeActivation, NormSpec, PosEncSpec, ResidualSpec, RouterKind, SpeculatorSpec,
        WeightNameScheme,
    };
    use std::collections::BTreeMap;

    fn pseudo_gaussian(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut next_u = || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = ((z ^ (z >> 31)) >> 40) as f32 / ((1u64 << 24) as f32);
            u * 2.0 - 1.0
        };
        (0..n)
            .map(|_| (next_u() + next_u() + next_u()) * 0.2)
            .collect()
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn sqnr_db(reference: &[f32], recon: &[f32]) -> f64 {
        assert_eq!(reference.len(), recon.len());
        let mut sig = 0.0_f64;
        let mut err = 0.0_f64;
        for (&r, &q) in reference.iter().zip(recon) {
            let rf = f64::from(r);
            let df = rf - f64::from(q);
            sig += rf * rf;
            err += df * df;
        }
        if err <= 0.0 {
            100.0
        } else {
            10.0 * (sig / err).log10()
        }
    }

    fn dequant_fp8_b128(q: &[u8], s_bytes: &[u8], out_dim: usize, in_dim: usize) -> Vec<f32> {
        let k_blk = in_dim.div_ceil(128);
        let scales: Vec<f32> = s_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let mut out = vec![0.0_f32; out_dim * in_dim];
        for r in 0..out_dim {
            let br = r >> 7;
            for c in 0..in_dim {
                let sc = scales[br * k_blk + (c >> 7)];
                out[r * in_dim + c] = fp8_e4m3_to_f32(q[r * in_dim + c]) * sc;
            }
        }
        out
    }

    fn dequant_nvfp4(nv: &Nvfp4Linear<Vec<u8>>) -> Vec<f32> {
        let w_stride = nv.in_dim / 2;
        let s_stride = nv.in_dim / 16;
        let mut out = vec![0.0_f32; nv.out_dim * nv.in_dim];
        for r in 0..nv.out_dim {
            let w_row = &nv.w_u8[r * w_stride..(r + 1) * w_stride];
            let s_row = &nv.sc_u8[r * s_stride..(r + 1) * s_stride];
            for (blk, &sb) in s_row.iter().enumerate() {
                let sc = fp8_e4m3_to_f32(sb) * nv.gs2;
                let c0 = blk * 16;
                for p in 0..8 {
                    let byte = w_row[blk * 8 + p];
                    out[r * nv.in_dim + c0 + p * 2] = E2M1_LUT[usize::from(byte & 0x0F)] * sc;
                    out[r * nv.in_dim + c0 + p * 2 + 1] =
                        E2M1_LUT[usize::from((byte >> 4) & 0x0F)] * sc;
                }
            }
        }
        out
    }

    fn write_st(dir: &std::path::Path, tensors: &[(String, Dtype, Vec<usize>, Vec<u8>)]) {
        let mut map = BTreeMap::new();
        for (name, dtype, shape, data) in tensors {
            map.insert(
                name.clone(),
                TensorView::new(*dtype, shape.clone(), data).unwrap(),
            );
        }
        let bytes = safetensors::serialize(&map, None).unwrap();
        std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
    }

    #[test]
    fn dynamic_quant_roundtrip_bf16_and_fp8_sqnr() {
        let tmp = tempfile::tempdir().unwrap();
        let (out_dim, in_dim) = (256usize, 256usize);
        let vals = pseudo_gaussian(out_dim * in_dim, 0xCAFE_BABE);
        let (fp8_q, fp8_s) = quantize_f32_to_fp8_b128_bytes(&vals, out_dim, in_dim);
        let fp8_ref = dequant_fp8_b128(&fp8_q, &fp8_s, out_dim, in_dim);

        let tensors = vec![
            (
                "w_bf16.weight".to_owned(),
                Dtype::BF16,
                vec![out_dim, in_dim],
                bf16_bytes(&vals),
            ),
            (
                "w_fp8.weight".to_owned(),
                Dtype::F8_E4M3,
                vec![out_dim, in_dim],
                fp8_q,
            ),
            (
                "w_fp8.weight_scale_inv".to_owned(),
                Dtype::F32,
                vec![out_dim / 128, in_dim / 128],
                fp8_s,
            ),
            // Tiny matrix with in_dim % 16 != 0 to verify NVFP4 fallback.
            (
                "w_odd.weight".to_owned(),
                Dtype::BF16,
                vec![16, 12],
                bf16_bytes(&pseudo_gaussian(16 * 12, 0x1234)),
            ),
        ];
        write_st(tmp.path(), &tensors);
        let index = ShardIndex::open(tmp.path()).unwrap();

        // 1. BF16 -> FP8-B128 (expect >= 31 dB SQNR).
        let w_fp8 = load_weight_matrix_quantized(
            &index,
            &HostAllocator,
            "w_bf16",
            out_dim,
            in_dim,
            DenseWeightQuant::Fp8,
        )
        .unwrap();
        let LinearWeight::Fp8B128 { q, s, .. } = w_fp8 else {
            panic!("expected Fp8B128, got {:?}", w_fp8.format());
        };
        let recon_fp8 = dequant_fp8_b128(&q, &s, out_dim, in_dim);
        let db_fp8 = sqnr_db(&vals, &recon_fp8);
        assert!(
            db_fp8 >= 31.0,
            "BF16 -> FP8-B128 SQNR too low: {db_fp8:.2} dB (expected >= 31 dB)"
        );

        // 2. BF16 -> NVFP4 (expect >= 20 dB SQNR).
        let w_nv = load_weight_matrix_quantized(
            &index,
            &HostAllocator,
            "w_bf16",
            out_dim,
            in_dim,
            DenseWeightQuant::Nvfp4,
        )
        .unwrap();
        let LinearWeight::Nvfp4(nv) = w_nv else {
            panic!("expected Nvfp4, got {:?}", w_nv.format());
        };
        let recon_nv = dequant_nvfp4(&nv);
        let db_nv = sqnr_db(&vals, &recon_nv);
        assert!(
            db_nv >= 20.0,
            "BF16 -> NVFP4 SQNR too low: {db_nv:.2} dB (expected >= 20 dB)"
        );

        // 3. FP8-B128 -> NVFP4 (expect >= 20 dB SQNR against FP8 reference).
        let w_fp8_to_nv = load_weight_matrix_quantized(
            &index,
            &HostAllocator,
            "w_fp8",
            out_dim,
            in_dim,
            DenseWeightQuant::Nvfp4,
        )
        .unwrap();
        let LinearWeight::Nvfp4(nv_from_fp8) = w_fp8_to_nv else {
            panic!(
                "expected Nvfp4 from Fp8B128, got {:?}",
                w_fp8_to_nv.format()
            );
        };
        let recon_fp8_nv = dequant_nvfp4(&nv_from_fp8);
        let db_fp8_nv = sqnr_db(&fp8_ref, &recon_fp8_nv);
        assert!(
            db_fp8_nv >= 20.0,
            "FP8-B128 -> NVFP4 SQNR too low: {db_fp8_nv:.2} dB (expected >= 20 dB)"
        );

        // 4. Non-multiple-of-16 in_dim gracefully falls back to FP8-B128 under Nvfp4.
        let w_odd = load_weight_matrix_quantized(
            &index,
            &HostAllocator,
            "w_odd",
            16,
            12,
            DenseWeightQuant::Nvfp4,
        )
        .unwrap();
        assert_eq!(w_odd.format(), LinearQuantFormat::Fp8B128);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds a synthetic MLA+MoE checkpoint and checks Recipe A2 and Nvfp4All policies"
    )]
    fn dynamic_quant_preserves_kv_b_proj_and_router_native() {
        let tmp = tempfile::tempdir().unwrap();
        let h = 32usize;
        let n_q = 2usize;
        let qr = 16usize;
        let kvr = 16usize;
        let nope_hd = 8usize;
        let rope_hd = 8usize;
        let v_hd = 8usize;
        let num_experts = 4usize;
        let exp_inter = 16usize;
        let sh_inter = 16usize;
        let lat = 16usize;

        let mut ts: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut add_bf16 = |name: &str, shape: Vec<usize>, seed: u64| {
            let n: usize = shape.iter().product();
            ts.push((
                name.to_owned(),
                Dtype::BF16,
                shape,
                bf16_bytes(&pseudo_gaussian(n, seed)),
            ));
        };
        add_bf16("model.layers.0.input_layernorm.weight", vec![h], 1);
        add_bf16("model.layers.0.post_attention_layernorm.weight", vec![h], 2);
        add_bf16("model.layers.0.self_attn.q_a_proj.weight", vec![qr, h], 3);
        add_bf16("model.layers.0.self_attn.q_a_layernorm.weight", vec![qr], 4);
        add_bf16(
            "model.layers.0.self_attn.q_b_proj.weight",
            vec![n_q * (nope_hd + rope_hd), qr],
            5,
        );
        add_bf16(
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
            vec![kvr + rope_hd, h],
            6,
        );
        add_bf16(
            "model.layers.0.self_attn.kv_a_layernorm.weight",
            vec![kvr],
            7,
        );
        add_bf16(
            "model.layers.0.self_attn.kv_b_proj.weight",
            vec![n_q * (nope_hd + v_hd), kvr],
            8,
        );
        add_bf16(
            "model.layers.0.self_attn.linear_gate.weight",
            vec![n_q * v_hd, h],
            9,
        );
        add_bf16(
            "model.layers.0.self_attn.o_proj.weight",
            vec![h, n_q * v_hd],
            10,
        );
        add_bf16("model.layers.0.mlp.gate.weight", vec![num_experts, h], 11);
        add_bf16(
            "model.layers.0.mlp.routed_expert_down_proj.weight",
            vec![lat, h],
            12,
        );
        add_bf16(
            "model.layers.0.mlp.routed_expert_up_proj.weight",
            vec![h, lat],
            13,
        );
        add_bf16(
            "model.layers.0.mlp.shared_experts.gate_proj.weight",
            vec![sh_inter, h],
            14,
        );
        add_bf16(
            "model.layers.0.mlp.shared_experts.up_proj.weight",
            vec![sh_inter, h],
            15,
        );
        add_bf16(
            "model.layers.0.mlp.shared_experts.down_proj.weight",
            vec![h, sh_inter],
            16,
        );
        for e in 0..num_experts {
            add_bf16(
                &format!("model.layers.0.mlp.experts.{e}.up_proj.weight"),
                vec![exp_inter, lat],
                100 + e as u64,
            );
            add_bf16(
                &format!("model.layers.0.mlp.experts.{e}.down_proj.weight"),
                vec![lat, exp_inter],
                200 + e as u64,
            );
        }
        ts.push((
            "model.layers.0.mlp.gate.e_score_correction_bias".to_owned(),
            Dtype::F32,
            vec![num_experts],
            f32_bytes(&vec![0.0; num_experts]),
        ));
        write_st(tmp.path(), &ts);

        let spec = DecoderArchSpec {
            arch_name: "test_mla_moe".to_owned(),
            hidden: h,
            vocab: 64,
            max_position_embeddings: 256,
            residual_streams: 1,
            residual: ResidualSpec::Standard,
            loop_config: None,
            embed: EmbedSpec::default(),
            layers: vec![LayerSpec {
                pre_mixer_norm: Some(NormSpec::standard(1e-6)),
                post_mixer_norm: None,
                mixer: MixerSpec::Mla {
                    n_q,
                    q_lora_rank: Some(qr),
                    kv_lora_rank: kvr,
                    qk_nope_head_dim: nope_hd,
                    qk_rope_head_dim: rope_hd,
                    v_head_dim: v_hd,
                    pos_enc: PosEncSpec::Rope {
                        theta: 10_000.0,
                        partial_rotary_factor: 1.0,
                    },
                    kv_enc: KvCacheEncSpec::Bf16,
                    window: None,
                    output_gate: true,
                    learnable_sink: false,
                    interleaved_rope: false,
                    indexer: None,
                },
                pre_ffn_norm: Some(NormSpec::standard(1e-6)),
                post_ffn_norm: None,
                ffn: Some(FfnSpec::Moe {
                    num_experts,
                    top_k: 2,
                    expert_intermediate_size: exp_inter,
                    activation: MoeActivation::Relu2,
                    router: RouterKind::SigmoidBias {
                        n_group: 1,
                        topk_group: 1,
                    },
                    route_scale: 1.0,
                    norm_topk_prob: true,
                    shared_experts: 1,
                    shared_intermediate_size: sh_inter,
                    latent_dim: Some(lat),
                }),
                kv_source_layer: None,
                candidate_source_layer: None,
            }],
            final_norm: NormSpec::standard(1e-6),
            lm_head: LmHeadSpec {
                tied_embeddings: false,
                output_multiplier: 1.0,
                logit_softcap: None,
            },
            speculator: SpeculatorSpec::None,
        };
        let index = ShardIndex::open(tmp.path()).unwrap();
        let mut scheme = WeightNameScheme::hy_v4_flash();
        scheme.experts = Some("{prefix}layers.{layer}.mlp.experts.{expert}".to_owned());

        // Recipe A2 (`Nvfp4`): trunk -> NVFP4, sensitive (`q_a`, `kv_a`, `routed_latent`) -> FP8-B128,
        // `router_w` -> BF16, `kv_b_proj` (`w_kc_t`/`w_vc`) -> native BF16 bytes.
        let mut stats = DenseQuantStats::default();
        let layer_a2 = load_target_layer_weights_sharded_quantized(
            &index,
            &HostAllocator,
            &spec,
            &scheme,
            0,
            TpShard::NONE,
            DenseWeightQuant::Nvfp4,
            Some(&mut stats),
        )
        .unwrap();
        let GenericMixerWeights::Mla(ref mla) = layer_a2.mixer else {
            panic!("expected Mla");
        };
        assert_eq!(
            mla.q_a_proj.as_ref().unwrap().format(),
            LinearQuantFormat::Fp8B128
        );
        assert_eq!(mla.kv_a_proj_with_mqa.format(), LinearQuantFormat::Fp8B128);
        assert_eq!(mla.q_b_proj.format(), LinearQuantFormat::Nvfp4);
        assert_eq!(
            mla.gate_proj.as_ref().unwrap().format(),
            LinearQuantFormat::Nvfp4
        );
        assert_eq!(mla.o_proj.format(), LinearQuantFormat::Nvfp4);
        // `kv_b_proj` absorbed matrices stay native BF16 (`n_q * qk_nope * kvr * 2` and `n_q * v_hd * kvr * 2`).
        assert_eq!(mla.w_kc_t.len(), n_q * nope_hd * kvr * 2);
        assert_eq!(mla.w_vc.len(), n_q * v_hd * kvr * 2);

        let Some(GenericFfnWeights::Moe(ref moe)) = layer_a2.ffn else {
            panic!("expected Moe");
        };
        assert_eq!(moe.router_w.format(), LinearQuantFormat::Bf16);
        assert_eq!(
            moe.latent_down.as_ref().unwrap().format(),
            LinearQuantFormat::Fp8B128
        );
        assert_eq!(
            moe.latent_up.as_ref().unwrap().format(),
            LinearQuantFormat::Fp8B128
        );
        assert_eq!(
            moe.shared_gate.as_ref().unwrap().format(),
            LinearQuantFormat::Nvfp4
        );
        assert_eq!(
            moe.shared_up.as_ref().unwrap().format(),
            LinearQuantFormat::Nvfp4
        );
        assert_eq!(
            moe.shared_down.as_ref().unwrap().format(),
            LinearQuantFormat::Nvfp4
        );
        assert_eq!(stats.fp8_b128_tensors, 4); // q_a, kv_a, latent_down, latent_up
        assert_eq!(stats.nvfp4_tensors, 6); // q_b, linear_gate, o_proj, shared_{gate,up,down}
        assert!(stats.dst_bytes < stats.src_bytes);

        // `Nvfp4All`: sensitive projections also become NVFP4, while `router_w` stays BF16.
        let layer_all = load_target_layer_weights_sharded_quantized(
            &index,
            &HostAllocator,
            &spec,
            &scheme,
            0,
            TpShard::NONE,
            DenseWeightQuant::Nvfp4All,
            None,
        )
        .unwrap();
        let GenericMixerWeights::Mla(ref mla_all) = layer_all.mixer else {
            panic!("expected Mla");
        };
        assert_eq!(
            mla_all.q_a_proj.as_ref().unwrap().format(),
            LinearQuantFormat::Nvfp4
        );
        assert_eq!(
            mla_all.kv_a_proj_with_mqa.format(),
            LinearQuantFormat::Nvfp4
        );
        let Some(GenericFfnWeights::Moe(ref moe_all)) = layer_all.ffn else {
            panic!("expected Moe");
        };
        assert_eq!(moe_all.router_w.format(), LinearQuantFormat::Bf16);
        assert_eq!(
            moe_all.latent_down.as_ref().unwrap().format(),
            LinearQuantFormat::Nvfp4
        );
        assert_eq!(
            moe_all.latent_up.as_ref().unwrap().format(),
            LinearQuantFormat::Nvfp4
        );
    }
}
