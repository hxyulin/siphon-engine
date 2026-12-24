//! Weight storage enums, header-only streaming safetensors loader (raw NVFP4 & packed
//! `dsv41_quant.json` including stage-sharded dirs), and deterministic synthetic weight builders
//! for DeepSeek-V4.1-Flash.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::{self, File},
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};
use memmap2::Mmap;
use serde_json::Value;

use crate::{
    absvq::{
        ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB, MoeMatrixFormat,
        dequant_mxfp4_row, dequant_nvfp4_row, fwht_256_inplace,
    },
    dsv41::{
        Dsv41Config,
        quant_manifest::{Dsv41LayerQuantSpec, Dsv41QuantManifest},
    },
    engram::{EngramDiskStore, load_or_build_compressed_token_map, read_safetensors_header_json},
    host_sampling::splitmix64_f32,
    nvfp4_host::{bf16_bits_to_f32, fp8_e4m3_to_f32, ue8m0_to_f32},
};

// ---------------------------------------------------------------------------
// Generic Dense Linear & MoE Expert Weight Enums
// ---------------------------------------------------------------------------

/// Dense weight matrix supporting BF16, FP32, block-32×32 FP8-E4M3 + UE8M0 scales, and
/// ModelOpt block-16 NVFP4 (`E2M1` packed nibbles + `FP8-E4M3` scales + scalar `f32` `gs2`).
#[derive(Debug, Clone)]
pub enum Dsv41LinearWeight {
    Bf16 {
        data: Vec<u16>,
        out_dim: usize,
        in_dim: usize,
    },
    Fp32 {
        data: Vec<f32>,
        out_dim: usize,
        in_dim: usize,
    },
    Fp8B32Ue8m0 {
        weight: Vec<u8>,
        scale: Vec<u8>,
        out_dim: usize,
        in_dim: usize,
    },
    Nvfp4 {
        weight: Vec<u8>,
        scale: Vec<u8>,
        gs2: f32,
        out_dim: usize,
        in_dim: usize,
    },
}

impl Dsv41LinearWeight {
    #[must_use]
    pub const fn out_dim(&self) -> usize {
        match self {
            Self::Bf16 { out_dim, .. }
            | Self::Fp32 { out_dim, .. }
            | Self::Fp8B32Ue8m0 { out_dim, .. }
            | Self::Nvfp4 { out_dim, .. } => *out_dim,
        }
    }

    #[must_use]
    pub const fn in_dim(&self) -> usize {
        match self {
            Self::Bf16 { in_dim, .. }
            | Self::Fp32 { in_dim, .. }
            | Self::Fp8B32Ue8m0 { in_dim, .. }
            | Self::Nvfp4 { in_dim, .. } => *in_dim,
        }
    }

    /// Computes `out = W @ x` (`[out_dim] = [out_dim, in_dim] @ [in_dim]`).
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim());
        debug_assert_eq!(out.len(), self.out_dim());
        match self {
            Self::Bf16 {
                data,
                out_dim,
                in_dim,
            } => {
                for (r, dst) in out.iter_mut().enumerate().take(*out_dim) {
                    let row = &data[r * *in_dim..(r + 1) * *in_dim];
                    let mut acc = 0.0f32;
                    for (&wb, &xv) in row.iter().zip(x) {
                        acc = bf16_bits_to_f32(wb).mul_add(xv, acc);
                    }
                    *dst = acc;
                }
            }
            Self::Fp32 {
                data,
                out_dim,
                in_dim,
            } => {
                for (r, dst) in out.iter_mut().enumerate().take(*out_dim) {
                    let row = &data[r * *in_dim..(r + 1) * *in_dim];
                    let mut acc = 0.0f32;
                    for (&wv, &xv) in row.iter().zip(x) {
                        acc = wv.mul_add(xv, acc);
                    }
                    *dst = acc;
                }
            }
            Self::Fp8B32Ue8m0 {
                weight,
                scale,
                out_dim,
                in_dim,
            } => {
                let s_cols = in_dim.div_ceil(32);
                for (r, dst) in out.iter_mut().enumerate().take(*out_dim) {
                    let s_row = (r / 32) * s_cols;
                    let w_row = &weight[r * *in_dim..(r + 1) * *in_dim];
                    let mut acc = 0.0f32;
                    for cb in 0..s_cols {
                        let sc = ue8m0_to_f32(scale[s_row + cb]);
                        let c0 = cb * 32;
                        let c1 = (c0 + 32).min(*in_dim);
                        let mut blk = 0.0f32;
                        for c in c0..c1 {
                            blk = fp8_e4m3_to_f32(w_row[c]).mul_add(x[c], blk);
                        }
                        acc = blk.mul_add(sc, acc);
                    }
                    *dst = acc;
                }
            }
            Self::Nvfp4 {
                weight,
                scale,
                gs2,
                out_dim,
                in_dim,
            } => {
                let w_stride = in_dim / 2;
                let s_stride = in_dim / 16;
                let mut row_f32 = vec![0.0_f32; *in_dim];
                for (r, dst) in out.iter_mut().enumerate().take(*out_dim) {
                    dequant_nvfp4_row(
                        &weight[r * w_stride..(r + 1) * w_stride],
                        &scale[r * s_stride..(r + 1) * s_stride],
                        *gs2,
                        &mut row_f32,
                    );
                    let mut acc = 0.0_f32;
                    for (&wv, &xv) in row_f32.iter().zip(x) {
                        acc = wv.mul_add(xv, acc);
                    }
                    *dst = acc;
                }
            }
        }
    }

    /// Convenience allocating `W @ x`.
    #[must_use]
    pub fn matvec_vec(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_dim()];
        self.matvec(x, &mut out);
        out
    }

    /// Grouped block-diagonal `wo_a`: `o` has `[n_groups * group_in_dim]`, `self` has
    /// `[n_groups * o_lora_rank, group_in_dim]`, output has `[n_groups * o_lora_rank]`.
    pub fn grouped_matvec(&self, o: &[f32], n_groups: usize, o_lora_rank: usize, out: &mut [f32]) {
        let group_in = self.in_dim();
        debug_assert_eq!(self.out_dim(), n_groups * o_lora_rank);
        debug_assert_eq!(o.len(), n_groups * group_in);
        debug_assert_eq!(out.len(), n_groups * o_lora_rank);
        match self {
            Self::Bf16 { data, .. } => {
                for g in 0..n_groups {
                    let og = &o[g * group_in..(g + 1) * group_in];
                    for lr in 0..o_lora_rank {
                        let r = g * o_lora_rank + lr;
                        let row = &data[r * group_in..(r + 1) * group_in];
                        let mut acc = 0.0f32;
                        for (&wb, &ov) in row.iter().zip(og) {
                            acc = bf16_bits_to_f32(wb).mul_add(ov, acc);
                        }
                        out[r] = acc;
                    }
                }
            }
            Self::Fp32 { data, .. } => {
                for g in 0..n_groups {
                    let og = &o[g * group_in..(g + 1) * group_in];
                    for lr in 0..o_lora_rank {
                        let r = g * o_lora_rank + lr;
                        let row = &data[r * group_in..(r + 1) * group_in];
                        let mut acc = 0.0f32;
                        for (&wv, &ov) in row.iter().zip(og) {
                            acc = wv.mul_add(ov, acc);
                        }
                        out[r] = acc;
                    }
                }
            }
            Self::Fp8B32Ue8m0 { weight, scale, .. } => {
                let s_cols = group_in.div_ceil(32);
                for g in 0..n_groups {
                    let og = &o[g * group_in..(g + 1) * group_in];
                    for lr in 0..o_lora_rank {
                        let r = g * o_lora_rank + lr;
                        let s_row = (r / 32) * s_cols;
                        let w_row = &weight[r * group_in..(r + 1) * group_in];
                        let mut acc = 0.0f32;
                        for cb in 0..s_cols {
                            let sc = ue8m0_to_f32(scale[s_row + cb]);
                            let c0 = cb * 32;
                            let c1 = (c0 + 32).min(group_in);
                            let mut blk = 0.0f32;
                            for c in c0..c1 {
                                blk = fp8_e4m3_to_f32(w_row[c]).mul_add(og[c], blk);
                            }
                            acc = blk.mul_add(sc, acc);
                        }
                        out[r] = acc;
                    }
                }
            }
            Self::Nvfp4 {
                weight, scale, gs2, ..
            } => {
                let w_stride = group_in / 2;
                let s_stride = group_in / 16;
                let mut row_f32 = vec![0.0_f32; group_in];
                for g in 0..n_groups {
                    let og = &o[g * group_in..(g + 1) * group_in];
                    for lr in 0..o_lora_rank {
                        let r = g * o_lora_rank + lr;
                        dequant_nvfp4_row(
                            &weight[r * w_stride..(r + 1) * w_stride],
                            &scale[r * s_stride..(r + 1) * s_stride],
                            *gs2,
                            &mut row_f32,
                        );
                        let mut acc = 0.0_f32;
                        for (&wv, &ov) in row_f32.iter().zip(og) {
                            acc = wv.mul_add(ov, acc);
                        }
                        out[r] = acc;
                    }
                }
            }
        }
    }

    /// Reads row `idx` (used for token embeddings `[vocab_size, dim]`) into `out`.
    pub fn embed_row(&self, idx: usize, out: &mut [f32]) -> Result<()> {
        ensure!(
            idx < self.out_dim(),
            "embedding index {idx} out of bounds ({})",
            self.out_dim()
        );
        ensure!(out.len() == self.in_dim());
        let in_dim = self.in_dim();
        match self {
            Self::Bf16 { data, .. } => {
                for (dst, &wb) in out.iter_mut().zip(&data[idx * in_dim..(idx + 1) * in_dim]) {
                    *dst = bf16_bits_to_f32(wb);
                }
            }
            Self::Fp32 { data, .. } => {
                out.copy_from_slice(&data[idx * in_dim..(idx + 1) * in_dim]);
            }
            Self::Fp8B32Ue8m0 { weight, scale, .. } => {
                let s_cols = in_dim.div_ceil(32);
                let s_row = (idx / 32) * s_cols;
                let w_row = &weight[idx * in_dim..(idx + 1) * in_dim];
                for (c, dst) in out.iter_mut().enumerate() {
                    let sc = ue8m0_to_f32(scale[s_row + c / 32]);
                    *dst = fp8_e4m3_to_f32(w_row[c]) * sc;
                }
            }
            Self::Nvfp4 {
                weight, scale, gs2, ..
            } => {
                let w_stride = in_dim / 2;
                let s_stride = in_dim / 16;
                dequant_nvfp4_row(
                    &weight[idx * w_stride..(idx + 1) * w_stride],
                    &scale[idx * s_stride..(idx + 1) * s_stride],
                    *gs2,
                    out,
                );
            }
        }
        Ok(())
    }
}

#[inline]
fn nearest_e2m1_code(v: f32) -> u8 {
    let sign = if v < 0.0 { 8u8 } else { 0u8 };
    let a = v.abs();
    let mag: u8 = if a < 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a < 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a < 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a < 5.0 {
        6
    } else {
        7
    };
    sign | mag
}

/// Dequantizes any [`Dsv41LinearWeight`] into a row-major `f32` vector `[out_dim * in_dim]`.
#[must_use]
pub fn dequant_linear_to_f32(lin: &Dsv41LinearWeight) -> Vec<f32> {
    let out_dim = lin.out_dim();
    let in_dim = lin.in_dim();
    match lin {
        Dsv41LinearWeight::Fp32 { data, .. } => data.clone(),
        Dsv41LinearWeight::Bf16 { data, .. } => data.iter().map(|&b| bf16_bits_to_f32(b)).collect(),
        Dsv41LinearWeight::Fp8B32Ue8m0 { weight, scale, .. } => {
            let s_cols = in_dim.div_ceil(32);
            let mut out = vec![0.0_f32; out_dim * in_dim];
            for r in 0..out_dim {
                let s_row = (r / 32) * s_cols;
                let w_row = &weight[r * in_dim..(r + 1) * in_dim];
                let o_row = &mut out[r * in_dim..(r + 1) * in_dim];
                for c in 0..in_dim {
                    let sc = ue8m0_to_f32(scale[s_row + c / 32]);
                    o_row[c] = fp8_e4m3_to_f32(w_row[c]) * sc;
                }
            }
            out
        }
        Dsv41LinearWeight::Nvfp4 {
            weight, scale, gs2, ..
        } => {
            let w_stride = in_dim / 2;
            let s_stride = in_dim / 16;
            let mut out = vec![0.0_f32; out_dim * in_dim];
            for r in 0..out_dim {
                dequant_nvfp4_row(
                    &weight[r * w_stride..(r + 1) * w_stride],
                    &scale[r * s_stride..(r + 1) * s_stride],
                    *gs2,
                    &mut out[r * in_dim..(r + 1) * in_dim],
                );
            }
            out
        }
    }
}

/// Quantizes any [`Dsv41LinearWeight`] with `in_dim % 16 == 0` into a packed ModelOpt
/// [`Dsv41LinearWeight::Nvfp4`] (`weight: [out_dim, in_dim/2]` U8 nibbles,
/// `scale: [out_dim, in_dim/16]` FP8-E4M3, scalar `gs2: f32`).
pub fn quantize_linear_to_nvfp4(lin: &Dsv41LinearWeight) -> Result<Dsv41LinearWeight> {
    let out_dim = lin.out_dim();
    let in_dim = lin.in_dim();
    ensure!(
        in_dim.is_multiple_of(16),
        "NVFP4 dense linear requires in_dim ({in_dim}) to be a multiple of 16"
    );
    let vals = dequant_linear_to_f32(lin);
    let mut tensor_amax = 0.0_f32;
    for &v in &vals {
        let a = v.abs();
        if a.is_finite() && a > tensor_amax {
            tensor_amax = a;
        }
    }
    let w_stride = in_dim / 2;
    let s_stride = in_dim / 16;
    let mut weight = vec![0u8; out_dim * w_stride];
    let mut scale = vec![0u8; out_dim * s_stride];
    if tensor_amax <= 0.0 {
        return Ok(Dsv41LinearWeight::Nvfp4 {
            weight,
            scale,
            gs2: 1.0_f32,
            out_dim,
            in_dim,
        });
    }
    let gs2 = (tensor_amax / (6.0_f32 * 448.0_f32)).max(1e-12_f32);
    let inv_gs2 = 1.0_f32 / gs2;

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(out_dim.max(1));
    let chunk_rows = out_dim.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut w_rem = weight.as_mut_slice();
        let mut s_rem = scale.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < out_dim {
            let take = chunk_rows.min(out_dim - r0);
            let src_slice = &vals[r0 * in_dim..(r0 + take) * in_dim];
            let (w_chunk, w_next) = w_rem.split_at_mut(take * w_stride);
            let (s_chunk, s_next) = s_rem.split_at_mut(take * s_stride);
            w_rem = w_next;
            s_rem = s_next;
            r0 += take;
            scope.spawn(move || {
                for r in 0..take {
                    let row = &src_slice[r * in_dim..(r + 1) * in_dim];
                    let w_row = &mut w_chunk[r * w_stride..(r + 1) * w_stride];
                    let s_row = &mut s_chunk[r * s_stride..(r + 1) * s_stride];
                    for (blk, s_dst) in s_row.iter_mut().enumerate().take(s_stride) {
                        let c0 = blk * 16;
                        let block = &row[c0..c0 + 16];
                        let mut amax = 0.0_f32;
                        for &v in block {
                            amax = amax.max(v.abs());
                        }
                        if amax <= 0.0 {
                            *s_dst = 0;
                            continue;
                        }
                        let raw_s = (amax / 6.0_f32) * inv_gs2;
                        let s_byte = crate::decoder_engine::transport::f32_to_fp8_e4m3(raw_s);
                        *s_dst = s_byte;
                        let sc = fp8_e4m3_to_f32(s_byte) * gs2;
                        if sc <= 0.0 {
                            continue;
                        }
                        let inv_sc = 1.0_f32 / sc;
                        let byte_base = blk * 8;
                        for p in 0..8 {
                            let lo = nearest_e2m1_code(block[p * 2] * inv_sc);
                            let hi = nearest_e2m1_code(block[p * 2 + 1] * inv_sc);
                            w_row[byte_base + p] = (lo & 0x0f) | ((hi & 0x0f) << 4);
                        }
                    }
                }
            });
        }
    });

    Ok(Dsv41LinearWeight::Nvfp4 {
        weight,
        scale,
        gs2,
        out_dim,
        in_dim,
    })
}

/// Contiguous MoE expert weight slab across all experts of one projection (`w1`, `w2`, or `w3`).
#[derive(Debug, Clone)]
pub enum Dsv41ExpertWeight {
    Bf16 {
        data: Vec<u16>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
    },
    Nvfp4 {
        weight: Vec<u8>,
        weight_scale: Vec<u8>,
        weight_scale_2: Vec<f32>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
    },
    Mxfp4 {
        weight: Vec<u8>,
        scale: Vec<u8>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
    },
    AbsVq4d256 {
        codes: Vec<u8>,
        scales: Vec<u16>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    },
    AbsVq4096 {
        codes: Vec<u8>,
        scales: Vec<u16>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    },
    AbsVq8d256 {
        codes: Vec<u8>,
        scales: Vec<u16>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    },
    AbsVq8d16 {
        codes: Vec<u8>,
        scales: Vec<u16>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    },
    QtipV2K3 {
        codes: Vec<u8>,
        scales: Vec<u16>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    },
    QtipV2K4 {
        codes: Vec<u8>,
        scales: Vec<u16>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    },
    QtipV2K5 {
        codes: Vec<u8>,
        scales: Vec<u16>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    },
    QtipV2K6 {
        codes: Vec<u8>,
        scales: Vec<u16>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    },
    QtipV2K7 {
        codes: Vec<u8>,
        scales: Vec<u16>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    },
    T16K2 {
        codes: Vec<u8>,
        scales: Vec<u16>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    },
    T16K3 {
        codes: Vec<u8>,
        scales: Vec<u16>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    },
    T16K4 {
        codes: Vec<u8>,
        scales: Vec<u16>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    },
    T16K5 {
        codes: Vec<u8>,
        scales: Vec<u16>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    },
    T16K6 {
        codes: Vec<u8>,
        scales: Vec<u16>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    },
    T16K7 {
        codes: Vec<u8>,
        scales: Vec<u16>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    },
    T16K8 {
        codes: Vec<u8>,
        scales: Vec<u16>,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    },
}

impl Dsv41ExpertWeight {
    #[must_use]
    pub const fn num_experts(&self) -> usize {
        match self {
            Self::Bf16 { num_experts, .. }
            | Self::Nvfp4 { num_experts, .. }
            | Self::Mxfp4 { num_experts, .. }
            | Self::AbsVq4d256 { num_experts, .. }
            | Self::AbsVq4096 { num_experts, .. }
            | Self::AbsVq8d256 { num_experts, .. }
            | Self::AbsVq8d16 { num_experts, .. }
            | Self::QtipV2K3 { num_experts, .. }
            | Self::QtipV2K4 { num_experts, .. }
            | Self::QtipV2K5 { num_experts, .. }
            | Self::QtipV2K6 { num_experts, .. }
            | Self::QtipV2K7 { num_experts, .. }
            | Self::T16K2 { num_experts, .. }
            | Self::T16K3 { num_experts, .. }
            | Self::T16K4 { num_experts, .. }
            | Self::T16K5 { num_experts, .. }
            | Self::T16K6 { num_experts, .. }
            | Self::T16K7 { num_experts, .. }
            | Self::T16K8 { num_experts, .. } => *num_experts,
        }
    }

    #[must_use]
    pub const fn out_dim(&self) -> usize {
        match self {
            Self::Bf16 { out_dim, .. }
            | Self::Nvfp4 { out_dim, .. }
            | Self::Mxfp4 { out_dim, .. }
            | Self::AbsVq4d256 { out_dim, .. }
            | Self::AbsVq4096 { out_dim, .. }
            | Self::AbsVq8d256 { out_dim, .. }
            | Self::AbsVq8d16 { out_dim, .. }
            | Self::QtipV2K3 { out_dim, .. }
            | Self::QtipV2K4 { out_dim, .. }
            | Self::QtipV2K5 { out_dim, .. }
            | Self::QtipV2K6 { out_dim, .. }
            | Self::QtipV2K7 { out_dim, .. }
            | Self::T16K2 { out_dim, .. }
            | Self::T16K3 { out_dim, .. }
            | Self::T16K4 { out_dim, .. }
            | Self::T16K5 { out_dim, .. }
            | Self::T16K6 { out_dim, .. }
            | Self::T16K7 { out_dim, .. }
            | Self::T16K8 { out_dim, .. } => *out_dim,
        }
    }

    #[must_use]
    pub const fn in_dim(&self) -> usize {
        match self {
            Self::Bf16 { in_dim, .. }
            | Self::Nvfp4 { in_dim, .. }
            | Self::Mxfp4 { in_dim, .. }
            | Self::AbsVq4d256 { in_dim, .. }
            | Self::AbsVq4096 { in_dim, .. }
            | Self::AbsVq8d256 { in_dim, .. }
            | Self::AbsVq8d16 { in_dim, .. }
            | Self::QtipV2K3 { in_dim, .. }
            | Self::QtipV2K4 { in_dim, .. }
            | Self::QtipV2K5 { in_dim, .. }
            | Self::QtipV2K6 { in_dim, .. }
            | Self::QtipV2K7 { in_dim, .. }
            | Self::T16K2 { in_dim, .. }
            | Self::T16K3 { in_dim, .. }
            | Self::T16K4 { in_dim, .. }
            | Self::T16K5 { in_dim, .. }
            | Self::T16K6 { in_dim, .. }
            | Self::T16K7 { in_dim, .. }
            | Self::T16K8 { in_dim, .. } => *in_dim,
        }
    }

    /// Computes `out = W_expert @ x` for a single routed expert `expert_idx`.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches BF16, NVFP4, MXFP4, AbsVQ-4D-256, and AbsVQ-8D-4096 expert matvecs"
    )]
    pub fn expert_matvec(&self, expert_idx: usize, x: &[f32], out: &mut [f32]) {
        debug_assert!(expert_idx < self.num_experts());
        debug_assert_eq!(x.len(), self.in_dim());
        debug_assert_eq!(out.len(), self.out_dim());
        match self {
            Self::Bf16 {
                data,
                out_dim,
                in_dim,
                ..
            } => {
                let e_base = expert_idx * *out_dim * *in_dim;
                for (r, dst) in out.iter_mut().enumerate().take(*out_dim) {
                    let row = &data[e_base + r * *in_dim..e_base + (r + 1) * *in_dim];
                    let mut acc = 0.0f32;
                    for (&wb, &xv) in row.iter().zip(x) {
                        acc = bf16_bits_to_f32(wb).mul_add(xv, acc);
                    }
                    *dst = acc;
                }
            }
            Self::Nvfp4 {
                weight,
                weight_scale,
                weight_scale_2,
                out_dim,
                in_dim,
                ..
            } => {
                let q_row_len = *in_dim / 2;
                let s_row_len = *in_dim / 16;
                let gs2 = weight_scale_2[expert_idx];
                let mut row_f32 = vec![0.0f32; *in_dim];
                let row_base = expert_idx * *out_dim;
                for (r, dst) in out.iter_mut().enumerate().take(*out_dim) {
                    let gr = row_base + r;
                    dequant_nvfp4_row(
                        &weight[gr * q_row_len..(gr + 1) * q_row_len],
                        &weight_scale[gr * s_row_len..(gr + 1) * s_row_len],
                        gs2,
                        &mut row_f32,
                    );
                    let mut acc = 0.0f32;
                    for (&wv, &xv) in row_f32.iter().zip(x) {
                        acc = wv.mul_add(xv, acc);
                    }
                    *dst = acc;
                }
            }
            Self::Mxfp4 {
                weight,
                scale,
                out_dim,
                in_dim,
                ..
            } => {
                let q_row_len = *in_dim / 2;
                let s_row_len = *in_dim / 32;
                let mut row_f32 = vec![0.0f32; *in_dim];
                let row_base = expert_idx * *out_dim;
                for (r, dst) in out.iter_mut().enumerate().take(*out_dim) {
                    let gr = row_base + r;
                    dequant_mxfp4_row(
                        &weight[gr * q_row_len..(gr + 1) * q_row_len],
                        &scale[gr * s_row_len..(gr + 1) * s_row_len],
                        &mut row_f32,
                    );
                    let mut acc = 0.0f32;
                    for (&wv, &xv) in row_f32.iter().zip(x) {
                        acc = wv.mul_add(xv, acc);
                    }
                    *dst = acc;
                }
            }
            Self::AbsVq4d256 {
                codes,
                scales,
                out_dim,
                in_dim,
                group_shift,
                ..
            } => {
                // H_256 is symmetric orthogonal: dot(x, H_256(w_rot)) == dot(H_256(x), w_rot).
                let n_chunks = *in_dim / 256;
                let mut x_rot = x.to_vec();
                for ch in 0..n_chunks {
                    let mut blk = [0.0f32; 256];
                    blk.copy_from_slice(&x_rot[ch * 256..(ch + 1) * 256]);
                    fwht_256_inplace(&mut blk);
                    x_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
                }
                let q_row_len = n_chunks * 96;
                let s_row_len = *in_dim >> *group_shift;
                let row_base = expert_idx * *out_dim;
                for (r, dst) in out.iter_mut().enumerate().take(*out_dim) {
                    let gr = row_base + r;
                    let q_row = &codes[gr * q_row_len..(gr + 1) * q_row_len];
                    let s_row = &scales[gr * s_row_len..(gr + 1) * s_row_len];
                    let mut acc = 0.0f32;
                    for ch in 0..n_chunks {
                        let ch_q = &q_row[ch * 96..(ch + 1) * 96];
                        let x_ch = &x_rot[ch * 256..(ch + 1) * 256];
                        for lane in 0..32 {
                            let idx0 = usize::from(ch_q[lane * 2]);
                            let idx1 = usize::from(ch_q[lane * 2 + 1]);
                            let sgn = ch_q[64 + lane];
                            let sc64 = f16::from_bits(s_row[(ch * 256 + lane * 8) >> *group_shift])
                                .to_f32()
                                * (1.0 / 64.0);
                            let mut lane_acc = 0.0f32;
                            let base = lane * 8;
                            for j in 0..4 {
                                let c0 = f32::from(ABSVQ_4D256_CB[idx0 * 4 + j]);
                                let w0 = if (sgn & (1u8 << j)) != 0 { -c0 } else { c0 };
                                lane_acc = w0.mul_add(x_ch[base + j], lane_acc);
                                let c1 = f32::from(ABSVQ_4D256_CB[idx1 * 4 + j]);
                                let w1 = if (sgn & (1u8 << (j + 4))) != 0 {
                                    -c1
                                } else {
                                    c1
                                };
                                lane_acc = w1.mul_add(x_ch[base + 4 + j], lane_acc);
                            }
                            acc = lane_acc.mul_add(sc64, acc);
                        }
                    }
                    *dst = acc;
                }
            }
            Self::AbsVq4096 {
                codes,
                scales,
                out_dim,
                in_dim,
                group_shift,
                ..
            } => {
                let n_chunks = *in_dim / 256;
                let mut x_rot = x.to_vec();
                for ch in 0..n_chunks {
                    let mut blk = [0.0f32; 256];
                    blk.copy_from_slice(&x_rot[ch * 256..(ch + 1) * 256]);
                    fwht_256_inplace(&mut blk);
                    x_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
                }
                let q_row_len = n_chunks * 80;
                let s_row_len = *in_dim >> *group_shift;
                let row_base = expert_idx * *out_dim;
                for (r, dst) in out.iter_mut().enumerate().take(*out_dim) {
                    let gr = row_base + r;
                    let q_row = &codes[gr * q_row_len..(gr + 1) * q_row_len];
                    let s_row = &scales[gr * s_row_len..(gr + 1) * s_row_len];
                    let mut acc = 0.0f32;
                    for ch in 0..n_chunks {
                        let ch_q = &q_row[ch * 80..(ch + 1) * 80];
                        let x_ch = &x_rot[ch * 256..(ch + 1) * 256];
                        for lane in 0..32 {
                            let p = (lane >> 1) * 3;
                            let idx = if (lane & 1) == 0 {
                                usize::from(ch_q[p]) | (usize::from(ch_q[p + 1] & 0x0F) << 8)
                            } else {
                                usize::from(ch_q[p + 1] >> 4) | (usize::from(ch_q[p + 2]) << 4)
                            };
                            let sgn = ch_q[48 + lane];
                            let sc64 = f16::from_bits(s_row[(ch * 256 + lane * 8) >> *group_shift])
                                .to_f32()
                                * (1.0 / 64.0);
                            let mut lane_acc = 0.0f32;
                            let base = lane * 8;
                            for j in 0..8 {
                                let c = f32::from(ABSVQ_4096_CB[idx * 8 + j]);
                                let w = if (sgn & (1u8 << j)) != 0 { -c } else { c };
                                lane_acc = w.mul_add(x_ch[base + j], lane_acc);
                            }
                            acc = lane_acc.mul_add(sc64, acc);
                        }
                    }
                    *dst = acc;
                }
            }
            Self::AbsVq8d256 {
                codes,
                scales,
                out_dim,
                in_dim,
                group_shift,
                ..
            } => {
                let n_chunks = *in_dim / 256;
                let mut x_rot = x.to_vec();
                for ch in 0..n_chunks {
                    let mut blk = [0.0f32; 256];
                    blk.copy_from_slice(&x_rot[ch * 256..(ch + 1) * 256]);
                    fwht_256_inplace(&mut blk);
                    x_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
                }
                let q_row_len = n_chunks * 64;
                let s_row_len = *in_dim >> *group_shift;
                let row_base = expert_idx * *out_dim;
                for (r, dst) in out.iter_mut().enumerate().take(*out_dim) {
                    let gr = row_base + r;
                    let q_row = &codes[gr * q_row_len..(gr + 1) * q_row_len];
                    let s_row = &scales[gr * s_row_len..(gr + 1) * s_row_len];
                    let mut acc = 0.0f32;
                    for ch in 0..n_chunks {
                        let ch_q = &q_row[ch * 64..(ch + 1) * 64];
                        let x_ch = &x_rot[ch * 256..(ch + 1) * 256];
                        for lane in 0..32 {
                            let idx = usize::from(ch_q[lane * 2]);
                            let sgn = ch_q[lane * 2 + 1];
                            let sc64 = f16::from_bits(s_row[(ch * 256 + lane * 8) >> *group_shift])
                                .to_f32()
                                * (1.0 / 64.0);
                            let mut lane_acc = 0.0f32;
                            let base = lane * 8;
                            for j in 0..8 {
                                let c = f32::from(ABSVQ_8D256_CB[idx * 8 + j]);
                                let w = if (sgn & (1u8 << j)) != 0 { -c } else { c };
                                lane_acc = w.mul_add(x_ch[base + j], lane_acc);
                            }
                            acc = lane_acc.mul_add(sc64, acc);
                        }
                    }
                    *dst = acc;
                }
            }
            Self::AbsVq8d16 {
                codes,
                scales,
                out_dim,
                in_dim,
                group_shift,
                ..
            } => {
                let n_chunks = *in_dim / 256;
                let mut x_rot = x.to_vec();
                for ch in 0..n_chunks {
                    let mut blk = [0.0f32; 256];
                    blk.copy_from_slice(&x_rot[ch * 256..(ch + 1) * 256]);
                    fwht_256_inplace(&mut blk);
                    x_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
                }
                let q_row_len = n_chunks * 48;
                let s_row_len = *in_dim >> *group_shift;
                let row_base = expert_idx * *out_dim;
                for (r, dst) in out.iter_mut().enumerate().take(*out_dim) {
                    let gr = row_base + r;
                    let q_row = &codes[gr * q_row_len..(gr + 1) * q_row_len];
                    let s_row = &scales[gr * s_row_len..(gr + 1) * s_row_len];
                    let mut acc = 0.0f32;
                    for ch in 0..n_chunks {
                        let ch_q = &q_row[ch * 48..(ch + 1) * 48];
                        let x_ch = &x_rot[ch * 256..(ch + 1) * 256];
                        for lane in 0..32 {
                            let nib_b = ch_q[lane >> 1];
                            let idx = usize::from(if (lane & 1) != 0 {
                                nib_b >> 4
                            } else {
                                nib_b & 0x0f
                            });
                            let sgn = ch_q[16 + lane];
                            let sc64 = f16::from_bits(s_row[(ch * 256 + lane * 8) >> *group_shift])
                                .to_f32()
                                * (1.0 / 64.0);
                            let mut lane_acc = 0.0f32;
                            let base = lane * 8;
                            for j in 0..8 {
                                let c = f32::from(ABSVQ_8D16_CB[idx * 8 + j]);
                                let w = if (sgn & (1u8 << j)) != 0 { -c } else { c };
                                lane_acc = w.mul_add(x_ch[base + j], lane_acc);
                            }
                            acc = lane_acc.mul_add(sc64, acc);
                        }
                    }
                    *dst = acc;
                }
            }
            Self::QtipV2K3 {
                codes,
                scales,
                out_dim,
                in_dim,
                group_shift,
                ..
            }
            | Self::QtipV2K4 {
                codes,
                scales,
                out_dim,
                in_dim,
                group_shift,
                ..
            }
            | Self::QtipV2K5 {
                codes,
                scales,
                out_dim,
                in_dim,
                group_shift,
                ..
            }
            | Self::QtipV2K6 {
                codes,
                scales,
                out_dim,
                in_dim,
                group_shift,
                ..
            }
            | Self::QtipV2K7 {
                codes,
                scales,
                out_dim,
                in_dim,
                group_shift,
                ..
            } => {
                let k_bits = match self {
                    Self::QtipV2K3 { .. } => 3u32,
                    Self::QtipV2K4 { .. } => 4u32,
                    Self::QtipV2K5 { .. } => 5u32,
                    Self::QtipV2K6 { .. } => 6u32,
                    Self::QtipV2K7 { .. } => 7u32,
                    _ => unreachable!(),
                };
                let n_chunks = *in_dim / 256;
                let mut x_rot = x.to_vec();
                for ch in 0..n_chunks {
                    let mut blk = [0.0f32; 256];
                    blk.copy_from_slice(&x_rot[ch * 256..(ch + 1) * 256]);
                    fwht_256_inplace(&mut blk);
                    x_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
                }
                let q_row_len = n_chunks * crate::qtip::qtip_v2_chunk_bytes(k_bits);
                let s_row_len = *in_dim >> *group_shift;
                let row_base = expert_idx * *out_dim;
                for (r, dst) in out.iter_mut().enumerate().take(*out_dim) {
                    let gr = row_base + r;
                    *dst = crate::qtip::dot_qtip_v2_rot_row(
                        &x_rot,
                        &codes[gr * q_row_len..(gr + 1) * q_row_len],
                        &scales[gr * s_row_len..(gr + 1) * s_row_len],
                        k_bits,
                        *group_shift,
                    );
                }
            }
            Self::T16K2 {
                codes,
                scales,
                out_dim,
                in_dim,
                group_shift,
                ..
            }
            | Self::T16K3 {
                codes,
                scales,
                out_dim,
                in_dim,
                group_shift,
                ..
            }
            | Self::T16K4 {
                codes,
                scales,
                out_dim,
                in_dim,
                group_shift,
                ..
            }
            | Self::T16K5 {
                codes,
                scales,
                out_dim,
                in_dim,
                group_shift,
                ..
            }
            | Self::T16K6 {
                codes,
                scales,
                out_dim,
                in_dim,
                group_shift,
                ..
            }
            | Self::T16K7 {
                codes,
                scales,
                out_dim,
                in_dim,
                group_shift,
                ..
            }
            | Self::T16K8 {
                codes,
                scales,
                out_dim,
                in_dim,
                group_shift,
                ..
            } => {
                let k_bits = match self {
                    Self::T16K2 { .. } => 2u32,
                    Self::T16K3 { .. } => 3u32,
                    Self::T16K4 { .. } => 4u32,
                    Self::T16K5 { .. } => 5u32,
                    Self::T16K6 { .. } => 6u32,
                    Self::T16K7 { .. } => 7u32,
                    Self::T16K8 { .. } => 8u32,
                    _ => unreachable!(),
                };
                let n_chunks = *in_dim / 256;
                let mut x_rot = x.to_vec();
                for ch in 0..n_chunks {
                    let mut blk = [0.0f32; 256];
                    blk.copy_from_slice(&x_rot[ch * 256..(ch + 1) * 256]);
                    fwht_256_inplace(&mut blk);
                    x_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
                }
                let q_row_len = n_chunks * crate::t16::t16_chunk_bytes(k_bits);
                let s_row_len = *in_dim >> (*group_shift & 0x1FFF_FFFF);
                let row_base = expert_idx * *out_dim;
                for (r, dst) in out.iter_mut().enumerate().take(*out_dim) {
                    let gr = row_base + r;
                    *dst = crate::t16::dot_t16_rot_row(
                        &x_rot,
                        &codes[gr * q_row_len..(gr + 1) * q_row_len],
                        &scales[gr * s_row_len..(gr + 1) * s_row_len],
                        k_bits,
                        *group_shift,
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Component Weight Structs
// ---------------------------------------------------------------------------

/// Backing table for one Engram layer (NVMe disk store or in-memory synthetic BF16 rows).
#[derive(Clone)]
pub enum Dsv41EngramTable {
    Disk {
        store: Arc<EngramDiskStore>,
        store_layer_idx: usize,
        head_dim: usize,
    },
    InMemory {
        data: Vec<u16>,
        num_rows: usize,
        head_dim: usize,
    },
}

impl Dsv41EngramTable {
    /// Fetches `rows` into `out` (`rows.len() * head_dim` FP32 values).
    pub fn fetch_rows_f32(&self, rows: &[u64], out: &mut [f32]) -> Result<()> {
        match self {
            Self::Disk {
                store,
                store_layer_idx,
                head_dim,
            } => {
                ensure!(out.len() == rows.len() * *head_dim);
                let mut bf16_buf = vec![bf16::ZERO; out.len()];
                store.fetch_rows_bf16(*store_layer_idx, rows, &mut bf16_buf)?;
                for (dst, &src) in out.iter_mut().zip(&bf16_buf) {
                    *dst = src.to_f32();
                }
                Ok(())
            }
            Self::InMemory {
                data,
                num_rows,
                head_dim,
            } => {
                ensure!(out.len() == rows.len() * *head_dim);
                for (i, &r) in rows.iter().enumerate() {
                    let row = usize::try_from(r)?;
                    ensure!(row < *num_rows, "synthetic engram row {row} >= {num_rows}");
                    let src = &data[row * *head_dim..(row + 1) * *head_dim];
                    let dst = &mut out[i * *head_dim..(i + 1) * *head_dim];
                    for (d, &b) in dst.iter_mut().zip(src) {
                        *d = bf16_bits_to_f32(b);
                    }
                }
                Ok(())
            }
        }
    }
}

/// Engram module weights for one Engram-equipped backbone layer (`1`, `14`).
#[derive(Clone)]
pub struct Dsv41EngramWeights {
    pub layer_hash_index: usize,
    pub table: Dsv41EngramTable,
    pub wkv: Dsv41LinearWeight,
    /// `[hc_mult * dim]` (`q_weight * k_weight` can be kept separately or read directly).
    pub q_weight: Vec<f32>,
    pub k_weight: Vec<f32>,
}

/// KV compressor weights for `kv_source_layer_ids`.
#[derive(Debug, Clone)]
pub struct Dsv41CompressorWeights {
    pub compress_ratio: usize,
    pub norm: Vec<f32>,
    pub wkv: Dsv41LinearWeight,
    /// Present only when `compress_ratio > 1` (`r = 2` softmax pooling gate).
    pub wgate: Option<Dsv41LinearWeight>,
}

/// Sparse-attention indexer weights for `index_source_layer_ids`.
#[derive(Debug, Clone)]
pub struct Dsv41IndexerWeights {
    pub owns_k: bool,
    pub wq_b: Dsv41LinearWeight,
    pub weights_proj: Dsv41LinearWeight,
    pub wk: Option<Dsv41LinearWeight>,
    pub k_norm: Option<Vec<f32>>,
}

/// Latent MQA + SWA + optional Compressor/Indexer weights.
#[derive(Debug, Clone)]
pub struct Dsv41AttentionWeights {
    pub attn_sink: Vec<f32>,
    pub wq_a: Dsv41LinearWeight,
    pub q_norm: Vec<f32>,
    pub wq_b: Dsv41LinearWeight,
    pub wkv: Dsv41LinearWeight,
    pub kv_norm: Vec<f32>,
    pub wo_a: Dsv41LinearWeight,
    pub wo_b: Dsv41LinearWeight,
    pub compressor: Option<Dsv41CompressorWeights>,
    pub indexer: Option<Dsv41IndexerWeights>,
}

/// MoE weights (router + routed expert slabs + 1 shared expert).
#[derive(Debug, Clone)]
pub struct Dsv41MoeWeights {
    pub gate_weight: Dsv41LinearWeight,
    pub gate_bias: Vec<f32>,
    pub gate_bias_vl: Option<Vec<f32>>,
    pub experts_w1: Dsv41ExpertWeight,
    pub experts_w2: Dsv41ExpertWeight,
    pub experts_w3: Dsv41ExpertWeight,
    pub shared_w1: Dsv41LinearWeight,
    pub shared_w2: Dsv41LinearWeight,
    pub shared_w3: Dsv41LinearWeight,
}

/// mHC parameters for one sub-block (`attn` or `ffn`).
#[derive(Debug, Clone)]
pub struct Dsv41HcWeights {
    /// `[(2 + hc_mult) * hc_mult, hc_mult * dim]` FP32.
    pub fn_w: Vec<f32>,
    /// `[(2 + hc_mult) * hc_mult]` FP32.
    pub base: Vec<f32>,
    /// `[3]` FP32.
    pub scale: [f32; 3],
}

/// One backbone decoder layer.
#[derive(Clone)]
pub struct Dsv41LayerWeights {
    pub layer_id: usize,
    pub engram: Option<Dsv41EngramWeights>,
    pub attn_norm: Vec<f32>,
    pub attn: Dsv41AttentionWeights,
    pub ffn_norm: Vec<f32>,
    pub ffn: Dsv41MoeWeights,
    pub hc_attn: Dsv41HcWeights,
    pub hc_ffn: Dsv41HcWeights,
}

/// DSpark low-rank bigram Markov head weights (on last `mtp` layer).
#[derive(Debug, Clone)]
pub struct Dsv41MarkovHeadWeights {
    pub embed: Dsv41LinearWeight,
    pub head: Dsv41LinearWeight,
}

/// DSpark per-slot acceptance-confidence head (on last `mtp` layer).
#[derive(Debug, Clone)]
pub struct Dsv41ConfidenceHeadWeights {
    /// `[dim + markov_rank]` FP32 weights projecting to 1 scalar logit.
    pub proj: Vec<f32>,
}

/// One built-in DSpark (`mtp.{m}`) draft layer.
#[derive(Debug, Clone)]
pub struct Dsv41MtpLayerWeights {
    pub mtp_idx: usize,
    /// Present on `mtp.0`: `[dim, n_target_layers * dim]` + RMSNorm.
    pub main_proj: Option<Dsv41LinearWeight>,
    pub main_norm: Option<Vec<f32>>,
    pub attn_norm: Vec<f32>,
    pub attn: Dsv41AttentionWeights,
    pub ffn_norm: Vec<f32>,
    pub ffn: Dsv41MoeWeights,
    pub hc_attn: Dsv41HcWeights,
    pub hc_ffn: Dsv41HcWeights,
    /// Present on last MTP layer (`mtp.{n_mtp - 1}`).
    pub final_norm: Option<Vec<f32>>,
    pub markov_head: Option<Dsv41MarkovHeadWeights>,
    pub confidence_head: Option<Dsv41ConfidenceHeadWeights>,
}

/// Complete or pipeline-stage-sliced DeepSeek-V4.1-Flash model weights.
#[derive(Clone)]
pub struct Dsv41ModelWeights {
    pub config: Dsv41Config,
    pub stage_start: usize,
    pub stage_end: usize,
    pub embed: Option<Dsv41LinearWeight>,
    pub layers: Vec<Dsv41LayerWeights>,
    pub norm: Option<Vec<f32>>,
    pub head: Option<Dsv41LinearWeight>,
    pub mtp: Vec<Dsv41MtpLayerWeights>,
    /// `(token_map, compressed_vocab_size)` used to initialize `NgramHashState`.
    pub engram_token_map: Option<(Vec<i32>, usize)>,
}

// ---------------------------------------------------------------------------
// Header-Only Streaming Safetensors Index (Zero Mmap of 100 GB Engram Shards!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TensorLoc {
    pub shard_path: PathBuf,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub abs_offset: u64,
    pub byte_len: usize,
}

#[cfg(target_os = "linux")]
const POSIX_FADV_RANDOM: i32 = 1;
#[cfg(target_os = "linux")]
const POSIX_FADV_DONTNEED: i32 = 4;

#[cfg(target_os = "linux")]
fn fadvise_shard(file: &File, advice: i32) {
    use std::os::unix::io::AsRawFd as _;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    // SAFETY: `file.as_raw_fd()` is a live open file descriptor; `offset=0, len=0` applies to
    // the whole file and Linux ignores unsupported hints gracefully.
    let _ = unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, advice) };
}

/// Evicts a finished `[offset, offset + len)` byte range from OS page cache on Linux via
/// `POSIX_FADV_DONTNEED` so streaming multi-threaded `pread` uploads keep page cache near 0 GiB.
#[cfg(any(target_os = "linux", target_os = "windows"))]
#[cfg_attr(
    not(target_os = "linux"),
    expect(
        unused_variables,
        reason = "posix_fadvise is a Linux-only kernel hint; no-op on Windows"
    )
)]
pub(crate) fn fadvise_dontneed_range(file: &File, offset: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd as _;
        unsafe extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        if len > 0
            && let (Ok(off), Ok(l)) = (i64::try_from(offset), i64::try_from(len))
        {
            // SAFETY: `file.as_raw_fd()` is a live open file descriptor; Linux ignores
            // out-of-range/unaligned hints gracefully.
            let _ = unsafe { posix_fadvise(file.as_raw_fd(), off, l, POSIX_FADV_DONTNEED) };
        }
    }
}

/// Thread-safe positional `pread` reading exactly `buf.len()` bytes starting at `offset` without
/// mutating or contending on the file descriptor's seek cursor.
pub(crate) fn read_exact_at_file(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt as _;
        file.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt as _;
        let mut done = 0usize;
        while done < buf.len() {
            let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF during seek_read",
                ));
            }
            done += n;
        }
        Ok(())
    }
}

/// Hints random-access I/O (`POSIX_FADV_RANDOM`) on Linux so small row-wise mmap lookups (such as
/// `embed.weight`) do not trigger speculative page-cache readahead.
#[cfg_attr(
    not(target_os = "linux"),
    expect(
        unused_variables,
        reason = "posix_fadvise is a Linux-only kernel hint; no-op on macOS/Windows"
    )
)]
pub(crate) fn fadvise_shard_random(file: &File) {
    #[cfg(target_os = "linux")]
    fadvise_shard(file, POSIX_FADV_RANDOM);
}

pub(crate) struct StandaloneMmapBf162d {
    pub file: File,
    pub mmap: Mmap,
    pub data_offset: usize,
    pub rows: usize,
    pub cols: usize,
}

pub(crate) struct StandaloneMmapInt82d {
    pub file: File,
    pub mmap: Mmap,
    pub data_offset: usize,
    pub scales: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

pub struct SafetensorsShardIndex {
    pub tensors: BTreeMap<String, TensorLoc>,
    files: HashMap<PathBuf, Arc<File>>,
    remote: Option<super::remote_shards::RemoteHttpClient>,
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    retained_shards: BTreeSet<PathBuf>,
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
impl Drop for SafetensorsShardIndex {
    fn drop(&mut self) {
        self.evict_all_shard_files();
    }
}

impl SafetensorsShardIndex {
    pub fn open(dir: &Path) -> Result<Self> {
        if let Some(client) = super::remote_shards::RemoteHttpClient::from_path(dir) {
            return Self::open_remote(client);
        }
        let mut shard_paths: BTreeSet<PathBuf> = BTreeSet::new();
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            let text = fs::read_to_string(&index_path)
                .with_context(|| format!("reading {}", index_path.display()))?;
            let root: Value = serde_json::from_str(&text)
                .with_context(|| format!("parsing {}", index_path.display()))?;
            if let Some(wm) = root.get("weight_map").and_then(Value::as_object) {
                for (tensor_name, val) in wm {
                    // Text-only streaming loader skips unused `vision.*` shards completely
                    // (0 B opened, 0 B mmapped, ~0.97 GiB saved on Spark A!).
                    if tensor_name.starts_with("vision.") {
                        continue;
                    }
                    if let Some(fname) = val.as_str() {
                        let p = Path::new(fname);
                        let full = if p.is_absolute() {
                            p.to_path_buf()
                        } else {
                            dir.join(fname)
                        };
                        if full.exists() {
                            shard_paths.insert(full);
                        }
                    }
                }
            }
        }
        if shard_paths.is_empty() {
            for entry in fs::read_dir(dir).with_context(|| format!("listing {}", dir.display()))? {
                let path = entry?.path();
                if path.extension().is_some_and(|e| e == "safetensors") {
                    shard_paths.insert(path);
                }
            }
        }
        ensure!(
            !shard_paths.is_empty(),
            "no .safetensors files found in {}",
            dir.display()
        );

        let mut tensors = BTreeMap::new();
        for path in shard_paths {
            let (header, data_base) = read_safetensors_header_json(&path)?;
            for (name, val) in header {
                if name == "__metadata__" || name.starts_with("vision.") {
                    continue;
                }
                let Some(obj) = val.as_object() else {
                    continue;
                };
                let dtype = obj
                    .get("dtype")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("missing dtype for `{name}`"))?
                    .to_owned();
                let shape: Vec<usize> = obj
                    .get("shape")
                    .and_then(Value::as_array)
                    .ok_or_else(|| anyhow::anyhow!("missing shape for `{name}`"))?
                    .iter()
                    .map(|v| {
                        v.as_u64()
                            .and_then(|u| usize::try_from(u).ok())
                            .ok_or_else(|| anyhow::anyhow!("invalid dim for `{name}`"))
                    })
                    .collect::<Result<_>>()?;
                let offs = obj
                    .get("data_offsets")
                    .and_then(Value::as_array)
                    .filter(|a| a.len() == 2)
                    .ok_or_else(|| anyhow::anyhow!("missing data_offsets for `{name}`"))?;
                let start = offs[0].as_u64().ok_or_else(|| anyhow::anyhow!("start"))?;
                let end = offs[1].as_u64().ok_or_else(|| anyhow::anyhow!("end"))?;
                tensors.insert(
                    name,
                    TensorLoc {
                        shard_path: path.clone(),
                        dtype,
                        shape,
                        abs_offset: data_base + start,
                        byte_len: usize::try_from(end - start)?,
                    },
                );
            }
        }

        Ok(Self {
            tensors,
            files: HashMap::new(),
            remote: None,
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            retained_shards: BTreeSet::new(),
        })
    }

    fn open_remote(client: super::remote_shards::RemoteHttpClient) -> Result<Self> {
        let idx_bytes = client
            .get_optional("model.safetensors.index.json")?
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "remote model server missing model.safetensors.index.json at {}",
                    client.url_for("model.safetensors.index.json")
                )
            })?;
        let root: Value = serde_json::from_slice(&idx_bytes)
            .context("parsing remote model.safetensors.index.json")?;
        let mut shard_names: BTreeSet<String> = BTreeSet::new();
        if let Some(wm) = root.get("weight_map").and_then(Value::as_object) {
            for (tensor_name, val) in wm {
                if tensor_name.starts_with("vision.") {
                    continue;
                }
                if let Some(fname) = val.as_str() {
                    shard_names.insert(fname.to_owned());
                }
            }
        }
        ensure!(
            !shard_names.is_empty(),
            "remote model.safetensors.index.json had no non-vision shards"
        );
        let mut tensors = BTreeMap::new();
        for fname in shard_names {
            let Some((header, data_base)) = client.read_safetensors_header(&fname)? else {
                continue;
            };
            let path = PathBuf::from(&fname);
            for (name, val) in header {
                if name == "__metadata__" || name.starts_with("vision.") {
                    continue;
                }
                let Some(obj) = val.as_object() else {
                    continue;
                };
                let dtype = obj
                    .get("dtype")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("missing dtype for `{name}`"))?
                    .to_owned();
                let shape: Vec<usize> = obj
                    .get("shape")
                    .and_then(Value::as_array)
                    .ok_or_else(|| anyhow::anyhow!("missing shape for `{name}`"))?
                    .iter()
                    .map(|v| {
                        v.as_u64()
                            .and_then(|u| usize::try_from(u).ok())
                            .ok_or_else(|| anyhow::anyhow!("invalid dim for `{name}`"))
                    })
                    .collect::<Result<_>>()?;
                let offs = obj
                    .get("data_offsets")
                    .and_then(Value::as_array)
                    .filter(|a| a.len() == 2)
                    .ok_or_else(|| anyhow::anyhow!("missing data_offsets for `{name}`"))?;
                let start = offs[0].as_u64().ok_or_else(|| anyhow::anyhow!("start"))?;
                let end = offs[1].as_u64().ok_or_else(|| anyhow::anyhow!("end"))?;
                tensors.insert(
                    name,
                    TensorLoc {
                        shard_path: path.clone(),
                        dtype,
                        shape,
                        abs_offset: data_base + start,
                        byte_len: usize::try_from(end - start)?,
                    },
                );
            }
        }
        Ok(Self {
            tensors,
            files: HashMap::new(),
            remote: Some(client),
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            retained_shards: BTreeSet::new(),
        })
    }

    /// Returns metadata for `name` without reading any weight bytes.
    pub fn tensor_loc(&self, name: &str) -> Result<TensorLoc> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("missing tensor `{name}`"))
    }

    /// Returns a shared open [`File`] handle for `path`, opening it lazily on first access so
    /// multiple worker threads can execute concurrent `pread` calls without seeking or locking.
    pub(crate) fn shard_file(&mut self, path: &Path) -> Result<Arc<File>> {
        if let Some(f) = self.files.get(path) {
            return Ok(Arc::clone(f));
        }
        let f = Arc::new(File::open(path).with_context(|| format!("opening {}", path.display()))?);
        self.files.insert(path.to_path_buf(), Arc::clone(&f));
        Ok(f)
    }

    /// Marks shard files backing long-lived host `mmap` stores (such as Hybrid `T16` routed
    /// experts) so page-cache eviction (`POSIX_FADV_DONTNEED`) skips them on streaming load and
    /// drop, keeping routed expert slabs warm in DDR5 page cache.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub(crate) fn mark_shards_retained(&mut self, paths: &BTreeSet<PathBuf>) {
        self.retained_shards.extend(paths.iter().cloned());
    }

    /// Drops and evicts every open shard file whose path is NOT in `keep_paths` from OS page cache
    /// (`POSIX_FADV_DONTNEED`) so streaming uploads keep unified RAM page cache near 0 GiB.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub fn evict_shard_files_not_in(&mut self, keep_paths: &BTreeSet<PathBuf>) {
        let to_evict: Vec<PathBuf> = self
            .files
            .keys()
            .filter(|p| !keep_paths.contains(*p))
            .cloned()
            .collect();
        for path in to_evict {
            if let Some(file) = self.files.remove(&path) {
                #[cfg(target_os = "linux")]
                if !self.retained_shards.contains(&path) {
                    fadvise_shard(&file, POSIX_FADV_DONTNEED);
                }
                drop(file);
            }
        }
    }

    /// Evicts all currently open shard files from OS page cache (`POSIX_FADV_DONTNEED`).
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub(crate) fn evict_all_shard_files(&mut self) {
        self.evict_shard_files_not_in(&BTreeSet::new());
    }

    /// Opens a standalone read-only `Mmap` directly backing a 2D BF16 tensor (such as
    /// `embed.weight`) with `POSIX_FADV_RANDOM` + `MADV_RANDOM` so tiny 1–6 row lookups
    /// never bloat GPU VRAM or OS page cache.
    ///
    /// Returns `Ok(None)` if the tensor exists but is not `BF16` (caller falls back to
    /// `load_linear` -> `HostVec`).
    pub(crate) fn open_standalone_mmap_bf16_2d(
        &self,
        name: &str,
    ) -> Result<Option<StandaloneMmapBf162d>> {
        if self.remote.is_some() {
            return Ok(None);
        }
        let loc = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing tensor `{name}`"))?;
        ensure!(
            loc.shape.len() == 2,
            "expected 2D tensor `{name}`, got {:?}",
            loc.shape
        );
        if loc.dtype != "BF16" {
            return Ok(None);
        }
        let rows = loc.shape[0];
        let cols = loc.shape[1];
        let expected_bytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("BF16 table size overflow for `{name}`"))?;
        ensure!(
            loc.byte_len == expected_bytes,
            "tensor `{name}` byte_len ({}) != shape {:?} * 2 ({expected_bytes})",
            loc.byte_len,
            loc.shape
        );
        let file = File::open(&loc.shard_path)
            .with_context(|| format!("opening {}", loc.shard_path.display()))?;
        fadvise_shard_random(&file);
        // SAFETY: checkpoint `.safetensors` files are immutable while loaded.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("mmap {}", loc.shard_path.display()))?;
        #[cfg(unix)]
        let _ = mmap.advise(memmap2::Advice::Random);
        let data_offset = usize::try_from(loc.abs_offset)?;
        ensure!(
            data_offset + expected_bytes <= mmap.len(),
            "tensor `{name}` mmap range {}..{} exceeds file len {}",
            data_offset,
            data_offset + expected_bytes,
            mmap.len()
        );
        Ok(Some(StandaloneMmapBf162d {
            file,
            mmap,
            data_offset,
            rows,
            cols,
        }))
    }

    /// Opens a zero-copy read-only `Mmap` over a 2D `I8` rowwise-scaled embedding table
    /// (`{prefix}.weight` `I8` + `{prefix}.scale` `F32`/`F16`/`BF16`).
    pub(crate) fn open_standalone_mmap_i8_2d(
        &mut self,
        w_name: &str,
        s_name: &str,
    ) -> Result<Option<StandaloneMmapInt82d>> {
        if self.remote.is_some() {
            return Ok(None);
        }
        let Some(loc) = self.tensors.get(w_name).cloned() else {
            return Err(anyhow::anyhow!("missing tensor `{w_name}`"));
        };
        ensure!(
            loc.shape.len() == 2,
            "expected 2D tensor `{w_name}`, got {:?}",
            loc.shape
        );
        if loc.dtype != "I8" || !self.contains(s_name) {
            return Ok(None);
        }
        let rows = loc.shape[0];
        let cols = loc.shape[1];
        let expected_bytes = rows
            .checked_mul(cols)
            .ok_or_else(|| anyhow::anyhow!("I8 table size overflow for `{w_name}`"))?;
        ensure!(
            loc.byte_len == expected_bytes,
            "tensor `{w_name}` byte_len ({}) != shape {:?} ({expected_bytes})",
            loc.byte_len,
            loc.shape
        );
        let scales = self.load_f32_vec(s_name)?;
        ensure!(
            scales.len() == rows,
            "tensor `{s_name}` len ({}) != rows ({rows})",
            scales.len()
        );
        let file = File::open(&loc.shard_path)
            .with_context(|| format!("opening {}", loc.shard_path.display()))?;
        fadvise_shard_random(&file);
        // SAFETY: checkpoint `.safetensors` files are immutable while loaded.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("mmap {}", loc.shard_path.display()))?;
        #[cfg(unix)]
        let _ = mmap.advise(memmap2::Advice::Random);
        let data_offset = usize::try_from(loc.abs_offset)?;
        ensure!(
            data_offset + expected_bytes <= mmap.len(),
            "tensor `{w_name}` mmap range {}..{} exceeds file len {}",
            data_offset,
            data_offset + expected_bytes,
            mmap.len()
        );
        Ok(Some(StandaloneMmapInt82d {
            file,
            mmap,
            data_offset,
            scales,
            rows,
            cols,
        }))
    }

    /// Returns the set of shard paths containing any tensor whose name starts with `layers.{l}.`
    /// for `l in rem_layers` OR any of `extra_prefixes` (e.g. `norm.`, `head.`).
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[must_use]
    pub fn shard_paths_needed_after(
        &self,
        next_layer: usize,
        stage_end: usize,
        keep_tail: bool,
    ) -> BTreeSet<PathBuf> {
        let mut keep = BTreeSet::new();
        for (name, loc) in &self.tensors {
            if let Some(rest) = name.strip_prefix("layers.") {
                if let Some((num_str, _)) = rest.split_once('.')
                    && let Ok(lid) = num_str.parse::<usize>()
                    && lid >= next_layer
                    && lid < stage_end
                {
                    keep.insert(loc.shard_path.clone());
                }
            } else if keep_tail && (name.starts_with("norm.") || name.starts_with("head.")) {
                keep.insert(loc.shard_path.clone());
            }
        }
        keep
    }

    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn read_bytes(&mut self, name: &str) -> Result<(TensorLoc, Vec<u8>)> {
        let loc = self
            .tensors
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("missing tensor `{name}`"))?;
        let mut buf = vec![0u8; loc.byte_len];
        self.read_into(&loc, &mut buf)?;
        Ok((loc, buf))
    }

    pub fn read_into(&mut self, loc: &TensorLoc, dst: &mut [u8]) -> Result<()> {
        ensure!(dst.len() == loc.byte_len);
        if let Some(ref client) = self.remote {
            let rel = loc
                .shard_path
                .to_str()
                .ok_or_else(|| anyhow::anyhow!("non-UTF8 remote shard name"))?;
            return client.get_range_into(rel, loc.abs_offset, dst);
        }
        let file = self.shard_file(&loc.shard_path)?;
        read_exact_at_file(&file, loc.abs_offset, dst)?;
        Ok(())
    }

    pub fn load_f32_vec(&mut self, name: &str) -> Result<Vec<f32>> {
        let (loc, bytes) = self.read_bytes(name)?;
        match loc.dtype.as_str() {
            "F32" => Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()),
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
                .map(|c| f16::from_bits(u16::from_le_bytes(*c)).to_f32())
                .collect()),
            other => bail!("unsupported float dtype `{other}` for `{name}`"),
        }
    }

    pub fn load_linear(&mut self, prefix: &str) -> Result<Dsv41LinearWeight> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scale");
        let nv_scale_name = format!("{prefix}.weight_scale");
        let nv_gs2_name = format!("{prefix}.weight_scale_2");
        let (w_loc, w_bytes) = self.read_bytes(&w_name)?;
        ensure!(
            w_loc.shape.len() == 2,
            "expected 2D linear `{w_name}`, got {:?}",
            w_loc.shape
        );
        let out_dim = w_loc.shape[0];
        let in_dim = w_loc.shape[1];
        match w_loc.dtype.as_str() {
            "U8" if self.contains(&nv_scale_name) && self.contains(&nv_gs2_name) => {
                let (_, s_bytes) = self.read_bytes(&nv_scale_name)?;
                let (_, gs2_bytes) = self.read_bytes(&nv_gs2_name)?;
                ensure!(
                    gs2_bytes.len() == 4,
                    "expected 4-byte f32 `{nv_gs2_name}`, got {} bytes",
                    gs2_bytes.len()
                );
                let gs2 = f32::from_le_bytes(gs2_bytes[..4].try_into().expect("4 bytes"));
                Ok(Dsv41LinearWeight::Nvfp4 {
                    weight: w_bytes,
                    scale: s_bytes,
                    gs2,
                    out_dim,
                    in_dim: in_dim * 2,
                })
            }
            "F8_E4M3" | "U8" if self.contains(&s_name) => {
                let (_, s_bytes) = self.read_bytes(&s_name)?;
                Ok(Dsv41LinearWeight::Fp8B32Ue8m0 {
                    weight: w_bytes,
                    scale: s_bytes,
                    out_dim,
                    in_dim,
                })
            }
            "I8" if self.contains(&s_name) => {
                let scales = self.load_f32_vec(&s_name)?;
                ensure!(
                    scales.len() == out_dim,
                    "expected {out_dim} row scales in `{s_name}`, got {}",
                    scales.len()
                );
                let mut data = Vec::with_capacity(out_dim * in_dim);
                for (row, &sc) in scales.iter().enumerate() {
                    let base = row * in_dim;
                    for &b in &w_bytes[base..base + in_dim] {
                        let q = b.cast_signed();
                        data.push(bf16::from_f32(f32::from(q) * sc).to_bits());
                    }
                }
                Ok(Dsv41LinearWeight::Bf16 {
                    data,
                    out_dim,
                    in_dim,
                })
            }
            "BF16" => {
                let data: Vec<u16> = w_bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect();
                Ok(Dsv41LinearWeight::Bf16 {
                    data,
                    out_dim,
                    in_dim,
                })
            }
            "F32" => {
                let data: Vec<f32> = w_bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                Ok(Dsv41LinearWeight::Fp32 {
                    data,
                    out_dim,
                    in_dim,
                })
            }
            other => bail!("unsupported linear dtype `{other}` for `{w_name}`"),
        }
    }

    pub fn load_hc(&mut self, prefix: &str) -> Result<Dsv41HcWeights> {
        let fn_w = self.load_f32_vec(&format!("{prefix}_fn"))?;
        let base = self.load_f32_vec(&format!("{prefix}_base"))?;
        let sc = self.load_f32_vec(&format!("{prefix}_scale"))?;
        ensure!(sc.len() == 3, "`{prefix}_scale` len {} != 3", sc.len());
        Ok(Dsv41HcWeights {
            fn_w,
            base,
            scale: [sc[0], sc[1], sc[2]],
        })
    }

    /// Loads per-expert MXFP4 (`{prefix}.experts.{e}.{proj}.{weight,scale}`) into one slab.
    pub(crate) fn load_mxfp4_experts(
        &mut self,
        prefix: &str,
        proj: &str,
        num_experts: usize,
    ) -> Result<Dsv41ExpertWeight> {
        let first_w = format!("{prefix}.experts.0.{proj}.weight");
        let w0 = self
            .tensors
            .get(&first_w)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("missing `{first_w}`"))?;
        ensure!(w0.shape.len() == 2);
        let out_dim = w0.shape[0];
        let packed_k = w0.shape[1];
        let in_dim = packed_k * 2;
        let s_cols = in_dim / 32;
        let q_stride = out_dim * packed_k;
        let s_stride = out_dim * s_cols;
        let mut weight = vec![0u8; num_experts * q_stride];
        let mut scale = vec![0u8; num_experts * s_stride];
        for e in 0..num_experts {
            let w_loc = self
                .tensors
                .get(&format!("{prefix}.experts.{e}.{proj}.weight"))
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("missing expert {e} {proj}.weight"))?;
            let s_loc = self
                .tensors
                .get(&format!("{prefix}.experts.{e}.{proj}.scale"))
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("missing expert {e} {proj}.scale"))?;
            self.read_into(&w_loc, &mut weight[e * q_stride..(e + 1) * q_stride])?;
            self.read_into(&s_loc, &mut scale[e * s_stride..(e + 1) * s_stride])?;
        }
        Ok(Dsv41ExpertWeight::Mxfp4 {
            weight,
            scale,
            num_experts,
            out_dim,
            in_dim,
        })
    }

    /// Loads per-expert raw ModelOpt NVFP4 (`{prefix}.experts.{e}.{proj}.{weight,weight_scale,weight_scale_2}`).
    #[expect(
        clippy::too_many_lines,
        reason = "pre-opens shard files and executes multi-threaded pread across experts to saturate NVMe queue depth"
    )]
    pub(crate) fn load_raw_nvfp4_experts(
        &mut self,
        prefix: &str,
        proj: &str,
        num_experts: usize,
    ) -> Result<Dsv41ExpertWeight> {
        struct Nvfp4ExpertReadTask {
            wf: Arc<File>,
            woff: u64,
            sf: Arc<File>,
            soff: u64,
            gf: Arc<File>,
            goff: u64,
        }

        let first_w = format!("{prefix}.experts.0.{proj}.weight");
        let w0 = self
            .tensors
            .get(&first_w)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("missing `{first_w}`"))?;
        ensure!(w0.shape.len() == 2);
        let out_dim = w0.shape[0];
        let packed_k = w0.shape[1];
        let in_dim = packed_k * 2;
        let s_cols = in_dim / 16;
        let q_stride = out_dim * packed_k;
        let s_stride = out_dim * s_cols;
        let mut weight = vec![0u8; num_experts * q_stride];
        let mut weight_scale = vec![0u8; num_experts * s_stride];
        let mut weight_scale_2 = vec![1.0f32; num_experts];

        // Resolve all expert locations + pre-open shard `Arc<File>` handles once, then read in
        // parallel via thread-safe `pread` (`read_exact_at_file`) to saturate NVMe queue depth.
        let mut tasks: Vec<Nvfp4ExpertReadTask> = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let w_loc = self
                .tensors
                .get(&format!("{prefix}.experts.{e}.{proj}.weight"))
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("missing expert {e} {proj}.weight"))?;
            let s_loc = self
                .tensors
                .get(&format!("{prefix}.experts.{e}.{proj}.weight_scale"))
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("missing expert {e} {proj}.weight_scale"))?;
            let g2_loc = self
                .tensors
                .get(&format!("{prefix}.experts.{e}.{proj}.weight_scale_2"))
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("missing expert {e} {proj}.weight_scale_2"))?;
            ensure!(
                w_loc.byte_len == q_stride,
                "expert {e} {proj}.weight len mismatch"
            );
            ensure!(
                s_loc.byte_len == s_stride,
                "expert {e} {proj}.weight_scale len mismatch"
            );
            ensure!(
                g2_loc.byte_len == 4,
                "expert {e} {proj}.weight_scale_2 len mismatch"
            );
            let wf = self.shard_file(&w_loc.shard_path)?;
            let sf = self.shard_file(&s_loc.shard_path)?;
            let gf = self.shard_file(&g2_loc.shard_path)?;
            tasks.push(Nvfp4ExpertReadTask {
                wf,
                woff: w_loc.abs_offset,
                sf,
                soff: s_loc.abs_offset,
                gf,
                goff: g2_loc.abs_offset,
            });
        }

        let n_threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(8)
            .min(num_experts.max(1));
        if n_threads <= 1 || num_experts < 8 {
            for (e, task) in tasks.iter().enumerate() {
                read_exact_at_file(
                    &task.wf,
                    task.woff,
                    &mut weight[e * q_stride..(e + 1) * q_stride],
                )?;
                read_exact_at_file(
                    &task.sf,
                    task.soff,
                    &mut weight_scale[e * s_stride..(e + 1) * s_stride],
                )?;
                let mut g2 = [0u8; 4];
                read_exact_at_file(&task.gf, task.goff, &mut g2)?;
                weight_scale_2[e] = f32::from_le_bytes(g2);
            }
        } else {
            let chunk_e = num_experts.div_ceil(n_threads);
            let mut results: Vec<Result<()>> = Vec::with_capacity(n_threads);
            std::thread::scope(|scope| {
                let mut w_rem = weight.as_mut_slice();
                let mut s_rem = weight_scale.as_mut_slice();
                let mut g_rem = weight_scale_2.as_mut_slice();
                let mut handles = Vec::with_capacity(n_threads);
                let mut e0 = 0usize;
                while e0 < num_experts {
                    let take = chunk_e.min(num_experts - e0);
                    let (w_ch, w_next) = w_rem.split_at_mut(take * q_stride);
                    let (s_ch, s_next) = s_rem.split_at_mut(take * s_stride);
                    let (g_ch, g_next) = g_rem.split_at_mut(take);
                    w_rem = w_next;
                    s_rem = s_next;
                    g_rem = g_next;
                    let t_slice = &tasks[e0..e0 + take];
                    e0 += take;
                    handles.push(scope.spawn(move || -> Result<()> {
                        for (le, task) in t_slice.iter().enumerate() {
                            read_exact_at_file(
                                &task.wf,
                                task.woff,
                                &mut w_ch[le * q_stride..(le + 1) * q_stride],
                            )?;
                            read_exact_at_file(
                                &task.sf,
                                task.soff,
                                &mut s_ch[le * s_stride..(le + 1) * s_stride],
                            )?;
                            let mut g2 = [0u8; 4];
                            read_exact_at_file(&task.gf, task.goff, &mut g2)?;
                            g_ch[le] = f32::from_le_bytes(g2);
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(r) => results.push(r),
                        Err(_) => {
                            results.push(Err(anyhow::anyhow!("expert pread worker panicked")));
                        }
                    }
                }
            });
            for r in results {
                r?;
            }
        }
        Ok(Dsv41ExpertWeight::Nvfp4 {
            weight,
            weight_scale,
            weight_scale_2,
            num_experts,
            out_dim,
            in_dim,
        })
    }

    /// Loads a packed contiguous expert slab (`layers.{L}.ffn.experts.{proj}.*`) from `dsv41_quant.json`.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "reads contiguous packed expert slab across all supported MoE weight formats"
    )]
    pub fn load_packed_slab_experts(
        &mut self,
        prefix: &str,
        proj: &str,
        fmt: MoeMatrixFormat,
        group_shift: u32,
        out_dim: usize,
        in_dim: usize,
        num_experts: usize,
    ) -> Result<Dsv41ExpertWeight> {
        let base = format!("{prefix}.experts.{proj}");
        match fmt {
            MoeMatrixFormat::AbsVq4d256 => {
                let (_, codes) = self.read_bytes(&format!("{base}.weight"))?;
                let (s_loc, s_bytes) = self.read_bytes(&format!("{base}.scale"))?;
                let scales: Vec<u16> = if s_loc.dtype == "U8" {
                    s_bytes
                        .iter()
                        .map(|&b| siphon_kernels::t16_ue4m4_to_f16_bits(b))
                        .collect()
                } else {
                    s_bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| u16::from_le_bytes(*c))
                        .collect()
                };
                Ok(Dsv41ExpertWeight::AbsVq4d256 {
                    codes,
                    scales,
                    num_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                })
            }
            MoeMatrixFormat::AbsVq4096 => {
                let (_, codes) = self.read_bytes(&format!("{base}.weight"))?;
                let (s_loc, s_bytes) = self.read_bytes(&format!("{base}.scale"))?;
                let scales: Vec<u16> = if s_loc.dtype == "U8" {
                    s_bytes
                        .iter()
                        .map(|&b| siphon_kernels::t16_ue4m4_to_f16_bits(b))
                        .collect()
                } else {
                    s_bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| u16::from_le_bytes(*c))
                        .collect()
                };
                Ok(Dsv41ExpertWeight::AbsVq4096 {
                    codes,
                    scales,
                    num_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                })
            }
            MoeMatrixFormat::AbsVq8d256 => {
                let (_, codes) = self.read_bytes(&format!("{base}.weight"))?;
                let (s_loc, s_bytes) = self.read_bytes(&format!("{base}.scale"))?;
                let scales: Vec<u16> = if s_loc.dtype == "U8" {
                    s_bytes
                        .iter()
                        .map(|&b| siphon_kernels::t16_ue4m4_to_f16_bits(b))
                        .collect()
                } else {
                    s_bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| u16::from_le_bytes(*c))
                        .collect()
                };
                Ok(Dsv41ExpertWeight::AbsVq8d256 {
                    codes,
                    scales,
                    num_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                })
            }
            MoeMatrixFormat::AbsVq8d16 => {
                let (_, codes) = self.read_bytes(&format!("{base}.weight"))?;
                let (s_loc, s_bytes) = self.read_bytes(&format!("{base}.scale"))?;
                let scales: Vec<u16> = if s_loc.dtype == "U8" {
                    s_bytes
                        .iter()
                        .map(|&b| siphon_kernels::t16_ue4m4_to_f16_bits(b))
                        .collect()
                } else {
                    s_bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| u16::from_le_bytes(*c))
                        .collect()
                };
                Ok(Dsv41ExpertWeight::AbsVq8d16 {
                    codes,
                    scales,
                    num_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                })
            }
            MoeMatrixFormat::QtipV2K3
            | MoeMatrixFormat::QtipV2K4
            | MoeMatrixFormat::QtipV2K5
            | MoeMatrixFormat::QtipV2K6
            | MoeMatrixFormat::QtipV2K7
            | MoeMatrixFormat::T16K2
            | MoeMatrixFormat::T16K3
            | MoeMatrixFormat::T16K4
            | MoeMatrixFormat::T16K5
            | MoeMatrixFormat::T16K6
            | MoeMatrixFormat::T16K7
            | MoeMatrixFormat::T16K8 => {
                let (_, codes) = self.read_bytes(&format!("{base}.weight"))?;
                let (s_loc, s_bytes) = self.read_bytes(&format!("{base}.scale"))?;
                let scales: Vec<u16> = if s_loc.dtype == "U8" {
                    s_bytes
                        .iter()
                        .map(|&b| siphon_kernels::t16_ue4m4_to_f16_bits(b))
                        .collect()
                } else {
                    s_bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| u16::from_le_bytes(*c))
                        .collect()
                };
                match fmt {
                    MoeMatrixFormat::QtipV2K3 => Ok(Dsv41ExpertWeight::QtipV2K3 {
                        codes,
                        scales,
                        num_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                    }),
                    MoeMatrixFormat::QtipV2K4 => Ok(Dsv41ExpertWeight::QtipV2K4 {
                        codes,
                        scales,
                        num_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                    }),
                    MoeMatrixFormat::QtipV2K5 => Ok(Dsv41ExpertWeight::QtipV2K5 {
                        codes,
                        scales,
                        num_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                    }),
                    MoeMatrixFormat::QtipV2K6 => Ok(Dsv41ExpertWeight::QtipV2K6 {
                        codes,
                        scales,
                        num_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                    }),
                    MoeMatrixFormat::QtipV2K7 => Ok(Dsv41ExpertWeight::QtipV2K7 {
                        codes,
                        scales,
                        num_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                    }),
                    MoeMatrixFormat::T16K2 => Ok(Dsv41ExpertWeight::T16K2 {
                        codes,
                        scales,
                        num_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                    }),
                    MoeMatrixFormat::T16K3 => Ok(Dsv41ExpertWeight::T16K3 {
                        codes,
                        scales,
                        num_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                    }),
                    MoeMatrixFormat::T16K4 => Ok(Dsv41ExpertWeight::T16K4 {
                        codes,
                        scales,
                        num_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                    }),
                    MoeMatrixFormat::T16K5 => Ok(Dsv41ExpertWeight::T16K5 {
                        codes,
                        scales,
                        num_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                    }),
                    MoeMatrixFormat::T16K6 => Ok(Dsv41ExpertWeight::T16K6 {
                        codes,
                        scales,
                        num_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                    }),
                    MoeMatrixFormat::T16K7 => Ok(Dsv41ExpertWeight::T16K7 {
                        codes,
                        scales,
                        num_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                    }),
                    MoeMatrixFormat::T16K8 => Ok(Dsv41ExpertWeight::T16K8 {
                        codes,
                        scales,
                        num_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                    }),
                    _ => unreachable!(),
                }
            }
            MoeMatrixFormat::Nvfp4 => {
                let (_, weight) = self.read_bytes(&format!("{base}.weight"))?;
                let (_, weight_scale) = self.read_bytes(&format!("{base}.weight_scale"))?;
                let weight_scale_2 = self.load_f32_vec(&format!("{base}.weight_scale_2"))?;
                Ok(Dsv41ExpertWeight::Nvfp4 {
                    weight,
                    weight_scale,
                    weight_scale_2,
                    num_experts,
                    out_dim,
                    in_dim,
                })
            }
            other @ MoeMatrixFormat::Mxfp4 => {
                bail!("unsupported packed DeepSeek-V4.1 expert format {other:?}")
            }
        }
    }

    pub fn load_moe(
        &mut self,
        prefix: &str,
        num_experts: usize,
        hidden_size: usize,
        moe_inter: usize,
        packed_spec: Option<&Dsv41LayerQuantSpec>,
        use_mxfp4_raw: bool,
    ) -> Result<Dsv41MoeWeights> {
        let gate_weight = self.load_linear(&format!("{prefix}.gate"))?;
        let gate_bias = self.load_f32_vec(&format!("{prefix}.gate.bias"))?;
        let gate_bias_vl = if self.contains(&format!("{prefix}.gate.bias_vl")) {
            Some(self.load_f32_vec(&format!("{prefix}.gate.bias_vl"))?)
        } else {
            None
        };
        let (experts_w1, experts_w2, experts_w3) = if let Some(spec) = packed_spec {
            (
                self.load_packed_slab_experts(
                    prefix,
                    "w1",
                    spec.w1,
                    spec.effective_group_shift(spec.w1),
                    moe_inter,
                    hidden_size,
                    num_experts,
                )?,
                self.load_packed_slab_experts(
                    prefix,
                    "w2",
                    spec.w2,
                    spec.effective_group_shift(spec.w2),
                    hidden_size,
                    moe_inter,
                    num_experts,
                )?,
                self.load_packed_slab_experts(
                    prefix,
                    "w3",
                    spec.w3,
                    spec.effective_group_shift(spec.w3),
                    moe_inter,
                    hidden_size,
                    num_experts,
                )?,
            )
        } else if use_mxfp4_raw {
            (
                self.load_mxfp4_experts(prefix, "w1", num_experts)?,
                self.load_mxfp4_experts(prefix, "w2", num_experts)?,
                self.load_mxfp4_experts(prefix, "w3", num_experts)?,
            )
        } else if self.contains(&format!("{prefix}.experts.0.w1.weight_scale")) {
            (
                self.load_raw_nvfp4_experts(prefix, "w1", num_experts)?,
                self.load_raw_nvfp4_experts(prefix, "w2", num_experts)?,
                self.load_raw_nvfp4_experts(prefix, "w3", num_experts)?,
            )
        } else {
            (
                self.load_mxfp4_experts(prefix, "w1", num_experts)?,
                self.load_mxfp4_experts(prefix, "w2", num_experts)?,
                self.load_mxfp4_experts(prefix, "w3", num_experts)?,
            )
        };
        let shared_w1 = self.load_linear(&format!("{prefix}.shared_experts.w1"))?;
        let shared_w2 = self.load_linear(&format!("{prefix}.shared_experts.w2"))?;
        let shared_w3 = self.load_linear(&format!("{prefix}.shared_experts.w3"))?;
        Ok(Dsv41MoeWeights {
            gate_weight,
            gate_bias,
            gate_bias_vl,
            experts_w1,
            experts_w2,
            experts_w3,
            shared_w1,
            shared_w2,
            shared_w3,
        })
    }

    pub(crate) fn load_attention_core(&mut self, prefix: &str) -> Result<Dsv41AttentionWeights> {
        Ok(Dsv41AttentionWeights {
            attn_sink: self.load_f32_vec(&format!("{prefix}.attn_sink"))?,
            wq_a: self.load_linear(&format!("{prefix}.wq_a"))?,
            q_norm: self.load_f32_vec(&format!("{prefix}.q_norm.weight"))?,
            wq_b: self.load_linear(&format!("{prefix}.wq_b"))?,
            wkv: self.load_linear(&format!("{prefix}.wkv"))?,
            kv_norm: self.load_f32_vec(&format!("{prefix}.kv_norm.weight"))?,
            wo_a: self.load_linear(&format!("{prefix}.wo_a"))?,
            wo_b: self.load_linear(&format!("{prefix}.wo_b"))?,
            compressor: None,
            indexer: None,
        })
    }

    /// Detects which routed MoE expert weight formats exist across `stage_start..stage_end`
    /// and any bundled `mtp.*` layers from safetensors headers + manifest alone (0 bytes read).
    ///
    /// Returns `(has_bf16, has_absvq, has_mxfp4, has_nvfp4_pe)`.
    #[must_use]
    pub fn detect_dsv41_moe_families(
        &self,
        stage_start: usize,
        stage_end: usize,
        config: &Dsv41Config,
        manifest: Option<&Dsv41QuantManifest>,
    ) -> (bool, bool, bool, bool) {
        let mut has_bf16 = false;
        let mut has_absvq = false;
        let mut has_mxfp4 = false;
        let mut has_nvfp4_pe = false;

        let inspect_fmt =
            |fmt: MoeMatrixFormat, av: &mut bool, mx: &mut bool, nv: &mut bool| match fmt {
                MoeMatrixFormat::AbsVq4d256
                | MoeMatrixFormat::AbsVq4096
                | MoeMatrixFormat::AbsVq8d256
                | MoeMatrixFormat::AbsVq8d16
                | MoeMatrixFormat::QtipV2K3
                | MoeMatrixFormat::QtipV2K4
                | MoeMatrixFormat::QtipV2K5
                | MoeMatrixFormat::QtipV2K6
                | MoeMatrixFormat::QtipV2K7
                | MoeMatrixFormat::T16K2
                | MoeMatrixFormat::T16K3
                | MoeMatrixFormat::T16K4
                | MoeMatrixFormat::T16K5
                | MoeMatrixFormat::T16K6
                | MoeMatrixFormat::T16K7
                | MoeMatrixFormat::T16K8 => *av = true,
                MoeMatrixFormat::Mxfp4 => *mx = true,
                MoeMatrixFormat::Nvfp4 => *nv = true,
            };

        for l in stage_start..stage_end {
            if let Some(spec) = manifest.and_then(|m| m.layers.get(&l)) {
                inspect_fmt(spec.w1, &mut has_absvq, &mut has_mxfp4, &mut has_nvfp4_pe);
                inspect_fmt(spec.w2, &mut has_absvq, &mut has_mxfp4, &mut has_nvfp4_pe);
                inspect_fmt(spec.w3, &mut has_absvq, &mut has_mxfp4, &mut has_nvfp4_pe);
            } else if self.contains(&format!("layers.{l}.ffn.experts.0.w1.weight_scale")) {
                has_nvfp4_pe = true;
            } else if self.contains(&format!("layers.{l}.ffn.experts.0.w1.scale")) {
                has_mxfp4 = true;
            } else {
                has_bf16 = true;
            }
        }

        let is_last = stage_end == config.num_hidden_layers;
        if is_last && config.dspark_block_size > 0 && self.contains("mtp.0.attn_norm.weight") {
            let n_mtp = config.num_nextn_predict_layers.max(1);
            for m in 0..n_mtp {
                if let Some(spec) = manifest.and_then(|mf| mf.mtp_layers.get(&m)) {
                    inspect_fmt(spec.w1, &mut has_absvq, &mut has_mxfp4, &mut has_nvfp4_pe);
                    inspect_fmt(spec.w2, &mut has_absvq, &mut has_mxfp4, &mut has_nvfp4_pe);
                    inspect_fmt(spec.w3, &mut has_absvq, &mut has_mxfp4, &mut has_nvfp4_pe);
                } else if self.contains(&format!("mtp.{m}.ffn.experts.0.w1.weight_scale")) {
                    has_nvfp4_pe = true;
                } else if self.contains(&format!("mtp.{m}.ffn.experts.0.w1.scale")) {
                    has_mxfp4 = true;
                } else {
                    has_bf16 = true;
                }
            }
        }

        (has_bf16, has_absvq, has_mxfp4, has_nvfp4_pe)
    }

    /// Loads one decoder layer `l` from disk so callers can stream 1 layer at a time onto GPU
    /// and drop host `Vec<u8>` allocations immediately.
    pub fn load_single_layer(
        &mut self,
        l: usize,
        config: &Dsv41Config,
        manifest: Option<&Dsv41QuantManifest>,
        engram_store: Option<&Arc<EngramDiskStore>>,
        stage_engram_layers: &[usize],
    ) -> Result<Dsv41LayerWeights> {
        let p = format!("layers.{l}");
        let engram = if let (Some(hash_idx), Some(store)) = (
            config.engram_layer_ids.iter().position(|&x| x == l),
            engram_store,
        ) && self.contains(&format!("{p}.engram.wkv.weight"))
        {
            let store = Arc::clone(store);
            let store_layer_idx = stage_engram_layers
                .iter()
                .position(|&x| x == l)
                .expect("engram layer in stage");
            Some(Dsv41EngramWeights {
                layer_hash_index: hash_idx,
                table: Dsv41EngramTable::Disk {
                    store,
                    store_layer_idx,
                    head_dim: config.engram_head_dim,
                },
                wkv: self.load_linear(&format!("{p}.engram.wkv"))?,
                q_weight: self.load_f32_vec(&format!("{p}.engram.q_weight"))?,
                k_weight: self.load_f32_vec(&format!("{p}.engram.k_weight"))?,
            })
        } else {
            None
        };

        let mut attn = self.load_attention_core(&format!("{p}.attn"))?;
        if config.is_kv_source(l) {
            let ratio = config.compress_ratio(l);
            let cp = format!("{p}.attn.compressor");
            let wgate = if ratio > 1 {
                Some(self.load_linear(&format!("{cp}.wgate"))?)
            } else {
                None
            };
            attn.compressor = Some(Dsv41CompressorWeights {
                compress_ratio: ratio,
                norm: self.load_f32_vec(&format!("{cp}.norm.weight"))?,
                wkv: self.load_linear(&format!("{cp}.wkv"))?,
                wgate,
            });
        }
        if config.is_index_source(l) {
            let owns_k = config.is_kv_source(l);
            let ip = format!("{p}.attn.indexer");
            attn.indexer = Some(Dsv41IndexerWeights {
                owns_k,
                wq_b: self.load_linear(&format!("{ip}.wq_b"))?,
                weights_proj: self.load_linear(&format!("{ip}.weights_proj"))?,
                wk: if owns_k {
                    Some(self.load_linear(&format!("{ip}.wk"))?)
                } else {
                    None
                },
                k_norm: if owns_k {
                    Some(self.load_f32_vec(&format!("{ip}.k_norm.weight"))?)
                } else {
                    None
                },
            });
        }

        let packed_spec = manifest.and_then(|m| m.layers.get(&l));
        let (n_exp, _) = config.moe_counts_for_layer(l);
        let ffn = self.load_moe(
            &format!("{p}.ffn"),
            n_exp,
            config.hidden_size,
            config.moe_intermediate_size,
            packed_spec,
            false,
        )?;

        Ok(Dsv41LayerWeights {
            layer_id: l,
            engram,
            attn_norm: self.load_f32_vec(&format!("{p}.attn_norm.weight"))?,
            attn,
            ffn_norm: self.load_f32_vec(&format!("{p}.ffn_norm.weight"))?,
            ffn,
            hc_attn: self.load_hc(&format!("{p}.hc_attn"))?,
            hc_ffn: self.load_hc(&format!("{p}.hc_ffn"))?,
        })
    }

    /// Loads one built-in DSpark `mtp.{m}` layer from disk for streaming upload (raw MXFP4/NVFP4).
    pub fn load_single_mtp_layer(
        &mut self,
        m: usize,
        n_mtp: usize,
        config: &Dsv41Config,
    ) -> Result<Dsv41MtpLayerWeights> {
        self.load_single_mtp_layer_with_manifest(m, n_mtp, config, None)
    }

    /// Loads one built-in DSpark `mtp.{m}` layer from disk, honoring packed slab specs in
    /// `manifest.mtp_layers` (`T16`, `AbsVq`, `QTIP`, `Nvfp4`) when present.
    pub fn load_single_mtp_layer_with_manifest(
        &mut self,
        m: usize,
        n_mtp: usize,
        config: &Dsv41Config,
        manifest: Option<&Dsv41QuantManifest>,
    ) -> Result<Dsv41MtpLayerWeights> {
        let p = format!("mtp.{m}");
        let (n_exp, _) = config.moe_counts_for_layer(config.num_hidden_layers + m);
        let packed_spec = manifest.and_then(|mf| mf.mtp_layers.get(&m));
        let main_proj = if m == 0 {
            Some(self.load_linear(&format!("{p}.main_proj"))?)
        } else {
            None
        };
        let main_norm = if m == 0 {
            Some(self.load_f32_vec(&format!("{p}.main_norm.weight"))?)
        } else {
            None
        };
        let final_norm = if m + 1 == n_mtp {
            Some(self.load_f32_vec(&format!("{p}.norm.weight"))?)
        } else {
            None
        };
        let markov_head = if m + 1 == n_mtp {
            Some(Dsv41MarkovHeadWeights {
                embed: self.load_linear(&format!("{p}.markov_head.embed"))?,
                head: self.load_linear(&format!("{p}.markov_head.head"))?,
            })
        } else {
            None
        };
        let confidence_head = if m + 1 == n_mtp {
            Some(Dsv41ConfidenceHeadWeights {
                proj: self.load_f32_vec(&format!("{p}.confidence_head.proj.weight"))?,
            })
        } else {
            None
        };
        Ok(Dsv41MtpLayerWeights {
            mtp_idx: m,
            main_proj,
            main_norm,
            attn_norm: self.load_f32_vec(&format!("{p}.attn_norm.weight"))?,
            attn: self.load_attention_core(&format!("{p}.attn"))?,
            ffn_norm: self.load_f32_vec(&format!("{p}.ffn_norm.weight"))?,
            ffn: self.load_moe(
                &format!("{p}.ffn"),
                n_exp,
                config.hidden_size,
                config.moe_intermediate_size,
                packed_spec,
                false,
            )?,
            hc_attn: self.load_hc(&format!("{p}.hc_attn"))?,
            hc_ffn: self.load_hc(&format!("{p}.hc_ffn"))?,
            final_norm,
            markov_head,
            confidence_head,
        })
    }
}

// ---------------------------------------------------------------------------
// Dsv41ModelWeights Loader, Stage Slicer & Synthetic Builder
// ---------------------------------------------------------------------------

impl Dsv41ModelWeights {
    /// Loads a raw or packed (`dsv41_quant.json`) DeepSeek-V4.1 checkpoint (or pipeline stage
    /// `stage_range`) without mmap'ing disk-offloaded Engram tables.
    pub fn load_dir(
        dir: &Path,
        stage_range: Option<(usize, usize)>,
        engram_cache_bytes: usize,
    ) -> Result<Self> {
        let config = Dsv41Config::from_dir(dir)?;
        let manifest = Dsv41QuantManifest::load_optional(dir)?;
        let (stage_start, stage_end) = match stage_range.or_else(|| manifest.as_ref()?.stage) {
            Some((s, e)) => {
                ensure!(
                    s < e && e <= config.num_hidden_layers,
                    "invalid stage range ({s}, {e}) for num_hidden_layers={}",
                    config.num_hidden_layers
                );
                (s, e)
            }
            None => (0, config.num_hidden_layers),
        };

        let mut reader = SafetensorsShardIndex::open(dir)?;
        let is_first = stage_start == 0;
        let is_last = stage_end == config.num_hidden_layers;

        let embed = if (is_first || is_last) && reader.contains("embed.weight") {
            Some(reader.load_linear("embed")?)
        } else {
            None
        };

        // Open EngramDiskStore only for Engram layers owned by this stage. Optional NVMe Engram
        // shards (`engram-layer-*.safetensors`) may be absent in lighter checkpoints.
        let stage_engram_layers: Vec<usize> = config
            .engram_layer_ids
            .iter()
            .copied()
            .filter(|&l| l >= stage_start && l < stage_end)
            .collect();
        let engram_store = if stage_engram_layers.is_empty() {
            None
        } else if let Ok(store) =
            EngramDiskStore::open_from_dir(dir, &stage_engram_layers, engram_cache_bytes)
        {
            Some(Arc::new(store))
        } else {
            eprintln!("[dsv41] optional Engram shards absent; running without Engram lookup");
            None
        };
        let engram_token_map = if engram_store.is_none() {
            None
        } else {
            let (map, csize) = load_or_build_compressed_token_map(dir)?;
            if config.engram_compressed_vocab_size > 0 {
                ensure!(
                    csize == config.engram_compressed_vocab_size,
                    "Engram compressed_vocab_size mismatch: built {csize} vs config.json {}",
                    config.engram_compressed_vocab_size
                );
            }
            Some((map, csize))
        };

        let mut layers = Vec::with_capacity(stage_end - stage_start);
        for l in stage_start..stage_end {
            layers.push(reader.load_single_layer(
                l,
                &config,
                manifest.as_ref(),
                engram_store.as_ref(),
                &stage_engram_layers,
            )?);
        }

        let norm = if is_last {
            Some(reader.load_f32_vec("norm.weight")?)
        } else {
            None
        };
        let head = if is_last {
            Some(reader.load_linear("head")?)
        } else {
            None
        };

        let mut mtp = Vec::new();
        if is_last && config.dspark_block_size > 0 && reader.contains("mtp.0.attn_norm.weight") {
            let n_mtp = config.num_nextn_predict_layers;
            for m in 0..n_mtp {
                mtp.push(reader.load_single_mtp_layer_with_manifest(
                    m,
                    n_mtp,
                    &config,
                    manifest.as_ref(),
                )?);
            }
        }

        Ok(Self {
            config,
            stage_start,
            stage_end,
            embed,
            layers,
            norm,
            head,
            mtp,
            engram_token_map,
        })
    }

    /// Slices a full model into pipeline stage `[stage_start..stage_end)` with zero cross-stage
    /// weight sharing (Stage 0 keeps embed + layers `0..cut` + its Engrams; Stage 1 keeps embed +
    /// layers `cut..N` + norm + head + MTP).
    pub fn slice_stage(&self, stage_start: usize, stage_end: usize) -> Result<Self> {
        ensure!(
            stage_start >= self.stage_start
                && stage_end <= self.stage_end
                && stage_start < stage_end,
            "invalid slice [{stage_start}..{stage_end}) within [{}, {})",
            self.stage_start,
            self.stage_end
        );
        let is_first = stage_start == 0;
        let is_last = stage_end == self.config.num_hidden_layers;
        let layers: Vec<Dsv41LayerWeights> = self
            .layers
            .iter()
            .filter(|l| l.layer_id >= stage_start && l.layer_id < stage_end)
            .cloned()
            .collect();
        let has_engram = layers.iter().any(|l| l.engram.is_some());
        Ok(Self {
            config: self.config.clone(),
            stage_start,
            stage_end,
            embed: if is_first || is_last {
                self.embed.clone()
            } else {
                None
            },
            layers,
            norm: if is_last { self.norm.clone() } else { None },
            head: if is_last { self.head.clone() } else { None },
            mtp: if is_last {
                self.mtp.clone()
            } else {
                Vec::new()
            },
            engram_token_map: if has_engram {
                self.engram_token_map.clone()
            } else {
                None
            },
        })
    }

    /// Builds a deterministic synthetic model (BF16 dense + BF16 experts + in-memory Engram +
    /// built-in DSpark `mtp.*`) for fast unit and parity testing.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "synthesizes complete backbone, Engram, compressor/indexer, MoE, and DSpark MTP layers"
    )]
    pub fn new_synthetic(cfg: &Dsv41Config, seed: u64) -> Self {
        let mut rng = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let d = cfg.hidden_size;
        let mi = cfg.moe_intermediate_size;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let qr = cfg.q_lora_rank;
        let or = cfg.o_lora_rank;
        let og = cfg.o_groups;
        let hc = cfg.hc_mult;
        let mix_hc = (2 + hc) * hc;

        let engram_layout = cfg.engram_layout().ok().flatten();
        let embed = Some(synth_bf16(&mut rng, cfg.vocab_size, d, 0.35));

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let engram = engram_layout.as_ref().and_then(|layout| {
                let hash_idx = layout.layer_index(l)?;
                let num_rows = usize::try_from(layout.num_embeddings[hash_idx]).expect("small");
                let n_hash_cols = layout.n_hash_cols();
                let mut data = Vec::with_capacity(num_rows * layout.head_dim);
                for _ in 0..(num_rows * layout.head_dim) {
                    data.push(bf16::from_f32((splitmix64_f32(&mut rng) - 0.5) * 0.4).to_bits());
                }
                Some(Dsv41EngramWeights {
                    layer_hash_index: hash_idx,
                    table: Dsv41EngramTable::InMemory {
                        data,
                        num_rows,
                        head_dim: layout.head_dim,
                    },
                    wkv: synth_bf16(&mut rng, (hc + 1) * d, n_hash_cols * layout.head_dim, 0.15),
                    q_weight: synth_f32_near_one(&mut rng, hc * d),
                    k_weight: synth_f32_near_one(&mut rng, hc * d),
                })
            });

            let mut attn = synth_attention(&mut rng, d, nh, hd, qr, or, og);
            if cfg.is_kv_source(l) {
                let ratio = cfg.compress_ratio(l);
                attn.compressor = Some(Dsv41CompressorWeights {
                    compress_ratio: ratio,
                    norm: synth_f32_near_one(&mut rng, hd),
                    wkv: if ratio > 1 {
                        synth_fp32(&mut rng, hd, d, 0.15)
                    } else {
                        synth_bf16(&mut rng, hd, d, 0.15)
                    },
                    wgate: (ratio > 1).then(|| synth_fp32(&mut rng, hd, d, 0.15)),
                });
            }
            if cfg.is_index_source(l) {
                let owns_k = cfg.is_kv_source(l);
                attn.indexer = Some(Dsv41IndexerWeights {
                    owns_k,
                    wq_b: synth_bf16(&mut rng, cfg.index_n_heads * cfg.index_head_dim, qr, 0.15),
                    weights_proj: synth_bf16(&mut rng, cfg.index_n_heads, d, 0.15),
                    wk: owns_k.then(|| synth_bf16(&mut rng, cfg.index_head_dim, hd, 0.15)),
                    k_norm: owns_k.then(|| synth_f32_near_one(&mut rng, cfg.index_head_dim)),
                });
            }

            let (n_exp, _) = cfg.moe_counts_for_layer(l);
            layers.push(Dsv41LayerWeights {
                layer_id: l,
                engram,
                attn_norm: synth_f32_near_one(&mut rng, d),
                attn,
                ffn_norm: synth_f32_near_one(&mut rng, d),
                ffn: synth_moe(&mut rng, n_exp, d, mi),
                hc_attn: synth_hc(&mut rng, mix_hc, hc * d),
                hc_ffn: synth_hc(&mut rng, mix_hc, hc * d),
            });
        }

        let norm = Some(synth_f32_near_one(&mut rng, d));
        let head = Some(synth_fp32(&mut rng, cfg.vocab_size, d, 0.25));

        let mut mtp = Vec::new();
        if cfg.dspark_block_size > 0 && cfg.num_nextn_predict_layers > 0 {
            let n_mtp = cfg.num_nextn_predict_layers;
            for m in 0..n_mtp {
                let (n_exp, _) = cfg.moe_counts_for_layer(cfg.num_hidden_layers + m);
                mtp.push(Dsv41MtpLayerWeights {
                    mtp_idx: m,
                    main_proj: (m == 0).then(|| {
                        synth_bf16(&mut rng, d, cfg.dspark_target_layer_ids.len() * d, 0.15)
                    }),
                    main_norm: (m == 0).then(|| synth_f32_near_one(&mut rng, d)),
                    attn_norm: synth_f32_near_one(&mut rng, d),
                    attn: synth_attention(&mut rng, d, nh, hd, qr, or, og),
                    ffn_norm: synth_f32_near_one(&mut rng, d),
                    ffn: synth_moe(&mut rng, n_exp, d, mi),
                    hc_attn: synth_hc(&mut rng, mix_hc, hc * d),
                    hc_ffn: synth_hc(&mut rng, mix_hc, hc * d),
                    final_norm: (m + 1 == n_mtp).then(|| synth_f32_near_one(&mut rng, d)),
                    markov_head: (m + 1 == n_mtp).then(|| Dsv41MarkovHeadWeights {
                        embed: synth_bf16(&mut rng, cfg.vocab_size, cfg.dspark_markov_rank, 0.2),
                        head: synth_fp32(&mut rng, cfg.vocab_size, cfg.dspark_markov_rank, 0.2),
                    }),
                    confidence_head: (m + 1 == n_mtp).then(|| Dsv41ConfidenceHeadWeights {
                        proj: synth_f32(&mut rng, d + cfg.dspark_markov_rank, 0.15),
                    }),
                });
            }
        }

        let engram_token_map = engram_layout.map(|_| {
            let map: Vec<i32> = (0..cfg.vocab_size)
                .map(|i| i32::try_from(i).expect("vocab fits i32"))
                .collect();
            (map, cfg.engram_compressed_vocab_size.max(cfg.vocab_size))
        });

        Self {
            config: cfg.clone(),
            stage_start: 0,
            stage_end: cfg.num_hidden_layers,
            embed,
            layers,
            norm,
            head,
            mtp,
            engram_token_map,
        }
    }
}

// ---------------------------------------------------------------------------
// Shared Synthetic Weight Helpers (Reused by dfly2.rs)
// ---------------------------------------------------------------------------

pub(crate) fn synth_f32(rng: &mut u64, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| (splitmix64_f32(rng) * 2.0 - 1.0) * scale)
        .collect()
}

pub(crate) fn synth_f32_near_one(rng: &mut u64, len: usize) -> Vec<f32> {
    (0..len).map(|_| 0.8 + splitmix64_f32(rng) * 0.4).collect()
}

pub(crate) fn synth_bf16(
    rng: &mut u64,
    out_dim: usize,
    in_dim: usize,
    scale: f32,
) -> Dsv41LinearWeight {
    let s = scale / (in_dim as f32).sqrt().max(1.0);
    let data: Vec<u16> = (0..out_dim * in_dim)
        .map(|_| bf16::from_f32((splitmix64_f32(rng) * 2.0 - 1.0) * s).to_bits())
        .collect();
    Dsv41LinearWeight::Bf16 {
        data,
        out_dim,
        in_dim,
    }
}

pub(crate) fn synth_fp32(
    rng: &mut u64,
    out_dim: usize,
    in_dim: usize,
    scale: f32,
) -> Dsv41LinearWeight {
    let s = scale / (in_dim as f32).sqrt().max(1.0);
    let data = synth_f32(rng, out_dim * in_dim, s);
    Dsv41LinearWeight::Fp32 {
        data,
        out_dim,
        in_dim,
    }
}

pub(crate) fn synth_hc(rng: &mut u64, mix_hc: usize, hc_dim: usize) -> Dsv41HcWeights {
    Dsv41HcWeights {
        fn_w: synth_f32(rng, mix_hc * hc_dim, 0.25 / (hc_dim as f32).sqrt()),
        base: synth_f32(rng, mix_hc, 0.2),
        scale: [0.3, 0.3, 0.3],
    }
}

pub(crate) fn synth_attention(
    rng: &mut u64,
    d: usize,
    nh: usize,
    hd: usize,
    qr: usize,
    or: usize,
    og: usize,
) -> Dsv41AttentionWeights {
    Dsv41AttentionWeights {
        attn_sink: synth_f32(rng, nh, 0.5),
        wq_a: synth_bf16(rng, qr, d, 0.3),
        q_norm: synth_f32_near_one(rng, qr),
        wq_b: synth_bf16(rng, nh * hd, qr, 0.3),
        wkv: synth_bf16(rng, hd, d, 0.3),
        kv_norm: synth_f32_near_one(rng, hd),
        wo_a: synth_bf16(rng, og * or, (nh * hd) / og, 0.3),
        wo_b: synth_bf16(rng, d, og * or, 0.3),
        compressor: None,
        indexer: None,
    }
}

pub(crate) fn synth_moe(rng: &mut u64, n_exp: usize, d: usize, mi: usize) -> Dsv41MoeWeights {
    let make_exp = |rng: &mut u64, out_dim: usize, in_dim: usize| {
        let s = 0.3 / (in_dim as f32).sqrt().max(1.0);
        let data: Vec<u16> = (0..n_exp * out_dim * in_dim)
            .map(|_| bf16::from_f32((splitmix64_f32(rng) * 2.0 - 1.0) * s).to_bits())
            .collect();
        Dsv41ExpertWeight::Bf16 {
            data,
            num_experts: n_exp,
            out_dim,
            in_dim,
        }
    };
    Dsv41MoeWeights {
        gate_weight: synth_fp32(rng, n_exp, d, 0.4),
        gate_bias: synth_f32(rng, n_exp, 0.1),
        gate_bias_vl: None,
        experts_w1: make_exp(rng, mi, d),
        experts_w2: make_exp(rng, d, mi),
        experts_w3: make_exp(rng, mi, d),
        shared_w1: synth_bf16(rng, mi, d, 0.25),
        shared_w2: synth_bf16(rng, d, mi, 0.25),
        shared_w3: synth_bf16(rng, mi, d, 0.25),
    }
}
