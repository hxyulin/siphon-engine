//! GPU weight representations, embedding residency store, and VRAM accounting.

use super::f32_slice_to_bf16_bits;
use super::hybrid_moe::{
    GpuT16ExpertCache, build_dsv41_gpu_t16_cache, build_dsv41_t16_store_in_memory,
};
use super::kernels::Dsv41CudaKernels;
use super::loader::{PinnedStreamUploader, upload_bf16_table_from_reader};
use crate::absvq::{
    ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB, quantize_bf16_slices_to_int8_host,
};
use crate::dsv41::weights::{Dsv41HcWeights, Dsv41MoeWeights, SafetensorsShardIndex};
use crate::dsv41::{
    Dsv41Config, Dsv41EngramTable, Dsv41ExpertWeight, Dsv41LayerWeights, Dsv41LinearWeight,
};
use anyhow::{Result, bail, ensure};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr as _};
use half::bf16;
use memmap2::Mmap;
use std::fs::File;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// 3. GPU Weight Representations
// ---------------------------------------------------------------------------

pub(super) enum GpuLinearWeight {
    Bf16 {
        data: CudaSlice<u16>,
        out_dim: usize,
        in_dim: usize,
    },
    Fp8B32Ue8m0 {
        weight: CudaSlice<u8>,
        scale: CudaSlice<u8>,
        out_dim: usize,
        in_dim: usize,
        s_stride: usize,
    },
    Nvfp4 {
        weight: CudaSlice<u8>,
        scale: CudaSlice<u8>,
        gs2: f32,
        out_dim: usize,
        in_dim: usize,
    },
}

impl GpuLinearWeight {
    pub(super) fn upload(stream: &Arc<CudaStream>, w: &Dsv41LinearWeight) -> Result<Self> {
        match w {
            Dsv41LinearWeight::Bf16 {
                data,
                out_dim,
                in_dim,
            } => Ok(Self::Bf16 {
                data: stream.clone_htod(data)?,
                out_dim: *out_dim,
                in_dim: *in_dim,
            }),
            Dsv41LinearWeight::Fp32 {
                data,
                out_dim,
                in_dim,
            } => {
                let bf16_data = f32_slice_to_bf16_bits(data);
                Ok(Self::Bf16 {
                    data: stream.clone_htod(&bf16_data)?,
                    out_dim: *out_dim,
                    in_dim: *in_dim,
                })
            }
            Dsv41LinearWeight::Fp8B32Ue8m0 {
                weight,
                scale,
                out_dim,
                in_dim,
            } => Ok(Self::Fp8B32Ue8m0 {
                weight: stream.clone_htod(weight)?,
                scale: stream.clone_htod(scale)?,
                out_dim: *out_dim,
                in_dim: *in_dim,
                s_stride: in_dim.div_ceil(32),
            }),
            Dsv41LinearWeight::Nvfp4 {
                weight,
                scale,
                gs2,
                out_dim,
                in_dim,
            } => Ok(Self::Nvfp4 {
                weight: stream.clone_htod(weight)?,
                scale: stream.clone_htod(scale)?,
                gs2: *gs2,
                out_dim: *out_dim,
                in_dim: *in_dim,
            }),
        }
    }

    pub(super) fn upload_row_slice(
        stream: &Arc<CudaStream>,
        w: &Dsv41LinearWeight,
        row_start: usize,
        row_len: usize,
    ) -> Result<Self> {
        let in_dim = w.in_dim();
        ensure!(row_start + row_len <= w.out_dim());
        match w {
            Dsv41LinearWeight::Bf16 { data, .. } => {
                let slice = &data[row_start * in_dim..(row_start + row_len) * in_dim];
                Ok(Self::Bf16 {
                    data: stream.clone_htod(slice)?,
                    out_dim: row_len,
                    in_dim,
                })
            }
            Dsv41LinearWeight::Fp32 { data, .. } => {
                let slice = f32_slice_to_bf16_bits(
                    &data[row_start * in_dim..(row_start + row_len) * in_dim],
                );
                Ok(Self::Bf16 {
                    data: stream.clone_htod(&slice)?,
                    out_dim: row_len,
                    in_dim,
                })
            }
            Dsv41LinearWeight::Fp8B32Ue8m0 { weight, scale, .. } => {
                let s_stride = in_dim.div_ceil(32);
                if row_start.is_multiple_of(32) {
                    let w_slice = &weight[row_start * in_dim..(row_start + row_len) * in_dim];
                    let sb0 = row_start / 32;
                    let sb_len = row_len.div_ceil(32);
                    let s_slice = &scale[sb0 * s_stride..(sb0 + sb_len) * s_stride];
                    Ok(Self::Fp8B32Ue8m0 {
                        weight: stream.clone_htod(w_slice)?,
                        scale: stream.clone_htod(s_slice)?,
                        out_dim: row_len,
                        in_dim,
                        s_stride,
                    })
                } else {
                    let mut bf16_rows = vec![0u16; row_len * in_dim];
                    for r in 0..row_len {
                        let gr = row_start + r;
                        let s_row = (gr / 32) * s_stride;
                        for c in 0..in_dim {
                            let sc = crate::nvfp4_host::ue8m0_to_f32(scale[s_row + c / 32]);
                            let v =
                                crate::nvfp4_host::fp8_e4m3_to_f32(weight[gr * in_dim + c]) * sc;
                            bf16_rows[r * in_dim + c] = bf16::from_f32(v).to_bits();
                        }
                    }
                    Ok(Self::Bf16 {
                        data: stream.clone_htod(&bf16_rows)?,
                        out_dim: row_len,
                        in_dim,
                    })
                }
            }
            Dsv41LinearWeight::Nvfp4 {
                weight, scale, gs2, ..
            } => {
                let w_stride = in_dim / 2;
                let s_stride = in_dim / 16;
                let w_slice = &weight[row_start * w_stride..(row_start + row_len) * w_stride];
                let s_slice = &scale[row_start * s_stride..(row_start + row_len) * s_stride];
                Ok(Self::Nvfp4 {
                    weight: stream.clone_htod(w_slice)?,
                    scale: stream.clone_htod(s_slice)?,
                    gs2: *gs2,
                    out_dim: row_len,
                    in_dim,
                })
            }
        }
    }

    pub(super) const fn out_dim(&self) -> usize {
        match self {
            Self::Bf16 { out_dim, .. }
            | Self::Fp8B32Ue8m0 { out_dim, .. }
            | Self::Nvfp4 { out_dim, .. } => *out_dim,
        }
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Bf16 { data, .. } => (data.len() * size_of::<u16>()) as u64,
            Self::Fp8B32Ue8m0 { weight, scale, .. } | Self::Nvfp4 { weight, scale, .. } => {
                (weight.len() + scale.len()) as u64
            }
        }
    }
}

fn linear_to_bf16_bytes(w: &Dsv41LinearWeight) -> Vec<u8> {
    match w {
        Dsv41LinearWeight::Bf16 { data, .. } => {
            let mut out = Vec::with_capacity(data.len() * 2);
            for &bits in data {
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        }
        Dsv41LinearWeight::Fp32 { data, .. } => {
            let mut out = Vec::with_capacity(data.len() * 2);
            for &v in data {
                out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            out
        }
        Dsv41LinearWeight::Fp8B32Ue8m0 {
            weight,
            scale,
            out_dim,
            in_dim,
        } => {
            let s_stride = in_dim.div_ceil(32);
            let mut out = Vec::with_capacity(out_dim * in_dim * 2);
            for r in 0..*out_dim {
                let s_row = (r / 32) * s_stride;
                for c in 0..*in_dim {
                    let sc = crate::nvfp4_host::ue8m0_to_f32(scale[s_row + c / 32]);
                    let v = crate::nvfp4_host::fp8_e4m3_to_f32(weight[r * *in_dim + c]) * sc;
                    out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                }
            }
            out
        }
        Dsv41LinearWeight::Nvfp4 {
            weight,
            scale,
            gs2,
            out_dim,
            in_dim,
        } => {
            let w_stride = in_dim / 2;
            let s_stride = in_dim / 16;
            let mut row_f32 = vec![0.0_f32; *in_dim];
            let mut out = Vec::with_capacity(out_dim * in_dim * 2);
            for r in 0..*out_dim {
                crate::absvq::dequant_nvfp4_row(
                    &weight[r * w_stride..(r + 1) * w_stride],
                    &scale[r * s_stride..(r + 1) * s_stride],
                    *gs2,
                    &mut row_f32,
                );
                for &v in &row_f32 {
                    out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                }
            }
            out
        }
    }
}

pub(super) enum GpuHeadWeight {
    Linear(GpuLinearWeight),
    Int8Rowwise {
        weight: CudaSlice<u8>,
        scale: CudaSlice<f32>,
        out_dim: usize,
        in_dim: usize,
    },
}

impl GpuHeadWeight {
    pub(super) fn upload(
        stream: &Arc<CudaStream>,
        w: &Dsv41LinearWeight,
        int8_lm_head: bool,
    ) -> Result<Self> {
        if int8_lm_head {
            let out_dim = w.out_dim();
            let in_dim = w.in_dim();
            let bf16_bytes = linear_to_bf16_bytes(w);
            let (q_u8, s_f32) =
                quantize_bf16_slices_to_int8_host(&[(&bf16_bytes, out_dim)], in_dim);
            Ok(Self::Int8Rowwise {
                weight: stream.clone_htod(&q_u8)?,
                scale: stream.clone_htod(&s_f32)?,
                out_dim,
                in_dim,
            })
        } else {
            Ok(Self::Linear(GpuLinearWeight::upload(stream, w)?))
        }
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Linear(w) => w.gpu_bytes(),
            Self::Int8Rowwise { weight, scale, .. } => {
                (weight.len() + scale.len() * size_of::<f32>()) as u64
            }
        }
    }
}

fn linear_to_bf16_vec(w: &Dsv41LinearWeight) -> Vec<u16> {
    match w {
        Dsv41LinearWeight::Bf16 { data, .. } => data.clone(),
        Dsv41LinearWeight::Fp32 { data, .. } => f32_slice_to_bf16_bits(data),
        Dsv41LinearWeight::Fp8B32Ue8m0 {
            weight,
            scale,
            out_dim,
            in_dim,
        } => {
            let s_stride = in_dim.div_ceil(32);
            let mut bf16_rows = vec![0u16; out_dim * in_dim];
            for r in 0..*out_dim {
                let s_row = (r / 32) * s_stride;
                for c in 0..*in_dim {
                    let sc = crate::nvfp4_host::ue8m0_to_f32(scale[s_row + c / 32]);
                    let v = crate::nvfp4_host::fp8_e4m3_to_f32(weight[r * *in_dim + c]) * sc;
                    bf16_rows[r * *in_dim + c] = bf16::from_f32(v).to_bits();
                }
            }
            bf16_rows
        }
        Dsv41LinearWeight::Nvfp4 {
            weight,
            scale,
            gs2,
            out_dim,
            in_dim,
        } => {
            let w_stride = in_dim / 2;
            let s_stride = in_dim / 16;
            let mut row_f32 = vec![0.0_f32; *in_dim];
            let mut bf16_rows = Vec::with_capacity(out_dim * in_dim);
            for r in 0..*out_dim {
                crate::absvq::dequant_nvfp4_row(
                    &weight[r * w_stride..(r + 1) * w_stride],
                    &scale[r * s_stride..(r + 1) * s_stride],
                    *gs2,
                    &mut row_f32,
                );
                for &v in &row_f32 {
                    bf16_rows.push(bf16::from_f32(v).to_bits());
                }
            }
            bf16_rows
        }
    }
}

/// Token embedding storage for [`super::Dsv41CudaEngine`], [`super::Dsv41CudaDSpark`], and [`super::Dsv41CudaDfly2`].
///
/// Keeping `embed.weight` (`[129280, 5120]` BF16 = `1.32 GiB` per host) host-resident via
/// [`Self::HostMmap`] frees `~2.64 GiB` across a 2× DGX Spark cluster while gathering only the
/// `1–6` active rows (`10–60 KiB`) per step in `< 5 µs`.
pub enum Dsv41EmbedStore {
    /// Full `[vocab_size, hidden_size]` BF16 table resident in GPU VRAM.
    Gpu {
        table: CudaSlice<u16>,
        vocab_size: usize,
        hidden_size: usize,
    },
    /// Zero-copy read-only `Mmap` over the checkpoint's `embed.weight` BF16 safetensors shard
    /// (`0 B` GPU VRAM; reads only the `1–6` active rows on CPU before HtoD copy).
    HostMmap {
        _file: File,
        mmap: Mmap,
        data_offset: usize,
        vocab_size: usize,
        hidden_size: usize,
    },
    /// Zero-copy read-only `Mmap` over `embed.weight` `I8` + per-row `F32` `embed.scale` on host.
    HostMmapInt8 {
        _file: File,
        mmap: Mmap,
        data_offset: usize,
        scales: Vec<f32>,
        vocab_size: usize,
        hidden_size: usize,
    },
    /// In-memory host BF16 table (used for synthetic tests or non-BF16 embed checkpoints when
    /// `host_embed = true`).
    HostVec {
        data: Vec<u16>,
        vocab_size: usize,
        hidden_size: usize,
    },
}

impl Dsv41EmbedStore {
    pub(super) fn from_linear(
        stream: &Arc<CudaStream>,
        w: &Dsv41LinearWeight,
        host_embed: bool,
    ) -> Result<Self> {
        let vocab_size = w.out_dim();
        let hidden_size = w.in_dim();
        if host_embed {
            Ok(Self::HostVec {
                data: linear_to_bf16_vec(w),
                vocab_size,
                hidden_size,
            })
        } else {
            Ok(Self::Gpu {
                table: upload_bf16_table(stream, w)?,
                vocab_size,
                hidden_size,
            })
        }
    }

    pub(super) fn from_reader(
        stream: &Arc<CudaStream>,
        uploader: &mut PinnedStreamUploader,
        reader: &mut SafetensorsShardIndex,
        prefix: &str,
        host_embed: bool,
    ) -> Result<Self> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scale");
        if host_embed {
            if let Some(m) = reader.open_standalone_mmap_bf16_2d(&w_name)? {
                return Ok(Self::HostMmap {
                    _file: m.file,
                    mmap: m.mmap,
                    data_offset: m.data_offset,
                    vocab_size: m.rows,
                    hidden_size: m.cols,
                });
            }
            if let Some(m) = reader.open_standalone_mmap_i8_2d(&w_name, &s_name)? {
                return Ok(Self::HostMmapInt8 {
                    _file: m.file,
                    mmap: m.mmap,
                    data_offset: m.data_offset,
                    scales: m.scales,
                    vocab_size: m.rows,
                    hidden_size: m.cols,
                });
            }
            let host = reader.load_linear(prefix)?;
            let vocab_size = host.out_dim();
            let hidden_size = host.in_dim();
            Ok(Self::HostVec {
                data: linear_to_bf16_vec(&host),
                vocab_size,
                hidden_size,
            })
        } else {
            let loc = reader.tensor_loc(&w_name)?;
            ensure!(
                loc.shape.len() == 2,
                "expected 2D embed `{w_name}`, got {:?}",
                loc.shape
            );
            let vocab_size = loc.shape[0];
            let hidden_size = loc.shape[1];
            let table = upload_bf16_table_from_reader(stream, uploader, reader, prefix)?;
            Ok(Self::Gpu {
                table,
                vocab_size,
                hidden_size,
            })
        }
    }

    /// Bytes occupied in GPU VRAM (`0` for `HostMmap` and `HostVec`).
    #[must_use]
    pub fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Gpu { table, .. } => (table.len() * size_of::<u16>()) as u64,
            Self::HostMmap { .. } | Self::HostMmapInt8 { .. } | Self::HostVec { .. } => 0,
        }
    }

    /// Logical BF16/INT8 table bytes kept on host/mmap (`0` for `Gpu`).
    #[must_use]
    pub const fn host_bytes(&self) -> u64 {
        match self {
            Self::Gpu { .. } => 0,
            Self::HostMmap {
                vocab_size,
                hidden_size,
                ..
            }
            | Self::HostVec {
                vocab_size,
                hidden_size,
                ..
            } => (*vocab_size * *hidden_size * size_of::<u16>()) as u64,
            Self::HostMmapInt8 {
                vocab_size,
                hidden_size,
                ..
            } => (*vocab_size * (*hidden_size + size_of::<f32>())) as u64,
        }
    }

    /// Concise residency mode label for `[dsv41-mem]` diagnostics.
    #[must_use]
    pub const fn mode_label(&self) -> &'static str {
        match self {
            Self::Gpu { .. } => "gpu",
            Self::HostMmap { .. } => "host-mmap",
            Self::HostMmapInt8 { .. } => "host-mmap-i8",
            Self::HostVec { .. } => "host-vec",
        }
    }

    fn gather_host_rows_bf16(&self, tokens: &[u32], hidden_size: usize) -> Result<Vec<u16>> {
        let mut out = Vec::with_capacity(tokens.len() * hidden_size);
        match self {
            Self::HostMmap {
                mmap,
                data_offset,
                vocab_size,
                hidden_size: d,
                ..
            } => {
                ensure!(
                    *d == hidden_size,
                    "embed hidden_size ({d}) != expected ({hidden_size})"
                );
                let row_bytes = hidden_size * size_of::<u16>();
                for &tok in tokens {
                    let row = tok as usize;
                    ensure!(
                        row < *vocab_size,
                        "embed token id {row} out of bounds (vocab_size={vocab_size})"
                    );
                    let off = *data_offset + row * row_bytes;
                    let slice = &mmap[off..off + row_bytes];
                    #[cfg(target_endian = "little")]
                    {
                        // SAFETY: `u16` accepts any bit pattern; `align_to` validates alignment.
                        let (pre, mid, suf) = unsafe { slice.align_to::<u16>() };
                        if pre.is_empty() && suf.is_empty() {
                            out.extend_from_slice(mid);
                            continue;
                        }
                    }
                    for ch in slice.as_chunks::<2>().0 {
                        out.push(u16::from_le_bytes(*ch));
                    }
                }
            }
            Self::HostMmapInt8 {
                mmap,
                data_offset,
                scales,
                vocab_size,
                hidden_size: d,
                ..
            } => {
                ensure!(
                    *d == hidden_size,
                    "embed hidden_size ({d}) != expected ({hidden_size})"
                );
                for &tok in tokens {
                    let row = tok as usize;
                    ensure!(
                        row < *vocab_size,
                        "embed token id {row} out of bounds (vocab_size={vocab_size})"
                    );
                    let sc = scales[row];
                    let off = *data_offset + row * hidden_size;
                    for &b in &mmap[off..off + hidden_size] {
                        out.push(bf16::from_f32(f32::from(b.cast_signed()) * sc).to_bits());
                    }
                }
            }
            Self::HostVec {
                data,
                vocab_size,
                hidden_size: d,
            } => {
                ensure!(
                    *d == hidden_size,
                    "embed hidden_size ({d}) != expected ({hidden_size})"
                );
                for &tok in tokens {
                    let row = tok as usize;
                    ensure!(
                        row < *vocab_size,
                        "embed token id {row} out of bounds (vocab_size={vocab_size})"
                    );
                    out.extend_from_slice(&data[row * hidden_size..(row + 1) * hidden_size]);
                }
            }
            Self::Gpu { .. } => bail!("gather_host_rows_bf16 called on GPU embed store"),
        }
        Ok(out)
    }

    /// Gathers `tokens` into `dst_gpu` (`[tokens.len(), hc_mult, dim]` BF16).
    ///
    /// On `HostMmap` / `HostVec`, copies ONLY the tiny `[tokens.len(), dim]` BF16 slice (`10 KiB`
    /// per token!) over HtoD, then expands across `hc_mult` streams on GPU when `hc_mult > 1`.
    #[expect(
        clippy::too_many_arguments,
        reason = "shared GPU/host-mmap embed gather helper across backbone, DSpark, and DFly-2"
    )]
    pub(super) fn gather_expand_to_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        stream: &Arc<CudaStream>,
        tokens: &[u32],
        tok_ids_gpu: &mut CudaSlice<u32>,
        row_scratch_gpu: Option<&mut CudaSlice<u16>>,
        dst_gpu: &mut CudaSlice<u16>,
        hc_mult: usize,
        dim: usize,
    ) -> Result<()> {
        let n_toks = tokens.len();
        match self {
            Self::Gpu { table, .. } => {
                stream.memcpy_htod(tokens, &mut tok_ids_gpu.slice_mut(0..n_toks))?;
                kernels.launch_embed_gather_expand_bf16(
                    stream,
                    table.device_ptr(stream).0,
                    tok_ids_gpu.device_ptr(stream).0,
                    dst_gpu.device_ptr(stream).0,
                    n_toks,
                    hc_mult,
                    dim,
                )
            }
            Self::HostMmap { .. } | Self::HostMmapInt8 { .. } | Self::HostVec { .. } => {
                let rows = self.gather_host_rows_bf16(tokens, dim)?;
                if hc_mult == 1 {
                    stream.memcpy_htod(&rows, &mut dst_gpu.slice_mut(0..n_toks * dim))?;
                    Ok(())
                } else {
                    let scratch = row_scratch_gpu.ok_or_else(|| {
                        anyhow::anyhow!("row_scratch_gpu required when hc_mult ({hc_mult}) > 1")
                    })?;
                    stream.memcpy_htod(&rows, &mut scratch.slice_mut(0..n_toks * dim))?;
                    kernels.launch_expand_hc_bf16(
                        stream,
                        scratch.device_ptr(stream).0,
                        dst_gpu.device_ptr(stream).0,
                        n_toks,
                        hc_mult,
                        dim,
                    )
                }
            }
        }
    }

    /// Gathers a single token row (`[1, dim]` BF16) into `dst_gpu` for DFly-2 `hidden_correction`.
    #[expect(
        clippy::too_many_arguments,
        reason = "DFly-2 single-token embed helper"
    )]
    pub(super) fn gather_single_row_to_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        stream: &Arc<CudaStream>,
        known_host_tok: Option<u32>,
        device_tok_slice: &cudarc::driver::CudaView<'_, u32>,
        device_tok_ptr: u64,
        dst_gpu: &mut CudaSlice<u16>,
        dim: usize,
    ) -> Result<()> {
        match self {
            Self::Gpu { table, .. } => kernels.launch_embed_gather_expand_bf16(
                stream,
                table.device_ptr(stream).0,
                device_tok_ptr,
                dst_gpu.device_ptr(stream).0,
                1,
                1,
                dim,
            ),
            Self::HostMmap { .. } | Self::HostMmapInt8 { .. } | Self::HostVec { .. } => {
                let tok = match known_host_tok {
                    Some(t) => t,
                    None => stream.clone_dtoh(device_tok_slice)?[0],
                };
                let row = self.gather_host_rows_bf16(&[tok], dim)?;
                stream.memcpy_htod(&row, &mut dst_gpu.slice_mut(0..dim))?;
                Ok(())
            }
        }
    }
}

/// Structured GPU & host memory residency breakdown for `[dsv41-mem]` diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dsv41CudaMemStats {
    pub stage_start: usize,
    pub stage_end: usize,
    pub gpu_backbone_bytes: u64,
    pub gpu_drafter_bytes: u64,
    pub gpu_kv_bytes: u64,
    pub gpu_scratch_bytes: u64,
    pub host_embed_bytes: u64,
    pub embed_mode: &'static str,
    pub engram_lru_bytes: u64,
}

impl Dsv41CudaMemStats {
    /// Total GPU VRAM allocated across backbone, drafter(s), KV caches, and scratch arenas.
    #[must_use]
    pub const fn gpu_total_bytes(&self) -> u64 {
        self.gpu_backbone_bytes
            + self.gpu_drafter_bytes
            + self.gpu_kv_bytes
            + self.gpu_scratch_bytes
    }

    /// Formats a clean single-line `[dsv41-mem]` breakdown in GiB.
    #[must_use]
    pub fn format_summary(&self) -> String {
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        format!(
            "[dsv41-mem] stage=[{}..{}) | GPU backbone={:.2} GiB | GPU drafter={:.2} GiB | GPU KV={:.3} GiB | GPU scratch={:.3} GiB | GPU total={:.2} GiB | Host/mmap embed={:.2} GiB ({}) | Engram LRU={:.2} GiB",
            self.stage_start,
            self.stage_end,
            self.gpu_backbone_bytes as f64 / GIB,
            self.gpu_drafter_bytes as f64 / GIB,
            self.gpu_kv_bytes as f64 / GIB,
            self.gpu_scratch_bytes as f64 / GIB,
            self.gpu_total_bytes() as f64 / GIB,
            self.host_embed_bytes as f64 / GIB,
            self.embed_mode,
            self.engram_lru_bytes as f64 / GIB,
        )
    }
}

pub(super) fn upload_bf16_table(
    stream: &Arc<CudaStream>,
    w: &Dsv41LinearWeight,
) -> Result<CudaSlice<u16>> {
    match w {
        Dsv41LinearWeight::Bf16 { data, .. } => Ok(stream.clone_htod(data)?),
        Dsv41LinearWeight::Fp32 { data, .. } => {
            Ok(stream.clone_htod(&f32_slice_to_bf16_bits(data))?)
        }
        Dsv41LinearWeight::Fp8B32Ue8m0 {
            weight,
            scale,
            out_dim,
            in_dim,
        } => {
            let s_stride = in_dim.div_ceil(32);
            let mut bf16_rows = vec![0u16; out_dim * in_dim];
            for r in 0..*out_dim {
                let s_row = (r / 32) * s_stride;
                for c in 0..*in_dim {
                    let sc = crate::nvfp4_host::ue8m0_to_f32(scale[s_row + c / 32]);
                    let v = crate::nvfp4_host::fp8_e4m3_to_f32(weight[r * *in_dim + c]) * sc;
                    bf16_rows[r * *in_dim + c] = bf16::from_f32(v).to_bits();
                }
            }
            Ok(stream.clone_htod(&bf16_rows)?)
        }
        Dsv41LinearWeight::Nvfp4 { .. } => Ok(stream.clone_htod(&linear_to_bf16_vec(w))?),
    }
}

#[expect(
    clippy::struct_field_names,
    reason = "numeric codebook dimensions require an identifier prefix"
)]
pub(super) struct GpuAbsVqCodebooks {
    pub(super) cb_4d256: CudaSlice<u8>,
    pub(super) cb_4096: CudaSlice<u8>,
    pub(super) cb_8d256: CudaSlice<u8>,
    pub(super) cb_8d16: CudaSlice<u8>,
}

impl GpuAbsVqCodebooks {
    pub(super) fn upload(stream: &Arc<CudaStream>) -> Result<Self> {
        Ok(Self {
            cb_4d256: stream.clone_htod(ABSVQ_4D256_CB.as_slice())?,
            cb_4096: stream.clone_htod(ABSVQ_4096_CB.as_slice())?,
            cb_8d256: stream.clone_htod(ABSVQ_8D256_CB.as_slice())?,
            cb_8d16: stream.clone_htod(ABSVQ_8D16_CB.as_slice())?,
        })
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        (self.cb_4d256.len() + self.cb_4096.len() + self.cb_8d256.len() + self.cb_8d16.len()) as u64
    }
}

pub(super) enum GpuExpertWeight {
    Bf16 {
        data: CudaSlice<u16>,
    },
    Nvfp4Pe {
        weight: CudaSlice<u8>,
        scale: CudaSlice<u8>,
        gs2: CudaSlice<f32>,
    },
    Mxfp4 {
        weight: CudaSlice<u8>,
        scale: CudaSlice<u8>,
    },
    AbsVq4d256 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
    AbsVq4096 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
    AbsVq8d256 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
    AbsVq8d16 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
    QtipV2K3 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
    QtipV2K4 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
    QtipV2K5 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
    QtipV2K6 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
    QtipV2K7 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
    T16K2 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
    T16K3 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
    T16K4 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
    T16K5 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
    T16K6 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
    T16K7 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
    T16K8 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
}

impl GpuExpertWeight {
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive upload match over all Dsv41ExpertWeight precision formats"
    )]
    pub(super) fn upload(stream: &Arc<CudaStream>, w: &Dsv41ExpertWeight) -> Result<Self> {
        match w {
            Dsv41ExpertWeight::Bf16 { data, .. } => Ok(Self::Bf16 {
                data: stream.clone_htod(data)?,
            }),
            Dsv41ExpertWeight::Nvfp4 {
                weight,
                weight_scale,
                weight_scale_2,
                ..
            } => Ok(Self::Nvfp4Pe {
                weight: stream.clone_htod(weight)?,
                scale: stream.clone_htod(weight_scale)?,
                gs2: stream.clone_htod(weight_scale_2)?,
            }),
            Dsv41ExpertWeight::Mxfp4 { weight, scale, .. } => Ok(Self::Mxfp4 {
                weight: stream.clone_htod(weight)?,
                scale: stream.clone_htod(scale)?,
            }),
            Dsv41ExpertWeight::AbsVq4d256 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::AbsVq4d256 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::AbsVq4096 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::AbsVq4096 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::AbsVq8d256 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::AbsVq8d256 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::AbsVq8d16 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::AbsVq8d16 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::QtipV2K3 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::QtipV2K3 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::QtipV2K4 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::QtipV2K4 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::QtipV2K5 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::QtipV2K5 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::QtipV2K6 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::QtipV2K6 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::QtipV2K7 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::QtipV2K7 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::T16K2 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::T16K2 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::T16K3 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::T16K3 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::T16K4 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::T16K4 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::T16K5 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::T16K5 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::T16K6 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::T16K6 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::T16K7 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::T16K7 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::T16K8 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::T16K8 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
        }
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Bf16 { data } => (data.len() * size_of::<u16>()) as u64,
            Self::Nvfp4Pe { weight, scale, gs2 } => {
                (weight.len() + scale.len() + gs2.len() * size_of::<f32>()) as u64
            }
            Self::Mxfp4 { weight, scale } => (weight.len() + scale.len()) as u64,
            Self::AbsVq4d256 { codes, scales, .. }
            | Self::AbsVq4096 { codes, scales, .. }
            | Self::AbsVq8d256 { codes, scales, .. }
            | Self::AbsVq8d16 { codes, scales, .. }
            | Self::QtipV2K3 { codes, scales, .. }
            | Self::QtipV2K4 { codes, scales, .. }
            | Self::QtipV2K5 { codes, scales, .. }
            | Self::QtipV2K6 { codes, scales, .. }
            | Self::QtipV2K7 { codes, scales, .. }
            | Self::T16K2 { codes, scales, .. }
            | Self::T16K3 { codes, scales, .. }
            | Self::T16K4 { codes, scales, .. }
            | Self::T16K5 { codes, scales, .. }
            | Self::T16K6 { codes, scales, .. }
            | Self::T16K7 { codes, scales, .. }
            | Self::T16K8 { codes, scales, .. } => {
                (codes.len() + scales.len() * size_of::<u16>()) as u64
            }
        }
    }
}

pub(super) struct GpuHcWeights {
    pub(super) fn_w_bf16: GpuLinearWeight,
    pub(super) base: CudaSlice<f32>,
    pub(super) scale: CudaSlice<f32>,
}

impl GpuHcWeights {
    pub(super) fn upload(
        stream: &Arc<CudaStream>,
        hc_w: &Dsv41HcWeights,
        hc: usize,
        d: usize,
    ) -> Result<Self> {
        let mix_hc = (2 + hc) * hc;
        let fn_bf16 = Dsv41LinearWeight::Bf16 {
            data: f32_slice_to_bf16_bits(&hc_w.fn_w),
            out_dim: mix_hc,
            in_dim: hc * d,
        };
        Ok(Self {
            fn_w_bf16: GpuLinearWeight::upload(stream, &fn_bf16)?,
            base: stream.clone_htod(&hc_w.base)?,
            scale: stream.clone_htod(&hc_w.scale)?,
        })
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        self.fn_w_bf16.gpu_bytes()
            + ((self.base.len() + self.scale.len()) * size_of::<f32>()) as u64
    }
}

pub(super) struct GpuEngramWeights {
    pub(super) layer_hash_index: usize,
    pub(super) table: Dsv41EngramTable,
    pub(super) wk: GpuLinearWeight,
    pub(super) wv: GpuLinearWeight,
    pub(super) qk_weight: CudaSlice<u16>,
    pub(super) in_dim: usize,
}

impl GpuEngramWeights {
    pub(super) fn gpu_bytes(&self) -> u64 {
        self.wk.gpu_bytes() + self.wv.gpu_bytes() + (self.qk_weight.len() * size_of::<u16>()) as u64
    }
}

pub(super) struct GpuCompressorWeights {
    pub(super) norm_bf16: CudaSlice<u16>,
    pub(super) norm_f32: Vec<f32>,
    pub(super) wkv: GpuLinearWeight,
    pub(super) wgate: Option<GpuLinearWeight>,
}

impl GpuCompressorWeights {
    pub(super) fn gpu_bytes(&self) -> u64 {
        (self.norm_bf16.len() * size_of::<u16>()) as u64
            + self.wkv.gpu_bytes()
            + self.wgate.as_ref().map_or(0, GpuLinearWeight::gpu_bytes)
    }
}

pub(super) struct GpuIndexerWeights {
    pub(super) owns_k: bool,
    pub(super) wq_b: GpuLinearWeight,
    pub(super) weights_proj: GpuLinearWeight,
    pub(super) wk: Option<GpuLinearWeight>,
    pub(super) k_norm_bf16: Option<CudaSlice<u16>>,
}

impl GpuIndexerWeights {
    pub(super) fn gpu_bytes(&self) -> u64 {
        self.wq_b.gpu_bytes()
            + self.weights_proj.gpu_bytes()
            + self.wk.as_ref().map_or(0, GpuLinearWeight::gpu_bytes)
            + self
                .k_norm_bf16
                .as_ref()
                .map_or(0, |b| (b.len() * size_of::<u16>()) as u64)
    }
}

pub(super) struct GpuAttentionWeights {
    pub(super) attn_sink: CudaSlice<f32>,
    pub(super) wq_a: GpuLinearWeight,
    pub(super) q_norm: CudaSlice<u16>,
    pub(super) wq_b: GpuLinearWeight,
    pub(super) wkv: GpuLinearWeight,
    pub(super) kv_norm: CudaSlice<u16>,
    pub(super) wo_a_groups: Vec<GpuLinearWeight>,
    pub(super) wo_b: GpuLinearWeight,
    pub(super) compressor: Option<GpuCompressorWeights>,
    pub(super) indexer: Option<GpuIndexerWeights>,
}

impl GpuAttentionWeights {
    pub(super) fn gpu_bytes(&self) -> u64 {
        (self.attn_sink.len() * size_of::<f32>()
            + (self.q_norm.len() + self.kv_norm.len()) * size_of::<u16>()) as u64
            + self.wq_a.gpu_bytes()
            + self.wq_b.gpu_bytes()
            + self.wkv.gpu_bytes()
            + self
                .wo_a_groups
                .iter()
                .map(GpuLinearWeight::gpu_bytes)
                .sum::<u64>()
            + self.wo_b.gpu_bytes()
            + self
                .compressor
                .as_ref()
                .map_or(0, GpuCompressorWeights::gpu_bytes)
            + self
                .indexer
                .as_ref()
                .map_or(0, GpuIndexerWeights::gpu_bytes)
    }
}

pub(super) struct GpuMoeWeights {
    pub(super) gate_weight: GpuLinearWeight,
    pub(super) gate_bias: CudaSlice<f32>,
    pub(super) experts_w1: GpuExpertWeight,
    pub(super) experts_w2: GpuExpertWeight,
    pub(super) experts_w3: GpuExpertWeight,
    pub(super) hybrid_cache: Option<Arc<GpuT16ExpertCache>>,
    pub(super) shared_w1: GpuLinearWeight,
    pub(super) shared_w2: GpuLinearWeight,
    pub(super) shared_w3: GpuLinearWeight,
}

#[derive(Clone, Copy)]
pub(super) struct GpuMoeWeightsRef<'a> {
    pub(super) gate_weight: &'a GpuLinearWeight,
    pub(super) gate_bias: &'a CudaSlice<f32>,
    pub(super) experts_w1: &'a GpuExpertWeight,
    pub(super) experts_w2: &'a GpuExpertWeight,
    pub(super) experts_w3: &'a GpuExpertWeight,
    pub(super) shared_w1: &'a GpuLinearWeight,
    pub(super) shared_w2: &'a GpuLinearWeight,
    pub(super) shared_w3: &'a GpuLinearWeight,
}

impl GpuMoeWeights {
    pub(super) const fn as_ref(&self) -> GpuMoeWeightsRef<'_> {
        GpuMoeWeightsRef {
            gate_weight: &self.gate_weight,
            gate_bias: &self.gate_bias,
            experts_w1: &self.experts_w1,
            experts_w2: &self.experts_w2,
            experts_w3: &self.experts_w3,
            shared_w1: &self.shared_w1,
            shared_w2: &self.shared_w2,
            shared_w3: &self.shared_w3,
        }
    }

    pub(super) fn upload(stream: &Arc<CudaStream>, ffn: &Dsv41MoeWeights) -> Result<Self> {
        Self::upload_with_hybrid_slots(stream, ffn, 0, 0, None)
    }

    pub(super) fn upload_with_hybrid_slots(
        stream: &Arc<CudaStream>,
        ffn: &Dsv41MoeWeights,
        d: usize,
        inter: usize,
        hybrid_slots: Option<usize>,
    ) -> Result<Self> {
        let (experts_w1, experts_w2, experts_w3, hybrid_cache) = if let Some(cap_slots) =
            hybrid_slots
            && let Some(host) = build_dsv41_t16_store_in_memory(
                &ffn.experts_w1,
                &ffn.experts_w2,
                &ffn.experts_w3,
                d,
                inter,
            )? {
            let (cache, w1, w2, w3) = build_dsv41_gpu_t16_cache(stream, host, cap_slots, None)?;
            (w1, w2, w3, Some(Arc::new(cache)))
        } else {
            (
                GpuExpertWeight::upload(stream, &ffn.experts_w1)?,
                GpuExpertWeight::upload(stream, &ffn.experts_w2)?,
                GpuExpertWeight::upload(stream, &ffn.experts_w3)?,
                None,
            )
        };
        Ok(Self {
            gate_weight: GpuLinearWeight::upload(stream, &ffn.gate_weight)?,
            gate_bias: stream.clone_htod(&ffn.gate_bias)?,
            experts_w1,
            experts_w2,
            experts_w3,
            hybrid_cache,
            shared_w1: GpuLinearWeight::upload(stream, &ffn.shared_w1)?,
            shared_w2: GpuLinearWeight::upload(stream, &ffn.shared_w2)?,
            shared_w3: GpuLinearWeight::upload(stream, &ffn.shared_w3)?,
        })
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        self.gate_weight.gpu_bytes()
            + (self.gate_bias.len() * size_of::<f32>()) as u64
            + self.experts_w1.gpu_bytes()
            + self.experts_w2.gpu_bytes()
            + self.experts_w3.gpu_bytes()
            + self.shared_w1.gpu_bytes()
            + self.shared_w2.gpu_bytes()
            + self.shared_w3.gpu_bytes()
    }
}

pub(super) struct GpuLayerWeights {
    pub(super) layer_id: usize,
    pub(super) engram: Option<GpuEngramWeights>,
    pub(super) attn_norm: CudaSlice<u16>,
    pub(super) attn: GpuAttentionWeights,
    pub(super) ffn_norm: CudaSlice<u16>,
    pub(super) ffn: GpuMoeWeights,
    pub(super) hc_attn: GpuHcWeights,
    pub(super) hc_ffn: GpuHcWeights,
}

impl GpuLayerWeights {
    pub(super) fn upload_with_hybrid_slots(
        stream: &Arc<CudaStream>,
        cfg: &Dsv41Config,
        lw: &Dsv41LayerWeights,
        hybrid_slots: Option<usize>,
    ) -> Result<Self> {
        let hc = cfg.hc_mult;
        let d = cfg.hidden_size;
        let engram = if let Some(ref eng) = lw.engram {
            let wk = GpuLinearWeight::upload_row_slice(stream, &eng.wkv, 0, hc * d)?;
            let wv = GpuLinearWeight::upload_row_slice(stream, &eng.wkv, hc * d, d)?;
            let qk_prod: Vec<u16> = eng
                .q_weight
                .iter()
                .zip(&eng.k_weight)
                .map(|(&q, &k)| bf16::from_f32(q * k).to_bits())
                .collect();
            Some(GpuEngramWeights {
                layer_hash_index: eng.layer_hash_index,
                table: eng.table.clone(),
                wk,
                wv,
                qk_weight: stream.clone_htod(&qk_prod)?,
                in_dim: eng.wkv.in_dim(),
            })
        } else {
            None
        };

        let wo_a_groups = upload_wo_a_groups(stream, &lw.attn.wo_a, cfg.o_groups, cfg.o_lora_rank)?;

        let compressor = if let Some(ref comp) = lw.attn.compressor {
            Some(GpuCompressorWeights {
                norm_bf16: stream.clone_htod(&f32_slice_to_bf16_bits(&comp.norm))?,
                norm_f32: comp.norm.clone(),
                wkv: GpuLinearWeight::upload(stream, &comp.wkv)?,
                wgate: comp
                    .wgate
                    .as_ref()
                    .map(|wg| GpuLinearWeight::upload(stream, wg))
                    .transpose()?,
            })
        } else {
            None
        };

        let indexer = if let Some(ref idx) = lw.attn.indexer {
            Some(GpuIndexerWeights {
                owns_k: idx.owns_k,
                wq_b: GpuLinearWeight::upload(stream, &idx.wq_b)?,
                weights_proj: GpuLinearWeight::upload(stream, &idx.weights_proj)?,
                wk: idx
                    .wk
                    .as_ref()
                    .map(|w| GpuLinearWeight::upload(stream, w))
                    .transpose()?,
                k_norm_bf16: idx
                    .k_norm
                    .as_ref()
                    .map(|n| stream.clone_htod(&f32_slice_to_bf16_bits(n)))
                    .transpose()?,
            })
        } else {
            None
        };

        let attn = GpuAttentionWeights {
            attn_sink: stream.clone_htod(&lw.attn.attn_sink)?,
            wq_a: GpuLinearWeight::upload(stream, &lw.attn.wq_a)?,
            q_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn.q_norm))?,
            wq_b: GpuLinearWeight::upload(stream, &lw.attn.wq_b)?,
            wkv: GpuLinearWeight::upload(stream, &lw.attn.wkv)?,
            kv_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn.kv_norm))?,
            wo_a_groups,
            wo_b: GpuLinearWeight::upload(stream, &lw.attn.wo_b)?,
            compressor,
            indexer,
        };

        let ffn = GpuMoeWeights::upload_with_hybrid_slots(
            stream,
            &lw.ffn,
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            hybrid_slots,
        )?;
        Ok(Self {
            layer_id: lw.layer_id,
            engram,
            attn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn_norm))?,
            attn,
            ffn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.ffn_norm))?,
            ffn,
            hc_attn: GpuHcWeights::upload(stream, &lw.hc_attn, hc, d)?,
            hc_ffn: GpuHcWeights::upload(stream, &lw.hc_ffn, hc, d)?,
        })
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        self.engram.as_ref().map_or(0, GpuEngramWeights::gpu_bytes)
            + ((self.attn_norm.len() + self.ffn_norm.len()) * size_of::<u16>()) as u64
            + self.attn.gpu_bytes()
            + self.ffn.gpu_bytes()
            + self.hc_attn.gpu_bytes()
            + self.hc_ffn.gpu_bytes()
    }
}

pub(super) fn upload_wo_a_groups(
    stream: &Arc<CudaStream>,
    wo_a: &Dsv41LinearWeight,
    o_groups: usize,
    o_lora_rank: usize,
) -> Result<Vec<GpuLinearWeight>> {
    let mut out = Vec::with_capacity(o_groups);
    for g in 0..o_groups {
        out.push(GpuLinearWeight::upload_row_slice(
            stream,
            wo_a,
            g * o_lora_rank,
            o_lora_rank,
        )?);
    }
    Ok(out)
}

/// Zero-copy HtoD copy of little-endian `u16` bytes directly from an mmap slice when aligned,
/// falling back to a conversion buffer only for unaligned headers.
pub(super) fn htod_u16_le_bytes(stream: &Arc<CudaStream>, bytes: &[u8]) -> Result<CudaSlice<u16>> {
    ensure!(
        bytes.len().is_multiple_of(2),
        "expected even byte length for u16 tensor, got {}",
        bytes.len()
    );
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `u16` has no invalid bit patterns; `align_to` checks alignment & length.
        let (pre, mid, suf) = unsafe { bytes.align_to::<u16>() };
        if pre.is_empty() && suf.is_empty() {
            return Ok(stream.clone_htod(mid)?);
        }
    }
    let vals: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect();
    Ok(stream.clone_htod(&vals)?)
}

/// Zero-copy HtoD copy of little-endian `f32` bytes directly from an mmap slice when aligned.
pub(super) fn htod_f32_le_bytes(stream: &Arc<CudaStream>, bytes: &[u8]) -> Result<CudaSlice<f32>> {
    ensure!(
        bytes.len().is_multiple_of(4),
        "expected multiple-of-4 byte length for f32 tensor, got {}",
        bytes.len()
    );
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `f32` accepts all 32-bit bit patterns; `align_to` checks alignment & length.
        let (pre, mid, suf) = unsafe { bytes.align_to::<f32>() };
        if pre.is_empty() && suf.is_empty() {
            return Ok(stream.clone_htod(mid)?);
        }
    }
    let vals: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    Ok(stream.clone_htod(&vals)?)
}
