//! Metal weight representations, zero-copy `mmap` shard pool (`MetalSlice`), streaming
//! safetensors loader, host-mmap embedding store, and unified-memory accounting.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context as _, Result, bail, ensure};
use half::bf16;
use memmap2::Mmap;

use super::expert_lru::{MetalExpertLruPool, MetalLayerExpertLru};
use super::kernels::Dsv41MetalKernels;
use super::{f32_slice_as_bytes, f32_slice_to_bf16_bits, u16_slice_as_bytes, u32_slice_as_bytes};
use crate::absvq::{
    ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB, MoeMatrixFormat,
    quantize_bf16_slices_to_int8_host,
};
use crate::dsv41::quant_manifest::{Dsv41LayerQuantSpec, Dsv41QuantManifest};
use crate::dsv41::weights::{
    Dsv41HcWeights, Dsv41MoeWeights, SafetensorsShardIndex, TensorLoc, fadvise_shard_random,
};
use crate::dsv41::{
    Dsv41AttentionWeights, Dsv41Config, Dsv41EngramTable, Dsv41ExpertWeight, Dsv41LayerWeights,
    Dsv41LinearWeight, Dsv41MtpLayerWeights,
};
use crate::engram::EngramDiskStore;
use crate::metal::device::{MetalBuffer, MetalCmdEncoder, MetalDevice};

// ---------------------------------------------------------------------------
// Zero-Copy `MetalSlice` & Shard `Mmap` Pool
// ---------------------------------------------------------------------------

/// A typed slice inside a shared [`MetalBuffer`] — either a zero-copy byte range inside an
/// `mmap`'d safetensors shard (`buf.is_mmap_nocopy() == true`) or a dedicated owned Metal buffer.
#[derive(Clone)]
pub struct MetalSlice {
    pub(super) buf: Arc<MetalBuffer>,
    pub(super) offset: u64,
    pub(super) len: usize,
}

impl MetalSlice {
    pub(super) fn owned(buf: MetalBuffer) -> Self {
        let len = buf.len();
        Self {
            buf: Arc::new(buf),
            offset: 0,
            len,
        }
    }

    pub(super) fn from_bytes(dev: &MetalDevice, bytes: &[u8]) -> Result<Self> {
        Ok(Self::owned(dev.buffer_from_bytes(bytes)?))
    }

    pub(super) fn from_u16(dev: &MetalDevice, data: &[u16]) -> Result<Self> {
        Self::from_bytes(dev, u16_slice_as_bytes(data))
    }

    pub(super) fn from_f32(dev: &MetalDevice, data: &[f32]) -> Result<Self> {
        Self::from_bytes(dev, f32_slice_as_bytes(data))
    }

    #[inline]
    pub(super) fn as_binding(&self) -> (&MetalBuffer, u64) {
        (self.buf.as_ref(), self.offset)
    }

    #[inline]
    pub(super) fn subslice(&self, rel_offset: usize, len: usize) -> Self {
        debug_assert!(rel_offset + len <= self.len);
        Self {
            buf: Arc::clone(&self.buf),
            offset: self.offset + rel_offset as u64,
            len,
        }
    }

    /// Returns `(copied_gpu_bytes, mmap_nocopy_bytes)` for memory accounting.
    #[inline]
    pub(super) fn mem_bytes(&self) -> (u64, u64) {
        if self.buf.is_mmap_nocopy() {
            (0, self.len as u64)
        } else {
            (self.len as u64, 0)
        }
    }
}

/// Caches one zero-copy `Mmap`-backed (or zero-disk HTTP-streamed) [`MetalBuffer`] per
/// `.safetensors` shard file so every aligned tensor in the shard binds directly to Apple Silicon
/// Metal with zero byte copies.
pub(super) struct MetalShardPool {
    nocopy_enabled: bool,
    remote: Option<crate::dsv41::remote_shards::RemoteHttpClient>,
    shards: HashMap<PathBuf, Option<Arc<MetalBuffer>>>,
    streamed_shards: usize,
    streamed_bytes: u64,
}

impl MetalShardPool {
    pub(super) fn new_for_dir(nocopy_enabled: bool, dir: &Path) -> Self {
        Self {
            nocopy_enabled,
            remote: crate::dsv41::remote_shards::RemoteHttpClient::from_path(dir),
            shards: HashMap::new(),
            streamed_shards: 0,
            streamed_bytes: 0,
        }
    }

    fn shard_metal_buf(&mut self, dev: &MetalDevice, path: &Path) -> Option<Arc<MetalBuffer>> {
        if let Some(entry) = self.shards.get(path) {
            return entry.clone();
        }
        if let Some(ref client) = self.remote {
            let created = (|| -> Result<Arc<MetalBuffer>> {
                let rel = path
                    .to_str()
                    .ok_or_else(|| anyhow::anyhow!("non-UTF8 remote shard name"))?;
                let len = usize::try_from(client.head_content_length(rel)?)?;
                let mut mbuf = dev.alloc_buffer(len)?;
                let dt = client.stream_full_into(rel, mbuf.as_bytes_mut())?;
                self.streamed_shards += 1;
                self.streamed_bytes += len as u64;
                let gbps = (len as f64 / 1e9) / dt.max(1e-6);
                eprintln!(
                    "[dsv41-http] shard {:2} {rel}: {:.2} GiB in {:.2}s ({gbps:.2} GB/s, total {:.2} GiB wired, 0 B disk)",
                    self.streamed_shards,
                    len as f64 / (1024.0 * 1024.0 * 1024.0),
                    dt,
                    self.streamed_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                );
                Ok(Arc::new(mbuf))
            })()
            .map_err(|e| eprintln!("[dsv41-http] shard stream error for {}: {e:#}", path.display()))
            .ok();
            self.shards.insert(path.to_path_buf(), created.clone());
            return created;
        }
        if !self.nocopy_enabled {
            return None;
        }
        let created = (|| -> Result<Arc<MetalBuffer>> {
            let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
            fadvise_shard_random(&file);
            // SAFETY: checkpoint `.safetensors` shards are immutable while loaded.
            let mmap =
                unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {}", path.display()))?;
            let mbuf = dev.buffer_from_mmap_nocopy(Arc::new(mmap))?;
            Ok(Arc::new(mbuf))
        })()
        .ok();
        self.shards.insert(path.to_path_buf(), created.clone());
        created
    }

    /// Returns a zero-copy [`MetalSlice`] directly inside the shard's `Mmap` `MetalBuffer` when
    /// `nocopy_enabled`, `loc.abs_offset` is a multiple of `align`, and `newBufferWithBytesNoCopy`
    /// succeeded; otherwise reads the tensor bytes into an owned [`MetalBuffer`].
    pub(super) fn slice_or_copy(
        &mut self,
        dev: &MetalDevice,
        reader: &mut SafetensorsShardIndex,
        loc: &TensorLoc,
        align: u64,
    ) -> Result<MetalSlice> {
        // Avoid mmapping an entire multi-GB safetensors shard into Metal address space just to
        // slice a tiny `< 64 KiB` vector (e.g. `norm.weight` co-located with BF16 `head.weight`
        // when `int8_lm_head` is enabled).
        let tiny_unmapped = loc.byte_len < 64 * 1024 && !self.shards.contains_key(&loc.shard_path);
        if !tiny_unmapped
            && align > 0
            && loc.abs_offset.is_multiple_of(align)
            && let Some(buf) = self.shard_metal_buf(dev, &loc.shard_path)
            && (loc.abs_offset as usize)
                .checked_add(loc.byte_len)
                .is_some_and(|end| end <= buf.len())
        {
            return Ok(MetalSlice {
                buf,
                offset: loc.abs_offset,
                len: loc.byte_len,
            });
        }
        let mut bytes = vec![0u8; loc.byte_len];
        reader.read_into(loc, &mut bytes)?;
        MetalSlice::from_bytes(dev, &bytes)
    }

    /// Reads a tensor by name as a zero-copy [`MetalSlice`] when `dtype == expected_dtype` and
    /// aligned to `align`; otherwise falls back to owned copy.
    pub(super) fn load_raw_tensor(
        &mut self,
        dev: &MetalDevice,
        reader: &mut SafetensorsShardIndex,
        name: &str,
        expected_dtype: &str,
        align: u64,
    ) -> Result<(TensorLoc, MetalSlice)> {
        let loc = reader.tensor_loc(name)?;
        ensure!(
            loc.dtype == expected_dtype,
            "tensor `{name}` dtype mismatch: expected {expected_dtype}, got {}",
            loc.dtype
        );
        let slice = self.slice_or_copy(dev, reader, &loc, align)?;
        Ok((loc, slice))
    }

    /// Loads a 1D norm weight as BF16 [`MetalSlice`], zero-copy if already BF16 & aligned.
    pub(super) fn load_bf16_vec(
        &mut self,
        dev: &MetalDevice,
        reader: &mut SafetensorsShardIndex,
        name: &str,
    ) -> Result<MetalSlice> {
        let loc = reader.tensor_loc(name)?;
        if loc.dtype == "BF16" {
            return self.slice_or_copy(dev, reader, &loc, 4);
        }
        let vals = reader.load_f32_vec(name)?;
        let bits = f32_slice_to_bf16_bits(&vals);
        MetalSlice::from_u16(dev, &bits)
    }

    /// Loads a 1D `f32` vector as [`MetalSlice`], zero-copy if already F32 & aligned.
    pub(super) fn load_f32_slice(
        &mut self,
        dev: &MetalDevice,
        reader: &mut SafetensorsShardIndex,
        name: &str,
    ) -> Result<MetalSlice> {
        let loc = reader.tensor_loc(name)?;
        if loc.dtype == "F32" {
            return self.slice_or_copy(dev, reader, &loc, 4);
        }
        let vals = reader.load_f32_vec(name)?;
        MetalSlice::from_f32(dev, &vals)
    }
}

// ---------------------------------------------------------------------------
// Memory Accounting Helper
// ---------------------------------------------------------------------------

#[derive(Default, Clone, Copy)]
pub(super) struct MemAccum {
    pub(super) copied: u64,
    pub(super) mmap: u64,
}

impl MemAccum {
    pub(super) fn add_slice(&mut self, s: &MetalSlice) {
        let (c, m) = s.mem_bytes();
        self.copied += c;
        self.mmap += m;
    }

    pub(super) fn add(&mut self, other: Self) {
        self.copied += other.copied;
        self.mmap += other.mmap;
    }
}

/// Unified-memory residency breakdown for `[dsv41-metal-mem]` diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dsv41MetalMemStats {
    pub stage_start: usize,
    pub stage_end: usize,
    pub gpu_weights_bytes: u64,
    pub mmap_nocopy_bytes: u64,
    pub gpu_drafter_bytes: u64,
    pub kv_cache_bytes: u64,
    pub scratch_bytes: u64,
    pub host_embed_bytes: u64,
    pub embed_mode: &'static str,
    pub engram_lru_bytes: u64,
    pub working_set_limit_bytes: u64,
}

impl Dsv41MetalMemStats {
    /// Total Metal GPU-bound bytes (copied weights + zero-copy mmap weights + drafter + KV + scratch).
    #[must_use]
    pub const fn total_metal_bytes(&self) -> u64 {
        self.gpu_weights_bytes
            + self.mmap_nocopy_bytes
            + self.gpu_drafter_bytes
            + self.kv_cache_bytes
            + self.scratch_bytes
    }

    /// Formats a clean single-line `[dsv41-mem]` breakdown in GiB.
    #[must_use]
    pub fn format_summary(&self) -> String {
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        format!(
            "[dsv41-mem] backend=metal stage=[{}..{}) | weights_copied={:.2} GiB | mmap_nocopy={:.2} GiB | drafter={:.2} GiB | KV={:.3} GiB | scratch={:.3} GiB | embed={:.2} GiB ({}) | working_set_limit={:.1} GiB",
            self.stage_start,
            self.stage_end,
            self.gpu_weights_bytes as f64 / GIB,
            self.mmap_nocopy_bytes as f64 / GIB,
            self.gpu_drafter_bytes as f64 / GIB,
            self.kv_cache_bytes as f64 / GIB,
            self.scratch_bytes as f64 / GIB,
            self.host_embed_bytes as f64 / GIB,
            self.embed_mode,
            self.working_set_limit_bytes as f64 / GIB,
        )
    }
}

// ---------------------------------------------------------------------------
// Weight Structs (Linear, Head, Embed, MoE, Attention, Layer)
// ---------------------------------------------------------------------------

pub(super) enum MetalLinearWeight {
    Bf16 {
        data: MetalSlice,
        out_dim: usize,
        in_dim: usize,
    },
    Fp8B32Ue8m0 {
        weight: MetalSlice,
        scale: MetalSlice,
        out_dim: usize,
        in_dim: usize,
        s_stride: usize,
    },
    Nvfp4 {
        weight: MetalSlice,
        scale: MetalSlice,
        gs2: f32,
        out_dim: usize,
        in_dim: usize,
    },
}

impl MetalLinearWeight {
    pub(super) fn from_host(dev: &MetalDevice, w: &Dsv41LinearWeight) -> Result<Self> {
        match w {
            Dsv41LinearWeight::Bf16 {
                data,
                out_dim,
                in_dim,
            } => Ok(Self::Bf16 {
                data: MetalSlice::from_u16(dev, data)?,
                out_dim: *out_dim,
                in_dim: *in_dim,
            }),
            Dsv41LinearWeight::Fp32 {
                data,
                out_dim,
                in_dim,
            } => {
                let bits = f32_slice_to_bf16_bits(data);
                Ok(Self::Bf16 {
                    data: MetalSlice::from_u16(dev, &bits)?,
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
                weight: MetalSlice::from_bytes(dev, weight)?,
                scale: MetalSlice::from_bytes(dev, scale)?,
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
                weight: MetalSlice::from_bytes(dev, weight)?,
                scale: MetalSlice::from_bytes(dev, scale)?,
                gs2: *gs2,
                out_dim: *out_dim,
                in_dim: *in_dim,
            }),
        }
    }

    pub(super) fn from_reader(
        dev: &MetalDevice,
        pool: &mut MetalShardPool,
        reader: &mut SafetensorsShardIndex,
        prefix: &str,
    ) -> Result<Self> {
        let w_name = format!("{prefix}.weight");
        let loc = reader.tensor_loc(&w_name)?;
        ensure!(
            loc.shape.len() == 2,
            "expected 2D linear `{w_name}`, got {:?}",
            loc.shape
        );
        let out_dim = loc.shape[0];
        let in_dim = loc.shape[1];
        let nvfp4_sc_name = format!("{prefix}.weight_scale");
        let fp8_sc_name = format!("{prefix}.scale");
        let fp8_sc_inv_name = format!("{prefix}.weight_scale_inv");

        if reader.contains(&nvfp4_sc_name) {
            let weight = pool.slice_or_copy(dev, reader, &loc, 4)?;
            let (_, scale) = pool.load_raw_tensor(dev, reader, &nvfp4_sc_name, "F8_E4M3", 4)?;
            let gs2_name = format!("{prefix}.weight_scale_2");
            let gs2 = if reader.contains(&gs2_name) {
                reader.load_f32_vec(&gs2_name)?[0]
            } else {
                1.0
            };
            return Ok(Self::Nvfp4 {
                weight,
                scale,
                gs2,
                out_dim,
                in_dim: in_dim * 2,
            });
        }
        let fp8_scale_key =
            if matches!(loc.dtype.as_str(), "F8_E4M3" | "U8") && reader.contains(&fp8_sc_name) {
                Some(fp8_sc_name.as_str())
            } else if reader.contains(&fp8_sc_inv_name) {
                Some(fp8_sc_inv_name.as_str())
            } else {
                None
            };
        if let Some(sc_name) = fp8_scale_key {
            let weight = pool.slice_or_copy(dev, reader, &loc, 4)?;
            let sc_loc = reader.tensor_loc(sc_name)?;
            let scale = pool.slice_or_copy(dev, reader, &sc_loc, 4)?;
            return Ok(Self::Fp8B32Ue8m0 {
                weight,
                scale,
                out_dim,
                in_dim,
                s_stride: in_dim.div_ceil(32),
            });
        }
        if loc.dtype == "BF16" {
            let data = pool.slice_or_copy(dev, reader, &loc, 8)?;
            return Ok(Self::Bf16 {
                data,
                out_dim,
                in_dim,
            });
        }
        // Fallback (e.g. F32 / F16) -> convert via `load_linear`.
        let host = reader.load_linear(prefix)?;
        Self::from_host(dev, &host)
    }

    pub(super) fn from_host_row_slice(
        dev: &MetalDevice,
        w: &Dsv41LinearWeight,
        row_start: usize,
        row_len: usize,
    ) -> Result<Self> {
        let in_dim = w.in_dim();
        ensure!(row_start + row_len <= w.out_dim());
        match w {
            Dsv41LinearWeight::Bf16 { data, .. } => Ok(Self::Bf16 {
                data: MetalSlice::from_u16(
                    dev,
                    &data[row_start * in_dim..(row_start + row_len) * in_dim],
                )?,
                out_dim: row_len,
                in_dim,
            }),
            Dsv41LinearWeight::Fp32 { data, .. } => {
                let bits = f32_slice_to_bf16_bits(
                    &data[row_start * in_dim..(row_start + row_len) * in_dim],
                );
                Ok(Self::Bf16 {
                    data: MetalSlice::from_u16(dev, &bits)?,
                    out_dim: row_len,
                    in_dim,
                })
            }
            Dsv41LinearWeight::Fp8B32Ue8m0 { weight, scale, .. } => {
                let s_stride = in_dim.div_ceil(32);
                if row_start.is_multiple_of(32) {
                    let w_sl = &weight[row_start * in_dim..(row_start + row_len) * in_dim];
                    let sb0 = row_start / 32;
                    let sb_len = row_len.div_ceil(32);
                    let s_sl = &scale[sb0 * s_stride..(sb0 + sb_len) * s_stride];
                    Ok(Self::Fp8B32Ue8m0 {
                        weight: MetalSlice::from_bytes(dev, w_sl)?,
                        scale: MetalSlice::from_bytes(dev, s_sl)?,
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
                        data: MetalSlice::from_u16(dev, &bf16_rows)?,
                        out_dim: row_len,
                        in_dim,
                    })
                }
            }
            Dsv41LinearWeight::Nvfp4 {
                weight, scale, gs2, ..
            } => {
                let ws = in_dim / 2;
                let ss = in_dim / 16;
                Ok(Self::Nvfp4 {
                    weight: MetalSlice::from_bytes(
                        dev,
                        &weight[row_start * ws..(row_start + row_len) * ws],
                    )?,
                    scale: MetalSlice::from_bytes(
                        dev,
                        &scale[row_start * ss..(row_start + row_len) * ss],
                    )?,
                    gs2: *gs2,
                    out_dim: row_len,
                    in_dim,
                })
            }
        }
    }

    pub(super) fn slice_rows(&self, row_start: usize, row_len: usize) -> Option<Self> {
        match self {
            Self::Bf16 { data, in_dim, .. } => {
                let off = row_start * in_dim * 2;
                let len = row_len * in_dim * 2;
                if (data.offset + off as u64).is_multiple_of(8) {
                    Some(Self::Bf16 {
                        data: data.subslice(off, len),
                        out_dim: row_len,
                        in_dim: *in_dim,
                    })
                } else {
                    None
                }
            }
            Self::Fp8B32Ue8m0 {
                weight,
                scale,
                in_dim,
                s_stride,
                ..
            } => {
                if !row_start.is_multiple_of(32) {
                    return None;
                }
                let w_off = row_start * in_dim;
                let w_len = row_len * in_dim;
                let sb0 = row_start / 32;
                let scale_blocks = row_len.div_ceil(32);
                let s_off = sb0 * s_stride;
                let scale_bytes = scale_blocks * s_stride;
                if (weight.offset + w_off as u64).is_multiple_of(4)
                    && (scale.offset + s_off as u64).is_multiple_of(4)
                {
                    Some(Self::Fp8B32Ue8m0 {
                        weight: weight.subslice(w_off, w_len),
                        scale: scale.subslice(s_off, scale_bytes),
                        out_dim: row_len,
                        in_dim: *in_dim,
                        s_stride: *s_stride,
                    })
                } else {
                    None
                }
            }
            Self::Nvfp4 {
                weight,
                scale,
                gs2,
                in_dim,
                ..
            } => {
                let ws = in_dim / 2;
                let ss = in_dim / 16;
                let w_off = row_start * ws;
                let s_off = row_start * ss;
                if (weight.offset + w_off as u64).is_multiple_of(4)
                    && (scale.offset + s_off as u64).is_multiple_of(4)
                {
                    Some(Self::Nvfp4 {
                        weight: weight.subslice(w_off, row_len * ws),
                        scale: scale.subslice(s_off, row_len * ss),
                        gs2: *gs2,
                        out_dim: row_len,
                        in_dim: *in_dim,
                    })
                } else {
                    None
                }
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

    pub(super) fn mem_accum(&self) -> MemAccum {
        let mut m = MemAccum::default();
        match self {
            Self::Bf16 { data, .. } => m.add_slice(data),
            Self::Fp8B32Ue8m0 { weight, scale, .. } | Self::Nvfp4 { weight, scale, .. } => {
                m.add_slice(weight);
                m.add_slice(scale);
            }
        }
        m
    }
}

pub(super) struct MetalWoAWeight {
    pub(super) full: MetalLinearWeight,
    /// Only populated for `Nvfp4` fallback (FP8/BF16 use single-dispatch `full`).
    pub(super) nvfp4_groups: Vec<MetalLinearWeight>,
}

impl MetalWoAWeight {
    pub(super) fn from_host(
        dev: &MetalDevice,
        wo_a: &Dsv41LinearWeight,
        o_groups: usize,
        o_rank: usize,
    ) -> Result<Self> {
        let full = MetalLinearWeight::from_host(dev, wo_a)?;
        let nvfp4_groups = if matches!(full, MetalLinearWeight::Nvfp4 { .. }) {
            let mut out = Vec::with_capacity(o_groups);
            for g in 0..o_groups {
                if let Some(sub) = full.slice_rows(g * o_rank, o_rank) {
                    out.push(sub);
                } else {
                    out.push(MetalLinearWeight::from_host_row_slice(
                        dev,
                        wo_a,
                        g * o_rank,
                        o_rank,
                    )?);
                }
            }
            out
        } else {
            Vec::new()
        };
        Ok(Self { full, nvfp4_groups })
    }

    pub(super) fn from_reader(
        dev: &MetalDevice,
        pool: &mut MetalShardPool,
        reader: &mut SafetensorsShardIndex,
        prefix: &str,
        o_groups: usize,
        o_rank: usize,
    ) -> Result<Self> {
        let full = MetalLinearWeight::from_reader(dev, pool, reader, prefix)?;
        let nvfp4_groups = if matches!(full, MetalLinearWeight::Nvfp4 { .. }) {
            let mut sliced = Vec::with_capacity(o_groups);
            let mut all_ok = true;
            for g in 0..o_groups {
                if let Some(sub) = full.slice_rows(g * o_rank, o_rank) {
                    sliced.push(sub);
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                sliced
            } else {
                let host = reader.load_linear(prefix)?;
                let mut out = Vec::with_capacity(o_groups);
                for g in 0..o_groups {
                    out.push(MetalLinearWeight::from_host_row_slice(
                        dev,
                        &host,
                        g * o_rank,
                        o_rank,
                    )?);
                }
                out
            }
        } else {
            Vec::new()
        };
        Ok(Self { full, nvfp4_groups })
    }

    pub(super) fn mem_accum(&self) -> MemAccum {
        self.full.mem_accum()
    }
}

fn linear_to_bf16_bytes(w: &Dsv41LinearWeight) -> Vec<u8> {
    match w {
        Dsv41LinearWeight::Bf16 { data, .. } => u16_slice_as_bytes(data).to_vec(),
        Dsv41LinearWeight::Fp32 { data, .. } => {
            u16_slice_as_bytes(&f32_slice_to_bf16_bits(data)).to_vec()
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
            let ws = in_dim / 2;
            let ss = in_dim / 16;
            let mut row_f32 = vec![0.0_f32; *in_dim];
            let mut out = Vec::with_capacity(out_dim * in_dim * 2);
            for r in 0..*out_dim {
                crate::absvq::dequant_nvfp4_row(
                    &weight[r * ws..(r + 1) * ws],
                    &scale[r * ss..(r + 1) * ss],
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

fn linear_to_bf16_vec(w: &Dsv41LinearWeight) -> Vec<u16> {
    let bytes = linear_to_bf16_bytes(w);
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

pub(super) enum MetalHeadWeight {
    Linear(MetalLinearWeight),
    Int8Rowwise {
        weight: MetalSlice,
        scale: MetalSlice,
        out_dim: usize,
        in_dim: usize,
    },
}

impl MetalHeadWeight {
    pub(super) fn from_host(
        dev: &MetalDevice,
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
                weight: MetalSlice::from_bytes(dev, &q_u8)?,
                scale: MetalSlice::from_f32(dev, &s_f32)?,
                out_dim,
                in_dim,
            })
        } else {
            Ok(Self::Linear(MetalLinearWeight::from_host(dev, w)?))
        }
    }

    pub(super) fn from_reader(
        dev: &MetalDevice,
        pool: &mut MetalShardPool,
        reader: &mut SafetensorsShardIndex,
        prefix: &str,
        int8_lm_head: bool,
    ) -> Result<Self> {
        let is_native_nvfp4 = reader.contains(&format!("{prefix}.weight_scale"));
        if !int8_lm_head || is_native_nvfp4 {
            return Ok(Self::Linear(MetalLinearWeight::from_reader(
                dev, pool, reader, prefix,
            )?));
        }
        let w_name = format!("{prefix}.weight");
        let loc = reader.tensor_loc(&w_name)?;
        if loc.dtype == "BF16" && loc.shape.len() == 2 {
            let out_dim = loc.shape[0];
            let in_dim = loc.shape[1];
            let (_, bf16_bytes) = reader.read_bytes(&w_name)?;
            let (q_u8, s_f32) =
                quantize_bf16_slices_to_int8_host(&[(&bf16_bytes, out_dim)], in_dim);
            return Ok(Self::Int8Rowwise {
                weight: MetalSlice::from_bytes(dev, &q_u8)?,
                scale: MetalSlice::from_f32(dev, &s_f32)?,
                out_dim,
                in_dim,
            });
        }
        let host = reader.load_linear(prefix)?;
        Self::from_host(dev, &host, true)
    }

    pub(super) fn mem_accum(&self) -> MemAccum {
        let mut m = MemAccum::default();
        match self {
            Self::Linear(l) => m.add(l.mem_accum()),
            Self::Int8Rowwise { weight, scale, .. } => {
                m.add_slice(weight);
                m.add_slice(scale);
            }
        }
        m
    }
}

/// Token embedding storage on Apple Silicon unified memory.
pub enum Dsv41MetalEmbedStore {
    /// Full `[vocab_size, hidden_size]` BF16 table bound as a [`MetalSlice`] (zero-copy mmap or
    /// owned Metal buffer).
    Gpu {
        table: MetalSlice,
        vocab_size: usize,
        hidden_size: usize,
    },
    /// Zero-copy read-only `Mmap` over `embed.weight` BF16 on host.
    HostMmap {
        _file: File,
        mmap: Mmap,
        data_offset: usize,
        vocab_size: usize,
        hidden_size: usize,
    },
    /// Zero-copy read-only `Mmap` over `embed.weight` `I8` + per-row `F32` `embed.scale` on host
    /// (`-0.61 GiB` disk/page-cache vs BF16, `39.99 dB` lossless).
    HostMmapInt8 {
        _file: File,
        mmap: Mmap,
        data_offset: usize,
        scales: Vec<f32>,
        vocab_size: usize,
        hidden_size: usize,
    },
    /// In-memory host `I8` + per-row `F32` scale table (for zero-disk remote streaming).
    HostVecInt8 {
        data: Vec<i8>,
        scales: Vec<f32>,
        vocab_size: usize,
        hidden_size: usize,
    },
    /// In-memory host BF16 table (for synthetic tests or non-BF16 embed checkpoints).
    HostVec {
        data: Vec<u16>,
        vocab_size: usize,
        hidden_size: usize,
    },
}

impl Dsv41MetalEmbedStore {
    pub(super) fn from_linear(
        dev: &MetalDevice,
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
            let bits = linear_to_bf16_vec(w);
            Ok(Self::Gpu {
                table: MetalSlice::from_u16(dev, &bits)?,
                vocab_size,
                hidden_size,
            })
        }
    }

    pub(super) fn from_reader(
        dev: &MetalDevice,
        pool: &mut MetalShardPool,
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
            if let Ok(w_loc) = reader.tensor_loc(&w_name)
                && w_loc.dtype == "I8"
                && reader.contains(&s_name)
            {
                let (_, raw) = reader.read_bytes(&w_name)?;
                let scales = reader.load_f32_vec(&s_name)?;
                let data: Vec<i8> = raw.into_iter().map(u8::cast_signed).collect();
                return Ok(Self::HostVecInt8 {
                    data,
                    scales,
                    vocab_size: w_loc.shape[0],
                    hidden_size: w_loc.shape[1],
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
            let table = if loc.dtype == "BF16" {
                pool.slice_or_copy(dev, reader, &loc, 4)?
            } else {
                let host = reader.load_linear(prefix)?;
                MetalSlice::from_u16(dev, &linear_to_bf16_vec(&host))?
            };
            Ok(Self::Gpu {
                table,
                vocab_size,
                hidden_size,
            })
        }
    }

    pub(super) fn mem_accum(&self) -> MemAccum {
        let mut m = MemAccum::default();
        if let Self::Gpu { table, .. } = self {
            m.add_slice(table);
        }
        m
    }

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
            }
            | Self::HostVecInt8 {
                vocab_size,
                hidden_size,
                ..
            } => (*vocab_size * (*hidden_size + size_of::<f32>())) as u64,
        }
    }

    #[must_use]
    pub const fn mode_label(&self) -> &'static str {
        match self {
            Self::Gpu { .. } => "metal",
            Self::HostMmap { .. } => "host-mmap",
            Self::HostMmapInt8 { .. } => "host-mmap-i8",
            Self::HostVecInt8 { .. } => "host-vec-i8",
            Self::HostVec { .. } => "host-vec",
        }
    }

    fn gather_host_rows_into(
        &self,
        tokens: &[u32],
        hidden_size: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        let row_bytes = hidden_size * size_of::<u16>();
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
                for (i, &tok) in tokens.iter().enumerate() {
                    let row = tok as usize;
                    ensure!(
                        row < *vocab_size,
                        "embed token id {row} out of bounds (vocab_size={vocab_size})"
                    );
                    let off = *data_offset + row * row_bytes;
                    dst[i * row_bytes..(i + 1) * row_bytes]
                        .copy_from_slice(&mmap[off..off + row_bytes]);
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
                for (i, &tok) in tokens.iter().enumerate() {
                    let row = tok as usize;
                    ensure!(
                        row < *vocab_size,
                        "embed token id {row} out of bounds (vocab_size={vocab_size})"
                    );
                    let sc = scales[row];
                    let off = *data_offset + row * hidden_size;
                    let src_row = &mmap[off..off + hidden_size];
                    let dst_row = &mut dst[i * row_bytes..(i + 1) * row_bytes];
                    for (j, &b) in src_row.iter().enumerate() {
                        let bits = bf16::from_f32(f32::from(b.cast_signed()) * sc).to_bits();
                        dst_row[j * 2..j * 2 + 2].copy_from_slice(&bits.to_le_bytes());
                    }
                }
            }
            Self::HostVecInt8 {
                data,
                scales,
                vocab_size,
                hidden_size: d,
            } => {
                ensure!(
                    *d == hidden_size,
                    "embed hidden_size ({d}) != expected ({hidden_size})"
                );
                for (i, &tok) in tokens.iter().enumerate() {
                    let row = tok as usize;
                    ensure!(
                        row < *vocab_size,
                        "embed token id {row} out of bounds (vocab_size={vocab_size})"
                    );
                    let sc = scales[row];
                    let src_row = &data[row * hidden_size..(row + 1) * hidden_size];
                    let dst_row = &mut dst[i * row_bytes..(i + 1) * row_bytes];
                    for (j, &q) in src_row.iter().enumerate() {
                        let bits = bf16::from_f32(f32::from(q) * sc).to_bits();
                        dst_row[j * 2..j * 2 + 2].copy_from_slice(&bits.to_le_bytes());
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
                for (i, &tok) in tokens.iter().enumerate() {
                    let row = tok as usize;
                    ensure!(
                        row < *vocab_size,
                        "embed token id {row} out of bounds (vocab_size={vocab_size})"
                    );
                    let src_bytes =
                        u16_slice_as_bytes(&data[row * hidden_size..(row + 1) * hidden_size]);
                    dst[i * row_bytes..(i + 1) * row_bytes].copy_from_slice(src_bytes);
                }
            }
            Self::Gpu { .. } => bail!("gather_host_rows_into called on GPU embed store"),
        }
        Ok(())
    }

    /// Populates `tok_ids_buf` (for `Gpu`) or `row_scratch_buf` (for `HostMmap`/`HostVec`) on CPU
    /// BEFORE opening the `MetalCmdEncoder` so encoding needs zero CPU stalls!
    pub(super) fn prepare_host_inputs(
        &self,
        tokens: &[u32],
        tok_ids_buf: &mut MetalBuffer,
        row_scratch_buf: &mut MetalBuffer,
        dim: usize,
    ) -> Result<()> {
        match self {
            Self::Gpu { .. } => {
                let bytes = u32_slice_as_bytes(tokens);
                tok_ids_buf.as_bytes_mut()[..bytes.len()].copy_from_slice(bytes);
                Ok(())
            }
            Self::HostMmap { .. }
            | Self::HostMmapInt8 { .. }
            | Self::HostVecInt8 { .. }
            | Self::HostVec { .. } => {
                let nbytes = tokens.len() * dim * size_of::<u16>();
                self.gather_host_rows_into(
                    tokens,
                    dim,
                    &mut row_scratch_buf.as_bytes_mut()[..nbytes],
                )
            }
        }
    }

    /// Encodes embedding gather + `hc_mult` stream expansion into `dst_h` inside `cmd`.
    #[expect(clippy::too_many_arguments, reason = "shared embed dispatch helper")]
    pub(super) fn encode_gather_expand(
        &self,
        kernels: &Dsv41MetalKernels,
        cmd: &mut MetalCmdEncoder,
        n_toks: usize,
        tok_ids_buf: &MetalBuffer,
        row_scratch_buf: &MetalBuffer,
        dst_h: &MetalBuffer,
        hc_mult: usize,
        dim: usize,
    ) {
        match self {
            Self::Gpu { table, .. } => {
                kernels.glue.embed_gather_expand_bf16(
                    cmd,
                    table.as_binding(),
                    (tok_ids_buf, 0),
                    (dst_h, 0),
                    n_toks,
                    hc_mult,
                    dim,
                );
            }
            Self::HostMmap { .. }
            | Self::HostMmapInt8 { .. }
            | Self::HostVecInt8 { .. }
            | Self::HostVec { .. } => {
                if hc_mult == 1 {
                    cmd.copy_buffer(
                        row_scratch_buf,
                        0,
                        dst_h,
                        0,
                        (n_toks * dim * size_of::<u16>()) as u64,
                    );
                } else {
                    kernels.glue.expand_hc_bf16(
                        cmd,
                        (row_scratch_buf, 0),
                        (dst_h, 0),
                        n_toks,
                        hc_mult,
                        dim,
                    );
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AbsVqKind {
    D4_256,
    D8_4096,
    D8_256,
    D8_16,
}

#[expect(
    clippy::struct_field_names,
    reason = "matches universal AbsVQ codebook naming (cb_4d256, cb_4096, cb_8d256, cb_8d16)"
)]
pub(super) struct MetalAbsVqCodebooks {
    pub(super) cb_4d256: MetalBuffer,
    pub(super) cb_4096: MetalBuffer,
    pub(super) cb_8d256: MetalBuffer,
    pub(super) cb_8d16: MetalBuffer,
}

impl MetalAbsVqCodebooks {
    pub(super) fn new(dev: &MetalDevice) -> Result<Self> {
        Ok(Self {
            cb_4d256: dev.buffer_from_bytes(ABSVQ_4D256_CB)?,
            cb_4096: dev.buffer_from_bytes(ABSVQ_4096_CB)?,
            cb_8d256: dev.buffer_from_bytes(ABSVQ_8D256_CB)?,
            cb_8d16: dev.buffer_from_bytes(ABSVQ_8D16_CB)?,
        })
    }
}

pub(super) enum MetalExpertWeight {
    Bf16 {
        data: MetalSlice,
    },
    Nvfp4Pe {
        weight: MetalSlice,
        scale: MetalSlice,
        gs2: MetalSlice,
    },
    Mxfp4 {
        weight: MetalSlice,
        scale: MetalSlice,
    },
    AbsVq {
        kind: AbsVqKind,
        codes: MetalSlice,
        scales: MetalSlice,
        group_shift: u32,
    },
    QtipV2 {
        k_bits: u32,
        codes: MetalSlice,
        scales: MetalSlice,
        group_shift: u32,
    },
    T16 {
        k_bits: u32,
        codes: MetalSlice,
        scales: MetalSlice,
        group_shift: u32,
    },
}

impl MetalExpertWeight {
    #[expect(
        clippy::too_many_lines,
        reason = "uploads all 19 Dsv41ExpertWeight variants to Metal buffers"
    )]
    pub(super) fn from_host(dev: &MetalDevice, w: &Dsv41ExpertWeight) -> Result<Self> {
        match w {
            Dsv41ExpertWeight::Bf16 { data, .. } => Ok(Self::Bf16 {
                data: MetalSlice::from_u16(dev, data)?,
            }),
            Dsv41ExpertWeight::Nvfp4 {
                weight,
                weight_scale,
                weight_scale_2,
                ..
            } => Ok(Self::Nvfp4Pe {
                weight: MetalSlice::from_bytes(dev, weight)?,
                scale: MetalSlice::from_bytes(dev, weight_scale)?,
                gs2: MetalSlice::from_f32(dev, weight_scale_2)?,
            }),
            Dsv41ExpertWeight::Mxfp4 { weight, scale, .. } => Ok(Self::Mxfp4 {
                weight: MetalSlice::from_bytes(dev, weight)?,
                scale: MetalSlice::from_bytes(dev, scale)?,
            }),
            Dsv41ExpertWeight::AbsVq4d256 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::AbsVq {
                kind: AbsVqKind::D4_256,
                codes: MetalSlice::from_bytes(dev, codes)?,
                scales: MetalSlice::from_u16(dev, scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::AbsVq4096 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::AbsVq {
                kind: AbsVqKind::D8_4096,
                codes: MetalSlice::from_bytes(dev, codes)?,
                scales: MetalSlice::from_u16(dev, scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::AbsVq8d256 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::AbsVq {
                kind: AbsVqKind::D8_256,
                codes: MetalSlice::from_bytes(dev, codes)?,
                scales: MetalSlice::from_u16(dev, scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::AbsVq8d16 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::AbsVq {
                kind: AbsVqKind::D8_16,
                codes: MetalSlice::from_bytes(dev, codes)?,
                scales: MetalSlice::from_u16(dev, scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::QtipV2K3 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::QtipV2 {
                k_bits: 3,
                codes: MetalSlice::from_bytes(dev, codes)?,
                scales: MetalSlice::from_u16(dev, scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::QtipV2K4 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::QtipV2 {
                k_bits: 4,
                codes: MetalSlice::from_bytes(dev, codes)?,
                scales: MetalSlice::from_u16(dev, scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::QtipV2K5 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::QtipV2 {
                k_bits: 5,
                codes: MetalSlice::from_bytes(dev, codes)?,
                scales: MetalSlice::from_u16(dev, scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::QtipV2K6 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::QtipV2 {
                k_bits: 6,
                codes: MetalSlice::from_bytes(dev, codes)?,
                scales: MetalSlice::from_u16(dev, scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::QtipV2K7 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::QtipV2 {
                k_bits: 7,
                codes: MetalSlice::from_bytes(dev, codes)?,
                scales: MetalSlice::from_u16(dev, scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::T16K2 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::T16 {
                k_bits: 2,
                codes: MetalSlice::from_bytes(dev, codes)?,
                scales: MetalSlice::from_u16(dev, scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::T16K3 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::T16 {
                k_bits: 3,
                codes: MetalSlice::from_bytes(dev, codes)?,
                scales: MetalSlice::from_u16(dev, scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::T16K4 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::T16 {
                k_bits: 4,
                codes: MetalSlice::from_bytes(dev, codes)?,
                scales: MetalSlice::from_u16(dev, scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::T16K5 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::T16 {
                k_bits: 5,
                codes: MetalSlice::from_bytes(dev, codes)?,
                scales: MetalSlice::from_u16(dev, scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::T16K6 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::T16 {
                k_bits: 6,
                codes: MetalSlice::from_bytes(dev, codes)?,
                scales: MetalSlice::from_u16(dev, scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::T16K7 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::T16 {
                k_bits: 7,
                codes: MetalSlice::from_bytes(dev, codes)?,
                scales: MetalSlice::from_u16(dev, scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::T16K8 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::T16 {
                k_bits: 8,
                codes: MetalSlice::from_bytes(dev, codes)?,
                scales: MetalSlice::from_u16(dev, scales)?,
                group_shift: *group_shift,
            }),
        }
    }

    pub(super) fn load_packed_slab_from_reader(
        dev: &MetalDevice,
        pool: &mut MetalShardPool,
        reader: &mut SafetensorsShardIndex,
        prefix: &str,
        proj: &str,
        fmt: MoeMatrixFormat,
        group_shift: u32,
    ) -> Result<Self> {
        let base = format!("{prefix}.experts.{proj}");
        match fmt {
            MoeMatrixFormat::T16K2
            | MoeMatrixFormat::T16K3
            | MoeMatrixFormat::T16K4
            | MoeMatrixFormat::T16K5
            | MoeMatrixFormat::T16K6
            | MoeMatrixFormat::T16K7
            | MoeMatrixFormat::T16K8 => {
                let k_bits = match fmt {
                    MoeMatrixFormat::T16K2 => 2,
                    MoeMatrixFormat::T16K3 => 3,
                    MoeMatrixFormat::T16K4 => 4,
                    MoeMatrixFormat::T16K5 => 5,
                    MoeMatrixFormat::T16K6 => 6,
                    MoeMatrixFormat::T16K7 => 7,
                    MoeMatrixFormat::T16K8 => 8,
                    _ => unreachable!(),
                };
                let w_loc = reader.tensor_loc(&format!("{base}.weight"))?;
                let s_loc = reader.tensor_loc(&format!("{base}.scale"))?;
                let is_ue4m4 = s_loc.dtype == "U8";
                let codes = pool.slice_or_copy(dev, reader, &w_loc, 4)?;
                let scales =
                    pool.slice_or_copy(dev, reader, &s_loc, if is_ue4m4 { 1 } else { 2 })?;
                let group_shift_flags = if is_ue4m4 {
                    group_shift | siphon_kernels::T16_SCALE_UE4M4_FLAG
                } else {
                    group_shift
                };
                Ok(Self::T16 {
                    k_bits,
                    codes,
                    scales,
                    group_shift: group_shift_flags,
                })
            }
            MoeMatrixFormat::QtipV2K3
            | MoeMatrixFormat::QtipV2K4
            | MoeMatrixFormat::QtipV2K5
            | MoeMatrixFormat::QtipV2K6
            | MoeMatrixFormat::QtipV2K7 => {
                let k_bits = match fmt {
                    MoeMatrixFormat::QtipV2K3 => 3,
                    MoeMatrixFormat::QtipV2K4 => 4,
                    MoeMatrixFormat::QtipV2K5 => 5,
                    MoeMatrixFormat::QtipV2K6 => 6,
                    MoeMatrixFormat::QtipV2K7 => 7,
                    _ => unreachable!(),
                };
                let w_loc = reader.tensor_loc(&format!("{base}.weight"))?;
                let s_loc = reader.tensor_loc(&format!("{base}.scale"))?;
                let codes = pool.slice_or_copy(dev, reader, &w_loc, 4)?;
                let scales = pool.slice_or_copy(dev, reader, &s_loc, 2)?;
                Ok(Self::QtipV2 {
                    k_bits,
                    codes,
                    scales,
                    group_shift,
                })
            }
            MoeMatrixFormat::AbsVq4d256
            | MoeMatrixFormat::AbsVq4096
            | MoeMatrixFormat::AbsVq8d256
            | MoeMatrixFormat::AbsVq8d16 => {
                let kind = match fmt {
                    MoeMatrixFormat::AbsVq4d256 => AbsVqKind::D4_256,
                    MoeMatrixFormat::AbsVq4096 => AbsVqKind::D8_4096,
                    MoeMatrixFormat::AbsVq8d256 => AbsVqKind::D8_256,
                    MoeMatrixFormat::AbsVq8d16 => AbsVqKind::D8_16,
                    _ => unreachable!(),
                };
                let w_loc = reader.tensor_loc(&format!("{base}.weight"))?;
                let s_loc = reader.tensor_loc(&format!("{base}.scale"))?;
                let codes = pool.slice_or_copy(dev, reader, &w_loc, 4)?;
                let scales = pool.slice_or_copy(dev, reader, &s_loc, 2)?;
                Ok(Self::AbsVq {
                    kind,
                    codes,
                    scales,
                    group_shift,
                })
            }
            MoeMatrixFormat::Nvfp4 => {
                let w_loc = reader.tensor_loc(&format!("{base}.weight"))?;
                let s_loc = reader.tensor_loc(&format!("{base}.weight_scale"))?;
                let gs2 = pool.load_f32_slice(dev, reader, &format!("{base}.weight_scale_2"))?;
                Ok(Self::Nvfp4Pe {
                    weight: pool.slice_or_copy(dev, reader, &w_loc, 4)?,
                    scale: pool.slice_or_copy(dev, reader, &s_loc, 4)?,
                    gs2,
                })
            }
            MoeMatrixFormat::Mxfp4 => bail!("unsupported packed slab MXFP4 for `{base}`"),
        }
    }

    pub(super) fn mem_accum(&self) -> MemAccum {
        let mut m = MemAccum::default();
        match self {
            Self::Bf16 { data } => m.add_slice(data),
            Self::Nvfp4Pe { weight, scale, gs2 } => {
                m.add_slice(weight);
                m.add_slice(scale);
                m.add_slice(gs2);
            }
            Self::Mxfp4 { weight, scale } => {
                m.add_slice(weight);
                m.add_slice(scale);
            }
            Self::AbsVq { codes, scales, .. }
            | Self::QtipV2 { codes, scales, .. }
            | Self::T16 { codes, scales, .. } => {
                m.add_slice(codes);
                m.add_slice(scales);
            }
        }
        m
    }
}

pub(super) struct MetalHcWeights {
    pub(super) fn_w_bf16: MetalLinearWeight,
    pub(super) scale: MetalSlice,
    pub(super) base: MetalSlice,
}

impl MetalHcWeights {
    pub(super) fn from_host(
        dev: &MetalDevice,
        w: &Dsv41HcWeights,
        hc: usize,
        d: usize,
    ) -> Result<Self> {
        let mix_hc = (2 + hc) * hc;
        let hc_dim = hc * d;
        ensure!(w.fn_w.len() == mix_hc * hc_dim);
        let bits = f32_slice_to_bf16_bits(&w.fn_w);
        Ok(Self {
            fn_w_bf16: MetalLinearWeight::Bf16 {
                data: MetalSlice::from_u16(dev, &bits)?,
                out_dim: mix_hc,
                in_dim: hc_dim,
            },
            scale: MetalSlice::from_f32(dev, &w.scale)?,
            base: MetalSlice::from_f32(dev, &w.base)?,
        })
    }

    pub(super) fn from_reader(
        dev: &MetalDevice,
        reader: &mut SafetensorsShardIndex,
        prefix: &str,
        hc: usize,
        d: usize,
    ) -> Result<Self> {
        let host = reader.load_hc(prefix)?;
        Self::from_host(dev, &host, hc, d)
    }

    pub(super) fn mem_accum(&self) -> MemAccum {
        let mut m = self.fn_w_bf16.mem_accum();
        m.add_slice(&self.scale);
        m.add_slice(&self.base);
        m
    }
}

pub(super) struct MetalMoeWeights {
    pub(super) gate_weight: MetalLinearWeight,
    pub(super) gate_bias: MetalSlice,
    pub(super) experts_w1: MetalExpertWeight,
    pub(super) experts_w2: MetalExpertWeight,
    pub(super) experts_w3: MetalExpertWeight,
    pub(super) shared_w1: MetalLinearWeight,
    pub(super) shared_w2: MetalLinearWeight,
    pub(super) shared_w3: MetalLinearWeight,
    pub(super) expert_lru: Option<Arc<MetalLayerExpertLru>>,
}

impl MetalMoeWeights {
    pub(super) fn from_host(
        dev: &MetalDevice,
        moe: &Dsv41MoeWeights,
        lru_cfg: Option<(usize, usize, Arc<MetalExpertLruPool>, usize, bool)>,
    ) -> Result<Self> {
        let (expert_lru, experts_w1, experts_w2, experts_w3) =
            if let Some((layer_id, n_experts, pool, n_slots, prefetch)) = lru_cfg
                && n_slots < n_experts
            {
                let (lru, w1, w2, w3) = MetalLayerExpertLru::from_host_weights(
                    dev,
                    pool,
                    layer_id,
                    n_experts,
                    n_slots,
                    &moe.experts_w1,
                    &moe.experts_w2,
                    &moe.experts_w3,
                    prefetch,
                )?;
                (Some(lru), w1, w2, w3)
            } else {
                (
                    None,
                    MetalExpertWeight::from_host(dev, &moe.experts_w1)?,
                    MetalExpertWeight::from_host(dev, &moe.experts_w2)?,
                    MetalExpertWeight::from_host(dev, &moe.experts_w3)?,
                )
            };
        Ok(Self {
            gate_weight: MetalLinearWeight::from_host(dev, &moe.gate_weight)?,
            gate_bias: MetalSlice::from_f32(dev, &moe.gate_bias)?,
            experts_w1,
            experts_w2,
            experts_w3,
            shared_w1: MetalLinearWeight::from_host(dev, &moe.shared_w1)?,
            shared_w2: MetalLinearWeight::from_host(dev, &moe.shared_w2)?,
            shared_w3: MetalLinearWeight::from_host(dev, &moe.shared_w3)?,
            expert_lru,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "streaming MoE loader with optional GPU SLRU cache"
    )]
    pub(super) fn from_reader(
        dev: &MetalDevice,
        pool: &mut MetalShardPool,
        reader: &mut SafetensorsShardIndex,
        prefix: &str,
        num_experts: usize,
        cfg: &Dsv41Config,
        packed_spec: Option<&Dsv41LayerQuantSpec>,
        lru_cfg: Option<(usize, Arc<MetalExpertLruPool>, usize, bool)>,
    ) -> Result<Self> {
        let gate_weight =
            MetalLinearWeight::from_reader(dev, pool, reader, &format!("{prefix}.gate"))?;
        let gate_bias = pool.load_f32_slice(dev, reader, &format!("{prefix}.gate.bias"))?;
        let shared_w1 = MetalLinearWeight::from_reader(
            dev,
            pool,
            reader,
            &format!("{prefix}.shared_experts.w1"),
        )?;
        let shared_w2 = MetalLinearWeight::from_reader(
            dev,
            pool,
            reader,
            &format!("{prefix}.shared_experts.w2"),
        )?;
        let shared_w3 = MetalLinearWeight::from_reader(
            dev,
            pool,
            reader,
            &format!("{prefix}.shared_experts.w3"),
        )?;

        let (expert_lru, experts_w1, experts_w2, experts_w3) = if let Some(spec) = packed_spec {
            if let Some((layer_id, lru_pool, n_slots, prefetch)) = lru_cfg
                && n_slots < num_experts
            {
                let (lru, w1, w2, w3) = MetalLayerExpertLru::from_packed_reader(
                    dev,
                    lru_pool,
                    reader,
                    prefix,
                    layer_id,
                    num_experts,
                    n_slots,
                    spec,
                    prefetch,
                )?;
                (Some(lru), w1, w2, w3)
            } else {
                (
                    None,
                    MetalExpertWeight::load_packed_slab_from_reader(
                        dev,
                        pool,
                        reader,
                        prefix,
                        "w1",
                        spec.w1,
                        spec.effective_group_shift(spec.w1),
                    )?,
                    MetalExpertWeight::load_packed_slab_from_reader(
                        dev,
                        pool,
                        reader,
                        prefix,
                        "w2",
                        spec.w2,
                        spec.effective_group_shift(spec.w2),
                    )?,
                    MetalExpertWeight::load_packed_slab_from_reader(
                        dev,
                        pool,
                        reader,
                        prefix,
                        "w3",
                        spec.w3,
                        spec.effective_group_shift(spec.w3),
                    )?,
                )
            }
        } else {
            // Unstacked per-expert safetensors (`experts.0..E`): load one projection at a time and
            // convert immediately to owned Metal buffers so host RAM is freed right away.
            let host_moe = reader.load_moe(
                prefix,
                num_experts,
                cfg.hidden_size,
                cfg.moe_intermediate_size,
                None,
                false,
            )?;
            (
                None,
                MetalExpertWeight::from_host(dev, &host_moe.experts_w1)?,
                MetalExpertWeight::from_host(dev, &host_moe.experts_w2)?,
                MetalExpertWeight::from_host(dev, &host_moe.experts_w3)?,
            )
        };

        Ok(Self {
            gate_weight,
            gate_bias,
            experts_w1,
            experts_w2,
            experts_w3,
            shared_w1,
            shared_w2,
            shared_w3,
            expert_lru,
        })
    }

    pub(super) fn mem_accum(&self) -> MemAccum {
        let mut m = self.gate_weight.mem_accum();
        m.add_slice(&self.gate_bias);
        m.add(self.experts_w1.mem_accum());
        m.add(self.experts_w2.mem_accum());
        m.add(self.experts_w3.mem_accum());
        m.add(self.shared_w1.mem_accum());
        m.add(self.shared_w2.mem_accum());
        m.add(self.shared_w3.mem_accum());
        m
    }
}

pub(super) struct MetalCompressorWeights {
    pub(super) wkv: MetalLinearWeight,
    pub(super) wgate: Option<MetalLinearWeight>,
    pub(super) norm_bf16: MetalSlice,
    pub(super) norm_f32_gpu: MetalSlice,
}

pub(super) struct MetalIndexerWeights {
    pub(super) wq_b: MetalLinearWeight,
    pub(super) weights_proj: MetalLinearWeight,
    pub(super) wk: Option<MetalLinearWeight>,
    pub(super) k_norm_bf16: Option<MetalSlice>,
    pub(super) owns_k: bool,
}

pub(super) struct MetalAttentionWeights {
    pub(super) wq_a: MetalLinearWeight,
    pub(super) q_norm: MetalSlice,
    pub(super) wq_b: MetalLinearWeight,
    pub(super) wkv: MetalLinearWeight,
    pub(super) kv_norm: MetalSlice,
    pub(super) wo_a: MetalWoAWeight,
    pub(super) wo_b: MetalLinearWeight,
    pub(super) attn_sink: MetalSlice,
    pub(super) compressor: Option<MetalCompressorWeights>,
    pub(super) indexer: Option<MetalIndexerWeights>,
}

impl MetalAttentionWeights {
    pub(super) fn from_host(
        dev: &MetalDevice,
        a: &Dsv41AttentionWeights,
        cfg: &Dsv41Config,
    ) -> Result<Self> {
        let compressor = match a.compressor.as_ref() {
            Some(c) => Some(MetalCompressorWeights {
                wkv: MetalLinearWeight::from_host(dev, &c.wkv)?,
                wgate: c
                    .wgate
                    .as_ref()
                    .map(|g| MetalLinearWeight::from_host(dev, g))
                    .transpose()?,
                norm_bf16: MetalSlice::from_u16(dev, &f32_slice_to_bf16_bits(&c.norm))?,
                norm_f32_gpu: MetalSlice::from_f32(dev, &c.norm)?,
            }),
            None => None,
        };
        let indexer = match a.indexer.as_ref() {
            Some(ix) => Some(MetalIndexerWeights {
                wq_b: MetalLinearWeight::from_host(dev, &ix.wq_b)?,
                weights_proj: MetalLinearWeight::from_host(dev, &ix.weights_proj)?,
                wk: ix
                    .wk
                    .as_ref()
                    .map(|k| MetalLinearWeight::from_host(dev, k))
                    .transpose()?,
                k_norm_bf16: ix
                    .k_norm
                    .as_ref()
                    .map(|n| MetalSlice::from_u16(dev, &f32_slice_to_bf16_bits(n)))
                    .transpose()?,
                owns_k: ix.owns_k,
            }),
            None => None,
        };
        Ok(Self {
            wq_a: MetalLinearWeight::from_host(dev, &a.wq_a)?,
            q_norm: MetalSlice::from_u16(dev, &f32_slice_to_bf16_bits(&a.q_norm))?,
            wq_b: MetalLinearWeight::from_host(dev, &a.wq_b)?,
            wkv: MetalLinearWeight::from_host(dev, &a.wkv)?,
            kv_norm: MetalSlice::from_u16(dev, &f32_slice_to_bf16_bits(&a.kv_norm))?,
            wo_a: MetalWoAWeight::from_host(dev, &a.wo_a, cfg.o_groups, cfg.o_lora_rank)?,
            wo_b: MetalLinearWeight::from_host(dev, &a.wo_b)?,
            attn_sink: MetalSlice::from_f32(dev, &a.attn_sink)?,
            compressor,
            indexer,
        })
    }

    #[expect(
        clippy::similar_names,
        reason = "matches standard DeepSeek-V4.1 projection names (wq_a, wq_b, wo_a, wo_b)"
    )]
    pub(super) fn from_reader(
        dev: &MetalDevice,
        pool: &mut MetalShardPool,
        reader: &mut SafetensorsShardIndex,
        prefix: &str,
        cfg: &Dsv41Config,
        layer_id: Option<usize>,
    ) -> Result<Self> {
        let p = format!("{prefix}.attn");
        let wq_a = MetalLinearWeight::from_reader(dev, pool, reader, &format!("{p}.wq_a"))?;
        let q_norm = pool.load_bf16_vec(dev, reader, &format!("{p}.q_norm.weight"))?;
        let wq_b = MetalLinearWeight::from_reader(dev, pool, reader, &format!("{p}.wq_b"))?;
        let wkv = MetalLinearWeight::from_reader(dev, pool, reader, &format!("{p}.wkv"))?;
        let kv_norm = pool.load_bf16_vec(dev, reader, &format!("{p}.kv_norm.weight"))?;
        let wo_a = MetalWoAWeight::from_reader(
            dev,
            pool,
            reader,
            &format!("{p}.wo_a"),
            cfg.o_groups,
            cfg.o_lora_rank,
        )?;
        let wo_b = MetalLinearWeight::from_reader(dev, pool, reader, &format!("{p}.wo_b"))?;
        let attn_sink = pool.load_f32_slice(dev, reader, &format!("{p}.attn_sink"))?;

        let compressor = if let Some(lid) = layer_id
            && cfg.is_kv_source(lid)
        {
            let cp = format!("{p}.compressor");
            let norm_f32 = reader.load_f32_vec(&format!("{cp}.norm.weight"))?;
            let norm_bf16 = MetalSlice::from_u16(dev, &f32_slice_to_bf16_bits(&norm_f32))?;
            let norm_f32_gpu = MetalSlice::from_f32(dev, &norm_f32)?;
            let wgate = if cfg.compress_ratio(lid) > 1 {
                Some(MetalLinearWeight::from_reader(
                    dev,
                    pool,
                    reader,
                    &format!("{cp}.wgate"),
                )?)
            } else {
                None
            };
            Some(MetalCompressorWeights {
                wkv: MetalLinearWeight::from_reader(dev, pool, reader, &format!("{cp}.wkv"))?,
                wgate,
                norm_bf16,
                norm_f32_gpu,
            })
        } else {
            None
        };

        let indexer = if let Some(lid) = layer_id
            && cfg.is_index_source(lid)
        {
            let ip = format!("{p}.indexer");
            let owns_k = reader.contains(&format!("{ip}.wk.weight"));
            let wk = if owns_k {
                Some(MetalLinearWeight::from_reader(
                    dev,
                    pool,
                    reader,
                    &format!("{ip}.wk"),
                )?)
            } else {
                None
            };
            let k_norm_bf16 = if owns_k {
                Some(pool.load_bf16_vec(dev, reader, &format!("{ip}.k_norm.weight"))?)
            } else {
                None
            };
            Some(MetalIndexerWeights {
                wq_b: MetalLinearWeight::from_reader(dev, pool, reader, &format!("{ip}.wq_b"))?,
                weights_proj: MetalLinearWeight::from_reader(
                    dev,
                    pool,
                    reader,
                    &format!("{ip}.weights_proj"),
                )?,
                wk,
                k_norm_bf16,
                owns_k,
            })
        } else {
            None
        };

        Ok(Self {
            wq_a,
            q_norm,
            wq_b,
            wkv,
            kv_norm,
            wo_a,
            wo_b,
            attn_sink,
            compressor,
            indexer,
        })
    }

    pub(super) fn mem_accum(&self) -> MemAccum {
        let mut m = self.wq_a.mem_accum();
        m.add_slice(&self.q_norm);
        m.add(self.wq_b.mem_accum());
        m.add(self.wkv.mem_accum());
        m.add_slice(&self.kv_norm);
        m.add(self.wo_a.mem_accum());
        m.add(self.wo_b.mem_accum());
        m.add_slice(&self.attn_sink);
        if let Some(ref c) = self.compressor {
            m.add(c.wkv.mem_accum());
            if let Some(ref g) = c.wgate {
                m.add(g.mem_accum());
            }
            m.add_slice(&c.norm_bf16);
            m.add_slice(&c.norm_f32_gpu);
        }
        if let Some(ref ix) = self.indexer {
            m.add(ix.wq_b.mem_accum());
            m.add(ix.weights_proj.mem_accum());
            if let Some(ref wk) = ix.wk {
                m.add(wk.mem_accum());
            }
            if let Some(ref kn) = ix.k_norm_bf16 {
                m.add_slice(kn);
            }
        }
        m
    }
}

pub(super) struct MetalEngramWeights {
    pub(super) layer_hash_index: usize,
    pub(super) table: Dsv41EngramTable,
    pub(super) wk: MetalLinearWeight,
    pub(super) wv: MetalLinearWeight,
    pub(super) qk_weight: MetalSlice,
}

impl MetalEngramWeights {
    pub(super) fn mem_accum(&self) -> MemAccum {
        let mut m = self.wk.mem_accum();
        m.add(self.wv.mem_accum());
        m.add_slice(&self.qk_weight);
        m
    }
}

pub(super) struct MetalLayerWeights {
    pub(super) layer_id: usize,
    pub(super) attn_norm: MetalSlice,
    pub(super) attn: MetalAttentionWeights,
    pub(super) ffn_norm: MetalSlice,
    pub(super) ffn: MetalMoeWeights,
    pub(super) hc_attn: MetalHcWeights,
    pub(super) hc_ffn: MetalHcWeights,
    pub(super) engram: Option<MetalEngramWeights>,
}

impl MetalLayerWeights {
    pub(super) fn from_host(
        dev: &MetalDevice,
        lw: &Dsv41LayerWeights,
        cfg: &Dsv41Config,
        lru_cfg: Option<(Arc<MetalExpertLruPool>, usize, bool)>,
    ) -> Result<Self> {
        let engram = match lw.engram.as_ref() {
            Some(e) => {
                let hc_d = cfg.hc_mult * cfg.hidden_size;
                let wk = MetalLinearWeight::from_host_row_slice(dev, &e.wkv, 0, hc_d)?;
                let wv =
                    MetalLinearWeight::from_host_row_slice(dev, &e.wkv, hc_d, cfg.hidden_size)?;
                let qk_prod: Vec<u16> = e
                    .q_weight
                    .iter()
                    .zip(&e.k_weight)
                    .map(|(&q, &k)| bf16::from_f32(q * k).to_bits())
                    .collect();
                Some(MetalEngramWeights {
                    layer_hash_index: e.layer_hash_index,
                    table: e.table.clone(),
                    wk,
                    wv,
                    qk_weight: MetalSlice::from_u16(dev, &qk_prod)?,
                })
            }
            None => None,
        };
        Ok(Self {
            layer_id: lw.layer_id,
            attn_norm: MetalSlice::from_u16(dev, &f32_slice_to_bf16_bits(&lw.attn_norm))?,
            attn: MetalAttentionWeights::from_host(dev, &lw.attn, cfg)?,
            ffn_norm: MetalSlice::from_u16(dev, &f32_slice_to_bf16_bits(&lw.ffn_norm))?,
            ffn: {
                let (n_exp, _) = cfg.moe_counts_for_layer(lw.layer_id);
                MetalMoeWeights::from_host(
                    dev,
                    &lw.ffn,
                    lru_cfg.map(|(p, slots, pf)| (lw.layer_id, n_exp, p, slots, pf)),
                )?
            },
            hc_attn: MetalHcWeights::from_host(dev, &lw.hc_attn, cfg.hc_mult, cfg.hidden_size)?,
            hc_ffn: MetalHcWeights::from_host(dev, &lw.hc_ffn, cfg.hc_mult, cfg.hidden_size)?,
            engram,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "streaming layer loader covering attention, MoE/SLRU, mHC, and Engram"
    )]
    pub(super) fn from_reader(
        dev: &MetalDevice,
        pool: &mut MetalShardPool,
        reader: &mut SafetensorsShardIndex,
        cfg: &Dsv41Config,
        layer_id: usize,
        manifest: Option<&Dsv41QuantManifest>,
        engram_disk: Option<&Arc<EngramDiskStore>>,
        stage_engram_layers: &[usize],
        lru_cfg: Option<(Arc<MetalExpertLruPool>, usize, bool)>,
    ) -> Result<Self> {
        let p = format!("layers.{layer_id}");
        let attn_norm = pool.load_bf16_vec(dev, reader, &format!("{p}.attn_norm.weight"))?;
        let attn = MetalAttentionWeights::from_reader(dev, pool, reader, &p, cfg, Some(layer_id))?;
        let ffn_norm = pool.load_bf16_vec(dev, reader, &format!("{p}.ffn_norm.weight"))?;
        let (n_exp, _) = cfg.moe_counts_for_layer(layer_id);
        let ffn = MetalMoeWeights::from_reader(
            dev,
            pool,
            reader,
            &format!("{p}.ffn"),
            n_exp,
            cfg,
            manifest.and_then(|m| m.layers.get(&layer_id)),
            lru_cfg.map(|(lp, slots, pf)| (layer_id, lp, slots, pf)),
        )?;
        let hc_attn = MetalHcWeights::from_reader(
            dev,
            reader,
            &format!("{p}.hc_attn"),
            cfg.hc_mult,
            cfg.hidden_size,
        )?;
        let hc_ffn = MetalHcWeights::from_reader(
            dev,
            reader,
            &format!("{p}.hc_ffn"),
            cfg.hc_mult,
            cfg.hidden_size,
        )?;

        let engram = if let Some(hash_idx) =
            cfg.engram_layer_ids.iter().position(|&id| id == layer_id)
            && reader.contains(&format!("{p}.engram.wkv.weight"))
        {
            let ep = format!("{p}.engram");
            let table = if let Some(store) = engram_disk
                && let Some(store_layer_idx) =
                    stage_engram_layers.iter().position(|&id| id == layer_id)
            {
                Dsv41EngramTable::Disk {
                    store: Arc::clone(store),
                    store_layer_idx,
                    head_dim: cfg.engram_head_dim,
                }
            } else if reader.contains(&format!("{ep}.embed.weight")) {
                let (t_loc, t_bytes) = reader.read_bytes(&format!("{ep}.embed.weight"))?;
                let data: Vec<u16> = t_bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect();
                Dsv41EngramTable::InMemory {
                    data,
                    num_rows: t_loc.shape[0],
                    head_dim: t_loc.shape[1],
                }
            } else {
                bail!("layer {layer_id} has engram projections but no table or disk store");
            };
            let hc_d = cfg.hc_mult * cfg.hidden_size;
            let wkv_prefix = format!("{ep}.wkv");
            let full_wkv = MetalLinearWeight::from_reader(dev, pool, reader, &wkv_prefix)?;
            let (wk, wv) = if let (Some(k_sl), Some(v_sl)) = (
                full_wkv.slice_rows(0, hc_d),
                full_wkv.slice_rows(hc_d, cfg.hidden_size),
            ) {
                (k_sl, v_sl)
            } else {
                let host_wkv = reader.load_linear(&wkv_prefix)?;
                (
                    MetalLinearWeight::from_host_row_slice(dev, &host_wkv, 0, hc_d)?,
                    MetalLinearWeight::from_host_row_slice(dev, &host_wkv, hc_d, cfg.hidden_size)?,
                )
            };
            let q_w = reader.load_f32_vec(&format!("{ep}.q_weight"))?;
            let k_w = reader.load_f32_vec(&format!("{ep}.k_weight"))?;
            let qk_prod: Vec<u16> = q_w
                .iter()
                .zip(&k_w)
                .map(|(&q, &k)| bf16::from_f32(q * k).to_bits())
                .collect();
            Some(MetalEngramWeights {
                layer_hash_index: hash_idx,
                table,
                wk,
                wv,
                qk_weight: MetalSlice::from_u16(dev, &qk_prod)?,
            })
        } else {
            None
        };

        Ok(Self {
            layer_id,
            attn_norm,
            attn,
            ffn_norm,
            ffn,
            hc_attn,
            hc_ffn,
            engram,
        })
    }

    pub(super) fn mem_accum(&self) -> MemAccum {
        let mut m = MemAccum::default();
        m.add_slice(&self.attn_norm);
        m.add(self.attn.mem_accum());
        m.add_slice(&self.ffn_norm);
        m.add(self.ffn.mem_accum());
        m.add(self.hc_attn.mem_accum());
        m.add(self.hc_ffn.mem_accum());
        if let Some(ref e) = self.engram {
            m.add(e.mem_accum());
        }
        m
    }
}

pub(super) struct MetalDsparkLayerWeights {
    pub(super) attn_norm: MetalSlice,
    pub(super) attn_sink: MetalSlice,
    pub(super) wq_a: MetalLinearWeight,
    pub(super) q_norm: MetalSlice,
    pub(super) wq_b: MetalLinearWeight,
    pub(super) wkv: MetalLinearWeight,
    pub(super) kv_norm: MetalSlice,
    pub(super) wo_a: MetalWoAWeight,
    pub(super) wo_b: MetalLinearWeight,
    pub(super) ffn_norm: MetalSlice,
    pub(super) ffn: MetalMoeWeights,
    pub(super) hc_attn: MetalHcWeights,
    pub(super) hc_ffn: MetalHcWeights,
}

impl MetalDsparkLayerWeights {
    pub(super) fn from_host(
        dev: &MetalDevice,
        mtp: &Dsv41MtpLayerWeights,
        cfg: &Dsv41Config,
    ) -> Result<Self> {
        Ok(Self {
            attn_norm: MetalSlice::from_u16(dev, &f32_slice_to_bf16_bits(&mtp.attn_norm))?,
            attn_sink: MetalSlice::from_f32(dev, &mtp.attn.attn_sink)?,
            wq_a: MetalLinearWeight::from_host(dev, &mtp.attn.wq_a)?,
            q_norm: MetalSlice::from_u16(dev, &f32_slice_to_bf16_bits(&mtp.attn.q_norm))?,
            wq_b: MetalLinearWeight::from_host(dev, &mtp.attn.wq_b)?,
            wkv: MetalLinearWeight::from_host(dev, &mtp.attn.wkv)?,
            kv_norm: MetalSlice::from_u16(dev, &f32_slice_to_bf16_bits(&mtp.attn.kv_norm))?,
            wo_a: MetalWoAWeight::from_host(dev, &mtp.attn.wo_a, cfg.o_groups, cfg.o_lora_rank)?,
            wo_b: MetalLinearWeight::from_host(dev, &mtp.attn.wo_b)?,
            ffn_norm: MetalSlice::from_u16(dev, &f32_slice_to_bf16_bits(&mtp.ffn_norm))?,
            ffn: MetalMoeWeights::from_host(dev, &mtp.ffn, None)?,
            hc_attn: MetalHcWeights::from_host(dev, &mtp.hc_attn, cfg.hc_mult, cfg.hidden_size)?,
            hc_ffn: MetalHcWeights::from_host(dev, &mtp.hc_ffn, cfg.hc_mult, cfg.hidden_size)?,
        })
    }

    pub(super) fn from_reader(
        dev: &MetalDevice,
        pool: &mut MetalShardPool,
        reader: &mut SafetensorsShardIndex,
        prefix: &str,
        num_experts: usize,
        cfg: &Dsv41Config,
        packed_spec: Option<&Dsv41LayerQuantSpec>,
    ) -> Result<Self> {
        let ap = format!("{prefix}.attn");
        Ok(Self {
            attn_norm: pool.load_bf16_vec(dev, reader, &format!("{prefix}.attn_norm.weight"))?,
            attn_sink: pool.load_f32_slice(dev, reader, &format!("{ap}.attn_sink"))?,
            wq_a: MetalLinearWeight::from_reader(dev, pool, reader, &format!("{ap}.wq_a"))?,
            q_norm: pool.load_bf16_vec(dev, reader, &format!("{ap}.q_norm.weight"))?,
            wq_b: MetalLinearWeight::from_reader(dev, pool, reader, &format!("{ap}.wq_b"))?,
            wkv: MetalLinearWeight::from_reader(dev, pool, reader, &format!("{ap}.wkv"))?,
            kv_norm: pool.load_bf16_vec(dev, reader, &format!("{ap}.kv_norm.weight"))?,
            wo_a: MetalWoAWeight::from_reader(
                dev,
                pool,
                reader,
                &format!("{ap}.wo_a"),
                cfg.o_groups,
                cfg.o_lora_rank,
            )?,
            wo_b: MetalLinearWeight::from_reader(dev, pool, reader, &format!("{ap}.wo_b"))?,
            ffn_norm: pool.load_bf16_vec(dev, reader, &format!("{prefix}.ffn_norm.weight"))?,
            ffn: MetalMoeWeights::from_reader(
                dev,
                pool,
                reader,
                &format!("{prefix}.ffn"),
                num_experts,
                cfg,
                packed_spec,
                None,
            )?,
            hc_attn: MetalHcWeights::from_reader(
                dev,
                reader,
                &format!("{prefix}.hc_attn"),
                cfg.hc_mult,
                cfg.hidden_size,
            )?,
            hc_ffn: MetalHcWeights::from_reader(
                dev,
                reader,
                &format!("{prefix}.hc_ffn"),
                cfg.hc_mult,
                cfg.hidden_size,
            )?,
        })
    }

    pub(super) fn mem_accum(&self) -> MemAccum {
        let mut m = MemAccum::default();
        m.add_slice(&self.attn_norm);
        m.add_slice(&self.attn_sink);
        m.add(self.wq_a.mem_accum());
        m.add_slice(&self.q_norm);
        m.add(self.wq_b.mem_accum());
        m.add(self.wkv.mem_accum());
        m.add_slice(&self.kv_norm);
        m.add(self.wo_a.mem_accum());
        m.add(self.wo_b.mem_accum());
        m.add_slice(&self.ffn_norm);
        m.add(self.ffn.mem_accum());
        m.add(self.hc_attn.mem_accum());
        m.add(self.hc_ffn.mem_accum());
        m
    }
}

pub(super) fn load_bf16_table_from_host(
    dev: &MetalDevice,
    w: &Dsv41LinearWeight,
) -> Result<MetalSlice> {
    MetalSlice::from_u16(dev, &linear_to_bf16_vec(w))
}

pub(super) fn load_bf16_table_from_reader(
    dev: &MetalDevice,
    pool: &mut MetalShardPool,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
) -> Result<MetalSlice> {
    let w_name = format!("{prefix}.weight");
    let loc = reader.tensor_loc(&w_name)?;
    if loc.dtype == "BF16" {
        return pool.slice_or_copy(dev, reader, &loc, 4);
    }
    let host = reader.load_linear(prefix)?;
    load_bf16_table_from_host(dev, &host)
}
