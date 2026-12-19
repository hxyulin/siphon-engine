//! Device and host-mapped weight loader for Qwen 4 MoE checkpoints
//! (official BF16 `Qwen/Qwen4-35B-A3B`, official block-128×128 FP8 `Qwen/Qwen4-35B-A3B-FP8`,
//! and ModelOpt / RadixArk NVFP4 `RadixArk/Qwen4-35B-A3B-NVFP4`).

use std::sync::{Arc, Mutex};

use anyhow::{Context as _, bail, ensure};
use cudarc::driver::{CudaSlice, CudaStream};
use half::bf16;
use safetensors::Dtype;
use siphon::{Checkpoint, Qwen4Config, Qwen4LayerType};

pub use super::abliteration::{Qwen4Abliteration, Qwen4BasisEdit, Qwen4LayerEdit};
use super::ple_io::PleRowCache;
pub use super::ple_io::{MmapPleShards, PleNgramTable};
#[cfg(unix)]
use super::ple_io::{PleIoPool, build_ple_pread_index};
use crate::{
    gpu::HostMapped,
    nvfp4_host::{dequant_fp8_b128_to_bf16, dequant_mxfp8_to_bf16, parse_nvfp4_slices},
    ops::{
        hint4::{
            Hint4Variant,
            lut::{
                dequant_hint8_rowmajor_to_bf16_into, dequant_hint8_to_bf16,
                repack_hint4_codes_paired_into,
            },
        },
        qwen4::Qwen4Ops,
    },
};

/// Per-row FP8-E4M3 quantized copy of a dense `[rows, k]` matrix for fast decode GEMV.
#[derive(Debug)]
pub struct Qwen4Fp8Matrix {
    /// Row-major E4M3 bytes, `[rows, k]`.
    pub q: CudaSlice<u8>,
    /// Per-row F32 dequantization scale (`amax / 448.0`), `[rows]`.
    pub scale: CudaSlice<f32>,
    /// Number of output rows.
    pub rows: usize,
    /// Input width (multiple of 16).
    pub k: usize,
}

impl Qwen4Fp8Matrix {
    /// Quantizes a BF16 `[rows, k]` device matrix to per-row E4M3 FP8.
    pub fn from_bf16(
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<bf16>,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<Self> {
        let mut q = stream.alloc_zeros::<u8>(rows * k)?;
        let mut scale = stream.alloc_zeros::<f32>(rows)?;
        ops.quantize_fp8_rows(stream, src, &mut q, &mut scale, rows, k)?;
        Ok(Self { q, scale, rows, k })
    }
}

/// Per-row symmetric INT8 quantized copy of a `[rows, k]` matrix (`k % 8 == 0`).
#[derive(Debug)]
pub struct Qwen4Int8Matrix {
    /// Symmetric INT8 weights `[-127, 127]`, `[rows, k]` row-major.
    pub q: CudaSlice<i8>,
    /// Per-row F32 dequant scales (`amax / 127`), `[rows]`.
    pub scale: CudaSlice<f32>,
    /// Number of output rows.
    pub rows: usize,
    /// Input width (multiple of 8).
    pub k: usize,
}

impl Qwen4Int8Matrix {
    /// Quantizes a BF16 `[rows, k]` device matrix to per-row symmetric INT8.
    pub fn from_bf16(
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<bf16>,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<Self> {
        let mut q = stream.alloc_zeros::<i8>(rows * k)?;
        let mut scale = stream.alloc_zeros::<f32>(rows)?;
        ops.quantize_int8_rows(stream, src, &mut q, &mut scale, rows, k)?;
        Ok(Self { q, scale, rows, k })
    }
}

/// Per-row Four-Over-Six NVFP4 quantized copy of a `[rows, k]` matrix (`k % 16 == 0`).
#[derive(Debug)]
pub struct Qwen4Nvfp4Matrix {
    /// Packed E2M1 nibble pairs, U8 `[rows, k / 2]`.
    pub w: CudaSlice<u8>,
    /// Group-16 E4M3 block scales, U8 `[rows, k / 16]`.
    pub s: CudaSlice<u8>,
    /// Per-row F32 outer scales (`amax / 1536`), `[rows]`.
    pub s2: CudaSlice<f32>,
    /// Number of output rows.
    pub rows: usize,
    /// Input width (multiple of 16).
    pub k: usize,
}

impl Qwen4Nvfp4Matrix {
    /// Quantizes a BF16 `[rows, k]` device matrix to per-row Four-Over-Six NVFP4.
    pub fn from_bf16(
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<bf16>,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<Self> {
        let mut w = stream.alloc_zeros::<u8>(rows * (k / 2))?;
        let mut s = stream.alloc_zeros::<u8>(rows * (k / 16))?;
        let mut s2 = stream.alloc_zeros::<f32>(rows)?;
        ops.quantize_nvfp4_rows_bf16(stream, src, &mut w, &mut s, &mut s2, rows, k)?;
        Ok(Self { w, s, s2, rows, k })
    }

    /// Quantizes a per-row FP8 `[rows, k]` device matrix to per-row Four-Over-Six NVFP4.
    pub fn from_fp8(
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        src: &Qwen4Fp8Matrix,
    ) -> anyhow::Result<Self> {
        let mut w = stream.alloc_zeros::<u8>(src.rows * (src.k / 2))?;
        let mut s = stream.alloc_zeros::<u8>(src.rows * (src.k / 16))?;
        let mut s2 = stream.alloc_zeros::<f32>(src.rows)?;
        ops.quantize_nvfp4_rows_fp8(
            stream, &src.q, &src.scale, &mut w, &mut s, &mut s2, src.rows, src.k,
        )?;
        Ok(Self {
            w,
            s,
            s2,
            rows: src.rows,
            k: src.k,
        })
    }
}

/// Dense linear projection matrix stored in BF16, per-row E4M3 FP8, or Four-Over-Six NVFP4.
///
/// Converting in-place via [`Self::quantize_in_place`] drops the BF16 buffer immediately,
/// reducing VRAM by ~2.3 GiB on Qwen 4 35B-A3B while halving dense decode/verify traffic
/// and enabling native FP8 Tensor Core prefill.
#[derive(Debug)]
pub enum Qwen4DenseMatrix {
    /// Unquantized BF16 `[rows, k]` row-major.
    Bf16 {
        /// Row-major BF16 weights `[rows, k]`.
        w: CudaSlice<bf16>,
        /// Number of output rows.
        rows: usize,
        /// Input width.
        k: usize,
    },
    /// Per-row E4M3 FP8 `[rows, k]` + F32 scales `[rows]`.
    Fp8(Qwen4Fp8Matrix),
    /// Per-row symmetric INT8 `[rows, k]` + F32 scales `[rows]`.
    Int8(Qwen4Int8Matrix),
    /// Per-row Four-Over-Six NVFP4 `[rows, k]` (opt-in for `lm_head`, boxed to keep enum small).
    Nvfp4(Box<Qwen4Nvfp4Matrix>),
}

impl Qwen4DenseMatrix {
    /// Wraps an unquantized BF16 `[rows, k]` device weight matrix.
    #[must_use]
    pub const fn bf16(w: CudaSlice<bf16>, rows: usize, k: usize) -> Self {
        Self::Bf16 { w, rows, k }
    }

    /// Output rows of this matrix.
    #[must_use]
    pub fn rows(&self) -> usize {
        match self {
            Self::Bf16 { rows, .. } => *rows,
            Self::Fp8(m) => m.rows,
            Self::Int8(m) => m.rows,
            Self::Nvfp4(m) => m.rows,
        }
    }

    /// Input width of this matrix.
    #[must_use]
    pub fn k(&self) -> usize {
        match self {
            Self::Bf16 { k, .. } => *k,
            Self::Fp8(m) => m.k,
            Self::Int8(m) => m.k,
            Self::Nvfp4(m) => m.k,
        }
    }

    /// Whether this matrix is stored in per-row FP8.
    #[must_use]
    pub const fn is_fp8(&self) -> bool {
        matches!(self, Self::Fp8(_))
    }

    /// Whether this matrix is stored in per-row symmetric INT8.
    #[must_use]
    pub const fn is_int8(&self) -> bool {
        matches!(self, Self::Int8(_))
    }

    /// Whether this matrix is stored in per-row Four-Over-Six NVFP4.
    #[must_use]
    pub const fn is_nvfp4(&self) -> bool {
        matches!(self, Self::Nvfp4(_))
    }

    /// Returns the BF16 device slice if unquantized.
    #[must_use]
    pub const fn as_bf16(&self) -> Option<&CudaSlice<bf16>> {
        match self {
            Self::Bf16 { w, .. } => Some(w),
            Self::Fp8(_) | Self::Int8(_) | Self::Nvfp4(_) => None,
        }
    }

    /// Quantizes a BF16 matrix in-place to per-row E4M3 FP8 and drops the BF16 buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if GPU allocation, quantization, or synchronization fails.
    pub fn quantize_in_place(
        &mut self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<()> {
        if let Self::Bf16 { w, rows, k } = self {
            let fp8 = Qwen4Fp8Matrix::from_bf16(ops, stream, w, *rows, *k)?;
            stream.synchronize()?;
            *self = Self::Fp8(fp8);
        }
        Ok(())
    }

    /// Quantizes a BF16 matrix in-place to per-row symmetric INT8 and drops the BF16 buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if GPU allocation, quantization, or synchronization fails.
    pub fn quantize_int8_in_place(
        &mut self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<()> {
        if let Self::Bf16 { w, rows, k } = self {
            let int8 = Qwen4Int8Matrix::from_bf16(ops, stream, w, *rows, *k)?;
            stream.synchronize()?;
            *self = Self::Int8(int8);
        }
        Ok(())
    }

    /// Quantizes a BF16 or FP8 matrix in-place to Four-Over-Six NVFP4 and drops the source buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if GPU allocation, quantization, or synchronization fails.
    pub fn quantize_nvfp4_in_place(
        &mut self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<()> {
        let nv = match self {
            Self::Bf16 { w, rows, k } => Qwen4Nvfp4Matrix::from_bf16(ops, stream, w, *rows, *k)?,
            Self::Fp8(fp8) => Qwen4Nvfp4Matrix::from_fp8(ops, stream, fp8)?,
            Self::Int8(_) => anyhow::bail!("cannot re-quantize INT8 dense matrix to NVFP4"),
            Self::Nvfp4(_) => return Ok(()),
        };
        stream.synchronize()?;
        *self = Self::Nvfp4(Box::new(nv));
        Ok(())
    }

    /// Allocates a zero-initialized quantized matrix with the same format and input width `k` as
    /// `self` and `cap` output rows, returning `Ok(None)` for unquantized BF16 matrices.
    pub(super) fn alloc_empty_compact(
        &self,
        stream: &Arc<CudaStream>,
        cap: usize,
    ) -> anyhow::Result<Option<Self>> {
        let head = match self {
            Self::Fp8(m) => Self::Fp8(Qwen4Fp8Matrix {
                q: stream.alloc_zeros::<u8>(cap * m.k)?,
                scale: stream.alloc_zeros::<f32>(cap)?,
                rows: cap,
                k: m.k,
            }),
            Self::Int8(m) => Self::Int8(Qwen4Int8Matrix {
                q: stream.alloc_zeros::<i8>(cap * m.k)?,
                scale: stream.alloc_zeros::<f32>(cap)?,
                rows: cap,
                k: m.k,
            }),
            Self::Nvfp4(m) => {
                ensure!(
                    m.k.is_multiple_of(16),
                    "NVFP4 compact draft head requires k % 16 == 0, got {}",
                    m.k
                );
                Self::Nvfp4(Box::new(Qwen4Nvfp4Matrix {
                    w: stream.alloc_zeros::<u8>(cap * (m.k / 2))?,
                    s: stream.alloc_zeros::<u8>(cap * (m.k / 16))?,
                    s2: stream.alloc_zeros::<f32>(cap)?,
                    rows: cap,
                    k: m.k,
                }))
            }
            Self::Bf16 { .. } => return Ok(None),
        };
        Ok(Some(head))
    }

    /// Returns `true` if `self` and `other` share the same quantized matrix format (`Fp8`, `Int8`,
    /// or `Nvfp4`).
    #[must_use]
    pub(super) const fn same_quant_format(&self, other: &Self) -> bool {
        matches!(
            (self, other),
            (Self::Fp8(_), Self::Fp8(_))
                | (Self::Int8(_), Self::Int8(_))
                | (Self::Nvfp4(_), Self::Nvfp4(_))
        )
    }

    /// Copies `count` contiguous rows from `src[src_row..src_row + count]` into
    /// `self[dst_row..dst_row + count]` on `stream`.
    pub(super) fn copy_rows_from(
        &mut self,
        stream: &Arc<CudaStream>,
        src: &Self,
        src_row: usize,
        dst_row: usize,
        count: usize,
    ) -> anyhow::Result<()> {
        match (self, src) {
            (Self::Fp8(dst), Self::Fp8(src)) => {
                let k = dst.k;
                stream.memcpy_dtod(
                    &src.q.slice(src_row * k..(src_row + count) * k),
                    &mut dst.q.slice_mut(dst_row * k..(dst_row + count) * k),
                )?;
                stream.memcpy_dtod(
                    &src.scale.slice(src_row..src_row + count),
                    &mut dst.scale.slice_mut(dst_row..dst_row + count),
                )?;
            }
            (Self::Int8(dst), Self::Int8(src)) => {
                let k = dst.k;
                stream.memcpy_dtod(
                    &src.q.slice(src_row * k..(src_row + count) * k),
                    &mut dst.q.slice_mut(dst_row * k..(dst_row + count) * k),
                )?;
                stream.memcpy_dtod(
                    &src.scale.slice(src_row..src_row + count),
                    &mut dst.scale.slice_mut(dst_row..dst_row + count),
                )?;
            }
            (Self::Nvfp4(dst), Self::Nvfp4(src)) => {
                let half_k = dst.k / 2;
                let scale_k = dst.k / 16;
                stream.memcpy_dtod(
                    &src.w.slice(src_row * half_k..(src_row + count) * half_k),
                    &mut dst
                        .w
                        .slice_mut(dst_row * half_k..(dst_row + count) * half_k),
                )?;
                stream.memcpy_dtod(
                    &src.s.slice(src_row * scale_k..(src_row + count) * scale_k),
                    &mut dst
                        .s
                        .slice_mut(dst_row * scale_k..(dst_row + count) * scale_k),
                )?;
                stream.memcpy_dtod(
                    &src.s2.slice(src_row..src_row + count),
                    &mut dst.s2.slice_mut(dst_row..dst_row + count),
                )?;
            }
            _ => bail!("mismatched or unquantized Qwen4DenseMatrix row copy"),
        }
        Ok(())
    }
}

/// Loaded Qwen 4 MoE text-model weights.
///
/// The token embedding table (`~0.95 GiB`) and 128-shard FP8 PLE n-gram table (`~19.1 GiB`)
/// reside in pinned, device-mapped host RAM ([`HostMapped`]) so only `~20.6 GiB` of weights
/// occupy GPU VRAM on a 32 GB RTX 5090 (or `~19.0 GiB` with `--fp8-dense`).
#[derive(Debug)]
pub struct Qwen4Weights {
    /// `[vocab_size, hidden_size]` BF16 in mapped host RAM.
    pub embed: HostMapped<bf16>,
    /// Per-layer weights (`len == config.num_hidden_layers`).
    pub layers: Vec<Qwen4LayerWeights>,
    /// Final 4-stream hyper-connection mixer before `lm_head`.
    pub final_hc: HyperConnectionWeights,
    /// `[vocab_size, hidden_size]` language-model head on GPU (BF16 or per-row FP8).
    pub lm_head: Qwen4DenseMatrix,
    /// Optional bundled 1-layer Multi-Token Prediction (MTP) drafter weights (`mtp.*`).
    pub mtp: Option<Qwen4MtpWeights>,
    /// Execution strategy for host-offloaded routed MoE expert layers.
    pub offload_mode: Qwen4OffloadMode,
}

/// Execution strategy for host-offloaded routed MoE experts (`--offload-experts N`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Qwen4OffloadMode {
    /// Execute offloaded routed experts on GPU via direct UVA PCIe reads (default).
    #[default]
    GpuUva,
    /// Execute offloaded `B=1` NVFP4 routed experts on host CPU via a persistent SIMD worker pool
    /// (AVX-512 BF16 with AVX2 + FMA fallback) synchronized over a cacheable pinned doorbell
    /// (falls back to GPU UVA for multi-row prefill/verify/batch or non-NVFP4 layers).
    CpuAvx512,
    /// Simultaneous dual-bus hybrid offload combining host CPU SIMD (DDR5 + L3) and GPU UVA
    /// (PCIe) concurrently on offloaded `B=1` NVFP4 layers.
    ///
    /// - `cpu_slots`: number of top-K routed experts per CPU-enabled offloaded layer dispatched to
    ///   host CPU SIMD in parallel with `top_k - cpu_slots` experts on GPU UVA (`None` auto-selects
    ///   the empirically tuned split, 75% CPU, e.g. `6 CPU + 2 GPU-UVA` for `top_k=8`).
    /// - `cpu_layers`: optional cap on how many offloaded layers enable CPU/hybrid execution
    ///   (`None` = all offloaded layers use simultaneous dual-bus; `Some(n)` = first `n` offloaded
    ///   layers `[L - offload .. L - offload + n)` use cacheable CPU/dual-bus RAM and remaining
    ///   `offload - n` tail layers stay write-combined GPU UVA).
    Hybrid {
        /// Top-K routed expert slots dispatched to host CPU SIMD per hybrid layer (`None` = auto).
        cpu_slots: Option<usize>,
        /// Optional cap on offloaded layers using CPU/dual-bus execution (`None` = all offloaded).
        cpu_layers: Option<usize>,
    },
}

impl Qwen4OffloadMode {
    /// Default simultaneous dual-bus hybrid mode (all offloaded layers, auto CPU/GPU expert split).
    #[must_use]
    pub const fn hybrid() -> Self {
        Self::Hybrid {
            cpu_slots: None,
            cpu_layers: None,
        }
    }

    /// Short lowercase display label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::GpuUva => "gpu-uva",
            Self::CpuAvx512 => "cpu-simd",
            Self::Hybrid { .. } => "hybrid",
        }
    }

    /// Returns `true` if this mode dispatches any offloaded experts to the host CPU SIMD pool.
    #[must_use]
    pub const fn uses_cpu_moe(self) -> bool {
        !matches!(self, Self::GpuUva)
    }

    /// Returns `true` if `layer_idx` should be placed in CPU-cacheable pinned RAM and enabled in
    /// the host CPU SIMD worker pool.
    #[must_use]
    pub const fn layer_uses_cpu(
        self,
        layer_idx: usize,
        first_offload_layer: usize,
        offload_count: usize,
    ) -> bool {
        if layer_idx < first_offload_layer || offload_count == 0 {
            return false;
        }
        match self {
            Self::GpuUva => false,
            Self::CpuAvx512 => true,
            Self::Hybrid { cpu_layers, .. } => match cpu_layers {
                Some(n) => {
                    let cap = if n < offload_count { n } else { offload_count };
                    (layer_idx - first_offload_layer) < cap
                }
                None => true,
            },
        }
    }

    /// Resolves the number of top-K routed experts (`0..=top_k`) dispatched to host CPU SIMD per
    /// CPU-enabled offloaded layer.
    #[must_use]
    pub fn resolve_cpu_slots(self, top_k: usize) -> usize {
        if top_k == 0 {
            return 0;
        }
        let env_split = std::env::var("SIPHON_CPU_MOE_SPLIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        match self {
            Self::GpuUva => 0,
            Self::CpuAvx512 => env_split.map_or(top_k, |k| k.clamp(1, top_k)),
            Self::Hybrid { cpu_slots, .. } => {
                if let Some(k) = cpu_slots.or(env_split) {
                    k.clamp(1, top_k)
                } else if top_k <= 1 {
                    1
                } else {
                    // Default 75% CPU / 25% GPU-UVA (6 CPU + 2 GPU for top_k=8), empirically
                    // optimal on both 24 GB (offload=10) and 16 GB (offload=22) tiers.
                    ((top_k * 3) / 4).clamp(1, top_k - 1)
                }
            }
        }
    }
}

/// Target precision for `lm_head` during streaming [`Qwen4Weights::load_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4LmHeadPrecision {
    /// Keep `lm_head` in BF16 (~0.95 GiB VRAM).
    Bf16,
    /// Quantize `lm_head` in-place to per-row E4M3 FP8 (~0.48 GiB VRAM).
    Fp8,
    /// Quantize `lm_head` in-place to per-row symmetric INT8 (~0.48 GiB VRAM, native `dp4a`).
    Int8,
    /// Quantize `lm_head` in-place to Four-Over-Six NVFP4 (~0.27 GiB VRAM).
    Nvfp4,
}

/// Target precision policy for dense projections during [`Qwen4Weights::load_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4DensePrecision {
    /// Keep all dense projections in BF16.
    Bf16,
    /// Quantize all large dense projections to per-row E4M3 FP8 (~2.3 GiB VRAM savings).
    Fp8All,
    /// Quantize large dense projections to FP8 while keeping RCO's tiny sensitive projections
    /// (`ple.{key,value}_proj` and QSA `k_proj`, `v_proj`, `idx_qk_proj`, ~36 MiB extra VRAM)
    /// in BF16.
    Fp8KeepSensitive,
    /// Quantize all large dense projections to per-row symmetric INT8 (~2.3 GiB VRAM savings,
    /// native `dp4a` decode + full-rate `mma.m16n8k32.s32.s8.s8.s32` Tensor Core prefill).
    Int8All,
    /// Tier A (Safe): Quantize large attention & shared-expert dense projections
    /// (`GDN in_proj_qkv/z/out_proj`, `QSA q/k/v/o_proj`, `shared_expert gate/up/down`) to
    /// per-row Four-Over-Six NVFP4 while keeping `HC input_mix_down/up`, `PLE`, and QSA
    /// `idx_qk_proj` in per-row FP8 (and `moe.gate`, `gdn a/b`, `shared_expert_gate`,
    /// `block_inject` in BF16).
    Nvfp4,
    /// Tier B (Aggressive): Tier A plus Four-Over-Six NVFP4 on all hyper-connection
    /// `input_mix_down/up` projections (including `final_hc`).
    Nvfp4All,
}

/// Precision format of routed MoE expert weights in a Qwen 4 checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4ExpertFormat {
    /// Official stacked BF16 experts (`gate_up_proj`, `down_proj`).
    Bf16,
    /// Official block-128×128 FP8-E4M3 experts (`weight` + `weight_scale_inv`).
    Fp8Block128,
    /// ModelOpt / RadixArk NVFP4 experts (`weight` + `weight_scale` + `weight_scale_2`).
    Nvfp4,
    /// TurboNAX HINT4L (`L4G16-H256-B256F`, 4.375 bpw) routed experts.
    Hint4L,
    /// TurboNAX HINT4XL (`L4G16M8-H256-B256F`, 4.625 bpw) routed experts.
    Hint4XL,
    /// Mixed per-layer or per-projection precision (e.g., RCO-guided NVFP4 + FP8-b128).
    Mixed,
}

/// Residency policy for the 19.1 GiB Per-Layer N-gram Embedding (PLE) table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Qwen4PleResidency {
    /// Pin the PLE table in `HostMapped` RAM when at least 48 GiB of host RAM is available;
    /// otherwise stream directly from unpinned memory-mapped `.safetensors` shards on SSD via
    /// the OS page cache (`0` pinned RAM, freeing ~19.1 GiB on 32 GB RAM systems).
    #[default]
    Auto,
    /// Pin the full PLE table in device-mapped host RAM (`HostMapped`, ~19.1 GiB FP8).
    Pinned,
    /// Keep the PLE table unpinned in OS memory-mapped `.safetensors` shards on disk/NVMe
    /// (`0` pinned RAM; hot n-grams reside elastically in the Linux page cache and CPU gather
    /// stages `rows × 2 KiB` into a small pinned buffer).
    Mmap,
}

impl Qwen4PleResidency {
    /// Minimum available host RAM (`48 GiB`) required for [`Self::Auto`] to pin the 19.1 GiB PLE
    /// table instead of using zero-pinning SSD `mmap` residency.
    const AUTO_PIN_MIN_AVAIL_BYTES: usize = 48usize << 30;

    /// Returns `true` if PLE should use unpinned SSD `mmap` residency.
    #[must_use]
    pub fn use_mmap(self) -> bool {
        match self {
            Self::Pinned => false,
            Self::Mmap => true,
            Self::Auto => siphon::models::qwen4::available_host_ram_bytes()
                .is_some_and(|avail| avail < Self::AUTO_PIN_MIN_AVAIL_BYTES),
        }
    }

    /// Short human-readable label for logs and CLI output.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Pinned => "pinned",
            Self::Mmap => "mmap",
        }
    }
}

/// Routed expert weight storage for the bundled MTP layer.
#[derive(Debug)]
pub enum Qwen4MtpRoutedExperts {
    /// Four-Over-Six NVFP4 experts quantized on load from stacked BF16 `gate_up_proj`/`down_proj`.
    Nvfp4 {
        /// Packed E2M1 gate weights, U8 `[num_experts, inter, hidden/2]`.
        gate_w: CudaSlice<u8>,
        /// Group-16 E4M3 gate scales, U8 `[num_experts, inter, hidden/16]`.
        gate_s: CudaSlice<u8>,
        /// Per-expert F32 gate outer scales, `[num_experts]`.
        gate_s2: CudaSlice<f32>,
        /// Packed E2M1 up weights, U8 `[num_experts, inter, hidden/2]`.
        up_w: CudaSlice<u8>,
        /// Group-16 E4M3 up scales, U8 `[num_experts, inter, hidden/16]`.
        up_s: CudaSlice<u8>,
        /// Per-expert F32 up outer scales, `[num_experts]`.
        up_s2: CudaSlice<f32>,
        /// Packed E2M1 down weights, U8 `[num_experts, hidden, inter/2]`.
        down_w: CudaSlice<u8>,
        /// Group-16 E4M3 down scales, U8 `[num_experts, hidden, inter/16]`.
        down_s: CudaSlice<u8>,
        /// Per-expert F32 down outer scales, `[num_experts]`.
        down_s2: CudaSlice<f32>,
    },
    /// Per-row FP8-E4M3 experts quantized on load from stacked BF16 `gate_up_proj`/`down_proj`.
    PerRowFp8 {
        /// Per-row FP8 routed gate weights, U8 `[num_experts, inter, hidden]`.
        gate_q: CudaSlice<u8>,
        /// Per-row F32 gate scales, `[num_experts, inter]`.
        gate_s: CudaSlice<f32>,
        /// Per-row FP8 routed up weights, U8 `[num_experts, inter, hidden]`.
        up_q: CudaSlice<u8>,
        /// Per-row F32 up scales, `[num_experts, inter]`.
        up_s: CudaSlice<f32>,
        /// Per-row FP8 routed down weights, U8 `[num_experts, hidden, inter]`.
        down_q: CudaSlice<u8>,
        /// Per-row F32 down scales, `[num_experts, hidden]`.
        down_s: CudaSlice<f32>,
    },
    /// Native block-128×128 FP8-E4M3 experts (used by Official FP8 checkpoints).
    Fp8Block128 {
        /// Stacked FP8-E4M3 routed gate weights, U8 `[num_experts, inter, hidden]`.
        gate_w: CudaSlice<u8>,
        /// Block-128×128 F32 gate inverse scales, `[num_experts, inter/128, hidden/128]`.
        gate_s: CudaSlice<f32>,
        /// Stacked FP8-E4M3 routed up weights, U8 `[num_experts, inter, hidden]`.
        up_w: CudaSlice<u8>,
        /// Block-128×128 F32 up inverse scales, `[num_experts, inter/128, hidden/128]`.
        up_s: CudaSlice<f32>,
        /// Stacked FP8-E4M3 routed down weights, U8 `[num_experts, hidden, inter]`.
        down_w: CudaSlice<u8>,
        /// Block-128×128 F32 down inverse scales, `[num_experts, hidden/128, inter/128]`.
        down_s: CudaSlice<f32>,
    },
}

/// Routed experts + shared expert for the bundled MTP layer.
#[derive(Debug)]
pub struct Qwen4MtpMoeWeights {
    /// Router projection, BF16 `[num_experts, hidden]` (always kept BF16 for exact routing).
    pub gate: CudaSlice<bf16>,
    /// Shared expert gate projection, `[shared_inter, hidden]`.
    pub shared_gate_proj: Qwen4DenseMatrix,
    /// Shared expert up projection, `[shared_inter, hidden]`.
    pub shared_up_proj: Qwen4DenseMatrix,
    /// Shared expert down projection, `[hidden, shared_inter]`.
    pub shared_down_proj: Qwen4DenseMatrix,
    /// Shared expert scalar gate, BF16 `[1, hidden]`.
    pub shared_expert_gate: CudaSlice<bf16>,
    /// Routed expert weights (per-row FP8 or native block-128×128 FP8).
    pub routed: Qwen4MtpRoutedExperts,
}

/// Bundled 1-layer Qwen 4 Multi-Token Prediction (MTP) drafter weights (`mtp.*`).
#[derive(Debug)]
pub struct Qwen4MtpWeights {
    /// 1-centered RMSNorm on incoming token embedding, BF16 `[hidden]`.
    pub pre_fc_norm_embedding: CudaSlice<bf16>,
    /// Grouped 1-centered RMSNorm on incoming 4-stream hidden states, BF16 `[hc_count * hidden]`.
    pub pre_fc_norm_hidden: CudaSlice<bf16>,
    /// Embedding fusion projection, `[hidden, hidden]`.
    pub fc_embedding: Qwen4DenseMatrix,
    /// Shared per-stream hidden fusion projection, `[hidden, hidden]`.
    pub fc_hidden: Qwen4DenseMatrix,
    /// Attention hyper-connection for `mtp.layers.0`.
    pub attn_hc: HyperConnectionWeights,
    /// Full QSA attention weights for `mtp.layers.0`.
    pub attn: QsaWeights,
    /// MLP hyper-connection for `mtp.layers.0`.
    pub mlp_hc: HyperConnectionWeights,
    /// MoE block for `mtp.layers.0` (routed experts quantized to per-row FP8).
    pub moe: Qwen4MtpMoeWeights,
    /// Final 4-stream hyper-connection mixer before shared `lm_head`.
    pub final_hc: HyperConnectionWeights,
}

/// 4-stream Gated Residual Hyper-Connection weights.
#[derive(Debug)]
pub struct HyperConnectionWeights {
    /// Grouped 1-centered RMSNorm weights, BF16 `[hc_count * hidden]`.
    pub hc_norm: CudaSlice<bf16>,
    /// Down projection, `[hc_lowrank, hc_count * hidden]`.
    pub input_mix_down: Qwen4DenseMatrix,
    /// Up projection, `[hc_count * hidden, hc_lowrank]`.
    pub input_mix_up: Qwen4DenseMatrix,
    /// Residual broadcast injection weights, BF16 `[hc_count, hc_count * hidden]`
    /// (`None` for the final `hyper_connection_mixer`).
    pub block_inject: Option<CudaSlice<bf16>>,
}

/// Per-Layer N-gram Embedding (PLE) weights (present on layer 1 for Qwen4-35B-A3B).
#[derive(Debug)]
pub struct PleWeights {
    /// Concatenated 128-shard FP8-E4M3 or BF16 n-gram table in pinned mapped host RAM
    /// (`[total_ngram_vocab, ple_head_dim]`).
    pub ngram_table: PleNgramTable,
    /// Hash multipliers `I64 [ngram_size]` (`[3]`).
    pub layer_multipliers: CudaSlice<i64>,
    /// Prime vocab sizes per head `I64 [ngram_heads]` (`[16]`).
    pub head_vocab_sizes: CudaSlice<i64>,
    /// Row offsets per head `I64 [ngram_heads]` (`[16]`).
    pub head_offsets: CudaSlice<i64>,
    /// Host mirror of `layer_multipliers` for CPU-side `mmap` PLE gather.
    pub layer_multipliers_host: Vec<i64>,
    /// Host mirror of `head_vocab_sizes` for CPU-side `mmap` PLE gather.
    pub head_vocab_sizes_host: Vec<i64>,
    /// Host mirror of `head_offsets` for CPU-side `mmap` PLE gather.
    pub head_offsets_host: Vec<i64>,
    /// Key projection, `[hc_hidden, ple_dim]`.
    pub key_proj: Qwen4DenseMatrix,
    /// Value projection, `[hidden, ple_dim]`.
    pub value_proj: Qwen4DenseMatrix,
    /// Grouped 1-centered RMSNorm on keys, BF16 `[hc_hidden]`.
    pub norm_key: CudaSlice<bf16>,
    /// Grouped 1-centered RMSNorm on queries (`hidden_states`), BF16 `[hc_hidden]`.
    pub norm_query: CudaSlice<bf16>,
    /// Grouped 1-centered RMSNorm before dilated conv, BF16 `[hc_hidden]`.
    pub norm_conv: CudaSlice<bf16>,
    /// Dilated depthwise conv1d weight, BF16 `[hc_hidden, ple_conv_kernel_size]`.
    pub conv1d: CudaSlice<bf16>,
    /// Lazily initialized direct-mapped host cache for hot decode/batch mmap PLE rows.
    pub(super) mmap_row_cache: Mutex<Option<PleRowCache>>,
}

/// Gated DeltaNet linear-attention layer weights.
#[derive(Debug)]
pub struct GatedDeltaNetWeights {
    /// `[conv_dim, hidden]`.
    pub in_proj_qkv: Qwen4DenseMatrix,
    /// `[value_dim, hidden]`.
    pub in_proj_z: Qwen4DenseMatrix,
    /// BF16 `[num_v_heads, hidden]`.
    pub in_proj_b: CudaSlice<bf16>,
    /// BF16 `[num_v_heads, hidden]`.
    pub in_proj_a: CudaSlice<bf16>,
    /// BF16 `[conv_dim, linear_conv_kernel_dim]`.
    pub conv1d: CudaSlice<bf16>,
    /// F32 `[num_v_heads]`.
    pub a_log: CudaSlice<f32>,
    /// F32 `[num_v_heads]`.
    pub dt_bias: CudaSlice<f32>,
    /// Gated RMSNorm weight (1-initialized, NOT `+1`), BF16 `[head_v_dim]`.
    pub norm: CudaSlice<bf16>,
    /// `[hidden, value_dim]`.
    pub out_proj: Qwen4DenseMatrix,
}

/// Qwen Sparse Attention (QSA) full-attention layer weights.
#[derive(Debug)]
pub struct QsaWeights {
    /// Combined query + gate projection, `[num_q_heads * head_dim * 2, hidden]`.
    pub q_proj: Qwen4DenseMatrix,
    /// `[num_kv_heads * head_dim, hidden]`.
    pub k_proj: Qwen4DenseMatrix,
    /// `[num_kv_heads * head_dim, hidden]`.
    pub v_proj: Qwen4DenseMatrix,
    /// `[hidden, num_q_heads * head_dim]`.
    pub o_proj: Qwen4DenseMatrix,
    /// 1-centered RMSNorm on Q heads, BF16 `[head_dim]`.
    pub q_norm: CudaSlice<bf16>,
    /// 1-centered RMSNorm on K heads, BF16 `[head_dim]`.
    pub k_norm: CudaSlice<bf16>,
    /// QSA indexer QK projection, `[(indexer_n_heads + indexer_kv_heads) * indexer_head_dim, hidden]`.
    pub idx_qk_proj: Qwen4DenseMatrix,
    /// 1-centered RMSNorm on indexer queries, BF16 `[indexer_head_dim]`.
    pub idx_q_norm: CudaSlice<bf16>,
    /// 1-centered RMSNorm on compressed indexer keys, BF16 `[indexer_head_dim]`.
    pub idx_k_norm: CudaSlice<bf16>,
}

/// Attention block weights for one Qwen 4 decoder layer.
#[derive(Debug)]
pub enum Qwen4AttnWeights {
    /// Gated DeltaNet linear attention.
    Linear(GatedDeltaNetWeights),
    /// Qwen Sparse Attention (QSA) + indexer.
    Full(QsaWeights),
}

/// Buffer stored either in GPU VRAM (`CudaSlice`) or in page-locked, device-mapped host RAM
/// (`HostMapped`, read directly by CUDA kernels over PCIe via UVA).
#[derive(Debug)]
pub enum DeviceOrHost<T> {
    /// Resident in GPU VRAM.
    Device(CudaSlice<T>),
    /// Resident in pinned, UVA-mapped host RAM.
    Host(HostMapped<T>),
}

impl<T> DeviceOrHost<T> {
    /// Device-accessible slice (either VRAM or UVA-mapped host RAM).
    #[must_use]
    pub fn slice(&self) -> &CudaSlice<T> {
        match self {
            Self::Device(s) => s,
            Self::Host(h) => h.slice(),
        }
    }

    /// Returns `true` if resident in GPU VRAM.
    #[must_use]
    pub const fn is_device(&self) -> bool {
        matches!(self, Self::Device(_))
    }

    /// Raw read-only host pointer if resident in mapped host RAM (`None` when in GPU VRAM).
    #[must_use]
    pub const fn host_ptr(&self) -> Option<*const T> {
        match self {
            Self::Device(_) => None,
            Self::Host(h) => Some(h.host_ptr()),
        }
    }

    /// Extracts the underlying GPU [`CudaSlice`], returning an error if this buffer is host-mapped.
    fn into_device(self) -> anyhow::Result<CudaSlice<T>> {
        match self {
            Self::Device(s) => Ok(s),
            Self::Host(_) => bail!("expected GPU-resident buffer, found host-mapped buffer"),
        }
    }
}

/// Device or host-mapped storage for one decoder layer's routed MoE experts.
#[derive(Debug)]
pub enum Qwen4RoutedExperts {
    /// Stacked ModelOpt NVFP4 routed experts (`weight` + `weight_scale` + `weight_scale_2`).
    Nvfp4 {
        /// Stacked NVFP4 routed gate weights, U8 `[num_experts, inter, hidden / 2]`.
        gate_w: DeviceOrHost<u8>,
        /// Stacked FP8-E4M3 block scales, U8 `[num_experts, inter, hidden / 16]`.
        gate_s: DeviceOrHost<u8>,
        /// Per-expert F32 outer scales (`weight_scale_2`), F32 `[num_experts]`.
        gate_s2: CudaSlice<f32>,
        /// Stacked NVFP4 routed up weights, U8 `[num_experts, inter, hidden / 2]`.
        up_w: DeviceOrHost<u8>,
        /// Stacked FP8-E4M3 block scales, U8 `[num_experts, inter, hidden / 16]`.
        up_s: DeviceOrHost<u8>,
        /// Per-expert F32 outer scales (`weight_scale_2`), F32 `[num_experts]`.
        up_s2: CudaSlice<f32>,
        /// Stacked NVFP4 routed down weights, U8 `[num_experts, hidden, inter / 2]`.
        down_w: DeviceOrHost<u8>,
        /// Stacked FP8-E4M3 block scales, U8 `[num_experts, hidden, inter / 16]`.
        down_s: DeviceOrHost<u8>,
        /// Per-expert F32 outer scales (`weight_scale_2`), F32 `[num_experts]`.
        down_s2: CudaSlice<f32>,
    },
    /// Asymmetric mixed-precision experts: NVFP4 `gate_proj`/`up_proj` + block-128×128 FP8
    /// `down_proj` (matches RCO sensitivity where `down_proj` is significantly more sensitive
    /// than `gate`/`up` while occupying only 1/3 of routed-expert bytes).
    Nvfp4GateUpFp8Down {
        /// Stacked NVFP4 routed gate weights, U8 `[num_experts, inter, hidden / 2]`.
        gate_w: DeviceOrHost<u8>,
        /// Stacked FP8-E4M3 block scales, U8 `[num_experts, inter, hidden / 16]`.
        gate_s: DeviceOrHost<u8>,
        /// Per-expert F32 outer scales (`weight_scale_2`), F32 `[num_experts]`.
        gate_s2: CudaSlice<f32>,
        /// Stacked NVFP4 routed up weights, U8 `[num_experts, inter, hidden / 2]`.
        up_w: DeviceOrHost<u8>,
        /// Stacked FP8-E4M3 block scales, U8 `[num_experts, inter, hidden / 16]`.
        up_s: DeviceOrHost<u8>,
        /// Per-expert F32 outer scales (`weight_scale_2`), F32 `[num_experts]`.
        up_s2: CudaSlice<f32>,
        /// Stacked FP8-E4M3 routed down weights, U8 `[num_experts, hidden, inter]`.
        down_w: DeviceOrHost<u8>,
        /// Block-128×128 F32 down inverse scales, `[num_experts, hidden/128, inter/128]`.
        down_s: CudaSlice<f32>,
    },
    /// Official block-128×128 FP8-E4M3 routed experts (`weight` + `weight_scale_inv`).
    Fp8Block128 {
        /// Stacked FP8-E4M3 routed gate weights, U8 `[num_experts, inter, hidden]`.
        gate_w: DeviceOrHost<u8>,
        /// Block-128×128 F32 gate inverse scales, `[num_experts, inter/128, hidden/128]`.
        gate_s: CudaSlice<f32>,
        /// Stacked FP8-E4M3 routed up weights, U8 `[num_experts, inter, hidden]`.
        up_w: DeviceOrHost<u8>,
        /// Block-128×128 F32 up inverse scales, `[num_experts, inter/128, hidden/128]`.
        up_s: CudaSlice<f32>,
        /// Stacked FP8-E4M3 routed down weights, U8 `[num_experts, hidden, inter]`.
        down_w: DeviceOrHost<u8>,
        /// Block-128×128 F32 down inverse scales, `[num_experts, hidden/128, inter/128]`.
        down_s: CudaSlice<f32>,
    },
    /// Official stacked BF16 routed experts (`gate_up_proj`, `down_proj`).
    Bf16 {
        /// Stacked gate+up weights, BF16 `[num_experts, 2 * inter, hidden]`.
        gate_up_w: DeviceOrHost<bf16>,
        /// Stacked down weights, BF16 `[num_experts, hidden, inter]`.
        down_w: DeviceOrHost<bf16>,
    },
    /// TurboNAX HINT4L (`L4G16-H256-B256F`) or HINT4XL (`L4G16M8-H256-B256F`) routed experts.
    Hint4 {
        /// HINT4L (16-row LUT, 4-bit selectors) or HINT4XL (256-row LUT, 8-bit selectors).
        variant: Hint4Variant,
        /// Paired-layout gate+up 4-bit codes, U8 `[num_experts, 2 * inter, hidden / 2]`.
        gate_up_w: DeviceOrHost<u8>,
        /// Gate+up LUT selectors, U8 `[num_experts, 2 * inter, sel_row_gu]`.
        gate_up_sel: DeviceOrHost<u8>,
        /// Row-major F32 `B256F` gate+up scales, `[num_experts, 2 * inter, hidden / 256]`.
        gate_up_s: CudaSlice<f32>,
        /// Paired-layout down 4-bit codes, U8 `[num_experts, hidden, inter / 2]`.
        down_w: DeviceOrHost<u8>,
        /// Down LUT selectors, U8 `[num_experts, hidden, sel_row_dn]`.
        down_sel: DeviceOrHost<u8>,
        /// Row-major F32 `B256F` down scales, `[num_experts, hidden, inter / 256]`.
        down_s: CudaSlice<f32>,
    },
}

impl Qwen4RoutedExperts {
    /// Returns `true` if this layer's routed experts reside in GPU VRAM rather than host RAM.
    #[must_use]
    pub const fn is_gpu_resident(&self) -> bool {
        match self {
            Self::Nvfp4 { gate_w, .. }
            | Self::Nvfp4GateUpFp8Down { gate_w, .. }
            | Self::Fp8Block128 { gate_w, .. } => gate_w.is_device(),
            Self::Bf16 { gate_up_w, .. } => gate_up_w.is_device(),
            Self::Hint4 { gate_up_w, .. } => gate_up_w.is_device(),
        }
    }
}

/// Routed experts + shared expert for one layer.
#[derive(Debug)]
pub struct Qwen4MoeWeights {
    /// Router projection, BF16 `[num_experts, hidden]` (always kept BF16 for exact routing).
    pub gate: CudaSlice<bf16>,
    /// Shared expert gate projection, `[shared_inter, hidden]`.
    pub shared_gate_proj: Qwen4DenseMatrix,
    /// Shared expert up projection, `[shared_inter, hidden]`.
    pub shared_up_proj: Qwen4DenseMatrix,
    /// Shared expert down projection, `[hidden, shared_inter]`.
    pub shared_down_proj: Qwen4DenseMatrix,
    /// Shared expert scalar gate, BF16 `[1, hidden]`.
    pub shared_expert_gate: CudaSlice<bf16>,
    /// Routed expert weights (BF16, block-128×128 FP8, or NVFP4).
    pub routed: Qwen4RoutedExperts,
}

/// All weights for one Qwen 4 decoder layer.
#[derive(Debug)]
pub struct Qwen4LayerWeights {
    /// Optional Per-Layer N-gram Embedding (layer 1).
    pub ple: Option<PleWeights>,
    /// Hyper-connection before/after attention.
    pub attn_hc: HyperConnectionWeights,
    /// Attention block (linear or full QSA).
    pub attn: Qwen4AttnWeights,
    /// Hyper-connection before/after MoE.
    pub mlp_hc: HyperConnectionWeights,
    /// MoE block (256 NVFP4 routed experts + BF16 shared expert).
    pub moe: Qwen4MoeWeights,
}

/// Copies little-endian BF16 bytes into a `bf16` destination slice using fast bulk copy on
/// little-endian hosts.
fn copy_le_bf16_bytes(bytes: &[u8], dst: &mut [bf16]) {
    debug_assert_eq!(bytes.len(), dst.len() * 2);
    #[cfg(target_endian = "little")]
    // SAFETY: `bf16` is `#[repr(transparent)]` over `u16` (2 bytes, little-endian matching
    // safetensors BF16); `bytes.len() == dst.len() * 2` and `dst` is uniquely borrowed.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.as_mut_ptr().cast::<u8>(), bytes.len());
    }
    #[cfg(not(target_endian = "little"))]
    for (out, &chunk) in dst.iter_mut().zip(bytes.as_chunks::<2>().0) {
        *out = bf16::from_le_bytes(chunk);
    }
}

pub(super) struct Loader<'a> {
    checkpoint: &'a Checkpoint,
    stream: &'a Arc<CudaStream>,
}

impl<'a> Loader<'a> {
    pub(super) const fn new(checkpoint: &'a Checkpoint, stream: &'a Arc<CudaStream>) -> Self {
        Self { checkpoint, stream }
    }

    fn raw(&self, name: &str) -> anyhow::Result<(Dtype, &[usize], &[u8])> {
        let entry = self
            .checkpoint
            .get(name)
            .with_context(|| format!("{name} missing from checkpoint"))?;
        Ok((entry.dtype, &entry.shape, self.checkpoint.bytes(entry)))
    }

    fn bf16_host(&self, name: &str, expected_shape: &[usize]) -> anyhow::Result<Vec<bf16>> {
        let (dtype, shape, bytes) = self.raw(name)?;
        ensure!(
            shape == expected_shape,
            "{name} has shape {shape:?}, expected {expected_shape:?}"
        );
        if dtype == Dtype::I8 && expected_shape.len() == 2 && expected_shape[1].is_multiple_of(256)
        {
            let rows = expected_shape[0];
            let k = expected_shape[1];
            let blocks_k = k / 256;
            let scale_name = name
                .strip_suffix(".weight")
                .map(|stem| format!("{stem}.scales"))
                .with_context(|| format!("HINT8 tensor {name} missing .weight suffix"))?;
            let scales = self.f32_vec(&scale_name, blocks_k * rows)?;
            return Ok(dequant_hint8_to_bf16(bytes, &scales, rows, k));
        }
        if dtype == Dtype::F8_E4M3 && expected_shape.len() == 2 {
            let rows = expected_shape[0];
            let k = expected_shape[1];
            if let Some(stem) = name.strip_suffix(".weight") {
                let mx_scale = format!("{stem}.weight_scale");
                if k.is_multiple_of(32) && self.checkpoint.get(&mx_scale).is_some() {
                    let (sd, ss, sb) = self.raw(&mx_scale)?;
                    ensure!(
                        sd == Dtype::U8 && ss == [rows, k / 32],
                        "{mx_scale} has {sd:?} {ss:?}, expected U8 [{rows}, {}]",
                        k / 32
                    );
                    return Ok(dequant_mxfp8_to_bf16(bytes, sb, rows, k));
                }
                let b128_scale = format!("{stem}.weight_scale_inv");
                if self.checkpoint.get(&b128_scale).is_some() {
                    let sb_r = rows.div_ceil(128);
                    let sb_k = k.div_ceil(128);
                    let scales = self.f32_vec(&b128_scale, sb_r * sb_k)?;
                    return Ok(dequant_fp8_b128_to_bf16(bytes, &scales, rows, k));
                }
            }
        }
        if dtype == Dtype::F32 {
            let values: Vec<bf16> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| bf16::from_f32(f32::from_le_bytes(c)))
                .collect();
            return Ok(values);
        }
        ensure!(
            dtype == Dtype::BF16,
            "{name} has dtype {dtype:?}, expected BF16"
        );
        let values: Vec<bf16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c))
            .collect();
        Ok(values)
    }

    pub(super) fn bf16(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> anyhow::Result<CudaSlice<bf16>> {
        let values = self.bf16_host(name, expected_shape)?;
        self.stream
            .clone_htod(&values)
            .with_context(|| format!("uploading {name}"))
    }

    pub(super) fn dense_bf16(
        &self,
        name: &str,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<Qwen4DenseMatrix> {
        Ok(Qwen4DenseMatrix::bf16(
            self.bf16(name, &[rows, k])?,
            rows,
            k,
        ))
    }

    pub(super) fn bf16_mapped(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> anyhow::Result<HostMapped<bf16>> {
        let values = self.bf16_host(name, expected_shape)?;
        HostMapped::new(self.stream, &values)
            .with_context(|| format!("allocating HostMapped buffer for {name}"))
    }

    /// Streams a large BF16 tensor directly to device memory in bounded host chunks to avoid
    /// multi-GiB temporary heap allocations.
    fn bf16_chunked(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> anyhow::Result<CudaSlice<bf16>> {
        let (dtype, shape, bytes) = self.raw(name)?;
        ensure!(
            dtype == Dtype::BF16,
            "{name} has dtype {dtype:?}, expected BF16"
        );
        ensure!(
            shape == expected_shape,
            "{name} has shape {shape:?}, expected {expected_shape:?}"
        );
        let total_elems: usize = expected_shape.iter().product();
        ensure!(
            bytes.len() == total_elems * 2,
            "{name} byte length {} != expected {}",
            bytes.len(),
            total_elems * 2
        );
        let mut dev = self
            .stream
            .alloc_zeros::<bf16>(total_elems)
            .with_context(|| format!("allocating {name} ({total_elems} bf16)"))?;
        // 32M bf16 = 64 MiB staging buffer per chunk.
        let chunk_elems = (32 * 1024 * 1024usize).min(total_elems.max(1));
        let mut staging = vec![bf16::ZERO; chunk_elems];
        let mut offset = 0usize;
        while offset < total_elems {
            let n = (total_elems - offset).min(chunk_elems);
            copy_le_bf16_bytes(&bytes[offset * 2..(offset + n) * 2], &mut staging[..n]);
            self.stream
                .memcpy_htod(&staging[..n], &mut dev.slice_mut(offset..offset + n))
                .with_context(|| format!("uploading {name} chunk at {offset}"))?;
            offset += n;
        }
        self.stream.synchronize()?;
        Ok(dev)
    }

    fn f32_vec(&self, name: &str, expected_len: usize) -> anyhow::Result<Vec<f32>> {
        let (dtype, shape, bytes) = self.raw(name)?;
        let len: usize = shape.iter().product();
        ensure!(
            len == expected_len,
            "{name} has {len} elements ({shape:?}), expected {expected_len}"
        );
        match dtype {
            Dtype::F32 => Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()),
            Dtype::BF16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_le_bytes(c).to_f32())
                .collect()),
            other => bail!("{name} has unsupported scalar/vector dtype {other:?}"),
        }
    }

    fn f32_scalar(&self, name: &str) -> anyhow::Result<f32> {
        let vals = self.f32_vec(name, 1)?;
        Ok(vals[0])
    }

    fn f32_slice(&self, name: &str, expected_len: usize) -> anyhow::Result<CudaSlice<f32>> {
        let vals = self.f32_vec(name, expected_len)?;
        self.stream
            .clone_htod(&vals)
            .with_context(|| format!("uploading {name}"))
    }

    fn i64_vec(&self, name: &str, expected_len: usize) -> anyhow::Result<Vec<i64>> {
        let (dtype, shape, bytes) = self.raw(name)?;
        ensure!(
            dtype == Dtype::I64,
            "{name} has dtype {dtype:?}, expected I64"
        );
        let len: usize = shape.iter().product();
        ensure!(
            len == expected_len,
            "{name} has {len} elements ({shape:?}), expected {expected_len}"
        );
        Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_le_bytes(c))
            .collect())
    }

    fn i64_slice_and_host(
        &self,
        name: &str,
        expected_len: usize,
    ) -> anyhow::Result<(CudaSlice<i64>, Vec<i64>)> {
        let vals = self.i64_vec(name, expected_len)?;
        let dev = self
            .stream
            .clone_htod(&vals)
            .with_context(|| format!("uploading {name}"))?;
        Ok((dev, vals))
    }

    pub(super) fn load_hc_dims(
        &self,
        prefix: &str,
        hc_count: usize,
        hc_lowrank: usize,
        hc_h: usize,
        has_inject: bool,
    ) -> anyhow::Result<HyperConnectionWeights> {
        let hc_norm = self.bf16(&format!("{prefix}.hc_norm.weight"), &[hc_h])?;
        let input_mix_down = self.dense_bf16(
            &format!("{prefix}.input_mix_weight_down.weight"),
            hc_lowrank,
            hc_h,
        )?;
        let input_mix_up = self.dense_bf16(
            &format!("{prefix}.input_mix_weight_up.weight"),
            hc_h,
            hc_lowrank,
        )?;
        let block_inject = if has_inject {
            Some(self.bf16(
                &format!("{prefix}.block_inject_weight.weight"),
                &[hc_count, hc_h],
            )?)
        } else {
            None
        };
        Ok(HyperConnectionWeights {
            hc_norm,
            input_mix_down,
            input_mix_up,
            block_inject,
        })
    }

    fn load_hc(
        &self,
        prefix: &str,
        cfg: &Qwen4Config,
        has_inject: bool,
    ) -> anyhow::Result<HyperConnectionWeights> {
        self.load_hc_dims(
            prefix,
            cfg.hc_count,
            cfg.hc_lowrank,
            cfg.hc_hidden_size(),
            has_inject,
        )
    }

    fn resolve_external_ple_checkpoint(&self) -> anyhow::Result<Option<Checkpoint>> {
        if let Ok(dir) = std::env::var("SIPHON_PLE_DIR") {
            let p = std::path::PathBuf::from(&dir);
            if p.is_dir() {
                return Ok(Some(Checkpoint::open(&p).with_context(|| {
                    format!("opening external PLE checkpoint from SIPHON_PLE_DIR={dir}")
                })?));
            }
        }
        let Some(base_dir) = self.checkpoint.dir() else {
            return Ok(None);
        };
        let mut candidates = Vec::new();
        let cfg_path = base_dir.join("config.json");
        if let Ok(text) = std::fs::read_to_string(&cfg_path)
            && let Ok(json) = serde_json::from_str::<serde_json::Value>(&text)
            && let Some(dir_name) = json
                .get("ple_ngram_table")
                .and_then(|v| v.get("dir"))
                .and_then(serde_json::Value::as_str)
        {
            candidates.push(base_dir.join(dir_name));
            if let Some(parent) = base_dir.parent() {
                candidates.push(parent.join(dir_name));
                candidates.push(parent.join(dir_name.to_ascii_lowercase()));
            }
        }
        if let Some(parent) = base_dir.parent() {
            candidates.push(parent.join("Qwen4-35B-A3B-NGRAM-HINT4XL"));
            candidates.push(parent.join("qwen4-35b-a3b-ngram-hint4xl"));
        }
        for cand in candidates {
            if cand.is_dir() {
                return Ok(Some(Checkpoint::open(&cand).with_context(|| {
                    format!("opening sibling PLE checkpoint {}", cand.display())
                })?));
            }
        }
        Ok(None)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "validates and loads 128-shard FP8, BF16, or HINT4XL PLE tables in pinned or mmap mode"
    )]
    fn load_ple_ngram_table(
        &self,
        prefix: &str,
        cfg: &Qwen4Config,
        use_mmap: bool,
    ) -> anyhow::Result<PleNgramTable> {
        let head_dim = cfg.ple_head_dim();
        let parts = cfg.split_ngram_parts;
        ensure!(parts > 0, "split_ngram_parts must be positive");

        let shard0_name = format!("{prefix}.ple_embedding.ngram_embedding.shard_0.weight");
        let external_ckpt;
        let ple_ckpt = if self.checkpoint.get(&shard0_name).is_some() {
            self.checkpoint
        } else if let Some(ext) = self.resolve_external_ple_checkpoint()? {
            external_ckpt = ext;
            &external_ckpt
        } else {
            bail!(
                "{shard0_name} missing from checkpoint (set SIPHON_PLE_DIR or place the sibling \
                 NGRAM-HINT4XL directory next to the model)"
            );
        };
        let first_entry = ple_ckpt
            .get(&shard0_name)
            .with_context(|| format!("{shard0_name} missing from PLE checkpoint"))?;
        let first_dtype = first_entry.dtype;
        let first_cols = first_entry.shape.get(1).copied().unwrap_or(0);

        #[cfg(unix)]
        let pread_index = if use_mmap
            || (first_dtype == Dtype::U8 && first_cols == 76)
            || (first_dtype == Dtype::U8
                && head_dim.is_multiple_of(16)
                && first_cols == head_dim / 2)
        {
            // Pre-spawn persistent PLE I/O workers at load time so the first prefill chunk
            // incurs zero thread-creation latency.
            let _ = PleIoPool::global();
            ple_ckpt
                .dir()
                .map(build_ple_pread_index)
                .unwrap_or_default()
        } else {
            std::collections::HashMap::new()
        };

        if first_dtype == Dtype::U8 && first_cols == 76 {
            ensure!(
                head_dim == 128,
                "HINT4XL PLE table (76 B/row) requires ple_head_dim=128, got {head_dim}"
            );
            let mut mmap_shards = Vec::with_capacity(parts);
            #[cfg(unix)]
            let mut pread_shards = Vec::with_capacity(parts);
            let mut row_starts = Vec::with_capacity(parts + 1);
            row_starts.push(0);
            let mut cum_rows = 0usize;
            for s in 0..parts {
                let name = format!("{prefix}.ple_embedding.ngram_embedding.shard_{s}.weight");
                let entry = ple_ckpt
                    .get(&name)
                    .with_context(|| format!("{name} missing from PLE checkpoint"))?;
                ensure!(
                    entry.dtype == Dtype::U8 && entry.shape.len() == 2 && entry.shape[1] == 76,
                    "{name} has {:?} {:?}, expected U8 [*, 76]",
                    entry.dtype,
                    entry.shape
                );
                let slice = ple_ckpt.mmap_slice(entry);
                slice.advise_random();
                mmap_shards.push(slice);
                #[cfg(unix)]
                pread_shards.push(pread_index.get(&name).cloned());
                cum_rows += entry.shape[0];
                row_starts.push(cum_rows);
            }
            return Ok(PleNgramTable::MmapHint4XL {
                shards: MmapPleShards {
                    shards: mmap_shards,
                    #[cfg(unix)]
                    pread_shards,
                    row_starts,
                    row_bytes: 76,
                },
            });
        }

        let shard0_scale_name =
            format!("{prefix}.ple_embedding.ngram_embedding.shard_0.weight_scale");
        if first_dtype == Dtype::U8
            && head_dim.is_multiple_of(16)
            && first_cols == head_dim / 2
            && ple_ckpt.get(&shard0_scale_name).is_some()
        {
            let ple_loader = Loader {
                checkpoint: ple_ckpt,
                stream: self.stream,
            };
            let weight_scale_2 = ple_loader.f32_scalar(&format!(
                "{prefix}.ple_embedding.ngram_embedding.weight_scale_2"
            ))?;
            let mut mmap_shards = Vec::with_capacity(parts);
            let mut scale_mmap_shards = Vec::with_capacity(parts);
            #[cfg(unix)]
            let mut pread_shards = Vec::with_capacity(parts);
            #[cfg(unix)]
            let mut scale_pread_shards = Vec::with_capacity(parts);
            let mut row_starts = Vec::with_capacity(parts + 1);
            row_starts.push(0);
            let mut cum_rows = 0usize;
            for s in 0..parts {
                let w_name = format!("{prefix}.ple_embedding.ngram_embedding.shard_{s}.weight");
                let w_entry = ple_ckpt
                    .get(&w_name)
                    .with_context(|| format!("{w_name} missing from PLE checkpoint"))?;
                ensure!(
                    w_entry.dtype == Dtype::U8
                        && w_entry.shape.len() == 2
                        && w_entry.shape[1] == head_dim / 2,
                    "{w_name} has {:?} {:?}, expected U8 [*, {}]",
                    w_entry.dtype,
                    w_entry.shape,
                    head_dim / 2
                );
                let sc_name =
                    format!("{prefix}.ple_embedding.ngram_embedding.shard_{s}.weight_scale");
                let sc_entry = ple_ckpt
                    .get(&sc_name)
                    .with_context(|| format!("{sc_name} missing from PLE checkpoint"))?;
                ensure!(
                    (sc_entry.dtype == Dtype::F8_E4M3 || sc_entry.dtype == Dtype::U8)
                        && sc_entry.shape == [w_entry.shape[0], head_dim / 16],
                    "{sc_name} has {:?} {:?}, expected F8_E4M3 [{}, {}]",
                    sc_entry.dtype,
                    sc_entry.shape,
                    w_entry.shape[0],
                    head_dim / 16
                );
                let w_slice = ple_ckpt.mmap_slice(w_entry);
                w_slice.advise_random();
                let sc_slice = ple_ckpt.mmap_slice(sc_entry);
                sc_slice.advise_random();
                mmap_shards.push(w_slice);
                scale_mmap_shards.push(sc_slice);
                #[cfg(unix)]
                pread_shards.push(pread_index.get(&w_name).cloned());
                #[cfg(unix)]
                scale_pread_shards.push(pread_index.get(&sc_name).cloned());
                cum_rows += w_entry.shape[0];
                row_starts.push(cum_rows);
            }
            return Ok(PleNgramTable::MmapNvfp4 {
                shards: MmapPleShards {
                    shards: mmap_shards,
                    #[cfg(unix)]
                    pread_shards,
                    row_starts: row_starts.clone(),
                    row_bytes: head_dim / 2,
                },
                scale_shards: MmapPleShards {
                    shards: scale_mmap_shards,
                    #[cfg(unix)]
                    pread_shards: scale_pread_shards,
                    row_starts,
                    row_bytes: head_dim / 16,
                },
                weight_scale_2,
            });
        }

        let ple_loader = Loader {
            checkpoint: ple_ckpt,
            stream: self.stream,
        };
        let mut shard_names = Vec::with_capacity(parts);
        match first_dtype {
            Dtype::F8_E4M3 | Dtype::U8 => {
                let mut total_bytes = 0usize;
                let mut mmap_shards = Vec::with_capacity(if use_mmap { parts } else { 0 });
                #[cfg(unix)]
                let mut pread_shards = Vec::with_capacity(if use_mmap { parts } else { 0 });
                let mut row_starts = Vec::with_capacity(if use_mmap { parts + 1 } else { 0 });
                if use_mmap {
                    row_starts.push(0);
                }
                let mut cum_rows = 0usize;
                for s in 0..parts {
                    let name = format!("{prefix}.ple_embedding.ngram_embedding.shard_{s}.weight");
                    let entry = ple_ckpt
                        .get(&name)
                        .with_context(|| format!("{name} missing from checkpoint"))?;
                    ensure!(
                        entry.dtype == Dtype::F8_E4M3 || entry.dtype == Dtype::U8,
                        "{name} has dtype {:?}, expected F8_E4M3 or U8",
                        entry.dtype
                    );
                    ensure!(
                        entry.shape.len() == 2 && entry.shape[1] == head_dim,
                        "{name} has shape {:?}, expected [*, {head_dim}]",
                        entry.shape
                    );
                    ensure!(
                        entry.byte_len() == entry.shape[0] * head_dim,
                        "{name} byte length {} != expected {}",
                        entry.byte_len(),
                        entry.shape[0] * head_dim
                    );
                    total_bytes += entry.byte_len();
                    if use_mmap {
                        let slice = ple_ckpt.mmap_slice(entry);
                        slice.advise_random();
                        mmap_shards.push(slice);
                        #[cfg(unix)]
                        pread_shards.push(pread_index.get(&name).cloned());
                        cum_rows += entry.shape[0];
                        row_starts.push(cum_rows);
                    } else {
                        shard_names.push(name);
                    }
                }
                let weight_scale = ple_loader.f32_scalar(&format!(
                    "{prefix}.ple_embedding.ngram_embedding.weight_scale"
                ))?;
                if use_mmap {
                    return Ok(PleNgramTable::MmapFp8 {
                        shards: MmapPleShards {
                            shards: mmap_shards,
                            #[cfg(unix)]
                            pread_shards,
                            row_starts,
                            row_bytes: head_dim,
                        },
                        weight_scale,
                    });
                }
                let data = HostMapped::from_writer(self.stream, total_bytes, |dst| {
                    let mut offset = 0usize;
                    for name in &shard_names {
                        let (_, _, bytes) = ple_loader.raw(name)?;
                        dst[offset..offset + bytes.len()].copy_from_slice(bytes);
                        offset += bytes.len();
                    }
                    Ok(())
                })
                .context("loading 128-shard FP8 PLE n-gram table into pinned host memory")?;
                Ok(PleNgramTable::Fp8 { data, weight_scale })
            }
            Dtype::BF16 => {
                let mut total_elems = 0usize;
                let mut mmap_shards = Vec::with_capacity(if use_mmap { parts } else { 0 });
                #[cfg(unix)]
                let mut pread_shards = Vec::with_capacity(if use_mmap { parts } else { 0 });
                let mut row_starts = Vec::with_capacity(if use_mmap { parts + 1 } else { 0 });
                if use_mmap {
                    row_starts.push(0);
                }
                let mut cum_rows = 0usize;
                for s in 0..parts {
                    let name = format!("{prefix}.ple_embedding.ngram_embedding.shard_{s}.weight");
                    let entry = ple_ckpt
                        .get(&name)
                        .with_context(|| format!("{name} missing from checkpoint"))?;
                    ensure!(
                        entry.dtype == Dtype::BF16,
                        "{name} has dtype {:?}, expected BF16",
                        entry.dtype
                    );
                    ensure!(
                        entry.shape.len() == 2 && entry.shape[1] == head_dim,
                        "{name} has shape {:?}, expected [*, {head_dim}]",
                        entry.shape
                    );
                    let elems = entry.shape[0] * entry.shape[1];
                    ensure!(
                        entry.byte_len() == elems * 2,
                        "{name} byte length {} != expected {}",
                        entry.byte_len(),
                        elems * 2
                    );
                    total_elems += elems;
                    if use_mmap {
                        let slice = ple_ckpt.mmap_slice(entry);
                        slice.advise_random();
                        mmap_shards.push(slice);
                        #[cfg(unix)]
                        pread_shards.push(pread_index.get(&name).cloned());
                        cum_rows += entry.shape[0];
                        row_starts.push(cum_rows);
                    } else {
                        shard_names.push(name);
                    }
                }
                if use_mmap {
                    return Ok(PleNgramTable::MmapBf16 {
                        shards: MmapPleShards {
                            shards: mmap_shards,
                            #[cfg(unix)]
                            pread_shards,
                            row_starts,
                            row_bytes: head_dim * 2,
                        },
                    });
                }
                let data = HostMapped::from_writer(self.stream, total_elems, |dst| {
                    let mut offset = 0usize;
                    for name in &shard_names {
                        let (_, shape, bytes) = ple_loader.raw(name)?;
                        let elems = shape[0] * shape[1];
                        copy_le_bf16_bytes(bytes, &mut dst[offset..offset + elems]);
                        offset += elems;
                    }
                    Ok(())
                })
                .context("loading 128-shard BF16 PLE n-gram table into pinned host memory")?;
                Ok(PleNgramTable::Bf16 { data })
            }
            other => bail!("{shard0_name} has unsupported PLE dtype {other:?}"),
        }
    }

    fn load_ple(
        &self,
        prefix: &str,
        cfg: &Qwen4Config,
        use_mmap: bool,
    ) -> anyhow::Result<PleWeights> {
        let ngram_heads = cfg.ple_ngram_heads();
        let ngram_table = self.load_ple_ngram_table(prefix, cfg, use_mmap)?;

        let (layer_multipliers, layer_multipliers_host) = self.i64_slice_and_host(
            &format!("{prefix}.ple_embedding.layer_multipliers"),
            cfg.ngram_size,
        )?;
        let (head_vocab_sizes, head_vocab_sizes_host) = self.i64_slice_and_host(
            &format!("{prefix}.ple_embedding.ngram_heads_vocab_sizes"),
            ngram_heads,
        )?;
        let (head_offsets, head_offsets_host) = self.i64_slice_and_host(
            &format!("{prefix}.ple_embedding.ngram_heads_offsets"),
            ngram_heads,
        )?;

        let hc_h = cfg.hc_hidden_size();
        let ple_dim = cfg.ple_dim();
        let key_proj = self.dense_bf16(&format!("{prefix}.key_proj.weight"), hc_h, ple_dim)?;
        let value_proj = self.dense_bf16(
            &format!("{prefix}.value_proj.weight"),
            cfg.hidden_size,
            ple_dim,
        )?;
        let norm_key = self.bf16(&format!("{prefix}.norm_key.weight"), &[hc_h])?;
        let norm_query = self.bf16(&format!("{prefix}.norm_query.weight"), &[hc_h])?;
        let norm_conv = self.bf16(&format!("{prefix}.norm_conv.weight"), &[hc_h])?;
        let conv1d = self.bf16(
            &format!("{prefix}.conv1d.weight"),
            &[hc_h, 1, cfg.ple_conv_kernel_size],
        )?;

        Ok(PleWeights {
            ngram_table,
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            layer_multipliers_host,
            head_vocab_sizes_host,
            head_offsets_host,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d,
            mmap_row_cache: Mutex::new(None),
        })
    }

    fn load_gdn(&self, prefix: &str, cfg: &Qwen4Config) -> anyhow::Result<GatedDeltaNetWeights> {
        let h = cfg.hidden_size;
        let conv_dim = cfg.linear_conv_dim();
        let v_dim = cfg.linear_value_dim();
        let nv = cfg.linear_num_value_heads;
        Ok(GatedDeltaNetWeights {
            in_proj_qkv: self.dense_bf16(&format!("{prefix}.in_proj_qkv.weight"), conv_dim, h)?,
            in_proj_z: self.dense_bf16(&format!("{prefix}.in_proj_z.weight"), v_dim, h)?,
            in_proj_b: self.bf16(&format!("{prefix}.in_proj_b.weight"), &[nv, h])?,
            in_proj_a: self.bf16(&format!("{prefix}.in_proj_a.weight"), &[nv, h])?,
            conv1d: self.bf16(
                &format!("{prefix}.conv1d.weight"),
                &[conv_dim, 1, cfg.linear_conv_kernel_dim],
            )?,
            a_log: self.f32_slice(&format!("{prefix}.A_log"), nv)?,
            dt_bias: self.f32_slice(&format!("{prefix}.dt_bias"), nv)?,
            norm: self.bf16(
                &format!("{prefix}.norm.weight"),
                &[cfg.linear_value_head_dim],
            )?,
            out_proj: self.dense_bf16(&format!("{prefix}.out_proj.weight"), h, v_dim)?,
        })
    }

    fn load_qsa(&self, prefix: &str, cfg: &Qwen4Config) -> anyhow::Result<QsaWeights> {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        Ok(QsaWeights {
            q_proj: self.dense_bf16(&format!("{prefix}.q_proj.weight"), q_dim * 2, h)?,
            k_proj: self.dense_bf16(&format!("{prefix}.k_proj.weight"), kv_dim, h)?,
            v_proj: self.dense_bf16(&format!("{prefix}.v_proj.weight"), kv_dim, h)?,
            o_proj: self.dense_bf16(&format!("{prefix}.o_proj.weight"), h, q_dim)?,
            q_norm: self.bf16(&format!("{prefix}.q_norm.weight"), &[cfg.head_dim])?,
            k_norm: self.bf16(&format!("{prefix}.k_norm.weight"), &[cfg.head_dim])?,
            idx_qk_proj: self.dense_bf16(
                &format!("{prefix}.indexer.index_qk_proj.weight"),
                idx_dim,
                h,
            )?,
            idx_q_norm: self.bf16(
                &format!("{prefix}.indexer.q_layernorm.weight"),
                &[cfg.indexer_head_dim],
            )?,
            idx_k_norm: self.bf16(
                &format!("{prefix}.indexer.k_layernorm.weight"),
                &[cfg.indexer_head_dim],
            )?,
        })
    }

    fn bf16_chunked_or_host(
        &self,
        name: &str,
        expected_shape: &[usize],
        offload: bool,
    ) -> anyhow::Result<DeviceOrHost<bf16>> {
        if !offload {
            return Ok(DeviceOrHost::Device(
                self.bf16_chunked(name, expected_shape)?,
            ));
        }
        let (dtype, shape, bytes) = self.raw(name)?;
        ensure!(
            dtype == Dtype::BF16,
            "{name} has dtype {dtype:?}, expected BF16"
        );
        ensure!(
            shape == expected_shape,
            "{name} has shape {shape:?}, expected {expected_shape:?}"
        );
        let total_elems: usize = expected_shape.iter().product();
        ensure!(
            bytes.len() == total_elems * 2,
            "{name} byte length {} != expected {}",
            bytes.len(),
            total_elems * 2
        );
        let mapped = HostMapped::from_writer(self.stream, total_elems, |dst| {
            copy_le_bf16_bytes(bytes, dst);
            Ok(())
        })
        .with_context(|| format!("offloading {name} into pinned host memory"))?;
        Ok(DeviceOrHost::Host(mapped))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "stacks per-expert NVFP4 weights, scales, and residency flags in one pass"
    )]
    fn stack_nvfp4_proj(
        &self,
        mlp_prefix: &str,
        proj: &str,
        num_experts: usize,
        rows: usize,
        cols: usize,
        offload: bool,
        cacheable_host: bool,
    ) -> anyhow::Result<(DeviceOrHost<u8>, DeviceOrHost<u8>, CudaSlice<f32>)> {
        let w_bytes_each = rows * (cols / 2);
        let s_bytes_each = rows * (cols / 16);
        let mut all_w = vec![0u8; num_experts * w_bytes_each];
        let mut all_s = vec![0u8; num_experts * s_bytes_each];
        let mut all_s2 = Vec::with_capacity(num_experts);

        for e in 0..num_experts {
            let base = format!("{mlp_prefix}.experts.{e}.{proj}");
            let raw = parse_nvfp4_slices(self.checkpoint, &base, rows, cols)?;
            all_w[e * w_bytes_each..(e + 1) * w_bytes_each].copy_from_slice(raw.weight);
            all_s[e * s_bytes_each..(e + 1) * s_bytes_each].copy_from_slice(raw.scale);
            all_s2.push(raw.gs2);
        }

        let place = |data: &[u8], suffix: &str| -> anyhow::Result<DeviceOrHost<u8>> {
            if offload {
                let mapped = if cacheable_host {
                    HostMapped::new_cacheable(self.stream, data)
                } else {
                    HostMapped::new(self.stream, data)
                }
                .with_context(|| format!("offloading {mlp_prefix}.{proj}.{suffix}"))?;
                Ok(DeviceOrHost::Host(mapped))
            } else {
                Ok(DeviceOrHost::Device(
                    self.stream
                        .clone_htod(data)
                        .with_context(|| format!("uploading {mlp_prefix}.{proj}.{suffix}"))?,
                ))
            }
        };
        let w_buf = place(&all_w, "weight")?;
        let s_buf = place(&all_s, "weight_scale")?;
        let dev_s2 = self
            .stream
            .clone_htod(&all_s2)
            .with_context(|| format!("uploading {mlp_prefix}.{proj}.weight_scale_2"))?;
        Ok((w_buf, s_buf, dev_s2))
    }

    fn stack_fp8_b128_proj(
        &self,
        mlp_prefix: &str,
        proj: &str,
        num_experts: usize,
        rows: usize,
        cols: usize,
        offload: bool,
    ) -> anyhow::Result<(DeviceOrHost<u8>, CudaSlice<f32>)> {
        let w_bytes_each = rows * cols;
        let s_rows = rows.div_ceil(128);
        let s_cols = cols.div_ceil(128);
        let s_elems_each = s_rows * s_cols;
        let mut all_w = vec![0u8; num_experts * w_bytes_each];
        let mut all_s = Vec::with_capacity(num_experts * s_elems_each);

        for e in 0..num_experts {
            let base = format!("{mlp_prefix}.experts.{e}.{proj}");
            let (wd, ws, wb) = self.raw(&format!("{base}.weight"))?;
            ensure!(
                (wd == Dtype::F8_E4M3 || wd == Dtype::U8) && ws == [rows, cols],
                "{base}.weight has {wd:?} {ws:?}, expected F8_E4M3 [{rows}, {cols}]"
            );
            all_w[e * w_bytes_each..(e + 1) * w_bytes_each].copy_from_slice(wb);

            let scale_name = format!("{base}.weight_scale_inv");
            let (_, ss, _) = self.raw(&scale_name)?;
            ensure!(
                ss == [s_rows, s_cols],
                "{scale_name} has shape {ss:?}, expected [{s_rows}, {s_cols}]"
            );
            let sv = self.f32_vec(&scale_name, s_elems_each)?;
            all_s.extend_from_slice(&sv);
        }

        let w_buf = if offload {
            DeviceOrHost::Host(
                HostMapped::new(self.stream, &all_w)
                    .with_context(|| format!("offloading {mlp_prefix}.{proj}.weight (FP8-b128)"))?,
            )
        } else {
            DeviceOrHost::Device(
                self.stream
                    .clone_htod(&all_w)
                    .with_context(|| format!("uploading {mlp_prefix}.{proj}.weight (FP8-b128)"))?,
            )
        };
        let dev_s = self
            .stream
            .clone_htod(&all_s)
            .with_context(|| format!("uploading {mlp_prefix}.{proj}.weight_scale_inv"))?;
        Ok((w_buf, dev_s))
    }

    fn load_hint4_proj(
        &self,
        base: &str,
        num_experts: usize,
        rows: usize,
        cols: usize,
        variant: Hint4Variant,
        offload: bool,
    ) -> anyhow::Result<(DeviceOrHost<u8>, DeviceOrHost<u8>, CudaSlice<f32>)> {
        let w_name = format!("{base}.weight");
        let (wd, ws, wb) = self.raw(&w_name)?;
        ensure!(
            wd == Dtype::U8 && ws == [num_experts, rows, cols / 2],
            "{w_name} has {wd:?} {ws:?}, expected U8 [{num_experts}, {rows}, {}]",
            cols / 2
        );
        let sel_cols = variant.selector_bytes_per_row(cols);
        let sel_name = format!("{base}.mscales");
        let (sd, ss, sb) = self.raw(&sel_name)?;
        ensure!(
            sd == Dtype::U8 && ss == [num_experts, rows, sel_cols],
            "{sel_name} has {sd:?} {ss:?}, expected U8 [{num_experts}, {rows}, {sel_cols}]"
        );
        let sc_name = format!("{base}.scales");
        let blocks_k = cols / 256;
        let (_, sc_shape, _) = self.raw(&sc_name)?;
        ensure!(
            sc_shape == [num_experts, rows, blocks_k],
            "{sc_name} has shape {sc_shape:?}, expected [{num_experts}, {rows}, {blocks_k}]"
        );
        let sc_vals = self.f32_vec(&sc_name, num_experts * rows * blocks_k)?;

        let w_buf = if offload {
            DeviceOrHost::Host(
                HostMapped::from_writer(self.stream, wb.len(), |dst| {
                    repack_hint4_codes_paired_into(wb, dst);
                    Ok(())
                })
                .with_context(|| format!("offloading {w_name}"))?,
            )
        } else {
            let mut paired = vec![0u8; wb.len()];
            repack_hint4_codes_paired_into(wb, &mut paired);
            DeviceOrHost::Device(
                self.stream
                    .clone_htod(&paired)
                    .with_context(|| format!("uploading {w_name}"))?,
            )
        };
        let sel_buf = if offload {
            DeviceOrHost::Host(
                HostMapped::new(self.stream, sb)
                    .with_context(|| format!("offloading {sel_name}"))?,
            )
        } else {
            DeviceOrHost::Device(
                self.stream
                    .clone_htod(sb)
                    .with_context(|| format!("uploading {sel_name}"))?,
            )
        };
        let dev_sc = self
            .stream
            .clone_htod(&sc_vals)
            .with_context(|| format!("uploading {sc_name}"))?;
        Ok((w_buf, sel_buf, dev_sc))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches across HINT4L/HINT4XL, NVFP4, FP8, and BF16 expert checkpoint formats"
    )]
    fn load_routed_experts(
        &self,
        prefix: &str,
        ne: usize,
        inter: usize,
        h: usize,
        offload: bool,
        cacheable_host: bool,
    ) -> anyhow::Result<Qwen4RoutedExperts> {
        if let Some(mscales_entry) = self
            .checkpoint
            .get(&format!("{prefix}.experts.gate_up_proj.mscales"))
        {
            let variant = match mscales_entry.shape.get(2).copied() {
                Some(c) if c == h / 16 => Hint4Variant::Hint4XL,
                Some(c) if c == h / 32 => Hint4Variant::Hint4L,
                other => bail!(
                    "{prefix}.experts.gate_up_proj.mscales has unexpected last dim {other:?} for h={h}"
                ),
            };
            let (gate_up_w, gate_up_sel, gate_up_s) = self.load_hint4_proj(
                &format!("{prefix}.experts.gate_up_proj"),
                ne,
                2 * inter,
                h,
                variant,
                offload,
            )?;
            let (down_w, down_sel, down_s) = self.load_hint4_proj(
                &format!("{prefix}.experts.down_proj"),
                ne,
                h,
                inter,
                variant,
                offload,
            )?;
            Ok(Qwen4RoutedExperts::Hint4 {
                variant,
                gate_up_w,
                gate_up_sel,
                gate_up_s,
                down_w,
                down_sel,
                down_s,
            })
        } else if self
            .checkpoint
            .get(&format!("{prefix}.experts.gate_up_proj"))
            .is_some()
        {
            let gate_up_w = self.bf16_chunked_or_host(
                &format!("{prefix}.experts.gate_up_proj"),
                &[ne, 2 * inter, h],
                offload,
            )?;
            let down_w = self.bf16_chunked_or_host(
                &format!("{prefix}.experts.down_proj"),
                &[ne, h, inter],
                offload,
            )?;
            Ok(Qwen4RoutedExperts::Bf16 { gate_up_w, down_w })
        } else if self
            .checkpoint
            .get(&format!("{prefix}.experts.0.gate_proj.weight_scale_inv"))
            .is_some()
        {
            let (gate_w, gate_s) =
                self.stack_fp8_b128_proj(prefix, "gate_proj", ne, inter, h, offload)?;
            let (up_w, up_s) =
                self.stack_fp8_b128_proj(prefix, "up_proj", ne, inter, h, offload)?;
            let (down_w, down_s) =
                self.stack_fp8_b128_proj(prefix, "down_proj", ne, h, inter, offload)?;
            Ok(Qwen4RoutedExperts::Fp8Block128 {
                gate_w,
                gate_s,
                up_w,
                up_s,
                down_w,
                down_s,
            })
        } else if self
            .checkpoint
            .get(&format!("{prefix}.experts.0.gate_proj.weight_scale_2"))
            .is_some()
        {
            let (gate_w, gate_s, gate_s2) =
                self.stack_nvfp4_proj(prefix, "gate_proj", ne, inter, h, offload, cacheable_host)?;
            let (up_w, up_s, up_s2) =
                self.stack_nvfp4_proj(prefix, "up_proj", ne, inter, h, offload, cacheable_host)?;
            if self
                .checkpoint
                .get(&format!("{prefix}.experts.0.down_proj.weight_scale_inv"))
                .is_some()
            {
                let (down_w, down_s) =
                    self.stack_fp8_b128_proj(prefix, "down_proj", ne, h, inter, offload)?;
                Ok(Qwen4RoutedExperts::Nvfp4GateUpFp8Down {
                    gate_w,
                    gate_s,
                    gate_s2,
                    up_w,
                    up_s,
                    up_s2,
                    down_w,
                    down_s,
                })
            } else {
                let (down_w, down_s, down_s2) = self.stack_nvfp4_proj(
                    prefix,
                    "down_proj",
                    ne,
                    h,
                    inter,
                    offload,
                    cacheable_host,
                )?;
                Ok(Qwen4RoutedExperts::Nvfp4 {
                    gate_w,
                    gate_s,
                    gate_s2,
                    up_w,
                    up_s,
                    up_s2,
                    down_w,
                    down_s,
                    down_s2,
                })
            }
        } else {
            bail!("unrecognized routed MoE expert format under {prefix}.experts");
        }
    }

    fn load_moe(
        &self,
        prefix: &str,
        cfg: &Qwen4Config,
        offload_routed: bool,
        cacheable_host: bool,
    ) -> anyhow::Result<Qwen4MoeWeights> {
        let h = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let s_inter = cfg.shared_expert_intermediate_size;
        let ne = cfg.num_experts;

        let gate = self.bf16(&format!("{prefix}.gate.weight"), &[ne, h])?;
        let shared_gate_proj = self.dense_bf16(
            &format!("{prefix}.shared_expert.gate_proj.weight"),
            s_inter,
            h,
        )?;
        let shared_up_proj = self.dense_bf16(
            &format!("{prefix}.shared_expert.up_proj.weight"),
            s_inter,
            h,
        )?;
        let shared_down_proj = self.dense_bf16(
            &format!("{prefix}.shared_expert.down_proj.weight"),
            h,
            s_inter,
        )?;
        let shared_expert_gate =
            self.bf16(&format!("{prefix}.shared_expert_gate.weight"), &[1, h])?;
        let routed =
            self.load_routed_experts(prefix, ne, inter, h, offload_routed, cacheable_host)?;

        Ok(Qwen4MoeWeights {
            gate,
            shared_gate_proj,
            shared_up_proj,
            shared_down_proj,
            shared_expert_gate,
            routed,
        })
    }

    /// Streams `ne` stacked BF16 routed experts (`gate`, `up`, `down`) in 16-expert chunks through
    /// `fill_chunk` and quantizes them directly into device NVFP4 (when `h` and `inter` are
    /// multiples of 16) or per-row FP8.
    #[expect(
        clippy::too_many_lines,
        reason = "allocates and quantizes gate/up/down chunked expert projections"
    )]
    fn quantize_stacked_bf16_experts(
        &self,
        ne: usize,
        inter: usize,
        h: usize,
        ops: &Qwen4Ops,
        mut fill_chunk: impl FnMut(usize, usize, &mut [bf16], &mut [bf16], &mut [bf16]),
    ) -> anyhow::Result<Qwen4MtpRoutedExperts> {
        const CHUNK: usize = 16;
        let mut host_g = vec![bf16::ZERO; CHUNK * inter * h];
        let mut host_u = vec![bf16::ZERO; CHUNK * inter * h];
        let mut host_d = vec![bf16::ZERO; CHUNK * h * inter];
        let mut dev_gu = self.stream.alloc_zeros::<bf16>(CHUNK * inter * h)?;
        let mut dev_dn = self.stream.alloc_zeros::<bf16>(CHUNK * h * inter)?;

        if h.is_multiple_of(16) && inter.is_multiple_of(16) {
            let gu_weight_stride = inter * (h / 2);
            let gu_scale_stride = inter * (h / 16);
            let dn_weight_stride = h * (inter / 2);
            let dn_scale_stride = h * (inter / 16);

            let mut gate_w = self.stream.alloc_zeros::<u8>(ne * gu_weight_stride)?;
            let mut gate_s = self.stream.alloc_zeros::<u8>(ne * gu_scale_stride)?;
            let mut gate_s2 = self.stream.alloc_zeros::<f32>(ne)?;
            let mut up_w = self.stream.alloc_zeros::<u8>(ne * gu_weight_stride)?;
            let mut up_s = self.stream.alloc_zeros::<u8>(ne * gu_scale_stride)?;
            let mut up_s2 = self.stream.alloc_zeros::<f32>(ne)?;
            let mut down_w = self.stream.alloc_zeros::<u8>(ne * dn_weight_stride)?;
            let mut down_s = self.stream.alloc_zeros::<u8>(ne * dn_scale_stride)?;
            let mut down_s2 = self.stream.alloc_zeros::<f32>(ne)?;

            let upload_and_quant = |host: &[bf16],
                                    dev_tmp: &mut CudaSlice<bf16>,
                                    dst_w: &mut CudaSlice<u8>,
                                    dst_s: &mut CudaSlice<u8>,
                                    dst_s2: &mut CudaSlice<f32>,
                                    e0: usize,
                                    cnt: usize,
                                    rows: usize,
                                    k: usize|
             -> anyhow::Result<()> {
                let elems = cnt * rows * k;
                let w_stride = rows * (k / 2);
                let s_stride = rows * (k / 16);
                let mut dev_v = dev_tmp.slice_mut(..elems);
                self.stream.memcpy_htod(&host[..elems], &mut dev_v)?;
                ops.quantize_nvfp4_experts(
                    self.stream,
                    &dev_v,
                    &mut dst_w.slice_mut(e0 * w_stride..(e0 + cnt) * w_stride),
                    &mut dst_s.slice_mut(e0 * s_stride..(e0 + cnt) * s_stride),
                    &mut dst_s2.slice_mut(e0..e0 + cnt),
                    cnt,
                    rows,
                    k,
                )
            };

            for e0 in (0..ne).step_by(CHUNK) {
                let cnt = (ne - e0).min(CHUNK);
                fill_chunk(e0, cnt, &mut host_g, &mut host_u, &mut host_d);
                upload_and_quant(
                    &host_g,
                    &mut dev_gu,
                    &mut gate_w,
                    &mut gate_s,
                    &mut gate_s2,
                    e0,
                    cnt,
                    inter,
                    h,
                )?;
                upload_and_quant(
                    &host_u,
                    &mut dev_gu,
                    &mut up_w,
                    &mut up_s,
                    &mut up_s2,
                    e0,
                    cnt,
                    inter,
                    h,
                )?;
                upload_and_quant(
                    &host_d,
                    &mut dev_dn,
                    &mut down_w,
                    &mut down_s,
                    &mut down_s2,
                    e0,
                    cnt,
                    h,
                    inter,
                )?;
            }
            self.stream.synchronize()?;

            Ok(Qwen4MtpRoutedExperts::Nvfp4 {
                gate_w,
                gate_s,
                gate_s2,
                up_w,
                up_s,
                up_s2,
                down_w,
                down_s,
                down_s2,
            })
        } else {
            let mut gate_q = self.stream.alloc_zeros::<u8>(ne * inter * h)?;
            let mut gate_s = self.stream.alloc_zeros::<f32>(ne * inter)?;
            let mut up_q = self.stream.alloc_zeros::<u8>(ne * inter * h)?;
            let mut up_s = self.stream.alloc_zeros::<f32>(ne * inter)?;
            let mut down_q = self.stream.alloc_zeros::<u8>(ne * h * inter)?;
            let mut down_s = self.stream.alloc_zeros::<f32>(ne * h)?;
            let mut gu_quant = self.stream.alloc_zeros::<u8>(CHUNK * inter * h)?;
            let mut gu_scales = self.stream.alloc_zeros::<f32>(CHUNK * inter)?;
            let mut down_quant = self.stream.alloc_zeros::<u8>(CHUNK * h * inter)?;
            let mut down_scales = self.stream.alloc_zeros::<f32>(CHUNK * h)?;

            let upload_and_quant = |host: &[bf16],
                                    dev_tmp: &mut CudaSlice<bf16>,
                                    q_tmp: &mut CudaSlice<u8>,
                                    s_tmp: &mut CudaSlice<f32>,
                                    dst_q: &mut CudaSlice<u8>,
                                    dst_s: &mut CudaSlice<f32>,
                                    e0: usize,
                                    cnt: usize,
                                    rows: usize,
                                    k: usize|
             -> anyhow::Result<()> {
                let total_rows = cnt * rows;
                let elems = total_rows * k;
                let mut dev_v = dev_tmp.slice_mut(..elems);
                self.stream.memcpy_htod(&host[..elems], &mut dev_v)?;
                ops.quantize_fp8_rows(self.stream, &dev_v, q_tmp, s_tmp, total_rows, k)?;
                self.stream.memcpy_dtod(
                    &q_tmp.slice(..elems),
                    &mut dst_q.slice_mut(e0 * rows * k..(e0 + cnt) * rows * k),
                )?;
                self.stream.memcpy_dtod(
                    &s_tmp.slice(..total_rows),
                    &mut dst_s.slice_mut(e0 * rows..(e0 + cnt) * rows),
                )?;
                Ok(())
            };

            for e0 in (0..ne).step_by(CHUNK) {
                let cnt = (ne - e0).min(CHUNK);
                fill_chunk(e0, cnt, &mut host_g, &mut host_u, &mut host_d);
                upload_and_quant(
                    &host_g,
                    &mut dev_gu,
                    &mut gu_quant,
                    &mut gu_scales,
                    &mut gate_q,
                    &mut gate_s,
                    e0,
                    cnt,
                    inter,
                    h,
                )?;
                upload_and_quant(
                    &host_u,
                    &mut dev_gu,
                    &mut gu_quant,
                    &mut gu_scales,
                    &mut up_q,
                    &mut up_s,
                    e0,
                    cnt,
                    inter,
                    h,
                )?;
                upload_and_quant(
                    &host_d,
                    &mut dev_dn,
                    &mut down_quant,
                    &mut down_scales,
                    &mut down_q,
                    &mut down_s,
                    e0,
                    cnt,
                    h,
                    inter,
                )?;
            }
            self.stream.synchronize()?;

            Ok(Qwen4MtpRoutedExperts::PerRowFp8 {
                gate_q,
                gate_s,
                up_q,
                up_s,
                down_q,
                down_s,
            })
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches BF16, NVFP4, FP8-b128, and HINT8 MTP routed expert checkpoints"
    )]
    fn load_mtp_moe(
        &self,
        prefix: &str,
        cfg: &Qwen4Config,
        ops: &Qwen4Ops,
    ) -> anyhow::Result<Qwen4MtpMoeWeights> {
        let h = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let s_inter = cfg.shared_expert_intermediate_size;
        let ne = cfg.num_experts;

        let gate = self.bf16(&format!("{prefix}.gate.weight"), &[ne, h])?;
        let shared_gate_proj = self.dense_bf16(
            &format!("{prefix}.shared_expert.gate_proj.weight"),
            s_inter,
            h,
        )?;
        let shared_up_proj = self.dense_bf16(
            &format!("{prefix}.shared_expert.up_proj.weight"),
            s_inter,
            h,
        )?;
        let shared_down_proj = self.dense_bf16(
            &format!("{prefix}.shared_expert.down_proj.weight"),
            h,
            s_inter,
        )?;
        let shared_expert_gate =
            self.bf16(&format!("{prefix}.shared_expert_gate.weight"), &[1, h])?;

        let routed = if self
            .checkpoint
            .get(&format!("{prefix}.experts.gate_up_proj"))
            .is_some()
        {
            // Stream & quantize stacked BF16 `gate_up_proj [ne, 2*inter, h]` and `down_proj [ne, h, inter]`
            // in 16-expert chunks so peak VRAM stays tiny (~0.75 GiB final).
            let (gu_dt, gu_sh, gu_bytes) = self.raw(&format!("{prefix}.experts.gate_up_proj"))?;
            ensure!(
                gu_dt == Dtype::BF16 && gu_sh == [ne, 2 * inter, h],
                "{prefix}.experts.gate_up_proj has {gu_dt:?} {gu_sh:?}, expected BF16 [{ne}, {}, {h}]",
                2 * inter
            );
            let (dn_dt, dn_sh, dn_bytes) = self.raw(&format!("{prefix}.experts.down_proj"))?;
            ensure!(
                dn_dt == Dtype::BF16 && dn_sh == [ne, h, inter],
                "{prefix}.experts.down_proj has {dn_dt:?} {dn_sh:?}, expected BF16 [{ne}, {h}, {inter}]"
            );

            let gu_e_bytes = 2 * inter * h * 2;
            let dn_e_bytes = h * inter * 2;
            let half = inter * h * 2;
            self.quantize_stacked_bf16_experts(
                ne,
                inter,
                h,
                ops,
                |e0, cnt, host_g, host_u, host_d| {
                    for local in 0..cnt {
                        let e = e0 + local;
                        let e_gu = &gu_bytes[e * gu_e_bytes..(e + 1) * gu_e_bytes];
                        copy_le_bf16_bytes(
                            &e_gu[..half],
                            &mut host_g[local * inter * h..(local + 1) * inter * h],
                        );
                        copy_le_bf16_bytes(
                            &e_gu[half..],
                            &mut host_u[local * inter * h..(local + 1) * inter * h],
                        );
                        let e_dn = &dn_bytes[e * dn_e_bytes..(e + 1) * dn_e_bytes];
                        copy_le_bf16_bytes(
                            e_dn,
                            &mut host_d[local * h * inter..(local + 1) * h * inter],
                        );
                    }
                },
            )?
        } else if self
            .checkpoint
            .get(&format!("{prefix}.experts.0.gate_proj.weight_scale_2"))
            .is_some()
        {
            let (gate_w, gate_s, gate_s2) =
                self.stack_nvfp4_proj(prefix, "gate_proj", ne, inter, h, false, false)?;
            let (up_w, up_s, up_s2) =
                self.stack_nvfp4_proj(prefix, "up_proj", ne, inter, h, false, false)?;
            let (down_w, down_s, down_s2) =
                self.stack_nvfp4_proj(prefix, "down_proj", ne, h, inter, false, false)?;
            Qwen4MtpRoutedExperts::Nvfp4 {
                gate_w: gate_w.into_device()?,
                gate_s: gate_s.into_device()?,
                gate_s2,
                up_w: up_w.into_device()?,
                up_s: up_s.into_device()?,
                up_s2,
                down_w: down_w.into_device()?,
                down_s: down_s.into_device()?,
                down_s2,
            }
        } else if self
            .checkpoint
            .get(&format!("{prefix}.experts.0.gate_proj.weight_scale_inv"))
            .is_some()
        {
            let (gate_w, gate_s) =
                self.stack_fp8_b128_proj(prefix, "gate_proj", ne, inter, h, false)?;
            let (up_w, up_s) = self.stack_fp8_b128_proj(prefix, "up_proj", ne, inter, h, false)?;
            let (down_w, down_s) =
                self.stack_fp8_b128_proj(prefix, "down_proj", ne, h, inter, false)?;
            Qwen4MtpRoutedExperts::Fp8Block128 {
                gate_w: gate_w.into_device()?,
                gate_s,
                up_w: up_w.into_device()?,
                up_s,
                down_w: down_w.into_device()?,
                down_s,
            }
        } else if self
            .checkpoint
            .get(&format!("{prefix}.experts.gate_up_proj.weight"))
            .is_some()
        {
            // Stacked HINT8 (`I8-H256-B256F`) MTP experts with row-major `[ne, rows, K/256]` scales.
            // Stream 16 experts at a time through inverse H256 dequant into NVFP4 (`~0.42 GiB`).
            let (gu_dt, gu_sh, gu_bytes) =
                self.raw(&format!("{prefix}.experts.gate_up_proj.weight"))?;
            ensure!(
                gu_dt == Dtype::I8 && gu_sh == [ne, 2 * inter, h],
                "{prefix}.experts.gate_up_proj.weight has {gu_dt:?} {gu_sh:?}, expected I8 [{ne}, {}, {h}]",
                2 * inter
            );
            let gu_scales = self.f32_vec(
                &format!("{prefix}.experts.gate_up_proj.scales"),
                ne * 2 * inter * (h / 256),
            )?;
            let (dn_dt, dn_sh, dn_bytes) =
                self.raw(&format!("{prefix}.experts.down_proj.weight"))?;
            ensure!(
                dn_dt == Dtype::I8 && dn_sh == [ne, h, inter],
                "{prefix}.experts.down_proj.weight has {dn_dt:?} {dn_sh:?}, expected I8 [{ne}, {h}, {inter}]"
            );
            let dn_scales = self.f32_vec(
                &format!("{prefix}.experts.down_proj.scales"),
                ne * h * (inter / 256),
            )?;
            ensure!(
                h.is_multiple_of(256) && inter.is_multiple_of(256),
                "HINT8 MTP experts require hidden and inter multiples of 256 (got h={h}, inter={inter})"
            );

            let gu_blk_k = h / 256;
            let dn_blk_k = inter / 256;
            let gu_e_bytes = 2 * inter * h;
            let gu_e_sc = 2 * inter * gu_blk_k;
            let dn_e_bytes = h * inter;
            let dn_e_sc = h * dn_blk_k;
            let half_b = inter * h;
            let half_s = inter * gu_blk_k;

            self.quantize_stacked_bf16_experts(
                ne,
                inter,
                h,
                ops,
                |e0, cnt, host_g, host_u, host_d| {
                    for local in 0..cnt {
                        let e = e0 + local;
                        let e_gu = &gu_bytes[e * gu_e_bytes..(e + 1) * gu_e_bytes];
                        let e_gu_sc = &gu_scales[e * gu_e_sc..(e + 1) * gu_e_sc];
                        dequant_hint8_rowmajor_to_bf16_into(
                            &e_gu[..half_b],
                            &e_gu_sc[..half_s],
                            inter,
                            h,
                            &mut host_g[local * inter * h..(local + 1) * inter * h],
                        );
                        dequant_hint8_rowmajor_to_bf16_into(
                            &e_gu[half_b..],
                            &e_gu_sc[half_s..],
                            inter,
                            h,
                            &mut host_u[local * inter * h..(local + 1) * inter * h],
                        );
                        dequant_hint8_rowmajor_to_bf16_into(
                            &dn_bytes[e * dn_e_bytes..(e + 1) * dn_e_bytes],
                            &dn_scales[e * dn_e_sc..(e + 1) * dn_e_sc],
                            h,
                            inter,
                            &mut host_d[local * h * inter..(local + 1) * h * inter],
                        );
                    }
                },
            )?
        } else {
            bail!("unrecognized MTP routed MoE expert format under {prefix}.experts");
        };

        Ok(Qwen4MtpMoeWeights {
            gate,
            shared_gate_proj,
            shared_up_proj,
            shared_down_proj,
            shared_expert_gate,
            routed,
        })
    }

    fn load_mtp(&self, cfg: &Qwen4Config, ops: &Qwen4Ops) -> anyhow::Result<Qwen4MtpWeights> {
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        Ok(Qwen4MtpWeights {
            pre_fc_norm_embedding: self.bf16("mtp.pre_fc_norm_embedding.weight", &[h])?,
            pre_fc_norm_hidden: self.bf16("mtp.pre_fc_norm_hidden.weight", &[hc_h])?,
            fc_embedding: self.dense_bf16("mtp.fc_embedding.weight", h, h)?,
            fc_hidden: self.dense_bf16("mtp.fc_hidden.weight", h, h)?,
            attn_hc: self.load_hc("mtp.layers.0.attn_hyper_connection", cfg, true)?,
            attn: self.load_qsa("mtp.layers.0.self_attn", cfg)?,
            mlp_hc: self.load_hc("mtp.layers.0.mlp_hyper_connection", cfg, true)?,
            moe: self.load_mtp_moe("mtp.layers.0.mlp", cfg, ops)?,
            final_hc: self.load_hc("mtp.hyper_connection_mixer", cfg, false)?,
        })
    }
}

impl Qwen4Weights {
    /// Precision format of this checkpoint's routed MoE experts.
    #[must_use]
    pub fn expert_format(&self) -> Qwen4ExpertFormat {
        let mut seen: Option<Qwen4ExpertFormat> = None;
        for layer in &self.layers {
            let fmt = match &layer.moe.routed {
                Qwen4RoutedExperts::Bf16 { .. } => Qwen4ExpertFormat::Bf16,
                Qwen4RoutedExperts::Fp8Block128 { .. } => Qwen4ExpertFormat::Fp8Block128,
                Qwen4RoutedExperts::Nvfp4 { .. } => Qwen4ExpertFormat::Nvfp4,
                Qwen4RoutedExperts::Hint4 {
                    variant: Hint4Variant::Hint4L,
                    ..
                } => Qwen4ExpertFormat::Hint4L,
                Qwen4RoutedExperts::Hint4 {
                    variant: Hint4Variant::Hint4XL,
                    ..
                } => Qwen4ExpertFormat::Hint4XL,
                Qwen4RoutedExperts::Nvfp4GateUpFp8Down { .. } => return Qwen4ExpertFormat::Mixed,
            };
            if let Some(prev) = seen {
                if prev != fmt {
                    return Qwen4ExpertFormat::Mixed;
                }
            } else {
                seen = Some(fmt);
            }
        }
        seen.unwrap_or(Qwen4ExpertFormat::Nvfp4)
    }

    /// Human-readable checkpoint format label (`"BF16"`, `"FP8-b128"`, `"NVFP4"`, `"HINT4L"`,
    /// `"HINT4XL"`, or `"NVFP4+FP8"`).
    #[must_use]
    pub fn format_label(&self) -> &'static str {
        match self.expert_format() {
            Qwen4ExpertFormat::Bf16 => "BF16",
            Qwen4ExpertFormat::Fp8Block128 => "FP8-b128",
            Qwen4ExpertFormat::Nvfp4 => "NVFP4",
            Qwen4ExpertFormat::Hint4L => "HINT4L",
            Qwen4ExpertFormat::Hint4XL => "HINT4XL",
            Qwen4ExpertFormat::Mixed => "NVFP4+FP8",
        }
    }

    /// Whether dense projections have been quantized to per-row FP8 (or mixed NVFP4 + FP8).
    #[must_use]
    pub const fn has_fp8_dense(&self) -> bool {
        self.final_hc.input_mix_down.is_fp8() || self.final_hc.input_mix_down.is_nvfp4()
    }

    /// Whether dense projections have been quantized to per-row symmetric INT8.
    #[must_use]
    pub const fn has_int8_dense(&self) -> bool {
        self.final_hc.input_mix_down.is_int8()
    }

    /// Whether dense attention/shared-expert projections have been quantized to Four-Over-Six NVFP4.
    #[must_use]
    pub fn has_nvfp4_dense(&self) -> bool {
        self.layers
            .first()
            .is_some_and(|l| l.moe.shared_gate_proj.is_nvfp4())
    }

    /// Whether `lm_head` has been quantized to Four-Over-Six NVFP4.
    #[must_use]
    pub const fn has_nvfp4_lm_head(&self) -> bool {
        self.lm_head.is_nvfp4()
    }

    /// Quantizes `lm_head` in-place to per-row Four-Over-Six NVFP4 and drops the BF16/FP8 copy,
    /// saving ~212 MiB VRAM vs FP8 (~700 MiB vs BF16) and cutting `B=1` LM-head bandwidth ~1.8x.
    ///
    /// # Errors
    ///
    /// Returns an error if quantization or GPU synchronization fails.
    pub fn quantize_lm_head_nvfp4(
        &mut self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<()> {
        self.lm_head.quantize_nvfp4_in_place(ops, stream)
    }

    /// Loads a Qwen 4 MoE checkpoint (BF16, official FP8-b128, or NVFP4) onto `stream`,
    /// placing `embed_tokens` and the 128-shard PLE table in page-locked, device-mapped host RAM.
    ///
    /// # Errors
    ///
    /// Returns an error if any required tensor is missing, has an unexpected shape/dtype, or
    /// fails to allocate or upload.
    pub fn load(
        checkpoint: &Checkpoint,
        config: &Qwen4Config,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<Self> {
        Self::load_with_options(
            checkpoint,
            config,
            stream,
            None,
            Qwen4DensePrecision::Bf16,
            Qwen4LmHeadPrecision::Bf16,
        )
    }

    /// Number of decoder layers whose routed MoE experts are offloaded to mapped host RAM.
    #[must_use]
    pub fn offloaded_expert_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|lw| !lw.moe.routed.is_gpu_resident())
            .count()
    }

    /// Loads a Qwen 4 MoE checkpoint onto `stream`, optionally quantizing `lm_head` and each
    /// layer's dense projections immediately as they are uploaded.
    ///
    /// Loading `lm_head` first and quantizing dense weights layer-by-layer avoids keeping all 40
    /// BF16 dense layers + BF16 `lm_head` resident at once, cutting peak load VRAM by ~2.8 GiB
    /// when FP8 dense quantization is enabled (critical on 24 GB RTX 4090 GPUs).
    ///
    /// # Errors
    ///
    /// Returns an error if any required tensor is missing, has an unexpected shape/dtype,
    /// quantization is requested without `ops`, or GPU upload/quantization fails.
    pub fn load_with_options(
        checkpoint: &Checkpoint,
        config: &Qwen4Config,
        stream: &Arc<CudaStream>,
        ops: Option<&Qwen4Ops>,
        dense_precision: Qwen4DensePrecision,
        lm_head_precision: Qwen4LmHeadPrecision,
    ) -> anyhow::Result<Self> {
        Self::load_with_residency(
            checkpoint,
            config,
            stream,
            ops,
            dense_precision,
            lm_head_precision,
            Qwen4PleResidency::Auto,
            0,
        )
    }

    /// Loads a Qwen 4 MoE checkpoint with explicit PLE residency ([`Qwen4PleResidency::Auto`],
    /// [`Qwen4PleResidency::Pinned`], or [`Qwen4PleResidency::Mmap`]) and optional routed-expert
    /// offloading (`offload_experts` tail layers placed in pinned `HostMapped` RAM, freeing
    /// `~0.422 GiB` VRAM per NVFP4 layer or `~0.516 GiB` per `rco-down8` layer).
    ///
    /// # Errors
    ///
    /// Returns an error if any required tensor is missing, has an unexpected shape/dtype,
    /// quantization is requested without `ops`, or GPU upload/quantization fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "configures checkpoint, precision, PLE residency, and expert offloading in one streaming pass"
    )]
    pub fn load_with_residency(
        checkpoint: &Checkpoint,
        config: &Qwen4Config,
        stream: &Arc<CudaStream>,
        ops: Option<&Qwen4Ops>,
        dense_precision: Qwen4DensePrecision,
        lm_head_precision: Qwen4LmHeadPrecision,
        ple_residency: Qwen4PleResidency,
        offload_experts: usize,
    ) -> anyhow::Result<Self> {
        Self::load_with_offload_mode(
            checkpoint,
            config,
            stream,
            ops,
            dense_precision,
            lm_head_precision,
            ple_residency,
            offload_experts,
            Qwen4OffloadMode::GpuUva,
        )
    }

    /// Loads a Qwen 4 MoE checkpoint with explicit PLE residency, routed-expert offload count,
    /// and offloaded-expert execution mode ([`Qwen4OffloadMode::GpuUva`] or
    /// [`Qwen4OffloadMode::CpuAvx512`]).
    ///
    /// When `offload_mode` is [`Qwen4OffloadMode::CpuAvx512`], offloaded NVFP4 expert weights are
    /// placed in CPU-cacheable `HostMapped` RAM (`CU_MEMHOSTALLOC_DEVICEMAP` without
    /// `WRITECOMBINED`) so both host AVX-512 kernels and GPU UVA fallback paths run at full speed.
    ///
    /// # Errors
    ///
    /// Returns an error if any required tensor is missing, has an unexpected shape/dtype,
    /// quantization is requested without `ops`, or GPU upload/quantization fails.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "configures checkpoint, precision, PLE residency, and expert offload mode in one streaming pass"
    )]
    pub fn load_with_offload_mode(
        checkpoint: &Checkpoint,
        config: &Qwen4Config,
        stream: &Arc<CudaStream>,
        ops: Option<&Qwen4Ops>,
        dense_precision: Qwen4DensePrecision,
        lm_head_precision: Qwen4LmHeadPrecision,
        ple_residency: Qwen4PleResidency,
        offload_experts: usize,
        offload_mode: Qwen4OffloadMode,
    ) -> anyhow::Result<Self> {
        let use_mmap_ple = ple_residency.use_mmap();
        let offload_count = offload_experts.min(config.num_hidden_layers);
        let first_offload_layer = config.num_hidden_layers - offload_count;
        let quantize_dense = dense_precision != Qwen4DensePrecision::Bf16;
        let needs_ops = quantize_dense || lm_head_precision != Qwen4LmHeadPrecision::Bf16;
        if needs_ops {
            ensure!(
                ops.is_some(),
                "Qwen4Ops is required for streaming FP8/NVFP4 quantization during load"
            );
        }
        let loader = Loader { checkpoint, stream };

        let embed_host = loader.bf16_host(
            "model.language_model.embed_tokens.weight",
            &[config.vocab_size, config.hidden_size],
        )?;
        let embed = HostMapped::new(stream, &embed_host)?;

        // Load and quantize `final_hc` + `lm_head` first while GPU VRAM is empty so the
        // temporary 1.0 GiB BF16 `lm_head` upload never spikes on top of the full MoE stack.
        let mut final_hc =
            loader.load_hc("model.language_model.hyper_connection_mixer", config, false)?;
        let mut lm_head = Qwen4DenseMatrix::bf16(
            loader.bf16("lm_head.weight", &[config.vocab_size, config.hidden_size])?,
            config.vocab_size,
            config.hidden_size,
        );
        if let Some(ops_ref) = ops {
            match dense_precision {
                Qwen4DensePrecision::Bf16 => {}
                Qwen4DensePrecision::Fp8All
                | Qwen4DensePrecision::Fp8KeepSensitive
                | Qwen4DensePrecision::Nvfp4 => {
                    Self::quantize_hc_fp8(&mut final_hc, ops_ref, stream)?;
                }
                Qwen4DensePrecision::Nvfp4All => {
                    Self::quantize_hc_nvfp4(&mut final_hc, ops_ref, stream)?;
                }
                Qwen4DensePrecision::Int8All => {
                    Self::quantize_hc_int8(&mut final_hc, ops_ref, stream)?;
                }
            }
            match lm_head_precision {
                Qwen4LmHeadPrecision::Bf16 => {}
                Qwen4LmHeadPrecision::Fp8 => lm_head.quantize_in_place(ops_ref, stream)?,
                Qwen4LmHeadPrecision::Int8 => lm_head.quantize_int8_in_place(ops_ref, stream)?,
                Qwen4LmHeadPrecision::Nvfp4 => lm_head.quantize_nvfp4_in_place(ops_ref, stream)?,
            }
        }

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for l in 0..config.num_hidden_layers {
            let p = format!("model.language_model.layers.{l}");
            let ple = if config.has_ple(l) {
                Some(loader.load_ple(&format!("{p}.ple"), config, use_mmap_ple)?)
            } else {
                None
            };
            let attn_hc = loader.load_hc(&format!("{p}.attn_hyper_connection"), config, true)?;
            let attn = match config.layer_types[l] {
                Qwen4LayerType::LinearAttention => {
                    Qwen4AttnWeights::Linear(loader.load_gdn(&format!("{p}.linear_attn"), config)?)
                }
                Qwen4LayerType::FullAttention => {
                    Qwen4AttnWeights::Full(loader.load_qsa(&format!("{p}.self_attn"), config)?)
                }
            };
            let mlp_hc = loader.load_hc(&format!("{p}.mlp_hyper_connection"), config, true)?;
            let offload_routed = l >= first_offload_layer;
            let cacheable_host = offload_mode.layer_uses_cpu(l, first_offload_layer, offload_count);
            let moe =
                loader.load_moe(&format!("{p}.mlp"), config, offload_routed, cacheable_host)?;
            let mut lw = Qwen4LayerWeights {
                ple,
                attn_hc,
                attn,
                mlp_hc,
                moe,
            };
            if let Some(ops_ref) = ops {
                match dense_precision {
                    Qwen4DensePrecision::Bf16 => {}
                    Qwen4DensePrecision::Fp8All => {
                        Self::quantize_layer_fp8(&mut lw, ops_ref, stream, false)?;
                    }
                    Qwen4DensePrecision::Fp8KeepSensitive => {
                        Self::quantize_layer_fp8(&mut lw, ops_ref, stream, true)?;
                    }
                    Qwen4DensePrecision::Nvfp4 => {
                        Self::quantize_layer_nvfp4(&mut lw, ops_ref, stream, false)?;
                    }
                    Qwen4DensePrecision::Nvfp4All => {
                        Self::quantize_layer_nvfp4(&mut lw, ops_ref, stream, true)?;
                    }
                    Qwen4DensePrecision::Int8All => {
                        Self::quantize_layer_int8(&mut lw, ops_ref, stream)?;
                    }
                }
            }
            layers.push(lw);
        }

        Ok(Self {
            embed,
            layers,
            final_hc,
            lm_head,
            mtp: None,
            offload_mode,
        })
    }

    fn quantize_hc_fp8(
        hc: &mut HyperConnectionWeights,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<()> {
        hc.input_mix_down.quantize_in_place(ops, stream)?;
        hc.input_mix_up.quantize_in_place(ops, stream)?;
        Ok(())
    }

    fn quantize_hc_int8(
        hc: &mut HyperConnectionWeights,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<()> {
        hc.input_mix_down.quantize_int8_in_place(ops, stream)?;
        hc.input_mix_up.quantize_int8_in_place(ops, stream)?;
        Ok(())
    }

    fn quantize_layer_int8(
        lw: &mut Qwen4LayerWeights,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<()> {
        if let Some(ple) = &mut lw.ple {
            ple.key_proj.quantize_int8_in_place(ops, stream)?;
            ple.value_proj.quantize_int8_in_place(ops, stream)?;
        }
        Self::quantize_hc_int8(&mut lw.attn_hc, ops, stream)?;
        Self::quantize_hc_int8(&mut lw.mlp_hc, ops, stream)?;
        match &mut lw.attn {
            Qwen4AttnWeights::Linear(gdn) => {
                gdn.in_proj_qkv.quantize_int8_in_place(ops, stream)?;
                gdn.in_proj_z.quantize_int8_in_place(ops, stream)?;
                gdn.out_proj.quantize_int8_in_place(ops, stream)?;
            }
            Qwen4AttnWeights::Full(qsa) => {
                qsa.q_proj.quantize_int8_in_place(ops, stream)?;
                qsa.k_proj.quantize_int8_in_place(ops, stream)?;
                qsa.v_proj.quantize_int8_in_place(ops, stream)?;
                qsa.o_proj.quantize_int8_in_place(ops, stream)?;
                qsa.idx_qk_proj.quantize_int8_in_place(ops, stream)?;
            }
        }
        lw.moe
            .shared_gate_proj
            .quantize_int8_in_place(ops, stream)?;
        lw.moe.shared_up_proj.quantize_int8_in_place(ops, stream)?;
        lw.moe
            .shared_down_proj
            .quantize_int8_in_place(ops, stream)?;
        Ok(())
    }

    fn quantize_hc_nvfp4(
        hc: &mut HyperConnectionWeights,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<()> {
        hc.input_mix_down.quantize_nvfp4_in_place(ops, stream)?;
        hc.input_mix_up.quantize_nvfp4_in_place(ops, stream)?;
        Ok(())
    }

    fn quantize_layer_nvfp4(
        lw: &mut Qwen4LayerWeights,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        quantize_hc: bool,
    ) -> anyhow::Result<()> {
        if let Some(ple) = &mut lw.ple {
            ple.key_proj.quantize_in_place(ops, stream)?;
            ple.value_proj.quantize_in_place(ops, stream)?;
        }
        if quantize_hc {
            Self::quantize_hc_nvfp4(&mut lw.attn_hc, ops, stream)?;
            Self::quantize_hc_nvfp4(&mut lw.mlp_hc, ops, stream)?;
        } else {
            Self::quantize_hc_fp8(&mut lw.attn_hc, ops, stream)?;
            Self::quantize_hc_fp8(&mut lw.mlp_hc, ops, stream)?;
        }
        match &mut lw.attn {
            Qwen4AttnWeights::Linear(gdn) => {
                gdn.in_proj_qkv.quantize_nvfp4_in_place(ops, stream)?;
                gdn.in_proj_z.quantize_nvfp4_in_place(ops, stream)?;
                gdn.out_proj.quantize_nvfp4_in_place(ops, stream)?;
            }
            Qwen4AttnWeights::Full(qsa) => {
                qsa.q_proj.quantize_nvfp4_in_place(ops, stream)?;
                qsa.k_proj.quantize_nvfp4_in_place(ops, stream)?;
                qsa.v_proj.quantize_nvfp4_in_place(ops, stream)?;
                qsa.o_proj.quantize_nvfp4_in_place(ops, stream)?;
                qsa.idx_qk_proj.quantize_in_place(ops, stream)?;
            }
        }
        lw.moe
            .shared_gate_proj
            .quantize_nvfp4_in_place(ops, stream)?;
        lw.moe.shared_up_proj.quantize_nvfp4_in_place(ops, stream)?;
        lw.moe
            .shared_down_proj
            .quantize_nvfp4_in_place(ops, stream)?;
        Ok(())
    }

    fn quantize_layer_fp8(
        lw: &mut Qwen4LayerWeights,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        keep_sensitive_bf16: bool,
    ) -> anyhow::Result<()> {
        if !keep_sensitive_bf16 && let Some(ple) = &mut lw.ple {
            ple.key_proj.quantize_in_place(ops, stream)?;
            ple.value_proj.quantize_in_place(ops, stream)?;
        }
        Self::quantize_hc_fp8(&mut lw.attn_hc, ops, stream)?;
        Self::quantize_hc_fp8(&mut lw.mlp_hc, ops, stream)?;
        match &mut lw.attn {
            Qwen4AttnWeights::Linear(gdn) => {
                gdn.in_proj_qkv.quantize_in_place(ops, stream)?;
                gdn.in_proj_z.quantize_in_place(ops, stream)?;
                gdn.out_proj.quantize_in_place(ops, stream)?;
            }
            Qwen4AttnWeights::Full(qsa) => {
                qsa.q_proj.quantize_in_place(ops, stream)?;
                qsa.o_proj.quantize_in_place(ops, stream)?;
                if !keep_sensitive_bf16 {
                    qsa.k_proj.quantize_in_place(ops, stream)?;
                    qsa.v_proj.quantize_in_place(ops, stream)?;
                    qsa.idx_qk_proj.quantize_in_place(ops, stream)?;
                }
            }
        }
        lw.moe.shared_gate_proj.quantize_in_place(ops, stream)?;
        lw.moe.shared_up_proj.quantize_in_place(ops, stream)?;
        lw.moe.shared_down_proj.quantize_in_place(ops, stream)?;
        Ok(())
    }

    /// Loads the bundled 1-layer Qwen 4 MTP drafter (`mtp.*`) if present in `checkpoint`,
    /// quantizing its stacked BF16 routed experts to per-row FP8 (~0.83 GiB total VRAM).
    ///
    /// # Errors
    ///
    /// Returns an error if `mtp.*` weights are present but fail validation or GPU upload.
    pub fn load_mtp(
        &mut self,
        checkpoint: &Checkpoint,
        config: &Qwen4Config,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<bool> {
        if config.mtp_num_hidden_layers == 0 || checkpoint.get("mtp.fc_embedding.weight").is_none()
        {
            return Ok(false);
        }
        let loader = Loader { checkpoint, stream };
        self.mtp = Some(loader.load_mtp(config, ops)?);
        Ok(true)
    }

    /// Quantizes all large dense projections and `lm_head` in-place to per-row E4M3 FP8
    /// (dropping BF16 backing buffers layer-by-layer to save ~2.2 GiB VRAM while halving dense
    /// decode/verify bandwidth and enabling native FP8 Tensor Core prefill).
    ///
    /// Router projections (`moe.gate`, ~40 MiB total) stay in BF16 for exact top-k routing.
    ///
    /// # Errors
    ///
    /// Returns an error if GPU allocation or FP8 quantization fails.
    pub fn quantize_fp8_decode(
        &mut self,
        config: &Qwen4Config,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<()> {
        self.quantize_fp8_decode_with_lm_head(config, ops, stream, true)
    }

    /// Like [`Self::quantize_fp8_decode`], optionally leaving `lm_head` untouched (e.g., when
    /// keeping `lm_head` in BF16 or using opt-in NVFP4).
    ///
    /// # Errors
    ///
    /// Returns an error if GPU allocation or FP8 quantization fails.
    pub fn quantize_fp8_decode_with_lm_head(
        &mut self,
        _config: &Qwen4Config,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        quantize_lm_head: bool,
    ) -> anyhow::Result<()> {
        for lw in &mut self.layers {
            Self::quantize_layer_fp8(lw, ops, stream, false)?;
        }
        Self::quantize_hc_fp8(&mut self.final_hc, ops, stream)?;
        if let Some(mtp) = &mut self.mtp {
            Self::quantize_mtp_fp8(mtp, ops, stream)?;
        }
        if quantize_lm_head {
            self.lm_head.quantize_in_place(ops, stream)?;
        }
        Ok(())
    }

    /// Quantizes only the bundled MTP drafter dense projections to per-row FP8 (used after
    /// streaming [`Self::load_with_options`] + [`Self::load_mtp`] so sensitive BF16 layers on
    /// the target model are not overwritten).
    ///
    /// # Errors
    ///
    /// Returns an error if GPU allocation or FP8 quantization fails.
    pub fn quantize_mtp_fp8_decode(
        &mut self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<()> {
        if let Some(mtp) = &mut self.mtp {
            Self::quantize_mtp_fp8(mtp, ops, stream)?;
        }
        Ok(())
    }

    /// Quantizes only the bundled MTP drafter dense projections to per-row symmetric INT8.
    ///
    /// # Errors
    ///
    /// Returns an error if GPU allocation or INT8 quantization fails.
    pub fn quantize_mtp_int8_decode(
        &mut self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<()> {
        if let Some(mtp) = &mut self.mtp {
            mtp.fc_embedding.quantize_int8_in_place(ops, stream)?;
            mtp.fc_hidden.quantize_int8_in_place(ops, stream)?;
            Self::quantize_hc_int8(&mut mtp.attn_hc, ops, stream)?;
            Self::quantize_hc_int8(&mut mtp.mlp_hc, ops, stream)?;
            Self::quantize_hc_int8(&mut mtp.final_hc, ops, stream)?;
            mtp.attn.q_proj.quantize_int8_in_place(ops, stream)?;
            mtp.attn.k_proj.quantize_int8_in_place(ops, stream)?;
            mtp.attn.v_proj.quantize_int8_in_place(ops, stream)?;
            mtp.attn.o_proj.quantize_int8_in_place(ops, stream)?;
            mtp.attn.idx_qk_proj.quantize_int8_in_place(ops, stream)?;
            mtp.moe
                .shared_gate_proj
                .quantize_int8_in_place(ops, stream)?;
            mtp.moe.shared_up_proj.quantize_int8_in_place(ops, stream)?;
            mtp.moe
                .shared_down_proj
                .quantize_int8_in_place(ops, stream)?;
        }
        Ok(())
    }

    fn quantize_mtp_fp8(
        mtp: &mut Qwen4MtpWeights,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<()> {
        mtp.fc_embedding.quantize_in_place(ops, stream)?;
        mtp.fc_hidden.quantize_in_place(ops, stream)?;
        Self::quantize_hc_fp8(&mut mtp.attn_hc, ops, stream)?;
        Self::quantize_hc_fp8(&mut mtp.mlp_hc, ops, stream)?;
        Self::quantize_hc_fp8(&mut mtp.final_hc, ops, stream)?;
        mtp.attn.q_proj.quantize_in_place(ops, stream)?;
        mtp.attn.k_proj.quantize_in_place(ops, stream)?;
        mtp.attn.v_proj.quantize_in_place(ops, stream)?;
        mtp.attn.o_proj.quantize_in_place(ops, stream)?;
        mtp.attn.idx_qk_proj.quantize_in_place(ops, stream)?;
        mtp.moe.shared_gate_proj.quantize_in_place(ops, stream)?;
        mtp.moe.shared_up_proj.quantize_in_place(ops, stream)?;
        mtp.moe.shared_down_proj.quantize_in_place(ops, stream)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::Qwen4OffloadMode;

    #[test]
    fn hybrid_offload_mode_layer_and_slot_resolution() {
        let uva = Qwen4OffloadMode::GpuUva;
        assert!(!uva.uses_cpu_moe());
        assert_eq!(uva.label(), "gpu-uva");
        assert!(!uva.layer_uses_cpu(35, 30, 10));
        assert_eq!(uva.resolve_cpu_slots(8), 0);

        let cpu = Qwen4OffloadMode::CpuAvx512;
        assert!(cpu.uses_cpu_moe());
        assert_eq!(cpu.label(), "cpu-simd");
        assert!(!cpu.layer_uses_cpu(29, 30, 10));
        assert!(cpu.layer_uses_cpu(30, 30, 10));
        assert!(cpu.layer_uses_cpu(39, 30, 10));

        let hybrid_all = Qwen4OffloadMode::hybrid();
        assert!(hybrid_all.uses_cpu_moe());
        assert_eq!(hybrid_all.label(), "hybrid");
        assert!(!hybrid_all.layer_uses_cpu(17, 18, 22));
        assert!(hybrid_all.layer_uses_cpu(18, 18, 22));
        assert!(hybrid_all.layer_uses_cpu(39, 18, 22));
        assert_eq!(hybrid_all.resolve_cpu_slots(8), 6);

        let hybrid_capped = Qwen4OffloadMode::Hybrid {
            cpu_slots: Some(6),
            cpu_layers: Some(14),
        };
        assert_eq!(hybrid_capped.resolve_cpu_slots(8), 6);
        assert!(hybrid_capped.layer_uses_cpu(18, 18, 22));
        assert!(hybrid_capped.layer_uses_cpu(31, 18, 22));
        assert!(!hybrid_capped.layer_uses_cpu(32, 18, 22));
        assert!(!hybrid_capped.layer_uses_cpu(39, 18, 22));
    }
}
