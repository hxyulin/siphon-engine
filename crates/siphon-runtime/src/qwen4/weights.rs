//! Device and host-mapped weight loader for Qwen 4 MoE checkpoints
//! (official BF16 `Qwen/Qwen4-35B-A3B`, official block-128×128 FP8 `Qwen/Qwen4-35B-A3B-FP8`,
//! and ModelOpt / RadixArk NVFP4 `RadixArk/Qwen4-35B-A3B-NVFP4`).

use std::{
    collections::HashMap,
    fs::File,
    io::Read as _,
    path::Path,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicPtr, AtomicU32, AtomicUsize, Ordering},
    },
};

use anyhow::{Context as _, bail, ensure};
use cudarc::driver::{CudaSlice, CudaStream};
use half::bf16;
use safetensors::{Dtype, SafeTensors};
use siphon::{Checkpoint, MmapSlice, Qwen4Config, Qwen4LayerType};

use crate::{
    gpu::HostMapped,
    ops::{
        hint4::{
            Hint4Variant,
            lut::{
                decode_ple_hint4xl_row_to_bf16_bytes, dequant_hint8_rowmajor_to_bf16_into,
                dequant_hint8_to_bf16, repack_hint4_codes_paired_into,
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

/// Direct `pread` descriptor for one memory-mapped PLE shard inside a `.safetensors` file.
///
/// Linux `mmap` page faults serialize on the process-wide `mmap_lock` across threads, capping
/// 32–64-thread cold NVMe gather at ~18K IOPS. `pread` (`FileExt::read_exact_at`) bypasses
/// `mmap_lock` and page tables completely, scaling to 700K+ IOPS across persistent workers.
#[cfg(unix)]
#[derive(Debug, Clone)]
struct PreadShard {
    file: Arc<File>,
    byte_offset: u64,
}

/// Scans `*.safetensors` headers in `dir` and returns `(file, data_byte_offset)` for every
/// PLE n-gram shard tensor, advising `POSIX_FADV_RANDOM` on Linux so cold lookups do not
/// trigger 128 KiB kernel readahead.
#[cfg(unix)]
fn build_ple_pread_index(dir: &Path) -> HashMap<String, PreadShard> {
    #[cfg(target_os = "linux")]
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }

    let mut out = HashMap::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("safetensors") {
            continue;
        }
        let Ok(mut file) = File::open(&path) else {
            continue;
        };
        let mut len_buf = [0u8; 8];
        if file.read_exact(&mut len_buf).is_err() {
            continue;
        }
        let header_len = u64::from_le_bytes(len_buf);
        if header_len == 0 || header_len > 64 * 1024 * 1024 {
            continue;
        }
        let Ok(header_len_usize) = usize::try_from(header_len) else {
            continue;
        };
        let mut hdr = vec![0u8; header_len_usize];
        if file.read_exact(&mut hdr).is_err() {
            continue;
        }
        let Ok(serde_json::Value::Object(map)) = serde_json::from_slice(&hdr) else {
            continue;
        };
        let mut matches: Vec<(String, u64)> = Vec::new();
        for (name, val) in &map {
            if !name.contains(".ple_embedding.ngram_embedding.") {
                continue;
            }
            if let Some(start) = val
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .and_then(|a| a.first())
                .and_then(serde_json::Value::as_u64)
            {
                matches.push((name.clone(), 8 + header_len + start));
            }
        }
        if matches.is_empty() {
            continue;
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd as _;
            const POSIX_FADV_RANDOM: i32 = 1;
            // SAFETY: `file.as_raw_fd()` is a valid open read-only file descriptor; advising
            // random access across the whole file (`len = 0`) is advisory and side-effect-free.
            unsafe {
                let _ = posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM);
            }
        }
        let shared = Arc::new(file);
        for (name, byte_offset) in matches {
            out.insert(
                name,
                PreadShard {
                    file: Arc::clone(&shared),
                    byte_offset,
                },
            );
        }
    }
    out
}

/// Persistent lock-free work-stealing thread pool for parallel `pread` PLE gathers.
///
/// Avoids per-step OS thread creation (~200–400 µs) during decode while keeping 64 NVMe queue
/// depth during 8K prefill chunks and 16–64 concurrent reads during `B=1` / `B=4` decode.
/// On Linux (`x86_64` / `aarch64`), workers wake directly from a single `futex(FUTEX_WAKE_PRIVATE)`
/// syscall with zero mutex serialization on the hot path.
struct PleIoPool {
    dispatch_lock: Mutex<()>,
    workers: usize,
    inner: Arc<PleIoInner>,
}

struct PleIoInner {
    generation: AtomicU32,
    total: AtomicUsize,
    chunk: AtomicUsize,
    fn_data: AtomicPtr<()>,
    fn_call: AtomicPtr<()>,
    next: AtomicUsize,
    done: AtomicUsize,
    active: AtomicUsize,
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    wake_lock: Mutex<()>,
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    wake_cv: std::sync::Condvar,
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[inline]
fn futex_wait(word: &AtomicU32, expected: u32) {
    #[cfg(target_arch = "x86_64")]
    const SYS_FUTEX: std::ffi::c_long = 202;
    #[cfg(target_arch = "aarch64")]
    const SYS_FUTEX: std::ffi::c_long = 98;
    const FUTEX_WAIT_PRIVATE: i32 = 128;
    unsafe extern "C" {
        fn syscall(num: std::ffi::c_long, ...) -> std::ffi::c_long;
    }
    // SAFETY: `word` is an aligned `AtomicU32` living inside an `Arc`; `FUTEX_WAIT_PRIVATE`
    // atomically sleeps iff `*word == expected` with null timeout/uaddr2.
    unsafe {
        let _ = syscall(
            SYS_FUTEX,
            word.as_ptr(),
            FUTEX_WAIT_PRIVATE,
            expected,
            std::ptr::null::<std::ffi::c_void>(),
            std::ptr::null::<std::ffi::c_void>(),
            0u32,
        );
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[inline]
fn futex_wake(word: &AtomicU32, count: i32) {
    #[cfg(target_arch = "x86_64")]
    const SYS_FUTEX: std::ffi::c_long = 202;
    #[cfg(target_arch = "aarch64")]
    const SYS_FUTEX: std::ffi::c_long = 98;
    const FUTEX_WAKE_PRIVATE: i32 = 129;
    unsafe extern "C" {
        fn syscall(num: std::ffi::c_long, ...) -> std::ffi::c_long;
    }
    // SAFETY: `word` is an aligned `AtomicU32` living inside an `Arc`.
    unsafe {
        let _ = syscall(
            SYS_FUTEX,
            word.as_ptr(),
            FUTEX_WAKE_PRIVATE,
            count,
            std::ptr::null::<std::ffi::c_void>(),
            std::ptr::null::<std::ffi::c_void>(),
            0u32,
        );
    }
}

impl PleIoPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<PleIoPool> = OnceLock::new();
        POOL.get_or_init(Self::new)
    }

    fn new() -> Self {
        let workers = std::thread::available_parallelism()
            .map_or(32, |n| n.get().saturating_mul(3))
            .clamp(16, 96);
        let inner = Arc::new(PleIoInner {
            generation: AtomicU32::new(0),
            total: AtomicUsize::new(0),
            chunk: AtomicUsize::new(1),
            fn_data: AtomicPtr::new(std::ptr::null_mut()),
            fn_call: AtomicPtr::new(std::ptr::null_mut()),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            #[cfg(not(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            )))]
            wake_lock: Mutex::new(()),
            #[cfg(not(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            )))]
            wake_cv: std::sync::Condvar::new(),
        });
        for idx in 0..workers {
            let shared = Arc::clone(&inner);
            let _ = std::thread::Builder::new()
                .name(format!("siphon-ple-io-{idx}"))
                .spawn(move || {
                    let mut my_gen = 0u32;
                    loop {
                        #[cfg(all(
                            target_os = "linux",
                            any(target_arch = "x86_64", target_arch = "aarch64")
                        ))]
                        loop {
                            let cur = shared.generation.load(Ordering::Acquire);
                            if cur != my_gen {
                                my_gen = cur;
                                break;
                            }
                            futex_wait(&shared.generation, my_gen);
                        }
                        #[cfg(not(all(
                            target_os = "linux",
                            any(target_arch = "x86_64", target_arch = "aarch64")
                        )))]
                        {
                            let mut g = shared
                                .wake_lock
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            loop {
                                let cur = shared.generation.load(Ordering::Acquire);
                                if cur != my_gen {
                                    my_gen = cur;
                                    break;
                                }
                                g = shared
                                    .wake_cv
                                    .wait(g)
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                            }
                        }

                        // Dekker SeqCst pair with dispatcher's `total.store(0, SeqCst)` +
                        // `active.load(SeqCst) == 0` guarantees `fn_data`/`fn_call` stay valid.
                        shared.active.fetch_add(1, Ordering::SeqCst);
                        let total = shared.total.load(Ordering::SeqCst);
                        if total > 0 {
                            let chunk = shared.chunk.load(Ordering::Acquire);
                            let fn_data = shared.fn_data.load(Ordering::Acquire).cast_const();
                            let fn_call_ptr = shared.fn_call.load(Ordering::Acquire);
                            // SAFETY: `fn_call_ptr` was stored from `call_erased::<F>` before
                            // `generation` was incremented with `Release`.
                            let fn_call: fn(*const (), usize, usize) =
                                unsafe { std::mem::transmute(fn_call_ptr) };
                            loop {
                                let start = shared.next.fetch_add(chunk, Ordering::Relaxed);
                                if start >= total {
                                    break;
                                }
                                let end = (start + chunk).min(total);
                                fn_call(fn_data, start, end);
                                shared.done.fetch_add(end - start, Ordering::Release);
                            }
                        }
                        shared.active.fetch_sub(1, Ordering::SeqCst);
                    }
                });
        }
        Self {
            dispatch_lock: Mutex::new(()),
            workers,
            inner,
        }
    }

    fn dispatch<F: Fn(usize, usize) + Sync>(&self, total: usize, chunk: usize, work: F) {
        fn call_erased<F: Fn(usize, usize) + Sync>(ptr: *const (), start: usize, end: usize) {
            // SAFETY: `ptr` points to a live `F` on the dispatcher's stack; dispatcher waits
            // until `active == 0` after storing `total = 0` before returning.
            let f = unsafe { &*ptr.cast::<F>() };
            f(start, end);
        }

        if total == 0 {
            return;
        }
        let chunk = chunk.max(1);
        let tasks = total.div_ceil(chunk);
        if tasks <= 1 {
            work(0, total);
            return;
        }

        let _serial = self
            .dispatch_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.inner.next.store(0, Ordering::Relaxed);
        self.inner.done.store(0, Ordering::Relaxed);
        self.inner.chunk.store(chunk, Ordering::Relaxed);
        self.inner.fn_data.store(
            std::ptr::from_ref(&work).cast_mut().cast::<()>(),
            Ordering::Relaxed,
        );
        self.inner.fn_call.store(
            (call_erased::<F> as *const ()).cast_mut(),
            Ordering::Relaxed,
        );
        self.inner.total.store(total, Ordering::Release);
        self.inner.generation.fetch_add(1, Ordering::AcqRel);

        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            let wake_n = i32::try_from(tasks.saturating_sub(1).min(self.workers)).unwrap_or(64);
            futex_wake(&self.inner.generation, wake_n);
        }
        #[cfg(not(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )))]
        {
            let _g = self
                .inner
                .wake_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.inner.wake_cv.notify_all();
        }

        // Calling thread participates immediately alongside woken workers.
        loop {
            let start = self.inner.next.fetch_add(chunk, Ordering::Relaxed);
            if start >= total {
                break;
            }
            let end = (start + chunk).min(total);
            work(start, end);
            self.inner.done.fetch_add(end - start, Ordering::Release);
        }

        while self.inner.done.load(Ordering::Acquire) < total {
            std::hint::spin_loop();
        }
        self.inner.total.store(0, Ordering::SeqCst);
        while self.inner.active.load(Ordering::SeqCst) != 0 {
            std::hint::spin_loop();
        }
    }
}

/// Non-aliasing raw byte pointer wrapper for parallel disjoint-slice writes.
#[derive(Clone, Copy)]
struct SendMutPtr(*mut u8);

// SAFETY: Callers guarantee every parallel worker writes to strictly disjoint byte ranges.
unsafe impl Sync for SendMutPtr {}
// SAFETY: Same disjoint-range invariant as `Sync`.
unsafe impl Send for SendMutPtr {}

impl SendMutPtr {
    #[inline]
    unsafe fn slice_mut(self, off: usize, len: usize) -> &'static mut [u8] {
        // SAFETY: Caller guarantees `off..off + len` is in-bounds and uniquely owned.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(off), len) }
    }
}

/// Direct-mapped unpinned host RAM cache for hot decoded PLE n-gram rows (`<= 32 MiB` for FP8).
///
/// Consulted only on small decode/batch/verify gathers (`rows <= 32`) so repeated bigrams and
/// trigrams return in `< 1 µs` with zero syscalls, while large prefill chunks bypass the cache
/// to stream straight from the 64-thread `pread` pool without cache pollution.
const PLE_CACHE_BITS: u32 = 18;
const PLE_CACHE_SLOTS: usize = 1 << PLE_CACHE_BITS;

struct PleRowCache {
    row_bytes: usize,
    tags: Vec<u32>,
    data: Vec<u8>,
}

impl std::fmt::Debug for PleRowCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PleRowCache")
            .field("slots", &PLE_CACHE_SLOTS)
            .field("row_bytes", &self.row_bytes)
            .finish_non_exhaustive()
    }
}

impl PleRowCache {
    fn new(row_bytes: usize) -> Self {
        Self {
            row_bytes,
            tags: vec![u32::MAX; PLE_CACHE_SLOTS],
            data: vec![0u8; PLE_CACHE_SLOTS * row_bytes],
        }
    }

    #[inline]
    const fn slot(row_id: usize) -> usize {
        (row_id.wrapping_mul(0x9e37_79b9_7f4a_7c15_u64 as usize) >> (usize::BITS - PLE_CACHE_BITS))
            & (PLE_CACHE_SLOTS - 1)
    }

    #[inline]
    fn get(&self, row_id: usize, dst: &mut [u8]) -> bool {
        let Ok(tag) = u32::try_from(row_id) else {
            return false;
        };
        if tag == u32::MAX {
            return false;
        }
        let s = Self::slot(row_id);
        if self.tags[s] == tag {
            let off = s * self.row_bytes;
            dst.copy_from_slice(&self.data[off..off + self.row_bytes]);
            return true;
        }
        false
    }

    #[inline]
    fn insert(&mut self, row_id: usize, src: &[u8]) {
        let Ok(tag) = u32::try_from(row_id) else {
            return;
        };
        if tag == u32::MAX {
            return;
        }
        let s = Self::slot(row_id);
        self.tags[s] = tag;
        let off = s * self.row_bytes;
        self.data[off..off + self.row_bytes].copy_from_slice(src);
    }
}

/// Unpinned memory-mapped shard table for SSD-backed PLE n-gram lookups.
///
/// Retains `Arc<Mmap>` views directly into the checkpoint's `.safetensors` files with `0` bytes
/// of pinned host RAM, plus Unix `pread` file handles that bypass Linux `mmap_lock` contention
/// across worker threads.
#[derive(Debug, Clone)]
pub struct MmapPleShards {
    shards: Vec<MmapSlice>,
    #[cfg(unix)]
    pread_shards: Vec<Option<PreadShard>>,
    /// Cumulative row offsets per shard (`len == shards.len() + 1`).
    row_starts: Vec<usize>,
    /// Stored bytes per row (`ple_head_dim` for FP8, `ple_head_dim * 2` for BF16).
    row_bytes: usize,
}

impl MmapPleShards {
    /// Borrows the raw bytes of row `row_id` directly from its memory-mapped shard.
    #[inline]
    #[must_use]
    pub fn row_bytes(&self, row_id: usize) -> &[u8] {
        let s = self.row_starts.partition_point(|&start| start <= row_id) - 1;
        let local = row_id - self.row_starts[s];
        let off = local * self.row_bytes;
        &self.shards[s].as_bytes()[off..off + self.row_bytes]
    }

    /// Reads the raw bytes of row `row_id` into `dst`, using lock-free `pread` on Unix when
    /// available and falling back to the memory-mapped slice otherwise.
    #[inline]
    pub fn read_row_into(&self, row_id: usize, dst: &mut [u8]) {
        let s = self.row_starts.partition_point(|&start| start <= row_id) - 1;
        let local = row_id - self.row_starts[s];
        let off = local * self.row_bytes;
        #[cfg(unix)]
        if let Some(ps) = self.pread_shards.get(s).and_then(Option::as_ref) {
            use std::os::unix::fs::FileExt as _;
            if let Ok(off_u64) = u64::try_from(off)
                && ps.file.read_exact_at(dst, ps.byte_offset + off_u64).is_ok()
            {
                return;
            }
        }
        dst.copy_from_slice(&self.shards[s].as_bytes()[off..off + self.row_bytes]);
    }

    /// Total bytes across all mapped PLE shards.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.shards.iter().map(MmapSlice::len).sum()
    }
}

/// Host-mapped or SSD-mmap'd PLE n-gram embedding table (FP8-E4M3 + scalar scale or BF16).
#[derive(Debug)]
pub enum PleNgramTable {
    /// Quantized FP8-E4M3 table (`[total_ngram_vocab, ple_head_dim]`) in pinned `HostMapped` RAM.
    Fp8 {
        /// Concatenated 128-shard E4M3 bytes in pinned, device-mapped host RAM.
        data: HostMapped<u8>,
        /// Scalar FP8 dequantization multiplier (`ngram_embedding.weight_scale`).
        weight_scale: f32,
    },
    /// Full BF16 table (`[total_ngram_vocab, ple_head_dim]`) in pinned `HostMapped` RAM.
    Bf16 {
        /// Concatenated 128-shard BF16 elements in pinned, device-mapped host RAM.
        data: HostMapped<bf16>,
    },
    /// Quantized FP8-E4M3 table backed by unpinned OS `mmap` shards on SSD/NVMe (`0` pinned RAM).
    MmapFp8 {
        /// Memory-mapped shard slices (`MADV_RANDOM` advised).
        shards: MmapPleShards,
        /// Scalar FP8 dequantization multiplier (`ngram_embedding.weight_scale`).
        weight_scale: f32,
    },
    /// Full BF16 table backed by unpinned OS `mmap` shards on SSD/NVMe (`0` pinned RAM).
    MmapBf16 {
        /// Memory-mapped shard slices (`MADV_RANDOM` advised).
        shards: MmapPleShards,
    },
    /// TurboNAX HINT4XL (`L4G16M8-B128F`, `76 B/row`) table backed by unpinned OS `mmap` shards
    /// (`0` pinned RAM; decoded on CPU into BF16 staging rows during PLE gather).
    MmapHint4XL {
        /// Memory-mapped shard slices (`MADV_RANDOM` advised, `row_bytes == 76`).
        shards: MmapPleShards,
    },
    /// ModelOpt NVFP4 (`group_size=16`, `64 B` packed E2M1 + `8 B` E4M3 scales per 128-dim row,
    /// shared scalar `weight_scale_2`) table backed by unpinned OS `mmap` shards (`0` pinned RAM;
    /// decoded on CPU into BF16 staging rows during PLE gather).
    MmapNvfp4 {
        /// Memory-mapped packed E2M1 weight shards (`row_bytes == head_dim / 2`).
        shards: MmapPleShards,
        /// Memory-mapped E4M3 group-16 scale shards (`row_bytes == head_dim / 16`).
        scale_shards: MmapPleShards,
        /// Shared global F32 outer scale (`ngram_embedding.weight_scale_2`).
        weight_scale_2: f32,
    },
}

impl PleNgramTable {
    /// Returns `true` if this PLE table uses unpinned SSD/OS-page-cache `mmap` residency.
    #[must_use]
    pub const fn is_mmap(&self) -> bool {
        matches!(
            self,
            Self::MmapFp8 { .. }
                | Self::MmapBf16 { .. }
                | Self::MmapHint4XL { .. }
                | Self::MmapNvfp4 { .. }
        )
    }

    /// Short human-readable residency + format label.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::Fp8 { .. } => "fp8-pinned",
            Self::Bf16 { .. } => "bf16-pinned",
            Self::MmapFp8 { .. } => "fp8-mmap",
            Self::MmapBf16 { .. } => "bf16-mmap",
            Self::MmapHint4XL { .. } => "hint4xl-mmap",
            Self::MmapNvfp4 { .. } => "nvfp4-mmap",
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
    mmap_row_cache: Mutex<Option<PleRowCache>>,
}

impl PleWeights {
    #[inline]
    fn compute_row_id(&self, t0: i64, t1: i64, t2: i64, heads_per_ngram: usize, h: usize) -> usize {
        let m0 = self.layer_multipliers_host[0];
        let m1 = self.layer_multipliers_host[1];
        let m2 = self.layer_multipliers_host[2];
        let bigram = t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1);
        let mixed = if h < heads_per_ngram {
            bigram
        } else {
            bigram ^ t2.wrapping_mul(m2)
        };
        let modulo = self.head_vocab_sizes_host[h];
        let mut rem = mixed % modulo;
        if rem < 0 {
            rem += modulo;
        }
        usize::try_from(rem + self.head_offsets_host[h]).expect("non-negative PLE row id")
    }

    #[inline]
    fn read_decoded_row(&self, shards: &MmapPleShards, row_id: usize, dst: &mut [u8]) {
        match &self.ngram_table {
            PleNgramTable::MmapHint4XL { .. } => {
                let mut raw = [0u8; 76];
                shards.read_row_into(row_id, &mut raw);
                decode_ple_hint4xl_row_to_bf16_bytes(&raw, dst);
            }
            PleNgramTable::MmapNvfp4 {
                scale_shards,
                weight_scale_2,
                ..
            } => {
                let mut w_buf = [0u8; 128];
                let mut s_buf = [0u8; 16];
                let w_len = shards.row_bytes;
                let s_len = scale_shards.row_bytes;
                if w_len <= w_buf.len() && s_len <= s_buf.len() {
                    shards.read_row_into(row_id, &mut w_buf[..w_len]);
                    scale_shards.read_row_into(row_id, &mut s_buf[..s_len]);
                    decode_ple_nvfp4_row_to_bf16_bytes(
                        &w_buf[..w_len],
                        &s_buf[..s_len],
                        *weight_scale_2,
                        dst,
                    );
                } else {
                    decode_ple_nvfp4_row_to_bf16_bytes(
                        shards.row_bytes(row_id),
                        scale_shards.row_bytes(row_id),
                        *weight_scale_2,
                        dst,
                    );
                }
            }
            _ => shards.read_row_into(row_id, dst),
        }
    }

    /// Gathers `rows * 2 * heads_per_ngram` PLE head rows using `triple_for(r)` via either
    /// the hot-row RAM cache + parallel `pread` miss-fetch (`rows <= 32`) or direct 64-thread
    /// `pread` streaming (`rows > 32`).
    fn gather_mmap_with<F>(
        &self,
        rows: usize,
        heads_per_ngram: usize,
        dst_bytes: &mut [u8],
        triple_for: F,
    ) where
        F: Fn(usize) -> (i64, i64, i64) + Sync,
    {
        let Some((shards, out_rb)) = self.mmap_shards() else {
            return;
        };
        if rows == 0 {
            return;
        }
        let ngram_heads = 2 * heads_per_ngram;
        let row_stride = ngram_heads * out_rb;
        debug_assert!(dst_bytes.len() >= rows * row_stride);

        if rows <= 32 {
            // Decode / batch / verify path: consult hot-row RAM cache first so repeated n-grams
            // complete in < 1 us with zero syscalls; fetch all cache misses in parallel via pread.
            let total = rows * ngram_heads;
            let mut misses: Vec<(usize, usize)> = Vec::new();
            {
                let mut guard = self
                    .mmap_row_cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let cache = guard.get_or_insert_with(|| PleRowCache::new(out_rb));
                for r in 0..rows {
                    let (t0, t1, t2) = triple_for(r);
                    let m0 = self.layer_multipliers_host[0];
                    let m1 = self.layer_multipliers_host[1];
                    let m2 = self.layer_multipliers_host[2];
                    let bigram = t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1);
                    let trigram = bigram ^ t2.wrapping_mul(m2);
                    for h in 0..ngram_heads {
                        let mixed = if h < heads_per_ngram { bigram } else { trigram };
                        let modulo = self.head_vocab_sizes_host[h];
                        let mut rem = mixed % modulo;
                        if rem < 0 {
                            rem += modulo;
                        }
                        let row_id = usize::try_from(rem + self.head_offsets_host[h])
                            .expect("non-negative PLE row id");
                        let dst_off = r * row_stride + h * out_rb;
                        if !cache.get(row_id, &mut dst_bytes[dst_off..dst_off + out_rb]) {
                            misses.push((dst_off, row_id));
                        }
                    }
                }
            }
            if misses.is_empty() {
                return;
            }
            if misses.len() <= 2 {
                for &(dst_off, row_id) in &misses {
                    self.read_decoded_row(
                        shards,
                        row_id,
                        &mut dst_bytes[dst_off..dst_off + out_rb],
                    );
                }
            } else {
                let dst_ptr = SendMutPtr(dst_bytes.as_mut_ptr());
                let misses_slice = misses.as_slice();
                PleIoPool::global().dispatch(misses_slice.len(), 1, |start, end| {
                    for &(dst_off, row_id) in &misses_slice[start..end] {
                        // SAFETY: Each `(r, h)` produces a distinct `dst_off` within
                        // `dst_bytes[..total * out_rb]`.
                        let dst = unsafe { dst_ptr.slice_mut(dst_off, out_rb) };
                        self.read_decoded_row(shards, row_id, dst);
                    }
                });
            }
            let mut guard = self
                .mmap_row_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(cache) = guard.as_mut() {
                for &(dst_off, row_id) in &misses {
                    cache.insert(row_id, &dst_bytes[dst_off..dst_off + out_rb]);
                }
            }
            let _ = total;
            return;
        }

        // Prefill path (`rows > 32`): stream all `rows * ngram_heads` reads across the persistent
        // 64-thread `pread` pool with zero cache pollution and zero `mmap_lock` contention.
        let total = rows * ngram_heads;
        let dst_ptr = SendMutPtr(dst_bytes.as_mut_ptr());
        let chunk = if total <= 256 { 1 } else { 4 };
        PleIoPool::global().dispatch(total, chunk, |start, end| {
            for idx in start..end {
                let r = idx / ngram_heads;
                let h = idx - r * ngram_heads;
                let (t0, t1, t2) = triple_for(r);
                let row_id = self.compute_row_id(t0, t1, t2, heads_per_ngram, h);
                // SAFETY: `idx` is unique across all workers and `idx * out_rb + out_rb <= dst_bytes.len()`.
                let dst = unsafe { dst_ptr.slice_mut(idx * out_rb, out_rb) };
                self.read_decoded_row(shards, row_id, dst);
            }
        });
    }

    fn mmap_shards(&self) -> Option<(&MmapPleShards, usize)> {
        match &self.ngram_table {
            PleNgramTable::MmapFp8 { shards, .. } | PleNgramTable::MmapBf16 { shards } => {
                Some((shards, shards.row_bytes))
            }
            PleNgramTable::MmapHint4XL { shards } => Some((shards, 256)),
            PleNgramTable::MmapNvfp4 { shards, .. } => Some((shards, shards.row_bytes * 4)),
            PleNgramTable::Fp8 { .. } | PleNgramTable::Bf16 { .. } => None,
        }
    }

    /// Gathers sequential single-stream or verify-tree PLE rows from unpinned `mmap` shards
    /// directly into `dst_bytes` (`rows * ngram_heads * row_bytes`), matching `qwen4_ple_gather_*`
    /// bit-for-bit.
    pub fn gather_mmap_single_into(
        &self,
        tokens: &[u32],
        hist: [i64; 2],
        branch_parent: Option<usize>,
        heads_per_ngram: usize,
        eos_id: i64,
        dst_bytes: &mut [u8],
    ) {
        let rows = tokens.len();
        let hist_at = |idx: usize| -> i64 {
            if idx < 2 {
                hist[idx]
            } else {
                i64::from(tokens[idx - 2])
            }
        };
        let triple_for = |r: usize| -> (i64, i64, i64) {
            let p = r + 2;
            let t0 = hist_at(p);
            if let Some(bp) = branch_parent
                && r == rows - 1
            {
                let t1 = hist_at(bp + 2);
                let t2 = if t1 == eos_id {
                    eos_id
                } else {
                    hist_at(bp + 1)
                };
                (t0, t1, t2)
            } else {
                let t1 = hist_at(p - 1);
                let t2 = if t1 == eos_id { eos_id } else { hist_at(p - 2) };
                (t0, t1, t2)
            }
        };
        self.gather_mmap_with(rows, heads_per_ngram, dst_bytes, triple_for);
    }

    /// Gathers batched single-token PLE rows (`1` token per slot) from unpinned `mmap` shards
    /// directly into `dst_bytes`, matching `qwen4_ple_gather_*_batch` bit-for-bit.
    pub fn gather_mmap_batch_into(
        &self,
        tokens: &[u32],
        slot_hists: &[[i64; 2]],
        heads_per_ngram: usize,
        eos_id: i64,
        dst_bytes: &mut [u8],
    ) {
        let batch = tokens.len();
        debug_assert_eq!(batch, slot_hists.len());
        self.gather_mmap_with(batch, heads_per_ngram, dst_bytes, |r| {
            let t0 = i64::from(tokens[r]);
            let t1 = slot_hists[r][1];
            let t2 = if t1 == eos_id {
                eos_id
            } else {
                slot_hists[r][0]
            };
            (t0, t1, t2)
        });
    }

    /// Gathers batched speculative-verify PLE rows (`batch` streams × `w` sequential tokens)
    /// from unpinned `mmap` shards directly into `dst_bytes`, matching
    /// `qwen4_ple_gather_*_batch_verify` bit-for-bit.
    pub fn gather_mmap_batch_verify_into(
        &self,
        tokens: &[u32],
        slot_hists: &[[i64; 2]],
        w: usize,
        heads_per_ngram: usize,
        eos_id: i64,
        dst_bytes: &mut [u8],
    ) {
        let batch = slot_hists.len();
        let rows = batch * w;
        debug_assert_eq!(tokens.len(), rows);
        self.gather_mmap_with(rows, heads_per_ngram, dst_bytes, |r| {
            let b = r / w;
            let j = r - b * w;
            let base = b * w;
            let h = slot_hists[b];
            let t0 = i64::from(tokens[base + j]);
            let t1 = if j == 0 {
                h[1]
            } else {
                i64::from(tokens[base + j - 1])
            };
            let t2 = if t1 == eos_id {
                eos_id
            } else if j == 0 {
                h[0]
            } else if j == 1 {
                h[1]
            } else {
                i64::from(tokens[base + j - 2])
            };
            (t0, t1, t2)
        });
    }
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

struct Loader<'a> {
    checkpoint: &'a Checkpoint,
    stream: &'a Arc<CudaStream>,
}

impl Loader<'_> {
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

    fn bf16(&self, name: &str, expected_shape: &[usize]) -> anyhow::Result<CudaSlice<bf16>> {
        let values = self.bf16_host(name, expected_shape)?;
        self.stream
            .clone_htod(&values)
            .with_context(|| format!("uploading {name}"))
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

    fn load_hc(
        &self,
        prefix: &str,
        cfg: &Qwen4Config,
        has_inject: bool,
    ) -> anyhow::Result<HyperConnectionWeights> {
        let hc_h = cfg.hc_hidden_size();
        let hc_norm = self.bf16(&format!("{prefix}.hc_norm.weight"), &[hc_h])?;
        let input_mix_down = Qwen4DenseMatrix::bf16(
            self.bf16(
                &format!("{prefix}.input_mix_weight_down.weight"),
                &[cfg.hc_lowrank, hc_h],
            )?,
            cfg.hc_lowrank,
            hc_h,
        );
        let input_mix_up = Qwen4DenseMatrix::bf16(
            self.bf16(
                &format!("{prefix}.input_mix_weight_up.weight"),
                &[hc_h, cfg.hc_lowrank],
            )?,
            hc_h,
            cfg.hc_lowrank,
        );
        let block_inject = if has_inject {
            Some(self.bf16(
                &format!("{prefix}.block_inject_weight.weight"),
                &[cfg.hc_count, hc_h],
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
            HashMap::new()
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
        let key_proj = Qwen4DenseMatrix::bf16(
            self.bf16(&format!("{prefix}.key_proj.weight"), &[hc_h, ple_dim])?,
            hc_h,
            ple_dim,
        );
        let value_proj = Qwen4DenseMatrix::bf16(
            self.bf16(
                &format!("{prefix}.value_proj.weight"),
                &[cfg.hidden_size, ple_dim],
            )?,
            cfg.hidden_size,
            ple_dim,
        );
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
            in_proj_qkv: Qwen4DenseMatrix::bf16(
                self.bf16(&format!("{prefix}.in_proj_qkv.weight"), &[conv_dim, h])?,
                conv_dim,
                h,
            ),
            in_proj_z: Qwen4DenseMatrix::bf16(
                self.bf16(&format!("{prefix}.in_proj_z.weight"), &[v_dim, h])?,
                v_dim,
                h,
            ),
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
            out_proj: Qwen4DenseMatrix::bf16(
                self.bf16(&format!("{prefix}.out_proj.weight"), &[h, v_dim])?,
                h,
                v_dim,
            ),
        })
    }

    fn load_qsa(&self, prefix: &str, cfg: &Qwen4Config) -> anyhow::Result<QsaWeights> {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        Ok(QsaWeights {
            q_proj: Qwen4DenseMatrix::bf16(
                self.bf16(&format!("{prefix}.q_proj.weight"), &[q_dim * 2, h])?,
                q_dim * 2,
                h,
            ),
            k_proj: Qwen4DenseMatrix::bf16(
                self.bf16(&format!("{prefix}.k_proj.weight"), &[kv_dim, h])?,
                kv_dim,
                h,
            ),
            v_proj: Qwen4DenseMatrix::bf16(
                self.bf16(&format!("{prefix}.v_proj.weight"), &[kv_dim, h])?,
                kv_dim,
                h,
            ),
            o_proj: Qwen4DenseMatrix::bf16(
                self.bf16(&format!("{prefix}.o_proj.weight"), &[h, q_dim])?,
                h,
                q_dim,
            ),
            q_norm: self.bf16(&format!("{prefix}.q_norm.weight"), &[cfg.head_dim])?,
            k_norm: self.bf16(&format!("{prefix}.k_norm.weight"), &[cfg.head_dim])?,
            idx_qk_proj: Qwen4DenseMatrix::bf16(
                self.bf16(
                    &format!("{prefix}.indexer.index_qk_proj.weight"),
                    &[idx_dim, h],
                )?,
                idx_dim,
                h,
            ),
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
            let (wd, ws, wb) = self.raw(&format!("{base}.weight"))?;
            ensure!(
                wd == Dtype::U8 && ws == [rows, cols / 2],
                "{base}.weight has {wd:?} {ws:?}, expected U8 [{rows}, {}]",
                cols / 2
            );
            all_w[e * w_bytes_each..(e + 1) * w_bytes_each].copy_from_slice(wb);

            let (sd, ss, sb) = self.raw(&format!("{base}.weight_scale"))?;
            ensure!(
                (sd == Dtype::F8_E4M3 || sd == Dtype::U8) && ss == [rows, cols / 16],
                "{base}.weight_scale has {sd:?} {ss:?}, expected F8_E4M3 [{rows}, {}]",
                cols / 16
            );
            all_s[e * s_bytes_each..(e + 1) * s_bytes_each].copy_from_slice(sb);

            all_s2.push(self.f32_scalar(&format!("{base}.weight_scale_2"))?);
        }

        let w_buf = if offload {
            let mapped = if cacheable_host {
                HostMapped::new_cacheable(self.stream, &all_w)
            } else {
                HostMapped::new(self.stream, &all_w)
            }
            .with_context(|| format!("offloading {mlp_prefix}.{proj}.weight"))?;
            DeviceOrHost::Host(mapped)
        } else {
            DeviceOrHost::Device(
                self.stream
                    .clone_htod(&all_w)
                    .with_context(|| format!("uploading {mlp_prefix}.{proj}.weight"))?,
            )
        };
        let s_buf = if offload {
            let mapped = if cacheable_host {
                HostMapped::new_cacheable(self.stream, &all_s)
            } else {
                HostMapped::new(self.stream, &all_s)
            }
            .with_context(|| format!("offloading {mlp_prefix}.{proj}.weight_scale"))?;
            DeviceOrHost::Host(mapped)
        } else {
            DeviceOrHost::Device(
                self.stream
                    .clone_htod(&all_s)
                    .with_context(|| format!("uploading {mlp_prefix}.{proj}.weight_scale"))?,
            )
        };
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
        let shared_gate_proj = Qwen4DenseMatrix::bf16(
            self.bf16(
                &format!("{prefix}.shared_expert.gate_proj.weight"),
                &[s_inter, h],
            )?,
            s_inter,
            h,
        );
        let shared_up_proj = Qwen4DenseMatrix::bf16(
            self.bf16(
                &format!("{prefix}.shared_expert.up_proj.weight"),
                &[s_inter, h],
            )?,
            s_inter,
            h,
        );
        let shared_down_proj = Qwen4DenseMatrix::bf16(
            self.bf16(
                &format!("{prefix}.shared_expert.down_proj.weight"),
                &[h, s_inter],
            )?,
            h,
            s_inter,
        );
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

    #[expect(
        clippy::too_many_lines,
        reason = "streams and quantizes stacked BF16 MTP experts in chunks or loads native FP8-b128"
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
        let shared_gate_proj = Qwen4DenseMatrix::bf16(
            self.bf16(
                &format!("{prefix}.shared_expert.gate_proj.weight"),
                &[s_inter, h],
            )?,
            s_inter,
            h,
        );
        let shared_up_proj = Qwen4DenseMatrix::bf16(
            self.bf16(
                &format!("{prefix}.shared_expert.up_proj.weight"),
                &[s_inter, h],
            )?,
            s_inter,
            h,
        );
        let shared_down_proj = Qwen4DenseMatrix::bf16(
            self.bf16(
                &format!("{prefix}.shared_expert.down_proj.weight"),
                &[h, s_inter],
            )?,
            h,
            s_inter,
        );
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

            let chunk = 16usize;
            let mut host_g = vec![bf16::ZERO; chunk * inter * h];
            let mut host_u = vec![bf16::ZERO; chunk * inter * h];
            let mut host_d = vec![bf16::ZERO; chunk * h * inter];
            let mut dev_gu = self.stream.alloc_zeros::<bf16>(chunk * inter * h)?;
            let mut dev_dn = self.stream.alloc_zeros::<bf16>(chunk * h * inter)?;

            let gu_e_bytes = 2 * inter * h * 2;
            let dn_e_bytes = h * inter * 2;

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

                for e0 in (0..ne).step_by(chunk) {
                    let cnt = (ne - e0).min(chunk);
                    for local in 0..cnt {
                        let e = e0 + local;
                        let e_gu = &gu_bytes[e * gu_e_bytes..(e + 1) * gu_e_bytes];
                        let half = inter * h * 2;
                        let dst_g = &mut host_g[local * inter * h..(local + 1) * inter * h];
                        copy_le_bf16_bytes(&e_gu[..half], dst_g);
                        let dst_u = &mut host_u[local * inter * h..(local + 1) * inter * h];
                        copy_le_bf16_bytes(&e_gu[half..], dst_u);
                        let e_dn = &dn_bytes[e * dn_e_bytes..(e + 1) * dn_e_bytes];
                        let dst_d = &mut host_d[local * h * inter..(local + 1) * h * inter];
                        copy_le_bf16_bytes(e_dn, dst_d);
                    }

                    let elems_gu = cnt * inter * h;
                    let mut dev_gu_v = dev_gu.slice_mut(..elems_gu);
                    self.stream
                        .memcpy_htod(&host_g[..elems_gu], &mut dev_gu_v)?;
                    ops.quantize_nvfp4_experts(
                        self.stream,
                        &dev_gu_v,
                        &mut gate_w.slice_mut(e0 * gu_weight_stride..(e0 + cnt) * gu_weight_stride),
                        &mut gate_s.slice_mut(e0 * gu_scale_stride..(e0 + cnt) * gu_scale_stride),
                        &mut gate_s2.slice_mut(e0..e0 + cnt),
                        cnt,
                        inter,
                        h,
                    )?;

                    self.stream
                        .memcpy_htod(&host_u[..elems_gu], &mut dev_gu_v)?;
                    ops.quantize_nvfp4_experts(
                        self.stream,
                        &dev_gu_v,
                        &mut up_w.slice_mut(e0 * gu_weight_stride..(e0 + cnt) * gu_weight_stride),
                        &mut up_s.slice_mut(e0 * gu_scale_stride..(e0 + cnt) * gu_scale_stride),
                        &mut up_s2.slice_mut(e0..e0 + cnt),
                        cnt,
                        inter,
                        h,
                    )?;

                    let elems_dn = cnt * h * inter;
                    let mut dev_dn_v = dev_dn.slice_mut(..elems_dn);
                    self.stream
                        .memcpy_htod(&host_d[..elems_dn], &mut dev_dn_v)?;
                    ops.quantize_nvfp4_experts(
                        self.stream,
                        &dev_dn_v,
                        &mut down_w.slice_mut(e0 * dn_weight_stride..(e0 + cnt) * dn_weight_stride),
                        &mut down_s.slice_mut(e0 * dn_scale_stride..(e0 + cnt) * dn_scale_stride),
                        &mut down_s2.slice_mut(e0..e0 + cnt),
                        cnt,
                        h,
                        inter,
                    )?;
                }
                self.stream.synchronize()?;

                Qwen4MtpRoutedExperts::Nvfp4 {
                    gate_w,
                    gate_s,
                    gate_s2,
                    up_w,
                    up_s,
                    up_s2,
                    down_w,
                    down_s,
                    down_s2,
                }
            } else {
                let mut gate_q = self.stream.alloc_zeros::<u8>(ne * inter * h)?;
                let mut gate_s = self.stream.alloc_zeros::<f32>(ne * inter)?;
                let mut up_q = self.stream.alloc_zeros::<u8>(ne * inter * h)?;
                let mut up_s = self.stream.alloc_zeros::<f32>(ne * inter)?;
                let mut down_q = self.stream.alloc_zeros::<u8>(ne * h * inter)?;
                let mut down_s = self.stream.alloc_zeros::<f32>(ne * h)?;
                let mut gu_quant = self.stream.alloc_zeros::<u8>(chunk * inter * h)?;
                let mut gu_scales = self.stream.alloc_zeros::<f32>(chunk * inter)?;
                let mut down_quant = self.stream.alloc_zeros::<u8>(chunk * h * inter)?;
                let mut down_scales = self.stream.alloc_zeros::<f32>(chunk * h)?;

                for e0 in (0..ne).step_by(chunk) {
                    let cnt = (ne - e0).min(chunk);
                    for local in 0..cnt {
                        let e = e0 + local;
                        let e_gu = &gu_bytes[e * gu_e_bytes..(e + 1) * gu_e_bytes];
                        let half = inter * h * 2;
                        let dst_g = &mut host_g[local * inter * h..(local + 1) * inter * h];
                        copy_le_bf16_bytes(&e_gu[..half], dst_g);
                        let dst_u = &mut host_u[local * inter * h..(local + 1) * inter * h];
                        copy_le_bf16_bytes(&e_gu[half..], dst_u);
                        let e_dn = &dn_bytes[e * dn_e_bytes..(e + 1) * dn_e_bytes];
                        let dst_d = &mut host_d[local * h * inter..(local + 1) * h * inter];
                        copy_le_bf16_bytes(e_dn, dst_d);
                    }

                    let rows_gu = cnt * inter;
                    let elems_gu = rows_gu * h;
                    let mut dev_gu_v = dev_gu.slice_mut(..elems_gu);
                    self.stream
                        .memcpy_htod(&host_g[..elems_gu], &mut dev_gu_v)?;
                    ops.quantize_fp8_rows(
                        self.stream,
                        &dev_gu_v,
                        &mut gu_quant,
                        &mut gu_scales,
                        rows_gu,
                        h,
                    )?;
                    self.stream.memcpy_dtod(
                        &gu_quant.slice(..elems_gu),
                        &mut gate_q.slice_mut(e0 * inter * h..(e0 + cnt) * inter * h),
                    )?;
                    self.stream.memcpy_dtod(
                        &gu_scales.slice(..rows_gu),
                        &mut gate_s.slice_mut(e0 * inter..(e0 + cnt) * inter),
                    )?;

                    self.stream
                        .memcpy_htod(&host_u[..elems_gu], &mut dev_gu_v)?;
                    ops.quantize_fp8_rows(
                        self.stream,
                        &dev_gu_v,
                        &mut gu_quant,
                        &mut gu_scales,
                        rows_gu,
                        h,
                    )?;
                    self.stream.memcpy_dtod(
                        &gu_quant.slice(..elems_gu),
                        &mut up_q.slice_mut(e0 * inter * h..(e0 + cnt) * inter * h),
                    )?;
                    self.stream.memcpy_dtod(
                        &gu_scales.slice(..rows_gu),
                        &mut up_s.slice_mut(e0 * inter..(e0 + cnt) * inter),
                    )?;

                    let rows_dn = cnt * h;
                    let elems_dn = rows_dn * inter;
                    let mut dev_dn_v = dev_dn.slice_mut(..elems_dn);
                    self.stream
                        .memcpy_htod(&host_d[..elems_dn], &mut dev_dn_v)?;
                    ops.quantize_fp8_rows(
                        self.stream,
                        &dev_dn_v,
                        &mut down_quant,
                        &mut down_scales,
                        rows_dn,
                        inter,
                    )?;
                    self.stream.memcpy_dtod(
                        &down_quant.slice(..elems_dn),
                        &mut down_q.slice_mut(e0 * h * inter..(e0 + cnt) * h * inter),
                    )?;
                    self.stream.memcpy_dtod(
                        &down_scales.slice(..rows_dn),
                        &mut down_s.slice_mut(e0 * h..(e0 + cnt) * h),
                    )?;
                }
                self.stream.synchronize()?;

                Qwen4MtpRoutedExperts::PerRowFp8 {
                    gate_q,
                    gate_s,
                    up_q,
                    up_s,
                    down_q,
                    down_s,
                }
            }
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

            let chunk = 16usize;
            let mut host_g = vec![bf16::ZERO; chunk * inter * h];
            let mut host_u = vec![bf16::ZERO; chunk * inter * h];
            let mut host_d = vec![bf16::ZERO; chunk * h * inter];
            let mut dev_gu = self.stream.alloc_zeros::<bf16>(chunk * inter * h)?;
            let mut dev_dn = self.stream.alloc_zeros::<bf16>(chunk * h * inter)?;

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

            let gu_blk_k = h / 256;
            let dn_blk_k = inter / 256;
            let gu_e_bytes = 2 * inter * h;
            let gu_e_sc = 2 * inter * gu_blk_k;
            let dn_e_bytes = h * inter;
            let dn_e_sc = h * dn_blk_k;

            for e0 in (0..ne).step_by(chunk) {
                let cnt = (ne - e0).min(chunk);
                for local in 0..cnt {
                    let e = e0 + local;
                    let e_gu = &gu_bytes[e * gu_e_bytes..(e + 1) * gu_e_bytes];
                    let e_gu_sc = &gu_scales[e * gu_e_sc..(e + 1) * gu_e_sc];
                    let half_b = inter * h;
                    let half_s = inter * gu_blk_k;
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

                let elems_gu = cnt * inter * h;
                let mut dev_gu_v = dev_gu.slice_mut(..elems_gu);
                self.stream
                    .memcpy_htod(&host_g[..elems_gu], &mut dev_gu_v)?;
                ops.quantize_nvfp4_experts(
                    self.stream,
                    &dev_gu_v,
                    &mut gate_w.slice_mut(e0 * gu_weight_stride..(e0 + cnt) * gu_weight_stride),
                    &mut gate_s.slice_mut(e0 * gu_scale_stride..(e0 + cnt) * gu_scale_stride),
                    &mut gate_s2.slice_mut(e0..e0 + cnt),
                    cnt,
                    inter,
                    h,
                )?;

                self.stream
                    .memcpy_htod(&host_u[..elems_gu], &mut dev_gu_v)?;
                ops.quantize_nvfp4_experts(
                    self.stream,
                    &dev_gu_v,
                    &mut up_w.slice_mut(e0 * gu_weight_stride..(e0 + cnt) * gu_weight_stride),
                    &mut up_s.slice_mut(e0 * gu_scale_stride..(e0 + cnt) * gu_scale_stride),
                    &mut up_s2.slice_mut(e0..e0 + cnt),
                    cnt,
                    inter,
                    h,
                )?;

                let elems_dn = cnt * h * inter;
                let mut dev_dn_v = dev_dn.slice_mut(..elems_dn);
                self.stream
                    .memcpy_htod(&host_d[..elems_dn], &mut dev_dn_v)?;
                ops.quantize_nvfp4_experts(
                    self.stream,
                    &dev_dn_v,
                    &mut down_w.slice_mut(e0 * dn_weight_stride..(e0 + cnt) * dn_weight_stride),
                    &mut down_s.slice_mut(e0 * dn_scale_stride..(e0 + cnt) * dn_scale_stride),
                    &mut down_s2.slice_mut(e0..e0 + cnt),
                    cnt,
                    h,
                    inter,
                )?;
            }
            self.stream.synchronize()?;

            Qwen4MtpRoutedExperts::Nvfp4 {
                gate_w,
                gate_s,
                gate_s2,
                up_w,
                up_s,
                up_s2,
                down_w,
                down_s,
                down_s2,
            }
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
            fc_embedding: Qwen4DenseMatrix::bf16(
                self.bf16("mtp.fc_embedding.weight", &[h, h])?,
                h,
                h,
            ),
            fc_hidden: Qwen4DenseMatrix::bf16(self.bf16("mtp.fc_hidden.weight", &[h, h])?, h, h),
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

/// Rank-`k` F32 output-space directional projection (`y <- y - strength * B (B^T y)`).
///
/// Stored transposed as `[rank, hidden]` F32 on device for coalesced `float4` reads.
#[derive(Debug)]
pub struct Qwen4BasisEdit {
    /// Device F32 basis `[rank, hidden]` row-major.
    pub basis: CudaSlice<f32>,
    /// Basis rank (`1..=32`, typically 2).
    pub rank: usize,
    /// Effective projection strength (`s * scale`).
    pub strength: f32,
}

/// Per-layer runtime abliteration projections applied to branch outputs before HC injection.
#[derive(Debug, Default)]
pub struct Qwen4LayerEdit {
    /// Projection applied to attention / Gated DeltaNet `block_out` (`o_proj` / `out_proj`).
    pub attn: Option<Qwen4BasisEdit>,
    /// Projection applied to combined `mlp` `block_out` (`sigmoid(gate)*shared + routed`).
    pub mlp_combined: Option<Qwen4BasisEdit>,
    /// Projection applied only to `shared_out` before routed-expert combination (used when a
    /// checkpoint edits `shared_expert.down_proj` without editing `experts.down_proj`).
    pub mlp_shared_only: Option<Qwen4BasisEdit>,
}

/// Runtime output-space directional ablation (`edit.safetensors`, e.g.
/// `OpenUncensored/Qwen4-35B-A3B-Uncensored/edit.safetensors`) applied identically to BF16,
/// FP8-b128, and NVFP4 checkpoints with zero weight duplication and zero re-quantization loss.
#[derive(Debug)]
pub struct Qwen4Abliteration {
    /// Per-layer edits indexed by `0..num_hidden_layers`.
    pub layers: Vec<Qwen4LayerEdit>,
    /// Hidden dimension the bases were validated against.
    pub hidden_size: usize,
    /// Number of layers that have at least one active projection.
    pub active_layers: usize,
    /// Scale multiplier applied to the file's per-tensor strengths.
    pub scale: f32,
}

impl Qwen4Abliteration {
    /// Loads a `safetensors` directional edit file containing `<tensor>.B` (`F32 [hidden, rank]`)
    /// and `<tensor>.s` (`F32 [1]`) pairs and uploads transposed `[rank, hidden]` bases to GPU.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read, contains incompatible tensor shapes/dtypes,
    /// edits routed experts differently from the shared expert in the same layer, or CUDA upload
    /// fails.
    #[expect(
        clippy::too_many_lines,
        reason = "parses, validates, transposes, and uploads per-layer safetensors bases"
    )]
    pub fn load(
        stream: &Arc<CudaStream>,
        path: &Path,
        config: &Qwen4Config,
        scale: f32,
    ) -> anyhow::Result<Self> {
        ensure!(
            scale.is_finite() && scale >= 0.0,
            "abliterate scale must be finite and non-negative, got {scale}"
        );
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let st = SafeTensors::deserialize(&bytes)
            .with_context(|| format!("parsing safetensors {}", path.display()))?;

        let hidden = config.hidden_size;
        let num_layers = config.num_hidden_layers;

        let load_pair = |prefix: &str| -> anyhow::Result<Option<(Vec<f32>, usize, f32)>> {
            let b_name = format!("{prefix}.B");
            let s_name = format!("{prefix}.s");
            let Ok(b_view) = st.tensor(&b_name) else {
                return Ok(None);
            };
            let s_view = st
                .tensor(&s_name)
                .with_context(|| format!("missing scalar strength tensor {s_name}"))?;
            ensure!(
                b_view.dtype() == Dtype::F32,
                "{b_name} has dtype {:?}, expected F32",
                b_view.dtype()
            );
            ensure!(
                s_view.dtype() == Dtype::F32 && s_view.data().len() == 4,
                "{s_name} has dtype {:?} shape {:?}, expected scalar F32",
                s_view.dtype(),
                s_view.shape()
            );
            let b_shape = b_view.shape();
            ensure!(
                b_shape.len() == 2 && b_shape[0] == hidden && (1..=32).contains(&b_shape[1]),
                "{b_name} has shape {b_shape:?}, expected [{hidden}, 1..=32]"
            );
            let rank = b_shape[1];
            let s_raw =
                f32::from_le_bytes(s_view.data()[..4].try_into().expect("validated 4 bytes"));
            let b_bytes = b_view.data();
            let (chunks, _) = b_bytes.as_chunks::<4>();
            let mut b_col = vec![0.0f32; hidden * rank];
            for (i, chunk) in chunks.iter().enumerate() {
                b_col[i] = f32::from_le_bytes(*chunk);
            }
            // Transpose `[hidden, rank]` -> `[rank, hidden]` for coalesced `float4` loads.
            let mut b_row = vec![0.0f32; rank * hidden];
            for d in 0..hidden {
                for r in 0..rank {
                    b_row[r * hidden + d] = b_col[d * rank + r];
                }
            }
            Ok(Some((b_row, rank, s_raw * scale)))
        };

        let upload = |host: &[f32], rank: usize, strength: f32| -> anyhow::Result<Qwen4BasisEdit> {
            Ok(Qwen4BasisEdit {
                basis: stream.clone_htod(host)?,
                rank,
                strength,
            })
        };

        let mut layers = Vec::with_capacity(num_layers);
        let mut active_layers = 0usize;
        for (l, layer_type) in config.layer_types.iter().enumerate().take(num_layers) {
            let attn_prefix = match layer_type {
                Qwen4LayerType::LinearAttention => {
                    format!("model.language_model.layers.{l}.linear_attn.out_proj.weight")
                }
                Qwen4LayerType::FullAttention => {
                    format!("model.language_model.layers.{l}.self_attn.o_proj.weight")
                }
            };
            let shared_prefix =
                format!("model.language_model.layers.{l}.mlp.shared_expert.down_proj.weight");
            let experts_prefix = format!("model.language_model.layers.{l}.mlp.experts.down_proj");

            let attn = load_pair(&attn_prefix)?
                .map(|(b, r, s)| upload(&b, r, s))
                .transpose()?;
            let shared = load_pair(&shared_prefix)?;
            let experts = load_pair(&experts_prefix)?;

            let (mlp_combined, mlp_shared_only) = match (shared, experts) {
                (Some((sb, sr, ss)), Some((eb, er, es))) => {
                    let same = sr == er
                        && (ss - es).abs() <= 1e-6
                        && sb.iter().zip(&eb).all(|(a, b)| (a - b).abs() <= 1e-6);
                    ensure!(
                        same,
                        "layer {l} has differing shared_expert and experts abliteration bases; \
                         only unified MLP or shared-only bases are supported"
                    );
                    (Some(upload(&eb, er, es)?), None)
                }
                (Some((sb, sr, ss)), None) => (None, Some(upload(&sb, sr, ss)?)),
                (None, Some(_)) => {
                    bail!(
                        "layer {l} edits routed experts without editing shared_expert; \
                         unsupported in runtime output projection"
                    );
                }
                (None, None) => (None, None),
            };

            if attn.is_some() || mlp_combined.is_some() || mlp_shared_only.is_some() {
                active_layers += 1;
            }
            layers.push(Qwen4LayerEdit {
                attn,
                mlp_combined,
                mlp_shared_only,
            });
        }
        ensure!(
            active_layers > 0,
            "no matching Qwen 4 layer edits found in {}",
            path.display()
        );
        stream.synchronize()?;
        Ok(Self {
            layers,
            hidden_size: hidden,
            active_layers,
            scale,
        })
    }

    /// Total GPU memory occupied by all uploaded F32 basis tensors (in bytes).
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|le| {
                let sz = |opt: &Option<Qwen4BasisEdit>| {
                    opt.as_ref().map_or(0, |e| e.rank * self.hidden_size * 4)
                };
                sz(&le.attn) + sz(&le.mlp_combined) + sz(&le.mlp_shared_only)
            })
            .sum()
    }
}

/// Decodes an IEEE-like FP8 E4M3FN byte (`1` sign, `4` exp bias 7, `3` mantissa; `0x7F`/`0xFF` = NaN -> `0.0`).
#[inline]
fn e4m3_to_f32(byte: u8) -> f32 {
    if (byte & 0x7F) == 0x7F {
        return 0.0;
    }
    let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (byte >> 3) & 0x0F;
    let mant = f32::from(byte & 0x07);
    if exp == 0 {
        sign * (mant / 8.0) * f32::from_bits(0x3C80_0000) // 2^-6
    } else {
        let bits = (u32::from(exp) + 120) << 23; // 2^(exp - 7)
        sign * (1.0 + mant / 8.0) * f32::from_bits(bits)
    }
}

/// Decodes an OCP UE8M0 power-of-two exponent scale byte (`2^(byte - 127)`; `0xFF` = NaN -> `0.0`).
#[inline]
fn ue8m0_to_f32(byte: u8) -> f32 {
    match byte {
        0 => f32::from_bits(0x0040_0000), // 2^-127
        255 => 0.0,
        e => f32::from_bits(u32::from(e) << 23),
    }
}

/// Dequantizes an OCP MXFP8 (`F8_E4M3` weights + `UE8M0` group-32 scales) 2D matrix into BF16.
fn dequant_mxfp8_to_bf16(weights: &[u8], scales: &[u8], rows: usize, k: usize) -> Vec<bf16> {
    let groups_per_row = k / 32;
    let mut out = vec![bf16::ZERO; rows * k];
    for r in 0..rows {
        let w_row = &weights[r * k..(r + 1) * k];
        let s_row = &scales[r * groups_per_row..(r + 1) * groups_per_row];
        let o_row = &mut out[r * k..(r + 1) * k];
        for (g, &sb) in s_row.iter().enumerate() {
            let sc = ue8m0_to_f32(sb);
            let base = g * 32;
            for i in 0..32 {
                o_row[base + i] = bf16::from_f32(e4m3_to_f32(w_row[base + i]) * sc);
            }
        }
    }
    out
}

/// Dequantizes a block-128×128 FP8-E4M3 2D matrix (`weight` + F32 `weight_scale_inv`) into BF16.
fn dequant_fp8_b128_to_bf16(weights: &[u8], scales: &[f32], rows: usize, k: usize) -> Vec<bf16> {
    let sb_k = k.div_ceil(128);
    let mut out = vec![bf16::ZERO; rows * k];
    for r in 0..rows {
        let sr = r / 128;
        let w_row = &weights[r * k..(r + 1) * k];
        let o_row = &mut out[r * k..(r + 1) * k];
        for (c, (&wb, dst)) in w_row.iter().zip(o_row.iter_mut()).enumerate() {
            let sc = scales[sr * sb_k + c / 128];
            *dst = bf16::from_f32(e4m3_to_f32(wb) * sc);
        }
    }
    out
}

/// Decodes one NVFP4 PLE row (`head_dim / 2` packed E2M1 bytes + `head_dim / 16` E4M3 group-16
/// scales + scalar `weight_scale_2`) into `head_dim * 2` little-endian BF16 bytes.
fn decode_ple_nvfp4_row_to_bf16_bytes(
    packed: &[u8],
    scales: &[u8],
    weight_scale_2: f32,
    dst: &mut [u8],
) {
    const E2M1: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    for (g, &sb) in scales.iter().enumerate() {
        let sc = e4m3_to_f32(sb) * weight_scale_2;
        let p_base = g * 8;
        let d_base = g * 32;
        for j in 0..8 {
            let byte = packed[p_base + j];
            let lo = bf16::from_f32(E2M1[usize::from(byte & 0x0F)] * sc).to_le_bytes();
            let hi = bf16::from_f32(E2M1[usize::from(byte >> 4)] * sc).to_le_bytes();
            dst[d_base + j * 4..d_base + j * 4 + 2].copy_from_slice(&lo);
            dst[d_base + j * 4 + 2..d_base + j * 4 + 4].copy_from_slice(&hi);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Qwen4OffloadMode, decode_ple_nvfp4_row_to_bf16_bytes, dequant_fp8_b128_to_bf16,
        dequant_mxfp8_to_bf16, e4m3_to_f32, ue8m0_to_f32,
    };
    use half::bf16;

    #[test]
    fn mxfp8_and_nvfp4_ple_dequant_helpers_match_ocp_spec() {
        assert!((e4m3_to_f32(0x38) - 1.0).abs() < 1e-6); // exp=7, mant=0 -> 1.0
        assert!((e4m3_to_f32(0xBC) + 1.5).abs() < 1e-6); // sign=1, exp=7, mant=4 -> -1.5
        assert!((ue8m0_to_f32(127) - 1.0).abs() < 1e-6);
        assert!((ue8m0_to_f32(129) - 4.0).abs() < 1e-6);

        let mut w = [0x38u8; 64]; // 1.0 in E4M3
        w[32] = 0xBC; // -1.5 in group 1
        let s = [128u8, 129u8]; // 2.0, 4.0
        let out = dequant_mxfp8_to_bf16(&w, &s, 1, 64);
        assert!((out[0].to_f32() - 2.0).abs() < 1e-3);
        assert!((out[32].to_f32() + 6.0).abs() < 1e-3);

        let b128 = dequant_fp8_b128_to_bf16(&[0x38u8; 4], &[0.5f32], 2, 2);
        assert!((b128[3].to_f32() - 0.5).abs() < 1e-3);

        // NVFP4 PLE row: 16 elems = 8 packed bytes, 1 E4M3 scale = 1.0, outer = 0.25.
        let mut packed = [0u8; 8];
        packed[0] = 0x24; // lo=4 (2.0), hi=2 (1.0)
        let mut dst = [0u8; 32];
        decode_ple_nvfp4_row_to_bf16_bytes(&packed, &[0x38u8], 0.25, &mut dst);
        let v0 = bf16::from_le_bytes([dst[0], dst[1]]).to_f32();
        let v1 = bf16::from_le_bytes([dst[2], dst[3]]).to_f32();
        assert!((v0 - 0.5).abs() < 1e-3);
        assert!((v1 - 0.25).abs() < 1e-3);
    }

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
