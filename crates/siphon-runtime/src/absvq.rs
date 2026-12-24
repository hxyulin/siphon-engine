//! Universal Gaussian `AbsVQ-8D` vector quantization codebooks, `INT8` per-row dense quantizer,
//! and shared Mistral 5 KV / MoE precision descriptors for both Metal and CUDA backends.

use std::collections::BTreeMap;
use std::path::Path;

use half::{bf16, f16};
use serde::{Deserialize, Serialize};

/// Universal 256-entry 4D unsigned Gaussian codebook (`u8` fixed-point, scale `1/64`, 1 KiB).
///
/// Trained strictly on synthetic `|N(0, 1)|^4` Gaussian noise (zero model data / zero domain bias).
pub const ABSVQ_4D256_CB: &[u8; 256 * 4] = include_bytes!("../assets/absvq4d_u8_k256.bin");

/// Universal 16-entry 8D unsigned Gaussian codebook (`u8` fixed-point, scale `1/64`, 128 B).
///
/// Trained strictly on synthetic `|N(0, 1)|^8` Gaussian noise (zero model data / zero domain bias).
pub const ABSVQ_8D16_CB: &[u8; 16 * 8] = include_bytes!("../assets/absvq8d_u8_k16.bin");

/// Universal 256-entry 8D unsigned Gaussian codebook (`u8` fixed-point, scale `1/64`, 2 KiB).
///
/// Trained strictly on synthetic `|N(0, 1)|^8` Gaussian noise (zero model data / zero domain bias).
pub const ABSVQ_256_CB: &[u8; 256 * 8] = include_bytes!("../assets/absvq8d_u8_k256.bin");

/// Canonical alias for [`ABSVQ_256_CB`] (`AbsVQ-8D-256`, 256×8 `u8` prototypes, 2 KiB).
pub const ABSVQ_8D256_CB: &[u8; 256 * 8] = ABSVQ_256_CB;

/// Universal 4096-entry 8D unsigned Gaussian codebook (`u8` fixed-point, scale `1/64`, 32 KiB).
///
/// Trained strictly on synthetic `|N(0, 1)|^8` Gaussian noise (zero model data / zero domain bias).
pub const ABSVQ_4096_CB: &[u8; 4096 * 8] = include_bytes!("../assets/absvq8d_u8_k4096.bin");

/// 9-point multi-start scale grid for AbsVQ coordinate-descent encoding (`GRID=9, CD=2`).
pub const ABSVQ_SCALE_GRID9: [f32; 9] = [0.82, 0.88, 0.93, 0.97, 1.00, 1.03, 1.07, 1.13, 1.20];

/// Generic DSA/sparse KV cache storage precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GenericKvPrecision {
    /// Exact BF16 K/V cache (`1,024 B/tok/layer`).
    #[default]
    Bf16,
    /// Block-16 NVFP4 (`E2M1` nibbles + `F16` scales, `320 B/tok/layer` + `132 B` FP8 indexer; `KL ~ 0.0058`).
    Nvfp4,
    /// Zero-copy PCIe UVA host-pinned block-16 NVFP4 K/V (`0 B` VRAM for K/V, `132 B/tok/layer` FP8 indexer
    /// in VRAM -> unlocks 256K–1M context inside 32 GB RTX 5090 with `< 0.2 ms` sparse top-2048 fetch).
    Nvfp4Host,
}

/// Backwards-compatible alias for [`GenericKvPrecision`].
pub type Mistral5KvPrecision = GenericKvPrecision;

/// Per-matrix (`W1` or `W2`) storage format for Mistral 5 routed MoE experts.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum MoeMatrixFormat {
    /// Native checkpoint OCP MXFP4 (`4.25 bpw`, `E2M1` + block-32 `UE8M0`).
    #[default]
    Mxfp4,
    /// Lossless repacked NVFP4 (`4.50 bpw`, `E2M1` + block-16 `UE4M3` + `f32` global scale; 132.8 dB SQNR).
    Nvfp4,
    /// Universal `H_256` + `AbsVQ-4D-256` (`3.0625 bpw` g256 / `3.125 bpw` g128, 96B/256w, 1 KiB LUT).
    AbsVq4d256,
    /// Universal `H_256` + `AbsVQ-8D-256` (`2.0625 bpw` g256 / `2.125 bpw` g128, 64B/256w, 2 KiB LUT).
    AbsVq8d256,
    /// Universal `H_256` + `AbsVQ-8D-16` (`1.5625 bpw` g256 / `1.625 bpw` g128, 48B/256w, 128 B LUT).
    AbsVq8d16,
    /// Universal `H_256` + `AbsVQ-8D-4096` (`2.5625 bpw` g256 / `2.625 bpw` g128, 80B/256w, 32 KiB LUT).
    AbsVq4096,
    /// `H_256` + `QTIP V=2` (`PAIR1`, `S=6`, `K=3`, `1.5625 bpw` g256, 48B/256w, 512 B Gaussian LUT).
    QtipV2K3,
    /// `H_256` + `QTIP V=2` (`PAIR1`, `S=6`, `K=4`, `2.0625 bpw` g256, 64B/256w, 512 B Gaussian LUT).
    QtipV2K4,
    /// `H_256` + `QTIP V=2` (`PAIR1`, `S=6`, `K=5`, `2.5625 bpw` g256, 80B/256w, 512 B Gaussian LUT).
    QtipV2K5,
    /// `H_256` + `QTIP V=2` (`PAIR1`, `S=6`, `K=6`, `3.0625 bpw` g256, 96B/256w, 512 B Gaussian LUT).
    QtipV2K6,
    /// `H_256` + `QTIP V=2` (`PAIR1`, `S=6`, `K=7`, `3.5625 bpw` g256, 112B/256w, 512 B Gaussian LUT).
    QtipV2K7,
    /// `H_256` + `T16` Lookup-Free INT8 Trellis (`S=10`, `MUL=0x9597`, `K=2`, `1.0625 bpw` g256, 32B/256w, 0 B LUT).
    T16K2,
    /// `H_256` + `T16` Lookup-Free INT8 Trellis (`S=10`, `MUL=0x9597`, `K=3`, `1.5625 bpw` g256, 48B/256w, 0 B LUT).
    T16K3,
    /// `H_256` + `T16` Lookup-Free INT8 Trellis (`S=10`, `MUL=0x9597`, `K=4`, `2.0625 bpw` g256, 64B/256w, 0 B LUT).
    T16K4,
    /// `H_256` + `T16` Lookup-Free INT8 Trellis (`S=10`, `MUL=0x9597`, `K=5`, `2.5625 bpw` g256, 80B/256w, 0 B LUT).
    T16K5,
    /// `H_256` + `T16` Lookup-Free INT8 Trellis (`S=10`, `MUL=0x9597`, `K=6`, `3.0625 bpw` g256, 96B/256w, 0 B LUT).
    T16K6,
    /// `H_256` + `T16` Lookup-Free INT8 Trellis (`S=10`, `MUL=0x9597`, `K=7`, `3.5625 bpw` g256, 112B/256w, 0 B LUT).
    T16K7,
    /// `H_256` + `T16` Lookup-Free INT8 Trellis (`S=10`, `MUL=0x9597`, `K=8`, `4.0625 bpw` g256, 128B/256w, 0 B LUT).
    T16K8,
}

impl MoeMatrixFormat {
    /// Returns `Some(k_bits)` (`3`, `4`, `5`, `6`, or `7`) for QTIP V=2 formats, or `None` otherwise.
    #[must_use]
    pub const fn qtip_v2_k_bits(self) -> Option<u32> {
        match self {
            Self::QtipV2K3 => Some(3),
            Self::QtipV2K4 => Some(4),
            Self::QtipV2K5 => Some(5),
            Self::QtipV2K6 => Some(6),
            Self::QtipV2K7 => Some(7),
            _ => None,
        }
    }

    /// Returns `true` for Hadamard-rotated QTIP V=2 formats (`QtipV2K3 / K4 / K5 / K6 / K7`).
    #[must_use]
    pub const fn is_qtip_v2(self) -> bool {
        self.qtip_v2_k_bits().is_some()
    }

    /// Returns `Some(k_bits)` (`2`, `3`, `4`, `5`, `6`, `7`, or `8`) for `T16` lookup-free INT8 trellis
    /// formats (`T16K2..=K8`), or `None` otherwise.
    #[must_use]
    pub const fn t16_k_bits(self) -> Option<u32> {
        match self {
            Self::T16K2 => Some(2),
            Self::T16K3 => Some(3),
            Self::T16K4 => Some(4),
            Self::T16K5 => Some(5),
            Self::T16K6 => Some(6),
            Self::T16K7 => Some(7),
            Self::T16K8 => Some(8),
            _ => None,
        }
    }

    /// Returns `true` for Hadamard-rotated `T16` lookup-free INT8 trellis formats (`T16K2..=K8`).
    #[must_use]
    pub const fn is_t16(self) -> bool {
        self.t16_k_bits().is_some()
    }

    /// Returns packed payload bytes per 256-weight chunk for Hadamard-rotated VQ/trellis formats.
    #[must_use]
    pub const fn rotated_chunk_bytes(self) -> Option<usize> {
        match self {
            Self::T16K8 => Some(128),
            Self::QtipV2K7 | Self::T16K7 => Some(112),
            Self::AbsVq4d256 | Self::QtipV2K6 | Self::T16K6 => Some(96),
            Self::AbsVq4096 | Self::QtipV2K5 | Self::T16K5 => Some(80),
            Self::AbsVq8d256 | Self::QtipV2K4 | Self::T16K4 => Some(64),
            Self::AbsVq8d16 | Self::QtipV2K3 | Self::T16K3 => Some(48),
            Self::T16K2 => Some(32),
            Self::Mxfp4 | Self::Nvfp4 => None,
        }
    }
}

/// High-level routed MoE precision preset (generic across MoE architectures).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GenericMoePrecision {
    /// Native checkpoint OCP MXFP4 (`4.25 bpw`, `E2M1` + block-32 `UE8M0`).
    #[default]
    Mxfp4,
    /// Lossless repacked NVFP4 (`4.50 bpw`, 99.365% bit-exact, 132.8 dB SQNR).
    Nvfp4,
    /// Uniform `H_256` + `AbsVQ-4D-256` (`3.125 bpw`, 1 KiB LUT, `KL ~ 0.033`).
    AbsVq4d256,
    /// Uniform `H_256` + `AbsVQ-8D-256` (`2.125 bpw`, `u16` codes + `f16` g128 scales).
    AbsVq256,
    /// Uniform `H_256` + `AbsVQ-8D-16` (`1.625 bpw`, 48B/256w, 128 B LUT).
    AbsVq8d16,
    /// Uniform `H_256` + `AbsVQ-8D-4096` (`2.625 bpw`, 80B/256w + `f16` scales).
    AbsVq4096,
    /// Breakthrough `W1/W2`-asymmetric RTX 5090 MaxQ v2 recipe (`~29.66 GiB` VRAM w/ host embed + MTP, fits 32 GB RTX 5090 + 512K `Nvfp4Host` KV):
    /// All 28 `W1 = AbsVQ-4D-256 (g256)`, top-8 most-sensitive `W2` blocks (`[13, 14, 15, 17, 28, 29, 30, 32]`) `= AbsVQ-8D-256 (g256)`,
    /// remaining 20 `W2 = AbsVQ-8D-16 (g256)` with calibration-free `||W1_row||^4` Hadamard Block-8 LDLQ on early blocks `[3, 4, 5, 7, 8, 9, 10, 12]`,
    /// MTP `W1/W2 = AbsVQ-8D-16` (`GRID=9, CD=2`; `MeanKL = 0.0993`, `PPL = 3.128 (+5.59%)`, `-54.5%` ΔPPL vs v1).
    Asym5090MaxQ,
    /// `W1`-asymmetric RTX 5090 1M-context recipe (`~26.4 GiB` VRAM w/ host embed + 1M NVFP4 KV + MTP):
    /// Top-2 `W1 = MXFP4`, next 10 `W1 = AbsVQ-4D-256 (g256)`, 16 `W1 = AbsVQ-8D-256 (g256)`, all 28 `W2 = AbsVQ-8D-16 (g256)`.
    Asym5090_1M,
    /// `W1`-asymmetric 24 GB GPU recipe (`~23.0 GiB` VRAM w/ host embed):
    /// Top-2 `W1 = AbsVQ-4D-256`, 20 `W1 = AbsVQ-8D-256`, 6 `W1 = AbsVQ-8D-16`, all 28 `W2 = AbsVQ-8D-16`.
    Asym24G,
}

/// Top-12 most sensitive NemoChonk `W1` MoE blocks (block indices in 0..40) from 28-layer OOD Phase A profiling.
pub const NEMO_TOP2_W1_BLOCKS: [usize; 2] = [14, 13];
/// Top-8 most sensitive NemoChonk `W2` MoE blocks (the two hottest 4-block inter-DSA bands; beats greedy single-layer selection end-to-end: `PPL 3.128` vs `3.165`, `Top1 88.48%` vs `87.25%`).
pub const NEMO_TOP8_W2_BLOCKS: [usize; 8] = [13, 14, 15, 17, 28, 29, 30, 32];
/// Early 8 `W2 = AbsVQ-8D-16` MoE blocks where 100% calibration-free `||W1_row||^4` Hadamard Block-8 LDLQ
/// yields `+0.42` to `+1.62 dB` true OOD activation SQNR gain (`MeanKL < 0.10`, `-54%+` ΔPPL vs v1).
pub const NEMO_EARLY_LDLQ_W2_BLOCKS: [usize; 8] = [3, 4, 5, 7, 8, 9, 10, 12];
/// Next 10 most sensitive NemoChonk `W1` MoE blocks (ranks #3..#12).
pub const NEMO_NEXT10_W1_BLOCKS: [usize; 10] = [30, 29, 8, 12, 22, 33, 15, 37, 34, 10];
/// Bottom 6 least sensitive NemoChonk `W1` MoE blocks (ranks #23..#28).
pub const NEMO_LOW6_W1_BLOCKS: [usize; 6] = [4, 7, 5, 23, 18, 28];

/// Backwards-compatible alias for [`GenericMoePrecision`].
pub type Mistral5MoePrecision = GenericMoePrecision;

impl GenericMoePrecision {
    /// Parses a CLI `--experts` string into a [`GenericMoePrecision`].
    #[must_use]
    pub fn from_cli_str(s: &str) -> Self {
        match s {
            "nvfp4" => Self::Nvfp4,
            "absvq4d256" => Self::AbsVq4d256,
            "absvq256" => Self::AbsVq256,
            "absvq8d16" => Self::AbsVq8d16,
            "absvq4096" => Self::AbsVq4096,
            "5090-maxq" | "siphon-5090" => Self::Asym5090MaxQ,
            "5090-1m" => Self::Asym5090_1M,
            "24g" | "24gb" => Self::Asym24G,
            _ => Self::Mxfp4,
        }
    }

    /// Log2 scale group size (`7` = 128 elements, `8` = 256 elements).
    #[must_use]
    pub const fn group_shift(self) -> u32 {
        match self {
            Self::Mxfp4 => 5,
            Self::Nvfp4 => 4,
            Self::AbsVq4d256 | Self::AbsVq256 | Self::AbsVq8d16 | Self::AbsVq4096 => 7,
            Self::Asym5090MaxQ | Self::Asym5090_1M | Self::Asym24G => 8,
        }
    }

    /// Resolves `(w1_format, w2_format, group_shift)` for a given decoder block index `block_idx`
    /// (`None` for the bundled MTP MoE layer).
    #[must_use]
    pub fn block_formats(
        self,
        block_idx: Option<usize>,
    ) -> (MoeMatrixFormat, MoeMatrixFormat, u32) {
        let gs = self.group_shift();
        match self {
            Self::Mxfp4 => (MoeMatrixFormat::Mxfp4, MoeMatrixFormat::Mxfp4, 5),
            Self::Nvfp4 => (MoeMatrixFormat::Nvfp4, MoeMatrixFormat::Nvfp4, 4),
            Self::AbsVq4d256 => (MoeMatrixFormat::AbsVq4d256, MoeMatrixFormat::AbsVq4d256, gs),
            Self::AbsVq256 => (MoeMatrixFormat::AbsVq8d256, MoeMatrixFormat::AbsVq8d256, gs),
            Self::AbsVq8d16 => (MoeMatrixFormat::AbsVq8d16, MoeMatrixFormat::AbsVq8d16, gs),
            Self::AbsVq4096 => (MoeMatrixFormat::AbsVq4096, MoeMatrixFormat::AbsVq4096, gs),
            Self::Asym5090MaxQ => match block_idx {
                None => (MoeMatrixFormat::AbsVq8d16, MoeMatrixFormat::AbsVq8d16, gs),
                Some(b) if NEMO_TOP8_W2_BLOCKS.contains(&b) => {
                    (MoeMatrixFormat::AbsVq4d256, MoeMatrixFormat::AbsVq8d256, gs)
                }
                Some(_) => (MoeMatrixFormat::AbsVq4d256, MoeMatrixFormat::AbsVq8d16, gs),
            },
            Self::Asym5090_1M => match block_idx {
                None => (MoeMatrixFormat::AbsVq8d16, MoeMatrixFormat::AbsVq8d16, gs),
                Some(b) if NEMO_TOP2_W1_BLOCKS.contains(&b) => {
                    (MoeMatrixFormat::Mxfp4, MoeMatrixFormat::AbsVq8d16, gs)
                }
                Some(b) if NEMO_NEXT10_W1_BLOCKS.contains(&b) => {
                    (MoeMatrixFormat::AbsVq4d256, MoeMatrixFormat::AbsVq8d16, gs)
                }
                Some(_) => (MoeMatrixFormat::AbsVq8d256, MoeMatrixFormat::AbsVq8d16, gs),
            },
            Self::Asym24G => match block_idx {
                None => (MoeMatrixFormat::AbsVq8d16, MoeMatrixFormat::AbsVq8d16, gs),
                Some(b) if NEMO_TOP2_W1_BLOCKS.contains(&b) => {
                    (MoeMatrixFormat::AbsVq4d256, MoeMatrixFormat::AbsVq8d16, gs)
                }
                Some(b) if NEMO_LOW6_W1_BLOCKS.contains(&b) => {
                    (MoeMatrixFormat::AbsVq8d16, MoeMatrixFormat::AbsVq8d16, gs)
                }
                Some(_) => (MoeMatrixFormat::AbsVq8d256, MoeMatrixFormat::AbsVq8d16, gs),
            },
        }
    }
}

/// Per-block MoE format metadata stored in `siphon_quant.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockMoeQuantSpec {
    /// Format of `W1` (`[E, hidden, latent]`).
    pub w1: MoeMatrixFormat,
    /// Format of `W2` (`[E, latent, hidden]`).
    pub w2: MoeMatrixFormat,
    /// Optional per-block `group_shift` override (`7` = g128, `8` = g256).
    #[serde(default)]
    pub group_shift: Option<u32>,
    /// Global FP32 scale for `W1` when `w1 == nvfp4`.
    #[serde(default = "default_one_f32")]
    pub w1_global_scale: f32,
    /// Global FP32 scale for `W2` when `w2 == nvfp4`.
    #[serde(default = "default_one_f32")]
    pub w2_global_scale: f32,
}

const fn default_one_f32() -> f32 {
    1.0
}

/// Manifest (`siphon_quant.json`) describing a pre-packed Siphon Mistral 5 checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SiphonQuantManifest {
    /// Format version tag (`"siphon-mistral5-v1"`).
    pub format: String,
    /// Human-readable recipe identifier (e.g. `"5090-maxq-p4-g256"` or `"nvfp4-repack"`).
    pub recipe: String,
    /// Pre-packed dense precision (`"bf16"`, `"int8"`, or `"mxfp8"`).
    pub dense_precision: String,
    /// Recommended KV cache precision (`"bf16"` or `"nvfp4"`).
    pub default_kv_precision: Mistral5KvPrecision,
    /// Default log2 scale group size for AbsVQ slabs (`7` = g128, `8` = g256).
    pub moe_group_shift: u32,
    /// Whether routed MoE weights are stored as contiguous per-layer slabs (`layers.<L>.experts.w{1,2}.{weight,scale}`).
    pub contiguous_moe_slabs: bool,
    /// Per-layer MoE precision specs keyed by raw checkpoint layer index (`"5"`, `"7"`, ..., `"66"`).
    pub moe_layers: BTreeMap<String, BlockMoeQuantSpec>,
    /// Optional MTP MoE precision spec (`mtp_layers.0`).
    #[serde(default)]
    pub mtp_moe: Option<BlockMoeQuantSpec>,
}

impl SiphonQuantManifest {
    /// Loads `siphon_quant.json` from `model_dir` if present.
    ///
    /// # Errors
    ///
    /// Returns an error if `siphon_quant.json` exists but cannot be read or parsed.
    pub fn load_optional(model_dir: &Path) -> anyhow::Result<Option<Self>> {
        let path = model_dir.join("siphon_quant.json");
        if !path.is_file() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&path)?;
        let parsed: Self = serde_json::from_str(&text)?;
        Ok(Some(parsed))
    }

    /// Looks up the per-block MoE quant spec for decoder block `block_idx` (`None` = MTP MoE).
    #[must_use]
    pub fn block_spec(&self, block_idx: Option<usize>) -> Option<&BlockMoeQuantSpec> {
        match block_idx {
            None => self.mtp_moe.as_ref(),
            Some(b) => self.moe_layers.get(&b.to_string()),
        }
    }
}

pub use crate::nvfp4_host::{E2M1_LUT, fp8_e4m3_to_f32};

/// Dequantizes a single NVFP4 row (`E2M1` nibbles + block-16 `UE4M3` scales + `global_scale`) into `out`.
pub fn dequant_nvfp4_row(q_row: &[u8], s_row: &[u8], global_scale: f32, out: &mut [f32]) {
    let n_blocks = out.len() / 16;
    for b in 0..n_blocks {
        let sc = fp8_e4m3_to_f32(s_row[b]) * global_scale;
        let qb = &q_row[b * 8..(b + 1) * 8];
        let ob = &mut out[b * 16..(b + 1) * 16];
        for j in 0..8 {
            let byte = qb[j];
            ob[2 * j] = E2M1_LUT[usize::from(byte & 0xF)] * sc;
            ob[2 * j + 1] = E2M1_LUT[usize::from(byte >> 4)] * sc;
        }
    }
}

/// In-place normalized 256-point Fast Walsh-Hadamard Transform (`H_256 = H_256^T = H_256^-1`).
pub fn fwht_256_inplace(vec: &mut [f32; 256]) {
    let mut stride = 1usize;
    while stride < 256 {
        let mut base = 0usize;
        while base < 256 {
            for idx in base..base + stride {
                let lo = vec[idx];
                let hi = vec[idx + stride];
                vec[idx] = lo + hi;
                vec[idx + stride] = lo - hi;
            }
            base += 2 * stride;
        }
        stride <<= 1;
    }
    for elem in vec.iter_mut() {
        *elem *= 0.0625;
    }
}

/// Quantizes concatenated BF16 `[rows, k]` slices into per-row symmetric `INT8` (`i8` stored as `u8`)
/// plus per-row `f32` scales (`8.0 bpw`).
///
/// Each input slice `(bytes, rows)` must contain `rows * k * 2` BF16 bytes.
#[must_use]
pub fn quantize_bf16_slices_to_int8_host(
    slices: &[(&[u8], usize)],
    k: usize,
) -> (Vec<u8>, Vec<f32>) {
    let total_rows: usize = slices.iter().map(|&(_, r)| r).sum();
    let mut q_out = vec![0u8; total_rows * k];
    let mut s_out = vec![0.0f32; total_rows];

    // Flatten slice offsets for parallel row quantization.
    let mut row_sources: Vec<(&[u8], usize)> = Vec::with_capacity(total_rows);
    for &(bytes, rows) in slices {
        let row_bytes = k * 2;
        for r in 0..rows {
            row_sources.push((bytes, r * row_bytes));
        }
    }

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(total_rows.max(1));
    let chunk_rows = total_rows.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut q_rem = q_out.as_mut_slice();
        let mut s_rem = s_out.as_mut_slice();
        let mut src_idx = 0usize;
        while src_idx < total_rows {
            let take = chunk_rows.min(total_rows - src_idx);
            let (q_chunk, q_next) = q_rem.split_at_mut(take * k);
            let (s_chunk, s_next) = s_rem.split_at_mut(take);
            q_rem = q_next;
            s_rem = s_next;
            let srcs = &row_sources[src_idx..src_idx + take];
            src_idx += take;

            scope.spawn(move || {
                for (local_r, &(bytes, byte_off)) in srcs.iter().enumerate() {
                    let row_b = &bytes[byte_off..byte_off + k * 2];
                    let mut amax = 0.0f32;
                    for c in 0..k {
                        let bits = u16::from_le_bytes([row_b[2 * c], row_b[2 * c + 1]]);
                        amax = amax.max(bf16::from_bits(bits).to_f32().abs());
                    }
                    let sc = (amax / 127.0).max(1e-12);
                    let inv_sc = sc.recip();
                    s_chunk[local_r] = sc;
                    let q_row = &mut q_chunk[local_r * k..(local_r + 1) * k];
                    for c in 0..k {
                        let bits = u16::from_le_bytes([row_b[2 * c], row_b[2 * c + 1]]);
                        let val = bf16::from_bits(bits).to_f32();
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "clamped strictly to [-127, 127]"
                        )]
                        let qi = (val * inv_sc).round().clamp(-127.0, 127.0) as i8;
                        q_row[c] = qi.to_ne_bytes()[0];
                    }
                }
            });
        }
    });

    (q_out, s_out)
}

/// Precomputed float codebook + `0.5 * ||c||^2` for fast nearest-prototype encoding.
pub struct AbsVqCodebook {
    pub k: usize,
    pub vecs: Vec<[f32; 8]>,
    pub half_n2: Vec<f32>,
}

impl AbsVqCodebook {
    /// Builds an encoder codebook from raw `u8` (`scale = 1/64`) prototype bytes.
    #[must_use]
    pub fn from_u8_bytes(bytes: &[u8]) -> Self {
        assert_eq!(bytes.len() % 8, 0);
        let k = bytes.len() / 8;
        let mut vecs = Vec::with_capacity(k);
        let mut half_n2 = Vec::with_capacity(k);
        for i in 0..k {
            let mut v = [0.0f32; 8];
            let mut s = 0.0f32;
            for j in 0..8 {
                let f = f32::from(bytes[i * 8 + j]) * (1.0 / 64.0);
                v[j] = f;
                s += f * f;
            }
            vecs.push(v);
            half_n2.push(0.5 * s);
        }
        Self { k, vecs, half_n2 }
    }

    /// Finds `proto_idx` minimizing `||a - cb[idx]||^2` for a non-negative 8D vector `a`.
    #[inline]
    #[must_use]
    pub fn encode_abs_vec8(&self, a: &[f32; 8]) -> u16 {
        let mut best_score = f32::NEG_INFINITY;
        let mut best_idx = 0usize;
        for (idx, (c, &hn2)) in self.vecs.iter().zip(self.half_n2.iter()).enumerate() {
            let dot = a[0] * c[0]
                + a[1] * c[1]
                + a[2] * c[2]
                + a[3] * c[3]
                + a[4] * c[4]
                + a[5] * c[5]
                + a[6] * c[6]
                + a[7] * c[7];
            let score = dot - hn2;
            if score > best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        #[expect(clippy::cast_possible_truncation, reason = "codebook size <= 4096")]
        (best_idx as u16)
    }

    /// Finds `(proto_idx, sign_mask_u8)` minimizing `||u - sgn * cb[idx]||^2`.
    #[must_use]
    pub fn encode_vec8(&self, u: &[f32; 8]) -> (u16, u8) {
        let mut a = [0.0f32; 8];
        let mut sgn = 0u8;
        for j in 0..8 {
            if u[j] < 0.0 {
                sgn |= 1u8 << j;
                a[j] = -u[j];
            } else {
                a[j] = u[j];
            }
        }
        (self.encode_abs_vec8(&a), sgn)
    }
}

/// Dequantizes a single OCP MXFP4 row (`k` elements, `k % 32 == 0`) into `out`.
pub fn dequant_mxfp4_row(q_row: &[u8], s_row: &[u8], out: &mut [f32]) {
    let n_blocks = out.len() / 32;
    for b in 0..n_blocks {
        let sc = if s_row[b] == 0 {
            0.0
        } else {
            f32::from_bits(u32::from(s_row[b]) << 23)
        };
        let qb = &q_row[b * 16..(b + 1) * 16];
        let ob = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let byte = qb[j];
            ob[2 * j] = E2M1_LUT[usize::from(byte & 0xF)] * sc;
            ob[2 * j + 1] = E2M1_LUT[usize::from(byte >> 4)] * sc;
        }
    }
}

/// Splits a rotated group slice (`<= 256` elements) into packed 8-bit signs, absolute values, and RMS.
fn split_signs_abs_rms(sl: &[f32]) -> ([u8; 32], [f32; 256], f32) {
    let n_v8 = sl.len() / 8;
    let mut sgns = [0u8; 32];
    let mut abs_g = [0.0f32; 256];
    let mut sum_sq = 0.0f32;
    for (v8, sgn_slot) in sgns.iter_mut().enumerate().take(n_v8) {
        let mut sgn = 0u8;
        for j in 0..8 {
            let v = sl[v8 * 8 + j];
            if v < 0.0 {
                sgn |= 1u8 << j;
            }
            let av = v.abs();
            abs_g[v8 * 8 + j] = av;
            sum_sq += av * av;
        }
        *sgn_slot = sgn;
    }
    #[expect(clippy::cast_precision_loss, reason = "group_size <= 256")]
    let rms = (sum_sq / sl.len() as f32).sqrt().max(1e-8);
    (sgns, abs_g, rms)
}

/// Encodes an FP32 row (`k % 256 == 0`) into `AbsVQ-8D-256` (`u16` codes `[k/8]` + `f16` scales `[k >> group_shift]`)
/// using 9-point multi-start scale-grid coordinate descent (`GRID=9, CD=2`).
pub fn encode_row_absvq256(
    row: &[f32],
    cb: &AbsVqCodebook,
    group_shift: u32,
    codes_out: &mut [u16],
    scales_out: &mut [f16],
) {
    assert_eq!(cb.k, 256);
    let k = row.len();
    assert_eq!(k % 256, 0);
    let group_size = 1usize << group_shift;
    assert!(group_size == 64 || group_size == 128 || group_size == 256);
    let n_v8 = group_size / 8;

    for ch in 0..(k / 256) {
        let mut buf = [0.0f32; 256];
        buf.copy_from_slice(&row[ch * 256..(ch + 1) * 256]);
        fwht_256_inplace(&mut buf);

        for g in 0..(256 / group_size) {
            let g_start = g * group_size;
            let (sgns, abs_g, rms) = split_signs_abs_rms(&buf[g_start..g_start + group_size]);

            let mut best_idxs = [0u16; 32];
            let mut cur_idxs = [0u16; 32];
            let mut best_s = f16::from_f32(rms);
            let mut best_err = f64::INFINITY;

            for &mult in &ABSVQ_SCALE_GRID9 {
                let mut s = rms * mult;
                for _cd in 0..2 {
                    let inv_s = if s > 1e-12 { s.recip() } else { 0.0 };
                    let mut num = 0.0f64;
                    let mut den = 0.0f64;
                    for (v8, idx_slot) in cur_idxs.iter_mut().enumerate().take(n_v8) {
                        let off = v8 * 8;
                        let mut u = [0.0f32; 8];
                        for j in 0..8 {
                            u[j] = abs_g[off + j] * inv_s;
                        }
                        let (idx, _) = cb.encode_vec8(&u);
                        *idx_slot = idx;
                        let c = cb.vecs[usize::from(idx)];
                        for j in 0..8 {
                            num += f64::from(abs_g[off + j]) * f64::from(c[j]);
                            den += f64::from(c[j]) * f64::from(c[j]);
                        }
                    }
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "optimal group scale fits f32/f16"
                    )]
                    let opt_s = if den > 1e-12 { (num / den) as f32 } else { rms };
                    s = f16::from_f32(opt_s).to_f32();
                }
                let mut err = 0.0f64;
                for (v8, &idx) in cur_idxs.iter().enumerate().take(n_v8) {
                    let off = v8 * 8;
                    let c = cb.vecs[usize::from(idx)];
                    for j in 0..8 {
                        let d = f64::from(abs_g[off + j]) - f64::from(c[j] * s);
                        err += d * d;
                    }
                }
                if err < best_err {
                    best_err = err;
                    best_s = f16::from_f32(s);
                    best_idxs[..n_v8].copy_from_slice(&cur_idxs[..n_v8]);
                }
            }

            scales_out[(ch * 256 + g_start) >> group_shift] = best_s;
            for v8 in 0..n_v8 {
                let off = g_start + v8 * 8;
                codes_out[(ch * 256 + off) / 8] =
                    (best_idxs[v8] & 0xFF) | (u16::from(sgns[v8]) << 8);
            }
        }
    }
}

/// Encodes an FP32 row (`k % 256 == 0`) into `AbsVQ-8D-4096` (`80B / 256w` packed payload + `f16` scales).
pub fn encode_row_absvq4096(
    row: &[f32],
    cb: &AbsVqCodebook,
    group_shift: u32,
    payload_out: &mut [u8],
    scales_out: &mut [f16],
) {
    assert_eq!(cb.k, 4096);
    let k = row.len();
    assert_eq!(k % 256, 0);
    let group_size = 1usize << group_shift;
    assert!(group_size == 64 || group_size == 128 || group_size == 256);

    for ch in 0..(k / 256) {
        let mut buf = [0.0f32; 256];
        buf.copy_from_slice(&row[ch * 256..(ch + 1) * 256]);
        fwht_256_inplace(&mut buf);

        let mut idxs = [0u16; 32];
        let mut sgns = [0u8; 32];

        for g in 0..(256 / group_size) {
            let g_start = g * group_size;
            let mut ss = 0.0f32;
            for &x in &buf[g_start..g_start + group_size] {
                ss += x * x;
            }
            #[expect(clippy::cast_precision_loss, reason = "group_size <= 256")]
            let rms = (ss / group_size as f32).sqrt();
            let sc_h = f16::from_f32(rms);
            let sc = sc_h.to_f32();
            scales_out[(ch * 256 + g_start) >> group_shift] = sc_h;
            let inv_sc = if sc > 1e-12 { sc.recip() } else { 0.0 };

            for v8 in 0..(group_size / 8) {
                let off = g_start + v8 * 8;
                let lane = off / 8;
                let mut u = [0.0f32; 8];
                for j in 0..8 {
                    u[j] = buf[off + j] * inv_sc;
                }
                let (idx, sgn) = cb.encode_vec8(&u);
                idxs[lane] = idx;
                sgns[lane] = sgn;
            }
        }

        let dst = &mut payload_out[ch * 80..(ch + 1) * 80];
        for p in 0..16 {
            let a = idxs[2 * p];
            let b = idxs[2 * p + 1];
            dst[p * 3] = (a & 0xFF) as u8;
            dst[p * 3 + 1] = ((a >> 8) as u8 & 0x0F) | (((b & 0x0F) as u8) << 4);
            dst[p * 3 + 2] = (b >> 4) as u8;
        }
        dst[48..80].copy_from_slice(&sgns);
    }
}

/// Encodes an FP32 row (`k % 256 == 0`) into `AbsVQ-8D-4096` (`80B / 256w` packed payload + `f16` scales)
/// using 9-point multi-start scale-grid coordinate descent (`GRID=9, CD=2`).
pub fn encode_row_absvq4096_grid9_cd2(
    row: &[f32],
    cb: &AbsVqCodebook,
    group_shift: u32,
    payload_out: &mut [u8],
    scales_out: &mut [f16],
) {
    assert_eq!(cb.k, 4096);
    let k = row.len();
    assert_eq!(k % 256, 0);
    let group_size = 1usize << group_shift;
    assert!(group_size == 64 || group_size == 128 || group_size == 256);
    let n_v8 = group_size / 8;

    for ch in 0..(k / 256) {
        let mut buf = [0.0f32; 256];
        buf.copy_from_slice(&row[ch * 256..(ch + 1) * 256]);
        fwht_256_inplace(&mut buf);

        let mut idxs = [0u16; 32];
        let mut sgns = [0u8; 32];

        for g in 0..(256 / group_size) {
            let g_start = g * group_size;
            let (g_sgns, abs_g, rms) = split_signs_abs_rms(&buf[g_start..g_start + group_size]);

            let mut best_idxs = [0u16; 32];
            let mut cur_idxs = [0u16; 32];
            let mut best_s = f16::from_f32(rms);
            let mut best_err = f64::INFINITY;

            for &mult in &ABSVQ_SCALE_GRID9 {
                let mut s = rms * mult;
                for _cd in 0..2 {
                    let inv_s = if s > 1e-12 { s.recip() } else { 0.0 };
                    let mut num = 0.0f64;
                    let mut den = 0.0f64;
                    for (v8, idx_slot) in cur_idxs.iter_mut().enumerate().take(n_v8) {
                        let off = v8 * 8;
                        let mut u = [0.0f32; 8];
                        for j in 0..8 {
                            u[j] = abs_g[off + j] * inv_s;
                        }
                        let idx = cb.encode_abs_vec8(&u);
                        *idx_slot = idx;
                        let c = cb.vecs[usize::from(idx)];
                        for j in 0..8 {
                            num += f64::from(abs_g[off + j]) * f64::from(c[j]);
                            den += f64::from(c[j]) * f64::from(c[j]);
                        }
                    }
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "optimal group scale fits f32/f16"
                    )]
                    let opt_s = if den > 1e-12 { (num / den) as f32 } else { rms };
                    s = f16::from_f32(opt_s).to_f32();
                }
                let mut err = 0.0f64;
                for (v8, &idx) in cur_idxs.iter().enumerate().take(n_v8) {
                    let off = v8 * 8;
                    let c = cb.vecs[usize::from(idx)];
                    for j in 0..8 {
                        let d = f64::from(abs_g[off + j]) - f64::from(c[j] * s);
                        err += d * d;
                    }
                }
                if err < best_err {
                    best_err = err;
                    best_s = f16::from_f32(s);
                    best_idxs[..n_v8].copy_from_slice(&cur_idxs[..n_v8]);
                }
            }

            scales_out[(ch * 256 + g_start) >> group_shift] = best_s;
            let lane_base = g_start / 8;
            idxs[lane_base..lane_base + n_v8].copy_from_slice(&best_idxs[..n_v8]);
            sgns[lane_base..lane_base + n_v8].copy_from_slice(&g_sgns[..n_v8]);
        }

        let dst = &mut payload_out[ch * 80..(ch + 1) * 80];
        for p in 0..16 {
            let a = idxs[2 * p];
            let b = idxs[2 * p + 1];
            dst[p * 3] = (a & 0xFF) as u8;
            dst[p * 3 + 1] = ((a >> 8) as u8 & 0x0F) | (((b & 0x0F) as u8) << 4);
            dst[p * 3 + 2] = (b >> 4) as u8;
        }
        dst[48..80].copy_from_slice(&sgns);
    }
}

/// Exact CPU reference dequantization of an `AbsVQ-8D-256` row back to unrotated FP32 space.
#[must_use]
pub fn dequant_row_absvq256(
    codes: &[u16],
    scales: &[f16],
    cb_u8: &[u8],
    group_shift: u32,
) -> Vec<f32> {
    let k = codes.len() * 8;
    let mut out = vec![0.0f32; k];
    for ch in 0..(k / 256) {
        let mut buf = [0.0f32; 256];
        for lane in 0..32 {
            let code = codes[ch * 32 + lane];
            let idx = usize::from(code & 0xFF);
            let sgn = (code >> 8) as u8;
            let sc64 = scales[(ch * 256 + lane * 8) >> group_shift].to_f32() * (1.0 / 64.0);
            for j in 0..8 {
                let mag = f32::from(cb_u8[idx * 8 + j]) * sc64;
                buf[lane * 8 + j] = if (sgn & (1u8 << j)) != 0 { -mag } else { mag };
            }
        }
        fwht_256_inplace(&mut buf);
        out[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
    }
    out
}

/// Exact CPU reference dequantization of an `AbsVQ-8D-4096` row back to unrotated FP32 space.
#[must_use]
pub fn dequant_row_absvq4096(
    payload: &[u8],
    scales: &[f16],
    cb_u8: &[u8],
    group_shift: u32,
) -> Vec<f32> {
    let n_chunks = payload.len() / 80;
    let mut out = vec![0.0f32; n_chunks * 256];
    for ch in 0..n_chunks {
        let src = &payload[ch * 80..(ch + 1) * 80];
        let mut buf = [0.0f32; 256];
        for lane in 0..32 {
            let p = (lane >> 1) * 3;
            let idx = if (lane & 1) == 0 {
                usize::from(src[p]) | (usize::from(src[p + 1] & 0x0F) << 8)
            } else {
                usize::from(src[p + 1] >> 4) | (usize::from(src[p + 2]) << 4)
            };
            let sgn = src[48 + lane];
            let sc64 = scales[(ch * 256 + lane * 8) >> group_shift].to_f32() * (1.0 / 64.0);
            for j in 0..8 {
                let mag = f32::from(cb_u8[idx * 8 + j]) * sc64;
                buf[lane * 8 + j] = if (sgn & (1u8 << j)) != 0 { -mag } else { mag };
            }
        }
        fwht_256_inplace(&mut buf);
        out[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
    }
    out
}

/// Parallel CPU encoder converting a contiguous MXFP4 expert slab (`[n_rows, k]`) into `AbsVQ-8D-256`
/// (`Vec<u8>` raw `u16` LE bytes + `Vec<u8>` raw `f16` LE scale bytes).
#[must_use]
pub fn quantize_mxfp4_slab_to_absvq256(
    mxfp4_q: &[u8],
    mxfp4_s: &[u8],
    n_rows: usize,
    k: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u8>) {
    let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_256_CB);
    let row_codes = k / 8;
    let row_scales = k >> group_shift;
    let mut codes = vec![0u16; n_rows * row_codes];
    let mut scales = vec![f16::ZERO; n_rows * row_scales];

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);
    let mxfp4_q_stride = k / 2;
    let mxfp4_scale_stride = k / 32;

    std::thread::scope(|scope| {
        let mut c_rem = codes.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk_rows.min(n_rows - r0);
            let (c_ch, c_next) = c_rem.split_at_mut(take * row_codes);
            let (s_ch, s_next) = s_rem.split_at_mut(take * row_scales);
            c_rem = c_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            let cb_ref = &cb;

            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                for lr in 0..take {
                    let gr = start + lr;
                    dequant_mxfp4_row(
                        &mxfp4_q[gr * mxfp4_q_stride..(gr + 1) * mxfp4_q_stride],
                        &mxfp4_s[gr * mxfp4_scale_stride..(gr + 1) * mxfp4_scale_stride],
                        &mut frow,
                    );
                    encode_row_absvq256(
                        &frow,
                        cb_ref,
                        group_shift,
                        &mut c_ch[lr * row_codes..(lr + 1) * row_codes],
                        &mut s_ch[lr * row_scales..(lr + 1) * row_scales],
                    );
                }
            });
        }
    });

    let q_bytes: Vec<u8> = codes.iter().flat_map(|v| v.to_le_bytes()).collect();
    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    (q_bytes, s_bytes)
}

/// Parallel CPU encoder converting a contiguous MXFP4 expert slab (`[n_rows, k]`) into `AbsVQ-8D-4096`
/// (`80B / 256w` payload bytes + `f16` LE scale bytes).
#[must_use]
pub fn quantize_mxfp4_slab_to_absvq4096(
    mxfp4_q: &[u8],
    mxfp4_s: &[u8],
    n_rows: usize,
    k: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u8>) {
    let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_4096_CB);
    let row_bytes = (k / 256) * 80;
    let row_scales = k >> group_shift;
    let mut payload = vec![0u8; n_rows * row_bytes];
    let mut scales = vec![f16::ZERO; n_rows * row_scales];

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);
    let mxfp4_q_stride = k / 2;
    let mxfp4_scale_stride = k / 32;

    std::thread::scope(|scope| {
        let mut p_rem = payload.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk_rows.min(n_rows - r0);
            let (p_ch, p_next) = p_rem.split_at_mut(take * row_bytes);
            let (s_ch, s_next) = s_rem.split_at_mut(take * row_scales);
            p_rem = p_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            let cb_ref = &cb;

            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                for lr in 0..take {
                    let gr = start + lr;
                    dequant_mxfp4_row(
                        &mxfp4_q[gr * mxfp4_q_stride..(gr + 1) * mxfp4_q_stride],
                        &mxfp4_s[gr * mxfp4_scale_stride..(gr + 1) * mxfp4_scale_stride],
                        &mut frow,
                    );
                    encode_row_absvq4096(
                        &frow,
                        cb_ref,
                        group_shift,
                        &mut p_ch[lr * row_bytes..(lr + 1) * row_bytes],
                        &mut s_ch[lr * row_scales..(lr + 1) * row_scales],
                    );
                }
            });
        }
    });

    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    (payload, s_bytes)
}

/// Repacks an OCP MXFP4 slab (`E2M1` nibbles + block-32 `UE8M0` scales) into standard `NVFP4`
/// (`E2M1` nibbles + block-16 `UE4M3` scales + `f32` global scale).
///
/// Exact to the last bit across all 18 consecutive powers of two (`2^-9 .. 2^8` relative to
/// `global_scale = 2^(e_max - 135)`): **99.365% bit-exact / 132.8 dB SQNR** across all 29
/// NemoChonk-Nano MoE layers.
#[must_use]
pub fn repack_mxfp4_to_nvfp4(
    mxfp4_q: &[u8],
    mxfp4_s: &[u8],
    n_rows: usize,
    k: usize,
) -> (Vec<u8>, Vec<u8>, f32) {
    debug_assert_eq!(mxfp4_q.len(), n_rows * (k / 2));
    debug_assert_eq!(mxfp4_s.len(), n_rows * (k / 32));
    let e_max = mxfp4_s.iter().copied().max().unwrap_or(0);
    if e_max == 0 {
        return (mxfp4_q.to_vec(), vec![0u8; n_rows * (k / 16)], 1.0);
    }
    let global_exp = i32::from(e_max) - 135;
    let global_scale = 2.0f32.powi(global_exp);
    let mut nvfp4_s = vec![0u8; mxfp4_s.len() * 2];
    for (i, &se) in mxfp4_s.iter().enumerate() {
        let e4m3 = if se == 0 {
            0u8
        } else {
            let delta = e_max.saturating_sub(se);
            match delta {
                0..=14 => (15 - delta) << 3,
                15 => 0x04, // 2^-7 subnormal
                16 => 0x02, // 2^-8 subnormal
                17 => 0x01, // 2^-9 subnormal
                _ => 0x00,  // < 2^-18 of max scale (dead neuron)
            }
        };
        nvfp4_s[2 * i] = e4m3;
        nvfp4_s[2 * i + 1] = e4m3;
    }
    (mxfp4_q.to_vec(), nvfp4_s, global_scale)
}

/// Precomputed 4D unsigned Gaussian codebook (`K = 256`, 1 KiB).
#[derive(Clone)]
pub struct AbsVq4dCodebook {
    /// `[256][4]` float centroids (`u8 / 64.0`).
    pub centroids: Vec<[f32; 4]>,
    /// `[256]` squared L2 norms.
    pub norms_sq: Vec<f32>,
}

impl AbsVq4dCodebook {
    /// Decodes a `256 * 4` byte `u8` (`scale = 1/64`) codebook.
    #[must_use]
    pub fn from_u8_bytes(bytes: &[u8]) -> Self {
        let k = bytes.len() / 4;
        let mut centroids = Vec::with_capacity(k);
        let mut norms_sq = Vec::with_capacity(k);
        for i in 0..k {
            let mut c = [0.0f32; 4];
            let mut n2 = 0.0f32;
            for j in 0..4 {
                let v = f32::from(bytes[i * 4 + j]) * (1.0 / 64.0);
                c[j] = v;
                n2 += v * v;
            }
            centroids.push(c);
            norms_sq.push(n2);
        }
        Self {
            centroids,
            norms_sq,
        }
    }

    #[inline]
    fn nearest(&self, v: &[f32; 4]) -> usize {
        let mut best_idx = 0usize;
        let mut best_score = f32::INFINITY;
        for (idx, (c, &n2)) in self.centroids.iter().zip(self.norms_sq.iter()).enumerate() {
            let dot = v[0] * c[0] + v[1] * c[1] + v[2] * c[2] + v[3] * c[3];
            let score = n2 - 2.0 * dot;
            if score < best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        best_idx
    }
}

/// Encodes one FP32 weight row into `AbsVQ-4D-256` (`96 bytes / 256w`: `64B` u8 indices + `32B` signs)
/// using 9-point multi-start scale-grid coordinate descent (`GRID=9, CD=2`).
pub fn encode_row_absvq4d256(
    row: &[f32],
    cb: &AbsVq4dCodebook,
    group_shift: u32,
    out_bytes: &mut [u8],
    out_scales: &mut [f16],
) {
    let k = row.len();
    let group_size = 1usize << group_shift;
    let n_v8 = group_size / 8;
    let mut rot = vec![0.0f32; k];
    for ch in 0..(k / 256) {
        let mut blk = [0.0f32; 256];
        blk.copy_from_slice(&row[ch * 256..(ch + 1) * 256]);
        fwht_256_inplace(&mut blk);
        rot[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
    }

    for (g_idx, g0) in (0..k).step_by(group_size).enumerate() {
        let (sgns, abs_g, rms) = split_signs_abs_rms(&rot[g0..g0 + group_size]);

        let mut best_idx0 = [0u8; 32];
        let mut best_idx1 = [0u8; 32];
        let mut cur_idx0 = [0u8; 32];
        let mut cur_idx1 = [0u8; 32];
        let mut best_s = f16::from_f32(rms);
        let mut best_err = f64::INFINITY;

        for &mult in &ABSVQ_SCALE_GRID9 {
            let mut s = rms * mult;
            for _cd in 0..2 {
                let inv_s = if s > 1e-12 { s.recip() } else { 0.0 };
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for v8 in 0..n_v8 {
                    let off = v8 * 8;
                    let mut a0 = [0.0f32; 4];
                    let mut a1 = [0.0f32; 4];
                    for j in 0..4 {
                        a0[j] = abs_g[off + j] * inv_s;
                        a1[j] = abs_g[off + 4 + j] * inv_s;
                    }
                    let idx0 = cb.nearest(&a0);
                    let idx1 = cb.nearest(&a1);
                    #[expect(clippy::cast_possible_truncation, reason = "codebook size is 256")]
                    {
                        cur_idx0[v8] = idx0 as u8;
                        cur_idx1[v8] = idx1 as u8;
                    }
                    let c0 = cb.centroids[idx0];
                    let c1 = cb.centroids[idx1];
                    for j in 0..4 {
                        num += f64::from(abs_g[off + j]) * f64::from(c0[j]);
                        den += f64::from(c0[j]) * f64::from(c0[j]);
                        num += f64::from(abs_g[off + 4 + j]) * f64::from(c1[j]);
                        den += f64::from(c1[j]) * f64::from(c1[j]);
                    }
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "optimal group scale fits f32/f16"
                )]
                let opt_s = if den > 1e-12 { (num / den) as f32 } else { rms };
                s = f16::from_f32(opt_s).to_f32();
            }
            let mut err = 0.0f64;
            for v8 in 0..n_v8 {
                let off = v8 * 8;
                let c0 = cb.centroids[usize::from(cur_idx0[v8])];
                let c1 = cb.centroids[usize::from(cur_idx1[v8])];
                for j in 0..4 {
                    let d0 = f64::from(abs_g[off + j]) - f64::from(c0[j] * s);
                    let d1 = f64::from(abs_g[off + 4 + j]) - f64::from(c1[j] * s);
                    err += d0 * d0 + d1 * d1;
                }
            }
            if err < best_err {
                best_err = err;
                best_s = f16::from_f32(s);
                best_idx0[..n_v8].copy_from_slice(&cur_idx0[..n_v8]);
                best_idx1[..n_v8].copy_from_slice(&cur_idx1[..n_v8]);
            }
        }

        for v8 in 0..n_v8 {
            let abs_pos = g0 + v8 * 8;
            let ch = abs_pos / 256;
            let lane = (abs_pos % 256) / 8;
            let ch_out = &mut out_bytes[ch * 96..(ch + 1) * 96];
            ch_out[lane * 2] = best_idx0[v8];
            ch_out[lane * 2 + 1] = best_idx1[v8];
            ch_out[64 + lane] = sgns[v8];
        }
        out_scales[g_idx] = best_s;
    }
}

/// Dequantizes one `AbsVQ-4D-256` row back to unrotated FP32 space (for CPU/GPU parity tests).
#[must_use]
pub fn dequant_row_absvq4d256(
    payload: &[u8],
    scales: &[f16],
    cb_u8: &[u8],
    group_shift: u32,
) -> Vec<f32> {
    let n_chunks = payload.len() / 96;
    let k = n_chunks * 256;
    let mut rot = vec![0.0f32; k];
    for ch in 0..n_chunks {
        let ch_q = &payload[ch * 96..(ch + 1) * 96];
        for lane in 0..32 {
            let idx0 = usize::from(ch_q[lane * 2]);
            let idx1 = usize::from(ch_q[lane * 2 + 1]);
            let sgn = ch_q[64 + lane];
            let s_idx = (ch * 256 + lane * 8) >> group_shift;
            let sc64 = scales[s_idx].to_f32() * (1.0 / 64.0);
            for j in 0..4 {
                let c0 = f32::from(cb_u8[idx0 * 4 + j]);
                rot[ch * 256 + lane * 8 + j] =
                    if (sgn & (1u8 << j)) != 0 { -c0 } else { c0 } * sc64;
                let c1 = f32::from(cb_u8[idx1 * 4 + j]);
                rot[ch * 256 + lane * 8 + 4 + j] = if (sgn & (1u8 << (j + 4))) != 0 {
                    -c1
                } else {
                    c1
                } * sc64;
            }
        }
    }
    for ch in 0..n_chunks {
        let mut blk = [0.0f32; 256];
        blk.copy_from_slice(&rot[ch * 256..(ch + 1) * 256]);
        fwht_256_inplace(&mut blk);
        rot[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
    }
    rot
}

/// Encodes one FP32 weight row into `AbsVQ-8D-16` (`48 bytes / 256w`: `16B` nibbles + `32B` signs)
/// using 9-point multi-start scale-grid coordinate descent (`GRID=9, CD=2`).
pub fn encode_row_absvq8d16(
    row: &[f32],
    cb: &AbsVqCodebook,
    group_shift: u32,
    out_bytes: &mut [u8],
    out_scales: &mut [f16],
) {
    let k = row.len();
    let group_size = 1usize << group_shift;
    let n_v8 = group_size / 8;
    let mut rot = vec![0.0f32; k];
    for ch in 0..(k / 256) {
        let mut blk = [0.0f32; 256];
        blk.copy_from_slice(&row[ch * 256..(ch + 1) * 256]);
        fwht_256_inplace(&mut blk);
        rot[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
    }
    out_bytes.fill(0);

    for (g_idx, g0) in (0..k).step_by(group_size).enumerate() {
        let (sgns, abs_g, rms) = split_signs_abs_rms(&rot[g0..g0 + group_size]);

        let mut best_idxs = [0u8; 32];
        let mut cur_idxs = [0u8; 32];
        let mut best_s = f16::from_f32(rms);
        let mut best_err = f64::INFINITY;

        for &mult in &ABSVQ_SCALE_GRID9 {
            let mut s = rms * mult;
            for _cd in 0..2 {
                let inv_s = if s > 1e-12 { s.recip() } else { 0.0 };
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for (v8, idx_slot) in cur_idxs.iter_mut().enumerate().take(n_v8) {
                    let off = v8 * 8;
                    let mut u = [0.0f32; 8];
                    for j in 0..8 {
                        u[j] = abs_g[off + j] * inv_s;
                    }
                    let (idx_u16, _) = cb.encode_vec8(&u);
                    let idx = usize::from(idx_u16 & 0x0f);
                    #[expect(clippy::cast_possible_truncation, reason = "idx <= 15")]
                    {
                        *idx_slot = idx as u8;
                    }
                    let c = cb.vecs[idx];
                    for j in 0..8 {
                        num += f64::from(abs_g[off + j]) * f64::from(c[j]);
                        den += f64::from(c[j]) * f64::from(c[j]);
                    }
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "optimal group scale fits f32/f16"
                )]
                let opt_s = if den > 1e-12 { (num / den) as f32 } else { rms };
                s = f16::from_f32(opt_s).to_f32();
            }
            let mut err = 0.0f64;
            for (v8, &idx) in cur_idxs.iter().enumerate().take(n_v8) {
                let off = v8 * 8;
                let c = cb.vecs[usize::from(idx)];
                for j in 0..8 {
                    let d = f64::from(abs_g[off + j]) - f64::from(c[j] * s);
                    err += d * d;
                }
            }
            if err < best_err {
                best_err = err;
                best_s = f16::from_f32(s);
                best_idxs[..n_v8].copy_from_slice(&cur_idxs[..n_v8]);
            }
        }

        for v8 in 0..n_v8 {
            let abs_pos = g0 + v8 * 8;
            let ch = abs_pos / 256;
            let lane = (abs_pos % 256) / 8;
            let ch_out = &mut out_bytes[ch * 48..(ch + 1) * 48];
            let idx = best_idxs[v8];
            if (lane & 1) == 0 {
                ch_out[lane >> 1] |= idx;
            } else {
                ch_out[lane >> 1] |= idx << 4;
            }
            ch_out[16 + lane] = sgns[v8];
        }
        out_scales[g_idx] = best_s;
    }
}

/// Dequantizes one `AbsVQ-8D-16` row back to unrotated FP32 space (for CPU/GPU parity tests).
#[must_use]
pub fn dequant_row_absvq8d16(
    payload: &[u8],
    scales: &[f16],
    cb_u8: &[u8],
    group_shift: u32,
) -> Vec<f32> {
    let n_chunks = payload.len() / 48;
    let k = n_chunks * 256;
    let mut rot = vec![0.0f32; k];
    for ch in 0..n_chunks {
        let ch_q = &payload[ch * 48..(ch + 1) * 48];
        for lane in 0..32 {
            let nib_b = ch_q[lane >> 1];
            let idx = usize::from(if (lane & 1) != 0 {
                nib_b >> 4
            } else {
                nib_b & 0x0f
            });
            let sgn = ch_q[16 + lane];
            let s_idx = (ch * 256 + lane * 8) >> group_shift;
            let sc64 = scales[s_idx].to_f32() * (1.0 / 64.0);
            for j in 0..8 {
                let c = f32::from(cb_u8[idx * 8 + j]);
                rot[ch * 256 + lane * 8 + j] = if (sgn & (1u8 << j)) != 0 { -c } else { c } * sc64;
            }
        }
    }
    for ch in 0..n_chunks {
        let mut blk = [0.0f32; 256];
        blk.copy_from_slice(&rot[ch * 256..(ch + 1) * 256]);
        fwht_256_inplace(&mut blk);
        rot[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
    }
    rot
}

/// Parallel CPU encoder converting an MXFP4 expert slab (`[n_rows, k]`) into `AbsVQ-4D-256`
/// (`96B / 256w` payload bytes + `f16` LE scale bytes).
#[must_use]
pub fn quantize_mxfp4_slab_to_absvq4d256(
    mxfp4_q: &[u8],
    mxfp4_s: &[u8],
    n_rows: usize,
    k: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u8>) {
    let cb = AbsVq4dCodebook::from_u8_bytes(ABSVQ_4D256_CB);
    let row_bytes = (k / 256) * 96;
    let row_scales = k >> group_shift;
    let mut payload = vec![0u8; n_rows * row_bytes];
    let mut scales = vec![f16::ZERO; n_rows * row_scales];
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);
    let mxfp4_q_stride = k / 2;
    let mxfp4_scale_stride = k / 32;

    std::thread::scope(|scope| {
        let mut p_rem = payload.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk_rows.min(n_rows - r0);
            let (p_ch, p_next) = p_rem.split_at_mut(take * row_bytes);
            let (s_ch, s_next) = s_rem.split_at_mut(take * row_scales);
            p_rem = p_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            let cb_ref = &cb;
            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                for lr in 0..take {
                    let gr = start + lr;
                    dequant_mxfp4_row(
                        &mxfp4_q[gr * mxfp4_q_stride..(gr + 1) * mxfp4_q_stride],
                        &mxfp4_s[gr * mxfp4_scale_stride..(gr + 1) * mxfp4_scale_stride],
                        &mut frow,
                    );
                    encode_row_absvq4d256(
                        &frow,
                        cb_ref,
                        group_shift,
                        &mut p_ch[lr * row_bytes..(lr + 1) * row_bytes],
                        &mut s_ch[lr * row_scales..(lr + 1) * row_scales],
                    );
                }
            });
        }
    });

    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    (payload, s_bytes)
}

/// Parallel CPU encoder converting an MXFP4 expert slab (`[n_rows, k]`) into `AbsVQ-8D-16`
/// (`48B / 256w` payload bytes + `f16` LE scale bytes).
#[must_use]
pub fn quantize_mxfp4_slab_to_absvq8d16(
    mxfp4_q: &[u8],
    mxfp4_s: &[u8],
    n_rows: usize,
    k: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u8>) {
    let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_8D16_CB);
    let row_bytes = (k / 256) * 48;
    let row_scales = k >> group_shift;
    let mut payload = vec![0u8; n_rows * row_bytes];
    let mut scales = vec![f16::ZERO; n_rows * row_scales];
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);
    let mxfp4_q_stride = k / 2;
    let mxfp4_scale_stride = k / 32;

    std::thread::scope(|scope| {
        let mut p_rem = payload.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk_rows.min(n_rows - r0);
            let (p_ch, p_next) = p_rem.split_at_mut(take * row_bytes);
            let (s_ch, s_next) = s_rem.split_at_mut(take * row_scales);
            p_rem = p_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            let cb_ref = &cb;
            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                for lr in 0..take {
                    let gr = start + lr;
                    dequant_mxfp4_row(
                        &mxfp4_q[gr * mxfp4_q_stride..(gr + 1) * mxfp4_q_stride],
                        &mxfp4_s[gr * mxfp4_scale_stride..(gr + 1) * mxfp4_scale_stride],
                        &mut frow,
                    );
                    encode_row_absvq8d16(
                        &frow,
                        cb_ref,
                        group_shift,
                        &mut p_ch[lr * row_bytes..(lr + 1) * row_bytes],
                        &mut s_ch[lr * row_scales..(lr + 1) * row_scales],
                    );
                }
            });
        }
    });

    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    (payload, s_bytes)
}

/// Default damping factor for calibration-free `||W1_row||^4` Hadamard Block-8 LDLQ.
pub const ABSVQ_LDLQ_DAMP: f32 = 0.05;
/// Default damping factor for shared `Sigma_lat` `W1` Block-4 / Block-8 LDLQ.
pub const ABSVQ_W1_SIGMA_DAMP: f32 = 0.35;
/// Default damping factor for `GH^0.5(mu_lat, Cov_lat)` `W2` Block-8 LDLQ.
pub const ABSVQ_W2_GH_DAMP: f32 = 0.10;

/// 23 MoE blocks where `GH^0.5(mu_lat, Cov_lat)` Block-8 LDLQ improves `W2` true OOD SQNR by `+0.4` to `+4.3 dB`.
pub const NEMO_GH_W2_BLOCKS: [usize; 23] = [
    3, 4, 5, 7, 8, 9, 10, 12, 13, 18, 20, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37,
];

/// 26 MoE blocks where `GH^0.5(mu_lat, Cov_lat)` Block-8 LDLQ improves `W2 = AbsVQ-8D-256` true OOD SQNR
/// (every MoE block except `[14, 15]`).
pub const NEMO_GH_W2_BLOCKS_8D256: [usize; 26] = [
    3, 4, 5, 7, 8, 9, 10, 12, 13, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36,
    37,
];

/// 25 MoE blocks where `GH^0.5(mu_lat, Cov_lat)` Block-8 LDLQ improves `W2 = AbsVQ-8D-256` true OOD SQNR
/// (every MoE block except `[14, 15, 17]`, which are upgraded to `W2 = AbsVQ-4D-256` in V3-C).
pub const NEMO_GH_W2_BLOCKS_V3C: [usize; 25] = [
    3, 4, 5, 7, 8, 9, 10, 12, 13, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37,
];

/// 10 least-sensitive `W1` MoE blocks (downgraded `4D-256 -> 8D-256 + Sigma_lat LDLQ` in V3-B zero-1.5-bit layout).
pub const NEMO_V3_W1_8D256_BLOCKS: [usize; 10] = [3, 4, 5, 7, 9, 18, 23, 24, 25, 28];

/// Top-15 highest post-LDLQ MoE output MSE `W1` blocks kept at `AbsVQ-4D-256` in V3-C (`15 W1 + 3 W2 = 18` `4D-256` slots).
pub const NEMO_V3C_W1_4D256_BLOCKS: [usize; 15] =
    [3, 5, 7, 9, 10, 12, 13, 14, 15, 17, 18, 19, 24, 25, 37];

/// Top-3 hottest mid-depth inter-DSA `W2` blocks upgraded to `AbsVQ-4D-256` in V3-C (`+4.56%..+5.24%` MoE MSE saved).
pub const NEMO_V3C_W2_4D256_BLOCKS: [usize; 3] = [14, 15, 17];

/// 16-point Gauss-Hermite nodes `sqrt(2) * x_k` for `Z ~ N(0, 1)`.
const GH16_U: [f32; 16] = [
    -6.630_878,
    -5.472_225_7,
    -4.492_955,
    -3.600_873_6,
    -2.760_245,
    -1.951_980_4,
    -1.163_829_1,
    -3.867_606_1e-01,
    3.867_606_1e-01,
    1.163_829_1,
    1.951_980_4,
    2.760_245,
    3.600_873_6,
    4.492_955,
    5.472_225_7,
    6.630_878,
];

/// 16-point Gauss-Hermite normalized weights `w_k / sqrt(pi)` for `Z ~ N(0, 1)`.
const GH16_W: [f32; 16] = [
    1.497_814_7e-10,
    1.309_473_2e-07,
    1.530_003_2e-05,
    5.259_849e-04,
    7.266_937_6e-03,
    4.728_475_2e-02,
    1.583_383_7e-01,
    2.865_685_2e-01,
    2.865_685_2e-01,
    1.583_383_7e-01,
    4.728_475_2e-02,
    7.266_937_6e-03,
    5.259_849e-04,
    1.530_003_2e-05,
    1.309_473_2e-07,
    1.497_814_7e-10,
];

/// Loaded shared MoE latent input covariance statistics `(mu_lat, Sigma_lat, Cov_lat)`
/// collected via `SIPHON_CALIB_LAT_OUT`.
pub struct LatentCovCalib {
    /// Block index (`3, 4, ..., 37`) for each MoE layer.
    pub moe_blocks: Vec<usize>,
    /// Shared latent dimension (`768`).
    pub dim: usize,
    /// Mean latent input `E[h_lat]` (`[n_moe, dim]`).
    pub mu: Vec<f32>,
    /// Second-moment matrix `Sigma_lat = E[h_lat h_lat^T]` (`[n_moe, dim, dim]`).
    pub sig: Vec<f32>,
    /// Centered covariance `Cov_lat = Sigma_lat - mu mu^T` (`[n_moe, dim, dim]`).
    pub cov: Vec<f32>,
}

impl LatentCovCalib {
    /// Loads a binary `lat_cov.bin` file written by `LatentCovCollector`.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or has unexpected size.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "calibration dimensions and f32 statistics fit cleanly"
    )]
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let raw = std::fs::read(path)?;
        anyhow::ensure!(raw.len() >= 8, "lat_cov file too small");
        let n_moe = u32::from_le_bytes(raw[0..4].try_into()?) as usize;
        let dim = u32::from_le_bytes(raw[4..8].try_into()?) as usize;
        let mut off = 8usize;
        let mut moe_blocks = Vec::with_capacity(n_moe);
        for _ in 0..n_moe {
            moe_blocks.push(u32::from_le_bytes(raw[off..off + 4].try_into()?) as usize);
            off += 4;
        }
        let mut counts = Vec::with_capacity(n_moe);
        for _ in 0..n_moe {
            counts.push(u64::from_le_bytes(raw[off..off + 8].try_into()?) as f64);
            off += 8;
        }
        let mut mu = vec![0.0f32; n_moe * dim];
        for l in 0..n_moe {
            let inv_c = 1.0 / counts[l].max(1.0);
            for i in 0..dim {
                let v = f32::from_le_bytes(raw[off..off + 4].try_into()?);
                off += 4;
                mu[l * dim + i] = (f64::from(v) * inv_c) as f32;
            }
        }
        let mut sig = vec![0.0f32; n_moe * dim * dim];
        let mut cov = vec![0.0f32; n_moe * dim * dim];
        for l in 0..n_moe {
            let inv_c = 1.0 / counts[l].max(1.0);
            let m_l = &mu[l * dim..(l + 1) * dim];
            for i in 0..dim {
                for j in 0..dim {
                    let v = f32::from_le_bytes(raw[off..off + 4].try_into()?);
                    off += 4;
                    let s_ij = (f64::from(v) * inv_c) as f32;
                    let idx = l * dim * dim + i * dim + j;
                    sig[idx] = s_ij;
                    cov[idx] = s_ij - m_l[i] * m_l[j];
                }
            }
        }
        Ok(Self {
            moe_blocks,
            dim,
            mu,
            sig,
            cov,
        })
    }

    /// Returns MoE layer index `0..n_moe` for a decoder `block_idx`, if present.
    #[must_use]
    pub fn layer_index(&self, block_idx: usize) -> Option<usize> {
        self.moe_blocks.iter().position(|&b| b == block_idx)
    }

    /// Returns `[dim]` mean vector `mu_lat` for MoE layer `li`.
    #[must_use]
    pub fn mu_layer(&self, li: usize) -> &[f32] {
        &self.mu[li * self.dim..(li + 1) * self.dim]
    }

    /// Returns `[dim, dim]` second-moment matrix `Sigma_lat` for MoE layer `li`.
    #[must_use]
    pub fn sig_layer(&self, li: usize) -> &[f32] {
        let dd = self.dim * self.dim;
        &self.sig[li * dd..(li + 1) * dd]
    }

    /// Returns `[dim, dim]` centered covariance matrix `Cov_lat` for MoE layer `li`.
    #[must_use]
    pub fn cov_layer(&self, li: usize) -> &[f32] {
        let dd = self.dim * self.dim;
        &self.cov[li * dd..(li + 1) * dd]
    }

    /// Builds full `[dim * dim]` lower Cholesky `L` (`H_blk @ Sigma_lat @ H_blk + damp * tr/dim * I`)
    /// and `[dim / blk_sz * blk_sz^2]` inverse diagonal blocks for cross-chunk `W1` LDLQ.
    #[must_use]
    pub fn build_w1_full_ldlq_factors(
        &self,
        li: usize,
        blk_sz: usize,
        damp: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        build_full_ldlq_factors(self.sig_layer(li), self.dim, blk_sz, damp)
    }

    /// Builds shared `[n_chunks * 65536]` `L` and `[n_chunks * (256/blk_sz) * blk_sz^2]` `inv_diag`
    /// from the diagonal `256 x 256` blocks of `Sigma_lat` for MoE layer `li`.
    #[must_use]
    pub fn build_w1_ldlq_factors(
        &self,
        li: usize,
        blk_sz: usize,
        damp: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let d = self.dim;
        assert_eq!(d % 256, 0);
        let n_chunks = d / 256;
        let sig_l = self.sig_layer(li);
        let inv_per_chunk = (256 / blk_sz) * blk_sz * blk_sz;
        let mut l_all = Vec::with_capacity(n_chunks * 65536);
        let mut inv_all = Vec::with_capacity(n_chunks * inv_per_chunk);
        let mut h_blk = vec![0.0f32; 256 * 256];
        for ch in 0..n_chunks {
            let base = ch * 256;
            for r in 0..256 {
                let src = &sig_l[(base + r) * d + base..(base + r) * d + base + 256];
                h_blk[r * 256..(r + 1) * 256].copy_from_slice(src);
            }
            let (lm, id) = build_general_ldlq_factors_256(&h_blk, blk_sz, damp);
            l_all.extend_from_slice(&lm);
            inv_all.extend_from_slice(&id);
        }
        (l_all, inv_all)
    }

    /// Computes exact 16-point Gauss-Hermite `sqrt(E[clamped_relu2(N(w1^T mu, w1^T Cov w1))^2])`
    /// (`[n_rows]`) for all `W1` rows (`[n_rows, dim]`) in MoE layer `li` (`clamp_scale = 16.0`).
    #[must_use]
    pub fn compute_w2_gh_sqrt_weights(
        &self,
        li: usize,
        w1_q: &[u8],
        w1_s: &[u8],
        n_rows: usize,
        clamp_scale: f32,
    ) -> Vec<f32> {
        let d = self.dim;
        let mu_l = &self.mu[li * d..(li + 1) * d];
        let cov_l = &self.cov[li * d * d..(li + 1) * d * d];
        let mut out = vec![0.0f32; n_rows];
        let q_stride = d / 2;
        let s_stride = d / 32;
        let inv_clamp = 1.0 / clamp_scale;
        let n_threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(n_rows.max(1));
        let chunk_rows = n_rows.div_ceil(n_threads);

        std::thread::scope(|scope| {
            let mut rem = out.as_mut_slice();
            let mut r0 = 0usize;
            while r0 < n_rows {
                let take = chunk_rows.min(n_rows - r0);
                let (slice, next) = rem.split_at_mut(take);
                rem = next;
                let start = r0;
                r0 += take;
                scope.spawn(move || {
                    let mut w_row = vec![0.0f32; d];
                    for (lr, slot) in slice.iter_mut().enumerate() {
                        let gr = start + lr;
                        dequant_mxfp4_row(
                            &w1_q[gr * q_stride..(gr + 1) * q_stride],
                            &w1_s[gr * s_stride..(gr + 1) * s_stride],
                            &mut w_row,
                        );
                        let mut m_z = 0.0f32;
                        let mut v_z = 0.0f32;
                        for i in 0..d {
                            let wi = w_row[i];
                            m_z += wi * mu_l[i];
                            let cov_row = &cov_l[i * d..i * d + i];
                            let mut dot_c = 0.0f32;
                            for j in 0..i {
                                dot_c += cov_row[j] * w_row[j];
                            }
                            v_z += wi * (2.0 * dot_c + cov_l[i * d + i] * wi);
                        }
                        let std_z = v_z.max(1e-12).sqrt();
                        let mut e_x2 = 0.0f32;
                        for k in 0..16 {
                            let z = m_z + std_z * GH16_U[k];
                            if z > 0.0 {
                                let act = clamp_scale * (z * z * inv_clamp).tanh();
                                e_x2 += GH16_W[k] * act * act;
                            }
                        }
                        *slot = e_x2.max(1e-12).sqrt();
                    }
                });
            }
        });
        out
    }
}

/// Builds full `[dim * dim]` lower Cholesky factor `L` for cross-chunk block-Hadamard LDLQ:
/// `L L^T = blkdiag(H_256, ..., H_256) @ H_orig @ blkdiag(H_256, ..., H_256) + damp * mean_diag * I`,
/// plus `[dim / blk_sz * blk_sz^2]` inverse lower-triangular diagonal blocks (`blk_sz ∈ {4, 8}`).
#[must_use]
pub fn build_full_ldlq_factors(
    h_orig: &[f32],
    dim: usize,
    blk_sz: usize,
    damp: f32,
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(h_orig.len(), dim * dim);
    assert_eq!(dim % 256, 0);
    assert!(blk_sz == 4 || blk_sz == 8);
    let n_chunks = dim / 256;

    // 1. Apply block-256 FWHT on rows then columns.
    let mut tmp = vec![0.0f32; dim * dim];
    for r in 0..dim {
        for ch in 0..n_chunks {
            let mut blk = [0.0f32; 256];
            blk.copy_from_slice(&h_orig[r * dim + ch * 256..r * dim + (ch + 1) * 256]);
            fwht_256_inplace(&mut blk);
            tmp[r * dim + ch * 256..r * dim + (ch + 1) * 256].copy_from_slice(&blk);
        }
    }
    let mut h_rot = vec![0.0f64; dim * dim];
    let mut trace = 0.0f64;
    for r in 0..dim {
        trace += f64::from(h_orig[r * dim + r]);
    }
    #[expect(clippy::cast_precision_loss, reason = "dim <= 8192")]
    let diag_add = f64::from(damp) * (trace / dim as f64).max(1e-8);
    for c in 0..dim {
        for ch in 0..n_chunks {
            let mut col = [0.0f32; 256];
            for r in 0..256 {
                col[r] = tmp[(ch * 256 + r) * dim + c];
            }
            fwht_256_inplace(&mut col);
            for r in 0..256 {
                h_rot[(ch * 256 + r) * dim + c] = f64::from(col[r]);
            }
        }
    }

    // 2. Symmetrize + damp + lower-triangular Cholesky in f64.
    let mut l_mat = vec![0.0f64; dim * dim];
    for i in 0..dim {
        let row_i = i * dim;
        for j in 0..=i {
            let mut sum = f64::midpoint(h_rot[row_i + j], h_rot[j * dim + i]);
            if i == j {
                sum += diag_add;
            }
            let row_j = j * dim;
            for k in 0..j {
                sum -= l_mat[row_i + k] * l_mat[row_j + k];
            }
            if i == j {
                l_mat[row_i + j] = sum.max(1e-18).sqrt();
            } else {
                l_mat[row_i + j] = sum / l_mat[row_j + j];
            }
        }
    }

    // 3. Invert each blk_sz x blk_sz lower-triangular diagonal block.
    let n_blks = dim / blk_sz;
    let blk_elems = blk_sz * blk_sz;
    let mut inv_diag = vec![0.0f32; n_blks * blk_elems];
    for b in 0..n_blks {
        let base = b * blk_sz;
        let mut inv = vec![0.0f64; blk_elems];
        for i in 0..blk_sz {
            let diag = l_mat[(base + i) * dim + (base + i)];
            inv[i * blk_sz + i] = 1.0 / diag;
            for j in 0..i {
                let mut s = 0.0f64;
                for k in j..i {
                    s += l_mat[(base + i) * dim + (base + k)] * inv[k * blk_sz + j];
                }
                inv[i * blk_sz + j] = -s / diag;
            }
        }
        let dst = &mut inv_diag[b * blk_elems..(b + 1) * blk_elems];
        for idx in 0..blk_elems {
            #[expect(clippy::cast_possible_truncation, reason = "factor fits f32")]
            {
                dst[idx] = inv[idx] as f32;
            }
        }
    }

    #[expect(clippy::cast_possible_truncation, reason = "Cholesky factor fits f32")]
    let l_f32: Vec<f32> = l_mat.into_iter().map(|v| v as f32).collect();
    (l_f32, inv_diag)
}

/// Builds the `256 × 256` lower Cholesky factor `L` (`L L^T = H_256 H_orig H_256 + damp * mean_diag * I`)
/// and `256 / blk_sz` inverse diagonal blocks (`blk_sz ∈ {4, 8}`) for arbitrary symmetric `[256, 256]` `h_orig`.
#[must_use]
pub fn build_general_ldlq_factors_256(
    h_orig: &[f32],
    blk_sz: usize,
    damp: f32,
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(h_orig.len(), 256 * 256);
    assert!(blk_sz == 4 || blk_sz == 8);

    // 1. Compute H_rot = H_256 @ H_orig @ H_256 via row-FWHT then col-FWHT.
    let mut tmp = vec![0.0f32; 256 * 256];
    for r in 0..256 {
        let mut row = [0.0f32; 256];
        row.copy_from_slice(&h_orig[r * 256..(r + 1) * 256]);
        fwht_256_inplace(&mut row);
        tmp[r * 256..(r + 1) * 256].copy_from_slice(&row);
    }
    let mut h_rot = vec![0.0f64; 256 * 256];
    let mut trace = 0.0f64;
    for r in 0..256 {
        trace += f64::from(h_orig[r * 256 + r]);
    }
    let diag_add = f64::from(damp) * (trace / 256.0).max(1e-8);
    for c in 0..256 {
        let mut col = [0.0f32; 256];
        for r in 0..256 {
            col[r] = tmp[r * 256 + c];
        }
        fwht_256_inplace(&mut col);
        for r in 0..256 {
            h_rot[r * 256 + c] = f64::from(col[r]);
        }
    }

    // 2. Symmetrize + damp + lower-triangular Cholesky in f64.
    let mut l_mat = vec![0.0f64; 256 * 256];
    for i in 0..256 {
        let row_i = i * 256;
        for j in 0..=i {
            let mut sum = f64::midpoint(h_rot[row_i + j], h_rot[j * 256 + i]);
            if i == j {
                sum += diag_add;
            }
            let row_j = j * 256;
            for k in 0..j {
                sum -= l_mat[row_i + k] * l_mat[row_j + k];
            }
            if i == j {
                l_mat[row_i + j] = sum.max(1e-18).sqrt();
            } else {
                l_mat[row_i + j] = sum / l_mat[row_j + j];
            }
        }
    }

    // 3. Invert each blk_sz x blk_sz lower-triangular diagonal block.
    let n_blks = 256 / blk_sz;
    let blk_elems = blk_sz * blk_sz;
    let mut inv_diag = vec![0.0f32; n_blks * blk_elems];
    for b in 0..n_blks {
        let base = b * blk_sz;
        let mut inv = vec![0.0f64; blk_elems];
        for i in 0..blk_sz {
            let diag = l_mat[(base + i) * 256 + (base + i)];
            inv[i * blk_sz + i] = 1.0 / diag;
            for j in 0..i {
                let mut s = 0.0f64;
                for k in j..i {
                    s += l_mat[(base + i) * 256 + (base + k)] * inv[k * blk_sz + j];
                }
                inv[i * blk_sz + j] = -s / diag;
            }
        }
        let dst = &mut inv_diag[b * blk_elems..(b + 1) * blk_elems];
        for idx in 0..blk_elems {
            #[expect(clippy::cast_possible_truncation, reason = "factor fits f32")]
            {
                dst[idx] = inv[idx] as f32;
            }
        }
    }

    #[expect(clippy::cast_possible_truncation, reason = "Cholesky factor fits f32")]
    let l_f32: Vec<f32> = l_mat.into_iter().map(|v| v as f32).collect();
    (l_f32, inv_diag)
}

/// Computes per-row fourth-power L2 norms `||W1_row||^4` (`[n_rows]`) from an OCP MXFP4 slab (`[n_rows, k]`).
///
/// For `clamped_relu2(W1 h)` with isotropic input `h`, `E[x_j^2] ∝ ||W1_row_j||^4`, providing a
/// 100% calibration-free diagonal input Hessian proxy for `W2` Block-8 LDLQ.
#[must_use]
pub fn compute_w1_row_norm4_from_mxfp4(
    w1_q: &[u8],
    w1_s: &[u8],
    n_rows: usize,
    k: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_rows];
    let q_stride = k / 2;
    let s_stride = k / 32;
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut rem = out.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk_rows.min(n_rows - r0);
            let (slice, next) = rem.split_at_mut(take);
            rem = next;
            let start = r0;
            r0 += take;
            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                for (lr, slot) in slice.iter_mut().enumerate() {
                    let gr = start + lr;
                    dequant_mxfp4_row(
                        &w1_q[gr * q_stride..(gr + 1) * q_stride],
                        &w1_s[gr * s_stride..(gr + 1) * s_stride],
                        &mut frow,
                    );
                    let mut n2 = 0.0f64;
                    for &v in &frow {
                        let fv = f64::from(v);
                        n2 += fv * fv;
                    }
                    #[expect(clippy::cast_possible_truncation, reason = "positive norm fits f32")]
                    {
                        *slot = (n2 * n2) as f32;
                    }
                }
            });
        }
    });
    out
}

/// Builds the `256 × 256` lower Cholesky factor `L` (`L L^T = H_256 diag(d) H_256 + damp * mean(d) * I`)
/// and the `32` `8 × 8` inverse diagonal blocks `inv(L[8j..8j+8, 8j..8j+8])` for Block-8 LDLQ.
///
/// Exploits the exact Walsh-Hadamard XOR-convolution identity:
/// `(H_256 diag(d) H_256)[i, j] = (H_256 d)[i ^ j] / 16`.
#[must_use]
pub fn build_hadamard_ldlq_factors_256(d: &[f32; 256], damp: f32) -> (Vec<f32>, Vec<f32>) {
    let mut hd = *d;
    fwht_256_inplace(&mut hd);
    let mean_d = (d.iter().copied().sum::<f32>() / 256.0).max(1e-8);
    let diag_add = damp * mean_d;

    // Lower-triangular Cholesky in f64 for rock-solid conditioning, output stored in f32.
    let mut l_mat = vec![0.0f64; 256 * 256];
    for i in 0..256 {
        let row_i = i * 256;
        for j in 0..=i {
            let mut sum = f64::from(hd[i ^ j]) * 0.0625;
            if i == j {
                sum += f64::from(diag_add);
            }
            let row_j = j * 256;
            for k in 0..j {
                sum -= l_mat[row_i + k] * l_mat[row_j + k];
            }
            if i == j {
                l_mat[row_i + j] = sum.max(1e-18).sqrt();
            } else {
                l_mat[row_i + j] = sum / l_mat[row_j + j];
            }
        }
    }

    // Invert each 8x8 lower-triangular diagonal block L[8b..8b+8, 8b..8b+8].
    let mut inv_diag = vec![0.0f32; 32 * 64];
    for b in 0..32 {
        let base = b * 8;
        let mut inv = [0.0f64; 64];
        for i in 0..8 {
            let diag = l_mat[(base + i) * 256 + (base + i)];
            inv[i * 8 + i] = 1.0 / diag;
            for j in 0..i {
                let mut s = 0.0f64;
                for k in j..i {
                    s += l_mat[(base + i) * 256 + (base + k)] * inv[k * 8 + j];
                }
                inv[i * 8 + j] = -s / diag;
            }
        }
        let dst = &mut inv_diag[b * 64..(b + 1) * 64];
        for idx in 0..64 {
            #[expect(clippy::cast_possible_truncation, reason = "factor fits f32")]
            {
                dst[idx] = inv[idx] as f32;
            }
        }
    }

    #[expect(clippy::cast_possible_truncation, reason = "Cholesky factor fits f32")]
    let l_f32: Vec<f32> = l_mat.into_iter().map(|v| v as f32).collect();
    (l_f32, inv_diag)
}

/// Encodes one rotated 256-element chunk into `AbsVQ-8D-16` (`48B` payload + `f16` scale) using
/// Block-8 LDLQ (`GRID=9` + `H`-optimal `f16` scale) with precomputed lower Cholesky factors `(l_mat, inv_diag)`.
#[expect(
    clippy::too_many_lines,
    reason = "tight inner Block-8 LDLQ loop over fixed 32x8 Hadamard blocks"
)]
fn encode_chunk_absvq8d16_ldlq(
    w_rot: &[f32; 256],
    l_mat: &[f32],
    inv_diag: &[f32],
    cb: &AbsVqCodebook,
    out_48: &mut [u8],
) -> f16 {
    let mut wl = [0.0f32; 256];
    let mut sum_sq = 0.0f32;
    for r in 0..256 {
        let wr = w_rot[r];
        sum_sq += wr * wr;
        let l_row = &l_mat[(r * 256)..=(r * 256 + r)];
        for c in 0..=r {
            wl[c] += wr * l_row[c];
        }
    }
    let rms = (sum_sq / 256.0).sqrt().max(1e-8);

    let mut best_idxs = [0u8; 32];
    let mut best_sgns = [0u8; 32];
    let mut best_sc = f16::from_f32(rms);
    let mut best_err = f64::INFINITY;

    let mut cur_idxs = [0u8; 32];
    let mut cur_sgns = [0u8; 32];
    let mut c_signed = [0.0f32; 256];
    let mut r_acc = [0.0f32; 256];
    let mut cl = [0.0f32; 256];

    for &mult in &ABSVQ_SCALE_GRID9 {
        let s = f16::from_f32(rms * mult).to_f32();
        let inv_s = if s > 1e-12 { s.recip() } else { 0.0 };
        r_acc.fill(0.0);

        for j in (0..32).rev() {
            let c0 = j * 8;
            let mut w_tgt = [0.0f32; 8];
            if j < 31 {
                let inv_j = &inv_diag[j * 64..(j + 1) * 64];
                for k in 0..8 {
                    let mut corr = 0.0f32;
                    for a in k..8 {
                        corr += r_acc[c0 + a] * inv_j[a * 8 + k];
                    }
                    w_tgt[k] = w_rot[c0 + k] - corr;
                }
            } else {
                w_tgt.copy_from_slice(&w_rot[c0..c0 + 8]);
            }

            let mut u = [0.0f32; 8];
            for k in 0..8 {
                u[k] = w_tgt[k] * inv_s;
            }
            let (idx_u16, sgn) = cb.encode_vec8(&u);
            let idx = usize::from(idx_u16 & 0x0f);
            #[expect(clippy::cast_possible_truncation, reason = "idx <= 15")]
            {
                cur_idxs[j] = idx as u8;
            }
            cur_sgns[j] = sgn;

            let proto = cb.vecs[idx];
            let mut e_j = [0.0f32; 8];
            for k in 0..8 {
                let cs = if (sgn & (1u8 << k)) != 0 {
                    -proto[k]
                } else {
                    proto[k]
                };
                c_signed[c0 + k] = cs;
                e_j[k] = cs * s - w_rot[c0 + k];
            }
            if j > 0 {
                for a in 0..8 {
                    let ea = e_j[a];
                    let l_row = &l_mat[(c0 + a) * 256..(c0 + a) * 256 + c0];
                    for col in 0..c0 {
                        r_acc[col] += ea * l_row[col];
                    }
                }
            }
        }

        cl.fill(0.0);
        for r in 0..256 {
            let cr = c_signed[r];
            let l_row = &l_mat[(r * 256)..=(r * 256 + r)];
            for c in 0..=r {
                cl[c] += cr * l_row[c];
            }
        }
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for c in 0..256 {
            num += f64::from(wl[c]) * f64::from(cl[c]);
            den += f64::from(cl[c]) * f64::from(cl[c]);
        }
        #[expect(clippy::cast_possible_truncation, reason = "optimal scale fits f32")]
        let opt_s = if den > 1e-12 { (num / den) as f32 } else { rms };
        let s_opt_h = f16::from_f32(opt_s);
        let s_opt = s_opt_h.to_f32();
        let mut err = 0.0f64;
        for c in 0..256 {
            let d = f64::from(cl[c] * s_opt - wl[c]);
            err += d * d;
        }
        if err < best_err {
            best_err = err;
            best_sc = s_opt_h;
            best_idxs = cur_idxs;
            best_sgns = cur_sgns;
        }
    }

    for p in 0..16 {
        out_48[p] = (best_idxs[2 * p] & 0x0f) | ((best_idxs[2 * p + 1] & 0x0f) << 4);
    }
    out_48[16..48].copy_from_slice(&best_sgns);
    best_sc
}

/// Parallel CPU encoder converting an MXFP4 `W2` expert slab (`[n_exp * rows_per_exp, k]`) into
/// `AbsVQ-8D-16 (g256)` using 100% calibration-free `||W1_row||^4` Hadamard Block-8 LDLQ.
#[must_use]
pub fn quantize_mxfp4_slab_to_absvq8d16_ldlq(
    w2_q: &[u8],
    w2_s: &[u8],
    w1_norm4: &[f32],
    n_exp: usize,
    rows_per_exp: usize,
    k: usize,
    damp: f32,
) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(k % 256, 0);
    assert_eq!(w1_norm4.len(), n_exp * k);
    let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_8D16_CB);
    let n_chunks = k / 256;
    let row_bytes = n_chunks * 48;
    let n_rows = n_exp * rows_per_exp;
    let mut payload = vec![0u8; n_rows * row_bytes];
    let mut scales = vec![f16::ZERO; n_rows * n_chunks];

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_exp.max(1));
    let chunk_exp = n_exp.div_ceil(n_threads);
    let q_stride = k / 2;
    let s_stride = k / 32;

    std::thread::scope(|scope| {
        let mut p_rem = payload.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut e0 = 0usize;
        while e0 < n_exp {
            let take_e = chunk_exp.min(n_exp - e0);
            let take_r = take_e * rows_per_exp;
            let (p_ch, p_next) = p_rem.split_at_mut(take_r * row_bytes);
            let (s_ch, s_next) = s_rem.split_at_mut(take_r * n_chunks);
            p_rem = p_next;
            s_rem = s_next;
            let start_e = e0;
            e0 += take_e;
            let cb_ref = &cb;

            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                let mut w_rot_all = vec![0.0f32; rows_per_exp * k];
                for le in 0..take_e {
                    let ge = start_e + le;
                    let base_r = ge * rows_per_exp;
                    for lr in 0..rows_per_exp {
                        let gr = base_r + lr;
                        dequant_mxfp4_row(
                            &w2_q[gr * q_stride..(gr + 1) * q_stride],
                            &w2_s[gr * s_stride..(gr + 1) * s_stride],
                            &mut frow,
                        );
                        for ch in 0..n_chunks {
                            let mut blk = [0.0f32; 256];
                            blk.copy_from_slice(&frow[ch * 256..(ch + 1) * 256]);
                            fwht_256_inplace(&mut blk);
                            w_rot_all[lr * k + ch * 256..lr * k + (ch + 1) * 256]
                                .copy_from_slice(&blk);
                        }
                    }
                    let d_exp = &w1_norm4[ge * k..(ge + 1) * k];
                    for ch in 0..n_chunks {
                        let mut d_ch = [0.0f32; 256];
                        d_ch.copy_from_slice(&d_exp[ch * 256..(ch + 1) * 256]);
                        let (l_mat, inv_diag) = build_hadamard_ldlq_factors_256(&d_ch, damp);
                        for lr in 0..rows_per_exp {
                            let local_row = le * rows_per_exp + lr;
                            let mut w_rot = [0.0f32; 256];
                            w_rot.copy_from_slice(
                                &w_rot_all[lr * k + ch * 256..lr * k + (ch + 1) * 256],
                            );
                            let sc = encode_chunk_absvq8d16_ldlq(
                                &w_rot,
                                &l_mat,
                                &inv_diag,
                                cb_ref,
                                &mut p_ch[local_row * row_bytes + ch * 48
                                    ..local_row * row_bytes + (ch + 1) * 48],
                            );
                            s_ch[local_row * n_chunks + ch] = sc;
                        }
                    }
                }
            });
        }
    });

    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    (payload, s_bytes)
}

/// Encodes one rotated 256-element chunk into `AbsVQ-4D-256` (`96B` payload + `f16` scale) using
/// Block-4 LDLQ (`GRID=9` + `H`-optimal `f16` scale) with precomputed lower Cholesky factors `(l_mat, inv_diag)`.
#[expect(
    clippy::too_many_lines,
    reason = "tight inner Block-4 LDLQ loop over fixed 64x4 Hadamard blocks"
)]
fn encode_chunk_absvq4d256_ldlq(
    w_rot: &[f32; 256],
    l_mat: &[f32],
    inv_diag: &[f32],
    cb: &AbsVq4dCodebook,
    out_96: &mut [u8],
) -> f16 {
    let mut wl = [0.0f32; 256];
    let mut sum_sq = 0.0f32;
    for r in 0..256 {
        let wr = w_rot[r];
        sum_sq += wr * wr;
        let l_row = &l_mat[(r * 256)..=(r * 256 + r)];
        for c in 0..=r {
            wl[c] += wr * l_row[c];
        }
    }
    let rms = (sum_sq / 256.0).sqrt().max(1e-8);

    let mut best_idxs = [0u8; 64];
    let mut best_sgns = [0u8; 32];
    let mut best_sc = f16::from_f32(rms);
    let mut best_err = f64::INFINITY;

    let mut cur_idxs = [0u8; 64];
    let mut cur_sgns = [0u8; 32];
    let mut c_signed = [0.0f32; 256];
    let mut r_acc = [0.0f32; 256];
    let mut cl = [0.0f32; 256];

    for &mult in &ABSVQ_SCALE_GRID9 {
        let s = f16::from_f32(rms * mult).to_f32();
        let inv_s = if s > 1e-12 { s.recip() } else { 0.0 };
        r_acc.fill(0.0);
        cur_sgns.fill(0);

        for j in (0..64).rev() {
            let c0 = j * 4;
            let mut w_tgt = [0.0f32; 4];
            if j < 63 {
                let inv_j = &inv_diag[j * 16..(j + 1) * 16];
                for k in 0..4 {
                    let mut corr = 0.0f32;
                    for a in k..4 {
                        corr += r_acc[c0 + a] * inv_j[a * 4 + k];
                    }
                    w_tgt[k] = w_rot[c0 + k] - corr;
                }
            } else {
                w_tgt.copy_from_slice(&w_rot[c0..c0 + 4]);
            }

            let mut u = [0.0f32; 4];
            let mut sgn4 = 0u8;
            for k in 0..4 {
                if w_tgt[k] < 0.0 {
                    sgn4 |= 1u8 << k;
                }
                u[k] = w_tgt[k].abs() * inv_s;
            }
            let idx_us = cb.nearest(&u);
            #[expect(clippy::cast_possible_truncation, reason = "codebook size is 256")]
            {
                cur_idxs[j] = idx_us as u8;
            }
            let lane = j >> 1;
            if (j & 1) == 0 {
                cur_sgns[lane] |= sgn4;
            } else {
                cur_sgns[lane] |= sgn4 << 4;
            }

            let proto = cb.centroids[idx_us];
            let mut e_j = [0.0f32; 4];
            for k in 0..4 {
                let cs = if (sgn4 & (1u8 << k)) != 0 {
                    -proto[k]
                } else {
                    proto[k]
                };
                c_signed[c0 + k] = cs;
                e_j[k] = cs * s - w_rot[c0 + k];
            }
            if j > 0 {
                for a in 0..4 {
                    let ea = e_j[a];
                    let l_row = &l_mat[(c0 + a) * 256..(c0 + a) * 256 + c0];
                    for col in 0..c0 {
                        r_acc[col] += ea * l_row[col];
                    }
                }
            }
        }

        cl.fill(0.0);
        for r in 0..256 {
            let cr = c_signed[r];
            let l_row = &l_mat[(r * 256)..=(r * 256 + r)];
            for c in 0..=r {
                cl[c] += cr * l_row[c];
            }
        }
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for c in 0..256 {
            num += f64::from(wl[c]) * f64::from(cl[c]);
            den += f64::from(cl[c]) * f64::from(cl[c]);
        }
        #[expect(clippy::cast_possible_truncation, reason = "optimal scale fits f32")]
        let opt_s = if den > 1e-12 { (num / den) as f32 } else { rms };
        let s_opt_h = f16::from_f32(opt_s);
        let s_opt = s_opt_h.to_f32();
        let mut err = 0.0f64;
        for c in 0..256 {
            let d = f64::from(cl[c] * s_opt - wl[c]);
            err += d * d;
        }
        if err < best_err {
            best_err = err;
            best_sc = s_opt_h;
            best_idxs = cur_idxs;
            best_sgns = cur_sgns;
        }
    }

    out_96[..64].copy_from_slice(&best_idxs);
    out_96[64..96].copy_from_slice(&best_sgns);
    best_sc
}

/// Encodes one rotated 256-element chunk into `AbsVQ-8D-256` (`32 x u16` payload + `f16` scale) using
/// Block-8 LDLQ (`GRID=9` + `H`-optimal `f16` scale) with precomputed lower Cholesky factors `(l_mat, inv_diag)`.
fn encode_chunk_absvq8d256_ldlq(
    w_rot: &[f32; 256],
    l_mat: &[f32],
    inv_diag: &[f32],
    cb: &AbsVqCodebook,
    out_u16: &mut [u16],
) -> f16 {
    let mut wl = [0.0f32; 256];
    let mut sum_sq = 0.0f32;
    for r in 0..256 {
        let wr = w_rot[r];
        sum_sq += wr * wr;
        let l_row = &l_mat[(r * 256)..=(r * 256 + r)];
        for c in 0..=r {
            wl[c] += wr * l_row[c];
        }
    }
    let rms = (sum_sq / 256.0).sqrt().max(1e-8);

    let mut best_codes = [0u16; 32];
    let mut best_sc = f16::from_f32(rms);
    let mut best_err = f64::INFINITY;

    let mut cur_codes = [0u16; 32];
    let mut c_signed = [0.0f32; 256];
    let mut r_acc = [0.0f32; 256];
    let mut cl = [0.0f32; 256];

    for &mult in &ABSVQ_SCALE_GRID9 {
        let s = f16::from_f32(rms * mult).to_f32();
        let inv_s = if s > 1e-12 { s.recip() } else { 0.0 };
        r_acc.fill(0.0);

        for j in (0..32).rev() {
            let c0 = j * 8;
            let mut w_tgt = [0.0f32; 8];
            if j < 31 {
                let inv_j = &inv_diag[j * 64..(j + 1) * 64];
                for k in 0..8 {
                    let mut corr = 0.0f32;
                    for a in k..8 {
                        corr += r_acc[c0 + a] * inv_j[a * 8 + k];
                    }
                    w_tgt[k] = w_rot[c0 + k] - corr;
                }
            } else {
                w_tgt.copy_from_slice(&w_rot[c0..c0 + 8]);
            }

            let mut u = [0.0f32; 8];
            for k in 0..8 {
                u[k] = w_tgt[k] * inv_s;
            }
            let (idx_u16, sgn) = cb.encode_vec8(&u);
            let idx = usize::from(idx_u16 & 0xff);
            cur_codes[j] = (idx_u16 & 0xff) | (u16::from(sgn) << 8);

            let proto = cb.vecs[idx];
            let mut e_j = [0.0f32; 8];
            for k in 0..8 {
                let cs = if (sgn & (1u8 << k)) != 0 {
                    -proto[k]
                } else {
                    proto[k]
                };
                c_signed[c0 + k] = cs;
                e_j[k] = cs * s - w_rot[c0 + k];
            }
            if j > 0 {
                for a in 0..8 {
                    let ea = e_j[a];
                    let l_row = &l_mat[(c0 + a) * 256..(c0 + a) * 256 + c0];
                    for col in 0..c0 {
                        r_acc[col] += ea * l_row[col];
                    }
                }
            }
        }

        cl.fill(0.0);
        for r in 0..256 {
            let cr = c_signed[r];
            let l_row = &l_mat[(r * 256)..=(r * 256 + r)];
            for c in 0..=r {
                cl[c] += cr * l_row[c];
            }
        }
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for c in 0..256 {
            num += f64::from(wl[c]) * f64::from(cl[c]);
            den += f64::from(cl[c]) * f64::from(cl[c]);
        }
        #[expect(clippy::cast_possible_truncation, reason = "optimal scale fits f32")]
        let opt_s = if den > 1e-12 { (num / den) as f32 } else { rms };
        let s_opt_h = f16::from_f32(opt_s);
        let s_opt = s_opt_h.to_f32();
        let mut err = 0.0f64;
        for c in 0..256 {
            let d = f64::from(cl[c] * s_opt - wl[c]);
            err += d * d;
        }
        if err < best_err {
            best_err = err;
            best_sc = s_opt_h;
            best_codes = cur_codes;
        }
    }

    out_u16.copy_from_slice(&best_codes);
    best_sc
}

/// Parallel CPU encoder converting an MXFP4 `W1` slab (`[n_rows, k]`) into `AbsVQ-4D-256 (g256)`
/// using shared chunk lower-Cholesky factors `(l_all, inv_all)` from `Sigma_lat`.
#[must_use]
pub fn quantize_mxfp4_slab_to_absvq4d256_ldlq(
    mxfp4_q: &[u8],
    mxfp4_s: &[u8],
    l_all: &[f32],
    inv_all: &[f32],
    n_rows: usize,
    k: usize,
) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(k % 256, 0);
    let n_chunks = k / 256;
    assert_eq!(l_all.len(), n_chunks * 65536);
    assert_eq!(inv_all.len(), n_chunks * 1024);
    let cb = AbsVq4dCodebook::from_u8_bytes(ABSVQ_4D256_CB);
    let row_bytes = n_chunks * 96;
    let mut payload = vec![0u8; n_rows * row_bytes];
    let mut scales = vec![f16::ZERO; n_rows * n_chunks];
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);
    let q_stride = k / 2;
    let s_stride = k / 32;

    std::thread::scope(|scope| {
        let mut p_rem = payload.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk_rows.min(n_rows - r0);
            let (p_ch, p_next) = p_rem.split_at_mut(take * row_bytes);
            let (s_ch, s_next) = s_rem.split_at_mut(take * n_chunks);
            p_rem = p_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            let cb_ref = &cb;
            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                for lr in 0..take {
                    let gr = start + lr;
                    dequant_mxfp4_row(
                        &mxfp4_q[gr * q_stride..(gr + 1) * q_stride],
                        &mxfp4_s[gr * s_stride..(gr + 1) * s_stride],
                        &mut frow,
                    );
                    for ch in 0..n_chunks {
                        let mut blk = [0.0f32; 256];
                        blk.copy_from_slice(&frow[ch * 256..(ch + 1) * 256]);
                        fwht_256_inplace(&mut blk);
                        let sc = encode_chunk_absvq4d256_ldlq(
                            &blk,
                            &l_all[ch * 65536..(ch + 1) * 65536],
                            &inv_all[ch * 1024..(ch + 1) * 1024],
                            cb_ref,
                            &mut p_ch[lr * row_bytes + ch * 96..lr * row_bytes + (ch + 1) * 96],
                        );
                        s_ch[lr * n_chunks + ch] = sc;
                    }
                }
            });
        }
    });

    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    (payload, s_bytes)
}

/// Parallel CPU encoder converting an MXFP4 `W1` slab (`[n_rows, k]`) into `AbsVQ-8D-256 (g256)`
/// using shared chunk lower-Cholesky factors `(l_all, inv_all)` from `Sigma_lat`.
#[must_use]
pub fn quantize_mxfp4_slab_to_absvq8d256_ldlq_shared(
    mxfp4_q: &[u8],
    mxfp4_s: &[u8],
    l_all: &[f32],
    inv_all: &[f32],
    n_rows: usize,
    k: usize,
) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(k % 256, 0);
    let n_chunks = k / 256;
    assert_eq!(l_all.len(), n_chunks * 65536);
    assert_eq!(inv_all.len(), n_chunks * 2048);
    let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_256_CB);
    let row_codes = k / 8;
    let mut codes = vec![0u16; n_rows * row_codes];
    let mut scales = vec![f16::ZERO; n_rows * n_chunks];
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);
    let q_stride = k / 2;
    let s_stride = k / 32;

    std::thread::scope(|scope| {
        let mut c_rem = codes.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk_rows.min(n_rows - r0);
            let (c_ch, c_next) = c_rem.split_at_mut(take * row_codes);
            let (s_ch, s_next) = s_rem.split_at_mut(take * n_chunks);
            c_rem = c_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            let cb_ref = &cb;
            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                for lr in 0..take {
                    let gr = start + lr;
                    dequant_mxfp4_row(
                        &mxfp4_q[gr * q_stride..(gr + 1) * q_stride],
                        &mxfp4_s[gr * s_stride..(gr + 1) * s_stride],
                        &mut frow,
                    );
                    for ch in 0..n_chunks {
                        let mut blk = [0.0f32; 256];
                        blk.copy_from_slice(&frow[ch * 256..(ch + 1) * 256]);
                        fwht_256_inplace(&mut blk);
                        let sc = encode_chunk_absvq8d256_ldlq(
                            &blk,
                            &l_all[ch * 65536..(ch + 1) * 65536],
                            &inv_all[ch * 2048..(ch + 1) * 2048],
                            cb_ref,
                            &mut c_ch[lr * row_codes + ch * 32..lr * row_codes + (ch + 1) * 32],
                        );
                        s_ch[lr * n_chunks + ch] = sc;
                    }
                }
            });
        }
    });

    let q_bytes: Vec<u8> = codes.iter().flat_map(|v| v.to_le_bytes()).collect();
    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    (q_bytes, s_bytes)
}

/// Parallel CPU encoder converting an MXFP4 `W2` expert slab (`[n_exp * rows_per_exp, k]`) into
/// `AbsVQ-8D-256 (g256)` using per-expert diagonal weights `d_weights` (`[n_exp * k]`) Block-8 LDLQ.
#[must_use]
pub fn quantize_mxfp4_slab_to_absvq8d256_ldlq_diag(
    w2_q: &[u8],
    w2_s: &[u8],
    d_weights: &[f32],
    n_exp: usize,
    rows_per_exp: usize,
    k: usize,
    damp: f32,
) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(k % 256, 0);
    assert_eq!(d_weights.len(), n_exp * k);
    let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_256_CB);
    let n_chunks = k / 256;
    let row_codes = k / 8;
    let n_rows = n_exp * rows_per_exp;
    let mut codes = vec![0u16; n_rows * row_codes];
    let mut scales = vec![f16::ZERO; n_rows * n_chunks];

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_exp.max(1));
    let chunk_exp = n_exp.div_ceil(n_threads);
    let q_stride = k / 2;
    let s_stride = k / 32;

    std::thread::scope(|scope| {
        let mut c_rem = codes.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut e0 = 0usize;
        while e0 < n_exp {
            let take_e = chunk_exp.min(n_exp - e0);
            let take_r = take_e * rows_per_exp;
            let (c_ch, c_next) = c_rem.split_at_mut(take_r * row_codes);
            let (s_ch, s_next) = s_rem.split_at_mut(take_r * n_chunks);
            c_rem = c_next;
            s_rem = s_next;
            let start_e = e0;
            e0 += take_e;
            let cb_ref = &cb;

            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                let mut w_rot_all = vec![0.0f32; rows_per_exp * k];
                for le in 0..take_e {
                    let ge = start_e + le;
                    let base_r = ge * rows_per_exp;
                    for lr in 0..rows_per_exp {
                        let gr = base_r + lr;
                        dequant_mxfp4_row(
                            &w2_q[gr * q_stride..(gr + 1) * q_stride],
                            &w2_s[gr * s_stride..(gr + 1) * s_stride],
                            &mut frow,
                        );
                        for ch in 0..n_chunks {
                            let mut blk = [0.0f32; 256];
                            blk.copy_from_slice(&frow[ch * 256..(ch + 1) * 256]);
                            fwht_256_inplace(&mut blk);
                            w_rot_all[lr * k + ch * 256..lr * k + (ch + 1) * 256]
                                .copy_from_slice(&blk);
                        }
                    }
                    let d_exp = &d_weights[ge * k..(ge + 1) * k];
                    for ch in 0..n_chunks {
                        let mut d_ch = [0.0f32; 256];
                        d_ch.copy_from_slice(&d_exp[ch * 256..(ch + 1) * 256]);
                        let (l_mat, inv_diag) = build_hadamard_ldlq_factors_256(&d_ch, damp);
                        for lr in 0..rows_per_exp {
                            let local_row = le * rows_per_exp + lr;
                            let mut w_rot = [0.0f32; 256];
                            w_rot.copy_from_slice(
                                &w_rot_all[lr * k + ch * 256..lr * k + (ch + 1) * 256],
                            );
                            let sc = encode_chunk_absvq8d256_ldlq(
                                &w_rot,
                                &l_mat,
                                &inv_diag,
                                cb_ref,
                                &mut c_ch[local_row * row_codes + ch * 32
                                    ..local_row * row_codes + (ch + 1) * 32],
                            );
                            s_ch[local_row * n_chunks + ch] = sc;
                        }
                    }
                }
            });
        }
    });

    let q_bytes: Vec<u8> = codes.iter().flat_map(|v| v.to_le_bytes()).collect();
    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    (q_bytes, s_bytes)
}

/// Parallel CPU encoder converting an MXFP4 `W1` slab (`[n_rows, k]`) into `AbsVQ-8D-16 (g256)`
/// using shared chunk lower-Cholesky factors `(l_all, inv_all)` from `Sigma_lat`.
#[must_use]
pub fn quantize_mxfp4_slab_to_absvq8d16_ldlq_shared(
    mxfp4_q: &[u8],
    mxfp4_s: &[u8],
    l_all: &[f32],
    inv_all: &[f32],
    n_rows: usize,
    k: usize,
) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(k % 256, 0);
    let n_chunks = k / 256;
    assert_eq!(l_all.len(), n_chunks * 65536);
    assert_eq!(inv_all.len(), n_chunks * 2048);
    let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_8D16_CB);
    let row_bytes = n_chunks * 48;
    let mut payload = vec![0u8; n_rows * row_bytes];
    let mut scales = vec![f16::ZERO; n_rows * n_chunks];
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);
    let q_stride = k / 2;
    let s_stride = k / 32;

    std::thread::scope(|scope| {
        let mut p_rem = payload.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk_rows.min(n_rows - r0);
            let (p_ch, p_next) = p_rem.split_at_mut(take * row_bytes);
            let (s_ch, s_next) = s_rem.split_at_mut(take * n_chunks);
            p_rem = p_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            let cb_ref = &cb;
            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                for lr in 0..take {
                    let gr = start + lr;
                    dequant_mxfp4_row(
                        &mxfp4_q[gr * q_stride..(gr + 1) * q_stride],
                        &mxfp4_s[gr * s_stride..(gr + 1) * s_stride],
                        &mut frow,
                    );
                    for ch in 0..n_chunks {
                        let mut blk = [0.0f32; 256];
                        blk.copy_from_slice(&frow[ch * 256..(ch + 1) * 256]);
                        fwht_256_inplace(&mut blk);
                        let sc = encode_chunk_absvq8d16_ldlq(
                            &blk,
                            &l_all[ch * 65536..(ch + 1) * 65536],
                            &inv_all[ch * 2048..(ch + 1) * 2048],
                            cb_ref,
                            &mut p_ch[lr * row_bytes + ch * 48..lr * row_bytes + (ch + 1) * 48],
                        );
                        s_ch[lr * n_chunks + ch] = sc;
                    }
                }
            });
        }
    });

    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    (payload, s_bytes)
}

/// Parallel CPU encoder converting an MXFP4 `W1` slab (`[n_rows, k]`) into `AbsVQ-4D-256 (g256)`
/// using full `[k, k]` cross-chunk lower-Cholesky factors `(l_full, inv_full)` from `Sigma_lat`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "tight cross-chunk Block-4 LDLQ loop over 256-element Hadamard chunks"
)]
pub fn quantize_mxfp4_slab_to_absvq4d256_ldlq_full(
    mxfp4_q: &[u8],
    mxfp4_s: &[u8],
    l_full: &[f32],
    inv_full: &[f32],
    n_rows: usize,
    k: usize,
) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(k % 256, 0);
    let n_chunks = k / 256;
    assert_eq!(l_full.len(), k * k);
    assert_eq!(inv_full.len(), (k / 4) * 16);
    let cb = AbsVq4dCodebook::from_u8_bytes(ABSVQ_4D256_CB);
    let row_bytes = n_chunks * 96;
    let mut payload = vec![0u8; n_rows * row_bytes];
    let mut scales = vec![f16::ZERO; n_rows * n_chunks];
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);
    let q_stride = k / 2;
    let s_stride = k / 32;

    std::thread::scope(|scope| {
        let mut p_rem = payload.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk_rows.min(n_rows - r0);
            let (p_ch, p_next) = p_rem.split_at_mut(take * row_bytes);
            let (s_ch, s_next) = s_rem.split_at_mut(take * n_chunks);
            p_rem = p_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            let cb_ref = &cb;
            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                let mut w_rot_all = vec![0.0f32; k];
                let mut r_cross = vec![0.0f32; k];
                let mut wl = [0.0f32; 256];
                let mut r_acc = [0.0f32; 256];
                let mut c_signed = [0.0f32; 256];
                let mut best_c_signed = [0.0f32; 256];
                let mut cl = [0.0f32; 256];

                for lr in 0..take {
                    let gr = start + lr;
                    dequant_mxfp4_row(
                        &mxfp4_q[gr * q_stride..(gr + 1) * q_stride],
                        &mxfp4_s[gr * s_stride..(gr + 1) * s_stride],
                        &mut frow,
                    );
                    for ch in 0..n_chunks {
                        let mut blk = [0.0f32; 256];
                        blk.copy_from_slice(&frow[ch * 256..(ch + 1) * 256]);
                        fwht_256_inplace(&mut blk);
                        w_rot_all[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
                    }
                    r_cross.fill(0.0);

                    for ch in (0..n_chunks).rev() {
                        let b0 = ch * 256;
                        let w_rot = &w_rot_all[b0..b0 + 256];
                        let rc = &r_cross[b0..b0 + 256];
                        let inv_ch = &inv_full[ch * 1024..(ch + 1) * 1024];

                        wl.fill(0.0);
                        let mut sum_sq = 0.0f32;
                        for r in 0..256 {
                            let wr = w_rot[r];
                            sum_sq += wr * wr;
                            let l_row = &l_full[(b0 + r) * k + b0..=(b0 + r) * k + b0 + r];
                            for c in 0..=r {
                                wl[c] += wr * l_row[c];
                            }
                        }
                        for c in 0..256 {
                            wl[c] -= rc[c];
                        }
                        let rms = (sum_sq / 256.0).sqrt().max(1e-8);

                        let mut best_idxs = [0u8; 64];
                        let mut best_sgns = [0u8; 32];
                        let mut best_sc = f16::from_f32(rms);
                        let mut best_err = f64::INFINITY;
                        let mut cur_idxs = [0u8; 64];
                        let mut cur_sgns = [0u8; 32];

                        for &mult in &ABSVQ_SCALE_GRID9 {
                            let s = f16::from_f32(rms * mult).to_f32();
                            let inv_s = if s > 1e-12 { s.recip() } else { 0.0 };
                            r_acc.copy_from_slice(rc);
                            cur_sgns.fill(0);

                            for j in (0..64).rev() {
                                let c0 = j * 4;
                                let inv_j = &inv_ch[j * 16..(j + 1) * 16];
                                let mut w_tgt = [0.0f32; 4];
                                for i in 0..4 {
                                    let mut corr = 0.0f32;
                                    for a in i..4 {
                                        corr += r_acc[c0 + a] * inv_j[a * 4 + i];
                                    }
                                    w_tgt[i] = w_rot[c0 + i] - corr;
                                }
                                let mut u = [0.0f32; 4];
                                let mut sgn4 = 0u8;
                                for i in 0..4 {
                                    if w_tgt[i] < 0.0 {
                                        sgn4 |= 1u8 << i;
                                    }
                                    u[i] = w_tgt[i].abs() * inv_s;
                                }
                                let idx_us = cb_ref.nearest(&u);
                                #[expect(clippy::cast_possible_truncation, reason = "idx < 256")]
                                {
                                    cur_idxs[j] = idx_us as u8;
                                }
                                let lane = j >> 1;
                                if (j & 1) == 0 {
                                    cur_sgns[lane] |= sgn4;
                                } else {
                                    cur_sgns[lane] |= sgn4 << 4;
                                }
                                let proto = cb_ref.centroids[idx_us];
                                let mut e_j = [0.0f32; 4];
                                for i in 0..4 {
                                    let cs = if (sgn4 & (1u8 << i)) != 0 {
                                        -proto[i]
                                    } else {
                                        proto[i]
                                    };
                                    c_signed[c0 + i] = cs;
                                    e_j[i] = cs * s - w_rot[c0 + i];
                                }
                                if j > 0 {
                                    for a in 0..4 {
                                        let ea = e_j[a];
                                        let l_row = &l_full
                                            [(b0 + c0 + a) * k + b0..(b0 + c0 + a) * k + b0 + c0];
                                        for col in 0..c0 {
                                            r_acc[col] += ea * l_row[col];
                                        }
                                    }
                                }
                            }

                            cl.fill(0.0);
                            for r in 0..256 {
                                let cr = c_signed[r];
                                let l_row = &l_full[(b0 + r) * k + b0..=(b0 + r) * k + b0 + r];
                                for c in 0..=r {
                                    cl[c] += cr * l_row[c];
                                }
                            }
                            let mut num = 0.0f64;
                            let mut den = 0.0f64;
                            for c in 0..256 {
                                num += f64::from(wl[c]) * f64::from(cl[c]);
                                den += f64::from(cl[c]) * f64::from(cl[c]);
                            }
                            #[expect(clippy::cast_possible_truncation, reason = "scale fits f32")]
                            let opt_s = if den > 1e-12 { (num / den) as f32 } else { rms };
                            let s_opt_h = f16::from_f32(opt_s);
                            let s_opt = s_opt_h.to_f32();
                            let mut err = 0.0f64;
                            for c in 0..256 {
                                let d = f64::from(cl[c] * s_opt - wl[c]);
                                err += d * d;
                            }
                            if err < best_err {
                                best_err = err;
                                best_sc = s_opt_h;
                                best_idxs = cur_idxs;
                                best_sgns = cur_sgns;
                                best_c_signed.copy_from_slice(&c_signed);
                            }
                        }

                        let out_96 =
                            &mut p_ch[lr * row_bytes + ch * 96..lr * row_bytes + (ch + 1) * 96];
                        out_96[..64].copy_from_slice(&best_idxs);
                        out_96[64..96].copy_from_slice(&best_sgns);
                        s_ch[lr * n_chunks + ch] = best_sc;

                        if ch > 0 {
                            let s_fin = best_sc.to_f32();
                            for r in 0..256 {
                                let er = best_c_signed[r] * s_fin - w_rot[r];
                                let l_off = &l_full[(b0 + r) * k..(b0 + r) * k + b0];
                                for col in 0..b0 {
                                    r_cross[col] += er * l_off[col];
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    (payload, s_bytes)
}

/// Parallel CPU encoder converting an MXFP4 `W1` slab (`[n_rows, k]`) into `AbsVQ-8D-256 (g256)`
/// using full `[k, k]` cross-chunk lower-Cholesky factors `(l_full, inv_full)` from `Sigma_lat`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "tight cross-chunk Block-8 LDLQ loop over 256-element Hadamard chunks"
)]
pub fn quantize_mxfp4_slab_to_absvq8d256_ldlq_full(
    mxfp4_q: &[u8],
    mxfp4_s: &[u8],
    l_full: &[f32],
    inv_full: &[f32],
    n_rows: usize,
    k: usize,
) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(k % 256, 0);
    let n_chunks = k / 256;
    assert_eq!(l_full.len(), k * k);
    assert_eq!(inv_full.len(), (k / 8) * 64);
    let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_256_CB);
    let row_codes = k / 8;
    let mut codes = vec![0u16; n_rows * row_codes];
    let mut scales = vec![f16::ZERO; n_rows * n_chunks];
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);
    let q_stride = k / 2;
    let s_stride = k / 32;

    std::thread::scope(|scope| {
        let mut c_rem = codes.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk_rows.min(n_rows - r0);
            let (c_ch, c_next) = c_rem.split_at_mut(take * row_codes);
            let (s_ch, s_next) = s_rem.split_at_mut(take * n_chunks);
            c_rem = c_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            let cb_ref = &cb;
            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                let mut w_rot_all = vec![0.0f32; k];
                let mut r_cross = vec![0.0f32; k];
                let mut wl = [0.0f32; 256];
                let mut r_acc = [0.0f32; 256];
                let mut c_signed = [0.0f32; 256];
                let mut best_c_signed = [0.0f32; 256];
                let mut cl = [0.0f32; 256];

                for lr in 0..take {
                    let gr = start + lr;
                    dequant_mxfp4_row(
                        &mxfp4_q[gr * q_stride..(gr + 1) * q_stride],
                        &mxfp4_s[gr * s_stride..(gr + 1) * s_stride],
                        &mut frow,
                    );
                    for ch in 0..n_chunks {
                        let mut blk = [0.0f32; 256];
                        blk.copy_from_slice(&frow[ch * 256..(ch + 1) * 256]);
                        fwht_256_inplace(&mut blk);
                        w_rot_all[ch * 256..(ch + 1) * 256].copy_from_slice(&blk);
                    }
                    r_cross.fill(0.0);

                    for ch in (0..n_chunks).rev() {
                        let b0 = ch * 256;
                        let w_rot = &w_rot_all[b0..b0 + 256];
                        let rc = &r_cross[b0..b0 + 256];
                        let inv_ch = &inv_full[ch * 2048..(ch + 1) * 2048];

                        wl.fill(0.0);
                        let mut sum_sq = 0.0f32;
                        for r in 0..256 {
                            let wr = w_rot[r];
                            sum_sq += wr * wr;
                            let l_row = &l_full[(b0 + r) * k + b0..=(b0 + r) * k + b0 + r];
                            for c in 0..=r {
                                wl[c] += wr * l_row[c];
                            }
                        }
                        for c in 0..256 {
                            wl[c] -= rc[c];
                        }
                        let rms = (sum_sq / 256.0).sqrt().max(1e-8);

                        let mut best_codes = [0u16; 32];
                        let mut best_sc = f16::from_f32(rms);
                        let mut best_err = f64::INFINITY;
                        let mut cur_codes = [0u16; 32];

                        for &mult in &ABSVQ_SCALE_GRID9 {
                            let s = f16::from_f32(rms * mult).to_f32();
                            let inv_s = if s > 1e-12 { s.recip() } else { 0.0 };
                            r_acc.copy_from_slice(rc);

                            for j in (0..32).rev() {
                                let c0 = j * 8;
                                let inv_j = &inv_ch[j * 64..(j + 1) * 64];
                                let mut w_tgt = [0.0f32; 8];
                                for i in 0..8 {
                                    let mut corr = 0.0f32;
                                    for a in i..8 {
                                        corr += r_acc[c0 + a] * inv_j[a * 8 + i];
                                    }
                                    w_tgt[i] = w_rot[c0 + i] - corr;
                                }
                                let mut u = [0.0f32; 8];
                                for i in 0..8 {
                                    u[i] = w_tgt[i] * inv_s;
                                }
                                let (idx_u16, sgn) = cb_ref.encode_vec8(&u);
                                let idx = usize::from(idx_u16 & 0xff);
                                cur_codes[j] = (idx_u16 & 0xff) | (u16::from(sgn) << 8);
                                let proto = cb_ref.vecs[idx];
                                let mut e_j = [0.0f32; 8];
                                for i in 0..8 {
                                    let cs = if (sgn & (1u8 << i)) != 0 {
                                        -proto[i]
                                    } else {
                                        proto[i]
                                    };
                                    c_signed[c0 + i] = cs;
                                    e_j[i] = cs * s - w_rot[c0 + i];
                                }
                                if j > 0 {
                                    for a in 0..8 {
                                        let ea = e_j[a];
                                        let l_row = &l_full
                                            [(b0 + c0 + a) * k + b0..(b0 + c0 + a) * k + b0 + c0];
                                        for col in 0..c0 {
                                            r_acc[col] += ea * l_row[col];
                                        }
                                    }
                                }
                            }

                            cl.fill(0.0);
                            for r in 0..256 {
                                let cr = c_signed[r];
                                let l_row = &l_full[(b0 + r) * k + b0..=(b0 + r) * k + b0 + r];
                                for c in 0..=r {
                                    cl[c] += cr * l_row[c];
                                }
                            }
                            let mut num = 0.0f64;
                            let mut den = 0.0f64;
                            for c in 0..256 {
                                num += f64::from(wl[c]) * f64::from(cl[c]);
                                den += f64::from(cl[c]) * f64::from(cl[c]);
                            }
                            #[expect(clippy::cast_possible_truncation, reason = "scale fits f32")]
                            let opt_s = if den > 1e-12 { (num / den) as f32 } else { rms };
                            let s_opt_h = f16::from_f32(opt_s);
                            let s_opt = s_opt_h.to_f32();
                            let mut err = 0.0f64;
                            for c in 0..256 {
                                let d = f64::from(cl[c] * s_opt - wl[c]);
                                err += d * d;
                            }
                            if err < best_err {
                                best_err = err;
                                best_sc = s_opt_h;
                                best_codes = cur_codes;
                                best_c_signed.copy_from_slice(&c_signed);
                            }
                        }

                        c_ch[lr * row_codes + ch * 32..lr * row_codes + (ch + 1) * 32]
                            .copy_from_slice(&best_codes);
                        s_ch[lr * n_chunks + ch] = best_sc;

                        if ch > 0 {
                            let s_fin = best_sc.to_f32();
                            for r in 0..256 {
                                let er = best_c_signed[r] * s_fin - w_rot[r];
                                let l_off = &l_full[(b0 + r) * k..(b0 + r) * k + b0];
                                for col in 0..b0 {
                                    r_cross[col] += er * l_off[col];
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    let q_bytes: Vec<u8> = codes.iter().flat_map(|v| v.to_le_bytes()).collect();
    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    (q_bytes, s_bytes)
}

/// Offline calibration collector for shared MoE latent input covariance `(mu_lat, Sigma_lat)`
/// (`h_lat = down_proj(rmsnorm(h))`, shape `[m, dim]`, shared across all routed experts).
///
/// Activated only when `SIPHON_CALIB_LAT_OUT` is set; writes `[n_moe, dim]` `sum_h` and
/// `[n_moe, dim, dim]` `sum_hh` as f32 on drop.
pub struct LatentCovCollector {
    out_path: std::path::PathBuf,
    block_to_moe: Vec<Option<usize>>,
    moe_blocks: Vec<u32>,
    dim: usize,
    counts: Vec<u64>,
    sum_h: Vec<f64>,
    sum_hh: Vec<f64>,
    row_f32: Vec<f32>,
    dump_dir: Option<std::path::PathBuf>,
    dump_max_toks: u64,
    dump_counts: Vec<u64>,
    dump_h_files: Vec<Option<std::io::BufWriter<std::fs::File>>>,
    dump_id_files: Vec<Option<std::io::BufWriter<std::fs::File>>>,
}

impl LatentCovCollector {
    /// Constructs a collector from `SIPHON_CALIB_LAT_OUT` if set and non-empty.
    #[must_use]
    pub fn from_env(num_blocks: usize, moe_block_indices: &[usize], dim: usize) -> Option<Self> {
        let out_path = std::env::var_os("SIPHON_CALIB_LAT_OUT")?;
        if out_path.is_empty() {
            return None;
        }
        let mut block_to_moe = vec![None; num_blocks];
        let mut moe_blocks = Vec::with_capacity(moe_block_indices.len());
        for &b in moe_block_indices {
            if b < num_blocks {
                block_to_moe[b] = Some(moe_blocks.len());
                #[expect(clippy::cast_possible_truncation, reason = "block index < 64")]
                moe_blocks.push(b as u32);
            }
        }
        let n_moe = moe_blocks.len();
        let dump_dir = std::env::var_os("SIPHON_DUMP_ROUTED_LAT_DIR")
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from);
        let dump_max_toks = std::env::var("SIPHON_DUMP_ROUTED_MAX_TOKS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(32_768);
        let mut dump_h_files = Vec::with_capacity(n_moe);
        let mut dump_id_files = Vec::with_capacity(n_moe);
        if let Some(ref dir) = dump_dir {
            let _ = std::fs::create_dir_all(dir);
            for &b in &moe_blocks {
                let hf = std::fs::File::create(dir.join(format!("blk_{b:02}.h_bf16")))
                    .ok()
                    .map(|f| std::io::BufWriter::with_capacity(1 << 20, f));
                let idf = std::fs::File::create(dir.join(format!("blk_{b:02}.ids_u16")))
                    .ok()
                    .map(|f| std::io::BufWriter::with_capacity(256 << 10, f));
                dump_h_files.push(hf);
                dump_id_files.push(idf);
            }
        } else {
            for _ in 0..n_moe {
                dump_h_files.push(None);
                dump_id_files.push(None);
            }
        }
        Some(Self {
            out_path: std::path::PathBuf::from(out_path),
            block_to_moe,
            moe_blocks,
            dim,
            counts: vec![0u64; n_moe],
            sum_h: vec![0.0f64; n_moe * dim],
            sum_hh: vec![0.0f64; n_moe * dim * dim],
            row_f32: vec![0.0f32; dim],
            dump_dir,
            dump_max_toks,
            dump_counts: vec![0u64; n_moe],
            dump_h_files,
            dump_id_files,
        })
    }

    /// Returns `true` if `block_idx` is a tracked MoE block.
    #[must_use]
    pub fn tracks_block(&self, block_idx: usize) -> bool {
        self.block_to_moe
            .get(block_idx)
            .copied()
            .flatten()
            .is_some()
    }

    /// Accumulates `m` BF16 latent vectors (`m * dim * 2` raw LE bytes) for decoder block `block_idx`,
    /// and optionally streams `(h_lat, topk_ids)` when `SIPHON_DUMP_ROUTED_LAT_DIR` is set.
    pub fn record_bf16_bytes_with_routing(
        &mut self,
        block_idx: usize,
        m: usize,
        raw_bytes: &[u8],
        topk_ids_u32_bytes: Option<(&[u8], usize)>,
    ) {
        self.record_bf16_bytes(block_idx, m, raw_bytes);
        if self.dump_dir.is_none() {
            return;
        }
        let Some(moe_idx) = self.block_to_moe.get(block_idx).copied().flatten() else {
            return;
        };
        let rem = self.dump_max_toks.saturating_sub(self.dump_counts[moe_idx]);
        if rem == 0 {
            return;
        }
        #[expect(clippy::cast_possible_truncation, reason = "rem bounded by m")]
        let take = m.min(rem as usize);
        self.dump_counts[moe_idx] += take as u64;
        if let Some(ref mut hf) = self.dump_h_files[moe_idx] {
            use std::io::Write as _;
            let _ = hf.write_all(&raw_bytes[..take * self.dim * 2]);
        }
        if let (Some(idf), Some((id_bytes, topk))) =
            (&mut self.dump_id_files[moe_idx], topk_ids_u32_bytes)
        {
            use std::io::Write as _;
            let n_ids = take * topk;
            for &chunk in id_bytes[..n_ids * 4].as_chunks::<4>().0 {
                let id_u32 = u32::from_le_bytes(chunk);
                #[expect(clippy::cast_possible_truncation, reason = "expert id < 65536")]
                let id_u16 = id_u32 as u16;
                let _ = idf.write_all(&id_u16.to_le_bytes());
            }
        }
    }

    /// Accumulates `m` BF16 latent vectors (`m * dim * 2` raw LE bytes) for decoder block `block_idx`.
    pub fn record_bf16_bytes(&mut self, block_idx: usize, m: usize, raw_bytes: &[u8]) {
        let Some(moe_idx) = self.block_to_moe.get(block_idx).copied().flatten() else {
            return;
        };
        let d = self.dim;
        self.counts[moe_idx] += m as u64;
        let sh = &mut self.sum_h[moe_idx * d..(moe_idx + 1) * d];
        let shh = &mut self.sum_hh[moe_idx * d * d..(moe_idx + 1) * d * d];
        for tok in 0..m {
            let raw = &raw_bytes[tok * d * 2..(tok + 1) * d * 2];
            for (c, &pair) in raw.as_chunks::<2>().0.iter().enumerate() {
                let v = bf16::from_le_bytes(pair).to_f32();
                self.row_f32[c] = v;
                sh[c] += f64::from(v);
            }
            for i in 0..d {
                let vi = f64::from(self.row_f32[i]);
                let row_dst = &mut shh[i * d..(i + 1) * d];
                for j in i..d {
                    row_dst[j] += vi * f64::from(self.row_f32[j]);
                }
            }
        }
    }
}

impl Drop for LatentCovCollector {
    fn drop(&mut self) {
        use std::io::Write as _;
        let Ok(file) = std::fs::File::create(&self.out_path) else {
            return;
        };
        let mut w = std::io::BufWriter::with_capacity(8 * 1024 * 1024, file);
        let d = self.dim;
        #[expect(clippy::cast_possible_truncation, reason = "dimensions fit in u32")]
        let hdr = [self.moe_blocks.len() as u32, d as u32];
        for v in hdr {
            let _ = w.write_all(&v.to_le_bytes());
        }
        for &b in &self.moe_blocks {
            let _ = w.write_all(&b.to_le_bytes());
        }
        for &c in &self.counts {
            let _ = w.write_all(&c.to_le_bytes());
        }
        for &v in &self.sum_h {
            #[expect(clippy::cast_possible_truncation, reason = "mean stats fit f32")]
            let vf = v as f32;
            let _ = w.write_all(&vf.to_le_bytes());
        }
        for l in 0..self.moe_blocks.len() {
            let base = l * d * d;
            for i in 0..d {
                for j in 0..i {
                    self.sum_hh[base + i * d + j] = self.sum_hh[base + j * d + i];
                }
            }
        }
        for &v in &self.sum_hh {
            #[expect(clippy::cast_possible_truncation, reason = "cov stats fit f32")]
            let vf = v as f32;
            let _ = w.write_all(&vf.to_le_bytes());
        }
        let _ = w.flush();
        eprintln!(
            "[calib-lat] wrote {} ({} layers, {} tokens/layer)",
            self.out_path.display(),
            self.moe_blocks.len(),
            self.counts.first().copied().unwrap_or(0)
        );
    }
}

/// Converts an MXFP4 expert slab (`[n_rows, k]`) into the target [`MoeMatrixFormat`], returning
/// `(payload_bytes, scale_bytes, global_scale)`.
#[must_use]
pub fn quantize_mxfp4_slab(
    mxfp4_q: &[u8],
    mxfp4_s: &[u8],
    n_rows: usize,
    k: usize,
    fmt: MoeMatrixFormat,
    group_shift: u32,
) -> (Vec<u8>, Vec<u8>, f32) {
    match fmt {
        MoeMatrixFormat::Mxfp4 => (mxfp4_q.to_vec(), mxfp4_s.to_vec(), 1.0),
        MoeMatrixFormat::Nvfp4 => repack_mxfp4_to_nvfp4(mxfp4_q, mxfp4_s, n_rows, k),
        MoeMatrixFormat::AbsVq4d256 => {
            let (q, s) =
                quantize_mxfp4_slab_to_absvq4d256(mxfp4_q, mxfp4_s, n_rows, k, group_shift);
            (q, s, 1.0)
        }
        MoeMatrixFormat::AbsVq8d256 => {
            let (q, s) = quantize_mxfp4_slab_to_absvq256(mxfp4_q, mxfp4_s, n_rows, k, group_shift);
            (q, s, 1.0)
        }
        MoeMatrixFormat::AbsVq8d16 => {
            let (q, s) = quantize_mxfp4_slab_to_absvq8d16(mxfp4_q, mxfp4_s, n_rows, k, group_shift);
            (q, s, 1.0)
        }
        MoeMatrixFormat::AbsVq4096 => {
            let (q, s) = quantize_mxfp4_slab_to_absvq4096(mxfp4_q, mxfp4_s, n_rows, k, group_shift);
            (q, s, 1.0)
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
            let k_bits = fmt.qtip_v2_k_bits().expect("qtip_v2_k_bits");
            let (q, s) = crate::qtip::quantize_mxfp4_slab_to_qtip_v2(
                k_bits,
                mxfp4_q,
                mxfp4_s,
                n_rows,
                k,
                group_shift,
            );
            (q, s, 1.0)
        }
    }
}

/// Parallel CPU encoder converting a contiguous ModelOpt NVFP4 expert slab (`[n_rows, k]`)
/// with per-expert `weight_scale_2` (`per_expert_gs2`) into `AbsVQ-4D-256` (`96B / 256w`
/// payload bytes + `f16` LE scale bytes, `3.0625 bpw` at `group_shift = 8`, `GRID=9, CD=2`).
#[must_use]
pub fn quantize_nvfp4_slab_to_absvq4d256(
    nvfp4_q: &[u8],
    nvfp4_s: &[u8],
    per_expert_gs2: &[f32],
    n_rows: usize,
    k: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u8>) {
    assert!(
        !per_expert_gs2.is_empty(),
        "per_expert_gs2 must not be empty"
    );
    assert_eq!(
        n_rows % per_expert_gs2.len(),
        0,
        "n_rows ({n_rows}) must be divisible by per_expert_gs2.len() ({})",
        per_expert_gs2.len()
    );
    assert_eq!(k % 256, 0, "k ({k}) must be a multiple of 256");

    let rows_per_expert = n_rows / per_expert_gs2.len();
    let cb = AbsVq4dCodebook::from_u8_bytes(ABSVQ_4D256_CB);
    let row_bytes = (k / 256) * 96;
    let row_scales = k >> group_shift;
    let mut payload = vec![0u8; n_rows * row_bytes];
    let mut scales = vec![f16::ZERO; n_rows * row_scales];

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);
    let nvfp4_q_stride = k / 2;
    let nvfp4_scale_stride = k / 16;

    std::thread::scope(|scope| {
        let mut p_rem = payload.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk_rows.min(n_rows - r0);
            let (p_ch, p_next) = p_rem.split_at_mut(take * row_bytes);
            let (s_ch, s_next) = s_rem.split_at_mut(take * row_scales);
            p_rem = p_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            let cb_ref = &cb;

            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                for lr in 0..take {
                    let gr = start + lr;
                    let gs2 = per_expert_gs2[gr / rows_per_expert];
                    dequant_nvfp4_row(
                        &nvfp4_q[gr * nvfp4_q_stride..(gr + 1) * nvfp4_q_stride],
                        &nvfp4_s[gr * nvfp4_scale_stride..(gr + 1) * nvfp4_scale_stride],
                        gs2,
                        &mut frow,
                    );
                    encode_row_absvq4d256(
                        &frow,
                        cb_ref,
                        group_shift,
                        &mut p_ch[lr * row_bytes..(lr + 1) * row_bytes],
                        &mut s_ch[lr * row_scales..(lr + 1) * row_scales],
                    );
                }
            });
        }
    });

    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    (payload, s_bytes)
}

/// Parallel CPU encoder converting a contiguous ModelOpt NVFP4 expert slab (`[n_rows, k]`)
/// with per-expert `weight_scale_2` (`per_expert_gs2`) into `AbsVQ-8D-4096` (`80B / 256w`
/// payload bytes + `f16` LE scale bytes, `2.5625 bpw` at `group_shift = 8`, `GRID=9, CD=2`).
#[must_use]
pub fn quantize_nvfp4_slab_to_absvq4096(
    nvfp4_q: &[u8],
    nvfp4_s: &[u8],
    per_expert_gs2: &[f32],
    n_rows: usize,
    k: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u8>) {
    assert!(
        !per_expert_gs2.is_empty(),
        "per_expert_gs2 must not be empty"
    );
    assert_eq!(
        n_rows % per_expert_gs2.len(),
        0,
        "n_rows ({n_rows}) must be divisible by per_expert_gs2.len() ({})",
        per_expert_gs2.len()
    );
    assert_eq!(k % 256, 0, "k ({k}) must be a multiple of 256");

    let rows_per_expert = n_rows / per_expert_gs2.len();
    let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_4096_CB);
    let row_bytes = (k / 256) * 80;
    let row_scales = k >> group_shift;
    let mut payload = vec![0u8; n_rows * row_bytes];
    let mut scales = vec![f16::ZERO; n_rows * row_scales];

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);
    let nvfp4_q_stride = k / 2;
    let nvfp4_scale_stride = k / 16;

    std::thread::scope(|scope| {
        let mut p_rem = payload.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk_rows.min(n_rows - r0);
            let (p_ch, p_next) = p_rem.split_at_mut(take * row_bytes);
            let (s_ch, s_next) = s_rem.split_at_mut(take * row_scales);
            p_rem = p_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            let cb_ref = &cb;

            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                for lr in 0..take {
                    let gr = start + lr;
                    let gs2 = per_expert_gs2[gr / rows_per_expert];
                    dequant_nvfp4_row(
                        &nvfp4_q[gr * nvfp4_q_stride..(gr + 1) * nvfp4_q_stride],
                        &nvfp4_s[gr * nvfp4_scale_stride..(gr + 1) * nvfp4_scale_stride],
                        gs2,
                        &mut frow,
                    );
                    encode_row_absvq4096_grid9_cd2(
                        &frow,
                        cb_ref,
                        group_shift,
                        &mut p_ch[lr * row_bytes..(lr + 1) * row_bytes],
                        &mut s_ch[lr * row_scales..(lr + 1) * row_scales],
                    );
                }
            });
        }
    });

    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    (payload, s_bytes)
}

/// Parallel CPU encoder converting a contiguous ModelOpt NVFP4 expert slab (`[n_rows, k]`)
/// with per-expert `weight_scale_2` (`per_expert_gs2`) into `AbsVQ-8D-256` (`64B / 256w`
/// packed `[idx: u8, sgn: u8]` bytes + `f16` LE scale bytes, `2.0625 bpw` at `group_shift = 8`,
/// `GRID=9, CD=2`).
#[must_use]
pub fn quantize_nvfp4_slab_to_absvq8d256(
    nvfp4_q: &[u8],
    nvfp4_s: &[u8],
    per_expert_gs2: &[f32],
    n_rows: usize,
    k: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u8>) {
    assert!(
        !per_expert_gs2.is_empty(),
        "per_expert_gs2 must not be empty"
    );
    assert_eq!(
        n_rows % per_expert_gs2.len(),
        0,
        "n_rows ({n_rows}) must be divisible by per_expert_gs2.len() ({})",
        per_expert_gs2.len()
    );
    assert_eq!(k % 256, 0, "k ({k}) must be a multiple of 256");

    let rows_per_expert = n_rows / per_expert_gs2.len();
    let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_8D256_CB);
    let row_codes = k / 8;
    let row_scales = k >> group_shift;
    let mut codes = vec![0u16; n_rows * row_codes];
    let mut scales = vec![f16::ZERO; n_rows * row_scales];

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);
    let nvfp4_q_stride = k / 2;
    let nvfp4_scale_stride = k / 16;

    std::thread::scope(|scope| {
        let mut c_rem = codes.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk_rows.min(n_rows - r0);
            let (c_ch, c_next) = c_rem.split_at_mut(take * row_codes);
            let (s_ch, s_next) = s_rem.split_at_mut(take * row_scales);
            c_rem = c_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            let cb_ref = &cb;

            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                for lr in 0..take {
                    let gr = start + lr;
                    let gs2 = per_expert_gs2[gr / rows_per_expert];
                    dequant_nvfp4_row(
                        &nvfp4_q[gr * nvfp4_q_stride..(gr + 1) * nvfp4_q_stride],
                        &nvfp4_s[gr * nvfp4_scale_stride..(gr + 1) * nvfp4_scale_stride],
                        gs2,
                        &mut frow,
                    );
                    encode_row_absvq256(
                        &frow,
                        cb_ref,
                        group_shift,
                        &mut c_ch[lr * row_codes..(lr + 1) * row_codes],
                        &mut s_ch[lr * row_scales..(lr + 1) * row_scales],
                    );
                }
            });
        }
    });

    let q_bytes: Vec<u8> = codes.iter().flat_map(|v| v.to_le_bytes()).collect();
    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    (q_bytes, s_bytes)
}

/// Parallel CPU encoder converting a contiguous ModelOpt NVFP4 expert slab (`[n_rows, k]`)
/// with per-expert `weight_scale_2` (`per_expert_gs2`) into `AbsVQ-8D-16` (`48B / 256w`
/// payload bytes: `16B` nibbles + `32B` signs + `f16` LE scale bytes, `1.5625 bpw` at
/// `group_shift = 8`, `GRID=9, CD=2`).
#[must_use]
pub fn quantize_nvfp4_slab_to_absvq8d16(
    nvfp4_q: &[u8],
    nvfp4_s: &[u8],
    per_expert_gs2: &[f32],
    n_rows: usize,
    k: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u8>) {
    assert!(
        !per_expert_gs2.is_empty(),
        "per_expert_gs2 must not be empty"
    );
    assert_eq!(
        n_rows % per_expert_gs2.len(),
        0,
        "n_rows ({n_rows}) must be divisible by per_expert_gs2.len() ({})",
        per_expert_gs2.len()
    );
    assert_eq!(k % 256, 0, "k ({k}) must be a multiple of 256");

    let rows_per_expert = n_rows / per_expert_gs2.len();
    let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_8D16_CB);
    let row_bytes = (k / 256) * 48;
    let row_scales = k >> group_shift;
    let mut payload = vec![0u8; n_rows * row_bytes];
    let mut scales = vec![f16::ZERO; n_rows * row_scales];

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);
    let nvfp4_q_stride = k / 2;
    let nvfp4_scale_stride = k / 16;

    std::thread::scope(|scope| {
        let mut p_rem = payload.as_mut_slice();
        let mut s_rem = scales.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk_rows.min(n_rows - r0);
            let (p_ch, p_next) = p_rem.split_at_mut(take * row_bytes);
            let (s_ch, s_next) = s_rem.split_at_mut(take * row_scales);
            p_rem = p_next;
            s_rem = s_next;
            let start = r0;
            r0 += take;
            let cb_ref = &cb;

            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                for lr in 0..take {
                    let gr = start + lr;
                    let gs2 = per_expert_gs2[gr / rows_per_expert];
                    dequant_nvfp4_row(
                        &nvfp4_q[gr * nvfp4_q_stride..(gr + 1) * nvfp4_q_stride],
                        &nvfp4_s[gr * nvfp4_scale_stride..(gr + 1) * nvfp4_scale_stride],
                        gs2,
                        &mut frow,
                    );
                    encode_row_absvq8d16(
                        &frow,
                        cb_ref,
                        group_shift,
                        &mut p_ch[lr * row_bytes..(lr + 1) * row_bytes],
                        &mut s_ch[lr * row_scales..(lr + 1) * row_scales],
                    );
                }
            });
        }
    });

    let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    (payload, s_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[expect(
        clippy::similar_names,
        clippy::too_many_lines,
        reason = "parallel quantization codec test variables (cb4d/cb16, dq4d/dq16, snr4d/snr16)"
    )]
    fn fwht_256_is_involutory_and_absvq_roundtrips_high_sqnr() {
        let mut x = [0.0f32; 256];
        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        for v in &mut x {
            // Deterministic Irwin-Hall ~N(0, 1) pseudo-Gaussian vector (matching LLM weight stats).
            let mut sum = 0.0f32;
            for _ in 0..12 {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                #[expect(clippy::cast_precision_loss, reason = "test PRNG")]
                let u = ((st >> 40) as f32) * (1.0 / 16_777_216.0);
                sum += u;
            }
            *v = sum - 6.0;
        }
        let orig = x;
        fwht_256_inplace(&mut x);
        fwht_256_inplace(&mut x);
        let max_err = orig
            .iter()
            .zip(x.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "fwht involution err {max_err}");

        let cb256 = AbsVqCodebook::from_u8_bytes(ABSVQ_256_CB);
        let mut codes256 = vec![0u16; 32];
        let mut s256 = vec![f16::ZERO; 2];
        encode_row_absvq256(&orig, &cb256, 7, &mut codes256, &mut s256);
        let dq256 = dequant_row_absvq256(&codes256, &s256, ABSVQ_256_CB, 7);
        let sig: f32 = orig.iter().map(|v| v * v).sum();
        let nse256: f32 = orig.iter().zip(&dq256).map(|(a, b)| (a - b).powi(2)).sum();
        let snr256 = 10.0 * (sig / nse256).log10();
        assert!(snr256 > 8.5, "AbsVQ-256 SQNR too low: {snr256:.2} dB");

        let cb4096 = AbsVqCodebook::from_u8_bytes(ABSVQ_4096_CB);
        let mut p4096 = vec![0u8; 80];
        let mut s4096 = vec![f16::ZERO; 2];
        encode_row_absvq4096(&orig, &cb4096, 7, &mut p4096, &mut s4096);
        let dq4096 = dequant_row_absvq4096(&p4096, &s4096, ABSVQ_4096_CB, 7);
        let nse4096: f32 = orig.iter().zip(&dq4096).map(|(a, b)| (a - b).powi(2)).sum();
        let snr4096 = 10.0 * (sig / nse4096).log10();
        assert!(
            snr4096 > snr256 + 1.5,
            "AbsVQ-4096 ({snr4096:.2} dB) should beat AbsVQ-256 ({snr256:.2} dB)"
        );

        let cb4d = AbsVq4dCodebook::from_u8_bytes(ABSVQ_4D256_CB);
        let mut p4d = vec![0u8; 96];
        let mut s4d = vec![f16::ZERO; 1];
        encode_row_absvq4d256(&orig, &cb4d, 8, &mut p4d, &mut s4d);
        let dq4d = dequant_row_absvq4d256(&p4d, &s4d, ABSVQ_4D256_CB, 8);
        let nse4d: f32 = orig.iter().zip(&dq4d).map(|(a, b)| (a - b).powi(2)).sum();
        let snr4d = 10.0 * (sig / nse4d).log10();
        assert!(snr4d > 14.0, "AbsVQ-4D-256 SQNR too low: {snr4d:.2} dB");

        let cb16 = AbsVqCodebook::from_u8_bytes(ABSVQ_8D16_CB);
        let mut p16 = vec![0u8; 48];
        let mut s16 = vec![f16::ZERO; 1];
        encode_row_absvq8d16(&orig, &cb16, 8, &mut p16, &mut s16);
        let dq16 = dequant_row_absvq8d16(&p16, &s16, ABSVQ_8D16_CB, 8);
        let nse16: f32 = orig.iter().zip(&dq16).map(|(a, b)| (a - b).powi(2)).sum();
        let snr16 = 10.0 * (sig / nse16).log10();
        assert!(snr16 > 6.0, "AbsVQ-8D-16 SQNR too low: {snr16:.2} dB");

        // Exact MXFP4 -> NVFP4 repack across all 18 powers of 2
        let mxfp4_q = vec![0x35u8; 18 * 16];
        let mxfp4_s: Vec<u8> = (108u8..=125u8).collect();
        let (nv_q, nv_s, gscale) = repack_mxfp4_to_nvfp4(&mxfp4_q, &mxfp4_s, 1, 18 * 32);
        assert_eq!(nv_q, mxfp4_q);
        for (i, &se) in mxfp4_s.iter().enumerate() {
            let expected = f32::from_bits(u32::from(se) << 23);
            let e4 = nv_s[2 * i];
            assert_eq!(e4, nv_s[2 * i + 1]);
            let exp4 = (e4 >> 3) & 0x0f;
            let mant = e4 & 0x07;
            let e4_val = if exp4 == 0 {
                f32::from(mant) * 0.001_953_125
            } else {
                f32::from_bits(((u32::from(exp4) + 120) << 23) | (u32::from(mant) << 20))
            };
            assert!(
                (e4_val * gscale - expected).abs() <= expected * 1e-6,
                "NVFP4 repack mismatch at se={se}: got {} vs {expected}",
                e4_val * gscale
            );
        }

        // Verify calibration-free Hadamard Block-8 LDLQ improves H-weighted SQNR by > +1.5 dB
        // (using a non-power-of-2 sparse pattern so H_256 diag(d) H_256 has strong cross-block coupling).
        let mut d_aniso = [0.05f32; 256];
        for (i, slot) in d_aniso.iter_mut().enumerate() {
            if (i * 37 + 11) % 5 == 0 {
                *slot = 10.0;
            }
        }
        let (l_mat, inv_diag) = build_hadamard_ldlq_factors_256(&d_aniso, ABSVQ_LDLQ_DAMP);
        let mut orig_rot = orig;
        fwht_256_inplace(&mut orig_rot);
        let mut p16_ldlq = vec![0u8; 48];
        let s16_ldlq = [encode_chunk_absvq8d16_ldlq(
            &orig_rot,
            &l_mat,
            &inv_diag,
            &cb16,
            &mut p16_ldlq,
        )];
        let dq16_ldlq = dequant_row_absvq8d16(&p16_ldlq, &s16_ldlq, ABSVQ_8D16_CB, 8);
        let sig_h: f32 = orig.iter().zip(&d_aniso).map(|(a, d)| a * a * d).sum();
        let nse_base_h: f32 = orig
            .iter()
            .zip(&dq16)
            .zip(&d_aniso)
            .map(|((a, b), d)| (a - b).powi(2) * d)
            .sum();
        let nse_ldlq_h: f32 = orig
            .iter()
            .zip(&dq16_ldlq)
            .zip(&d_aniso)
            .map(|((a, b), d)| (a - b).powi(2) * d)
            .sum();
        let snr_base_h = 10.0 * (sig_h / nse_base_h).log10();
        let snr_ldlq_h = 10.0 * (sig_h / nse_ldlq_h).log10();
        assert!(
            snr_ldlq_h > snr_base_h + 1.5,
            "LDLQ H-weighted SQNR ({snr_ldlq_h:.2} dB) should beat unweighted ({snr_base_h:.2} dB) by > 1.5 dB"
        );

        // Verify general symmetric H_orig Block-4 (4D-256) and Block-8 (8D-256) LDLQ gains > +2.0 dB.
        let mut h_gen = vec![0.0f32; 256 * 256];
        for i in 0..256 {
            h_gen[i * 256 + i] = d_aniso[i];
        }
        // Add a strong rank-2 off-diagonal subspace to simulate Sigma_lat covariance coupling.
        for i in 0..256 {
            #[expect(clippy::cast_precision_loss, reason = "test index")]
            let u1 = ((i as f32) * 0.13).sin();
            #[expect(clippy::cast_precision_loss, reason = "test index")]
            let u2 = ((i as f32) * 0.29).cos();
            for j in 0..256 {
                #[expect(clippy::cast_precision_loss, reason = "test index")]
                let v1 = ((j as f32) * 0.13).sin();
                #[expect(clippy::cast_precision_loss, reason = "test index")]
                let v2 = ((j as f32) * 0.29).cos();
                h_gen[i * 256 + j] += 25.0 * u1 * v1 + 15.0 * u2 * v2;
            }
        }
        let quad = |v: &[f32]| -> f64 {
            let mut acc = 0.0f64;
            for i in 0..256 {
                let vi = f64::from(v[i]);
                for j in 0..256 {
                    acc += vi * f64::from(h_gen[i * 256 + j]) * f64::from(v[j]);
                }
            }
            acc
        };
        let sig_g = quad(&orig);
        let (l4, inv4) = build_general_ldlq_factors_256(&h_gen, 4, ABSVQ_W1_SIGMA_DAMP);
        let mut p4_ldlq = vec![0u8; 96];
        let s4_ldlq = [encode_chunk_absvq4d256_ldlq(
            &orig_rot,
            &l4,
            &inv4,
            &cb4d,
            &mut p4_ldlq,
        )];
        let dq4_ldlq = dequant_row_absvq4d256(&p4_ldlq, &s4_ldlq, ABSVQ_4D256_CB, 8);
        let d_base4: Vec<f32> = orig.iter().zip(&dq4d).map(|(a, b)| a - b).collect();
        let d_ldlq4: Vec<f32> = orig.iter().zip(&dq4_ldlq).map(|(a, b)| a - b).collect();
        let snr4_base = 10.0 * (sig_g / quad(&d_base4)).log10();
        let snr4_ldlq = 10.0 * (sig_g / quad(&d_ldlq4)).log10();
        assert!(
            snr4_ldlq > snr4_base + 2.0,
            "4D-256 Sigma_lat LDLQ ({snr4_ldlq:.2} dB) should beat unweighted ({snr4_base:.2} dB) by > 2.0 dB"
        );

        let (l8, inv8) = build_general_ldlq_factors_256(&h_gen, 8, ABSVQ_W1_SIGMA_DAMP);
        let mut c8_ldlq = [0u16; 32];
        let s8_ldlq = [encode_chunk_absvq8d256_ldlq(
            &orig_rot,
            &l8,
            &inv8,
            &cb256,
            &mut c8_ldlq,
        )];
        let dq8_ldlq = dequant_row_absvq256(&c8_ldlq, &s8_ldlq, ABSVQ_256_CB, 8);
        let d_base8: Vec<f32> = orig.iter().zip(&dq256).map(|(a, b)| a - b).collect();
        let d_ldlq8: Vec<f32> = orig.iter().zip(&dq8_ldlq).map(|(a, b)| a - b).collect();
        let snr8_base = 10.0 * (sig_g / quad(&d_base8)).log10();
        let snr8_ldlq = 10.0 * (sig_g / quad(&d_ldlq8)).log10();
        assert!(
            snr8_ldlq > snr8_base + 2.0,
            "8D-256 Sigma_lat LDLQ ({snr8_ldlq:.2} dB) should beat unweighted ({snr8_base:.2} dB) by > 2.0 dB"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "synthesizes multi-expert Gaussian NVFP4 slabs and verifies both AbsVQ-4D-256 (>16 dB) and AbsVQ-8D-4096 (>13 dB) round-trip SQNR"
    )]
    fn nvfp4_slab_to_absvq4d256_and_absvq4096_roundtrip_high_sqnr() {
        // Synthesize a 2-expert Gaussian NVFP4 matrix `[n_rows = 8, k = 512]` with distinct
        // per-expert global scales (`weight_scale_2`), then quantize to AbsVQ-4D-256 (3.0625 bpw)
        // and AbsVQ-8D-4096 (2.5625 bpw) at g256 (`group_shift = 8`) and measure round-trip SQNR.
        let n_experts = 2usize;
        let rows_per_expert = 4usize;
        let n_rows = n_experts * rows_per_expert;
        let k = 512usize;
        let gs2 = [0.75f32, 1.5f32];

        let mut nv_q = vec![0u8; n_rows * (k / 2)];
        let mut nv_s = vec![0u8; n_rows * (k / 16)];
        let mut ref_fp32 = vec![0.0f32; n_rows * k];

        let mut st = 0x243f_6a88_85a3_08d3u64;
        let mut next_gauss = || -> f32 {
            let mut sum = 0.0f32;
            for _ in 0..12 {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                #[expect(clippy::cast_precision_loss, reason = "test PRNG")]
                let u = ((st >> 40) as f32) * (1.0 / 16_777_216.0);
                sum += u;
            }
            sum - 6.0
        };

        // Quantize synthetic Gaussian rows into ModelOpt NVFP4 (block-16 E4M3 + E2M1 nibbles).
        for r in 0..n_rows {
            let exp_gs = gs2[r / rows_per_expert];
            let mut row = vec![0.0f32; k];
            for v in &mut row {
                *v = next_gauss() * exp_gs;
            }
            for b in 0..(k / 16) {
                let blk = &row[b * 16..(b + 1) * 16];
                let amax = blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                // Find closest positive E4M3 scale byte to `amax / (6.0 * exp_gs)`
                let target = (amax / (6.0 * exp_gs)).max(1e-4);
                let mut best_sb = 0x38u8;
                let mut best_diff = f32::INFINITY;
                for sb in 1u8..0x7Fu8 {
                    let val = fp8_e4m3_to_f32(sb);
                    let diff = (val - target).abs();
                    if diff < best_diff {
                        best_diff = diff;
                        best_sb = sb;
                    }
                }
                nv_s[r * (k / 16) + b] = best_sb;
                let sc = fp8_e4m3_to_f32(best_sb) * exp_gs;
                let inv_sc = if sc > 1e-12 { sc.recip() } else { 0.0 };
                for j in 0..8 {
                    let q_nib = |val: f32| -> u8 {
                        let scaled = val * inv_sc;
                        let mut best_i = 0u8;
                        let mut best_e = f32::INFINITY;
                        for (idx, &lv) in E2M1_LUT.iter().enumerate() {
                            let e = (scaled - lv).abs();
                            if e < best_e {
                                best_e = e;
                                #[expect(clippy::cast_possible_truncation, reason = "idx < 16")]
                                {
                                    best_i = idx as u8;
                                }
                            }
                        }
                        best_i
                    };
                    let n0 = q_nib(blk[2 * j]);
                    let n1 = q_nib(blk[2 * j + 1]);
                    nv_q[r * (k / 2) + b * 8 + j] = (n0 & 0x0F) | ((n1 & 0x0F) << 4);
                }
            }
            dequant_nvfp4_row(
                &nv_q[r * (k / 2)..(r + 1) * (k / 2)],
                &nv_s[r * (k / 16)..(r + 1) * (k / 16)],
                exp_gs,
                &mut ref_fp32[r * k..(r + 1) * k],
            );
        }

        // 1. AbsVQ-4D-256 (3.0625 bpw, g256, GRID=9, CD=2) must achieve > 16 dB SQNR
        let (q4d, s4d_bytes) = quantize_nvfp4_slab_to_absvq4d256(&nv_q, &nv_s, &gs2, n_rows, k, 8);
        assert_eq!(q4d.len(), n_rows * (k / 256) * 96);
        assert_eq!(s4d_bytes.len(), n_rows * (k >> 8) * 2);
        let s4d: Vec<f16> = s4d_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c))
            .collect();
        let mut sig_4d = 0.0f64;
        let mut nse_4d = 0.0f64;
        for r in 0..n_rows {
            let dq = dequant_row_absvq4d256(
                &q4d[r * (k / 256) * 96..(r + 1) * (k / 256) * 96],
                &s4d[r * (k >> 8)..(r + 1) * (k >> 8)],
                ABSVQ_4D256_CB,
                8,
            );
            for (a, b) in ref_fp32[r * k..(r + 1) * k].iter().zip(dq.iter()) {
                sig_4d += f64::from(*a) * f64::from(*a);
                let d = f64::from(*a) - f64::from(*b);
                nse_4d += d * d;
            }
        }
        let snr_4d = 10.0 * (sig_4d / nse_4d).log10();
        assert!(
            snr_4d > 16.0,
            "NVFP4 -> AbsVQ-4D-256 SQNR too low: {snr_4d:.2} dB (expected > 16.0 dB)"
        );

        // 2. AbsVQ-8D-4096 (2.5625 bpw, g256, GRID=9, CD=2) must achieve > 13 dB SQNR
        let (q4096, s4096_bytes) =
            quantize_nvfp4_slab_to_absvq4096(&nv_q, &nv_s, &gs2, n_rows, k, 8);
        assert_eq!(q4096.len(), n_rows * (k / 256) * 80);
        assert_eq!(s4096_bytes.len(), n_rows * (k >> 8) * 2);
        let s4096: Vec<f16> = s4096_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c))
            .collect();
        let mut sig_4096 = 0.0f64;
        let mut nse_4096 = 0.0f64;
        for r in 0..n_rows {
            let dq = dequant_row_absvq4096(
                &q4096[r * (k / 256) * 80..(r + 1) * (k / 256) * 80],
                &s4096[r * (k >> 8)..(r + 1) * (k >> 8)],
                ABSVQ_4096_CB,
                8,
            );
            for (a, b) in ref_fp32[r * k..(r + 1) * k].iter().zip(dq.iter()) {
                sig_4096 += f64::from(*a) * f64::from(*a);
                let d = f64::from(*a) - f64::from(*b);
                nse_4096 += d * d;
            }
        }
        let snr_4096 = 10.0 * (sig_4096 / nse_4096).log10();
        assert!(
            snr_4096 > 13.0,
            "NVFP4 -> AbsVQ-8D-4096 SQNR too low: {snr_4096:.2} dB (expected > 13.0 dB)"
        );
    }
}
