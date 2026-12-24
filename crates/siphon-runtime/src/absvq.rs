//! Universal Gaussian `AbsVQ-8D` / `AbsVQ-4D` vector quantization codebooks, `INT8` per-row dense
//! quantizer, and shared KV / MoE precision descriptors for both Metal and CUDA backends.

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
    /// Block-16 NVFP4 (`E2M1` nibbles + `F16` scales, `320 B/tok/layer` + `132 B` FP8 indexer).
    Nvfp4,
    /// Zero-copy PCIe UVA host-pinned block-16 NVFP4 K/V (`0 B` VRAM for K/V).
    Nvfp4Host,
}

/// Backwards-compatible alias for [`GenericKvPrecision`].
pub type Mistral5KvPrecision = GenericKvPrecision;

/// Per-matrix (`W1`, `W3`, or `W2`) storage format for routed MoE experts.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum MoeMatrixFormat {
    /// Native checkpoint OCP MXFP4 (`4.25 bpw`, `E2M1` + block-32 `UE8M0`).
    #[default]
    Mxfp4,
    /// Lossless repacked NVFP4 (`4.50 bpw`, `E2M1` + block-16 `UE4M3` + `f32` global scale).
    Nvfp4,
    /// Universal `H_256` + `AbsVQ-4D-256` (`3.0625 bpw` g256, 96B/256w, 1 KiB LUT).
    AbsVq4d256,
    /// Universal `H_256` + `AbsVQ-8D-256` (`2.0625 bpw` g256, 64B/256w, 2 KiB LUT).
    AbsVq8d256,
    /// Universal `H_256` + `AbsVQ-8D-16` (`1.5625 bpw` g256, 48B/256w, 128 B LUT).
    AbsVq8d16,
    /// Universal `H_256` + `AbsVQ-8D-4096` (`2.5625 bpw` g256, 80B/256w, 32 KiB LUT).
    AbsVq4096,
    /// `H_256` + `QTIP V=2` (`PAIR1`, `S=6`, `K=3`, `1.5625 bpw` g256, 48B/256w).
    QtipV2K3,
    /// `H_256` + `QTIP V=2` (`PAIR1`, `S=6`, `K=4`, `2.0625 bpw` g256, 64B/256w).
    QtipV2K4,
    /// `H_256` + `QTIP V=2` (`PAIR1`, `S=6`, `K=5`, `2.5625 bpw` g256, 80B/256w).
    QtipV2K5,
    /// `H_256` + `QTIP V=2` (`PAIR1`, `S=6`, `K=6`, `3.0625 bpw` g256, 96B/256w).
    QtipV2K6,
    /// `H_256` + `QTIP V=2` (`PAIR1`, `S=6`, `K=7`, `3.5625 bpw` g256, 112B/256w).
    QtipV2K7,
    /// `H_256` + `T16` Lookup-Free INT8 Trellis (`K=2`, `1.0625 bpw` g256, 32B/256w).
    T16K2,
    /// `H_256` + `T16` Lookup-Free INT8 Trellis (`K=3`, `1.5625 bpw` g256, 48B/256w).
    T16K3,
    /// `H_256` + `T16` Lookup-Free INT8 Trellis (`K=4`, `2.0625 bpw` g256, 64B/256w).
    T16K4,
    /// `H_256` + `T16` Lookup-Free INT8 Trellis (`K=5`, `2.5625 bpw` g256, 80B/256w).
    T16K5,
    /// `H_256` + `T16` Lookup-Free INT8 Trellis (`K=6`, `3.0625 bpw` g256, 96B/256w).
    T16K6,
    /// `H_256` + `T16` Lookup-Free INT8 Trellis (`K=7`, `3.5625 bpw` g256, 112B/256w).
    T16K7,
    /// `H_256` + `T16` Lookup-Free INT8 Trellis (`K=8`, `4.0625 bpw` g256, 128B/256w).
    T16K8,
}

impl MoeMatrixFormat {
    /// Returns `Some(k_bits)` (`3..=7`) for QTIP V=2 formats, or `None` otherwise.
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

    /// Returns `true` for Hadamard-rotated QTIP V=2 formats (`QtipV2K3..=K7`).
    #[must_use]
    pub const fn is_qtip_v2(self) -> bool {
        self.qtip_v2_k_bits().is_some()
    }

    /// Returns `Some(k_bits)` (`2..=8`) for `T16` lookup-free INT8 trellis formats, or `None`.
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
    /// Uniform `H_256` + `AbsVQ-4D-256` (`3.125 bpw`, 1 KiB LUT).
    AbsVq4d256,
    /// Uniform `H_256` + `AbsVQ-8D-256` (`2.125 bpw`, `u16` codes + `f16` g128 scales).
    AbsVq256,
    /// Uniform `H_256` + `AbsVQ-8D-16` (`1.625 bpw`, 48B/256w, 128 B LUT).
    AbsVq8d16,
    /// Uniform `H_256` + `AbsVQ-8D-4096` (`2.625 bpw`, 80B/256w + `f16` scales).
    AbsVq4096,
    /// `W1/W2`-asymmetric RTX 5090 MaxQ v2 recipe.
    Asym5090MaxQ,
    /// `W1`-asymmetric RTX 5090 1M-context recipe.
    Asym5090_1M,
    /// `W1`-asymmetric 24 GB GPU recipe.
    Asym24G,
}

/// Top-2 most sensitive NemoChonk `W1` MoE blocks.
pub const NEMO_TOP2_W1_BLOCKS: [usize; 2] = [14, 13];
/// Top-8 most sensitive NemoChonk `W2` MoE blocks.
pub const NEMO_TOP8_W2_BLOCKS: [usize; 8] = [13, 14, 15, 17, 28, 29, 30, 32];
/// Early 8 `W2 = AbsVQ-8D-16` MoE blocks for calibration-free Hadamard Block-8 LDLQ.
pub const NEMO_EARLY_LDLQ_W2_BLOCKS: [usize; 8] = [3, 4, 5, 7, 8, 9, 10, 12];
/// Next 10 most sensitive NemoChonk `W1` MoE blocks (ranks #3..#12).
pub const NEMO_NEXT10_W1_BLOCKS: [usize; 10] = [30, 29, 8, 12, 22, 33, 15, 37, 34, 10];
/// Bottom 6 least sensitive NemoChonk `W1` MoE blocks (ranks #23..#28).
pub const NEMO_LOW6_W1_BLOCKS: [usize; 6] = [4, 7, 5, 23, 18, 28];

/// Backwards-compatible alias for [`GenericMoePrecision`].
pub type Mistral5MoePrecision = GenericMoePrecision;

impl GenericMoePrecision {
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
    pub w1: MoeMatrixFormat,
    pub w2: MoeMatrixFormat,
    #[serde(default)]
    pub group_shift: Option<u32>,
    #[serde(default = "default_one_f32")]
    pub w1_global_scale: f32,
    #[serde(default = "default_one_f32")]
    pub w2_global_scale: f32,
}

const fn default_one_f32() -> f32 {
    1.0
}

/// Manifest (`siphon_quant.json`) describing a pre-packed Siphon Mistral 5 checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SiphonQuantManifest {
    pub format: String,
    pub recipe: String,
    pub dense_precision: String,
    pub default_kv_precision: Mistral5KvPrecision,
    pub moe_group_shift: u32,
    pub contiguous_moe_slabs: bool,
    pub moe_layers: BTreeMap<String, BlockMoeQuantSpec>,
    #[serde(default)]
    pub mtp_moe: Option<BlockMoeQuantSpec>,
}

impl SiphonQuantManifest {
    /// Loads `siphon_quant.json` from `model_dir` if present.
    pub fn load_optional(model_dir: &Path) -> anyhow::Result<Option<Self>> {
        let path = model_dir.join("siphon_quant.json");
        if !path.is_file() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&path)?;
        Ok(Some(serde_json::from_str(&text)?))
    }
}

pub use crate::nvfp4_host::{E2M1_LUT, fp8_e4m3_to_f32};

/// Dequantizes a single NVFP4 row (`E2M1` nibbles + block-16 `UE4M3` scales + `global_scale`).
pub fn dequant_nvfp4_row(q_row: &[u8], s_row: &[u8], global_scale: f32, out: &mut [f32]) {
    for b in 0..(out.len() / 16) {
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

/// Dequantizes a single OCP MXFP4 row (`k` elements, `k % 32 == 0`) into `out`.
pub fn dequant_mxfp4_row(q_row: &[u8], s_row: &[u8], out: &mut [f32]) {
    for b in 0..(out.len() / 32) {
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

/// In-place normalized 256-point Fast Walsh-Hadamard Transform (`H_256 = H_256^T = H_256^-1`).
pub fn fwht_256_inplace(vec: &mut [f32; 256]) {
    let mut stride = 1usize;
    while stride < 256 {
        let mut base = 0usize;
        while base < 256 {
            for idx in base..base + stride {
                let (lo, hi) = (vec[idx], vec[idx + stride]);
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

/// Quantizes concatenated BF16 `[rows, k]` slices into per-row symmetric `INT8` (`i8` as `u8`)
/// plus per-row `f32` scales (`8.0 bpw`).
#[must_use]
pub fn quantize_bf16_slices_to_int8_host(
    slices: &[(&[u8], usize)],
    k: usize,
) -> (Vec<u8>, Vec<f32>) {
    let total_rows: usize = slices.iter().map(|&(_, r)| r).sum();
    let mut q_out = vec![0u8; total_rows * k];
    let mut s_out = vec![0.0f32; total_rows];

    let mut row_sources: Vec<(&[u8], usize)> = Vec::with_capacity(total_rows);
    for &(bytes, rows) in slices {
        for r in 0..rows {
            row_sources.push((bytes, r * k * 2));
        }
    }

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(total_rows.max(1));
    let chunk_rows = total_rows.div_ceil(n_threads);

    std::thread::scope(|scope| {
        for (ti, (q_chunk, s_chunk)) in q_out
            .chunks_mut(chunk_rows * k)
            .zip(s_out.chunks_mut(chunk_rows))
            .enumerate()
        {
            let srcs = &row_sources[ti * chunk_rows..ti * chunk_rows + s_chunk.len()];
            scope.spawn(move || {
                for (local_r, &(bytes, byte_off)) in srcs.iter().enumerate() {
                    let row_b = &bytes[byte_off..byte_off + k * 2];
                    let amax = row_b
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .fold(0.0f32, |m, &c| m.max(bf16::from_le_bytes(c).to_f32().abs()));
                    let sc = (amax / 127.0).max(1e-12);
                    let inv_sc = sc.recip();
                    s_chunk[local_r] = sc;
                    let q_row = &mut q_chunk[local_r * k..(local_r + 1) * k];
                    for (dst, &c) in q_row.iter_mut().zip(row_b.as_chunks::<2>().0) {
                        let val = bf16::from_le_bytes(c).to_f32();
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "clamped strictly to [-127, 127]"
                        )]
                        let qi = (val * inv_sc).round().clamp(-127.0, 127.0) as i8;
                        *dst = qi.to_ne_bytes()[0];
                    }
                }
            });
        }
    });

    (q_out, s_out)
}

/// Precomputed 8D unsigned Gaussian codebook + `0.5 * ||c||^2` for nearest-prototype encoding.
pub struct AbsVqCodebook {
    pub k: usize,
    pub vecs: Vec<[f32; 8]>,
    pub half_n2: Vec<f32>,
}

impl AbsVqCodebook {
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

/// Precomputed 4D unsigned Gaussian codebook (`K = 256`, 1 KiB).
#[derive(Clone)]
pub struct AbsVq4dCodebook {
    pub centroids: Vec<[f32; 4]>,
    pub norms_sq: Vec<f32>,
}

impl AbsVq4dCodebook {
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
    #[must_use]
    pub fn nearest(&self, v: &[f32; 4]) -> usize {
        let mut best_idx = 0usize;
        let mut best_score = f32::INFINITY;
        for (idx, (c, &n2)) in self.centroids.iter().zip(self.norms_sq.iter()).enumerate() {
            let score = n2 - 2.0 * (v[0] * c[0] + v[1] * c[1] + v[2] * c[2] + v[3] * c[3]);
            if score < best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        best_idx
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

/// Shared 8D `GRID=9, CD=2` group encoder returning `(best_idxs[0..n_v8], sgns[0..n_v8], best_scale)`.
fn encode_group_8d_grid9_cd2(sl: &[f32], cb: &AbsVqCodebook) -> ([u16; 32], [u8; 32], f16) {
    let n_v8 = sl.len() / 8;
    let (sgns, abs_g, rms) = split_signs_abs_rms(sl);
    let mut best_idxs = [0u16; 32];
    let mut cur_idxs = [0u16; 32];
    let mut best_s = f16::from_f32(rms);
    let mut best_err = f64::INFINITY;

    for &mult in &ABSVQ_SCALE_GRID9 {
        let mut s = rms * mult;
        for _cd in 0..2 {
            let inv_s = if s > 1e-12 { s.recip() } else { 0.0 };
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (v8, idx_slot) in cur_idxs.iter_mut().enumerate().take(n_v8) {
                let off = v8 * 8;
                let u: [f32; 8] = std::array::from_fn(|j| abs_g[off + j] * inv_s);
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
    (best_idxs, sgns, best_s)
}

fn pack_absvq4096_chunk(idxs: &[u16; 32], sgns: &[u8; 32], dst: &mut [u8]) {
    for p in 0..16 {
        let (a, b) = (idxs[2 * p], idxs[2 * p + 1]);
        dst[p * 3] = (a & 0xFF) as u8;
        dst[p * 3 + 1] = ((a >> 8) as u8 & 0x0F) | (((b & 0x0F) as u8) << 4);
        dst[p * 3 + 2] = (b >> 4) as u8;
    }
    dst[48..80].copy_from_slice(sgns);
}

/// Encodes an FP32 row (`k % 256 == 0`) into `AbsVQ-8D-256` (`GRID=9, CD=2`).
pub fn encode_row_absvq256(
    row: &[f32],
    cb: &AbsVqCodebook,
    group_shift: u32,
    codes_out: &mut [u16],
    scales_out: &mut [f16],
) {
    assert_eq!(cb.k, 256);
    let group_size = 1usize << group_shift;
    assert!(row.len().is_multiple_of(256) && matches!(group_size, 64 | 128 | 256));
    let n_v8 = group_size / 8;
    for ch in 0..(row.len() / 256) {
        let mut buf: [f32; 256] = row[ch * 256..(ch + 1) * 256].try_into().unwrap();
        fwht_256_inplace(&mut buf);
        for g in 0..(256 / group_size) {
            let g_start = g * group_size;
            let (idxs, sgns, sc) =
                encode_group_8d_grid9_cd2(&buf[g_start..g_start + group_size], cb);
            scales_out[(ch * 256 + g_start) >> group_shift] = sc;
            for v8 in 0..n_v8 {
                codes_out[(ch * 256 + g_start) / 8 + v8] =
                    (idxs[v8] & 0xFF) | (u16::from(sgns[v8]) << 8);
            }
        }
    }
}

/// Encodes an FP32 row (`k % 256 == 0`) into `AbsVQ-8D-4096` (`80B / 256w`, RMS scale).
pub fn encode_row_absvq4096(
    row: &[f32],
    cb: &AbsVqCodebook,
    group_shift: u32,
    payload_out: &mut [u8],
    scales_out: &mut [f16],
) {
    assert_eq!(cb.k, 4096);
    let group_size = 1usize << group_shift;
    assert!(row.len().is_multiple_of(256) && matches!(group_size, 64 | 128 | 256));
    for ch in 0..(row.len() / 256) {
        let mut buf: [f32; 256] = row[ch * 256..(ch + 1) * 256].try_into().unwrap();
        fwht_256_inplace(&mut buf);
        let (mut idxs, mut sgns) = ([0u16; 32], [0u8; 32]);
        for g in 0..(256 / group_size) {
            let g_start = g * group_size;
            let ss: f32 = buf[g_start..g_start + group_size]
                .iter()
                .map(|x| x * x)
                .sum();
            #[expect(clippy::cast_precision_loss, reason = "group_size <= 256")]
            let sc_h = f16::from_f32((ss / group_size as f32).sqrt());
            let sc = sc_h.to_f32();
            scales_out[(ch * 256 + g_start) >> group_shift] = sc_h;
            let inv_sc = if sc > 1e-12 { sc.recip() } else { 0.0 };
            for v8 in 0..(group_size / 8) {
                let off = g_start + v8 * 8;
                let u: [f32; 8] = std::array::from_fn(|j| buf[off + j] * inv_sc);
                let (idx, sgn) = cb.encode_vec8(&u);
                idxs[off / 8] = idx;
                sgns[off / 8] = sgn;
            }
        }
        pack_absvq4096_chunk(&idxs, &sgns, &mut payload_out[ch * 80..(ch + 1) * 80]);
    }
}

/// Encodes an FP32 row (`k % 256 == 0`) into `AbsVQ-8D-4096` (`80B / 256w`, `GRID=9, CD=2`).
pub fn encode_row_absvq4096_grid9_cd2(
    row: &[f32],
    cb: &AbsVqCodebook,
    group_shift: u32,
    payload_out: &mut [u8],
    scales_out: &mut [f16],
) {
    assert_eq!(cb.k, 4096);
    let group_size = 1usize << group_shift;
    assert!(row.len().is_multiple_of(256) && matches!(group_size, 64 | 128 | 256));
    let n_v8 = group_size / 8;
    for ch in 0..(row.len() / 256) {
        let mut buf: [f32; 256] = row[ch * 256..(ch + 1) * 256].try_into().unwrap();
        fwht_256_inplace(&mut buf);
        let (mut idxs, mut sgns) = ([0u16; 32], [0u8; 32]);
        for g in 0..(256 / group_size) {
            let g_start = g * group_size;
            let (bi, bs, sc) = encode_group_8d_grid9_cd2(&buf[g_start..g_start + group_size], cb);
            scales_out[(ch * 256 + g_start) >> group_shift] = sc;
            let base = g_start / 8;
            idxs[base..base + n_v8].copy_from_slice(&bi[..n_v8]);
            sgns[base..base + n_v8].copy_from_slice(&bs[..n_v8]);
        }
        pack_absvq4096_chunk(&idxs, &sgns, &mut payload_out[ch * 80..(ch + 1) * 80]);
    }
}

/// Encodes one FP32 weight row into `AbsVQ-4D-256` (`96B / 256w`, `GRID=9, CD=2`).
pub fn encode_row_absvq4d256(
    row: &[f32],
    cb: &AbsVq4dCodebook,
    group_shift: u32,
    out_bytes: &mut [u8],
    out_scales: &mut [f16],
) {
    let group_size = 1usize << group_shift;
    let n_v8 = group_size / 8;
    for ch in 0..(row.len() / 256) {
        let mut buf: [f32; 256] = row[ch * 256..(ch + 1) * 256].try_into().unwrap();
        fwht_256_inplace(&mut buf);
        let ch_out = &mut out_bytes[ch * 96..(ch + 1) * 96];
        for g in 0..(256 / group_size) {
            let g_start = g * group_size;
            let (sgns, abs_g, rms) = split_signs_abs_rms(&buf[g_start..g_start + group_size]);
            let (mut best_idx0, mut best_idx1) = ([0u8; 32], [0u8; 32]);
            let (mut cur_idx0, mut cur_idx1) = ([0u8; 32], [0u8; 32]);
            let mut best_s = f16::from_f32(rms);
            let mut best_err = f64::INFINITY;

            for &mult in &ABSVQ_SCALE_GRID9 {
                let mut s = rms * mult;
                for _cd in 0..2 {
                    let inv_s = if s > 1e-12 { s.recip() } else { 0.0 };
                    let (mut num, mut den) = (0.0f64, 0.0f64);
                    for v8 in 0..n_v8 {
                        let off = v8 * 8;
                        let a0: [f32; 4] = std::array::from_fn(|j| abs_g[off + j] * inv_s);
                        let a1: [f32; 4] = std::array::from_fn(|j| abs_g[off + 4 + j] * inv_s);
                        let (i0, i1) = (cb.nearest(&a0), cb.nearest(&a1));
                        #[expect(clippy::cast_possible_truncation, reason = "codebook size is 256")]
                        {
                            cur_idx0[v8] = i0 as u8;
                            cur_idx1[v8] = i1 as u8;
                        }
                        let (c0, c1) = (cb.centroids[i0], cb.centroids[i1]);
                        for j in 0..4 {
                            num += f64::from(abs_g[off + j]) * f64::from(c0[j])
                                + f64::from(abs_g[off + 4 + j]) * f64::from(c1[j]);
                            den += f64::from(c0[j]) * f64::from(c0[j])
                                + f64::from(c1[j]) * f64::from(c1[j]);
                        }
                    }
                    #[expect(clippy::cast_possible_truncation, reason = "scale fits f32/f16")]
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

            let lane_base = g_start / 8;
            for v8 in 0..n_v8 {
                let lane = lane_base + v8;
                ch_out[lane * 2] = best_idx0[v8];
                ch_out[lane * 2 + 1] = best_idx1[v8];
                ch_out[64 + lane] = sgns[v8];
            }
            out_scales[(ch * 256 + g_start) >> group_shift] = best_s;
        }
    }
}

/// Encodes one FP32 weight row into `AbsVQ-8D-16` (`48B / 256w`, `GRID=9, CD=2`).
pub fn encode_row_absvq8d16(
    row: &[f32],
    cb: &AbsVqCodebook,
    group_shift: u32,
    out_bytes: &mut [u8],
    out_scales: &mut [f16],
) {
    let group_size = 1usize << group_shift;
    let n_v8 = group_size / 8;
    out_bytes.fill(0);
    for ch in 0..(row.len() / 256) {
        let mut buf: [f32; 256] = row[ch * 256..(ch + 1) * 256].try_into().unwrap();
        fwht_256_inplace(&mut buf);
        let ch_out = &mut out_bytes[ch * 48..(ch + 1) * 48];
        for g in 0..(256 / group_size) {
            let g_start = g * group_size;
            let (idxs, sgns, sc) =
                encode_group_8d_grid9_cd2(&buf[g_start..g_start + group_size], cb);
            let lane_base = g_start / 8;
            for v8 in 0..n_v8 {
                let lane = lane_base + v8;
                let idx = (idxs[v8] & 0x0f) as u8;
                ch_out[lane >> 1] |= if (lane & 1) == 0 { idx } else { idx << 4 };
                ch_out[16 + lane] = sgns[v8];
            }
            out_scales[(ch * 256 + g_start) >> group_shift] = sc;
        }
    }
}

fn dequant_row_chunks(
    n_chunks: usize,
    mut fill_chunk: impl FnMut(usize, &mut [f32; 256]),
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_chunks * 256];
    for ch in 0..n_chunks {
        let mut buf = [0.0f32; 256];
        fill_chunk(ch, &mut buf);
        fwht_256_inplace(&mut buf);
        out[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
    }
    out
}

#[inline]
fn write_signed_8d(
    buf: &mut [f32; 256],
    lane: usize,
    idx: usize,
    sgn: u8,
    cb_u8: &[u8],
    sc64: f32,
) {
    for j in 0..8 {
        let mag = f32::from(cb_u8[idx * 8 + j]) * sc64;
        buf[lane * 8 + j] = if (sgn & (1u8 << j)) != 0 { -mag } else { mag };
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
    dequant_row_chunks((codes.len() * 8) / 256, |ch, buf| {
        for lane in 0..32 {
            let code = codes[ch * 32 + lane];
            let sc64 = scales[(ch * 256 + lane * 8) >> group_shift].to_f32() * (1.0 / 64.0);
            write_signed_8d(
                buf,
                lane,
                usize::from(code & 0xFF),
                (code >> 8) as u8,
                cb_u8,
                sc64,
            );
        }
    })
}

/// Exact CPU reference dequantization of an `AbsVQ-8D-4096` row back to unrotated FP32 space.
#[must_use]
pub fn dequant_row_absvq4096(
    payload: &[u8],
    scales: &[f16],
    cb_u8: &[u8],
    group_shift: u32,
) -> Vec<f32> {
    dequant_row_chunks(payload.len() / 80, |ch, buf| {
        let src = &payload[ch * 80..(ch + 1) * 80];
        for lane in 0..32 {
            let p = (lane >> 1) * 3;
            let idx = if (lane & 1) == 0 {
                usize::from(src[p]) | (usize::from(src[p + 1] & 0x0F) << 8)
            } else {
                usize::from(src[p + 1] >> 4) | (usize::from(src[p + 2]) << 4)
            };
            let sc64 = scales[(ch * 256 + lane * 8) >> group_shift].to_f32() * (1.0 / 64.0);
            write_signed_8d(buf, lane, idx, src[48 + lane], cb_u8, sc64);
        }
    })
}

/// Dequantizes one `AbsVQ-4D-256` row back to unrotated FP32 space.
#[must_use]
pub fn dequant_row_absvq4d256(
    payload: &[u8],
    scales: &[f16],
    cb_u8: &[u8],
    group_shift: u32,
) -> Vec<f32> {
    dequant_row_chunks(payload.len() / 96, |ch, buf| {
        let ch_q = &payload[ch * 96..(ch + 1) * 96];
        for lane in 0..32 {
            let (idx0, idx1, sgn) = (
                usize::from(ch_q[lane * 2]),
                usize::from(ch_q[lane * 2 + 1]),
                ch_q[64 + lane],
            );
            let sc64 = scales[(ch * 256 + lane * 8) >> group_shift].to_f32() * (1.0 / 64.0);
            for j in 0..4 {
                let c0 = f32::from(cb_u8[idx0 * 4 + j]) * sc64;
                buf[lane * 8 + j] = if (sgn & (1u8 << j)) != 0 { -c0 } else { c0 };
                let c1 = f32::from(cb_u8[idx1 * 4 + j]) * sc64;
                buf[lane * 8 + 4 + j] = if (sgn & (1u8 << (j + 4))) != 0 {
                    -c1
                } else {
                    c1
                };
            }
        }
    })
}

/// Dequantizes one `AbsVQ-8D-16` row back to unrotated FP32 space.
#[must_use]
pub fn dequant_row_absvq8d16(
    payload: &[u8],
    scales: &[f16],
    cb_u8: &[u8],
    group_shift: u32,
) -> Vec<f32> {
    dequant_row_chunks(payload.len() / 48, |ch, buf| {
        let ch_q = &payload[ch * 48..(ch + 1) * 48];
        for lane in 0..32 {
            let nib_b = ch_q[lane >> 1];
            let idx = usize::from(if (lane & 1) != 0 {
                nib_b >> 4
            } else {
                nib_b & 0x0f
            });
            let sc64 = scales[(ch * 256 + lane * 8) >> group_shift].to_f32() * (1.0 / 64.0);
            write_signed_8d(buf, lane, idx, ch_q[16 + lane], cb_u8, sc64);
        }
    })
}

/// Repacks an OCP MXFP4 slab (`E2M1` + block-32 `UE8M0`) into `NVFP4` (`E2M1` + block-16 `UE4M3`).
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
    let global_scale = 2.0f32.powi(i32::from(e_max) - 135);
    let mut nvfp4_s = vec![0u8; mxfp4_s.len() * 2];
    for (i, &se) in mxfp4_s.iter().enumerate() {
        let e4m3 = if se == 0 {
            0u8
        } else {
            match e_max.saturating_sub(se) {
                d @ 0..=14 => (15 - d) << 3,
                15 => 0x04,
                16 => 0x02,
                17 => 0x01,
                _ => 0x00,
            }
        };
        nvfp4_s[2 * i] = e4m3;
        nvfp4_s[2 * i + 1] = e4m3;
    }
    (mxfp4_q.to_vec(), nvfp4_s, global_scale)
}

/// Shared parallel slab encoder: dequantizes each row with `read_row` and encodes into `row_bytes`
/// payload + `k >> group_shift` `f16` scales.
fn quantize_slab_parallel<R, E>(
    n_rows: usize,
    k: usize,
    row_bytes: usize,
    group_shift: u32,
    read_row: R,
    encode_row: E,
) -> (Vec<u8>, Vec<u8>)
where
    R: Fn(usize, &mut [f32]) + Sync,
    E: Fn(&[f32], &mut [u8], &mut [f16]) + Sync,
{
    assert_eq!(k % 256, 0, "k ({k}) must be a multiple of 256");
    let row_scales = k >> group_shift;
    let mut payload = vec![0u8; n_rows * row_bytes];
    let mut scales = vec![f16::ZERO; n_rows * row_scales];
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);

    let (rr, er) = (&read_row, &encode_row);
    std::thread::scope(|scope| {
        for (ti, (p_ch, s_ch)) in payload
            .chunks_mut(chunk_rows * row_bytes)
            .zip(scales.chunks_mut(chunk_rows * row_scales))
            .enumerate()
        {
            let (start, take) = (ti * chunk_rows, s_ch.len() / row_scales);
            scope.spawn(move || {
                let mut frow = vec![0.0f32; k];
                for lr in 0..take {
                    rr(start + lr, &mut frow);
                    er(
                        &frow,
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

fn quantize_slab_absvq<R>(
    fmt: MoeMatrixFormat,
    n_rows: usize,
    k: usize,
    group_shift: u32,
    grid9_4096: bool,
    read_row: R,
) -> (Vec<u8>, Vec<u8>)
where
    R: Fn(usize, &mut [f32]) + Sync,
{
    match fmt {
        MoeMatrixFormat::AbsVq4d256 => {
            let cb = AbsVq4dCodebook::from_u8_bytes(ABSVQ_4D256_CB);
            quantize_slab_parallel(
                n_rows,
                k,
                (k / 256) * 96,
                group_shift,
                read_row,
                |r, p, s| {
                    encode_row_absvq4d256(r, &cb, group_shift, p, s);
                },
            )
        }
        MoeMatrixFormat::AbsVq4096 => {
            let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_4096_CB);
            quantize_slab_parallel(
                n_rows,
                k,
                (k / 256) * 80,
                group_shift,
                read_row,
                |r, p, s| {
                    if grid9_4096 {
                        encode_row_absvq4096_grid9_cd2(r, &cb, group_shift, p, s);
                    } else {
                        encode_row_absvq4096(r, &cb, group_shift, p, s);
                    }
                },
            )
        }
        MoeMatrixFormat::AbsVq8d256 => {
            let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_8D256_CB);
            quantize_slab_parallel(
                n_rows,
                k,
                (k / 256) * 64,
                group_shift,
                read_row,
                |r, p, s| {
                    let mut codes = vec![0u16; k / 8];
                    encode_row_absvq256(r, &cb, group_shift, &mut codes, s);
                    for (dst, &c) in p.as_chunks_mut::<2>().0.iter_mut().zip(&codes) {
                        *dst = c.to_le_bytes();
                    }
                },
            )
        }
        MoeMatrixFormat::AbsVq8d16 => {
            let cb = AbsVqCodebook::from_u8_bytes(ABSVQ_8D16_CB);
            quantize_slab_parallel(
                n_rows,
                k,
                (k / 256) * 48,
                group_shift,
                read_row,
                |r, p, s| {
                    encode_row_absvq8d16(r, &cb, group_shift, p, s);
                },
            )
        }
        other => panic!("quantize_slab_absvq called with non-AbsVQ format {other:?}"),
    }
}

/// Parallel CPU encoder converting an MXFP4 expert slab into `AbsVQ-4D-256`.
#[must_use]
pub fn quantize_mxfp4_slab_to_absvq4d256(
    mxfp4_q: &[u8],
    mxfp4_s: &[u8],
    n_rows: usize,
    k: usize,
    group_shift: u32,
) -> (Vec<u8>, Vec<u8>) {
    let (qs, ss) = (k / 2, k / 32);
    quantize_slab_absvq(
        MoeMatrixFormat::AbsVq4d256,
        n_rows,
        k,
        group_shift,
        false,
        |gr, frow| {
            dequant_mxfp4_row(
                &mxfp4_q[gr * qs..(gr + 1) * qs],
                &mxfp4_s[gr * ss..(gr + 1) * ss],
                frow,
            );
        },
    )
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
        MoeMatrixFormat::AbsVq4d256
        | MoeMatrixFormat::AbsVq8d256
        | MoeMatrixFormat::AbsVq8d16
        | MoeMatrixFormat::AbsVq4096 => {
            let (qs, ss) = (k / 2, k / 32);
            let (q, s) = quantize_slab_absvq(fmt, n_rows, k, group_shift, false, |gr, frow| {
                dequant_mxfp4_row(
                    &mxfp4_q[gr * qs..(gr + 1) * qs],
                    &mxfp4_s[gr * ss..(gr + 1) * ss],
                    frow,
                );
            });
            (q, s, 1.0)
        }
        _ => {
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

fn quantize_nvfp4_slab_absvq(
    fmt: MoeMatrixFormat,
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
    assert_eq!(n_rows % per_expert_gs2.len(), 0);
    let rows_per_expert = n_rows / per_expert_gs2.len();
    let (qs, ss) = (k / 2, k / 16);
    quantize_slab_absvq(fmt, n_rows, k, group_shift, true, |gr, frow| {
        dequant_nvfp4_row(
            &nvfp4_q[gr * qs..(gr + 1) * qs],
            &nvfp4_s[gr * ss..(gr + 1) * ss],
            per_expert_gs2[gr / rows_per_expert],
            frow,
        );
    })
}

macro_rules! define_nvfp4_absvq_encoder {
    ($fn_name:ident, $fmt:ident, $doc:literal) => {
        #[doc = $doc]
        #[must_use]
        pub fn $fn_name(
            nvfp4_q: &[u8],
            nvfp4_s: &[u8],
            per_expert_gs2: &[f32],
            n_rows: usize,
            k: usize,
            group_shift: u32,
        ) -> (Vec<u8>, Vec<u8>) {
            quantize_nvfp4_slab_absvq(
                MoeMatrixFormat::$fmt,
                nvfp4_q,
                nvfp4_s,
                per_expert_gs2,
                n_rows,
                k,
                group_shift,
            )
        }
    };
}

define_nvfp4_absvq_encoder!(
    quantize_nvfp4_slab_to_absvq4d256,
    AbsVq4d256,
    "Parallel CPU encoder: ModelOpt NVFP4 expert slab -> `AbsVQ-4D-256` (`GRID=9, CD=2`)."
);
define_nvfp4_absvq_encoder!(
    quantize_nvfp4_slab_to_absvq4096,
    AbsVq4096,
    "Parallel CPU encoder: ModelOpt NVFP4 expert slab -> `AbsVQ-8D-4096` (`GRID=9, CD=2`)."
);
define_nvfp4_absvq_encoder!(
    quantize_nvfp4_slab_to_absvq8d256,
    AbsVq8d256,
    "Parallel CPU encoder: ModelOpt NVFP4 expert slab -> `AbsVQ-8D-256` (`GRID=9, CD=2`)."
);
define_nvfp4_absvq_encoder!(
    quantize_nvfp4_slab_to_absvq8d16,
    AbsVq8d16,
    "Parallel CPU encoder: ModelOpt NVFP4 expert slab -> `AbsVQ-8D-16` (`GRID=9, CD=2`)."
);

#[cfg(test)]
mod tests {
    use super::*;

    fn next_irwin_hall(st: &mut u64) -> f32 {
        let mut sum = 0.0f32;
        for _ in 0..12 {
            *st ^= *st << 13;
            *st ^= *st >> 7;
            *st ^= *st << 17;
            #[expect(clippy::cast_precision_loss, reason = "test PRNG")]
            let u = ((*st >> 40) as f32) * (1.0 / 16_777_216.0);
            sum += u;
        }
        sum - 6.0
    }

    fn sqnr_db(orig: &[f32], recon: &[f32]) -> f64 {
        let sig: f64 = orig.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let nse: f64 = orig
            .iter()
            .zip(recon)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum();
        10.0 * (sig / nse).log10()
    }

    #[test]
    fn fwht_256_is_involutory_and_absvq_roundtrips_high_sqnr() {
        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        let orig: [f32; 256] = std::array::from_fn(|_| next_irwin_hall(&mut st));
        let mut x = orig;
        fwht_256_inplace(&mut x);
        fwht_256_inplace(&mut x);
        let max_err = orig
            .iter()
            .zip(&x)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "fwht involution err {max_err}");

        let cb256 = AbsVqCodebook::from_u8_bytes(ABSVQ_256_CB);
        let (mut codes256, mut s256) = (vec![0u16; 32], vec![f16::ZERO; 2]);
        encode_row_absvq256(&orig, &cb256, 7, &mut codes256, &mut s256);
        let snr256 = sqnr_db(
            &orig,
            &dequant_row_absvq256(&codes256, &s256, ABSVQ_256_CB, 7),
        );
        assert!(snr256 > 8.5, "AbsVQ-256 SQNR too low: {snr256:.2} dB");

        let cb4096 = AbsVqCodebook::from_u8_bytes(ABSVQ_4096_CB);
        let (mut p4096, mut s4096) = (vec![0u8; 80], vec![f16::ZERO; 2]);
        encode_row_absvq4096(&orig, &cb4096, 7, &mut p4096, &mut s4096);
        let snr4096 = sqnr_db(
            &orig,
            &dequant_row_absvq4096(&p4096, &s4096, ABSVQ_4096_CB, 7),
        );
        assert!(
            snr4096 > snr256 + 1.5,
            "AbsVQ-4096 ({snr4096:.2}) should beat AbsVQ-256 ({snr256:.2})"
        );

        let cb4d = AbsVq4dCodebook::from_u8_bytes(ABSVQ_4D256_CB);
        let (mut p4d, mut s4d) = (vec![0u8; 96], vec![f16::ZERO; 1]);
        encode_row_absvq4d256(&orig, &cb4d, 8, &mut p4d, &mut s4d);
        let snr4d = sqnr_db(
            &orig,
            &dequant_row_absvq4d256(&p4d, &s4d, ABSVQ_4D256_CB, 8),
        );
        assert!(snr4d > 14.0, "AbsVQ-4D-256 SQNR too low: {snr4d:.2} dB");

        let cb_8d16 = AbsVqCodebook::from_u8_bytes(ABSVQ_8D16_CB);
        let (mut p16, mut s16) = (vec![0u8; 48], vec![f16::ZERO; 1]);
        encode_row_absvq8d16(&orig, &cb_8d16, 8, &mut p16, &mut s16);
        let snr_8d16 = sqnr_db(&orig, &dequant_row_absvq8d16(&p16, &s16, ABSVQ_8D16_CB, 8));
        assert!(snr_8d16 > 6.0, "AbsVQ-8D-16 SQNR too low: {snr_8d16:.2} dB");

        // Exact MXFP4 -> NVFP4 repack across all 18 powers of 2
        let mxfp4_q = vec![0x35u8; 18 * 16];
        let mxfp4_s: Vec<u8> = (108u8..=125u8).collect();
        let (nv_q, nv_s, gscale) = repack_mxfp4_to_nvfp4(&mxfp4_q, &mxfp4_s, 1, 18 * 32);
        assert_eq!(nv_q, mxfp4_q);
        for (i, &se) in mxfp4_s.iter().enumerate() {
            let expected = f32::from_bits(u32::from(se) << 23);
            assert_eq!(nv_s[2 * i], nv_s[2 * i + 1]);
            assert!((fp8_e4m3_to_f32(nv_s[2 * i]) * gscale - expected).abs() <= expected * 1e-6);
        }
    }

    #[test]
    fn nvfp4_slab_to_absvq4d256_and_absvq4096_roundtrip_high_sqnr() {
        let (n_rows, rows_per_expert, k) = (8usize, 4usize, 512usize);
        let gs2 = [0.75f32, 1.5f32];
        let mut nv_q = vec![0u8; n_rows * (k / 2)];
        let mut nv_s = vec![0u8; n_rows * (k / 16)];
        let mut ref_fp32 = vec![0.0f32; n_rows * k];
        let mut st = 0x243f_6a88_85a3_08d3u64;

        for r in 0..n_rows {
            let exp_gs = gs2[r / rows_per_expert];
            let row: Vec<f32> = (0..k).map(|_| next_irwin_hall(&mut st) * exp_gs).collect();
            for b in 0..(k / 16) {
                let blk = &row[b * 16..(b + 1) * 16];
                let amax = blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let target = (amax / (6.0 * exp_gs)).max(1e-4);
                let best_sb = (1u8..0x7Fu8)
                    .min_by(|&a, &b| {
                        (fp8_e4m3_to_f32(a) - target)
                            .abs()
                            .total_cmp(&(fp8_e4m3_to_f32(b) - target).abs())
                    })
                    .unwrap_or(0x38);
                nv_s[r * (k / 16) + b] = best_sb;
                let sc = fp8_e4m3_to_f32(best_sb) * exp_gs;
                let inv_sc = if sc > 1e-12 { sc.recip() } else { 0.0 };
                let q_nib = |val: f32| -> u8 {
                    E2M1_LUT
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| {
                            (val * inv_sc - **a)
                                .abs()
                                .total_cmp(&(val * inv_sc - **b).abs())
                        })
                        .map_or(0, |(i, _)| i as u8)
                };
                for j in 0..8 {
                    nv_q[r * (k / 2) + b * 8 + j] =
                        (q_nib(blk[2 * j]) & 0x0F) | ((q_nib(blk[2 * j + 1]) & 0x0F) << 4);
                }
            }
            dequant_nvfp4_row(
                &nv_q[r * (k / 2)..(r + 1) * (k / 2)],
                &nv_s[r * (k / 16)..(r + 1) * (k / 16)],
                exp_gs,
                &mut ref_fp32[r * k..(r + 1) * k],
            );
        }

        let (q4d, s4d_b) = quantize_nvfp4_slab_to_absvq4d256(&nv_q, &nv_s, &gs2, n_rows, k, 8);
        let s4d: Vec<f16> = s4d_b
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c))
            .collect();
        let recon4d: Vec<f32> = (0..n_rows)
            .flat_map(|r| {
                dequant_row_absvq4d256(
                    &q4d[r * (k / 256) * 96..(r + 1) * (k / 256) * 96],
                    &s4d[r * (k >> 8)..(r + 1) * (k >> 8)],
                    ABSVQ_4D256_CB,
                    8,
                )
            })
            .collect();
        assert!(sqnr_db(&ref_fp32, &recon4d) > 16.0);

        let (q4096, s4096_b) = quantize_nvfp4_slab_to_absvq4096(&nv_q, &nv_s, &gs2, n_rows, k, 8);
        let s4096: Vec<f16> = s4096_b
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c))
            .collect();
        let recon4096: Vec<f32> = (0..n_rows)
            .flat_map(|r| {
                dequant_row_absvq4096(
                    &q4096[r * (k / 256) * 80..(r + 1) * (k / 256) * 80],
                    &s4096[r * (k >> 8)..(r + 1) * (k >> 8)],
                    ABSVQ_4096_CB,
                    8,
                )
            })
            .collect();
        assert!(sqnr_db(&ref_fp32, &recon4096) > 13.0);
    }
}
