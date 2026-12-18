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

/// Universal 4096-entry 8D unsigned Gaussian codebook (`u8` fixed-point, scale `1/64`, 32 KiB).
///
/// Trained strictly on synthetic `|N(0, 1)|^8` Gaussian noise (zero model data / zero domain bias).
pub const ABSVQ_4096_CB: &[u8; 4096 * 8] = include_bytes!("../assets/absvq8d_u8_k4096.bin");

/// 9-point multi-start scale grid for AbsVQ coordinate-descent encoding (`GRID=9, CD=2`).
pub const ABSVQ_SCALE_GRID9: [f32; 9] = [0.82, 0.88, 0.93, 0.97, 1.00, 1.03, 1.07, 1.13, 1.20];

/// DSA KV cache storage precision for Mistral 5 (`NemoChonk`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mistral5KvPrecision {
    /// Exact BF16 K/V cache (`1,024 B/tok/layer`).
    #[default]
    Bf16,
    /// Block-16 NVFP4 (`E2M1` nibbles + `F16` scales, `320 B/tok/layer` + `132 B` FP8 indexer; `KL ~ 0.0058`).
    Nvfp4,
    /// Zero-copy PCIe UVA host-pinned block-16 NVFP4 K/V (`0 B` VRAM for K/V, `132 B/tok/layer` FP8 indexer
    /// in VRAM -> unlocks 256K–1M context inside 32 GB RTX 5090 with `< 0.2 ms` sparse top-2048 fetch).
    Nvfp4Host,
}

/// Per-matrix (`W1` or `W2`) storage format for Mistral 5 routed MoE experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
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
}

/// High-level routed MoE precision preset for Mistral 5 (`NemoChonk`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mistral5MoePrecision {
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

impl Mistral5MoePrecision {
    /// Parses a CLI `--experts` string into a [`Mistral5MoePrecision`].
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

/// Decodes a single FP8 E4M3FN byte into `f32` (matches `fp8_e4m3_to_float` in `stdlib/mistral5.lam`).
#[must_use]
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0f;
    let mant = b & 0x07;
    if exp == 0 {
        sign * f32::from(mant) * 0.001_953_125
    } else {
        let bits = ((u32::from(exp) + 120) << 23) | (u32::from(mant) << 20);
        sign * f32::from_bits(bits)
    }
}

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

/// E2M1 dequantization LUT matching OCP MXFP4 / NVFP4.
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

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
        (best_idx as u16, sgn)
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
    }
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
    }
}
