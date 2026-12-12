//! Hugging Face Safetensors checkpoint loader for Apple Silicon Metal with optional on-the-fly
//! block-32 Q4 (`Int4G32`) quantization.

use std::{fmt, str::FromStr};

use anyhow::{bail, ensure};
use half::{bf16, f16};
use rayon::prelude::*;
use safetensors::Dtype;
use serde::{Deserialize, Serialize};

use crate::{Q4_BLOCK_SIZE, Q4_G64_BLOCK_SIZE, Q4Block, Q4G64Block, Q4G64ScaleBias};

/// Maximum attention head dimension supported by the Metal RoPE / GQA kernels.
pub const MAX_METAL_HEAD_DIM: usize = 256;

/// Linear projection weight storage format on Apple Silicon unified memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MetalWeightFormat {
    /// Unified-memory IEEE 754 `f16` weights (`2 bytes/weight`).
    Fp16,
    /// On-the-fly block-32 symmetric 4-bit weights (`18 bytes / 32 weights = 4.5 bits/weight`).
    #[default]
    Q4,
    /// On-the-fly MLX-compatible affine group-64 4-bit weights (`w = q * scale + bias`,
    /// `32 B` nibbles + `4 B` f16 scale/bias = `36 B / 64 weights = 4.5 bits/weight`).
    Q4G64,
}

impl MetalWeightFormat {
    /// Short lowercase identifier for logs and CLI output.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Q4 => "q4",
            Self::Q4G64 => "q4-g64",
        }
    }
}

impl fmt::Display for MetalWeightFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

impl FromStr for MetalWeightFormat {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "fp16" | "f16" | "bf16" => Ok(Self::Fp16),
            "q4" | "int4" | "auto" => Ok(Self::Q4),
            "q4-g64" | "q4_g64" | "q4g64" | "int4-g64" => Ok(Self::Q4G64),
            other => bail!(
                "unsupported Metal weight format {other:?} (expected 'fp16', 'q4', or 'q4-g64')"
            ),
        }
    }
}

/// Summary metadata reported after loading a checkpoint onto Metal unified memory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetalLoadSummary {
    /// Number of loaded decoder layers.
    pub num_layers: usize,
    /// Weight storage format applied to linear projections.
    pub format: MetalWeightFormat,
    /// Total unified-memory bytes allocated for model weights.
    pub weight_bytes: usize,
    /// Whether `lm_head` was loaded from `model.embed_tokens.weight`.
    pub tied_lm_head: bool,
    /// Whether per-head QK-RMSNorm (`q_norm` / `k_norm`) weights were present.
    pub has_qk_norm: bool,
}

/// Decodes a raw safetensors payload (`F32`, `F16`, or `BF16`) into `f32` values.
pub fn decode_tensor_to_f32(
    dtype: Dtype,
    raw: &[u8],
    expected_len: usize,
    name: &str,
) -> anyhow::Result<Vec<f32>> {
    match dtype {
        Dtype::F32 => {
            ensure!(
                raw.len() == expected_len * 4,
                "tensor {name} F32 byte length {} != expected {}",
                raw.len(),
                expected_len * 4
            );
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect())
        }
        Dtype::F16 => {
            ensure!(
                raw.len() == expected_len * 2,
                "tensor {name} F16 byte length {} != expected {}",
                raw.len(),
                expected_len * 2
            );
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16::from_le_bytes(c).to_f32())
                .collect())
        }
        Dtype::BF16 => {
            ensure!(
                raw.len() == expected_len * 2,
                "tensor {name} BF16 byte length {} != expected {}",
                raw.len(),
                expected_len * 2
            );
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_le_bytes(c).to_f32())
                .collect())
        }
        other => bail!("unsupported safetensors dtype {other:?} for tensor {name}"),
    }
}

/// Decodes a raw safetensors payload (`F32`, `F16`, or `BF16`) into IEEE 754 `f16` bit patterns.
pub fn decode_tensor_to_f16_bits(
    dtype: Dtype,
    raw: &[u8],
    expected_len: usize,
    name: &str,
) -> anyhow::Result<Vec<u16>> {
    match dtype {
        Dtype::F16 => {
            ensure!(
                raw.len() == expected_len * 2,
                "tensor {name} F16 byte length {} != expected {}",
                raw.len(),
                expected_len * 2
            );
            Ok(raw
                .par_chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect())
        }
        Dtype::BF16 => {
            ensure!(
                raw.len() == expected_len * 2,
                "tensor {name} BF16 byte length {} != expected {}",
                raw.len(),
                expected_len * 2
            );
            Ok(raw
                .par_chunks_exact(2)
                .map(|c| f16::from_f32(bf16::from_le_bytes([c[0], c[1]]).to_f32()).to_bits())
                .collect())
        }
        Dtype::F32 => {
            ensure!(
                raw.len() == expected_len * 4,
                "tensor {name} F32 byte length {} != expected {}",
                raw.len(),
                expected_len * 4
            );
            Ok(raw
                .par_chunks_exact(4)
                .map(|c| f16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_bits())
                .collect())
        }
        other => bail!("unsupported safetensors dtype {other:?} for tensor {name}"),
    }
}

/// Quantizes a 2D safetensors weight matrix `[out_features, in_features]` directly from its
/// memory-mapped bytes (`F32`, `F16`, or `BF16`) into block-32 [`Q4Block`]s in parallel.
pub fn quantize_raw_tensor_to_q4(
    dtype: Dtype,
    raw: &[u8],
    out_features: usize,
    in_features: usize,
    name: &str,
) -> anyhow::Result<Vec<Q4Block>> {
    ensure!(
        in_features.is_multiple_of(Q4_BLOCK_SIZE),
        "tensor {name} in_features ({in_features}) must be divisible by {Q4_BLOCK_SIZE} for Q4"
    );
    let elem_bytes = match dtype {
        Dtype::F32 => 4usize,
        Dtype::F16 | Dtype::BF16 => 2usize,
        other => bail!("unsupported safetensors dtype {other:?} for tensor {name}"),
    };
    let expected_bytes = out_features
        .checked_mul(in_features)
        .and_then(|n| n.checked_mul(elem_bytes))
        .ok_or_else(|| anyhow::anyhow!("byte length overflow for tensor {name}"))?;
    ensure!(
        raw.len() == expected_bytes,
        "tensor {name} byte length {} != expected {expected_bytes}",
        raw.len()
    );

    let block_raw_bytes = Q4_BLOCK_SIZE * elem_bytes;
    let blocks: Vec<Q4Block> = raw
        .par_chunks_exact(block_raw_bytes)
        .map(|chunk| {
            let mut vals = [0.0_f32; Q4_BLOCK_SIZE];
            match dtype {
                Dtype::F32 => {
                    for (dst, &c) in vals.iter_mut().zip(chunk.as_chunks::<4>().0) {
                        *dst = f32::from_le_bytes(c);
                    }
                }
                Dtype::F16 => {
                    for (dst, &c) in vals.iter_mut().zip(chunk.as_chunks::<2>().0) {
                        *dst = f16::from_le_bytes(c).to_f32();
                    }
                }
                Dtype::BF16 => {
                    for (dst, &c) in vals.iter_mut().zip(chunk.as_chunks::<2>().0) {
                        *dst = bf16::from_le_bytes(c).to_f32();
                    }
                }
                _ => unreachable!("checked above"),
            }
            Q4Block::quantize(&vals)
        })
        .collect();
    Ok(blocks)
}

/// Quantizes a 2D safetensors weight matrix `[out_features, in_features]` directly from its
/// memory-mapped bytes (`F32`, `F16`, or `BF16`) into split-array MLX-compatible affine group-64
/// `Q4G64` buffers (`qs: [out, in/8] u32`, `scales_biases: [out, in/64] Q4G64ScaleBias`).
pub fn quantize_raw_tensor_to_q4_g64(
    dtype: Dtype,
    raw: &[u8],
    out_features: usize,
    in_features: usize,
    name: &str,
) -> anyhow::Result<(Vec<u32>, Vec<Q4G64ScaleBias>)> {
    ensure!(
        in_features.is_multiple_of(Q4_G64_BLOCK_SIZE),
        "tensor {name} in_features ({in_features}) must be divisible by {Q4_G64_BLOCK_SIZE} for Q4G64"
    );
    let elem_bytes = match dtype {
        Dtype::F32 => 4usize,
        Dtype::F16 | Dtype::BF16 => 2usize,
        other => bail!("unsupported safetensors dtype {other:?} for tensor {name}"),
    };
    let expected_bytes = out_features
        .checked_mul(in_features)
        .and_then(|n| n.checked_mul(elem_bytes))
        .ok_or_else(|| anyhow::anyhow!("byte length overflow for tensor {name}"))?;
    ensure!(
        raw.len() == expected_bytes,
        "tensor {name} byte length {} != expected {expected_bytes}",
        raw.len()
    );

    let group_raw_bytes = Q4_G64_BLOCK_SIZE * elem_bytes;
    let blocks: Vec<Q4G64Block> = raw
        .par_chunks_exact(group_raw_bytes)
        .map(|chunk| {
            let mut vals = [0.0_f32; Q4_G64_BLOCK_SIZE];
            match dtype {
                Dtype::F32 => {
                    for (dst, &c) in vals.iter_mut().zip(chunk.as_chunks::<4>().0) {
                        *dst = f32::from_le_bytes(c);
                    }
                }
                Dtype::F16 => {
                    for (dst, &c) in vals.iter_mut().zip(chunk.as_chunks::<2>().0) {
                        *dst = f16::from_le_bytes(c).to_f32();
                    }
                }
                Dtype::BF16 => {
                    for (dst, &c) in vals.iter_mut().zip(chunk.as_chunks::<2>().0) {
                        *dst = bf16::from_le_bytes(c).to_f32();
                    }
                }
                _ => unreachable!("checked above"),
            }
            Q4G64Block::quantize(&vals)
        })
        .collect();

    let mut qs = Vec::with_capacity(blocks.len() * 8);
    let mut sb = Vec::with_capacity(blocks.len());
    for blk in &blocks {
        qs.extend_from_slice(&blk.qs);
        sb.push(blk.scale_bias());
    }
    Ok((qs, sb))
}

#[cfg(target_os = "macos")]
mod macos {
    use std::{fs, path::Path};

    use anyhow::{Context as _, bail, ensure};
    use half::f16;
    use rayon::prelude::*;
    use siphon::{Checkpoint, TransformerConfig};

    use super::{
        MAX_METAL_HEAD_DIM, MetalLoadSummary, MetalWeightFormat, decode_tensor_to_f16_bits,
        decode_tensor_to_f32, quantize_raw_tensor_to_q4, quantize_raw_tensor_to_q4_g64,
    };
    use crate::{
        Q4_BLOCK_BYTES, Q4_BLOCK_SIZE, Q4_G64_BLOCK_SIZE, Q4Block, Q4G64ScaleBias,
        ffi::{MetalBuffer, MetalDevice},
    };

    /// One 2D linear projection weight matrix resident in Apple Silicon unified memory.
    pub(crate) enum MetalLinearWeight {
        Fp16 {
            buf: MetalBuffer,
            in_features: usize,
            out_features: usize,
        },
        Q4 {
            buf: MetalBuffer,
            in_features: usize,
            out_features: usize,
            blocks_per_row: usize,
        },
        Q4G64 {
            qs_buf: MetalBuffer,
            sb_buf: MetalBuffer,
            in_features: usize,
            out_features: usize,
            groups_per_row: usize,
        },
    }

    impl MetalLinearWeight {
        #[must_use]
        pub(crate) const fn byte_len(&self) -> usize {
            match self {
                Self::Fp16 { buf, .. } | Self::Q4 { buf, .. } => buf.byte_len(),
                Self::Q4G64 { qs_buf, sb_buf, .. } => qs_buf.byte_len() + sb_buf.byte_len(),
            }
        }
    }

    /// LM head projection storage (either tied to `embed_tokens` in F16 or owned F16/Q4 matrix).
    pub(crate) enum LmHeadWeight {
        TiedEmbedFp16,
        Owned(MetalLinearWeight),
    }

    /// All GPU weight buffers for one transformer decoder layer.
    pub(crate) struct MetalLayerWeights {
        pub(crate) input_layernorm: MetalBuffer,
        pub(crate) q_proj: MetalLinearWeight,
        pub(crate) q_bias: Option<MetalBuffer>,
        pub(crate) k_proj: MetalLinearWeight,
        pub(crate) k_bias: Option<MetalBuffer>,
        pub(crate) v_proj: MetalLinearWeight,
        pub(crate) v_bias: Option<MetalBuffer>,
        pub(crate) q_norm: Option<MetalBuffer>,
        pub(crate) k_norm: Option<MetalBuffer>,
        pub(crate) o_proj: MetalLinearWeight,
        pub(crate) o_bias: Option<MetalBuffer>,
        pub(crate) post_attention_layernorm: MetalBuffer,
        pub(crate) gate_proj: MetalLinearWeight,
        pub(crate) up_proj: MetalLinearWeight,
        pub(crate) down_proj: MetalLinearWeight,
    }

    /// Complete loaded transformer checkpoint on Apple Silicon unified memory.
    pub(crate) struct MetalModelWeights {
        pub(crate) config: TransformerConfig,
        pub(crate) intermediate_size: usize,
        pub(crate) one_plus_weight: bool,
        pub(crate) embed_scale: f32,
        pub(crate) embed_tokens: MetalBuffer,
        pub(crate) layers: Vec<MetalLayerWeights>,
        pub(crate) final_norm: MetalBuffer,
        pub(crate) lm_head: LmHeadWeight,
        pub(crate) summary: MetalLoadSummary,
    }

    fn upload_f32(device: &MetalDevice, data: &[f32]) -> anyhow::Result<MetalBuffer> {
        let mut buf = device.new_shared_buffer(std::mem::size_of_val(data))?;
        buf.write_slice(data)?;
        Ok(buf)
    }

    fn upload_u16(device: &MetalDevice, data: &[u16]) -> anyhow::Result<MetalBuffer> {
        let mut buf = device.new_shared_buffer(std::mem::size_of_val(data))?;
        buf.write_slice(data)?;
        Ok(buf)
    }

    fn upload_q4(device: &MetalDevice, data: &[Q4Block]) -> anyhow::Result<MetalBuffer> {
        let mut buf = device.new_shared_buffer(data.len() * Q4_BLOCK_BYTES)?;
        buf.write_slice(data)?;
        Ok(buf)
    }

    fn upload_u32(device: &MetalDevice, data: &[u32]) -> anyhow::Result<MetalBuffer> {
        let mut buf = device.new_shared_buffer(std::mem::size_of_val(data))?;
        buf.write_slice(data)?;
        Ok(buf)
    }

    fn upload_sb(device: &MetalDevice, data: &[Q4G64ScaleBias]) -> anyhow::Result<MetalBuffer> {
        let mut buf = device.new_shared_buffer(std::mem::size_of_val(data))?;
        buf.write_slice(data)?;
        Ok(buf)
    }

    fn load_1d_f32(
        device: &MetalDevice,
        ckpt: &Checkpoint,
        name: &str,
        expected_len: usize,
    ) -> anyhow::Result<MetalBuffer> {
        let entry = ckpt
            .get(name)
            .with_context(|| format!("missing required tensor {name:?}"))?;
        ensure!(
            entry.shape == [expected_len],
            "tensor {name} shape {:?} != [{expected_len}]",
            entry.shape
        );
        let vals = decode_tensor_to_f32(entry.dtype, ckpt.bytes(entry), expected_len, name)?;
        upload_f32(device, &vals)
    }

    fn load_optional_1d_f32(
        device: &MetalDevice,
        ckpt: &Checkpoint,
        name: &str,
        expected_len: usize,
    ) -> anyhow::Result<Option<MetalBuffer>> {
        let Some(entry) = ckpt.get(name) else {
            return Ok(None);
        };
        ensure!(
            entry.shape == [expected_len],
            "tensor {name} shape {:?} != [{expected_len}]",
            entry.shape
        );
        let vals = decode_tensor_to_f32(entry.dtype, ckpt.bytes(entry), expected_len, name)?;
        Ok(Some(upload_f32(device, &vals)?))
    }

    fn load_linear(
        device: &MetalDevice,
        ckpt: &Checkpoint,
        name: &str,
        out_features: usize,
        in_features: usize,
        format: MetalWeightFormat,
    ) -> anyhow::Result<MetalLinearWeight> {
        let entry = ckpt
            .get(name)
            .with_context(|| format!("missing required tensor {name:?}"))?;
        ensure!(
            entry.shape == [out_features, in_features],
            "tensor {name} shape {:?} != [{out_features}, {in_features}]",
            entry.shape
        );
        let raw = ckpt.bytes(entry);
        match format {
            MetalWeightFormat::Q4G64 if in_features.is_multiple_of(Q4_G64_BLOCK_SIZE) => {
                let (qs, sb) = quantize_raw_tensor_to_q4_g64(
                    entry.dtype,
                    raw,
                    out_features,
                    in_features,
                    name,
                )?;
                let qs_buf = upload_u32(device, &qs)?;
                let sb_buf = upload_sb(device, &sb)?;
                Ok(MetalLinearWeight::Q4G64 {
                    qs_buf,
                    sb_buf,
                    in_features,
                    out_features,
                    groups_per_row: in_features / Q4_G64_BLOCK_SIZE,
                })
            }
            MetalWeightFormat::Q4 | MetalWeightFormat::Q4G64
                if in_features.is_multiple_of(Q4_BLOCK_SIZE) =>
            {
                let blocks =
                    quantize_raw_tensor_to_q4(entry.dtype, raw, out_features, in_features, name)?;
                let buf = upload_q4(device, &blocks)?;
                Ok(MetalLinearWeight::Q4 {
                    buf,
                    in_features,
                    out_features,
                    blocks_per_row: in_features / Q4_BLOCK_SIZE,
                })
            }
            MetalWeightFormat::Fp16 | MetalWeightFormat::Q4 | MetalWeightFormat::Q4G64 => {
                let bits =
                    decode_tensor_to_f16_bits(entry.dtype, raw, out_features * in_features, name)?;
                let buf = upload_u16(device, &bits)?;
                Ok(MetalLinearWeight::Fp16 {
                    buf,
                    in_features,
                    out_features,
                })
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "generates deterministic synthetic linear weights across Fp16, Q4, and Q4G64"
    )]
    fn synthetic_linear(
        device: &MetalDevice,
        out_features: usize,
        in_features: usize,
        format: MetalWeightFormat,
        seed: u64,
    ) -> anyhow::Result<MetalLinearWeight> {
        match format {
            MetalWeightFormat::Q4G64 if in_features.is_multiple_of(Q4_G64_BLOCK_SIZE) => {
                let groups_per_row = in_features / Q4_G64_BLOCK_SIZE;
                let total_groups = out_features * groups_per_row;
                let total_words = total_groups * 8;
                let qs: Vec<u32> = (0..total_words)
                    .into_par_iter()
                    .map(|idx| {
                        let mix = (idx as u64)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .wrapping_add(seed);
                        (mix >> 32) as u32 ^ (mix as u32)
                    })
                    .collect();
                let sb: Vec<Q4G64ScaleBias> = (0..total_groups)
                    .into_par_iter()
                    .map(|idx| {
                        let mix = (idx as u64)
                            .wrapping_mul(0x517C_C1B7_2722_0A95)
                            .wrapping_add(seed);
                        let scale = f16::from_f32((((mix & 0x3F) as f32) + 1.0) * 0.0005).to_bits();
                        let bias =
                            f16::from_f32(-(((mix >> 8) & 0x3F) as f32 + 1.0) * 0.0035).to_bits();
                        Q4G64ScaleBias {
                            scale_bits: scale,
                            bias_bits: bias,
                        }
                    })
                    .collect();
                let qs_buf = upload_u32(device, &qs)?;
                let sb_buf = upload_sb(device, &sb)?;
                Ok(MetalLinearWeight::Q4G64 {
                    qs_buf,
                    sb_buf,
                    in_features,
                    out_features,
                    groups_per_row,
                })
            }
            MetalWeightFormat::Q4 | MetalWeightFormat::Q4G64
                if in_features.is_multiple_of(Q4_BLOCK_SIZE) =>
            {
                let blocks_per_row = in_features / Q4_BLOCK_SIZE;
                let total_blocks = out_features * blocks_per_row;
                let blocks: Vec<Q4Block> = (0..total_blocks)
                    .into_par_iter()
                    .map(|idx| {
                        let mix = (idx as u64)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .wrapping_add(seed);
                        let scale = f16::from_f32((((mix & 0x3F) as f32) + 1.0) * 0.0005).to_bits();
                        let b0 = (mix >> 8) as u8;
                        let b1 = (mix >> 16) as u8;
                        Q4Block {
                            scale_bits: scale,
                            qs: [
                                b0,
                                b1,
                                b0 ^ 0x5A,
                                b1 ^ 0xA5,
                                b0.wrapping_add(17),
                                b1.wrapping_add(31),
                                b0 ^ 0x3C,
                                b1 ^ 0xC3,
                                b0.wrapping_add(7),
                                b1.wrapping_add(13),
                                b0 ^ 0x69,
                                b1 ^ 0x96,
                                b0.wrapping_add(23),
                                b1.wrapping_add(41),
                                b0 ^ 0x1E,
                                b1 ^ 0xE1,
                            ],
                        }
                    })
                    .collect();
                let buf = upload_q4(device, &blocks)?;
                Ok(MetalLinearWeight::Q4 {
                    buf,
                    in_features,
                    out_features,
                    blocks_per_row,
                })
            }
            MetalWeightFormat::Fp16 | MetalWeightFormat::Q4 | MetalWeightFormat::Q4G64 => {
                let total = out_features * in_features;
                let bits: Vec<u16> = (0..total)
                    .into_par_iter()
                    .map(|idx| {
                        let mix = (idx as u64)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .wrapping_add(seed);
                        let v = ((((mix >> 48) as u32) as f32) / 65536.0 - 0.5) * 0.04;
                        f16::from_f32(v).to_bits()
                    })
                    .collect();
                let buf = upload_u16(device, &bits)?;
                Ok(MetalLinearWeight::Fp16 {
                    buf,
                    in_features,
                    out_features,
                })
            }
        }
    }

    impl MetalModelWeights {
        /// Loads a standard Hugging Face dense transformer checkpoint (`config.json` +
        /// `*.safetensors`) onto Apple Silicon unified memory.
        #[expect(
            clippy::too_many_lines,
            reason = "validates config, loads embedding, all decoder layers, norms, biases, and LM head"
        )]
        pub(crate) fn load_from_dir(
            device: &MetalDevice,
            model_dir: &Path,
            format: MetalWeightFormat,
        ) -> anyhow::Result<Self> {
            let config_path = model_dir.join("config.json");
            let config_text = fs::read_to_string(&config_path)
                .with_context(|| format!("reading {}", config_path.display()))?;
            let config = TransformerConfig::from_json_str(&config_text)
                .with_context(|| format!("parsing {}", config_path.display()))?;

            if config.num_experts.is_some() {
                bail!(
                    "MoE architecture {:?} is not yet supported by MetalTransformerModel \
                     (supported dense transformers: llama, qwen2, qwen3, mistral, gemma)",
                    config.model_type
                );
            }

            let head_dim = config.head_dim();
            ensure!(
                head_dim <= MAX_METAL_HEAD_DIM && head_dim.is_multiple_of(2),
                "unsupported head_dim {head_dim} (must be even and <= {MAX_METAL_HEAD_DIM})"
            );

            let ckpt = Checkpoint::open(model_dir)?;
            let hidden = config.hidden_size;
            let num_layers = config.num_hidden_layers;
            let vocab = config.vocab_size;
            let q_dim = config.num_attention_heads * head_dim;
            let kv_dim = config.kv_heads() * head_dim;

            let intermediate_size = if let Some(w) = config.intermediate_size {
                w
            } else {
                let gate0 = ckpt
                    .get("model.layers.0.mlp.gate_proj.weight")
                    .context("config.json omits intermediate_size and model.layers.0.mlp.gate_proj.weight is missing")?;
                ensure!(
                    gate0.shape.len() == 2 && gate0.shape[1] == hidden,
                    "unexpected gate_proj shape {:?}",
                    gate0.shape
                );
                gate0.shape[0]
            };

            let is_gemma = config.model_type.starts_with("gemma");
            let one_plus_weight = is_gemma;
            let embed_scale = if is_gemma {
                (hidden as f32).sqrt()
            } else {
                1.0
            };

            let mut weight_bytes = 0usize;

            // 1. Token embeddings (stored in unified-memory F16)
            let embed_entry = ckpt
                .get("model.embed_tokens.weight")
                .context("missing required tensor \"model.embed_tokens.weight\"")?;
            ensure!(
                embed_entry.shape == [vocab, hidden],
                "model.embed_tokens.weight shape {:?} != [{vocab}, {hidden}]",
                embed_entry.shape
            );
            let embed_bits = decode_tensor_to_f16_bits(
                embed_entry.dtype,
                ckpt.bytes(embed_entry),
                vocab * hidden,
                "model.embed_tokens.weight",
            )?;
            let embed_tokens = upload_u16(device, &embed_bits)?;
            weight_bytes += embed_tokens.byte_len();

            // 2. Decoder layers
            let mut layers = Vec::with_capacity(num_layers);
            let mut has_qk_norm = false;
            for i in 0..num_layers {
                let pfx = format!("model.layers.{i}");
                let input_layernorm = load_1d_f32(
                    device,
                    &ckpt,
                    &format!("{pfx}.input_layernorm.weight"),
                    hidden,
                )?;
                let q_proj = load_linear(
                    device,
                    &ckpt,
                    &format!("{pfx}.self_attn.q_proj.weight"),
                    q_dim,
                    hidden,
                    format,
                )?;
                let q_bias = load_optional_1d_f32(
                    device,
                    &ckpt,
                    &format!("{pfx}.self_attn.q_proj.bias"),
                    q_dim,
                )?;
                let k_proj = load_linear(
                    device,
                    &ckpt,
                    &format!("{pfx}.self_attn.k_proj.weight"),
                    kv_dim,
                    hidden,
                    format,
                )?;
                let k_bias = load_optional_1d_f32(
                    device,
                    &ckpt,
                    &format!("{pfx}.self_attn.k_proj.bias"),
                    kv_dim,
                )?;
                let v_proj = load_linear(
                    device,
                    &ckpt,
                    &format!("{pfx}.self_attn.v_proj.weight"),
                    kv_dim,
                    hidden,
                    format,
                )?;
                let v_bias = load_optional_1d_f32(
                    device,
                    &ckpt,
                    &format!("{pfx}.self_attn.v_proj.bias"),
                    kv_dim,
                )?;
                let q_norm = load_optional_1d_f32(
                    device,
                    &ckpt,
                    &format!("{pfx}.self_attn.q_norm.weight"),
                    head_dim,
                )?;
                let k_norm = load_optional_1d_f32(
                    device,
                    &ckpt,
                    &format!("{pfx}.self_attn.k_norm.weight"),
                    head_dim,
                )?;
                ensure!(
                    q_norm.is_some() == k_norm.is_some(),
                    "layer {i} has only one of q_norm/k_norm"
                );
                if q_norm.is_some() {
                    has_qk_norm = true;
                }
                let o_proj = load_linear(
                    device,
                    &ckpt,
                    &format!("{pfx}.self_attn.o_proj.weight"),
                    hidden,
                    q_dim,
                    format,
                )?;
                let o_bias = load_optional_1d_f32(
                    device,
                    &ckpt,
                    &format!("{pfx}.self_attn.o_proj.bias"),
                    hidden,
                )?;
                let post_attention_layernorm = load_1d_f32(
                    device,
                    &ckpt,
                    &format!("{pfx}.post_attention_layernorm.weight"),
                    hidden,
                )?;
                let gate_proj = load_linear(
                    device,
                    &ckpt,
                    &format!("{pfx}.mlp.gate_proj.weight"),
                    intermediate_size,
                    hidden,
                    format,
                )?;
                let up_proj = load_linear(
                    device,
                    &ckpt,
                    &format!("{pfx}.mlp.up_proj.weight"),
                    intermediate_size,
                    hidden,
                    format,
                )?;
                let down_proj = load_linear(
                    device,
                    &ckpt,
                    &format!("{pfx}.mlp.down_proj.weight"),
                    hidden,
                    intermediate_size,
                    format,
                )?;

                weight_bytes += input_layernorm.byte_len()
                    + q_proj.byte_len()
                    + q_bias.as_ref().map_or(0, MetalBuffer::byte_len)
                    + k_proj.byte_len()
                    + k_bias.as_ref().map_or(0, MetalBuffer::byte_len)
                    + v_proj.byte_len()
                    + v_bias.as_ref().map_or(0, MetalBuffer::byte_len)
                    + q_norm.as_ref().map_or(0, MetalBuffer::byte_len)
                    + k_norm.as_ref().map_or(0, MetalBuffer::byte_len)
                    + o_proj.byte_len()
                    + o_bias.as_ref().map_or(0, MetalBuffer::byte_len)
                    + post_attention_layernorm.byte_len()
                    + gate_proj.byte_len()
                    + up_proj.byte_len()
                    + down_proj.byte_len();

                layers.push(MetalLayerWeights {
                    input_layernorm,
                    q_proj,
                    q_bias,
                    k_proj,
                    k_bias,
                    v_proj,
                    v_bias,
                    q_norm,
                    k_norm,
                    o_proj,
                    o_bias,
                    post_attention_layernorm,
                    gate_proj,
                    up_proj,
                    down_proj,
                });
            }

            // 3. Final RMSNorm
            let final_norm = load_1d_f32(device, &ckpt, "model.norm.weight", hidden)?;
            weight_bytes += final_norm.byte_len();

            // 4. LM Head (or tied to embed_tokens)
            let has_explicit_lm_head = ckpt.get("lm_head.weight").is_some();
            let tied_lm_head = config.tie_word_embeddings || !has_explicit_lm_head;
            let lm_head = if !tied_lm_head {
                let w = load_linear(device, &ckpt, "lm_head.weight", vocab, hidden, format)?;
                weight_bytes += w.byte_len();
                LmHeadWeight::Owned(w)
            } else if format == MetalWeightFormat::Q4G64 && hidden.is_multiple_of(Q4_G64_BLOCK_SIZE)
            {
                let w = load_linear(
                    device,
                    &ckpt,
                    "model.embed_tokens.weight",
                    vocab,
                    hidden,
                    MetalWeightFormat::Q4G64,
                )?;
                weight_bytes += w.byte_len();
                LmHeadWeight::Owned(w)
            } else if matches!(format, MetalWeightFormat::Q4 | MetalWeightFormat::Q4G64)
                && hidden.is_multiple_of(Q4_BLOCK_SIZE)
            {
                let w = load_linear(
                    device,
                    &ckpt,
                    "model.embed_tokens.weight",
                    vocab,
                    hidden,
                    MetalWeightFormat::Q4,
                )?;
                weight_bytes += w.byte_len();
                LmHeadWeight::Owned(w)
            } else {
                LmHeadWeight::TiedEmbedFp16
            };

            let summary = MetalLoadSummary {
                num_layers,
                format,
                weight_bytes,
                tied_lm_head,
                has_qk_norm,
            };

            Ok(Self {
                config,
                intermediate_size,
                one_plus_weight,
                embed_scale,
                embed_tokens,
                layers,
                final_norm,
                lm_head,
                summary,
            })
        }

        /// Builds deterministic synthetic weights directly in unified memory for benchmarking
        /// large real-world architectures (e.g. Qwen3-4B / Llama-3-8B) without writing multi-GB
        /// temporary files to disk.
        #[expect(
            clippy::too_many_lines,
            reason = "allocates all transformer layer weights directly into unified memory"
        )]
        pub(crate) fn new_synthetic(
            device: &MetalDevice,
            config: TransformerConfig,
            format: MetalWeightFormat,
        ) -> anyhow::Result<Self> {
            config.validate()?;
            let head_dim = config.head_dim();
            ensure!(
                head_dim <= MAX_METAL_HEAD_DIM && head_dim.is_multiple_of(2),
                "unsupported head_dim {head_dim} (must be even and <= {MAX_METAL_HEAD_DIM})"
            );
            let hidden = config.hidden_size;
            let num_layers = config.num_hidden_layers;
            let vocab = config.vocab_size;
            let q_dim = config.num_attention_heads * head_dim;
            let kv_dim = config.kv_heads() * head_dim;
            let intermediate_size = config
                .intermediate_size
                .context("synthetic TransformerConfig must set intermediate_size")?;
            let is_qwen3 = config.model_type == "qwen3";

            let mut weight_bytes = 0usize;

            let embed_bits: Vec<u16> = (0..vocab * hidden)
                .into_par_iter()
                .map(|idx| {
                    let v = (((idx % 1021) as f32) / 1021.0 - 0.5) * 0.08;
                    f16::from_f32(v).to_bits()
                })
                .collect();
            let embed_tokens = upload_u16(device, &embed_bits)?;
            weight_bytes += embed_tokens.byte_len();

            let ones_hidden = vec![1.0_f32; hidden];
            let ones_head = vec![1.0_f32; head_dim];

            let mut layers = Vec::with_capacity(num_layers);
            for i in 0..num_layers {
                let s = (i as u64).wrapping_mul(1009) + 17;
                let input_layernorm = upload_f32(device, &ones_hidden)?;
                let q_proj = synthetic_linear(device, q_dim, hidden, format, s + 1)?;
                let k_proj = synthetic_linear(device, kv_dim, hidden, format, s + 2)?;
                let v_proj = synthetic_linear(device, kv_dim, hidden, format, s + 3)?;
                let (q_norm, k_norm) = if is_qwen3 {
                    (
                        Some(upload_f32(device, &ones_head)?),
                        Some(upload_f32(device, &ones_head)?),
                    )
                } else {
                    (None, None)
                };
                let o_proj = synthetic_linear(device, hidden, q_dim, format, s + 4)?;
                let post_attention_layernorm = upload_f32(device, &ones_hidden)?;
                let gate_proj = synthetic_linear(device, intermediate_size, hidden, format, s + 5)?;
                let up_proj = synthetic_linear(device, intermediate_size, hidden, format, s + 6)?;
                let down_proj = synthetic_linear(device, hidden, intermediate_size, format, s + 7)?;

                weight_bytes += input_layernorm.byte_len()
                    + q_proj.byte_len()
                    + k_proj.byte_len()
                    + v_proj.byte_len()
                    + q_norm.as_ref().map_or(0, MetalBuffer::byte_len)
                    + k_norm.as_ref().map_or(0, MetalBuffer::byte_len)
                    + o_proj.byte_len()
                    + post_attention_layernorm.byte_len()
                    + gate_proj.byte_len()
                    + up_proj.byte_len()
                    + down_proj.byte_len();

                layers.push(MetalLayerWeights {
                    input_layernorm,
                    q_proj,
                    q_bias: None,
                    k_proj,
                    k_bias: None,
                    v_proj,
                    v_bias: None,
                    q_norm,
                    k_norm,
                    o_proj,
                    o_bias: None,
                    post_attention_layernorm,
                    gate_proj,
                    up_proj,
                    down_proj,
                });
            }

            let final_norm = upload_f32(device, &ones_hidden)?;
            weight_bytes += final_norm.byte_len();

            let lm_head = if config.tie_word_embeddings && format == MetalWeightFormat::Fp16 {
                LmHeadWeight::TiedEmbedFp16
            } else {
                let w = synthetic_linear(device, vocab, hidden, format, 0xDEAD_BEEF)?;
                weight_bytes += w.byte_len();
                LmHeadWeight::Owned(w)
            };

            let summary = MetalLoadSummary {
                num_layers,
                format,
                weight_bytes,
                tied_lm_head: config.tie_word_embeddings,
                has_qk_norm: is_qwen3,
            };

            Ok(Self {
                config,
                intermediate_size,
                one_plus_weight: false,
                embed_scale: 1.0,
                embed_tokens,
                layers,
                final_norm,
                lm_head,
                summary,
            })
        }
    }
}

#[cfg(target_os = "macos")]
pub(crate) use macos::{LmHeadWeight, MetalLinearWeight, MetalModelWeights};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_and_quantize_bf16_f16_f32_roundtrip() {
        let vals: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.03).collect();

        let f32_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let f16_bytes: Vec<u8> = vals
            .iter()
            .flat_map(|v| f16::from_f32(*v).to_le_bytes())
            .collect();
        let bf16_bytes: Vec<u8> = vals
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect();

        let d32 = decode_tensor_to_f32(Dtype::F32, &f32_bytes, 64, "t").unwrap();
        let d16 = decode_tensor_to_f32(Dtype::F16, &f16_bytes, 64, "t").unwrap();
        let dbf = decode_tensor_to_f32(Dtype::BF16, &bf16_bytes, 64, "t").unwrap();
        assert_eq!(d32, vals);
        for i in 0..64 {
            assert!((d16[i] - vals[i]).abs() < 2e-3);
            assert!((dbf[i] - vals[i]).abs() < 1e-2);
        }

        let q4_from_bf16 = quantize_raw_tensor_to_q4(Dtype::BF16, &bf16_bytes, 2, 32, "w").unwrap();
        assert_eq!(q4_from_bf16.len(), 2);
        let deq: Vec<f32> = q4_from_bf16
            .iter()
            .flat_map(|b| b.dequantize().into_iter())
            .collect();
        let max_err = vals
            .iter()
            .zip(&deq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 0.12, "BF16->Q4 max_err too high: {max_err}");

        assert_eq!(
            "q4-g64".parse::<MetalWeightFormat>().unwrap(),
            MetalWeightFormat::Q4G64
        );
        assert_eq!(
            "q4_g64".parse::<MetalWeightFormat>().unwrap(),
            MetalWeightFormat::Q4G64
        );
        assert_eq!(MetalWeightFormat::Q4G64.label(), "q4-g64");

        let (qs, sb) = quantize_raw_tensor_to_q4_g64(Dtype::BF16, &bf16_bytes, 1, 64, "w").unwrap();
        assert_eq!(qs.len(), 8);
        assert_eq!(sb.len(), 1);
        let blk = Q4G64Block {
            scale_bits: sb[0].scale_bits,
            bias_bits: sb[0].bias_bits,
            qs: qs.try_into().unwrap(),
        };
        let deq64 = blk.dequantize();
        let max_err64 = vals
            .iter()
            .zip(&deq64)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err64 < 0.10,
            "BF16->Q4G64 max_err too high: {max_err64}"
        );
    }
}
