//! Runtime output-space directional ablation (`edit.safetensors`) for Qwen 4 MoE checkpoints.

use std::{path::Path, sync::Arc};

use anyhow::{Context as _, bail, ensure};
use cudarc::driver::{CudaSlice, CudaStream};
use safetensors::{Dtype, SafeTensors};
use siphon::{Qwen4Config, Qwen4LayerType};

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
