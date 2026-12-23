//! Runtime LoRA adapter (`adapter_config.json` + `adapter_model.safetensors`) for Qwen 4 MoE
//! checkpoints.
//!
//! Mirrors [`super::abliteration::Qwen4Abliteration`]: applies unmerged low-rank deltas identically
//! across BF16, FP8-b128, and NVFP4 checkpoints with zero weight duplication, zero re-quantization
//! loss, zero per-step allocations, and full CUDA graph capture compatibility.

use std::{path::Path, sync::Arc};

use anyhow::{Result, ensure};
use cudarc::driver::{CudaSlice, CudaStream};
use half::bf16;
use siphon::{Qwen4Config, Qwen4LayerType};

use crate::lora::{LoraAdapter, LoraPair, LoraTargetModule};

/// Alignment for zero-padded LoRA rank on CUDA Tensor Core / GEMV BF16 paths.
///
/// Padding `rank` to a multiple of `32` satisfies both `Linear` (`K_ALIGN = 8`), Tensor Core
/// `16x16x32` MMA tiles, and 16-byte row alignment while preserving exact math (`[B, 0] @ [A; 0]`).
pub const QWEN4_LORA_RANK_ALIGN: usize = 32;

/// Maximum rows processed per LoRA scratch chunk (`256` covers `MAX_QWEN4_BATCH` and
/// `MAX_QWEN4_BATCH_VERIFY` in a single chunk for static CUDA graph capture; larger prefill chunks
/// loop in `256`-row slices).
pub const QWEN4_LORA_CHUNK_ROWS: usize = 256;

/// Device-resident zero-padded BF16 LoRA pair (`delta_y = (x @ A^T) @ B_scaled^T`).
#[derive(Debug)]
pub struct Qwen4LoraPair {
    /// Device BF16 `A` matrix `[padded_rank, in_features]`.
    pub a: CudaSlice<bf16>,
    /// Device BF16 pre-scaled `B` matrix `[out_features, padded_rank]`.
    pub b_scaled: CudaSlice<bf16>,
    /// Input width (`K`).
    pub in_features: usize,
    /// Output width (`N`).
    pub out_features: usize,
    /// Original adapter rank before zero-padding.
    pub rank: usize,
    /// Zero-padded rank (multiple of [`QWEN4_LORA_RANK_ALIGN`]).
    pub padded_rank: usize,
    /// Effective scale folded into `b_scaled`.
    pub scale: f32,
}

impl Qwen4LoraPair {
    fn upload(
        stream: &Arc<CudaStream>,
        pair: &LoraPair,
        expected_in: usize,
        expected_out: usize,
        label: &str,
    ) -> Result<Self> {
        ensure!(
            pair.in_features == expected_in && pair.out_features == expected_out,
            "Qwen 4 LoRA {label} has shape (in={}, out={}), expected (in={expected_in}, out={expected_out})",
            pair.in_features,
            pair.out_features
        );
        let (padded_rank, a_u16, b_u16) = pair.to_padded_bf16(QWEN4_LORA_RANK_ALIGN);
        let a_bf16: Vec<bf16> = a_u16.into_iter().map(bf16::from_bits).collect();
        let b_bf16: Vec<bf16> = b_u16.into_iter().map(bf16::from_bits).collect();
        Ok(Self {
            a: stream.clone_htod(&a_bf16)?,
            b_scaled: stream.clone_htod(&b_bf16)?,
            in_features: pair.in_features,
            out_features: pair.out_features,
            rank: pair.rank,
            padded_rank,
            scale: pair.scale,
        })
    }

    #[must_use]
    const fn device_bytes(&self) -> usize {
        (self.padded_rank * self.in_features + self.out_features * self.padded_rank) * 2
    }
}

/// Per-layer Qwen 4 LoRA targets (QSA, GDN, and shared expert projections).
#[derive(Debug, Default)]
pub struct Qwen4LayerLora {
    /// Full-attention gated `q_proj` (`[2 * q_dim, hidden]`).
    pub q_proj: Option<Qwen4LoraPair>,
    /// Full-attention `k_proj` (`[kv_dim, hidden]`).
    pub k_proj: Option<Qwen4LoraPair>,
    /// Full-attention `v_proj` (`[kv_dim, hidden]`).
    pub v_proj: Option<Qwen4LoraPair>,
    /// Full-attention `o_proj` (`[hidden, q_dim]`).
    pub o_proj: Option<Qwen4LoraPair>,
    /// Gated DeltaNet `linear_attn.out_proj` (`[hidden, v_dim]`).
    pub linear_attn_out_proj: Option<Qwen4LoraPair>,
    /// MoE `mlp.shared_expert.gate_proj` (`[shared_inter, hidden]`).
    pub shared_gate_proj: Option<Qwen4LoraPair>,
    /// MoE `mlp.shared_expert.up_proj` (`[shared_inter, hidden]`).
    pub shared_up_proj: Option<Qwen4LoraPair>,
    /// MoE `mlp.shared_expert.down_proj` (`[hidden, shared_inter]`).
    pub shared_down_proj: Option<Qwen4LoraPair>,
}

impl Qwen4LayerLora {
    /// Returns `true` if either `shared_gate_proj` or `shared_up_proj` has a LoRA adapter.
    ///
    /// When true, fused `shared_gate_up_swiglu` shortcuts are bypassed for this layer so the
    /// gate and up deltas can be applied before SwiGLU.
    #[must_use]
    pub const fn has_shared_gate_or_up(&self) -> bool {
        self.shared_gate_proj.is_some() || self.shared_up_proj.is_some()
    }

    /// Returns `true` if `linear_attn.out_proj` has a LoRA adapter.
    #[must_use]
    pub const fn has_gdn_out(&self) -> bool {
        self.linear_attn_out_proj.is_some()
    }

    #[must_use]
    const fn count(&self) -> usize {
        self.q_proj.is_some() as usize
            + self.k_proj.is_some() as usize
            + self.v_proj.is_some() as usize
            + self.o_proj.is_some() as usize
            + self.linear_attn_out_proj.is_some() as usize
            + self.shared_gate_proj.is_some() as usize
            + self.shared_up_proj.is_some() as usize
            + self.shared_down_proj.is_some() as usize
    }

    #[must_use]
    const fn device_bytes(&self) -> usize {
        const fn opt_bytes(opt: Option<&Qwen4LoraPair>) -> usize {
            match opt {
                Some(p) => p.device_bytes(),
                None => 0,
            }
        }
        opt_bytes(self.q_proj.as_ref())
            + opt_bytes(self.k_proj.as_ref())
            + opt_bytes(self.v_proj.as_ref())
            + opt_bytes(self.o_proj.as_ref())
            + opt_bytes(self.linear_attn_out_proj.as_ref())
            + opt_bytes(self.shared_gate_proj.as_ref())
            + opt_bytes(self.shared_up_proj.as_ref())
            + opt_bytes(self.shared_down_proj.as_ref())
    }
}

/// Pre-allocated device scratch buffers owned by [`Qwen4Lora`] (zero per-step allocations).
#[derive(Debug)]
pub(super) struct Qwen4LoraScratch {
    /// Rows per scratch chunk (`<= QWEN4_LORA_CHUNK_ROWS`).
    pub(super) max_rows: usize,
    /// Low-rank intermediate buffer `[max_rows, max_padded_rank]`.
    pub(super) mid: CudaSlice<bf16>,
    /// Output delta buffer `[max_rows, max_out_dim]`.
    pub(super) delta: CudaSlice<bf16>,
    /// Snapshot of base destination `[max_rows, max_out_dim]` for safe non-aliasing `mtp_fuse_add`.
    pub(super) copy: CudaSlice<bf16>,
}

impl Qwen4LoraScratch {
    fn alloc(
        stream: &Arc<CudaStream>,
        max_rows: usize,
        max_padded_rank: usize,
        max_out_dim: usize,
    ) -> Result<Self> {
        Ok(Self {
            max_rows,
            mid: stream.alloc_zeros::<bf16>((max_rows * max_padded_rank).max(1))?,
            delta: stream.alloc_zeros::<bf16>((max_rows * max_out_dim).max(1))?,
            copy: stream.alloc_zeros::<bf16>((max_rows * max_out_dim).max(1))?,
        })
    }

    #[must_use]
    fn device_bytes(&self) -> usize {
        (self.mid.len() + self.delta.len() + self.copy.len()) * 2
    }
}

/// Device-resident runtime LoRA adapter attached to [`super::Qwen4Model`].
#[derive(Debug)]
pub struct Qwen4Lora {
    /// Per-layer adapters indexed by `0..num_hidden_layers`.
    pub layers: Vec<Qwen4LayerLora>,
    /// Pre-allocated scratch buffers reused across all layers and steps.
    pub(super) scratch: Qwen4LoraScratch,
    /// Model hidden dimension validated at load time.
    pub hidden_size: usize,
    /// Number of layers containing at least one active LoRA module.
    pub active_layers: usize,
    /// Total number of active LoRA projection modules uploaded.
    pub active_modules: usize,
    /// Maximum unpadded adapter rank across all uploaded modules.
    pub max_rank: usize,
    /// User scale multiplier applied on top of PEFT `lora_alpha / r`.
    pub scale: f32,
}

impl Qwen4Lora {
    /// Loads a HuggingFace PEFT LoRA adapter from `path` (directory or `.safetensors`) and
    /// uploads zero-padded BF16 matrices to CUDA for `config`.
    ///
    /// # Errors
    ///
    /// Returns an error if the PEFT adapter cannot be read/parsed, has mismatched dimensions for
    /// `config`, matches zero Qwen 4 modules, or CUDA upload fails.
    pub fn load(
        stream: &Arc<CudaStream>,
        path: &Path,
        config: &Qwen4Config,
        scale: f32,
    ) -> Result<Self> {
        let adapter = LoraAdapter::load(path, scale)?;
        Self::from_adapter(stream, &adapter, config)
    }

    /// Uploads a pre-parsed [`LoraAdapter`] to CUDA for `config`.
    ///
    /// # Errors
    ///
    /// Returns an error if any matched projection shape is incompatible with `config`, if no
    /// Qwen 4 projections match, or if CUDA allocation/upload fails.
    #[expect(
        clippy::too_many_lines,
        reason = "validates and uploads all QSA, GDN, and shared-expert LoRA modules per layer"
    )]
    pub fn from_adapter(
        stream: &Arc<CudaStream>,
        adapter: &LoraAdapter,
        config: &Qwen4Config,
    ) -> Result<Self> {
        let h = config.hidden_size;
        let num_layers = config.num_hidden_layers;
        let q_dim = config.num_attention_heads * config.head_dim;
        let kv_dim = config.num_key_value_heads * config.head_dim;
        let v_dim = config.linear_num_value_heads * config.linear_value_head_dim;
        let s_inter = config.shared_expert_intermediate_size;

        let mut layers = Vec::with_capacity(num_layers);
        let mut active_layers = 0usize;
        let mut active_modules = 0usize;
        let mut max_rank = 0usize;
        let mut max_padded_rank = 0usize;
        let mut max_out_dim = 0usize;

        let mut track = |opt: &Option<Qwen4LoraPair>| {
            if let Some(p) = opt {
                max_rank = max_rank.max(p.rank);
                max_padded_rank = max_padded_rank.max(p.padded_rank);
                max_out_dim = max_out_dim.max(p.out_features);
            }
        };

        for (l, layer_type) in config.layer_types.iter().enumerate().take(num_layers) {
            let mut layer = Qwen4LayerLora::default();
            match layer_type {
                Qwen4LayerType::FullAttention => {
                    if let Some(p) = adapter.get(l, &LoraTargetModule::QProj) {
                        layer.q_proj = Some(Qwen4LoraPair::upload(
                            stream,
                            p,
                            h,
                            q_dim * 2,
                            &format!("layers.{l}.self_attn.q_proj"),
                        )?);
                    }
                    if let Some(p) = adapter.get(l, &LoraTargetModule::KProj) {
                        layer.k_proj = Some(Qwen4LoraPair::upload(
                            stream,
                            p,
                            h,
                            kv_dim,
                            &format!("layers.{l}.self_attn.k_proj"),
                        )?);
                    }
                    if let Some(p) = adapter.get(l, &LoraTargetModule::VProj) {
                        layer.v_proj = Some(Qwen4LoraPair::upload(
                            stream,
                            p,
                            h,
                            kv_dim,
                            &format!("layers.{l}.self_attn.v_proj"),
                        )?);
                    }
                    if let Some(p) = adapter.get(l, &LoraTargetModule::OProj) {
                        layer.o_proj = Some(Qwen4LoraPair::upload(
                            stream,
                            p,
                            q_dim,
                            h,
                            &format!("layers.{l}.self_attn.o_proj"),
                        )?);
                    }
                }
                Qwen4LayerType::LinearAttention => {
                    if let Some(p) = adapter.get(l, &LoraTargetModule::LinearAttnOutProj) {
                        layer.linear_attn_out_proj = Some(Qwen4LoraPair::upload(
                            stream,
                            p,
                            v_dim,
                            h,
                            &format!("layers.{l}.linear_attn.out_proj"),
                        )?);
                    }
                }
            }

            if let Some(p) = adapter.get(l, &LoraTargetModule::SharedExpertGateProj) {
                layer.shared_gate_proj = Some(Qwen4LoraPair::upload(
                    stream,
                    p,
                    h,
                    s_inter,
                    &format!("layers.{l}.mlp.shared_expert.gate_proj"),
                )?);
            }
            if let Some(p) = adapter.get(l, &LoraTargetModule::SharedExpertUpProj) {
                layer.shared_up_proj = Some(Qwen4LoraPair::upload(
                    stream,
                    p,
                    h,
                    s_inter,
                    &format!("layers.{l}.mlp.shared_expert.up_proj"),
                )?);
            }
            if let Some(p) = adapter.get(l, &LoraTargetModule::SharedExpertDownProj) {
                layer.shared_down_proj = Some(Qwen4LoraPair::upload(
                    stream,
                    p,
                    s_inter,
                    h,
                    &format!("layers.{l}.mlp.shared_expert.down_proj"),
                )?);
            }

            track(&layer.q_proj);
            track(&layer.k_proj);
            track(&layer.v_proj);
            track(&layer.o_proj);
            track(&layer.linear_attn_out_proj);
            track(&layer.shared_gate_proj);
            track(&layer.shared_up_proj);
            track(&layer.shared_down_proj);

            let cnt = layer.count();
            if cnt > 0 {
                active_layers += 1;
                active_modules += cnt;
            }
            layers.push(layer);
        }

        ensure!(
            active_modules > 0,
            "no supported Qwen 4 LoRA target modules found (supported: self_attn.{{q,k,v,o}}_proj, \
             linear_attn.out_proj, mlp.shared_expert.{{gate,up,down}}_proj)"
        );

        let scratch =
            Qwen4LoraScratch::alloc(stream, QWEN4_LORA_CHUNK_ROWS, max_padded_rank, max_out_dim)?;
        stream.synchronize()?;

        Ok(Self {
            layers,
            scratch,
            hidden_size: h,
            active_layers,
            active_modules,
            max_rank,
            scale: adapter.user_scale,
        })
    }

    /// Total GPU VRAM occupied by uploaded LoRA weight matrices and reusable scratch (in bytes).
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        let weights: usize = self.layers.iter().map(Qwen4LayerLora::device_bytes).sum();
        weights + self.scratch.device_bytes()
    }
}
