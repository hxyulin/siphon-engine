//! Generic [`DecoderBackend`] bridge for `DeepSeek-V4.1` (`deepseek_v41`: SWA + `r=2`/`r=1`
//! compressed DSA KV + 2-level Lightning Indexer + 4-stream mHC Sinkhorn + Engram + ClippedSwiGLU
//! MoE).
//!
//! Dispatches each hardware target to its real native engine — NEVER falling back to CPU on GPU
//! backends:
//! - `GenericCpuDecoderModel` -> [`Dsv41CpuEngine`] (portable CPU reference),
//! - `GenericMetalDecoderModel` -> [`Dsv41MetalEngine`] (Apple Silicon Metal 4 MPP + Metal SLRU
//!   expert cache + zero-copy unified memory + Laminar Metal kernels),
//! - `GenericCudaDecoderModel` -> [`Dsv41CudaEngine`] (NVIDIA CUDA Blackwell/Ada + T16/AbsVQ
//!   hybrid GPU-CPU MoE pool + cuBLASLt + Laminar CUDA kernels).
//!
//! Keeps all DeepSeek-V4.1 state, multi-slot isolation, prefix-cache snapshot/restore, and
//! arbitrary-position lossless rollback self-contained in one modular file so merging with the
//! `DeviceDriver` refactor stays conflict-free.

use std::{collections::HashMap, path::Path, sync::Arc};

use anyhow::{Context as _, Result, ensure};
use half::bf16;
use siphon::{DecoderArchSpec, DecoderKvMode, SamplingParams, vision::PreparedImage};

#[cfg(any(target_os = "linux", target_os = "windows"))]
use crate::dsv41::cuda::{
    Dsv41CudaEngine, Dsv41CudaHostSnapshot, Dsv41CudaOptions, Dsv41CudaState,
};
#[cfg(target_os = "macos")]
use crate::dsv41::metal::{
    Dsv41MetalEngine, Dsv41MetalHostSnapshot, Dsv41MetalOptions, Dsv41MetalState,
};
use crate::{
    decoder_engine::{
        DEFAULT_DECODER_PREFILL_CHUNK, DecoderBackend, DecoderKvAddressing, DecoderLoadOptions,
        EncodedVisionBatch, GenericDecoderEngine, MAX_DECODER_LOGIT_ROWS, StageInput, StageRange,
        common::resolve_stage,
    },
    dflash2_generic::{Dflash2DraftStep, Dflash2Spec, Dflash2VerifyOutcome},
    dsv41::{
        Dsv41CacheSnapshot, Dsv41CaptureOpts, Dsv41Config, Dsv41CpuEngine, Dsv41ExpertWeight,
        Dsv41LinearWeight, Dsv41ModelWeights, Dsv41StageBoundary, Dsv41StageOutput, Dsv41State,
    },
    engram::resolve_engram_cache_bytes,
    host_sampling::argmax_f32,
    kv_pool::SwaPrefixSnapshot,
    moe_cache::MoeCacheStats,
};

/// Complete generic decoder runtime specialized directly to [`Dsv41GenericBackend`].
pub type GenericDsv41DecoderModel = GenericDecoderEngine<Dsv41GenericBackend>;

struct Dsv41CpuSlot {
    state: Dsv41State,
    undo_stack: Vec<Dsv41CacheSnapshot>,
    snapshots: HashMap<u64, (Dsv41State, Vec<Dsv41CacheSnapshot>)>,
}

#[cfg(target_os = "macos")]
struct Dsv41MetalSlot {
    state: Dsv41MetalState,
    live_tokens: Vec<u32>,
    snapshots: HashMap<u64, (Vec<u32>, Dsv41MetalHostSnapshot)>,
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
struct Dsv41CudaSlot {
    state: Dsv41CudaState,
    live_tokens: Vec<u32>,
    snapshots: HashMap<u64, (Vec<u32>, Dsv41CudaHostSnapshot)>,
}

enum Dsv41Exec {
    Cpu {
        engine: Arc<Dsv41CpuEngine>,
        slots: Vec<Dsv41CpuSlot>,
    },
    #[cfg(target_os = "macos")]
    Metal {
        engine: Arc<Dsv41MetalEngine>,
        slots: Vec<Dsv41MetalSlot>,
    },
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    Cuda {
        engine: Arc<Dsv41CudaEngine>,
        slots: Vec<Dsv41CudaSlot>,
    },
}

/// Generic [`DecoderBackend`] executing `deepseek_v41` checkpoints natively on CPU, Apple Silicon
/// Metal 4 GPU, or NVIDIA CUDA GPU with multi-slot isolation, host-managed prefix snapshots, and
/// lossless rollback.
pub struct Dsv41GenericBackend {
    spec: DecoderArchSpec,
    stage: StageRange,
    exec: Dsv41Exec,
    backend_name: &'static str,
    device_name: String,
    kv_mode: DecoderKvMode,
    total_weight_bytes: usize,
    capacity: usize,
    max_batch: usize,
    next_snap_id: u64,
    logits: Vec<f32>,
    argmax: Vec<u32>,
    last_hidden_bf16: Vec<u8>,
}

fn linear_weight_bytes(w: &Dsv41LinearWeight) -> usize {
    match w {
        Dsv41LinearWeight::Bf16 { data, .. } => data.len() * 2,
        Dsv41LinearWeight::Fp32 { data, .. } => data.len() * 4,
        Dsv41LinearWeight::Fp8B32Ue8m0 { weight, scale, .. } => weight.len() + scale.len(),
        Dsv41LinearWeight::Nvfp4 { weight, scale, .. } => weight.len() + scale.len() + 4,
    }
}

fn expert_weight_bytes(w: &Dsv41ExpertWeight) -> usize {
    match w {
        Dsv41ExpertWeight::Bf16 { data, .. } => data.len() * 2,
        Dsv41ExpertWeight::Nvfp4 {
            weight,
            weight_scale,
            weight_scale_2,
            ..
        } => weight.len() + weight_scale.len() + weight_scale_2.len() * 4,
        Dsv41ExpertWeight::Mxfp4 { weight, scale, .. } => weight.len() + scale.len(),
        Dsv41ExpertWeight::AbsVq4d256 { codes, scales, .. }
        | Dsv41ExpertWeight::AbsVq4096 { codes, scales, .. }
        | Dsv41ExpertWeight::AbsVq8d256 { codes, scales, .. }
        | Dsv41ExpertWeight::AbsVq8d16 { codes, scales, .. }
        | Dsv41ExpertWeight::QtipV2K3 { codes, scales, .. }
        | Dsv41ExpertWeight::QtipV2K4 { codes, scales, .. }
        | Dsv41ExpertWeight::QtipV2K5 { codes, scales, .. }
        | Dsv41ExpertWeight::QtipV2K6 { codes, scales, .. }
        | Dsv41ExpertWeight::QtipV2K7 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K2 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K3 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K4 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K5 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K6 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K7 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K8 { codes, scales, .. } => codes.len() + scales.len() * 2,
    }
}

fn cpu_model_weight_bytes(w: &Dsv41ModelWeights) -> usize {
    let mut total = 0usize;
    if let Some(ref e) = w.embed {
        total += linear_weight_bytes(e);
    }
    if let Some(ref n) = w.norm {
        total += n.len() * 4;
    }
    if let Some(ref h) = w.head {
        total += linear_weight_bytes(h);
    }
    for l in &w.layers {
        total += l.attn_norm.len() * 4 + l.ffn_norm.len() * 4;
        total += linear_weight_bytes(&l.attn.wq_a)
            + linear_weight_bytes(&l.attn.wq_b)
            + linear_weight_bytes(&l.attn.wkv)
            + linear_weight_bytes(&l.attn.wo_a)
            + linear_weight_bytes(&l.attn.wo_b);
        total += linear_weight_bytes(&l.ffn.gate_weight)
            + l.ffn.gate_bias.len() * 4
            + linear_weight_bytes(&l.ffn.shared_w1)
            + linear_weight_bytes(&l.ffn.shared_w2)
            + linear_weight_bytes(&l.ffn.shared_w3)
            + expert_weight_bytes(&l.ffn.experts_w1)
            + expert_weight_bytes(&l.ffn.experts_w2)
            + expert_weight_bytes(&l.ffn.experts_w3);
    }
    total
}

fn capture_boundary_hidden_bf16(boundary: &Dsv41StageBoundary, dst: &mut Vec<u8>) {
    let hc = boundary.hc_mult;
    let dim = boundary.dim;
    let n_toks = boundary.seq_len;
    dst.clear();
    if boundary.h.len() < n_toks * hc * dim {
        return;
    }
    dst.reserve(n_toks * dim * 2);
    let inv_hc = 1.0_f32 / (hc as f32);
    for t in 0..n_toks {
        for j in 0..dim {
            let mut acc = 0.0_f32;
            for c in 0..hc {
                acc += boundary.h[(t * hc + c) * dim + j];
            }
            dst.extend_from_slice(&bf16::from_f32(acc * inv_hc).to_bits().to_le_bytes());
        }
    }
}

impl Dsv41GenericBackend {
    /// Returns `true` when `spec` describes a `deepseek_v41` checkpoint handled by this bridge.
    #[inline]
    #[must_use]
    pub fn is_deepseek_v41(spec: &DecoderArchSpec) -> bool {
        spec.arch_name == "deepseek_v41"
    }

    /// Loads a `deepseek_v41` checkpoint onto portable CPU ([`Dsv41CpuEngine`]).
    pub fn load_cpu(
        model_dir: &Path,
        spec: DecoderArchSpec,
        opts: DecoderLoadOptions<'_>,
    ) -> Result<Self> {
        ensure!(
            Self::is_deepseek_v41(&spec),
            "Dsv41GenericBackend requires arch_name == `deepseek_v41`, got `{}`",
            spec.arch_name
        );
        let stage = resolve_stage(&spec, opts.stage)?;
        let stage_range = if stage.is_full() {
            None
        } else {
            Some((stage.start_layer, stage.end_layer))
        };
        let engram_cache_bytes = resolve_engram_cache_bytes().unwrap_or(0);
        let weights = Arc::new(
            Dsv41ModelWeights::load_dir(model_dir, stage_range, engram_cache_bytes).with_context(
                || format!("loading DeepSeek-V4.1 weights from {}", model_dir.display()),
            )?,
        );
        let total_weight_bytes = cpu_model_weight_bytes(&weights);
        let engine = Arc::new(Dsv41CpuEngine::new(weights)?);
        let max_batch = opts.max_batch.clamp(1, MAX_DECODER_LOGIT_ROWS);
        let mut slots = Vec::with_capacity(max_batch);
        for _ in 0..max_batch {
            slots.push(Dsv41CpuSlot {
                state: engine.new_state()?,
                undo_stack: Vec::new(),
                snapshots: HashMap::new(),
            });
        }
        let dev_name = laminar_runtime::cpu_rust::RustCpuRuntime::new().device_name();
        Ok(Self {
            spec,
            stage,
            exec: Dsv41Exec::Cpu { engine, slots },
            backend_name: "generic_decoder_cpu",
            device_name: dev_name,
            kv_mode: opts.kv_mode,
            total_weight_bytes,
            capacity: opts.capacity.max(1),
            max_batch,
            next_snap_id: 0,
            logits: Vec::new(),
            argmax: Vec::new(),
            last_hidden_bf16: Vec::new(),
        })
    }

    /// Loads a `deepseek_v41` checkpoint natively onto Apple Silicon Metal GPU
    /// ([`Dsv41MetalEngine`]: Metal 4 MPP, Metal SLRU expert cache, zero-copy unified memory,
    /// Laminar Metal kernels).
    #[cfg(target_os = "macos")]
    pub fn load_metal(
        model_dir: &Path,
        spec: DecoderArchSpec,
        opts: DecoderLoadOptions<'_>,
    ) -> Result<Self> {
        ensure!(
            Self::is_deepseek_v41(&spec),
            "Dsv41GenericBackend requires arch_name == `deepseek_v41`, got `{}`",
            spec.arch_name
        );
        let stage = resolve_stage(&spec, opts.stage)?;
        let cfg = Dsv41Config::from_dir(model_dir)?;
        let mut metal_opts = Dsv41MetalOptions::for_config(&cfg);
        metal_opts.kv_nvfp4 = opts.kv_mode == DecoderKvMode::Nvfp4 && cfg.head_dim >= 512;
        if cfg.head_dim < 512 {
            metal_opts.int8_lm_head = false;
        }
        let engram_cache_bytes = resolve_engram_cache_bytes().unwrap_or(0);
        let engine = Arc::new(
            Dsv41MetalEngine::load_dir_streaming_with_options(
                model_dir,
                stage.start_layer,
                stage.end_layer,
                engram_cache_bytes,
                metal_opts,
            )
            .with_context(|| {
                format!(
                    "loading DeepSeek-V4.1 Metal GPU engine from {}",
                    model_dir.display()
                )
            })?,
        );
        let mem = engine.mem_stats(None, None);
        let total_weight_bytes =
            usize::try_from(mem.gpu_weights_bytes + mem.mmap_nocopy_bytes + mem.host_embed_bytes)
                .unwrap_or(usize::MAX);
        let device_name = engine.device_name();
        let max_batch = opts.max_batch.clamp(1, MAX_DECODER_LOGIT_ROWS);
        let mut slots = Vec::with_capacity(max_batch);
        for _ in 0..max_batch {
            slots.push(Dsv41MetalSlot {
                state: engine.new_state()?,
                live_tokens: Vec::new(),
                snapshots: HashMap::new(),
            });
        }
        let effective_kv = if metal_opts.kv_nvfp4 {
            DecoderKvMode::Nvfp4
        } else {
            DecoderKvMode::Bf16
        };
        Ok(Self {
            spec,
            stage,
            exec: Dsv41Exec::Metal { engine, slots },
            backend_name: "generic_decoder_metal",
            device_name,
            kv_mode: effective_kv,
            total_weight_bytes,
            capacity: opts.capacity.max(1),
            max_batch,
            next_snap_id: 0,
            logits: Vec::new(),
            argmax: Vec::new(),
            last_hidden_bf16: Vec::new(),
        })
    }

    /// Loads a `deepseek_v41` checkpoint natively onto NVIDIA CUDA GPU ([`Dsv41CudaEngine`]:
    /// Blackwell/Ada Laminar CUDA kernels, cuBLASLt, T16/AbsVQ hybrid GPU-CPU MoE pool).
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub fn load_cuda(
        model_dir: &Path,
        spec: DecoderArchSpec,
        opts: DecoderLoadOptions<'_>,
    ) -> Result<Self> {
        ensure!(
            Self::is_deepseek_v41(&spec),
            "Dsv41GenericBackend requires arch_name == `deepseek_v41`, got `{}`",
            spec.arch_name
        );
        let stage = resolve_stage(&spec, opts.stage)?;
        let stage_range = if stage.is_full() {
            None
        } else {
            Some((stage.start_layer, stage.end_layer))
        };
        let cfg = Dsv41Config::from_dir(model_dir)?;
        let mut cuda_opts = Dsv41CudaOptions::for_config(&cfg);
        cuda_opts.kv_nvfp4 = opts.kv_mode == DecoderKvMode::Nvfp4 && cfg.head_dim >= 512;
        if cfg.head_dim < 512 {
            cuda_opts.int8_lm_head = false;
            cuda_opts.kv_turboquant = None;
        }
        let engram_cache_bytes = resolve_engram_cache_bytes().unwrap_or(0);
        let engine = Arc::new(
            Dsv41CudaEngine::load_dir_streaming_with_options(
                model_dir,
                stage_range,
                engram_cache_bytes,
                opts.device_ordinal,
                cuda_opts,
            )
            .with_context(|| {
                format!(
                    "loading DeepSeek-V4.1 CUDA GPU engine from {}",
                    model_dir.display()
                )
            })?,
        );
        let mem = engine.mem_stats(None, None, None);
        let total_weight_bytes =
            usize::try_from(mem.gpu_backbone_bytes + mem.host_embed_bytes).unwrap_or(usize::MAX);
        let device_name = engine
            .gpu()
            .context()
            .name()
            .unwrap_or_else(|_| "CUDA GPU".to_owned());
        let max_batch = opts.max_batch.clamp(1, MAX_DECODER_LOGIT_ROWS);
        let mut slots = Vec::with_capacity(max_batch);
        for _ in 0..max_batch {
            slots.push(Dsv41CudaSlot {
                state: engine.new_state()?,
                live_tokens: Vec::new(),
                snapshots: HashMap::new(),
            });
        }
        let effective_kv = if cuda_opts.kv_nvfp4 {
            DecoderKvMode::Nvfp4
        } else {
            DecoderKvMode::Bf16
        };
        Ok(Self {
            spec,
            stage,
            exec: Dsv41Exec::Cuda { engine, slots },
            backend_name: "generic_decoder_cuda",
            device_name,
            kv_mode: effective_kv,
            total_weight_bytes,
            capacity: opts.capacity.max(1),
            max_batch,
            next_snap_id: 0,
            logits: Vec::new(),
            argmax: Vec::new(),
            last_hidden_bf16: Vec::new(),
        })
    }

    /// Configured KV capacity.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Recommended prefill chunk size.
    #[must_use]
    pub const fn max_chunk(&self) -> usize {
        DEFAULT_DECODER_PREFILL_CHUNK
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches exact slot rollback across CPU, Metal GPU, and CUDA GPU backends"
    )]
    fn rollback_slot_inner(&mut self, slot_idx: usize, to_pos: usize) -> Result<()> {
        match &mut self.exec {
            Dsv41Exec::Cpu { slots, .. } => {
                let slot = slots
                    .get_mut(slot_idx)
                    .ok_or_else(|| anyhow::anyhow!("slot {slot_idx} out of bounds"))?;
                ensure!(
                    to_pos <= slot.state.seq_len,
                    "rollback_slot: target pos {to_pos} > slot seq_len {}",
                    slot.state.seq_len
                );
                if to_pos == 0 {
                    slot.state.reset();
                    slot.undo_stack.clear();
                    return Ok(());
                }
                while slot.state.seq_len > to_pos {
                    let snap = slot.undo_stack.pop().ok_or_else(|| {
                        anyhow::anyhow!(
                            "rollback_slot({slot_idx}, {to_pos}) exhausted undo stack at seq_len={}",
                            slot.state.seq_len
                        )
                    })?;
                    let snap_start = snap.start_pos;
                    let step_target = to_pos.max(snap_start);
                    let partial = (step_target > snap_start).then(|| {
                        let mut cloned = snap.clone();
                        cloned.truncate_to(step_target);
                        cloned
                    });
                    slot.state.last_snapshot = Some(snap);
                    slot.state.rollback_to(step_target)?;
                    if let Some(rem) = partial {
                        slot.undo_stack.push(rem);
                    }
                }
                Ok(())
            }
            #[cfg(target_os = "macos")]
            Dsv41Exec::Metal { engine, slots } => {
                let slot = slots
                    .get_mut(slot_idx)
                    .ok_or_else(|| anyhow::anyhow!("slot {slot_idx} out of bounds"))?;
                ensure!(
                    to_pos <= slot.state.seq_len,
                    "rollback_slot: target pos {to_pos} > slot seq_len {}",
                    slot.state.seq_len
                );
                if to_pos == slot.state.seq_len {
                    return Ok(());
                }
                if to_pos == 0 {
                    slot.state.reset();
                    slot.live_tokens.clear();
                    return Ok(());
                }
                if slot.state.can_rollback_to(to_pos) {
                    slot.state.rollback_to(to_pos)?;
                    slot.live_tokens.truncate(to_pos);
                    return Ok(());
                }
                ensure!(
                    slot.live_tokens.len() >= to_pos,
                    "Metal rollback_slot({slot_idx}, {to_pos}) missing live token history (len={})",
                    slot.live_tokens.len()
                );
                if let Some((_, snap)) = slot.snapshots.values().find(|(toks, s)| {
                    s.seq_len == to_pos && toks.as_slice() == &slot.live_tokens[..to_pos]
                }) {
                    slot.state.restore_host_snapshot(engine.device(), snap)?;
                    slot.live_tokens.truncate(to_pos);
                    return Ok(());
                }
                let replay = slot.live_tokens[..to_pos].to_vec();
                slot.state.reset();
                let chunk_cap = engine.config().sliding_window.max(1);
                let capture = Dsv41CaptureOpts {
                    full_logits: false,
                    record_rollback_snapshot: true,
                    ..Dsv41CaptureOpts::default()
                };
                let mut pos = 0usize;
                for chunk in replay.chunks(chunk_cap) {
                    let _ = engine.forward_stage_metal(
                        &mut slot.state,
                        Some(chunk),
                        None,
                        pos,
                        &capture,
                    )?;
                    pos += chunk.len();
                }
                slot.live_tokens = replay;
                Ok(())
            }
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Dsv41Exec::Cuda { engine, slots } => {
                let slot = slots
                    .get_mut(slot_idx)
                    .ok_or_else(|| anyhow::anyhow!("slot {slot_idx} out of bounds"))?;
                ensure!(
                    to_pos <= slot.state.seq_len,
                    "rollback_slot: target pos {to_pos} > slot seq_len {}",
                    slot.state.seq_len
                );
                if to_pos == slot.state.seq_len {
                    return Ok(());
                }
                if to_pos == 0 {
                    slot.state.reset()?;
                    slot.live_tokens.clear();
                    return Ok(());
                }
                if slot.state.can_rollback_to(to_pos) {
                    slot.state.rollback_to(to_pos)?;
                    slot.live_tokens.truncate(to_pos);
                    return Ok(());
                }
                ensure!(
                    slot.live_tokens.len() >= to_pos,
                    "CUDA rollback_slot({slot_idx}, {to_pos}) missing live token history (len={})",
                    slot.live_tokens.len()
                );
                if let Some((_, snap)) = slot.snapshots.values().find(|(toks, s)| {
                    s.seq_len == to_pos && toks.as_slice() == &slot.live_tokens[..to_pos]
                }) {
                    slot.state.restore_host_snapshot(snap)?;
                    slot.live_tokens.truncate(to_pos);
                    return Ok(());
                }
                let replay = slot.live_tokens[..to_pos].to_vec();
                slot.state.reset()?;
                let chunk_cap = engine.config().sliding_window.max(1);
                let capture = Dsv41CaptureOpts {
                    full_logits: false,
                    record_rollback_snapshot: true,
                    ..Dsv41CaptureOpts::default()
                };
                let mut pos = 0usize;
                for chunk in replay.chunks(chunk_cap) {
                    let _ = engine.forward_stage_cuda(
                        &mut slot.state,
                        Some(chunk),
                        None,
                        pos,
                        &capture,
                    )?;
                    pos += chunk.len();
                }
                slot.live_tokens = replay;
                Ok(())
            }
        }
    }

    fn slot_seq_len(&self, slot_idx: usize) -> Result<usize> {
        match &self.exec {
            Dsv41Exec::Cpu { slots, .. } => slots
                .get(slot_idx)
                .map(|s| s.state.seq_len)
                .ok_or_else(|| anyhow::anyhow!("slot {slot_idx} out of bounds")),
            #[cfg(target_os = "macos")]
            Dsv41Exec::Metal { slots, .. } => slots
                .get(slot_idx)
                .map(|s| s.state.seq_len)
                .ok_or_else(|| anyhow::anyhow!("slot {slot_idx} out of bounds")),
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Dsv41Exec::Cuda { slots, .. } => slots
                .get(slot_idx)
                .map(|s| s.state.seq_len)
                .ok_or_else(|| anyhow::anyhow!("slot {slot_idx} out of bounds")),
        }
    }

    fn record_stage_output(
        &mut self,
        out: Dsv41StageOutput,
        n_toks: usize,
        compute_logits: bool,
        all_rows_logits: bool,
    ) -> Result<()> {
        capture_boundary_hidden_bf16(&out.boundary, &mut self.last_hidden_bf16);
        if compute_logits {
            let vocab = self.spec.vocab;
            let raw = out
                .logits
                .ok_or_else(|| anyhow::anyhow!("missing logits from DeepSeek-V4.1 tail stage"))?;
            let rows = if all_rows_logits { n_toks } else { 1 };
            ensure!(
                raw.len() == rows * vocab,
                "DeepSeek-V4.1 logits len {} != rows({rows}) * vocab({vocab})",
                raw.len()
            );
            self.argmax.clear();
            self.argmax.reserve(rows);
            for r in 0..rows {
                self.argmax
                    .push(argmax_f32(&raw[r * vocab..(r + 1) * vocab]));
            }
            self.logits = raw;
        }
        Ok(())
    }

    fn forward_single_slot(
        &mut self,
        slot_idx: usize,
        pos0: usize,
        tokens: &[u32],
        compute_logits: bool,
        all_rows_logits: bool,
    ) -> Result<()> {
        let cur_len = self.slot_seq_len(slot_idx)?;
        if pos0 == 0 && cur_len != 0 {
            self.rollback_slot_inner(slot_idx, 0)?;
        } else if pos0 < cur_len {
            self.rollback_slot_inner(slot_idx, pos0)?;
        }

        let capture = Dsv41CaptureOpts {
            full_logits: compute_logits && all_rows_logits,
            record_rollback_snapshot: true,
            ..Dsv41CaptureOpts::default()
        };

        let out = match &mut self.exec {
            Dsv41Exec::Cpu { engine, slots } => {
                let slot = &mut slots[slot_idx];
                let out =
                    engine.forward_stage(&mut slot.state, Some(tokens), None, pos0, &capture)?;
                if let Some(snap) = slot.state.last_snapshot.take() {
                    slot.undo_stack.push(snap);
                }
                out
            }
            #[cfg(target_os = "macos")]
            Dsv41Exec::Metal { engine, slots } => {
                let slot = &mut slots[slot_idx];
                let out = engine.forward_stage_metal(
                    &mut slot.state,
                    Some(tokens),
                    None,
                    pos0,
                    &capture,
                )?;
                slot.live_tokens.truncate(pos0);
                slot.live_tokens.extend_from_slice(tokens);
                out
            }
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Dsv41Exec::Cuda { engine, slots } => {
                let slot = &mut slots[slot_idx];
                let out = engine.forward_stage_cuda(
                    &mut slot.state,
                    Some(tokens),
                    None,
                    pos0,
                    &capture,
                )?;
                slot.live_tokens.truncate(pos0);
                slot.live_tokens.extend_from_slice(tokens);
                out
            }
        };

        self.record_stage_output(out, tokens.len(), compute_logits, all_rows_logits)
    }
}

impl DecoderBackend for Dsv41GenericBackend {
    type VisionSpan = ();

    fn backend_name(&self) -> &'static str {
        self.backend_name
    }

    fn device_name(&self) -> String {
        self.device_name.clone()
    }

    fn arch_spec(&self) -> &DecoderArchSpec {
        &self.spec
    }

    fn total_weight_bytes(&self) -> usize {
        self.total_weight_bytes
    }

    fn max_batch_limit(&self) -> usize {
        self.max_batch
    }

    fn kv_mode(&self) -> DecoderKvMode {
        self.kv_mode
    }

    fn stage_range(&self) -> StageRange {
        self.stage
    }

    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        _run_argmax: bool,
    ) -> Result<()> {
        match kv_mode {
            DecoderKvAddressing::SingleSlot { slot, pos0, .. } => {
                self.forward_single_slot(slot, pos0, tokens, compute_logits, all_rows_logits)
            }
            DecoderKvAddressing::BatchedSlots {
                slots, positions, ..
            } => {
                let batch = slots.len();
                ensure!(
                    batch == tokens.len() && batch == positions.len(),
                    "BatchedSlots length mismatch: slots={batch}, tokens={}, positions={}",
                    tokens.len(),
                    positions.len()
                );
                let vocab = self.spec.vocab;
                let mut batch_logits = if compute_logits {
                    Vec::with_capacity(batch * vocab)
                } else {
                    Vec::new()
                };
                let mut batch_argmax = if compute_logits {
                    Vec::with_capacity(batch)
                } else {
                    Vec::new()
                };
                for i in 0..batch {
                    self.forward_single_slot(
                        slots[i],
                        positions[i],
                        &tokens[i..=i],
                        compute_logits,
                        false,
                    )?;
                    if compute_logits {
                        batch_logits.extend_from_slice(&self.logits[..vocab]);
                        batch_argmax.push(self.argmax[0]);
                    }
                }
                if compute_logits {
                    self.logits = batch_logits;
                    self.argmax = batch_argmax;
                }
                Ok(())
            }
        }
    }

    fn read_hidden_bf16(&self, n_toks: usize, dst: &mut [u8]) -> Result<()> {
        let bytes = n_toks * self.spec.hidden * 2;
        ensure!(
            dst.len() == bytes && self.last_hidden_bf16.len() >= bytes,
            "read_hidden_bf16 size mismatch (need {bytes}, dst={}, avail={})",
            dst.len(),
            self.last_hidden_bf16.len()
        );
        dst.copy_from_slice(&self.last_hidden_bf16[..bytes]);
        Ok(())
    }

    fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
        let need = rows * self.spec.vocab;
        ensure!(
            self.logits.len() >= need,
            "DeepSeek-V4.1 read_logits({rows}) exceeds buffered {}",
            self.logits.len() / self.spec.vocab.max(1)
        );
        Ok(self.logits[..need].to_vec())
    }

    fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
        ensure!(
            self.argmax.len() >= rows,
            "DeepSeek-V4.1 read_argmax({rows}) exceeds buffered {}",
            self.argmax.len()
        );
        Ok(self.argmax[..rows].to_vec())
    }

    fn read_argmax_one(&self) -> Result<u32> {
        self.argmax.first().copied().ok_or_else(|| {
            anyhow::anyhow!("DeepSeek-V4.1 read_argmax_one called with empty buffer")
        })
    }

    fn has_remote_snapshots(&self) -> bool {
        true
    }

    fn on_slot_reset(&mut self, slot: usize) {
        match &mut self.exec {
            Dsv41Exec::Cpu { slots, .. } => {
                if let Some(s) = slots.get_mut(slot) {
                    s.state.reset();
                    s.undo_stack.clear();
                }
            }
            #[cfg(target_os = "macos")]
            Dsv41Exec::Metal { slots, .. } => {
                if let Some(s) = slots.get_mut(slot) {
                    s.state.reset();
                    s.live_tokens.clear();
                }
            }
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Dsv41Exec::Cuda { slots, .. } => {
                if let Some(s) = slots.get_mut(slot) {
                    let _ = s.state.reset();
                    s.live_tokens.clear();
                }
            }
        }
    }

    fn on_snapshot_evicted(&mut self, slot: usize, snap_id: u64) {
        if snap_id == 0 {
            return;
        }
        match &mut self.exec {
            Dsv41Exec::Cpu { slots, .. } => {
                if let Some(s) = slots.get_mut(slot) {
                    s.snapshots.remove(&snap_id);
                }
            }
            #[cfg(target_os = "macos")]
            Dsv41Exec::Metal { slots, .. } => {
                if let Some(s) = slots.get_mut(slot) {
                    s.snapshots.remove(&snap_id);
                }
            }
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Dsv41Exec::Cuda { slots, .. } => {
                if let Some(s) = slots.get_mut(slot) {
                    s.snapshots.remove(&snap_id);
                }
            }
        }
    }

    fn copy_swa_snapshot_to_host(
        &mut self,
        slot: usize,
        snap: &mut SwaPrefixSnapshot,
    ) -> Result<()> {
        self.next_snap_id = self.next_snap_id.wrapping_add(1).max(1);
        let id = self.next_snap_id;
        match &mut self.exec {
            Dsv41Exec::Cpu { slots, .. } => {
                let s = slots
                    .get_mut(slot)
                    .ok_or_else(|| anyhow::anyhow!("slot {slot} out of bounds"))?;
                s.snapshots
                    .insert(id, (s.state.clone(), s.undo_stack.clone()));
            }
            #[cfg(target_os = "macos")]
            Dsv41Exec::Metal { slots, .. } => {
                let s = slots
                    .get_mut(slot)
                    .ok_or_else(|| anyhow::anyhow!("slot {slot} out of bounds"))?;
                let host_snap = s.state.capture_host_snapshot();
                s.snapshots.insert(id, (snap.tokens.clone(), host_snap));
            }
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Dsv41Exec::Cuda { slots, .. } => {
                let s = slots
                    .get_mut(slot)
                    .ok_or_else(|| anyhow::anyhow!("slot {slot} out of bounds"))?;
                let host_snap = s.state.capture_host_snapshot()?;
                s.snapshots.insert(id, (snap.tokens.clone(), host_snap));
            }
        }
        snap.remote_snap_id = id;
        Ok(())
    }

    fn restore_swa_snapshot_from_host(
        &mut self,
        slot: usize,
        snap: &SwaPrefixSnapshot,
    ) -> Result<()> {
        match &mut self.exec {
            Dsv41Exec::Cpu { slots, .. } => {
                let s = slots
                    .get_mut(slot)
                    .ok_or_else(|| anyhow::anyhow!("slot {slot} out of bounds"))?;
                let (saved_state, saved_undo) =
                    s.snapshots.get(&snap.remote_snap_id).ok_or_else(|| {
                        anyhow::anyhow!(
                            "DeepSeek-V4.1 CPU snapshot {} not found for slot {slot}",
                            snap.remote_snap_id
                        )
                    })?;
                s.state = saved_state.clone();
                s.undo_stack = saved_undo.clone();
            }
            #[cfg(target_os = "macos")]
            Dsv41Exec::Metal { engine, slots } => {
                let s = slots
                    .get_mut(slot)
                    .ok_or_else(|| anyhow::anyhow!("slot {slot} out of bounds"))?;
                let (_, saved) = s.snapshots.get(&snap.remote_snap_id).ok_or_else(|| {
                    anyhow::anyhow!(
                        "DeepSeek-V4.1 Metal snapshot {} not found for slot {slot}",
                        snap.remote_snap_id
                    )
                })?;
                s.state.restore_host_snapshot(engine.device(), saved)?;
                s.live_tokens.clear();
                s.live_tokens.extend_from_slice(&snap.tokens);
            }
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Dsv41Exec::Cuda { slots, .. } => {
                let s = slots
                    .get_mut(slot)
                    .ok_or_else(|| anyhow::anyhow!("slot {slot} out of bounds"))?;
                let (_, saved) = s.snapshots.get(&snap.remote_snap_id).ok_or_else(|| {
                    anyhow::anyhow!(
                        "DeepSeek-V4.1 CUDA snapshot {} not found for slot {slot}",
                        snap.remote_snap_id
                    )
                })?;
                s.state.restore_host_snapshot(saved)?;
                s.live_tokens.clear();
                s.live_tokens.extend_from_slice(&snap.tokens);
            }
        }
        Ok(())
    }

    fn rollback_slot(&mut self, slot: usize, to_pos: usize) -> Result<()> {
        self.rollback_slot_inner(slot, to_pos)
    }

    fn moe_cache_stats(&self) -> Option<MoeCacheStats> {
        match &self.exec {
            Dsv41Exec::Cpu { .. } => None,
            #[cfg(target_os = "macos")]
            Dsv41Exec::Metal { engine, .. } => engine.expert_lru_stats().map(Into::into),
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Dsv41Exec::Cuda { engine, .. } => engine.hybrid_moe_stats().map(Into::into),
        }
    }
}

/// Static 2-variant [`DecoderBackend`] wrapper routing standard/Mistral-5 models to `B` and
/// `deepseek_v41` models to [`Dsv41GenericBackend`] without altering `B`'s internal struct layout.
pub enum HybridDecoderBackend<B> {
    /// Standard generic backend (`CpuDecoderBackend`, `MetalDecoderBackend`, `CudaDecoderBackend`).
    Native(B),
    /// DeepSeek-V4.1 generic bridge (`MLA/DSA + compressed KV + 4-stream mHC + Engram + MoE`).
    DeepSeekV41(Box<Dsv41GenericBackend>),
}

impl<B> HybridDecoderBackend<B> {
    /// Borrows the native backend variant if active (`None` for `deepseek_v41`).
    #[inline]
    #[must_use]
    pub const fn as_native(&self) -> Option<&B> {
        match self {
            Self::Native(b) => Some(b),
            Self::DeepSeekV41(_) => None,
        }
    }

    /// Mutably borrows the native backend variant if active (`None` for `deepseek_v41`).
    #[inline]
    #[must_use]
    pub const fn as_native_mut(&mut self) -> Option<&mut B> {
        match self {
            Self::Native(b) => Some(b),
            Self::DeepSeekV41(_) => None,
        }
    }

    /// Borrows the DeepSeek-V4.1 bridge variant if active.
    #[inline]
    #[must_use]
    pub fn as_dsv41(&self) -> Option<&Dsv41GenericBackend> {
        match self {
            Self::Native(_) => None,
            Self::DeepSeekV41(d) => Some(d),
        }
    }
}

impl<B: DecoderBackend> DecoderBackend for HybridDecoderBackend<B> {
    type VisionSpan = B::VisionSpan;

    fn backend_name(&self) -> &'static str {
        match self {
            Self::Native(b) => b.backend_name(),
            Self::DeepSeekV41(d) => d.backend_name(),
        }
    }

    fn device_name(&self) -> String {
        match self {
            Self::Native(b) => b.device_name(),
            Self::DeepSeekV41(d) => d.device_name(),
        }
    }

    fn arch_spec(&self) -> &DecoderArchSpec {
        match self {
            Self::Native(b) => b.arch_spec(),
            Self::DeepSeekV41(d) => d.arch_spec(),
        }
    }

    fn total_weight_bytes(&self) -> usize {
        match self {
            Self::Native(b) => b.total_weight_bytes(),
            Self::DeepSeekV41(d) => d.total_weight_bytes(),
        }
    }

    fn max_batch_limit(&self) -> usize {
        match self {
            Self::Native(b) => b.max_batch_limit(),
            Self::DeepSeekV41(d) => d.max_batch_limit(),
        }
    }

    fn kv_mode(&self) -> DecoderKvMode {
        match self {
            Self::Native(b) => b.kv_mode(),
            Self::DeepSeekV41(d) => d.kv_mode(),
        }
    }

    fn stage_range(&self) -> StageRange {
        match self {
            Self::Native(b) => b.stage_range(),
            Self::DeepSeekV41(d) => d.stage_range(),
        }
    }

    fn dflash_spec(&self) -> Option<Dflash2Spec> {
        match self {
            Self::Native(b) => b.dflash_spec(),
            Self::DeepSeekV41(d) => d.dflash_spec(),
        }
    }

    fn dfly2_spec(&self) -> Option<&siphon::Dfly2Spec> {
        match self {
            Self::Native(b) => b.dfly2_spec(),
            Self::DeepSeekV41(d) => d.dfly2_spec(),
        }
    }

    fn draft_dfly2_block(
        &mut self,
        slot: usize,
        pos_anchor: usize,
        global_base: usize,
        anchor_tok: u32,
        sampling: &siphon::SamplingParams,
        rng: &mut u64,
        need_logits: bool,
    ) -> Result<super::Dfly2DraftOutput> {
        match self {
            Self::Native(b) => b.draft_dfly2_block(
                slot,
                pos_anchor,
                global_base,
                anchor_tok,
                sampling,
                rng,
                need_logits,
            ),
            Self::DeepSeekV41(d) => d.draft_dfly2_block(
                slot,
                pos_anchor,
                global_base,
                anchor_tok,
                sampling,
                rng,
                need_logits,
            ),
        }
    }

    fn commit_dfly2_anchor(&mut self, slot: usize, accepted_row: usize) {
        match self {
            Self::Native(b) => b.commit_dfly2_anchor(slot, accepted_row),
            Self::DeepSeekV41(d) => d.commit_dfly2_anchor(slot, accepted_row),
        }
    }

    fn has_lora(&self) -> bool {
        match self {
            Self::Native(b) => b.has_lora(),
            Self::DeepSeekV41(d) => d.has_lora(),
        }
    }

    fn set_lora_token_mask(&mut self, mask: Option<&[bool]>) {
        match self {
            Self::Native(b) => b.set_lora_token_mask(mask),
            Self::DeepSeekV41(d) => d.set_lora_token_mask(mask),
        }
    }

    fn set_dflash_ctx_len(&mut self, slot: usize, ctx_len: usize) {
        match self {
            Self::Native(b) => b.set_dflash_ctx_len(slot, ctx_len),
            Self::DeepSeekV41(d) => d.set_dflash_ctx_len(slot, ctx_len),
        }
    }

    fn commit_dflash_context(&mut self, slot: usize, pos0: usize, n_toks: usize) -> Result<()> {
        match self {
            Self::Native(b) => b.commit_dflash_context(slot, pos0, n_toks),
            Self::DeepSeekV41(d) => d.commit_dflash_context(slot, pos0, n_toks),
        }
    }

    fn stash_dflash_taps(&mut self, slots: &[usize], positions: &[usize]) -> Result<()> {
        match self {
            Self::Native(b) => b.stash_dflash_taps(slots, positions),
            Self::DeepSeekV41(d) => d.stash_dflash_taps(slots, positions),
        }
    }

    fn draft_dflash_block(
        &mut self,
        slot: usize,
        anchor: u32,
        temp: f32,
        rng: &mut u64,
    ) -> Result<Dflash2DraftStep> {
        match self {
            Self::Native(b) => b.draft_dflash_block(slot, anchor, temp, rng),
            Self::DeepSeekV41(d) => d.draft_dflash_block(slot, anchor, temp, rng),
        }
    }

    fn read_dflash_cand_ids(&self) -> Result<Vec<u32>> {
        match self {
            Self::Native(b) => b.read_dflash_cand_ids(),
            Self::DeepSeekV41(d) => d.read_dflash_cand_ids(),
        }
    }

    fn verify_dflash_stochastic(
        &mut self,
        draft: &Dflash2DraftStep,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2VerifyOutcome> {
        match self {
            Self::Native(b) => b.verify_dflash_stochastic(draft, sampling, rng),
            Self::DeepSeekV41(d) => d.verify_dflash_stochastic(draft, sampling, rng),
        }
    }

    fn encode_vision_images(
        &mut self,
        images: &[(usize, &PreparedImage)],
        cached_tokens: usize,
    ) -> Result<EncodedVisionBatch<Self::VisionSpan>> {
        match self {
            Self::Native(b) => b.encode_vision_images(images, cached_tokens),
            Self::DeepSeekV41(_) => {
                ensure!(
                    images.is_empty(),
                    "multimodal vision inputs are not supported on deepseek_v41 generic backend"
                );
                Ok(EncodedVisionBatch::default())
            }
        }
    }

    fn wait_idle(&mut self) -> Result<()> {
        match self {
            Self::Native(b) => b.wait_idle(),
            Self::DeepSeekV41(d) => d.wait_idle(),
        }
    }

    fn after_vision_prefill(&mut self) {
        match self {
            Self::Native(b) => b.after_vision_prefill(),
            Self::DeepSeekV41(d) => d.after_vision_prefill(),
        }
    }

    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        match self {
            Self::Native(b) => {
                b.forward_chunk(tokens, kv_mode, compute_logits, all_rows_logits, run_argmax)
            }
            Self::DeepSeekV41(d) => {
                d.forward_chunk(tokens, kv_mode, compute_logits, all_rows_logits, run_argmax)
            }
        }
    }

    fn forward_chunk_with_vision(
        &mut self,
        tokens: &[u32],
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        vision_spans: &[(usize, &Self::VisionSpan, usize)],
    ) -> Result<()> {
        match self {
            Self::Native(b) => b.forward_chunk_with_vision(
                tokens,
                kv_mode,
                compute_logits,
                all_rows_logits,
                run_argmax,
                vision_spans,
            ),
            Self::DeepSeekV41(d) => {
                ensure!(
                    vision_spans.is_empty(),
                    "multimodal vision splicing is not supported on deepseek_v41 generic backend"
                );
                d.forward_chunk(tokens, kv_mode, compute_logits, all_rows_logits, run_argmax)
            }
        }
    }

    fn forward_hidden_chunk(
        &mut self,
        input: StageInput<'_>,
        n_toks: usize,
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        match self {
            Self::Native(b) => b.forward_hidden_chunk(
                input,
                n_toks,
                kv_mode,
                compute_logits,
                all_rows_logits,
                run_argmax,
            ),
            Self::DeepSeekV41(d) => d.forward_hidden_chunk(
                input,
                n_toks,
                kv_mode,
                compute_logits,
                all_rows_logits,
                run_argmax,
            ),
        }
    }

    fn read_hidden_bf16(&self, n_toks: usize, dst: &mut [u8]) -> Result<()> {
        match self {
            Self::Native(b) => b.read_hidden_bf16(n_toks, dst),
            Self::DeepSeekV41(d) => d.read_hidden_bf16(n_toks, dst),
        }
    }

    fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
        match self {
            Self::Native(b) => b.read_logits(rows),
            Self::DeepSeekV41(d) => d.read_logits(rows),
        }
    }

    fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
        match self {
            Self::Native(b) => b.read_argmax(rows),
            Self::DeepSeekV41(d) => d.read_argmax(rows),
        }
    }

    fn read_argmax_one(&self) -> Result<u32> {
        match self {
            Self::Native(b) => b.read_argmax_one(),
            Self::DeepSeekV41(d) => d.read_argmax_one(),
        }
    }

    fn swa_snapshot_layout(&self, slot: usize) -> (usize, usize) {
        match self {
            Self::Native(b) => b.swa_snapshot_layout(slot),
            Self::DeepSeekV41(d) => d.swa_snapshot_layout(slot),
        }
    }

    fn mamba_snapshot_layout(&self, slot: usize) -> Vec<(usize, usize)> {
        match self {
            Self::Native(b) => b.mamba_snapshot_layout(slot),
            Self::DeepSeekV41(d) => d.mamba_snapshot_layout(slot),
        }
    }

    fn dflash_snapshot_layer_bytes(&self) -> Vec<usize> {
        match self {
            Self::Native(b) => b.dflash_snapshot_layer_bytes(),
            Self::DeepSeekV41(d) => d.dflash_snapshot_layer_bytes(),
        }
    }

    fn has_remote_snapshots(&self) -> bool {
        match self {
            Self::Native(b) => b.has_remote_snapshots(),
            Self::DeepSeekV41(d) => d.has_remote_snapshots(),
        }
    }

    fn on_slot_reset(&mut self, slot: usize) {
        match self {
            Self::Native(b) => b.on_slot_reset(slot),
            Self::DeepSeekV41(d) => d.on_slot_reset(slot),
        }
    }

    fn on_snapshot_evicted(&mut self, slot: usize, snap_id: u64) {
        match self {
            Self::Native(b) => b.on_snapshot_evicted(slot, snap_id),
            Self::DeepSeekV41(d) => d.on_snapshot_evicted(slot, snap_id),
        }
    }

    fn copy_swa_snapshot_to_host(
        &mut self,
        slot: usize,
        snap: &mut SwaPrefixSnapshot,
    ) -> Result<()> {
        match self {
            Self::Native(b) => b.copy_swa_snapshot_to_host(slot, snap),
            Self::DeepSeekV41(d) => d.copy_swa_snapshot_to_host(slot, snap),
        }
    }

    fn restore_swa_snapshot_from_host(
        &mut self,
        slot: usize,
        snap: &SwaPrefixSnapshot,
    ) -> Result<()> {
        match self {
            Self::Native(b) => b.restore_swa_snapshot_from_host(slot, snap),
            Self::DeepSeekV41(d) => d.restore_swa_snapshot_from_host(slot, snap),
        }
    }

    fn global_kv_row_bytes(&mut self) -> Option<Vec<usize>> {
        match self {
            Self::Native(b) => b.global_kv_row_bytes(),
            Self::DeepSeekV41(d) => d.global_kv_row_bytes(),
        }
    }

    fn copy_global_kv_to_host(&mut self, first: usize, rows: usize, dst: &mut [u8]) -> Result<()> {
        match self {
            Self::Native(b) => b.copy_global_kv_to_host(first, rows, dst),
            Self::DeepSeekV41(d) => d.copy_global_kv_to_host(first, rows, dst),
        }
    }

    fn restore_global_kv_from_host(
        &mut self,
        first: usize,
        rows: usize,
        stored: usize,
        src: &[u8],
    ) -> Result<()> {
        match self {
            Self::Native(b) => b.restore_global_kv_from_host(first, rows, stored, src),
            Self::DeepSeekV41(d) => d.restore_global_kv_from_host(first, rows, stored, src),
        }
    }

    fn prefetch_engram_tokens(&mut self, tokens: &[u32]) {
        match self {
            Self::Native(b) => b.prefetch_engram_tokens(tokens),
            Self::DeepSeekV41(d) => d.prefetch_engram_tokens(tokens),
        }
    }

    fn rollback_slot(&mut self, slot: usize, to_pos: usize) -> Result<()> {
        match self {
            Self::Native(b) => b.rollback_slot(slot, to_pos),
            Self::DeepSeekV41(d) => d.rollback_slot(slot, to_pos),
        }
    }

    fn moe_cache_stats(&self) -> Option<MoeCacheStats> {
        match self {
            Self::Native(b) => b.moe_cache_stats(),
            Self::DeepSeekV41(d) => d.moe_cache_stats(),
        }
    }
}
