//! Native NVIDIA CUDA runtime for Mistral 5 (`NemoChonk-Nano-95B-A7B` / hybrid GDP + DSA +
//! 512-expert MXFP4/AbsVQ MoE + 3-token sequential MTP), backed by Laminar's 34-kernel
//! `stdlib/mistral5.lam` CUDA bundle (`sm_120a` Blackwell / `sm_89` Ada / `sm_80`+).

pub mod kernels;
pub mod weights;

use std::path::Path;

use anyhow::{Context as _, Result, ensure};
use cudarc::driver::{CudaSlice, CudaStream};
use siphon::Mistral5Config;
use siphon_kernels::{Mistral5Profile, ModelKernelProfile};

use crate::gpu::{Cubins, Gpu, HostMapped, KernelArgs};

use self::{
    kernels::{
        Mistral5Kernels, cfg, dispatch_linear_bf16, dispatch_linear_bf16_f32, dispatch_linear_wm,
        dispatch_linear_wm_f32, launch_wide_residual_op, ptr_at,
    },
    weights::{
        AbsVqCodebooks, EmbedStorage, FfnWeights, Mistral5MtpWeights, MixerWeights, MoeFfnWeights,
    },
};

pub use self::weights::{Mistral5CudaWeights, Mistral5DensePrecision};
pub use crate::absvq::{Mistral5KvPrecision, Mistral5MoePrecision, MoeMatrixFormat};

/// Default prefill chunk size for Mistral 5 CUDA execution.
pub const DEFAULT_PREFILL_CHUNK: usize = 256;

struct GdpState {
    /// `[conv_dim * (conv_kernel_size - 1)]` F32 causal conv state.
    conv_state: CudaSlice<u8>,
    /// `[n_v_heads * v_head_dim * qk_head_dim]` F32 recurrent state.
    ssm_state: CudaSlice<u8>,
    /// `[max_verify, conv_elems]` F32 speculative rollback snapshots.
    conv_snapshots: CudaSlice<u8>,
    /// `[max_verify, ssm_elems]` F32 speculative rollback snapshots.
    ssm_snapshots: CudaSlice<u8>,
    conv_elems: usize,
    ssm_elems: usize,
}

/// Maximum rows computed simultaneously in `scratch.idx_scores` (`8 * 256K * 4B = 8 MiB`).
const IDX_SCORE_CHUNK: usize = 8;

#[must_use]
const fn idx_score_chunk_for_capacity(capacity: usize) -> usize {
    if capacity >= 524_288 {
        4
    } else {
        IDX_SCORE_CHUNK
    }
}

enum DsaKvCache {
    Bf16 {
        k_cache: CudaSlice<u8>,
        v_cache: CudaSlice<u8>,
    },
    Nvfp4 {
        k_q: CudaSlice<u8>,
        k_s: CudaSlice<u8>,
        v_q: CudaSlice<u8>,
        v_s: CudaSlice<u8>,
    },
    Nvfp4Host {
        k_q: HostMapped<u8>,
        k_s: HostMapped<u8>,
        v_q: HostMapped<u8>,
        v_s: HostMapped<u8>,
    },
}

impl DsaKvCache {
    fn alloc(
        stream: &std::sync::Arc<CudaStream>,
        capacity: usize,
        head_dim: usize,
        kv_precision: Mistral5KvPrecision,
    ) -> Result<Self> {
        match kv_precision {
            Mistral5KvPrecision::Bf16 => Ok(Self::Bf16 {
                k_cache: stream.alloc_zeros::<u8>(capacity * head_dim * 2)?,
                v_cache: stream.alloc_zeros::<u8>(capacity * head_dim * 2)?,
            }),
            Mistral5KvPrecision::Nvfp4 => Ok(Self::Nvfp4 {
                k_q: stream.alloc_zeros::<u8>(capacity * (head_dim / 2))?,
                k_s: stream.alloc_zeros::<u8>(capacity * (head_dim / 16) * 2)?,
                v_q: stream.alloc_zeros::<u8>(capacity * (head_dim / 2))?,
                v_s: stream.alloc_zeros::<u8>(capacity * (head_dim / 16) * 2)?,
            }),
            Mistral5KvPrecision::Nvfp4Host => Ok(Self::Nvfp4Host {
                k_q: HostMapped::alloc_zeros(stream, capacity * (head_dim / 2))?,
                k_s: HostMapped::alloc_zeros(stream, capacity * (head_dim / 16) * 2)?,
                v_q: HostMapped::alloc_zeros(stream, capacity * (head_dim / 2))?,
                v_s: HostMapped::alloc_zeros(stream, capacity * (head_dim / 16) * 2)?,
            }),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IdxKCacheMode {
    Bf16,
    Fp8,
    Int4,
    Fp8Host,
}

enum IdxKCache {
    Bf16(CudaSlice<u8>),
    Fp8 {
        q: CudaSlice<u8>,
        s: CudaSlice<u8>,
    },
    Int4 {
        q: CudaSlice<u8>,
        s: CudaSlice<u8>,
    },
    Fp8Host {
        q: HostMapped<u8>,
        s: HostMapped<u8>,
    },
}

impl IdxKCache {
    fn alloc(
        stream: &std::sync::Arc<CudaStream>,
        capacity: usize,
        idx_dim: usize,
        mode: IdxKCacheMode,
    ) -> Result<Self> {
        match mode {
            IdxKCacheMode::Bf16 => Ok(Self::Bf16(
                stream.alloc_zeros::<u8>(capacity * idx_dim * 2)?,
            )),
            IdxKCacheMode::Fp8 => Ok(Self::Fp8 {
                q: stream.alloc_zeros::<u8>(capacity * idx_dim)?,
                s: stream.alloc_zeros::<u8>(capacity * 4)?,
            }),
            IdxKCacheMode::Int4 => Ok(Self::Int4 {
                q: stream.alloc_zeros::<u8>(capacity * (idx_dim / 2))?,
                s: stream.alloc_zeros::<u8>(capacity * (idx_dim / 32) * 2)?,
            }),
            IdxKCacheMode::Fp8Host => Ok(Self::Fp8Host {
                q: HostMapped::alloc_zeros(stream, capacity * idx_dim)?,
                s: HostMapped::alloc_zeros(stream, capacity * 4)?,
            }),
        }
    }
}

struct DsaState {
    kv: DsaKvCache,
    idx_k_cache: Option<IdxKCache>,
}

struct Mistral5MtpState {
    dsa: DsaState,
    pos: usize,
    ready: bool,
    ready_h_offset: usize,
    concat_buf: CudaSlice<u8>,
    residual_buf: CudaSlice<u8>,
    h_in_buf: CudaSlice<u8>,
    h_out_buf: CudaSlice<u8>,
    draft_logits: CudaSlice<u8>,
}

/// Saved GDP recurrent/conv state and final target hidden vector at a verified prompt prefix,
/// enabling bit-exact multi-turn KV+GDP prefix reuse without re-prefilling prior turns.
#[derive(Debug, Clone)]
pub struct Mistral5PrefixSnapshot {
    tokens: Vec<u32>,
    gdp: Vec<Option<(Vec<u8>, Vec<u8>)>>,
    last_target_h: Option<Vec<u8>>,
    mtp_valid: bool,
}

impl Mistral5PrefixSnapshot {
    /// Exact token prefix represented by this snapshot.
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

/// Output of one lossless speculative MTP decode round.
#[derive(Debug, Clone)]
pub struct MtpStepResult {
    /// Verified accepted tokens emitted this round (`1..=draft_steps + 1`).
    pub tokens: Vec<u32>,
    /// Number of draft tokens proposed this round.
    pub drafted: usize,
    /// Number of proposed draft tokens accepted (`0..=drafted`).
    pub accepted: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LogitsMode {
    None,
    LastOnly,
    TargetHiddenOnly,
    TargetHiddenAndLast,
    TargetHiddenAndAll,
}

struct KvStageScratch {
    k_q: CudaSlice<u8>,
    k_s: CudaSlice<u8>,
    v_q: CudaSlice<u8>,
    v_s: CudaSlice<u8>,
}

struct ScratchBuffers {
    token_ids: CudaSlice<u8>,
    embed_gathered: CudaSlice<u8>,
    streams: CudaSlice<u8>,
    normed1: CudaSlice<u8>,
    normed2: CudaSlice<u8>,
    qkv_buf: CudaSlice<u8>,
    decay_beta: CudaSlice<u8>,
    mixer_tmp: CudaSlice<u8>,
    mixer_out: CudaSlice<u8>,
    idx_q_norm: CudaSlice<u8>,
    idx_q: CudaSlice<u8>,
    idx_kw: CudaSlice<u8>,
    idx_scores: CudaSlice<u8>,
    topk_indices: CudaSlice<u8>,
    kv_stage: Option<KvStageScratch>,
    ffn_hidden: CudaSlice<u8>,
    ffn_out: CudaSlice<u8>,
    router_logits: CudaSlice<u8>,
    moe_topk_ids: CudaSlice<u8>,
    moe_topk_weights: CudaSlice<u8>,
    moe_latent_in: CudaSlice<u8>,
    moe_rot_buf: CudaSlice<u8>,
    moe_expert_hidden: CudaSlice<u8>,
    moe_latent_out: CudaSlice<u8>,
    moe_routed_out: CudaSlice<u8>,
    target_h: CudaSlice<u8>,
    logits: CudaSlice<u8>,
}

/// Optional offline calibration collector for routed MoE `W2` input activations (`x = clamped_relu2(W1 h)`).
///
/// Activated only when `SIPHON_CALIB_W2_OUT` is set; accumulates exact per-expert `(count, sum_x, sum_x2)`
/// across all MoE layers and writes the binary file on drop.
struct W2ActCollector {
    out_path: std::path::PathBuf,
    block_to_moe: Vec<Option<usize>>,
    moe_blocks: Vec<u32>,
    n_experts: usize,
    hidden: usize,
    counts: Vec<u32>,
    sum_x: Vec<f32>,
    sum_x2: Vec<f32>,
    ids_buf: Vec<u8>,
    hid_buf: Vec<u8>,
}

impl W2ActCollector {
    fn from_env(weights: &Mistral5CudaWeights, config: &Mistral5Config) -> Option<Self> {
        let out_path = std::env::var_os("SIPHON_CALIB_W2_OUT")?;
        if out_path.is_empty() {
            return None;
        }
        let mc = config.moe.as_ref()?;
        let mut block_to_moe = vec![None; weights.blocks.len()];
        let mut moe_blocks = Vec::new();
        for (b_idx, blk) in weights.blocks.iter().enumerate() {
            if matches!(blk.ffn, FfnWeights::Moe { .. }) {
                block_to_moe[b_idx] = Some(moe_blocks.len());
                #[expect(clippy::cast_possible_truncation, reason = "block index < 64")]
                moe_blocks.push(b_idx as u32);
            }
        }
        let n_moe = moe_blocks.len();
        let n_experts = mc.num_experts;
        let hidden = mc.expert_hidden_dim;
        Some(Self {
            out_path: std::path::PathBuf::from(out_path),
            block_to_moe,
            moe_blocks,
            n_experts,
            hidden,
            counts: vec![0u32; n_moe * n_experts],
            sum_x: vec![0.0f32; n_moe * n_experts * hidden],
            sum_x2: vec![0.0f32; n_moe * n_experts * hidden],
            ids_buf: Vec::new(),
            hid_buf: Vec::new(),
        })
    }

    fn record(
        &mut self,
        stream: &std::sync::Arc<CudaStream>,
        scratch: &ScratchBuffers,
        b_idx: usize,
        m: usize,
        topk: usize,
    ) -> Result<()> {
        let Some(moe_idx) = self.block_to_moe.get(b_idx).copied().flatten() else {
            return Ok(());
        };
        let n_slots = m * topk;
        let ids_bytes = n_slots * 4;
        let hid_bytes = n_slots * self.hidden * 2;
        if self.ids_buf.len() < ids_bytes {
            self.ids_buf.resize(ids_bytes, 0);
        }
        if self.hid_buf.len() < hid_bytes {
            self.hid_buf.resize(hid_bytes, 0);
        }
        stream.memcpy_dtoh(
            &scratch.moe_topk_ids.slice(..ids_bytes),
            &mut self.ids_buf[..ids_bytes],
        )?;
        stream.memcpy_dtoh(
            &scratch.moe_expert_hidden.slice(..hid_bytes),
            &mut self.hid_buf[..hid_bytes],
        )?;
        stream.synchronize()?;

        let layer_exp_base = moe_idx * self.n_experts;
        for s in 0..n_slots {
            let e = u32::from_le_bytes([
                self.ids_buf[s * 4],
                self.ids_buf[s * 4 + 1],
                self.ids_buf[s * 4 + 2],
                self.ids_buf[s * 4 + 3],
            ]) as usize;
            if e >= self.n_experts {
                continue;
            }
            let ce_idx = layer_exp_base + e;
            self.counts[ce_idx] = self.counts[ce_idx].saturating_add(1);
            let dst_base = ce_idx * self.hidden;
            let src_base = s * self.hidden * 2;
            let sx = &mut self.sum_x[dst_base..dst_base + self.hidden];
            let sx2 = &mut self.sum_x2[dst_base..dst_base + self.hidden];
            let raw = &self.hid_buf[src_base..src_base + self.hidden * 2];
            for (c, &pair) in raw.as_chunks::<2>().0.iter().enumerate() {
                let v = half::bf16::from_le_bytes(pair).to_f32();
                sx[c] += v;
                sx2[c] += v * v;
            }
        }
        Ok(())
    }
}

impl Drop for W2ActCollector {
    fn drop(&mut self) {
        use std::io::Write as _;
        let Ok(file) = std::fs::File::create(&self.out_path) else {
            return;
        };
        let mut w = std::io::BufWriter::with_capacity(8 * 1024 * 1024, file);
        #[expect(clippy::cast_possible_truncation, reason = "dimensions fit in u32")]
        let hdr = [
            self.moe_blocks.len() as u32,
            self.n_experts as u32,
            self.hidden as u32,
        ];
        for v in hdr {
            let _ = w.write_all(&v.to_le_bytes());
        }
        for &b in &self.moe_blocks {
            let _ = w.write_all(&b.to_le_bytes());
        }
        for &c in &self.counts {
            let _ = w.write_all(&c.to_le_bytes());
        }
        for &v in &self.sum_x {
            let _ = w.write_all(&v.to_le_bytes());
        }
        for &v in &self.sum_x2 {
            let _ = w.write_all(&v.to_le_bytes());
        }
        let _ = w.flush();
        let total_hits: u64 = self.counts.iter().map(|&c| u64::from(c)).sum();
        eprintln!(
            "[calib-w2] wrote {} ({} layers, {} total routed slots)",
            self.out_path.display(),
            self.moe_blocks.len(),
            total_hits
        );
    }
}

/// Thin CUDA buffer wrapper around shared [`crate::absvq::LatentCovCollector`].
struct CudaLatentCovCollector {
    inner: crate::absvq::LatentCovCollector,
    dim: usize,
    raw_buf: Vec<u8>,
}

impl CudaLatentCovCollector {
    fn from_env(weights: &Mistral5CudaWeights, config: &Mistral5Config) -> Option<Self> {
        let mc = config.moe.as_ref()?;
        let moe_blocks: Vec<usize> = weights
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| matches!(b.ffn, FfnWeights::Moe { .. }).then_some(i))
            .collect();
        let inner = crate::absvq::LatentCovCollector::from_env(
            weights.blocks.len(),
            &moe_blocks,
            mc.expert_latent_dim,
        )?;
        Some(Self {
            inner,
            dim: mc.expert_latent_dim,
            raw_buf: Vec::new(),
        })
    }

    fn record(
        &mut self,
        stream: &std::sync::Arc<CudaStream>,
        scratch: &ScratchBuffers,
        b_idx: usize,
        m: usize,
    ) -> Result<()> {
        if !self.inner.tracks_block(b_idx) {
            return Ok(());
        }
        let bytes = m * self.dim * 2;
        if self.raw_buf.len() < bytes {
            self.raw_buf.resize(bytes, 0);
        }
        stream.memcpy_dtoh(
            &scratch.moe_latent_in.slice(..bytes),
            &mut self.raw_buf[..bytes],
        )?;
        stream.synchronize()?;
        self.inner
            .record_bf16_bytes(b_idx, m, &self.raw_buf[..bytes]);
        Ok(())
    }
}

/// Complete native NVIDIA CUDA inference runner for Mistral 5 (`NemoChonk`).
pub struct Mistral5CudaModel {
    gpu: Gpu,
    device_name: String,
    kernels: Mistral5Kernels,
    config: Mistral5Config,
    weights: Mistral5CudaWeights,
    gdp_states: Vec<Option<GdpState>>,
    dsa_states: Vec<Option<DsaState>>,
    mtp_state: Option<Mistral5MtpState>,
    scratch: ScratchBuffers,
    logits_host: Vec<f32>,
    draft_logits_host: Vec<f32>,
    w2_calib: Option<W2ActCollector>,
    lat_calib: Option<CudaLatentCovCollector>,
    capacity: usize,
    max_chunk: usize,
    max_verify: usize,
    kv_precision: Mistral5KvPrecision,
    pos: usize,
}

impl Mistral5CudaModel {
    /// Loads a Mistral 5 checkpoint directory onto CUDA device `gpu_index`.
    ///
    /// Spawns background Laminar JIT compilation for `stdlib/mistral5.lam` overlapped with
    /// safetensors weight loading so first-run kernel compilation adds near-zero wall-clock time.
    ///
    /// # Errors
    ///
    /// Returns an error if config loading, Laminar JIT compilation, or VRAM allocation fails.
    pub fn load(
        gpu_index: usize,
        model_dir: impl AsRef<Path>,
        capacity: usize,
        max_chunk: usize,
        precision: Mistral5DensePrecision,
    ) -> Result<Self> {
        Self::load_with_options(
            gpu_index,
            model_dir,
            capacity,
            max_chunk,
            precision,
            Mistral5KvPrecision::Bf16,
            Mistral5MoePrecision::Mxfp4,
        )
    }

    /// Loads a Mistral 5 checkpoint onto `gpu_index` with explicit dense, KV cache, and MoE precisions.
    ///
    /// # Errors
    ///
    /// Returns an error if config loading, Laminar JIT compilation, or VRAM allocation fails.
    pub fn load_with_options(
        gpu_index: usize,
        model_dir: impl AsRef<Path>,
        capacity: usize,
        max_chunk: usize,
        precision: Mistral5DensePrecision,
        kv_precision: Mistral5KvPrecision,
        moe_precision: Mistral5MoePrecision,
    ) -> Result<Self> {
        let dir = model_dir.as_ref();
        let jit_prewarm = crate::jit::ModelJitPrewarm::spawn(dir);
        let gpu = Gpu::new(gpu_index)?;
        let config = Mistral5Config::load(dir)?;
        let weights = Mistral5CudaWeights::load_with_moe(
            gpu.stream(),
            dir,
            &config,
            precision,
            moe_precision,
        )?;
        if let Some(prewarm) = jit_prewarm {
            prewarm.finish()?;
        }
        let profile = ModelKernelProfile::Mistral5(Mistral5Profile {
            dim: config.dim,
            num_experts: config.moe.as_ref().map_or(512, |m| m.num_experts),
            top_k: config.moe.as_ref().map_or(10, |m| m.num_experts_per_tok),
            n_layers: config.n_layers,
            rms_norm_eps: config.norm_eps,
        });
        let modules = Cubins::for_profile(&profile)?;
        let kernels = Mistral5Kernels::load(gpu.context(), &modules)?;
        Self::from_parts(
            gpu,
            kernels,
            config,
            weights,
            capacity,
            max_chunk,
            kv_precision,
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "allocates per-block GDP/DSA/MTP CUDA buffers and shared scratch slabs"
    )]
    fn from_parts(
        gpu: Gpu,
        kernels: Mistral5Kernels,
        config: Mistral5Config,
        weights: Mistral5CudaWeights,
        capacity: usize,
        max_chunk: usize,
        kv_precision: Mistral5KvPrecision,
    ) -> Result<Self> {
        let stream = gpu.stream();
        let device_name = gpu
            .context()
            .name()
            .unwrap_or_else(|_| "NVIDIA CUDA GPU".to_owned());
        let max_chunk = max_chunk.max(1);
        let capacity = capacity.max(max_chunk);
        let dim = config.dim;
        let num_streams = config.num_residual_streams();

        let gdp_cfg = config.gdp.as_ref();
        let dsa_cfg = config.dsa.as_ref();
        let moe_cfg = config.moe.as_ref();

        let gdp_conv_dim = gdp_cfg.map_or(0, |g| {
            g.n_qk_heads * g.qk_head_dim
                + g.n_qk_heads * g.num_householder * g.qk_head_dim
                + g.n_v_heads * g.num_householder * g.v_head_dim
        });
        let gdp_out_dim = gdp_cfg.map_or(0, |g| g.n_v_heads * g.v_head_dim);
        let gdp_qkv_stride = gdp_conv_dim + gdp_out_dim;
        let gdp_db_stride = gdp_cfg.map_or(0, |g| g.n_v_heads * (1 + g.num_householder));

        let dsa_qkv_stride = (config.n_heads + 2 * config.n_kv_heads) * config.head_dim;
        let dsa_out_dim = config.n_heads * config.head_dim;
        let idx_heads = dsa_cfg.map_or(4, |d| d.n_heads);
        let idx_dim = dsa_cfg.map_or(128, |d| d.head_dim);
        let topk_dsa = dsa_cfg.map_or(2048, |d| d.topk);

        let num_experts = moe_cfg.map_or(1, |m| m.num_experts);
        let moe_topk = moe_cfg.map_or(1, |m| m.num_experts_per_tok);
        let moe_latent = moe_cfg.map_or(dim, |m| m.expert_latent_dim);
        let moe_hidden = moe_cfg.map_or(config.hidden_dim, |m| m.expert_hidden_dim);
        let max_ffn_hidden = config.hidden_dim.max(moe_hidden);

        let max_verify = weights
            .mtp
            .as_ref()
            .map_or(1, |m| (m.depth + 1).clamp(1, 8));
        // Auto-promote NVFP4 KV to zero-copy UVA host-pinned memory when remaining VRAM is
        // tight (e.g. 256K-1M context on a 32 GB RTX 5090), and pick the fastest DSA indexer
        // tier that fits remaining VRAM: FP8 VRAM (132 B/tok) -> block-32 INT4 VRAM (72 B/tok)
        // -> zero-copy UVA FP8Host (0 B VRAM, unlocks 1M-2M+ even on tight 29.7 GiB checkpoints).
        let n_main_dsa = weights
            .blocks
            .iter()
            .filter(|b| matches!(b.mixer, MixerWeights::Dsa(_)))
            .count();
        let n_dsa_layers = n_main_dsa + usize::from(weights.mtp.is_some());
        let free_vram = stream
            .context()
            .mem_get_info()
            .map_or(usize::MAX, |(f, _)| f);
        let fp8_idx_bytes = n_dsa_layers * capacity * (idx_dim + 4);
        let int4_idx_all_bytes = n_dsa_layers * capacity * (idx_dim / 2 + (idx_dim / 32) * 2);
        let int4_idx_main_bytes = n_main_dsa * capacity * (idx_dim / 2 + (idx_dim / 32) * 2);
        let idx_score_chunk = idx_score_chunk_for_capacity(capacity);
        let score_scratch_bytes = idx_score_chunk.min(max_chunk) * capacity * 4;
        // GDP states (~124 MiB w/ MTP) + misc scratch (~30 MiB) + CUDA allocator safety (~36 MiB).
        let state_scratch_headroom = 190 * 1024 * 1024 + score_scratch_bytes;

        let kv_precision = if kv_precision == Mistral5KvPrecision::Nvfp4 {
            let on_gpu_kv_bytes =
                n_dsa_layers * capacity * (config.head_dim + (config.head_dim / 4));
            if free_vram < on_gpu_kv_bytes + fp8_idx_bytes + 512 * 1024 * 1024 {
                Mistral5KvPrecision::Nvfp4Host
            } else {
                kv_precision
            }
        } else {
            kv_precision
        };

        let idx_env = std::env::var("SIPHON_IDX_CACHE").ok();
        let (main_idx_mode, mtp_idx_mode) = if !matches!(
            kv_precision,
            Mistral5KvPrecision::Nvfp4 | Mistral5KvPrecision::Nvfp4Host
        ) {
            (IdxKCacheMode::Bf16, IdxKCacheMode::Bf16)
        } else if let Some(ref forced) = idx_env {
            match forced.as_str() {
                "int4" => (IdxKCacheMode::Int4, IdxKCacheMode::Int4),
                "int4_mtp_host" => (IdxKCacheMode::Int4, IdxKCacheMode::Fp8Host),
                "fp8_host" | "host" => (IdxKCacheMode::Fp8Host, IdxKCacheMode::Fp8Host),
                _ => (IdxKCacheMode::Fp8, IdxKCacheMode::Fp8),
            }
        } else if free_vram >= fp8_idx_bytes + state_scratch_headroom {
            (IdxKCacheMode::Fp8, IdxKCacheMode::Fp8)
        } else if free_vram >= int4_idx_all_bytes + state_scratch_headroom {
            (IdxKCacheMode::Int4, IdxKCacheMode::Int4)
        } else if free_vram >= int4_idx_main_bytes + state_scratch_headroom {
            (IdxKCacheMode::Int4, IdxKCacheMode::Fp8Host)
        } else {
            (IdxKCacheMode::Fp8Host, IdxKCacheMode::Fp8Host)
        };

        if kv_precision == Mistral5KvPrecision::Nvfp4Host || main_idx_mode != IdxKCacheMode::Fp8 {
            eprintln!(
                "[mistral5-cuda] capacity={capacity}: kv={kv_precision:?}, idx={main_idx_mode:?} (mtp={mtp_idx_mode:?}), free VRAM {:.2} GiB",
                free_vram as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }

        let mut gdp_states = Vec::with_capacity(weights.blocks.len());
        let mut dsa_states = Vec::with_capacity(weights.blocks.len());
        for blk in &weights.blocks {
            match &blk.mixer {
                MixerWeights::Gdp(_) => {
                    let g = gdp_cfg.context("GDP layer missing `gdp` config")?;
                    let conv_elems = gdp_conv_dim * (g.conv_kernel_size - 1);
                    let ssm_elems = g.n_v_heads * g.v_head_dim * g.qk_head_dim;
                    gdp_states.push(Some(GdpState {
                        conv_state: stream.alloc_zeros::<u8>(conv_elems * 4)?,
                        ssm_state: stream.alloc_zeros::<u8>(ssm_elems * 4)?,
                        conv_snapshots: stream.alloc_zeros::<u8>(max_verify * conv_elems * 4)?,
                        ssm_snapshots: stream.alloc_zeros::<u8>(max_verify * ssm_elems * 4)?,
                        conv_elems,
                        ssm_elems,
                    }));
                    dsa_states.push(None);
                }
                MixerWeights::Dsa(dsa_w) => {
                    let kv = DsaKvCache::alloc(stream, capacity, config.head_dim, kv_precision)?;
                    let idx_k_cache = if dsa_w.indexer.is_some() {
                        Some(IdxKCache::alloc(stream, capacity, idx_dim, main_idx_mode)?)
                    } else {
                        None
                    };
                    gdp_states.push(None);
                    dsa_states.push(Some(DsaState { kv, idx_k_cache }));
                }
            }
        }

        let mtp_draft_slots = weights.mtp.as_ref().map_or(0, |m| m.depth.max(1));
        let mtp_state = if let Some(mtp_w) = weights.mtp.as_ref() {
            let mtp_idx_dim = mtp_w.dsa_cfg.head_dim;
            let kv = DsaKvCache::alloc(stream, capacity, config.head_dim, kv_precision)?;
            let idx_k_cache = if mtp_w.dsa.indexer.is_some() {
                Some(IdxKCache::alloc(
                    stream,
                    capacity,
                    mtp_idx_dim,
                    mtp_idx_mode,
                )?)
            } else {
                None
            };
            Some(Mistral5MtpState {
                dsa: DsaState { kv, idx_k_cache },
                pos: 0,
                ready: false,
                ready_h_offset: 0,
                concat_buf: stream.alloc_zeros::<u8>(max_chunk * 2 * dim * 2)?,
                residual_buf: stream.alloc_zeros::<u8>(max_chunk * dim * 2)?,
                h_in_buf: stream.alloc_zeros::<u8>(max_chunk * dim * 2)?,
                h_out_buf: stream.alloc_zeros::<u8>(max_chunk * dim * 2)?,
                draft_logits: stream.alloc_zeros::<u8>(mtp_draft_slots * config.vocab_size * 4)?,
            })
        } else {
            None
        };

        let max_qkv_stride = gdp_qkv_stride.max(dsa_qkv_stride).max(dim);
        let max_mixer_tmp = gdp_out_dim.max(dsa_out_dim).max(dim);

        let kv_stage_cap = topk_dsa
            .max(weights.mtp.as_ref().map_or(0, |m| m.dsa_cfg.topk))
            .max(1);
        let kv_stage = if kv_precision == Mistral5KvPrecision::Nvfp4Host {
            let q_bytes = kv_stage_cap * (config.head_dim / 2);
            let s_bytes = kv_stage_cap * (config.head_dim / 16) * 2;
            Some(KvStageScratch {
                k_q: stream.alloc_zeros::<u8>(q_bytes)?,
                k_s: stream.alloc_zeros::<u8>(s_bytes)?,
                v_q: stream.alloc_zeros::<u8>(q_bytes)?,
                v_s: stream.alloc_zeros::<u8>(s_bytes)?,
            })
        } else {
            None
        };

        let scratch = ScratchBuffers {
            token_ids: stream.alloc_zeros::<u8>(max_chunk * 4)?,
            embed_gathered: stream.alloc_zeros::<u8>(max_chunk * dim * 2)?,
            streams: stream.alloc_zeros::<u8>(max_chunk * num_streams * dim * 4)?,
            normed1: stream.alloc_zeros::<u8>(max_chunk * dim * 2)?,
            normed2: stream.alloc_zeros::<u8>(max_chunk * dim * 2)?,
            qkv_buf: stream.alloc_zeros::<u8>(max_chunk * max_qkv_stride * 2)?,
            decay_beta: stream.alloc_zeros::<u8>(max_chunk * gdp_db_stride.max(1) * 2)?,
            mixer_tmp: stream.alloc_zeros::<u8>(max_chunk * max_mixer_tmp * 2)?,
            mixer_out: stream.alloc_zeros::<u8>(max_chunk * dim * 2)?,
            idx_q_norm: stream.alloc_zeros::<u8>(max_chunk * dim * 2)?,
            idx_q: stream.alloc_zeros::<u8>(max_chunk * idx_heads * idx_dim * 2)?,
            idx_kw: stream.alloc_zeros::<u8>(max_chunk * (idx_dim + idx_heads) * 2)?,
            idx_scores: stream.alloc_zeros::<u8>(idx_score_chunk.min(max_chunk) * capacity * 4)?,
            topk_indices: stream.alloc_zeros::<u8>(max_chunk * topk_dsa * 4)?,
            kv_stage,
            ffn_hidden: stream.alloc_zeros::<u8>(max_chunk * max_ffn_hidden * 2)?,
            ffn_out: stream.alloc_zeros::<u8>(max_chunk * dim * 2)?,
            router_logits: stream.alloc_zeros::<u8>(max_chunk * num_experts * 4)?,
            moe_topk_ids: stream.alloc_zeros::<u8>(max_chunk * moe_topk * 4)?,
            moe_topk_weights: stream.alloc_zeros::<u8>(max_chunk * moe_topk * 4)?,
            moe_latent_in: stream.alloc_zeros::<u8>(max_chunk * moe_latent * 2)?,
            moe_rot_buf: stream
                .alloc_zeros::<u8>(max_chunk * (moe_topk * moe_hidden).max(moe_latent) * 4)?,
            moe_expert_hidden: stream.alloc_zeros::<u8>(max_chunk * moe_topk * moe_hidden * 2)?,
            moe_latent_out: stream.alloc_zeros::<u8>(max_chunk * moe_latent * 2)?,
            moe_routed_out: stream.alloc_zeros::<u8>(max_chunk * dim * 2)?,
            target_h: stream.alloc_zeros::<u8>(max_chunk * dim * 2)?,
            logits: stream.alloc_zeros::<u8>(max_verify * config.vocab_size * 4)?,
        };

        let logits_host = vec![0.0f32; max_verify * config.vocab_size];
        let draft_logits_host = vec![0.0f32; mtp_draft_slots * config.vocab_size];
        let w2_calib = W2ActCollector::from_env(&weights, &config);
        let lat_calib = CudaLatentCovCollector::from_env(&weights, &config);

        Ok(Self {
            gpu,
            device_name,
            kernels,
            config,
            weights,
            gdp_states,
            dsa_states,
            mtp_state,
            scratch,
            logits_host,
            draft_logits_host,
            w2_calib,
            lat_calib,
            capacity,
            max_chunk,
            max_verify,
            kv_precision,
            pos: 0,
        })
    }

    /// CUDA GPU name string.
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Total resident weight bytes in CUDA VRAM.
    #[must_use]
    pub const fn weight_bytes(&self) -> usize {
        self.weights.total_bytes()
    }

    /// Active dense linear precision (`Bf16` or `Mxfp8`).
    #[must_use]
    pub const fn dense_precision(&self) -> Mistral5DensePrecision {
        self.weights.precision
    }

    /// Configured DSA KV cache precision (`Bf16` or `Nvfp4`).
    #[must_use]
    pub const fn kv_precision(&self) -> Mistral5KvPrecision {
        self.kv_precision
    }

    /// Configured routed MoE expert storage precision (`Mxfp4`, `AbsVq256`, or `AbsVq4096`).
    #[must_use]
    pub const fn moe_precision(&self) -> Mistral5MoePrecision {
        self.weights.moe_precision
    }

    /// Current sequence position (number of tokens ingested).
    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// Whether the bundled sequential MTP speculative drafter was loaded from the checkpoint.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.weights.mtp.is_some()
    }

    /// Maximum speculative draft depth supported by the loaded MTP head (`0` if unavailable).
    #[must_use]
    pub fn mtp_depth(&self) -> usize {
        self.weights.mtp.as_ref().map_or(0, |m| m.depth)
    }

    /// Resets sequence position and zeroes all GDP recurrent/conv states and MTP state.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA memset fails.
    pub fn reset(&mut self) -> Result<()> {
        let stream = self.gpu.stream();
        self.pos = 0;
        for st in self.gdp_states.iter_mut().flatten() {
            stream.memset_zeros(&mut st.conv_state)?;
            stream.memset_zeros(&mut st.ssm_state)?;
        }
        if let Some(mtp_st) = self.mtp_state.as_mut() {
            mtp_st.pos = 0;
            mtp_st.ready = false;
            mtp_st.ready_h_offset = 0;
        }
        Ok(())
    }

    /// Captures a bit-exact GDP + MTP boundary snapshot at the current sequence position (`self.pos`).
    ///
    /// Returns `Ok(None)` if `self.pos == 0` or `tokens.len() != self.pos`.
    ///
    /// # Errors
    ///
    /// Returns an error if device-to-host copies fail.
    pub fn capture_prefix_snapshot(
        &self,
        tokens: Vec<u32>,
    ) -> Result<Option<Mistral5PrefixSnapshot>> {
        if self.pos == 0 || tokens.len() != self.pos {
            return Ok(None);
        }
        let stream = self.gpu.stream();
        let mut gdp = Vec::with_capacity(self.gdp_states.len());
        for opt in &self.gdp_states {
            if let Some(st) = opt.as_ref() {
                let mut conv = vec![0u8; st.conv_state.len()];
                let mut ssm = vec![0u8; st.ssm_state.len()];
                stream.memcpy_dtoh(&st.conv_state, &mut conv)?;
                stream.memcpy_dtoh(&st.ssm_state, &mut ssm)?;
                gdp.push(Some((conv, ssm)));
            } else {
                gdp.push(None);
            }
        }
        let (last_target_h, mtp_valid) = if let Some(mtp_st) = self.mtp_state.as_ref()
            && mtp_st.ready
            && mtp_st.pos == self.pos
        {
            let h_bytes = self.config.dim * 2;
            let start = mtp_st.ready_h_offset;
            let end = start + h_bytes;
            if end <= self.scratch.target_h.len() {
                let mut buf = vec![0u8; h_bytes];
                stream.memcpy_dtoh(&self.scratch.target_h.slice(start..end), &mut buf)?;
                (Some(buf), true)
            } else {
                (None, false)
            }
        } else {
            (None, false)
        };
        stream.synchronize()?;
        Ok(Some(Mistral5PrefixSnapshot {
            tokens,
            gdp,
            last_target_h,
            mtp_valid,
        }))
    }

    fn restore_gdp_snapshot(&mut self, snap: &Mistral5PrefixSnapshot) -> Result<()> {
        ensure!(
            snap.gdp.len() == self.gdp_states.len(),
            "prefix snapshot GDP layer count mismatch"
        );
        let stream = self.gpu.stream();
        for (dst_opt, src_opt) in self.gdp_states.iter_mut().zip(&snap.gdp) {
            if let (Some(dst), Some((conv, ssm))) = (dst_opt.as_mut(), src_opt.as_ref()) {
                stream.memcpy_htod(conv, &mut dst.conv_state)?;
                stream.memcpy_htod(ssm, &mut dst.ssm_state)?;
            }
        }
        self.pos = snap.tokens.len();
        Ok(())
    }

    /// Restores `snap` (reusing live append-only DSA KV slots) and prefills only `suffix` for plain
    /// decoding.
    ///
    /// # Errors
    ///
    /// Returns an error if `suffix` is empty, exceeds capacity, or CUDA execution fails.
    pub fn restore_prefix_and_prefill(
        &mut self,
        snap: &Mistral5PrefixSnapshot,
        suffix: &[u32],
    ) -> Result<&[f32]> {
        ensure!(!suffix.is_empty(), "suffix must not be empty");
        self.restore_gdp_snapshot(snap)?;
        self.prefill(suffix)
    }

    /// Restores `snap` (reusing live append-only main and MTP DSA KV slots) and prefills only
    /// `suffix` for lossless MTP speculative decoding.
    ///
    /// # Errors
    ///
    /// Returns an error if `suffix` is empty, exceeds capacity, or CUDA execution fails.
    pub fn restore_prefix_and_prefill_mtp(
        &mut self,
        snap: &Mistral5PrefixSnapshot,
        suffix: &[u32],
        temp: f32,
        top_p: f32,
        min_p: f32,
        rng: &mut u64,
    ) -> Result<Option<u32>> {
        ensure!(!suffix.is_empty(), "suffix must not be empty");
        if self.weights.mtp.is_none() || self.mtp_state.is_none() {
            let logits = self.restore_prefix_and_prefill(snap, suffix)?;
            return Ok(Some(sample_logits(logits, temp, top_p, min_p, rng)));
        }
        let Some(ref h_bytes) = snap.last_target_h else {
            return Ok(None);
        };
        if !snap.mtp_valid || snap.tokens.is_empty() {
            return Ok(None);
        }
        ensure!(
            snap.tokens.len() + suffix.len() <= self.capacity,
            "prompt length {} exceeds capacity {}",
            snap.tokens.len() + suffix.len(),
            self.capacity
        );
        self.restore_gdp_snapshot(snap)?;
        if let Some(mtp_st) = self.mtp_state.as_mut() {
            mtp_st.pos = self.pos - 1;
            mtp_st.ready = false;
        }
        self.gpu.stream().memcpy_htod(
            h_bytes,
            &mut self.scratch.target_h.slice_mut(..h_bytes.len()),
        )?;
        self.run_mtp_from_target_h(&[suffix[0]], false, None)?;
        let first_tok = self.prefill_mtp(suffix, temp, top_p, min_p, rng)?;
        Ok(Some(first_tok))
    }

    fn download_logits(&mut self, num_rows: usize) -> Result<()> {
        let count = num_rows * self.config.vocab_size;
        let byte_len = count * 4;
        // SAFETY: `logits_host` is a valid aligned `f32` slice of length `>= count`.
        let host_bytes = unsafe {
            std::slice::from_raw_parts_mut(self.logits_host.as_mut_ptr().cast::<u8>(), byte_len)
        };
        self.gpu
            .stream()
            .memcpy_dtoh(&self.scratch.logits.slice(..byte_len), host_bytes)?;
        self.gpu.stream().synchronize()?;
        Ok(())
    }

    fn download_draft_logits_slot(&mut self, slot: usize) -> Result<()> {
        let vocab = self.config.vocab_size;
        let start = slot * vocab * 4;
        let end = start + vocab * 4;
        let mtp_st = self.mtp_state.as_ref().context("MTP state missing")?;
        // SAFETY: `draft_logits_host[slot*vocab..(slot+1)*vocab]` is valid `f32` memory.
        let host_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                self.draft_logits_host[slot * vocab..]
                    .as_mut_ptr()
                    .cast::<u8>(),
                vocab * 4,
            )
        };
        self.gpu
            .stream()
            .memcpy_dtoh(&mtp_st.draft_logits.slice(start..end), host_bytes)?;
        self.gpu.stream().synchronize()?;
        Ok(())
    }

    /// Prefills a prompt token sequence and returns the final token's F32 logits (`[vocab_size]`).
    ///
    /// # Errors
    ///
    /// Returns an error if `prompt` is empty, exceeds KV capacity, or CUDA execution fails.
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<&[f32]> {
        ensure!(!prompt.is_empty(), "prompt must not be empty");
        ensure!(
            self.pos + prompt.len() <= self.capacity,
            "prompt length {} + pos {} exceeds capacity {}",
            prompt.len(),
            self.pos,
            self.capacity
        );
        if let Some(mtp_st) = self.mtp_state.as_mut() {
            mtp_st.ready = false;
        }
        let chunks: Vec<&[u32]> = prompt.chunks(self.max_chunk).collect();
        for (i, chunk) in chunks.iter().enumerate() {
            let mode = if i + 1 == chunks.len() {
                LogitsMode::LastOnly
            } else {
                LogitsMode::None
            };
            self.forward_chunk(chunk, mode, false)?;
        }
        self.download_logits(1)?;
        Ok(&self.logits_host[..self.config.vocab_size])
    }

    /// Runs a single decode step for `token_id` and returns the F32 logits (`[vocab_size]`).
    ///
    /// # Errors
    ///
    /// Returns an error if KV capacity is exceeded or CUDA execution fails.
    pub fn step(&mut self, token_id: u32) -> Result<&[f32]> {
        ensure!(
            self.pos < self.capacity,
            "decode position {} reached KV capacity {}",
            self.pos,
            self.capacity
        );
        self.forward_chunk(&[token_id], LogitsMode::LastOnly, false)?;
        self.download_logits(1)?;
        Ok(&self.logits_host[..self.config.vocab_size])
    }

    /// Prefills both the main model and the bundled MTP drafter, sampling and returning the
    /// first generated token while priming the MTP head with the first speculative draft.
    ///
    /// # Errors
    ///
    /// Returns an error if `prompt` is empty, exceeds KV capacity, or CUDA execution fails.
    pub fn prefill_mtp(
        &mut self,
        prompt: &[u32],
        temp: f32,
        top_p: f32,
        min_p: f32,
        rng: &mut u64,
    ) -> Result<u32> {
        ensure!(!prompt.is_empty(), "prompt must not be empty");
        ensure!(
            self.pos + prompt.len() <= self.capacity,
            "prompt length {} + pos {} exceeds capacity {}",
            prompt.len(),
            self.pos,
            self.capacity
        );
        if self.weights.mtp.is_none() || self.mtp_state.is_none() {
            let logits = self.prefill(prompt)?;
            return Ok(sample_logits(logits, temp, top_p, min_p, rng));
        }

        let base_mtp_pos = self.pos;
        if let Some(mtp_st) = self.mtp_state.as_mut() {
            mtp_st.pos = base_mtp_pos;
            mtp_st.ready = false;
        }

        let mut offset = 0usize;
        let mut first_tok = 0u32;
        while offset < prompt.len() {
            let end = (offset + self.max_chunk).min(prompt.len());
            let chunk = &prompt[offset..end];
            let is_last = end == prompt.len();
            let mode = if is_last {
                LogitsMode::TargetHiddenAndLast
            } else {
                LogitsMode::TargetHiddenOnly
            };
            self.forward_chunk(chunk, mode, false)?;

            if is_last {
                self.download_logits(1)?;
                let logits = &self.logits_host[..self.config.vocab_size];
                first_tok = sample_logits(logits, temp, top_p, min_p, rng);
                let mut mtp_toks = Vec::with_capacity(chunk.len());
                if offset + 1 < prompt.len() {
                    mtp_toks.extend_from_slice(&prompt[offset + 1..prompt.len()]);
                }
                mtp_toks.push(first_tok);
                self.run_mtp_from_target_h(&mtp_toks, true, None)?;
                self.download_draft_logits_slot(0)?;
            } else {
                let mtp_toks = &prompt[(offset + 1)..=end];
                self.run_mtp_from_target_h(mtp_toks, false, None)?;
            }
            offset = end;
        }

        if let Some(mtp_st) = self.mtp_state.as_mut() {
            mtp_st.ready = true;
        }
        Ok(first_tok)
    }

    /// Executes one lossless speculative MTP decode round (`1..=draft_steps + 1` tokens).
    ///
    /// # Errors
    ///
    /// Returns an error if KV capacity is exceeded or CUDA execution fails.
    #[expect(
        clippy::too_many_lines,
        reason = "sequential draft, single-pass batched verify, lossless rejection, and GPU rollback"
    )]
    pub fn step_mtp(
        &mut self,
        last_tok: u32,
        draft_steps: usize,
        temp: f32,
        top_p: f32,
        min_p: f32,
        rng: &mut u64,
    ) -> Result<MtpStepResult> {
        ensure!(
            self.pos < self.capacity,
            "decode position {} reached KV capacity {}",
            self.pos,
            self.capacity
        );

        let mtp_depth = self.mtp_depth();
        let mtp_ready = self.mtp_state.as_ref().is_some_and(|s| s.ready);
        let max_k = draft_steps
            .min(mtp_depth)
            .min(self.max_verify.saturating_sub(1))
            .min(self.capacity.saturating_sub(self.pos + 1));

        if !mtp_ready || max_k == 0 {
            let logits = self.step(last_tok)?;
            let next = sample_logits(logits, temp, top_p, min_p, rng);
            return Ok(MtpStepResult {
                tokens: vec![next],
                drafted: 0,
                accepted: 0,
            });
        }

        let vocab = self.config.vocab_size;
        let dim_bytes = self.config.dim * 2;
        let base_pos = self.pos;

        // 1. Sequential drafting: d_1 comes from primed `draft_logits_host[0..vocab]`;
        //    run `k - 1` 1-token MTP steps for d_2..d_k.
        let mut drafts = Vec::with_capacity(max_k);
        drafts.push(sample_logits(
            &self.draft_logits_host[..vocab],
            temp,
            top_p,
            min_p,
            rng,
        ));

        for step in 1..max_k {
            {
                let mtp_st = self.mtp_state.as_mut().expect("checked ready");
                let src_off = if step == 1 { mtp_st.ready_h_offset } else { 0 };
                let src_slice = mtp_st.h_out_buf.slice(src_off..src_off + dim_bytes);
                let mut dst_slice = mtp_st.h_in_buf.slice_mut(..dim_bytes);
                self.gpu.stream().memcpy_dtod(&src_slice, &mut dst_slice)?;
            }
            let prev_draft = drafts[step - 1];
            self.run_mtp_single_draft(prev_draft, base_pos + step - 1, step)?;
            self.download_draft_logits_slot(step)?;
            drafts.push(sample_logits(
                &self.draft_logits_host[step * vocab..(step + 1) * vocab],
                temp,
                top_p,
                min_p,
                rng,
            ));
        }

        // 2. Single-pass batched main-model verify of [last_tok, d_1, ..., d_k]
        let mut verify_toks = Vec::with_capacity(1 + max_k);
        verify_toks.push(last_tok);
        verify_toks.extend_from_slice(&drafts);
        self.forward_chunk(&verify_toks, LogitsMode::TargetHiddenAndAll, true)?;
        self.download_logits(1 + max_k)?;

        // 3. Lossless verification (exact greedy or exact rejection + residual sampling).
        let mut accepted_toks = Vec::with_capacity(1 + max_k);
        let mut accepted_drafts = 0usize;
        {
            let target_all = &self.logits_host[..(1 + max_k) * vocab];
            let draft_all = &self.draft_logits_host[..max_k * vocab];

            if temp <= 0.0 {
                let mut rejected = false;
                for (i, &d_tok) in drafts.iter().enumerate() {
                    let t_logits = &target_all[i * vocab..(i + 1) * vocab];
                    let t_best = argmax_f32(t_logits);
                    if d_tok == t_best {
                        accepted_toks.push(d_tok);
                        accepted_drafts += 1;
                    } else {
                        accepted_toks.push(t_best);
                        rejected = true;
                        break;
                    }
                }
                if !rejected {
                    let bonus_logits = &target_all[max_k * vocab..(max_k + 1) * vocab];
                    accepted_toks.push(argmax_f32(bonus_logits));
                }
            } else {
                let mut rejected = false;
                for (i, &d_tok) in drafts.iter().enumerate() {
                    let t_logits = &target_all[i * vocab..(i + 1) * vocab];
                    let d_logits = &draft_all[i * vocab..(i + 1) * vocab];
                    match verify_stochastic_draft(
                        d_tok, t_logits, d_logits, temp, top_p, min_p, rng,
                    ) {
                        None => {
                            accepted_toks.push(d_tok);
                            accepted_drafts += 1;
                        }
                        Some(resampled) => {
                            accepted_toks.push(resampled);
                            rejected = true;
                            break;
                        }
                    }
                }
                if !rejected {
                    let bonus_logits = &target_all[max_k * vocab..(max_k + 1) * vocab];
                    accepted_toks.push(sample_logits(bonus_logits, temp, top_p, min_p, rng));
                }
            }
        }

        // 4. Roll back main position & GDP states + run verified MTP catchup.
        self.pos = base_pos + accepted_drafts + 1;
        let rollback_slot = if accepted_drafts < max_k {
            Some(accepted_drafts)
        } else {
            None
        };
        if let Some(mtp_st) = self.mtp_state.as_mut() {
            mtp_st.pos = base_pos;
        }
        self.run_mtp_from_target_h(&accepted_toks, true, rollback_slot)?;
        self.download_draft_logits_slot(0)?;

        Ok(MtpStepResult {
            tokens: accepted_toks,
            drafted: max_k,
            accepted: accepted_drafts,
        })
    }

    fn embed_table_ptr(&self, stream: &CudaStream) -> u64 {
        match &self.weights.embed_tokens {
            EmbedStorage::Gpu(buf) => ptr_at(buf, stream, 0),
            EmbedStorage::Host(_) => ptr_at(&self.scratch.embed_gathered, stream, 0),
        }
    }

    fn upload_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        let byte_len = tokens.len() * 4;
        match &self.weights.embed_tokens {
            EmbedStorage::Gpu(_) => {
                // SAFETY: `tokens` is a valid slice of `u32` (4 bytes each, little-endian).
                let bytes =
                    unsafe { std::slice::from_raw_parts(tokens.as_ptr().cast::<u8>(), byte_len) };
                self.gpu
                    .stream()
                    .memcpy_htod(bytes, &mut self.scratch.token_ids.slice_mut(..byte_len))?;
            }
            EmbedStorage::Host(host_embed) => {
                let row_bytes = self.config.dim * 2;
                let mut gathered = vec![0u8; tokens.len() * row_bytes];
                let mut identity_ids = Vec::with_capacity(tokens.len());
                for (i, &tok) in tokens.iter().enumerate() {
                    let src_off = (tok as usize) * row_bytes;
                    ensure!(
                        src_off + row_bytes <= host_embed.len(),
                        "token id {tok} out of host embed_tokens range"
                    );
                    gathered[i * row_bytes..(i + 1) * row_bytes]
                        .copy_from_slice(&host_embed[src_off..src_off + row_bytes]);
                    #[expect(clippy::cast_possible_truncation, reason = "chunk len <= max_chunk")]
                    identity_ids.push(i as u32);
                }
                let g_len = gathered.len();
                self.gpu.stream().memcpy_htod(
                    &gathered,
                    &mut self.scratch.embed_gathered.slice_mut(..g_len),
                )?;
                // SAFETY: `identity_ids` is a valid slice of `u32` (4 bytes each, little-endian).
                let id_bytes = unsafe {
                    std::slice::from_raw_parts(identity_ids.as_ptr().cast::<u8>(), byte_len)
                };
                self.gpu
                    .stream()
                    .memcpy_htod(id_bytes, &mut self.scratch.token_ids.slice_mut(..byte_len))?;
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        clippy::cast_possible_truncation,
        reason = "complete 40-block CUDA forward pass queued on one stream"
    )]
    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        logits_mode: LogitsMode,
        save_gdp_snapshots: bool,
    ) -> Result<()> {
        let t_len = tokens.len();
        ensure!(
            t_len > 0 && t_len <= self.max_chunk,
            "invalid chunk size {t_len}"
        );
        self.upload_tokens(tokens)?;

        let stream = self.gpu.stream();
        let k = &self.kernels;
        let start_pos = self.pos;
        let dim = self.config.dim as u32;
        let num_streams = self.config.num_residual_streams() as u32;
        let eps = self.config.norm_eps;
        let max_forget = self.config.wide_residual_max_forget();
        let clamp_scale = self.config.squared_relu_tanh_clamp_scale;
        let inv_clamp_scale = 1.0f32 / clamp_scale;
        let m = t_len as u32;

        // 1. Initialize wide residual streams from token embeddings.
        {
            let mut args = KernelArgs::default();
            args.u64(self.embed_table_ptr(stream))
                .u64(ptr_at(&self.scratch.token_ids, stream, 0))
                .u64(ptr_at(&self.scratch.streams, stream, 0))
                .u32(m)
                .u32(dim)
                .u32(num_streams);
            // SAFETY: arguments match `ml5_embed_wide_init` ABI.
            unsafe {
                args.launch(
                    stream,
                    &k.embed_wide_init,
                    cfg((dim.div_ceil(256), m, 1), (256, 1, 1)),
                )?;
            }
        }

        // 2. Run all hybrid decoder blocks on `stream`.
        for b_idx in 0..self.weights.blocks.len() {
            let blk = &self.weights.blocks[b_idx];

            // 2a. Block start: read mixer input (and shortcut MoE input BEFORE mixer writes).
            match &blk.ffn {
                FfnWeights::Moe { moe, .. } => {
                    launch_wide_residual_op(
                        stream,
                        k,
                        ptr_at(&self.scratch.streams, stream, 0),
                        ptr_at(&self.scratch.mixer_out, stream, 0),
                        ptr_at(&self.scratch.ffn_out, stream, 0),
                        ptr_at(&blk.attn_norm_w, stream, 0),
                        ptr_at(&self.scratch.normed1, stream, 0),
                        ptr_at(&moe.shortcut_norm_w, stream, 0),
                        ptr_at(&self.scratch.normed2, stream, 0),
                        m,
                        dim,
                        num_streams,
                        4 | 8,
                        eps,
                        max_forget,
                        [0.0; 4],
                        [0.0; 4],
                        blk.attn_conn.read,
                        moe.shortcut_read,
                    )?;
                }
                FfnWeights::None | FfnWeights::Dense { .. } => {
                    launch_wide_residual_op(
                        stream,
                        k,
                        ptr_at(&self.scratch.streams, stream, 0),
                        ptr_at(&self.scratch.mixer_out, stream, 0),
                        ptr_at(&self.scratch.ffn_out, stream, 0),
                        ptr_at(&blk.attn_norm_w, stream, 0),
                        ptr_at(&self.scratch.normed1, stream, 0),
                        ptr_at(&blk.attn_norm_w, stream, 0),
                        ptr_at(&self.scratch.normed2, stream, 0),
                        m,
                        dim,
                        num_streams,
                        4,
                        eps,
                        max_forget,
                        [0.0; 4],
                        [0.0; 4],
                        blk.attn_conn.read,
                        [0.0; 4],
                    )?;
                }
            }

            // 2b. Mixer: GDP linear attention or DSA sparse MQA.
            match &blk.mixer {
                MixerWeights::Gdp(gdp_w) => {
                    let g = self.config.gdp.as_ref().expect("gdp config");
                    let st = self.gdp_states[b_idx].as_ref().expect("gdp state");
                    let q_dim = (g.n_qk_heads * g.qk_head_dim) as u32;
                    let k_dim_g = (g.n_qk_heads * g.num_householder * g.qk_head_dim) as u32;
                    let v_dim = (g.n_v_heads * g.num_householder * g.v_head_dim) as u32;
                    let conv_dim = q_dim + k_dim_g + v_dim;
                    let out_dim = (g.n_v_heads * g.v_head_dim) as u32;
                    let qkv_stride = conv_dim + out_dim;
                    let db_stride = (g.n_v_heads * (1 + g.num_householder)) as u32;
                    let snap_flag = u32::from(save_gdp_snapshots);

                    dispatch_linear_wm(
                        stream,
                        k,
                        ptr_at(&self.scratch.normed1, stream, 0),
                        &gdp_w.wqkv_gate,
                        ptr_at(&self.scratch.qkv_buf, stream, 0),
                        m,
                        qkv_stride,
                        dim,
                        dim,
                        qkv_stride,
                        0,
                        0,
                    )?;
                    dispatch_linear_bf16(
                        stream,
                        k,
                        ptr_at(&self.scratch.normed1, stream, 0),
                        ptr_at(&gdp_w.w_decay_beta, stream, 0),
                        ptr_at(&self.scratch.decay_beta, stream, 0),
                        m,
                        db_stride,
                        dim,
                        dim,
                        db_stride,
                        0,
                        0,
                    )?;
                    {
                        let mut args = KernelArgs::default();
                        args.u64(ptr_at(&self.scratch.qkv_buf, stream, 0))
                            .u64(ptr_at(&st.conv_state, stream, 0))
                            .u64(ptr_at(&gdp_w.conv_w, stream, 0))
                            .u64(ptr_at(&st.conv_snapshots, stream, 0))
                            .u32(m)
                            .u32(conv_dim)
                            .u32(qkv_stride)
                            .u32(snap_flag);
                        // SAFETY: arguments match `ml5_gdp_conv1d_silu` ABI.
                        unsafe {
                            args.launch(
                                stream,
                                &k.gdp_conv1d_silu,
                                cfg((conv_dim.div_ceil(256), 1, 1), (256, 1, 1)),
                            )?;
                        }
                    }
                    {
                        #[expect(clippy::cast_precision_loss, reason = "small head dim")]
                        let q_scale = (g.qk_head_dim as f32).sqrt().recip();
                        let mut args = KernelArgs::default();
                        args.u64(ptr_at(&self.scratch.qkv_buf, stream, 0))
                            .u64(ptr_at(&self.scratch.decay_beta, stream, 0))
                            .u64(ptr_at(&gdp_w.a_log, stream, 0))
                            .u64(ptr_at(&gdp_w.dt_bias, stream, 0))
                            .u64(ptr_at(&st.ssm_state, stream, 0))
                            .u64(ptr_at(&self.scratch.mixer_tmp, stream, 0))
                            .u64(ptr_at(&st.ssm_snapshots, stream, 0))
                            .u32(m)
                            .u32(g.n_v_heads as u32)
                            .u32(g.qk_head_dim as u32)
                            .u32(g.v_head_dim as u32)
                            .u32(g.num_householder as u32)
                            .u32(qkv_stride)
                            .u32(db_stride)
                            .f32(q_scale)
                            .u32(snap_flag);
                        // SAFETY: arguments match `ml5_gdp_delta_householder3` ABI.
                        unsafe {
                            args.launch(
                                stream,
                                &k.gdp_delta_h3,
                                cfg((g.n_v_heads as u32, 1, 1), (128, 1, 1)),
                            )?;
                        }
                    }
                    {
                        let mut args = KernelArgs::default();
                        args.u64(ptr_at(&self.scratch.mixer_tmp, stream, 0))
                            .u64(ptr_at(&self.scratch.qkv_buf, stream, 0))
                            .u64(ptr_at(&gdp_w.o_norm_w, stream, 0))
                            .u32(m)
                            .u32(g.n_v_heads as u32)
                            .u32(g.v_head_dim as u32)
                            .u32(qkv_stride)
                            .u32(conv_dim)
                            .f32(eps);
                        // SAFETY: arguments match `ml5_gdp_mamba2_gated_rmsnorm` ABI.
                        unsafe {
                            args.launch(
                                stream,
                                &k.gdp_mamba2_norm,
                                cfg((g.n_v_heads as u32, m, 1), (32, 1, 1)),
                            )?;
                        }
                    }
                    dispatch_linear_wm(
                        stream,
                        k,
                        ptr_at(&self.scratch.mixer_tmp, stream, 0),
                        &gdp_w.o_proj,
                        ptr_at(&self.scratch.mixer_out, stream, 0),
                        m,
                        dim,
                        out_dim,
                        out_dim,
                        dim,
                        0,
                        0,
                    )?;
                }
                MixerWeights::Dsa(dsa_w) => {
                    let dsa_cfg = self.config.dsa.as_ref().expect("dsa config");
                    let st = self.dsa_states[b_idx].as_ref().expect("dsa state");
                    let n_heads = self.config.n_heads as u32;
                    let head_dim = self.config.head_dim as u32;
                    let q_size = n_heads * head_dim;
                    let qkv_stride = q_size + 2 * head_dim;
                    let topk = dsa_cfg.topk as u32;
                    let idx_heads = dsa_cfg.n_heads as u32;
                    let idx_dim = dsa_cfg.head_dim as u32;
                    let kw_stride = idx_dim + idx_heads;

                    dispatch_linear_wm(
                        stream,
                        k,
                        ptr_at(&self.scratch.normed1, stream, 0),
                        &dsa_w.wqkv,
                        ptr_at(&self.scratch.qkv_buf, stream, 0),
                        m,
                        qkv_stride,
                        dim,
                        dim,
                        qkv_stride,
                        0,
                        0,
                    )?;
                    launch_dsa_kv_append(
                        stream,
                        k,
                        &self.scratch.qkv_buf,
                        &st.kv,
                        m,
                        start_pos as u32,
                        head_dim,
                        qkv_stride,
                        q_size,
                        q_size + head_dim,
                    )?;

                    if let (Some(idx_w), Some(idx_k_cache)) =
                        (dsa_w.indexer.as_ref(), st.idx_k_cache.as_ref())
                    {
                        dispatch_linear_bf16(
                            stream,
                            k,
                            ptr_at(&self.scratch.normed1, stream, 0),
                            ptr_at(&idx_w.wk_weights_proj, stream, 0),
                            ptr_at(&self.scratch.idx_kw, stream, 0),
                            m,
                            kw_stride,
                            dim,
                            dim,
                            kw_stride,
                            0,
                            0,
                        )?;
                        launch_dsa_indexer_append(
                            stream,
                            k,
                            &self.scratch.idx_kw,
                            &idx_w.k_norm_w,
                            &idx_w.k_norm_b,
                            idx_k_cache,
                            m,
                            start_pos as u32,
                            idx_dim,
                            kw_stride,
                            dsa_cfg.norm_eps,
                        )?;
                        if start_pos + t_len > dsa_cfg.topk {
                            {
                                let mut args = KernelArgs::default();
                                args.u64(ptr_at(&self.scratch.normed1, stream, 0))
                                    .u64(ptr_at(&idx_w.q_input_norm_w, stream, 0))
                                    .u64(ptr_at(&idx_w.q_input_norm_b, stream, 0))
                                    .u64(ptr_at(&self.scratch.idx_q_norm, stream, 0))
                                    .u32(m)
                                    .u32(dim)
                                    .f32(dsa_cfg.norm_eps);
                                // SAFETY: arguments match `ml5_layernorm_bf16` ABI.
                                unsafe {
                                    args.launch(
                                        stream,
                                        &k.layernorm_bf16,
                                        cfg((m, 1, 1), (256, 1, 1)),
                                    )?;
                                }
                            }
                            dispatch_linear_wm(
                                stream,
                                k,
                                ptr_at(&self.scratch.idx_q_norm, stream, 0),
                                &idx_w.wq_b,
                                ptr_at(&self.scratch.idx_q, stream, 0),
                                m,
                                idx_heads * idx_dim,
                                dim,
                                dim,
                                idx_heads * idx_dim,
                                0,
                                0,
                            )?;
                            launch_dsa_indexer_scores_and_topk(
                                stream,
                                k,
                                &self.scratch.idx_q,
                                &self.scratch.idx_kw,
                                idx_k_cache,
                                &self.scratch.idx_scores,
                                &self.scratch.topk_indices,
                                m,
                                start_pos as u32,
                                idx_heads,
                                idx_dim,
                                kw_stride,
                                topk,
                                self.capacity as u32,
                            )?;
                        }
                    }

                    {
                        #[expect(clippy::cast_precision_loss, reason = "head_dim=256")]
                        let attn_scale = (head_dim as f32).sqrt().recip();
                        launch_dsa_mqa_attention(
                            stream,
                            k,
                            &self.scratch.qkv_buf,
                            &st.kv,
                            self.scratch.kv_stage.as_ref(),
                            &self.scratch.topk_indices,
                            &self.scratch.mixer_tmp,
                            m,
                            start_pos as u32,
                            n_heads,
                            head_dim,
                            qkv_stride,
                            topk,
                            attn_scale,
                        )?;
                    }
                    dispatch_linear_wm(
                        stream,
                        k,
                        ptr_at(&self.scratch.mixer_tmp, stream, 0),
                        &dsa_w.o_proj,
                        ptr_at(&self.scratch.mixer_out, stream, 0),
                        m,
                        dim,
                        q_size,
                        q_size,
                        dim,
                        0,
                        0,
                    )?;
                }
            }

            // 2c. Write mixer output into wide residual streams (+ FFN if present).
            match &blk.ffn {
                FfnWeights::None => {
                    launch_wide_residual_op(
                        stream,
                        k,
                        ptr_at(&self.scratch.streams, stream, 0),
                        ptr_at(&self.scratch.mixer_out, stream, 0),
                        ptr_at(&self.scratch.ffn_out, stream, 0),
                        ptr_at(&blk.attn_norm_w, stream, 0),
                        ptr_at(&self.scratch.normed1, stream, 0),
                        ptr_at(&blk.attn_norm_w, stream, 0),
                        ptr_at(&self.scratch.normed2, stream, 0),
                        m,
                        dim,
                        num_streams,
                        1,
                        eps,
                        max_forget,
                        blk.attn_conn.write,
                        blk.attn_conn.retention,
                        [0.0; 4],
                        [0.0; 4],
                    )?;
                }
                FfnWeights::Dense {
                    conn,
                    norm_w,
                    dense,
                } => {
                    launch_wide_residual_op(
                        stream,
                        k,
                        ptr_at(&self.scratch.streams, stream, 0),
                        ptr_at(&self.scratch.mixer_out, stream, 0),
                        ptr_at(&self.scratch.ffn_out, stream, 0),
                        ptr_at(norm_w, stream, 0),
                        ptr_at(&self.scratch.normed1, stream, 0),
                        ptr_at(norm_w, stream, 0),
                        ptr_at(&self.scratch.normed2, stream, 0),
                        m,
                        dim,
                        num_streams,
                        1 | 4,
                        eps,
                        max_forget,
                        blk.attn_conn.write,
                        blk.attn_conn.retention,
                        conn.read,
                        [0.0; 4],
                    )?;
                    let inter = self.config.hidden_dim as u32;
                    dispatch_linear_wm(
                        stream,
                        k,
                        ptr_at(&self.scratch.normed1, stream, 0),
                        &dense.w1,
                        ptr_at(&self.scratch.ffn_hidden, stream, 0),
                        m,
                        inter,
                        dim,
                        dim,
                        inter,
                        0,
                        0,
                    )?;
                    {
                        let n_el = m * inter;
                        let mut args = KernelArgs::default();
                        args.u64(ptr_at(&self.scratch.ffn_hidden, stream, 0))
                            .u32(n_el)
                            .f32(clamp_scale)
                            .f32(inv_clamp_scale);
                        // SAFETY: arguments match `ml5_clamped_relu2_inplace` ABI.
                        unsafe {
                            args.launch(
                                stream,
                                &k.clamped_relu2_inplace,
                                cfg((n_el.div_ceil(256), 1, 1), (256, 1, 1)),
                            )?;
                        }
                    }
                    dispatch_linear_wm(
                        stream,
                        k,
                        ptr_at(&self.scratch.ffn_hidden, stream, 0),
                        &dense.w2,
                        ptr_at(&self.scratch.ffn_out, stream, 0),
                        m,
                        dim,
                        inter,
                        inter,
                        dim,
                        0,
                        0,
                    )?;
                    launch_wide_residual_op(
                        stream,
                        k,
                        ptr_at(&self.scratch.streams, stream, 0),
                        ptr_at(&self.scratch.ffn_out, stream, 0),
                        ptr_at(&self.scratch.moe_routed_out, stream, 0),
                        ptr_at(norm_w, stream, 0),
                        ptr_at(&self.scratch.normed1, stream, 0),
                        ptr_at(norm_w, stream, 0),
                        ptr_at(&self.scratch.normed2, stream, 0),
                        m,
                        dim,
                        num_streams,
                        1,
                        eps,
                        max_forget,
                        conn.write,
                        conn.retention,
                        [0.0; 4],
                        [0.0; 4],
                    )?;
                }
                FfnWeights::Moe { conn, norm_w, moe } => {
                    let mc = self.config.moe.as_ref().expect("moe config");
                    let num_experts = mc.num_experts as u32;
                    let topk = mc.num_experts_per_tok as u32;
                    let latent_dim = mc.expert_latent_dim as u32;
                    let expert_hidden = mc.expert_hidden_dim as u32;
                    let shared_hidden = (mc.expert_hidden_dim * mc.num_shared_experts) as u32;

                    launch_wide_residual_op(
                        stream,
                        k,
                        ptr_at(&self.scratch.streams, stream, 0),
                        ptr_at(&self.scratch.mixer_out, stream, 0),
                        ptr_at(&self.scratch.ffn_out, stream, 0),
                        ptr_at(norm_w, stream, 0),
                        ptr_at(&self.scratch.normed1, stream, 0),
                        ptr_at(norm_w, stream, 0),
                        ptr_at(&self.scratch.normed2, stream, 0),
                        m,
                        dim,
                        num_streams,
                        1 | 4,
                        eps,
                        max_forget,
                        blk.attn_conn.write,
                        blk.attn_conn.retention,
                        conn.read,
                        [0.0; 4],
                    )?;

                    // Routed Latent MoE branch (reads pre-mixer shortcut `normed2`).
                    dispatch_linear_bf16_f32(
                        stream,
                        k,
                        ptr_at(&self.scratch.normed2, stream, 0),
                        ptr_at(&moe.gate, stream, 0),
                        ptr_at(&self.scratch.router_logits, stream, 0),
                        m,
                        num_experts,
                        dim,
                        dim,
                        num_experts,
                        0,
                        0,
                    )?;
                    {
                        let mut args = KernelArgs::default();
                        args.u64(ptr_at(&self.scratch.router_logits, stream, 0))
                            .u64(ptr_at(&moe.router_biases, stream, 0))
                            .u64(ptr_at(&self.scratch.moe_topk_ids, stream, 0))
                            .u64(ptr_at(&self.scratch.moe_topk_weights, stream, 0))
                            .u32(m)
                            .u32(num_experts)
                            .u32(topk)
                            .u32(u32::from(mc.router_bias_space == "logit"))
                            .f32(mc.routed_scale);
                        // SAFETY: arguments match `ml5_moe_sigmoid_bias_topk` ABI.
                        unsafe {
                            args.launch(
                                stream,
                                &k.moe_sigmoid_bias_topk,
                                cfg((m, 1, 1), (128, 1, 1)),
                            )?;
                        }
                    }
                    dispatch_linear_wm(
                        stream,
                        k,
                        ptr_at(&self.scratch.normed2, stream, 0),
                        &moe.down_proj,
                        ptr_at(&self.scratch.moe_latent_in, stream, 0),
                        m,
                        latent_dim,
                        dim,
                        dim,
                        latent_dim,
                        0,
                        0,
                    )?;
                    if let Some(lat_col) = self.lat_calib.as_mut() {
                        lat_col.record(stream, &self.scratch, b_idx, m as usize)?;
                    }
                    launch_moe_experts(
                        stream,
                        k,
                        &self.weights.absvq_cbs,
                        moe,
                        &self.scratch,
                        m,
                        topk,
                        latent_dim,
                        expert_hidden,
                        clamp_scale,
                        inv_clamp_scale,
                        self.w2_calib.as_mut().map(|c| (c, stream, b_idx)),
                    )?;
                    {
                        let mut args = KernelArgs::default();
                        args.u64(ptr_at(&self.scratch.moe_latent_out, stream, 0))
                            .u64(ptr_at(&moe.latent_norm_w, stream, 0))
                            .u64(ptr_at(&self.scratch.moe_latent_in, stream, 0))
                            .u32(m)
                            .u32(latent_dim)
                            .f32(eps);
                        // SAFETY: arguments match `ml5_rmsnorm_bf16` ABI.
                        unsafe {
                            args.launch(stream, &k.rmsnorm_bf16, cfg((m, 1, 1), (256, 1, 1)))?;
                        }
                    }
                    dispatch_linear_wm(
                        stream,
                        k,
                        ptr_at(&self.scratch.moe_latent_in, stream, 0),
                        &moe.up_proj,
                        ptr_at(&self.scratch.moe_routed_out, stream, 0),
                        m,
                        dim,
                        latent_dim,
                        latent_dim,
                        dim,
                        0,
                        0,
                    )?;

                    // Shared Expert branch (reads post-mixer `normed1`).
                    dispatch_linear_wm(
                        stream,
                        k,
                        ptr_at(&self.scratch.normed1, stream, 0),
                        &moe.shared_w1,
                        ptr_at(&self.scratch.ffn_hidden, stream, 0),
                        m,
                        shared_hidden,
                        dim,
                        dim,
                        shared_hidden,
                        0,
                        0,
                    )?;
                    {
                        let n_el = m * shared_hidden;
                        let mut args = KernelArgs::default();
                        args.u64(ptr_at(&self.scratch.ffn_hidden, stream, 0))
                            .u32(n_el)
                            .f32(clamp_scale)
                            .f32(inv_clamp_scale);
                        // SAFETY: arguments match `ml5_clamped_relu2_inplace` ABI.
                        unsafe {
                            args.launch(
                                stream,
                                &k.clamped_relu2_inplace,
                                cfg((n_el.div_ceil(256), 1, 1), (256, 1, 1)),
                            )?;
                        }
                    }
                    dispatch_linear_wm(
                        stream,
                        k,
                        ptr_at(&self.scratch.ffn_hidden, stream, 0),
                        &moe.shared_w2,
                        ptr_at(&self.scratch.ffn_out, stream, 0),
                        m,
                        dim,
                        shared_hidden,
                        shared_hidden,
                        dim,
                        0,
                        0,
                    )?;
                    launch_wide_residual_op(
                        stream,
                        k,
                        ptr_at(&self.scratch.streams, stream, 0),
                        ptr_at(&self.scratch.moe_routed_out, stream, 0),
                        ptr_at(&self.scratch.ffn_out, stream, 0),
                        ptr_at(norm_w, stream, 0),
                        ptr_at(&self.scratch.normed1, stream, 0),
                        ptr_at(norm_w, stream, 0),
                        ptr_at(&self.scratch.normed2, stream, 0),
                        m,
                        dim,
                        num_streams,
                        1 | 2,
                        eps,
                        max_forget,
                        conn.write,
                        conn.retention,
                        [0.0; 4],
                        [0.0; 4],
                    )?;
                }
            }
        }

        // 3. Final readout + optional LM head.
        let vocab_u32 = self.config.vocab_size as u32;
        match logits_mode {
            LogitsMode::None => {}
            LogitsMode::LastOnly => {
                let last_stream_off =
                    ((t_len - 1) as u64) * u64::from(num_streams) * u64::from(dim) * 4;
                launch_wide_residual_op(
                    stream,
                    k,
                    ptr_at(&self.scratch.streams, stream, last_stream_off),
                    ptr_at(&self.scratch.mixer_out, stream, 0),
                    ptr_at(&self.scratch.ffn_out, stream, 0),
                    ptr_at(&self.weights.final_norm_w, stream, 0),
                    ptr_at(&self.scratch.normed1, stream, 0),
                    ptr_at(&self.weights.final_norm_w, stream, 0),
                    ptr_at(&self.scratch.normed2, stream, 0),
                    1,
                    dim,
                    num_streams,
                    4,
                    eps,
                    max_forget,
                    [0.0; 4],
                    [0.0; 4],
                    self.weights.final_read_logit,
                    [0.0; 4],
                )?;
                dispatch_linear_wm_f32(
                    stream,
                    k,
                    ptr_at(&self.scratch.normed1, stream, 0),
                    &self.weights.lm_head,
                    ptr_at(&self.scratch.logits, stream, 0),
                    1,
                    vocab_u32,
                    dim,
                    dim,
                    vocab_u32,
                    0,
                    0,
                )?;
            }
            LogitsMode::TargetHiddenOnly
            | LogitsMode::TargetHiddenAndLast
            | LogitsMode::TargetHiddenAndAll => {
                launch_wide_residual_op(
                    stream,
                    k,
                    ptr_at(&self.scratch.streams, stream, 0),
                    ptr_at(&self.scratch.mixer_out, stream, 0),
                    ptr_at(&self.scratch.ffn_out, stream, 0),
                    ptr_at(&self.weights.final_norm_w, stream, 0),
                    ptr_at(&self.scratch.target_h, stream, 0),
                    ptr_at(&self.weights.final_norm_w, stream, 0),
                    ptr_at(&self.scratch.normed2, stream, 0),
                    m,
                    dim,
                    num_streams,
                    4,
                    eps,
                    max_forget,
                    [0.0; 4],
                    [0.0; 4],
                    self.weights.final_read_logit,
                    [0.0; 4],
                )?;
                match logits_mode {
                    LogitsMode::TargetHiddenAndLast => {
                        let last_h_off = ((t_len - 1) * self.config.dim * 2) as u64;
                        dispatch_linear_wm_f32(
                            stream,
                            k,
                            ptr_at(&self.scratch.target_h, stream, last_h_off),
                            &self.weights.lm_head,
                            ptr_at(&self.scratch.logits, stream, 0),
                            1,
                            vocab_u32,
                            dim,
                            dim,
                            vocab_u32,
                            0,
                            0,
                        )?;
                    }
                    LogitsMode::TargetHiddenAndAll => {
                        dispatch_linear_wm_f32(
                            stream,
                            k,
                            ptr_at(&self.scratch.target_h, stream, 0),
                            &self.weights.lm_head,
                            ptr_at(&self.scratch.logits, stream, 0),
                            m,
                            vocab_u32,
                            dim,
                            dim,
                            vocab_u32,
                            0,
                            0,
                        )?;
                    }
                    LogitsMode::TargetHiddenOnly | LogitsMode::None | LogitsMode::LastOnly => {}
                }
            }
        }

        self.pos += t_len;
        Ok(())
    }

    #[expect(clippy::cast_possible_truncation, reason = "dimensions fit in u32")]
    fn run_mtp_from_target_h(
        &mut self,
        tokens: &[u32],
        compute_last_logits: bool,
        gdp_rollback_slot: Option<usize>,
    ) -> Result<()> {
        let t_len = tokens.len();
        ensure!(
            t_len > 0 && t_len <= self.max_chunk,
            "invalid MTP chunk size {t_len}"
        );
        self.upload_tokens(tokens)?;
        let stream = self.gpu.stream();
        if let Some(slot) = gdp_rollback_slot {
            self.encode_gdp_rollback(stream, slot)?;
        }
        let mtp_w = self
            .weights
            .mtp
            .as_ref()
            .context("MTP weights not loaded")?;
        let mtp_st = self.mtp_state.as_ref().context("MTP state missing")?;
        let start_pos = mtp_st.pos;
        self.encode_mtp_forward(
            stream,
            mtp_w,
            mtp_st,
            t_len as u32,
            start_pos as u32,
            ptr_at(&self.scratch.target_h, stream, 0),
            compute_last_logits,
            ptr_at(&mtp_st.draft_logits, stream, 0),
        )?;
        let mtp_st = self.mtp_state.as_mut().expect("checked above");
        mtp_st.pos = start_pos + t_len;
        mtp_st.ready_h_offset = (t_len - 1) * self.config.dim * 2;
        Ok(())
    }

    #[expect(clippy::cast_possible_truncation, reason = "dimensions fit in u32")]
    fn run_mtp_single_draft(
        &mut self,
        token: u32,
        mtp_pos: usize,
        draft_slot: usize,
    ) -> Result<()> {
        self.upload_tokens(&[token])?;
        let stream = self.gpu.stream();
        let mtp_w = self
            .weights
            .mtp
            .as_ref()
            .context("MTP weights not loaded")?;
        let mtp_st = self.mtp_state.as_ref().context("MTP state missing")?;
        let logits_off = (draft_slot * self.config.vocab_size * 4) as u64;
        self.encode_mtp_forward(
            stream,
            mtp_w,
            mtp_st,
            1,
            mtp_pos as u32,
            ptr_at(&mtp_st.h_in_buf, stream, 0),
            true,
            ptr_at(&mtp_st.draft_logits, stream, logits_off),
        )
    }

    #[expect(clippy::cast_possible_truncation, reason = "state sizes fit in u32")]
    fn encode_gdp_rollback(&self, stream: &CudaStream, slot: usize) -> Result<()> {
        for st in self.gdp_states.iter().flatten() {
            {
                let n = st.conv_elems as u32;
                let mut args = KernelArgs::default();
                args.u64(ptr_at(&st.conv_snapshots, stream, 0))
                    .u64(ptr_at(&st.conv_state, stream, 0))
                    .u32(n)
                    .u32((slot * st.conv_elems) as u32);
                // SAFETY: arguments match `ml5_copy_f32` ABI.
                unsafe {
                    args.launch(
                        stream,
                        &self.kernels.copy_f32,
                        cfg((n.div_ceil(256), 1, 1), (256, 1, 1)),
                    )?;
                }
            }
            {
                let n = st.ssm_elems as u32;
                let mut args = KernelArgs::default();
                args.u64(ptr_at(&st.ssm_snapshots, stream, 0))
                    .u64(ptr_at(&st.ssm_state, stream, 0))
                    .u32(n)
                    .u32((slot * st.ssm_elems) as u32);
                // SAFETY: arguments match `ml5_copy_f32` ABI.
                unsafe {
                    args.launch(
                        stream,
                        &self.kernels.copy_f32,
                        cfg((n.div_ceil(256), 1, 1), (256, 1, 1)),
                    )?;
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::cast_possible_truncation,
        reason = "encodes complete 1-layer Mistral 5 MTP CUDA forward pass"
    )]
    fn encode_mtp_forward(
        &self,
        stream: &CudaStream,
        mtp_w: &Mistral5MtpWeights,
        mtp_st: &Mistral5MtpState,
        m: u32,
        start_pos: u32,
        h_in_ptr: u64,
        compute_last_logits: bool,
        logits_dst_ptr: u64,
    ) -> Result<()> {
        let k = &self.kernels;
        let dim = self.config.dim as u32;
        let eps = self.config.norm_eps;
        let clamp_scale = self.config.squared_relu_tanh_clamp_scale;
        let inv_clamp_scale = 1.0f32 / clamp_scale;

        // 1. [norm_e(embed(tok)) || norm_h(h_in)] -> mtp_st.concat_buf [m, 2*dim]
        let embed_norm_ref = mtp_w.norm_e_w.as_ref().unwrap_or(&mtp_w.final_norm_w);
        let hidden_norm_ref = mtp_w.norm_h_w.as_ref().unwrap_or(&mtp_w.final_norm_w);
        {
            let mut args = KernelArgs::default();
            args.u64(self.embed_table_ptr(stream))
                .u64(ptr_at(&self.scratch.token_ids, stream, 0))
                .u64(h_in_ptr)
                .u64(ptr_at(embed_norm_ref, stream, 0))
                .u64(ptr_at(hidden_norm_ref, stream, 0))
                .u64(ptr_at(&mtp_st.concat_buf, stream, 0))
                .u32(m)
                .u32(dim)
                .u32(u32::from(mtp_w.apply_norms))
                .f32(eps);
            // SAFETY: arguments match `ml5_mtp_embed_concat_norm` ABI.
            unsafe {
                args.launch(
                    stream,
                    &k.mtp_embed_concat_norm,
                    cfg((m, 1, 1), (256, 1, 1)),
                )?;
            }
        }

        // 2. Project [2*dim -> dim] into mtp_st.residual_buf
        dispatch_linear_wm(
            stream,
            k,
            ptr_at(&mtp_st.concat_buf, stream, 0),
            &mtp_w.linear,
            ptr_at(&mtp_st.residual_buf, stream, 0),
            m,
            dim,
            2 * dim,
            2 * dim,
            dim,
            0,
            0,
        )?;

        // 3. Attention pre-norm (and shortcut MoE pre-norm BEFORE attention mutates residual).
        {
            let mut args = KernelArgs::default();
            args.u64(ptr_at(&mtp_st.residual_buf, stream, 0))
                .u64(ptr_at(&mtp_w.attn_norm_w, stream, 0))
                .u64(ptr_at(&self.scratch.normed1, stream, 0))
                .u32(m)
                .u32(dim)
                .f32(eps);
            // SAFETY: arguments match `ml5_rmsnorm_bf16` ABI.
            unsafe {
                args.launch(stream, &k.rmsnorm_bf16, cfg((m, 1, 1), (256, 1, 1)))?;
            }
        }
        if mtp_w.has_shortcut
            && let Some(moe) = mtp_w.moe.as_ref()
        {
            let mut args = KernelArgs::default();
            args.u64(ptr_at(&mtp_st.residual_buf, stream, 0))
                .u64(ptr_at(&moe.shortcut_norm_w, stream, 0))
                .u64(ptr_at(&self.scratch.normed2, stream, 0))
                .u32(m)
                .u32(dim)
                .f32(eps);
            // SAFETY: arguments match `ml5_rmsnorm_bf16` ABI.
            unsafe {
                args.launch(stream, &k.rmsnorm_bf16, cfg((m, 1, 1), (256, 1, 1)))?;
            }
        }

        // 4. DSA Sparse MQA + Lightning Indexer using MTP's dedicated KV/indexer cache.
        {
            let dsa_w = &mtp_w.dsa;
            let dsa_cfg = &mtp_w.dsa_cfg;
            let st = &mtp_st.dsa;
            let n_heads = self.config.n_heads as u32;
            let head_dim = self.config.head_dim as u32;
            let q_size = n_heads * head_dim;
            let qkv_stride = q_size + 2 * head_dim;
            let topk = dsa_cfg.topk as u32;
            let idx_heads = dsa_cfg.n_heads as u32;
            let idx_dim = dsa_cfg.head_dim as u32;
            let kw_stride = idx_dim + idx_heads;

            dispatch_linear_wm(
                stream,
                k,
                ptr_at(&self.scratch.normed1, stream, 0),
                &dsa_w.wqkv,
                ptr_at(&self.scratch.qkv_buf, stream, 0),
                m,
                qkv_stride,
                dim,
                dim,
                qkv_stride,
                0,
                0,
            )?;
            launch_dsa_kv_append(
                stream,
                k,
                &self.scratch.qkv_buf,
                &st.kv,
                m,
                start_pos,
                head_dim,
                qkv_stride,
                q_size,
                q_size + head_dim,
            )?;
            if let (Some(idx_w), Some(idx_k_cache)) =
                (dsa_w.indexer.as_ref(), st.idx_k_cache.as_ref())
            {
                dispatch_linear_bf16(
                    stream,
                    k,
                    ptr_at(&self.scratch.normed1, stream, 0),
                    ptr_at(&idx_w.wk_weights_proj, stream, 0),
                    ptr_at(&self.scratch.idx_kw, stream, 0),
                    m,
                    kw_stride,
                    dim,
                    dim,
                    kw_stride,
                    0,
                    0,
                )?;
                launch_dsa_indexer_append(
                    stream,
                    k,
                    &self.scratch.idx_kw,
                    &idx_w.k_norm_w,
                    &idx_w.k_norm_b,
                    idx_k_cache,
                    m,
                    start_pos,
                    idx_dim,
                    kw_stride,
                    dsa_cfg.norm_eps,
                )?;
                if (start_pos + m) as usize > dsa_cfg.topk {
                    {
                        let mut args = KernelArgs::default();
                        args.u64(ptr_at(&self.scratch.normed1, stream, 0))
                            .u64(ptr_at(&idx_w.q_input_norm_w, stream, 0))
                            .u64(ptr_at(&idx_w.q_input_norm_b, stream, 0))
                            .u64(ptr_at(&self.scratch.idx_q_norm, stream, 0))
                            .u32(m)
                            .u32(dim)
                            .f32(dsa_cfg.norm_eps);
                        // SAFETY: arguments match `ml5_layernorm_bf16` ABI.
                        unsafe {
                            args.launch(stream, &k.layernorm_bf16, cfg((m, 1, 1), (256, 1, 1)))?;
                        }
                    }
                    dispatch_linear_wm(
                        stream,
                        k,
                        ptr_at(&self.scratch.idx_q_norm, stream, 0),
                        &idx_w.wq_b,
                        ptr_at(&self.scratch.idx_q, stream, 0),
                        m,
                        idx_heads * idx_dim,
                        dim,
                        dim,
                        idx_heads * idx_dim,
                        0,
                        0,
                    )?;
                    launch_dsa_indexer_scores_and_topk(
                        stream,
                        k,
                        &self.scratch.idx_q,
                        &self.scratch.idx_kw,
                        idx_k_cache,
                        &self.scratch.idx_scores,
                        &self.scratch.topk_indices,
                        m,
                        start_pos,
                        idx_heads,
                        idx_dim,
                        kw_stride,
                        topk,
                        self.capacity as u32,
                    )?;
                }
            }
            {
                #[expect(clippy::cast_precision_loss, reason = "head_dim=256")]
                let attn_scale = (head_dim as f32).sqrt().recip();
                launch_dsa_mqa_attention(
                    stream,
                    k,
                    &self.scratch.qkv_buf,
                    &st.kv,
                    self.scratch.kv_stage.as_ref(),
                    &self.scratch.topk_indices,
                    &self.scratch.mixer_tmp,
                    m,
                    start_pos,
                    n_heads,
                    head_dim,
                    qkv_stride,
                    topk,
                    attn_scale,
                )?;
            }
            dispatch_linear_wm(
                stream,
                k,
                ptr_at(&self.scratch.mixer_tmp, stream, 0),
                &dsa_w.o_proj,
                ptr_at(&self.scratch.mixer_out, stream, 0),
                m,
                dim,
                q_size,
                q_size,
                dim,
                0,
                0,
            )?;
        }

        // 5. residual += attn_out; normed1 = RMSNorm(residual, ffn_norm_w)
        {
            let mut args = KernelArgs::default();
            args.u64(ptr_at(&mtp_st.residual_buf, stream, 0))
                .u64(ptr_at(&self.scratch.mixer_out, stream, 0))
                .u64(ptr_at(&self.scratch.ffn_out, stream, 0))
                .u64(ptr_at(&mtp_w.ffn_norm_w, stream, 0))
                .u64(ptr_at(&self.scratch.normed1, stream, 0))
                .u32(m)
                .u32(dim)
                .u32(0)
                .f32(eps);
            // SAFETY: arguments match `ml5_add_rmsnorm_bf16` ABI.
            unsafe {
                args.launch(stream, &k.add_rmsnorm_bf16, cfg((m, 1, 1), (256, 1, 1)))?;
            }
        }

        // 6. MoE or Dense FFN, then residual += ffn_out & final mtp_norm -> mtp_st.h_out_buf.
        if let Some(moe) = mtp_w.moe.as_ref() {
            let mc = self.config.moe.as_ref().expect("moe config");
            let num_experts = mc.num_experts as u32;
            let topk = mc.num_experts_per_tok as u32;
            let latent_dim = mc.expert_latent_dim as u32;
            let expert_hidden = mc.expert_hidden_dim as u32;
            let shared_hidden = (mc.expert_hidden_dim * mc.num_shared_experts) as u32;

            let routed_in = if mtp_w.has_shortcut {
                ptr_at(&self.scratch.normed2, stream, 0)
            } else {
                ptr_at(&self.scratch.normed1, stream, 0)
            };
            dispatch_linear_bf16_f32(
                stream,
                k,
                routed_in,
                ptr_at(&moe.gate, stream, 0),
                ptr_at(&self.scratch.router_logits, stream, 0),
                m,
                num_experts,
                dim,
                dim,
                num_experts,
                0,
                0,
            )?;
            {
                let mut args = KernelArgs::default();
                args.u64(ptr_at(&self.scratch.router_logits, stream, 0))
                    .u64(ptr_at(&moe.router_biases, stream, 0))
                    .u64(ptr_at(&self.scratch.moe_topk_ids, stream, 0))
                    .u64(ptr_at(&self.scratch.moe_topk_weights, stream, 0))
                    .u32(m)
                    .u32(num_experts)
                    .u32(topk)
                    .u32(u32::from(mc.router_bias_space == "logit"))
                    .f32(mc.routed_scale);
                // SAFETY: arguments match `ml5_moe_sigmoid_bias_topk` ABI.
                unsafe {
                    args.launch(
                        stream,
                        &k.moe_sigmoid_bias_topk,
                        cfg((m, 1, 1), (128, 1, 1)),
                    )?;
                }
            }
            dispatch_linear_wm(
                stream,
                k,
                routed_in,
                &moe.down_proj,
                ptr_at(&self.scratch.moe_latent_in, stream, 0),
                m,
                latent_dim,
                dim,
                dim,
                latent_dim,
                0,
                0,
            )?;
            launch_moe_experts(
                stream,
                k,
                &self.weights.absvq_cbs,
                moe,
                &self.scratch,
                m,
                topk,
                latent_dim,
                expert_hidden,
                clamp_scale,
                inv_clamp_scale,
                None,
            )?;
            {
                let mut args = KernelArgs::default();
                args.u64(ptr_at(&self.scratch.moe_latent_out, stream, 0))
                    .u64(ptr_at(&moe.latent_norm_w, stream, 0))
                    .u64(ptr_at(&self.scratch.moe_latent_in, stream, 0))
                    .u32(m)
                    .u32(latent_dim)
                    .f32(eps);
                // SAFETY: arguments match `ml5_rmsnorm_bf16` ABI.
                unsafe {
                    args.launch(stream, &k.rmsnorm_bf16, cfg((m, 1, 1), (256, 1, 1)))?;
                }
            }
            dispatch_linear_wm(
                stream,
                k,
                ptr_at(&self.scratch.moe_latent_in, stream, 0),
                &moe.up_proj,
                ptr_at(&self.scratch.moe_routed_out, stream, 0),
                m,
                dim,
                latent_dim,
                latent_dim,
                dim,
                0,
                0,
            )?;
            dispatch_linear_wm(
                stream,
                k,
                ptr_at(&self.scratch.normed1, stream, 0),
                &moe.shared_w1,
                ptr_at(&self.scratch.ffn_hidden, stream, 0),
                m,
                shared_hidden,
                dim,
                dim,
                shared_hidden,
                0,
                0,
            )?;
            {
                let n_el = m * shared_hidden;
                let mut args = KernelArgs::default();
                args.u64(ptr_at(&self.scratch.ffn_hidden, stream, 0))
                    .u32(n_el)
                    .f32(clamp_scale)
                    .f32(inv_clamp_scale);
                // SAFETY: arguments match `ml5_clamped_relu2_inplace` ABI.
                unsafe {
                    args.launch(
                        stream,
                        &k.clamped_relu2_inplace,
                        cfg((n_el.div_ceil(256), 1, 1), (256, 1, 1)),
                    )?;
                }
            }
            dispatch_linear_wm(
                stream,
                k,
                ptr_at(&self.scratch.ffn_hidden, stream, 0),
                &moe.shared_w2,
                ptr_at(&self.scratch.ffn_out, stream, 0),
                m,
                dim,
                shared_hidden,
                shared_hidden,
                dim,
                0,
                0,
            )?;
            {
                let mut args = KernelArgs::default();
                args.u64(ptr_at(&mtp_st.residual_buf, stream, 0))
                    .u64(ptr_at(&self.scratch.moe_routed_out, stream, 0))
                    .u64(ptr_at(&self.scratch.ffn_out, stream, 0))
                    .u64(ptr_at(&mtp_w.final_norm_w, stream, 0))
                    .u64(ptr_at(&mtp_st.h_out_buf, stream, 0))
                    .u32(m)
                    .u32(dim)
                    .u32(1)
                    .f32(eps);
                // SAFETY: arguments match `ml5_add_rmsnorm_bf16` ABI.
                unsafe {
                    args.launch(stream, &k.add_rmsnorm_bf16, cfg((m, 1, 1), (256, 1, 1)))?;
                }
            }
        } else if let Some(dense) = mtp_w.dense.as_ref() {
            let inter = self.config.hidden_dim as u32;
            dispatch_linear_wm(
                stream,
                k,
                ptr_at(&self.scratch.normed1, stream, 0),
                &dense.w1,
                ptr_at(&self.scratch.ffn_hidden, stream, 0),
                m,
                inter,
                dim,
                dim,
                inter,
                0,
                0,
            )?;
            {
                let n_el = m * inter;
                let mut args = KernelArgs::default();
                args.u64(ptr_at(&self.scratch.ffn_hidden, stream, 0))
                    .u32(n_el)
                    .f32(clamp_scale)
                    .f32(inv_clamp_scale);
                // SAFETY: arguments match `ml5_clamped_relu2_inplace` ABI.
                unsafe {
                    args.launch(
                        stream,
                        &k.clamped_relu2_inplace,
                        cfg((n_el.div_ceil(256), 1, 1), (256, 1, 1)),
                    )?;
                }
            }
            dispatch_linear_wm(
                stream,
                k,
                ptr_at(&self.scratch.ffn_hidden, stream, 0),
                &dense.w2,
                ptr_at(&self.scratch.ffn_out, stream, 0),
                m,
                dim,
                inter,
                inter,
                dim,
                0,
                0,
            )?;
            {
                let mut args = KernelArgs::default();
                args.u64(ptr_at(&mtp_st.residual_buf, stream, 0))
                    .u64(ptr_at(&self.scratch.ffn_out, stream, 0))
                    .u64(ptr_at(&self.scratch.ffn_out, stream, 0))
                    .u64(ptr_at(&mtp_w.final_norm_w, stream, 0))
                    .u64(ptr_at(&mtp_st.h_out_buf, stream, 0))
                    .u32(m)
                    .u32(dim)
                    .u32(0)
                    .f32(eps);
                // SAFETY: arguments match `ml5_add_rmsnorm_bf16` ABI.
                unsafe {
                    args.launch(stream, &k.add_rmsnorm_bf16, cfg((m, 1, 1), (256, 1, 1)))?;
                }
            }
        }

        // 7. Shared LM head on the last token of `mtp_st.h_out_buf` -> `logits_dst_ptr`.
        if compute_last_logits {
            let last_off = u64::from(m - 1) * u64::from(dim) * 2;
            let vocab_u32 = self.config.vocab_size as u32;
            dispatch_linear_wm_f32(
                stream,
                k,
                ptr_at(&mtp_st.h_out_buf, stream, last_off),
                &self.weights.lm_head,
                logits_dst_ptr,
                1,
                vocab_u32,
                dim,
                dim,
                vocab_u32,
                0,
                0,
            )?;
        }
        Ok(())
    }
}

fn argmax_f32(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    #[expect(clippy::cast_possible_truncation, reason = "vocab index fits in u32")]
    let idx = best_i as u32;
    idx
}

fn next_uniform_f64(rng: &mut u64) -> f64 {
    let mut x = *rng;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng = x;
    let u = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    #[expect(clippy::cast_precision_loss, reason = "standard 53-bit uniform float")]
    let f = ((u >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    f
}

fn filtered_probs(logits: &[f32], temp: f32, top_p: f32, min_p: f32) -> Vec<(u32, f32)> {
    let inv_t = 1.0f32 / temp.max(1e-6);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let min_l = if min_p > 0.0 && min_p < 1.0 {
        max_l + min_p.ln() / inv_t
    } else {
        f32::NEG_INFINITY
    };

    let mut cands: Vec<(u32, f32)> = Vec::with_capacity(256);
    let mut sum_w = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        if v >= min_l {
            let w = ((v - max_l) * inv_t).exp();
            if w > 0.0 {
                #[expect(clippy::cast_possible_truncation, reason = "vocab index fits in u32")]
                cands.push((i as u32, w));
                sum_w += f64::from(w);
            }
        }
    }
    if cands.is_empty() || sum_w <= 0.0 {
        return vec![(argmax_f32(logits), 1.0)];
    }

    if top_p > 0.0 && top_p < 1.0 && cands.len() > 1 {
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let target = f64::from(top_p) * sum_w;
        let mut acc = 0.0f64;
        let mut keep = 0usize;
        for &(_, w) in &cands {
            acc += f64::from(w);
            keep += 1;
            if acc >= target {
                break;
            }
        }
        cands.truncate(keep.max(1));
        sum_w = acc;
    }

    #[expect(clippy::cast_possible_truncation, reason = "normalized probability")]
    let inv_sum = (1.0 / sum_w) as f32;
    for (_, w) in &mut cands {
        *w *= inv_sum;
    }
    cands
}

fn verify_stochastic_draft(
    d_tok: u32,
    t_logits: &[f32],
    d_logits: &[f32],
    temp: f32,
    top_p: f32,
    min_p: f32,
    rng: &mut u64,
) -> Option<u32> {
    let p_vec = filtered_probs(t_logits, temp, top_p, min_p);
    let q_vec = filtered_probs(d_logits, temp, top_p, min_p);
    let p_d = p_vec
        .iter()
        .find(|&&(i, _)| i == d_tok)
        .map_or(0.0f32, |x| x.1);
    let q_d = q_vec
        .iter()
        .find(|&&(i, _)| i == d_tok)
        .map_or(0.0f32, |x| x.1);
    let accept_prob = if q_d <= 0.0 {
        0.0
    } else {
        f64::from((p_d / q_d).min(1.0))
    };
    if next_uniform_f64(rng) < accept_prob {
        return None;
    }

    let mut q_map = std::collections::HashMap::with_capacity(q_vec.len());
    for &(id, q) in &q_vec {
        q_map.insert(id, q);
    }
    let mut residual = Vec::with_capacity(p_vec.len());
    let mut r_sum = 0.0f64;
    for &(id, p) in &p_vec {
        let q = q_map.get(&id).copied().unwrap_or(0.0);
        let diff = (p - q).max(0.0);
        if diff > 0.0 {
            residual.push((id, diff));
            r_sum += f64::from(diff);
        }
    }
    if r_sum <= 0.0 {
        return Some(sample_logits(t_logits, temp, top_p, min_p, rng));
    }
    let u = next_uniform_f64(rng) * r_sum;
    let mut acc = 0.0f64;
    for &(id, w) in &residual {
        acc += f64::from(w);
        if acc >= u {
            return Some(id);
        }
    }
    Some(residual.last().map_or(0, |x| x.0))
}

/// Samples a token ID from F32 logits using greedy (`temp <= 0`) or temperature + `min_p` + `top_p`.
pub fn sample_logits(logits: &[f32], temp: f32, top_p: f32, min_p: f32, rng: &mut u64) -> u32 {
    if temp <= 0.0 {
        return argmax_f32(logits);
    }
    let cands = filtered_probs(logits, temp, top_p, min_p);
    let u = next_uniform_f64(rng);
    let mut acc = 0.0f64;
    for &(id, p) in &cands {
        acc += f64::from(p);
        if acc >= u {
            return id;
        }
    }
    cands.last().map_or(0, |x| x.0)
}

#[expect(
    clippy::too_many_arguments,
    reason = "explicit CUDA DSA indexer K LayerNorm + append across BF16 and FP8 caches"
)]
fn launch_dsa_indexer_append(
    stream: &CudaStream,
    k: &Mistral5Kernels,
    idx_kw: &CudaSlice<u8>,
    k_norm_w: &CudaSlice<u8>,
    k_norm_b: &CudaSlice<u8>,
    idx_k_cache: &IdxKCache,
    m: u32,
    start_pos: u32,
    idx_dim: u32,
    kw_stride: u32,
    norm_eps: f32,
) -> Result<()> {
    match idx_k_cache {
        IdxKCache::Bf16(cache) => {
            let mut args = KernelArgs::default();
            args.u64(ptr_at(idx_kw, stream, 0))
                .u64(ptr_at(k_norm_w, stream, 0))
                .u64(ptr_at(k_norm_b, stream, 0))
                .u64(ptr_at(cache, stream, 0))
                .u32(m)
                .u32(start_pos)
                .u32(idx_dim)
                .u32(kw_stride)
                .f32(norm_eps);
            // SAFETY: arguments match `ml5_dsa_idx_k_norm_append` ABI.
            unsafe {
                args.launch(
                    stream,
                    &k.dsa_idx_k_norm_append,
                    cfg((m, 1, 1), (128, 1, 1)),
                )
            }
        }
        IdxKCache::Fp8 { q, s } => {
            let mut args = KernelArgs::default();
            args.u64(ptr_at(idx_kw, stream, 0))
                .u64(ptr_at(k_norm_w, stream, 0))
                .u64(ptr_at(k_norm_b, stream, 0))
                .u64(ptr_at(q, stream, 0))
                .u64(ptr_at(s, stream, 0))
                .u32(m)
                .u32(start_pos)
                .u32(idx_dim)
                .u32(kw_stride)
                .f32(norm_eps);
            // SAFETY: arguments match `ml5_dsa_idx_k_norm_append_fp8` ABI.
            unsafe {
                args.launch(
                    stream,
                    &k.dsa_idx_k_norm_append_fp8,
                    cfg((m, 1, 1), (128, 1, 1)),
                )
            }
        }
        IdxKCache::Int4 { q, s } => {
            let mut args = KernelArgs::default();
            args.u64(ptr_at(idx_kw, stream, 0))
                .u64(ptr_at(k_norm_w, stream, 0))
                .u64(ptr_at(k_norm_b, stream, 0))
                .u64(ptr_at(q, stream, 0))
                .u64(ptr_at(s, stream, 0))
                .u32(m)
                .u32(start_pos)
                .u32(idx_dim)
                .u32(kw_stride)
                .f32(norm_eps);
            // SAFETY: arguments match `ml5_dsa_idx_k_norm_append_int4` ABI.
            unsafe {
                args.launch(
                    stream,
                    &k.dsa_idx_k_norm_append_int4,
                    cfg((m, 1, 1), (128, 1, 1)),
                )
            }
        }
        IdxKCache::Fp8Host { q, s } => {
            let mut args = KernelArgs::default();
            args.u64(ptr_at(idx_kw, stream, 0))
                .u64(ptr_at(k_norm_w, stream, 0))
                .u64(ptr_at(k_norm_b, stream, 0))
                .u64(ptr_at(q.slice(), stream, 0))
                .u64(ptr_at(s.slice(), stream, 0))
                .u32(m)
                .u32(start_pos)
                .u32(idx_dim)
                .u32(kw_stride)
                .f32(norm_eps);
            // SAFETY: arguments match `ml5_dsa_idx_k_norm_append_fp8` ABI over UVA host-mapped memory.
            unsafe {
                args.launch(
                    stream,
                    &k.dsa_idx_k_norm_append_fp8,
                    cfg((m, 1, 1), (128, 1, 1)),
                )
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "chunked CUDA DSA indexer score + top-k dispatch bounding score scratch to IDX_SCORE_CHUNK rows"
)]
fn launch_dsa_indexer_scores_and_topk(
    stream: &CudaStream,
    k: &Mistral5Kernels,
    idx_q: &CudaSlice<u8>,
    idx_kw: &CudaSlice<u8>,
    idx_k_cache: &IdxKCache,
    idx_scores: &CudaSlice<u8>,
    topk_indices: &CudaSlice<u8>,
    m: u32,
    start_pos: u32,
    idx_heads: u32,
    idx_dim: u32,
    kw_stride: u32,
    topk: u32,
    capacity: u32,
) -> Result<()> {
    #[expect(clippy::cast_precision_loss, reason = "small dims")]
    let weights_scale = ((idx_dim as f32) * (idx_heads as f32)).sqrt().recip();
    #[expect(clippy::cast_possible_truncation, reason = "chunk <= 8")]
    let chunk_rows = idx_score_chunk_for_capacity(capacity as usize) as u32;
    let q_row_bytes = u64::from(idx_heads * idx_dim) * 2;
    let kw_row_bytes = u64::from(kw_stride) * 2;
    let topk_row_bytes = u64::from(topk) * 4;

    let mut row0 = 0u32;
    while row0 < m {
        let cur_m = (m - row0).min(chunk_rows);
        let cur_start = start_pos + row0;
        let max_k_len = cur_start + cur_m;
        let q_ptr = ptr_at(idx_q, stream, u64::from(row0) * q_row_bytes);
        let kw_ptr = ptr_at(idx_kw, stream, u64::from(row0) * kw_row_bytes);
        let topk_ptr = ptr_at(topk_indices, stream, u64::from(row0) * topk_row_bytes);

        match idx_k_cache {
            IdxKCache::Bf16(cache) => {
                let mut args = KernelArgs::default();
                args.u64(q_ptr)
                    .u64(kw_ptr)
                    .u64(ptr_at(cache, stream, 0))
                    .u64(ptr_at(idx_scores, stream, 0))
                    .u32(cur_m)
                    .u32(cur_start)
                    .u32(idx_heads)
                    .u32(idx_dim)
                    .u32(kw_stride)
                    .u32(capacity)
                    .f32(weights_scale);
                // SAFETY: arguments match `ml5_dsa_indexer_scores` ABI.
                unsafe {
                    args.launch(
                        stream,
                        &k.dsa_indexer_scores,
                        cfg((max_k_len.div_ceil(4), cur_m, 1), (128, 1, 1)),
                    )?;
                }
            }
            IdxKCache::Fp8 { .. } | IdxKCache::Int4 { .. } | IdxKCache::Fp8Host { .. } => {
                let (q_dev, s_dev, func) = match idx_k_cache {
                    IdxKCache::Fp8 { q, s } => (
                        ptr_at(q, stream, 0),
                        ptr_at(s, stream, 0),
                        &k.dsa_indexer_scores_fp8,
                    ),
                    IdxKCache::Int4 { q, s } => (
                        ptr_at(q, stream, 0),
                        ptr_at(s, stream, 0),
                        &k.dsa_indexer_scores_int4,
                    ),
                    IdxKCache::Fp8Host { q, s } => (
                        ptr_at(q.slice(), stream, 0),
                        ptr_at(s.slice(), stream, 0),
                        &k.dsa_indexer_scores_fp8,
                    ),
                    IdxKCache::Bf16(_) => unreachable!(),
                };
                let mut args = KernelArgs::default();
                args.u64(q_ptr)
                    .u64(kw_ptr)
                    .u64(q_dev)
                    .u64(s_dev)
                    .u64(ptr_at(idx_scores, stream, 0))
                    .u32(cur_m)
                    .u32(cur_start)
                    .u32(idx_heads)
                    .u32(idx_dim)
                    .u32(kw_stride)
                    .u32(capacity)
                    .f32(weights_scale);
                // SAFETY: arguments match `ml5_dsa_indexer_scores_{fp8,int4}` ABI.
                unsafe {
                    args.launch(
                        stream,
                        func,
                        cfg((max_k_len.div_ceil(4), cur_m, 1), (128, 1, 1)),
                    )?;
                }
            }
        }
        {
            let mut args = KernelArgs::default();
            args.u64(ptr_at(idx_scores, stream, 0))
                .u64(topk_ptr)
                .u32(cur_m)
                .u32(cur_start)
                .u32(topk)
                .u32(capacity);
            // SAFETY: arguments match `ml5_dsa_indexer_topk` ABI.
            unsafe {
                args.launch(stream, &k.dsa_indexer_topk, cfg((cur_m, 1, 1), (256, 1, 1)))?;
            }
        }
        row0 += cur_m;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "explicit CUDA DSA KV cache append across BF16, NVFP4, and zero-copy host-mapped NVFP4 formats"
)]
fn launch_dsa_kv_append(
    stream: &CudaStream,
    k: &Mistral5Kernels,
    qkv_buf: &CudaSlice<u8>,
    kv: &DsaKvCache,
    m: u32,
    start_pos: u32,
    head_dim: u32,
    qkv_stride: u32,
    k_offset: u32,
    v_offset: u32,
) -> Result<()> {
    match kv {
        DsaKvCache::Bf16 { k_cache, v_cache } => {
            let mut args = KernelArgs::default();
            args.u64(ptr_at(qkv_buf, stream, 0))
                .u64(ptr_at(k_cache, stream, 0))
                .u64(ptr_at(v_cache, stream, 0))
                .u32(m)
                .u32(start_pos)
                .u32(head_dim)
                .u32(qkv_stride)
                .u32(k_offset)
                .u32(v_offset);
            // SAFETY: arguments match `ml5_dsa_kv_append` ABI.
            unsafe {
                args.launch(
                    stream,
                    &k.dsa_kv_append,
                    cfg((head_dim.div_ceil(256), m, 1), (256, 1, 1)),
                )
            }
        }
        DsaKvCache::Nvfp4 { k_q, k_s, v_q, v_s } => {
            let mut args = KernelArgs::default();
            args.u64(ptr_at(qkv_buf, stream, 0))
                .u64(ptr_at(k_q, stream, 0))
                .u64(ptr_at(k_s, stream, 0))
                .u64(ptr_at(v_q, stream, 0))
                .u64(ptr_at(v_s, stream, 0))
                .u32(m)
                .u32(start_pos)
                .u32(head_dim)
                .u32(qkv_stride)
                .u32(k_offset)
                .u32(v_offset);
            // SAFETY: arguments match `ml5_dsa_kv_append_nvfp4` ABI.
            unsafe { args.launch(stream, &k.dsa_kv_append_nvfp4, cfg((m, 2, 1), (32, 1, 1))) }
        }
        DsaKvCache::Nvfp4Host { k_q, k_s, v_q, v_s } => {
            let mut args = KernelArgs::default();
            args.u64(ptr_at(qkv_buf, stream, 0))
                .u64(ptr_at(k_q.slice(), stream, 0))
                .u64(ptr_at(k_s.slice(), stream, 0))
                .u64(ptr_at(v_q.slice(), stream, 0))
                .u64(ptr_at(v_s.slice(), stream, 0))
                .u32(m)
                .u32(start_pos)
                .u32(head_dim)
                .u32(qkv_stride)
                .u32(k_offset)
                .u32(v_offset);
            // SAFETY: arguments match `ml5_dsa_kv_append_nvfp4` ABI with zero-copy UVA pinned host KV.
            unsafe { args.launch(stream, &k.dsa_kv_append_nvfp4, cfg((m, 2, 1), (32, 1, 1))) }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "explicit CUDA DSA MQA attention across BF16, NVFP4, and VRAM-staged zero-copy host-mapped NVFP4 KV caches"
)]
fn launch_dsa_mqa_attention(
    stream: &CudaStream,
    k: &Mistral5Kernels,
    qkv_buf: &CudaSlice<u8>,
    kv: &DsaKvCache,
    kv_stage: Option<&KvStageScratch>,
    topk_indices: &CudaSlice<u8>,
    mixer_tmp: &CudaSlice<u8>,
    m: u32,
    start_pos: u32,
    n_heads: u32,
    head_dim: u32,
    qkv_stride: u32,
    topk: u32,
    attn_scale: f32,
) -> Result<()> {
    match kv {
        DsaKvCache::Bf16 { k_cache, v_cache } => {
            let mut args = KernelArgs::default();
            args.u64(ptr_at(qkv_buf, stream, 0))
                .u64(ptr_at(k_cache, stream, 0))
                .u64(ptr_at(v_cache, stream, 0))
                .u64(ptr_at(topk_indices, stream, 0))
                .u64(ptr_at(mixer_tmp, stream, 0))
                .u32(m)
                .u32(start_pos)
                .u32(n_heads)
                .u32(head_dim)
                .u32(qkv_stride)
                .u32(topk)
                .f32(attn_scale);
            // SAFETY: arguments match `ml5_dsa_mqa_attention` ABI.
            unsafe {
                args.launch(
                    stream,
                    &k.dsa_mqa_attention,
                    cfg((n_heads, m, 1), (128, 1, 1)),
                )
            }
        }
        DsaKvCache::Nvfp4 { k_q, k_s, v_q, v_s } => {
            let mut args = KernelArgs::default();
            args.u64(ptr_at(qkv_buf, stream, 0))
                .u64(ptr_at(k_q, stream, 0))
                .u64(ptr_at(k_s, stream, 0))
                .u64(ptr_at(v_q, stream, 0))
                .u64(ptr_at(v_s, stream, 0))
                .u64(ptr_at(topk_indices, stream, 0))
                .u64(ptr_at(mixer_tmp, stream, 0))
                .u32(m)
                .u32(start_pos)
                .u32(n_heads)
                .u32(head_dim)
                .u32(qkv_stride)
                .u32(topk)
                .f32(attn_scale);
            // SAFETY: arguments match `ml5_dsa_mqa_attention_nvfp4` ABI.
            unsafe {
                args.launch(
                    stream,
                    &k.dsa_mqa_attention_nvfp4,
                    cfg((n_heads, m, 1), (128, 1, 1)),
                )
            }
        }
        DsaKvCache::Nvfp4Host { k_q, k_s, v_q, v_s } => {
            // Coalesce the `<= topk` attended NVFP4 KV entries from pinned host RAM into a tiny
            // VRAM staging buffer (640 KiB @ topk=2048) with 1 warp/token across all SMs, then
            // run 16-head MQA attention purely in VRAM (eliminates 16x serialized PCIe RTTs).
            let Some(stage) = kv_stage else {
                anyhow::bail!("Nvfp4Host KV cache requires allocated VRAM staging scratch");
            };
            let dense_m = if start_pos < topk {
                (topk - start_pos).min(m)
            } else {
                0
            };
            if dense_m > 0 {
                let n_gather = start_pos + dense_m;
                let mut g_args = KernelArgs::default();
                g_args
                    .u64(ptr_at(k_q.slice(), stream, 0))
                    .u64(ptr_at(k_s.slice(), stream, 0))
                    .u64(ptr_at(v_q.slice(), stream, 0))
                    .u64(ptr_at(v_s.slice(), stream, 0))
                    .u64(ptr_at(topk_indices, stream, 0))
                    .u64(ptr_at(&stage.k_q, stream, 0))
                    .u64(ptr_at(&stage.k_s, stream, 0))
                    .u64(ptr_at(&stage.v_q, stream, 0))
                    .u64(ptr_at(&stage.v_s, stream, 0))
                    .u32(n_gather)
                    .u32(0);
                // SAFETY: arguments match `ml5_dsa_kv_gather_nvfp4` ABI.
                unsafe {
                    g_args.launch(
                        stream,
                        &k.dsa_kv_gather_nvfp4,
                        cfg((n_gather, 1, 1), (32, 1, 1)),
                    )?;
                }
                let mut a_args = KernelArgs::default();
                a_args
                    .u64(ptr_at(qkv_buf, stream, 0))
                    .u64(ptr_at(&stage.k_q, stream, 0))
                    .u64(ptr_at(&stage.k_s, stream, 0))
                    .u64(ptr_at(&stage.v_q, stream, 0))
                    .u64(ptr_at(&stage.v_s, stream, 0))
                    .u64(ptr_at(topk_indices, stream, 0))
                    .u64(ptr_at(mixer_tmp, stream, 0))
                    .u32(dense_m)
                    .u32(start_pos)
                    .u32(n_heads)
                    .u32(head_dim)
                    .u32(qkv_stride)
                    .u32(topk)
                    .f32(attn_scale);
                // SAFETY: arguments match `ml5_dsa_mqa_attention_nvfp4` ABI over VRAM staging.
                unsafe {
                    a_args.launch(
                        stream,
                        &k.dsa_mqa_attention_nvfp4,
                        cfg((n_heads, dense_m, 1), (128, 1, 1)),
                    )?;
                }
            }
            for r in dense_m..m {
                let topk_off = u64::from(r) * u64::from(topk) * 4;
                let mut g_args = KernelArgs::default();
                g_args
                    .u64(ptr_at(k_q.slice(), stream, 0))
                    .u64(ptr_at(k_s.slice(), stream, 0))
                    .u64(ptr_at(v_q.slice(), stream, 0))
                    .u64(ptr_at(v_s.slice(), stream, 0))
                    .u64(ptr_at(topk_indices, stream, topk_off))
                    .u64(ptr_at(&stage.k_q, stream, 0))
                    .u64(ptr_at(&stage.k_s, stream, 0))
                    .u64(ptr_at(&stage.v_q, stream, 0))
                    .u64(ptr_at(&stage.v_s, stream, 0))
                    .u32(topk)
                    .u32(1);
                // SAFETY: arguments match `ml5_dsa_kv_gather_nvfp4` ABI for sparse top-k gather.
                unsafe {
                    g_args.launch(
                        stream,
                        &k.dsa_kv_gather_nvfp4,
                        cfg((topk, 1, 1), (32, 1, 1)),
                    )?;
                }
                let qkv_off = u64::from(r) * u64::from(qkv_stride) * 2;
                let out_off = u64::from(r) * u64::from(n_heads) * u64::from(head_dim) * 2;
                let mut a_args = KernelArgs::default();
                a_args
                    .u64(ptr_at(qkv_buf, stream, qkv_off))
                    .u64(ptr_at(&stage.k_q, stream, 0))
                    .u64(ptr_at(&stage.k_s, stream, 0))
                    .u64(ptr_at(&stage.v_q, stream, 0))
                    .u64(ptr_at(&stage.v_s, stream, 0))
                    .u64(ptr_at(topk_indices, stream, topk_off))
                    .u64(ptr_at(mixer_tmp, stream, out_off))
                    .u32(1)
                    .u32(topk - 1)
                    .u32(n_heads)
                    .u32(head_dim)
                    .u32(qkv_stride)
                    .u32(topk)
                    .f32(attn_scale);
                // SAFETY: `start_pos = topk - 1` attends linearly to gathered `stage[0..topk]`.
                unsafe {
                    a_args.launch(
                        stream,
                        &k.dsa_mqa_attention_nvfp4,
                        cfg((n_heads, 1, 1), (128, 1, 1)),
                    )?;
                }
            }
            Ok(())
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "explicit per-matrix W1/W2 CUDA MoE expert dispatch across MXFP4, NVFP4, and AbsVQ formats"
)]
fn launch_moe_experts(
    stream: &CudaStream,
    k: &Mistral5Kernels,
    cbs: &AbsVqCodebooks,
    moe: &MoeFfnWeights,
    scratch: &ScratchBuffers,
    m: u32,
    topk: u32,
    latent_dim: u32,
    expert_hidden: u32,
    clamp_scale: f32,
    inv_clamp_scale: f32,
    w2_calib: Option<(&mut W2ActCollector, &std::sync::Arc<CudaStream>, usize)>,
) -> Result<()> {
    // 1. Dispatch W1 + clamped squared-ReLU according to `moe.w1_fmt`.
    match moe.w1_fmt {
        MoeMatrixFormat::Mxfp4 => {
            let mut args1 = KernelArgs::default();
            args1
                .u64(ptr_at(&scratch.moe_latent_in, stream, 0))
                .u64(ptr_at(&scratch.moe_topk_ids, stream, 0))
                .u64(ptr_at(&moe.w1_q, stream, 0))
                .u64(ptr_at(&moe.w1_s, stream, 0))
                .u64(ptr_at(&scratch.moe_expert_hidden, stream, 0))
                .u32(m)
                .u32(topk)
                .u32(latent_dim)
                .u32(expert_hidden)
                .f32(clamp_scale)
                .f32(inv_clamp_scale);
            // SAFETY: arguments match `ml5_moe_mxfp4_w1_act` ABI.
            unsafe {
                args1.launch(
                    stream,
                    &k.moe_mxfp4_w1_act,
                    cfg((expert_hidden.div_ceil(4), topk, m), (128, 1, 1)),
                )?;
            }
        }
        MoeMatrixFormat::Nvfp4 => {
            let mut args1 = KernelArgs::default();
            args1
                .u64(ptr_at(&scratch.moe_latent_in, stream, 0))
                .u64(ptr_at(&scratch.moe_topk_ids, stream, 0))
                .u64(ptr_at(&moe.w1_q, stream, 0))
                .u64(ptr_at(&moe.w1_s, stream, 0))
                .u64(ptr_at(&scratch.moe_expert_hidden, stream, 0))
                .u32(m)
                .u32(topk)
                .u32(latent_dim)
                .u32(expert_hidden)
                .f32(moe.w1_global_scale)
                .f32(clamp_scale)
                .f32(inv_clamp_scale);
            // SAFETY: arguments match `ml5_moe_nvfp4_w1_act` ABI.
            unsafe {
                args1.launch(
                    stream,
                    &k.moe_nvfp4_w1_act,
                    cfg((expert_hidden.div_ceil(4), topk, m), (128, 1, 1)),
                )?;
            }
        }
        MoeMatrixFormat::AbsVq4d256 | MoeMatrixFormat::AbsVq8d256 => {
            // Hoist FWHT-256 once per token (BF16 -> F32), then run declarative SMEM-LUT W1.
            {
                let mut f_args = KernelArgs::default();
                f_args
                    .u64(ptr_at(&scratch.moe_latent_in, stream, 0))
                    .u64(ptr_at(&scratch.moe_rot_buf, stream, 0))
                    .u32(m)
                    .u32(latent_dim);
                // SAFETY: arguments match `ml5_fwht256_bf16_to_f32` ABI.
                unsafe {
                    f_args.launch(
                        stream,
                        &k.fwht256_bf16_to_f32,
                        cfg((latent_dim / 256, m, 1), (32, 1, 1)),
                    )?;
                }
            }
            let (f_w1, cb) = match moe.w1_fmt {
                MoeMatrixFormat::AbsVq4d256 => (&k.moe_absvq4d256_w1_act_rot, &cbs.k4d_256),
                MoeMatrixFormat::AbsVq8d256 => (&k.moe_absvq256_w1_act_rot, &cbs.k8d_256),
                _ => unreachable!(),
            };
            let mut args1 = KernelArgs::default();
            args1
                .u64(ptr_at(&scratch.moe_rot_buf, stream, 0))
                .u64(ptr_at(&scratch.moe_topk_ids, stream, 0))
                .u64(ptr_at(&moe.w1_q, stream, 0))
                .u64(ptr_at(&moe.w1_s, stream, 0))
                .u64(ptr_at(cb, stream, 0))
                .u64(ptr_at(&scratch.moe_expert_hidden, stream, 0))
                .u32(m)
                .u32(topk)
                .u32(latent_dim)
                .u32(expert_hidden)
                .u32(moe.group_shift)
                .f32(clamp_scale)
                .f32(inv_clamp_scale);
            // SAFETY: arguments match declarative `ml5_moe_absvq*_w1_act_rot` ABI.
            unsafe {
                args1.launch(
                    stream,
                    f_w1,
                    cfg((expert_hidden.div_ceil(4), topk, m), (128, 1, 1)),
                )?;
            }
        }
        MoeMatrixFormat::AbsVq8d16 | MoeMatrixFormat::AbsVq4096 => {
            let (f_w1, cb) = match moe.w1_fmt {
                MoeMatrixFormat::AbsVq8d16 => (&k.moe_absvq8d16_w1_act, &cbs.k8d_16),
                MoeMatrixFormat::AbsVq4096 => (&k.moe_absvq4096_w1_act, &cbs.k8d_4096),
                _ => unreachable!(),
            };
            let mut args1 = KernelArgs::default();
            args1
                .u64(ptr_at(&scratch.moe_latent_in, stream, 0))
                .u64(ptr_at(&scratch.moe_topk_ids, stream, 0))
                .u64(ptr_at(&moe.w1_q, stream, 0))
                .u64(ptr_at(&moe.w1_s, stream, 0))
                .u64(ptr_at(cb, stream, 0))
                .u64(ptr_at(&scratch.moe_expert_hidden, stream, 0))
                .u32(m)
                .u32(topk)
                .u32(latent_dim)
                .u32(expert_hidden)
                .u32(moe.group_shift)
                .f32(clamp_scale)
                .f32(inv_clamp_scale);
            // SAFETY: arguments match `ml5_moe_absvq*_w1_act` ABI.
            unsafe {
                args1.launch(
                    stream,
                    f_w1,
                    cfg((expert_hidden.div_ceil(4), topk, m), (128, 1, 1)),
                )?;
            }
        }
    }

    if let Some((col, arc_stream, b_idx)) = w2_calib {
        col.record(arc_stream, scratch, b_idx, m as usize, topk as usize)?;
    }

    // 2. Dispatch W2 + weighted combine independently according to `moe.w2_fmt`.
    match moe.w2_fmt {
        MoeMatrixFormat::Mxfp4 => {
            let mut args2 = KernelArgs::default();
            args2
                .u64(ptr_at(&scratch.moe_expert_hidden, stream, 0))
                .u64(ptr_at(&scratch.moe_topk_ids, stream, 0))
                .u64(ptr_at(&scratch.moe_topk_weights, stream, 0))
                .u64(ptr_at(&moe.w2_q, stream, 0))
                .u64(ptr_at(&moe.w2_s, stream, 0))
                .u64(ptr_at(&scratch.moe_latent_out, stream, 0))
                .u32(m)
                .u32(topk)
                .u32(latent_dim)
                .u32(expert_hidden);
            // SAFETY: arguments match `ml5_moe_mxfp4_w2_combine` ABI.
            unsafe {
                args2.launch(
                    stream,
                    &k.moe_mxfp4_w2_combine,
                    cfg((latent_dim.div_ceil(4), m, 1), (128, 1, 1)),
                )
            }
        }
        MoeMatrixFormat::Nvfp4 => {
            let mut args2 = KernelArgs::default();
            args2
                .u64(ptr_at(&scratch.moe_expert_hidden, stream, 0))
                .u64(ptr_at(&scratch.moe_topk_ids, stream, 0))
                .u64(ptr_at(&scratch.moe_topk_weights, stream, 0))
                .u64(ptr_at(&moe.w2_q, stream, 0))
                .u64(ptr_at(&moe.w2_s, stream, 0))
                .u64(ptr_at(&scratch.moe_latent_out, stream, 0))
                .u32(m)
                .u32(topk)
                .u32(latent_dim)
                .u32(expert_hidden)
                .f32(moe.w2_global_scale);
            // SAFETY: arguments match `ml5_moe_nvfp4_w2_combine` ABI.
            unsafe {
                args2.launch(
                    stream,
                    &k.moe_nvfp4_w2_combine,
                    cfg((latent_dim.div_ceil(4), m, 1), (128, 1, 1)),
                )
            }
        }
        MoeMatrixFormat::AbsVq8d16 | MoeMatrixFormat::AbsVq8d256 => {
            // Hoist FWHT-256 once per (token, slot), then run autotuned split-5 SMEM-LUT W2 combine.
            {
                let mut f_args = KernelArgs::default();
                f_args
                    .u64(ptr_at(&scratch.moe_expert_hidden, stream, 0))
                    .u64(ptr_at(&scratch.moe_rot_buf, stream, 0))
                    .u32(m * topk)
                    .u32(expert_hidden);
                // SAFETY: arguments match `ml5_fwht256_bf16_to_f32` ABI.
                unsafe {
                    f_args.launch(
                        stream,
                        &k.fwht256_bf16_to_f32,
                        cfg((expert_hidden / 256, m * topk, 1), (32, 1, 1)),
                    )?;
                }
            }
            let (f_w2, cb) = match moe.w2_fmt {
                MoeMatrixFormat::AbsVq8d16 => (&k.moe_absvq8d16_w2_combine_rot, &cbs.k8d_16),
                MoeMatrixFormat::AbsVq8d256 => (&k.moe_absvq256_w2_combine_rot, &cbs.k8d_256),
                _ => unreachable!(),
            };
            let mut args2 = KernelArgs::default();
            args2
                .u64(ptr_at(&scratch.moe_rot_buf, stream, 0))
                .u64(ptr_at(&scratch.moe_topk_ids, stream, 0))
                .u64(ptr_at(&scratch.moe_topk_weights, stream, 0))
                .u64(ptr_at(&moe.w2_q, stream, 0))
                .u64(ptr_at(&moe.w2_s, stream, 0))
                .u64(ptr_at(cb, stream, 0))
                .u64(ptr_at(&scratch.moe_latent_out, stream, 0))
                .u32(m)
                .u32(topk)
                .u32(latent_dim)
                .u32(expert_hidden)
                .u32(moe.group_shift);
            // SAFETY: arguments match declarative `ml5_moe_absvq*_w2_combine_rot` ABI
            // (autotuned split_k=5, threads=160 -> 1 out_d/CTA).
            unsafe { args2.launch(stream, f_w2, cfg((latent_dim, m, 1), (160, 1, 1))) }
        }
        MoeMatrixFormat::AbsVq4d256 | MoeMatrixFormat::AbsVq4096 => {
            let (f_w2, cb) = match moe.w2_fmt {
                MoeMatrixFormat::AbsVq4d256 => (&k.moe_absvq4d256_w2_combine, &cbs.k4d_256),
                MoeMatrixFormat::AbsVq4096 => (&k.moe_absvq4096_w2_combine, &cbs.k8d_4096),
                _ => unreachable!(),
            };
            let mut args2 = KernelArgs::default();
            args2
                .u64(ptr_at(&scratch.moe_expert_hidden, stream, 0))
                .u64(ptr_at(&scratch.moe_topk_ids, stream, 0))
                .u64(ptr_at(&scratch.moe_topk_weights, stream, 0))
                .u64(ptr_at(&moe.w2_q, stream, 0))
                .u64(ptr_at(&moe.w2_s, stream, 0))
                .u64(ptr_at(cb, stream, 0))
                .u64(ptr_at(&scratch.moe_latent_out, stream, 0))
                .u32(m)
                .u32(topk)
                .u32(latent_dim)
                .u32(expert_hidden)
                .u32(moe.group_shift);
            // SAFETY: arguments match `ml5_moe_absvq*_w2_combine` ABI.
            unsafe {
                args2.launch(
                    stream,
                    f_w2,
                    cfg((latent_dim.div_ceil(4), m, 1), (128, 1, 1)),
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        kernels::Mistral5Kernels,
        weights::{
            BlockWeights, DenseFfnWeights, DsaIndexerWeights, DsaWeights, FfnWeights, GdpWeights,
            Mistral5CudaWeights, Mistral5DensePrecision, Mistral5MtpWeights, MixerWeights,
            MoeFfnWeights, WeightMatrix, WideConnLogits, quantize_bf16_slices_to_mxfp8,
            upload_bytes,
        },
        *,
    };
    use std::sync::Arc;

    use crate::absvq::{quantize_bf16_slices_to_int8_host, quantize_mxfp4_slab};
    use half::bf16;

    fn det_bf16_bytes(len: usize, seed: u64, scale: f32) -> Vec<u8> {
        let mut s = seed.wrapping_add(1);
        let mut out = Vec::with_capacity(len * 2);
        for _ in 0..len {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            #[expect(
                clippy::cast_precision_loss,
                reason = "synthetic deterministic test weights"
            )]
            let v = (((s >> 33) as i32 as f32) / (i32::MAX as f32)) * scale;
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn det_f32_bytes(len: usize, seed: u64, scale: f32) -> Vec<u8> {
        let mut s = seed.wrapping_add(1);
        let mut out = Vec::with_capacity(len * 4);
        for _ in 0..len {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            #[expect(
                clippy::cast_precision_loss,
                reason = "synthetic deterministic test weights"
            )]
            let v = (((s >> 33) as i32 as f32) / (i32::MAX as f32)) * scale;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn det_wm(
        stream: &Arc<CudaStream>,
        rows: usize,
        cols: usize,
        seed: u64,
        scale: f32,
        precision: Mistral5DensePrecision,
    ) -> Result<WeightMatrix> {
        let raw = det_bf16_bytes(rows * cols, seed, scale);
        match precision {
            Mistral5DensePrecision::Bf16 => Ok(WeightMatrix::Bf16(upload_bytes(stream, &raw)?)),
            Mistral5DensePrecision::Mxfp8 => quantize_bf16_slices_to_mxfp8(stream, &[(&raw, cols)]),
            Mistral5DensePrecision::Int8 => {
                let (q_bytes, s_vec) = quantize_bf16_slices_to_int8_host(&[(&raw, rows)], cols);
                let s_bytes: Vec<u8> = s_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
                Ok(WeightMatrix::Int8 {
                    q: upload_bytes(stream, &q_bytes)?,
                    s: upload_bytes(stream, &s_bytes)?,
                })
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "constructs synthetic 2-block hybrid GDP/DSA/MoE/MTP Mistral 5 model for CUDA parity tests"
    )]
    fn build_synthetic_model(
        precision: Mistral5DensePrecision,
        kv_precision: Mistral5KvPrecision,
        moe_precision: Mistral5MoePrecision,
        host_embed: bool,
    ) -> Result<Mistral5CudaModel> {
        let gpu = Gpu::new(0)?;
        let stream = gpu.stream();
        // Tiny 2-block hybrid Mistral 5 (Block 0: GDP + MoE, Block 1: DSA + Dense) + MTP MoE layer.
        // Fits in <25 MB VRAM while exercising ALL 34 `ml5_*` CUDA kernels!
        let dim = 256usize;
        let hidden_dim = 512usize;
        let vocab_size = 512usize;
        let n_heads = 4usize;
        let head_dim = 256usize;
        let idx_heads = 4usize;
        let idx_dim = 128usize;
        let n_gdp_heads = 4usize;
        let qk_hd = 128usize;
        let v_hd = 64usize;
        let n_hh = 3usize;
        let num_experts = 16usize;
        let topk = 4usize;
        let latent_dim = 256usize;
        let expert_hidden = 256usize;

        let config: Mistral5Config = serde_json::from_str(&format!(
            r#"{{
                "dim": {dim},
                "n_layers": 4,
                "head_dim": {head_dim},
                "hidden_dim": {hidden_dim},
                "n_heads": {n_heads},
                "n_kv_heads": 1,
                "norm_eps": 1e-5,
                "vocab_size": {vocab_size},
                "hybrid_layer_pattern": "ME*D",
                "squared_relu_tanh_clamp_scale": 16.0,
                "gdp": {{
                    "n_qk_heads": {n_gdp_heads},
                    "n_v_heads": {n_gdp_heads},
                    "qk_head_dim": {qk_hd},
                    "v_head_dim": {v_hd},
                    "conv_kernel_size": 4,
                    "num_householder": {n_hh}
                }},
                "dsa": {{
                    "topk": 8,
                    "n_heads": {idx_heads},
                    "head_dim": {idx_dim},
                    "norm_eps": 1e-6
                }},
                "moe": {{
                    "num_experts": {num_experts},
                    "num_experts_per_tok": {topk},
                    "routed_scale": 1.5,
                    "expert_hidden_dim": {expert_hidden},
                    "num_shared_experts": 1,
                    "expert_latent_dim": {latent_dim},
                    "router_bias_space": "score"
                }},
                "mtp": {{
                    "n_layers": 1,
                    "depth": 3,
                    "norm_strategy": "megatron",
                    "is_moe": true,
                    "shortcut_moe": true
                }},
                "residual": {{
                    "wide_residual": {{
                        "num_residuals": 3
                    }}
                }}
            }}"#
        ))?;

        let conv_dim = n_gdp_heads * qk_hd + n_gdp_heads * n_hh * qk_hd + n_gdp_heads * n_hh * v_hd;
        let out_dim = n_gdp_heads * v_hd;
        let qkv_gate_rows = conv_dim + out_dim;
        let db_rows = n_gdp_heads * (1 + n_hh);

        let make_mxfp4_moe = |seed: u64, block_idx: Option<usize>| -> Result<MoeFfnWeights> {
            let m1_q = vec![0x21u8; num_experts * expert_hidden * (latent_dim / 2)];
            let m1_s = vec![125u8; num_experts * expert_hidden * (latent_dim / 32)];
            let m2_q = vec![0x34u8; num_experts * latent_dim * (expert_hidden / 2)];
            let m2_s = vec![125u8; num_experts * latent_dim * (expert_hidden / 32)];
            let (w1_fmt, w2_fmt, gshift) = moe_precision.block_formats(block_idx);
            let (w1_q, w1_s, w1_global_scale) = quantize_mxfp4_slab(
                &m1_q,
                &m1_s,
                num_experts * expert_hidden,
                latent_dim,
                w1_fmt,
                gshift,
            );
            let (w2_q, w2_s, w2_global_scale) = quantize_mxfp4_slab(
                &m2_q,
                &m2_s,
                num_experts * latent_dim,
                expert_hidden,
                w2_fmt,
                gshift,
            );
            Ok(MoeFfnWeights {
                shortcut_read: [0.1, -0.2, 0.3, 0.0],
                shortcut_norm_w: upload_bytes(stream, &det_bf16_bytes(dim, seed + 1, 1.0))?,
                gate: upload_bytes(stream, &det_bf16_bytes(num_experts * dim, seed + 2, 0.2))?,
                router_biases: upload_bytes(stream, &det_f32_bytes(num_experts, seed + 3, 0.05))?,
                down_proj: det_wm(stream, latent_dim, dim, seed + 4, 0.1, precision)?,
                latent_norm_w: upload_bytes(stream, &det_bf16_bytes(latent_dim, seed + 5, 1.0))?,
                up_proj: det_wm(stream, dim, latent_dim, seed + 6, 0.1, precision)?,
                shared_w1: det_wm(stream, expert_hidden, dim, seed + 7, 0.1, precision)?,
                shared_w2: det_wm(stream, dim, expert_hidden, seed + 8, 0.1, precision)?,
                w1_fmt,
                w2_fmt,
                group_shift: gshift,
                w1_global_scale,
                w2_global_scale,
                w1_q: upload_bytes(stream, &w1_q)?,
                w1_s: upload_bytes(stream, &w1_s)?,
                w2_q: upload_bytes(stream, &w2_q)?,
                w2_s: upload_bytes(stream, &w2_s)?,
            })
        };

        let make_dsa = |seed: u64| -> Result<DsaWeights> {
            let qkv_rows = (n_heads + 2) * head_dim;
            Ok(DsaWeights {
                wqkv: det_wm(stream, qkv_rows, dim, seed + 1, 0.1, precision)?,
                o_proj: det_wm(stream, dim, n_heads * head_dim, seed + 2, 0.1, precision)?,
                indexer: Some(DsaIndexerWeights {
                    q_input_norm_w: upload_bytes(stream, &det_bf16_bytes(dim, seed + 3, 1.0))?,
                    q_input_norm_b: upload_bytes(stream, &det_bf16_bytes(dim, seed + 4, 0.05))?,
                    wq_b: det_wm(stream, idx_heads * idx_dim, dim, seed + 5, 0.1, precision)?,
                    wk_weights_proj: upload_bytes(
                        stream,
                        &det_bf16_bytes((idx_dim + idx_heads) * dim, seed + 6, 0.1),
                    )?,
                    k_norm_w: upload_bytes(stream, &det_bf16_bytes(idx_dim, seed + 7, 1.0))?,
                    k_norm_b: upload_bytes(stream, &det_bf16_bytes(idx_dim, seed + 8, 0.05))?,
                }),
            })
        };

        let blk0 = BlockWeights {
            attn_conn: WideConnLogits {
                read: [0.2, 0.1, -0.1, 0.0],
                write: [0.05, 0.05, 0.05, 0.0],
                retention: [2.0, 2.0, 2.0, 0.0],
            },
            attn_norm_w: upload_bytes(stream, &det_bf16_bytes(dim, 10, 1.0))?,
            mixer: MixerWeights::Gdp(GdpWeights {
                wqkv_gate: det_wm(stream, qkv_gate_rows, dim, 11, 0.1, precision)?,
                w_decay_beta: upload_bytes(stream, &det_bf16_bytes(db_rows * dim, 12, 0.1))?,
                conv_w: upload_bytes(stream, &det_bf16_bytes(conv_dim * 4, 13, 0.2))?,
                a_log: upload_bytes(stream, &det_f32_bytes(n_gdp_heads, 14, 0.5))?,
                dt_bias: upload_bytes(stream, &det_f32_bytes(n_gdp_heads, 15, 0.1))?,
                o_norm_w: upload_bytes(stream, &det_bf16_bytes(v_hd, 16, 1.0))?,
                o_proj: det_wm(stream, dim, out_dim, 17, 0.1, precision)?,
            }),
            ffn: FfnWeights::Moe {
                conn: WideConnLogits {
                    read: [0.1, 0.2, 0.1, 0.0],
                    write: [0.05, 0.05, 0.05, 0.0],
                    retention: [2.0, 2.0, 2.0, 0.0],
                },
                norm_w: upload_bytes(stream, &det_bf16_bytes(dim, 20, 1.0))?,
                moe: Box::new(make_mxfp4_moe(30, Some(3))?),
            },
        };

        let blk1 = BlockWeights {
            attn_conn: WideConnLogits {
                read: [0.3, -0.1, 0.2, 0.0],
                write: [0.05, 0.05, 0.05, 0.0],
                retention: [2.0, 2.0, 2.0, 0.0],
            },
            attn_norm_w: upload_bytes(stream, &det_bf16_bytes(dim, 50, 1.0))?,
            mixer: MixerWeights::Dsa(make_dsa(60)?),
            ffn: FfnWeights::Dense {
                conn: WideConnLogits {
                    read: [0.1, 0.1, 0.2, 0.0],
                    write: [0.05, 0.05, 0.05, 0.0],
                    retention: [2.0, 2.0, 2.0, 0.0],
                },
                norm_w: upload_bytes(stream, &det_bf16_bytes(dim, 70, 1.0))?,
                dense: Box::new(DenseFfnWeights {
                    w1: det_wm(stream, hidden_dim, dim, 71, 0.1, precision)?,
                    w2: det_wm(stream, dim, hidden_dim, 72, 0.1, precision)?,
                }),
            },
        };

        let mtp = Mistral5MtpWeights {
            depth: 3,
            apply_norms: true,
            has_shortcut: true,
            dsa_cfg: config.dsa.clone().unwrap(),
            norm_e_w: Some(upload_bytes(stream, &det_bf16_bytes(dim, 80, 1.0))?),
            norm_h_w: Some(upload_bytes(stream, &det_bf16_bytes(dim, 81, 1.0))?),
            linear: det_wm(stream, dim, 2 * dim, 82, 0.1, precision)?,
            final_norm_w: upload_bytes(stream, &det_bf16_bytes(dim, 83, 1.0))?,
            attn_norm_w: upload_bytes(stream, &det_bf16_bytes(dim, 84, 1.0))?,
            ffn_norm_w: upload_bytes(stream, &det_bf16_bytes(dim, 85, 1.0))?,
            dsa: make_dsa(90)?,
            moe: Some(Box::new(make_mxfp4_moe(100, None)?)),
            dense: None,
        };

        let absvq_cbs = AbsVqCodebooks::upload(stream)?;
        let embed_raw = det_bf16_bytes(vocab_size * dim, 1, 0.2);
        let embed_tokens = if host_embed {
            EmbedStorage::Host(embed_raw)
        } else {
            EmbedStorage::Gpu(upload_bytes(stream, &embed_raw)?)
        };
        let weights = Mistral5CudaWeights {
            embed_tokens,
            final_read_logit: [0.2, 0.3, 0.5, 0.0],
            final_norm_w: upload_bytes(stream, &det_bf16_bytes(dim, 2, 1.0))?,
            lm_head: det_wm(stream, vocab_size, dim, 3, 0.2, precision)?,
            blocks: vec![blk0, blk1],
            mtp: Some(Box::new(mtp)),
            absvq_cbs,
            moe_precision,
            total_bytes: 0,
            precision,
        };

        let profile = ModelKernelProfile::Mistral5(Mistral5Profile::default());
        let modules = Cubins::for_profile(&profile)?;
        let kernels = Mistral5Kernels::load(gpu.context(), &modules)?;
        Mistral5CudaModel::from_parts(gpu, kernels, config, weights, 64, 32, kv_precision)
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies plain, 3-token MTP, and prefix-cache bit-exactness across all 7 precision tuples + host embed"
    )]
    fn synthetic_cuda_plain_mtp_and_prefix_cache_are_bit_exact() -> Result<()> {
        for (precision, kv_prec, moe_prec, host_embed) in [
            (
                Mistral5DensePrecision::Mxfp8,
                Mistral5KvPrecision::Bf16,
                Mistral5MoePrecision::Mxfp4,
                false,
            ),
            (
                Mistral5DensePrecision::Bf16,
                Mistral5KvPrecision::Bf16,
                Mistral5MoePrecision::Mxfp4,
                false,
            ),
            (
                Mistral5DensePrecision::Int8,
                Mistral5KvPrecision::Nvfp4,
                Mistral5MoePrecision::Mxfp4,
                false,
            ),
            (
                Mistral5DensePrecision::Int8,
                Mistral5KvPrecision::Nvfp4,
                Mistral5MoePrecision::Nvfp4,
                false,
            ),
            (
                Mistral5DensePrecision::Int8,
                Mistral5KvPrecision::Nvfp4,
                Mistral5MoePrecision::Asym5090MaxQ,
                true,
            ),
            (
                Mistral5DensePrecision::Int8,
                Mistral5KvPrecision::Nvfp4,
                Mistral5MoePrecision::AbsVq256,
                false,
            ),
            (
                Mistral5DensePrecision::Int8,
                Mistral5KvPrecision::Nvfp4,
                Mistral5MoePrecision::AbsVq4096,
                false,
            ),
            (
                Mistral5DensePrecision::Int8,
                Mistral5KvPrecision::Nvfp4Host,
                Mistral5MoePrecision::Asym5090MaxQ,
                true,
            ),
        ] {
            let mut model = build_synthetic_model(precision, kv_prec, moe_prec, host_embed)?;
            // Prompt length 12 > dsa topk (8) so both dense and sparse indexer paths execute!
            let prompt = [1u32, 7, 42, 19, 100, 3, 88, 255, 12, 9, 64, 17];
            let steps = 16usize;

            // 1. Plain greedy reference decode.
            model.reset()?;
            let mut rng = 42u64;
            let logits = model.prefill(&prompt)?;
            assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits");
            let mut plain_toks = vec![sample_logits(logits, 0.0, 1.0, 0.0, &mut rng)];
            while plain_toks.len() < steps {
                let last = *plain_toks.last().unwrap();
                let l = model.step(last)?;
                plain_toks.push(sample_logits(l, 0.0, 1.0, 0.0, &mut rng));
            }

            // 2. Lossless 3-token MTP greedy decode MUST be 100% bit-identical to plain decode.
            model.reset()?;
            let mut rng2 = 42u64;
            let first = model.prefill_mtp(&prompt, 0.0, 1.0, 0.0, &mut rng2)?;
            let mut mtp_toks = vec![first];
            while mtp_toks.len() < steps {
                let last = *mtp_toks.last().unwrap();
                let res = model.step_mtp(last, 3, 0.0, 1.0, 0.0, &mut rng2)?;
                for t in res.tokens {
                    mtp_toks.push(t);
                    if mtp_toks.len() >= steps {
                        break;
                    }
                }
            }
            assert_eq!(
                mtp_toks, plain_toks,
                "CUDA MTP greedy tokens must match plain decode bit-for-bit ({precision:?})"
            );

            // 3. Bit-exact multi-turn KV+GDP prefix cache:
            //    Prefill prefix[0..10], capture snapshot, generate a few tokens (polluting pos>=10),
            //    then restore snapshot and prefill suffix [10..16] -> must match full prefill of [0..16]!
            let full_prompt = [
                1u32, 7, 42, 19, 100, 3, 88, 255, 12, 9, 64, 17, 5, 11, 29, 44,
            ];
            model.reset()?;
            let mut rng_full = 7u64;
            let full_first = model.prefill_mtp(&full_prompt, 0.0, 1.0, 0.0, &mut rng_full)?;
            let mut full_seq = vec![full_first];
            while full_seq.len() < 8 {
                let last = *full_seq.last().unwrap();
                let res = model.step_mtp(last, 3, 0.0, 1.0, 0.0, &mut rng_full)?;
                for t in res.tokens {
                    full_seq.push(t);
                    if full_seq.len() >= 8 {
                        break;
                    }
                }
            }

            model.reset()?;
            let mut rng_cached = 7u64;
            let _ = model.prefill_mtp(&full_prompt[..10], 0.0, 1.0, 0.0, &mut rng_cached)?;
            let snap = model
                .capture_prefix_snapshot(full_prompt[..10].to_vec())?
                .expect("prefix snapshot captured");
            // Pollute positions >= 10 with unrelated decode steps!
            let _ = model.step_mtp(99, 3, 0.0, 1.0, 0.0, &mut rng_cached)?;
            // Restore prefix snapshot and prefill suffix [10..16].
            let cached_first = model
                .restore_prefix_and_prefill_mtp(
                    &snap,
                    &full_prompt[10..],
                    0.0,
                    1.0,
                    0.0,
                    &mut rng_cached,
                )?
                .expect("mtp snapshot valid");
            let mut cached_seq = vec![cached_first];
            while cached_seq.len() < 8 {
                let last = *cached_seq.last().unwrap();
                let res = model.step_mtp(last, 3, 0.0, 1.0, 0.0, &mut rng_cached)?;
                for t in res.tokens {
                    cached_seq.push(t);
                    if cached_seq.len() >= 8 {
                        break;
                    }
                }
            }
            assert_eq!(
                cached_seq, full_seq,
                "CUDA MTP prefix-cache restore must be bit-identical to fresh prefill ({precision:?})"
            );
        }
        Ok(())
    }
}
