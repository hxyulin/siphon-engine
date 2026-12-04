//! Single-stream prefill, CUDA-graph decode, and bundled MTP speculative decoding runner
//! for Qwen 4 MoE (`qwen4_moe`).

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{CudaSlice, CudaStream};
use half::bf16;
use siphon::Qwen4Config;

use crate::{
    DeviceIn, DeviceOut, Gpu,
    gpu::{Cubins, GraphCache, capture_graph},
    ops::{
        linear::{Gemm, Linear},
        qwen4::Qwen4Ops,
        sample::{Sample, SampleBuffers, Sampling},
    },
    qwen4::weights::{
        HyperConnectionWeights, Qwen4AttnWeights, Qwen4Fp8Matrix, Qwen4MtpWeights, Qwen4Weights,
    },
};

/// Default chunk size for Qwen 4 prompt prefill.
pub const DEFAULT_QWEN4_CHUNK: usize = 256;

/// Maximum speculative MTP draft tokens per round.
pub const MAX_QWEN4_DRAFT: usize = 4;

/// Maximum target tokens verified in one speculative round (`MAX_QWEN4_DRAFT + 1`).
pub const MAX_QWEN4_VERIFY: usize = MAX_QWEN4_DRAFT + 1;

/// Default speculative MTP draft tokens per round (optimal for 1-layer Qwen 4 MTP).
pub const DEFAULT_QWEN4_DRAFT: usize = 2;

/// Result of one speculative MTP decode round.
#[derive(Debug, Clone)]
pub struct SpecStepResult {
    /// Newly emitted tokens (`1..=drafted + 1`): `accepted` draft tokens followed by 1 target
    /// correction/bonus token (which becomes the next round's `root_token`).
    pub tokens: Vec<u32>,
    /// Number of draft tokens proposed by MTP in this round.
    pub drafted: usize,
    /// Number of proposed draft tokens accepted by the target model (`0..=drafted`).
    pub accepted: usize,
}

#[derive(Debug)]
struct GdnState {
    /// `[3, conv_dim]` BF16 causal depthwise conv1d history.
    conv: CudaSlice<bf16>,
    /// `[num_v_heads, 128, 128]` F32 gated delta rule recurrent state.
    recurrent: CudaSlice<f32>,
}

#[derive(Debug)]
struct QsaState {
    /// `[capacity, num_kv_heads, head_dim]` BF16 keys.
    k_cache: CudaSlice<bf16>,
    /// `[capacity, num_kv_heads, head_dim]` BF16 values.
    v_cache: CudaSlice<bf16>,
    /// `[4, indexer_head_dim]` BF16 incomplete compression group tail.
    idx_tail: CudaSlice<bf16>,
    /// `[max_groups, indexer_head_dim]` BF16 compressed indexer keys.
    k_comp_cache: CudaSlice<bf16>,
}

#[derive(Debug)]
struct PleState {
    /// `[2]` I64 previous token IDs (initialized to `[eos, eos]`).
    token_hist: CudaSlice<i64>,
    /// `[9, hc_hidden]` BF16 dilated causal conv1d history (`(k=4 - 1) * d=3 = 9`).
    conv: CudaSlice<bf16>,
}

#[derive(Debug)]
enum LayerState {
    Linear(GdnState),
    Full(QsaState),
}

/// Device buffers and CUDA graphs for bundled 1-layer MTP speculative decoding & verify rollback.
struct MtpRuntime {
    /// MTP layer 0 QSA KV cache + indexer state.
    state: QsaState,
    /// Post-step-0 `idx_tail` snapshot (`[4, indexer_head_dim]`) for exact MTP rollback.
    idx_tail_post0: CudaSlice<bf16>,
    /// Device position counter for MTP layer 0.
    pos_dev: CudaSlice<i32>,
    /// Logical number of `(H_i, x_{i+1})` pairs currently in MTP's KV cache.
    pos: usize,
    /// Pre-final-mixer 4-stream hidden state of the last committed target token (`[hc_h]`).
    last_target_hyper: CudaSlice<bf16>,
    /// Saved pre-mixer 4-stream hidden states for all verify rows (`[MAX_QWEN4_VERIFY, hc_h]`).
    verify_hyper: CudaSlice<bf16>,
    /// MTP input token embeddings (`[max_chunk, hidden]`).
    embed_in: CudaSlice<bf16>,
    /// Normalized MTP token embeddings (`[max_chunk, hidden]`).
    embed_norm: CudaSlice<bf16>,
    /// Projected MTP token embeddings (`[max_chunk, hidden]`).
    embed_proj: CudaSlice<bf16>,
    /// MTP input 4-stream hidden buffer (`[max_chunk, hc_h]`).
    hyper_in: CudaSlice<bf16>,
    /// Normalized MTP 4-stream hidden buffer (`[max_chunk, hc_h]`).
    hyper_norm: CudaSlice<bf16>,
    /// Projected MTP 4-stream hidden buffer (`[max_chunk, hc_h]`).
    hyper_proj: CudaSlice<bf16>,
    /// Output 4-stream hidden buffer of a 1-token MTP draft step (`[hc_h]`).
    hyper_out: CudaSlice<bf16>,
    /// Per-layer GDN conv rollback snapshots (`[MAX_QWEN4_VERIFY, 3, conv_dim]`).
    gdn_conv_hist: Vec<CudaSlice<bf16>>,
    /// Per-layer GDN recurrent rollback snapshots (`[MAX_QWEN4_VERIFY, nv, 128, 128]`).
    gdn_state_hist: Vec<CudaSlice<f32>>,
    /// PLE dilated conv rollback snapshots (`[MAX_QWEN4_VERIFY, 9, hc_h]`).
    ple_conv_hist: Option<CudaSlice<bf16>>,
    /// Per-layer QSA `idx_tail` rollback snapshots (`[MAX_QWEN4_VERIFY, 4, idx_head_dim]`).
    qsa_idx_tail_hist: Vec<CudaSlice<bf16>>,
    /// Verify logits for all `W` rows (`[MAX_QWEN4_VERIFY, vocab_size]`).
    verify_logits: CudaSlice<bf16>,
    /// Verify greedy argmax predictions (`[MAX_QWEN4_VERIFY]`).
    verify_preds: CudaSlice<u32>,
    /// Verify sampled predictions (`[MAX_QWEN4_VERIFY]`).
    verify_sample_out: CudaSlice<i32>,
    /// Captured CUDA graphs for 1-token MTP draft steps, keyed on `sparse`.
    draft_graphs: GraphCache<bool>,
    /// Captured CUDA graphs for `W`-token target verify passes, keyed on `(w, sparse)`.
    verify_graphs: GraphCache<(usize, bool)>,
}

impl MtpRuntime {
    fn new(
        stream: &Arc<CudaStream>,
        cfg: &Qwen4Config,
        capacity: usize,
        max_chunk: usize,
        max_groups: usize,
    ) -> anyhow::Result<Self> {
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let conv_dim = cfg.linear_conv_dim();
        let nv = cfg.linear_num_value_heads;
        let has_ple = (0..cfg.num_hidden_layers).any(|l| cfg.has_ple(l));

        let mut gdn_conv_hist = Vec::new();
        let mut gdn_state_hist = Vec::new();
        let mut qsa_idx_tail_hist = Vec::new();
        for lt in &cfg.layer_types {
            match lt {
                siphon::Qwen4LayerType::LinearAttention => {
                    gdn_conv_hist
                        .push(stream.alloc_zeros::<bf16>(MAX_QWEN4_VERIFY * 3 * conv_dim)?);
                    gdn_state_hist
                        .push(stream.alloc_zeros::<f32>(MAX_QWEN4_VERIFY * nv * 128 * 128)?);
                }
                siphon::Qwen4LayerType::FullAttention => {
                    qsa_idx_tail_hist.push(
                        stream.alloc_zeros::<bf16>(MAX_QWEN4_VERIFY * 4 * cfg.indexer_head_dim)?,
                    );
                }
            }
        }
        let ple_conv_hist = if has_ple {
            Some(stream.alloc_zeros::<bf16>(MAX_QWEN4_VERIFY * 9 * hc_h)?)
        } else {
            None
        };

        Ok(Self {
            state: QsaState {
                k_cache: stream.alloc_zeros::<bf16>(capacity * kv_dim)?,
                v_cache: stream.alloc_zeros::<bf16>(capacity * kv_dim)?,
                idx_tail: stream.alloc_zeros::<bf16>(4 * cfg.indexer_head_dim)?,
                k_comp_cache: stream
                    .alloc_zeros::<bf16>(max_groups.max(1) * cfg.indexer_head_dim)?,
            },
            idx_tail_post0: stream.alloc_zeros::<bf16>(4 * cfg.indexer_head_dim)?,
            pos_dev: stream.alloc_zeros::<i32>(1)?,
            pos: 0,
            last_target_hyper: stream.alloc_zeros::<bf16>(hc_h)?,
            verify_hyper: stream.alloc_zeros::<bf16>(MAX_QWEN4_VERIFY * hc_h)?,
            embed_in: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            embed_norm: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            embed_proj: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            hyper_in: stream.alloc_zeros::<bf16>(max_chunk * hc_h)?,
            hyper_norm: stream.alloc_zeros::<bf16>(max_chunk * hc_h)?,
            hyper_proj: stream.alloc_zeros::<bf16>(max_chunk * hc_h)?,
            hyper_out: stream.alloc_zeros::<bf16>(hc_h)?,
            gdn_conv_hist,
            gdn_state_hist,
            ple_conv_hist,
            qsa_idx_tail_hist,
            verify_logits: stream.alloc_zeros::<bf16>(MAX_QWEN4_VERIFY * cfg.vocab_size)?,
            verify_preds: stream.alloc_zeros::<u32>(MAX_QWEN4_VERIFY)?,
            verify_sample_out: stream.alloc_zeros::<i32>(MAX_QWEN4_VERIFY)?,
            draft_graphs: GraphCache::default(),
            verify_graphs: GraphCache::default(),
        })
    }

    fn reset(&mut self, stream: &Arc<CudaStream>) -> anyhow::Result<()> {
        stream.memset_zeros(&mut self.pos_dev)?;
        stream.memset_zeros(&mut self.state.idx_tail)?;
        stream.memset_zeros(&mut self.idx_tail_post0)?;
        self.pos = 0;
        Ok(())
    }
}

#[derive(Debug)]
struct Scratch {
    max_chunk: usize,
    max_groups: usize,
    token_ids: CudaSlice<u32>,
    next_token: CudaSlice<u32>,
    pos_dev: CudaSlice<i32>,
    hyper: CudaSlice<bf16>,
    hyper_normed: CudaSlice<bf16>,
    hc_down: CudaSlice<bf16>,
    hc_up: CudaSlice<bf16>,
    hc_inj_logits: CudaSlice<bf16>,
    hc_inj_w: CudaSlice<f32>,
    mixed: CudaSlice<bf16>,
    block_out: CudaSlice<bf16>,
    // Shared scratch reused across PLE / GDN / QSA
    qkv: CudaSlice<bf16>,
    conv_qkv: CudaSlice<bf16>,
    z_or_q: CudaSlice<bf16>,
    core_or_gate: CudaSlice<bf16>,
    normed_or_attn: CudaSlice<bf16>,
    b_in: CudaSlice<bf16>,
    a_in: CudaSlice<bf16>,
    k_proj: CudaSlice<bf16>,
    v_proj: CudaSlice<bf16>,
    idx_qk: CudaSlice<bf16>,
    q_idx: CudaSlice<bf16>,
    selected_groups: CudaSlice<i32>,
    idx_scores: CudaSlice<f32>,
    ple_embed: CudaSlice<bf16>,
    ple_val: CudaSlice<bf16>,
    // MoE scratch
    router_logits: CudaSlice<bf16>,
    topk_ids: CudaSlice<i32>,
    topk_weights: CudaSlice<f32>,
    shared_gate_proj: CudaSlice<bf16>,
    shared_up_proj: CudaSlice<bf16>,
    shared_act: CudaSlice<bf16>,
    shared_out: CudaSlice<bf16>,
    shared_gate: CudaSlice<bf16>,
    expert_mid: CudaSlice<bf16>,
    // Output logits for the last row (`[vocab_size]`)
    logits: CudaSlice<bf16>,
    sample_out: CudaSlice<i32>,
}

impl Scratch {
    fn new(
        stream: &Arc<CudaStream>,
        cfg: &Qwen4Config,
        max_chunk: usize,
        max_groups: usize,
    ) -> anyhow::Result<Self> {
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let conv_dim = cfg
            .linear_conv_dim()
            .max(cfg.num_attention_heads * cfg.head_dim * 2);
        let v_dim = cfg
            .linear_value_dim()
            .max(cfg.num_attention_heads * cfg.head_dim);
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let group_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;

        Ok(Self {
            max_chunk,
            max_groups,
            token_ids: stream.alloc_zeros::<u32>(max_chunk)?,
            next_token: stream.alloc_zeros::<u32>(1)?,
            pos_dev: stream.alloc_zeros::<i32>(1)?,
            hyper: stream.alloc_zeros::<bf16>(max_chunk * hc_h)?,
            hyper_normed: stream.alloc_zeros::<bf16>(max_chunk * hc_h)?,
            hc_down: stream.alloc_zeros::<bf16>(max_chunk * cfg.hc_lowrank)?,
            hc_up: stream.alloc_zeros::<bf16>(max_chunk * hc_h)?,
            hc_inj_logits: stream.alloc_zeros::<bf16>(max_chunk * cfg.hc_count)?,
            hc_inj_w: stream.alloc_zeros::<f32>(max_chunk * cfg.hc_count)?,
            mixed: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            block_out: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            qkv: stream.alloc_zeros::<bf16>(max_chunk * conv_dim)?,
            conv_qkv: stream.alloc_zeros::<bf16>(max_chunk * conv_dim)?,
            z_or_q: stream.alloc_zeros::<bf16>(max_chunk * v_dim)?,
            core_or_gate: stream.alloc_zeros::<bf16>(max_chunk * v_dim)?,
            normed_or_attn: stream.alloc_zeros::<bf16>(max_chunk * v_dim)?,
            b_in: stream.alloc_zeros::<bf16>(max_chunk * cfg.linear_num_value_heads)?,
            a_in: stream.alloc_zeros::<bf16>(max_chunk * cfg.linear_num_value_heads)?,
            k_proj: stream.alloc_zeros::<bf16>(max_chunk * kv_dim)?,
            v_proj: stream.alloc_zeros::<bf16>(max_chunk * kv_dim)?,
            idx_qk: stream.alloc_zeros::<bf16>(max_chunk * idx_dim)?,
            q_idx: stream
                .alloc_zeros::<bf16>(max_chunk * cfg.indexer_n_heads * cfg.indexer_head_dim)?,
            selected_groups: stream.alloc_zeros::<i32>(max_chunk * group_budget)?,
            idx_scores: stream.alloc_zeros::<f32>(max_chunk * max_groups.max(1))?,
            ple_embed: stream.alloc_zeros::<bf16>(max_chunk * cfg.ple_dim())?,
            ple_val: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            router_logits: stream.alloc_zeros::<bf16>(max_chunk * cfg.num_experts)?,
            topk_ids: stream.alloc_zeros::<i32>(max_chunk * cfg.num_experts_per_tok)?,
            topk_weights: stream.alloc_zeros::<f32>(max_chunk * cfg.num_experts_per_tok)?,
            shared_gate_proj: stream
                .alloc_zeros::<bf16>(max_chunk * cfg.shared_expert_intermediate_size)?,
            shared_up_proj: stream
                .alloc_zeros::<bf16>(max_chunk * cfg.shared_expert_intermediate_size)?,
            shared_act: stream
                .alloc_zeros::<bf16>(max_chunk * cfg.shared_expert_intermediate_size)?,
            shared_out: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            shared_gate: stream.alloc_zeros::<bf16>(max_chunk)?,
            expert_mid: stream.alloc_zeros::<bf16>(
                max_chunk * cfg.num_experts_per_tok * cfg.moe_intermediate_size,
            )?,
            logits: stream.alloc_zeros::<bf16>(cfg.vocab_size)?,
            sample_out: stream.alloc_zeros::<i32>(1)?,
        })
    }
}

/// Dense projection dispatch: uses FP8 GEMV for `rows == 1`, batched FP8 GEMV for `2..=8`
/// (verify & MTP fusion), and BF16 GEMM otherwise.
#[expect(
    clippy::too_many_arguments,
    reason = "shared dispatch helper for BF16 and FP8 dense projections"
)]
fn dense_proj(
    linear: &Linear,
    ops: &Qwen4Ops,
    stream: &Arc<CudaStream>,
    bf16_w: &CudaSlice<bf16>,
    fp8_w: Option<&Qwen4Fp8Matrix>,
    x: &impl DeviceIn<bf16>,
    out: &mut impl DeviceOut<bf16>,
    rows: usize,
    n: usize,
    k: usize,
) -> anyhow::Result<()> {
    if let Some(f) = fp8_w {
        if rows == 1 {
            return ops.gemv_fp8(stream, &f.q, &f.scale, x, out, n, k);
        }
        if (2..=8).contains(&rows) {
            return ops.gemv_fp8_rows(stream, &f.q, &f.scale, x, out, rows, n, k);
        }
    }
    let xv = x.view();
    let mut ov = out.view_mut();
    linear.gemm_bf16(stream, &mut [Gemm::new(bf16_w, &xv, &mut ov)], rows)
}

/// Single-stream Qwen 4 MoE inference model on CUDA (with optional bundled MTP drafter).
pub struct Qwen4Model {
    stream: Arc<CudaStream>,
    config: Qwen4Config,
    weights: Qwen4Weights,
    linear: Linear,
    ops: Qwen4Ops,
    sample: Sample,
    sample_bufs: SampleBuffers,
    layers: Vec<LayerState>,
    ple_states: Vec<Option<PleState>>,
    ple_hist_host: [i64; 2],
    scratch: Scratch,
    mtp: Option<MtpRuntime>,
    capacity: usize,
    pos: usize,
    decode_graphs: GraphCache<bool>,
}

impl std::fmt::Debug for Qwen4Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Model")
            .field("capacity", &self.capacity)
            .field("pos", &self.pos)
            .field("has_mtp", &self.mtp.is_some())
            .finish_non_exhaustive()
    }
}

impl Qwen4Model {
    /// Allocates caches and scratch buffers for a Qwen 4 MoE model up to `capacity` tokens.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA kernels fail to load or device allocations fail.
    pub fn new(
        gpu: &Gpu,
        config: Qwen4Config,
        weights: Qwen4Weights,
        capacity: usize,
    ) -> anyhow::Result<Self> {
        ensure!(capacity > 0, "capacity must be positive");
        let stream = Arc::clone(gpu.stream());
        let cubins = Cubins::default();
        let linear = Linear::load_with(gpu.context(), &cubins)?;
        let ops = Qwen4Ops::load_with(gpu.context(), &cubins)?;
        let sample = Sample::load_with(gpu.context(), &cubins)?;
        let sample_bufs = SampleBuffers::new(&stream, MAX_QWEN4_VERIFY)?;

        let max_groups = capacity.div_ceil(config.indexer_compress_ratio);
        let kv_dim = config.num_key_value_heads * config.head_dim;
        let conv_dim = config.linear_conv_dim();
        let nv = config.linear_num_value_heads;
        let hc_h = config.hc_hidden_size();
        let eos = i64::from(config.primary_eos_id());

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let mut ple_states = Vec::with_capacity(config.num_hidden_layers);
        for lw in &weights.layers {
            let state = match &lw.attn {
                Qwen4AttnWeights::Linear(_) => LayerState::Linear(GdnState {
                    conv: stream.alloc_zeros::<bf16>(3 * conv_dim)?,
                    recurrent: stream.alloc_zeros::<f32>(nv * 128 * 128)?,
                }),
                Qwen4AttnWeights::Full(_) => LayerState::Full(QsaState {
                    k_cache: stream.alloc_zeros::<bf16>(capacity * kv_dim)?,
                    v_cache: stream.alloc_zeros::<bf16>(capacity * kv_dim)?,
                    idx_tail: stream.alloc_zeros::<bf16>(4 * config.indexer_head_dim)?,
                    k_comp_cache: stream
                        .alloc_zeros::<bf16>(max_groups.max(1) * config.indexer_head_dim)?,
                }),
            };
            layers.push(state);

            let ple = if lw.ple.is_some() {
                let hist = stream.clone_htod(&[eos, eos])?;
                let conv = stream.alloc_zeros::<bf16>(9 * hc_h)?;
                Some(PleState {
                    token_hist: hist,
                    conv,
                })
            } else {
                None
            };
            ple_states.push(ple);
        }

        let max_chunk = DEFAULT_QWEN4_CHUNK.min(capacity).max(MAX_QWEN4_VERIFY);
        let scratch = Scratch::new(&stream, &config, max_chunk, max_groups)?;
        let mtp = if weights.mtp.is_some() {
            Some(MtpRuntime::new(
                &stream, &config, capacity, max_chunk, max_groups,
            )?)
        } else {
            None
        };

        Ok(Self {
            stream,
            config,
            weights,
            linear,
            ops,
            sample,
            sample_bufs,
            layers,
            ple_states,
            ple_hist_host: [eos, eos],
            scratch,
            mtp,
            capacity,
            pos: 0,
            decode_graphs: GraphCache::default(),
        })
    }

    /// Model configuration.
    #[must_use]
    pub const fn config(&self) -> &Qwen4Config {
        &self.config
    }

    /// Current sequence position (number of tokens processed).
    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// Maximum supported sequence length.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Whether the bundled 1-layer MTP drafter is loaded and ready for speculative decode.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Resets all recurrent, conv, PLE, KV, and MTP states back to position 0.
    ///
    /// # Errors
    ///
    /// Returns an error if any CUDA memset or copy fails.
    pub fn reset(&mut self) -> anyhow::Result<()> {
        let eos = i64::from(self.config.primary_eos_id());
        self.stream.memset_zeros(&mut self.scratch.pos_dev)?;
        for state in &mut self.layers {
            match state {
                LayerState::Linear(g) => {
                    self.stream.memset_zeros(&mut g.conv)?;
                    self.stream.memset_zeros(&mut g.recurrent)?;
                }
                LayerState::Full(q) => {
                    self.stream.memset_zeros(&mut q.idx_tail)?;
                }
            }
        }
        for ple in self.ple_states.iter_mut().flatten() {
            self.stream.memcpy_htod(&[eos, eos], &mut ple.token_hist)?;
            self.stream.memset_zeros(&mut ple.conv)?;
        }
        self.ple_hist_host = [eos, eos];
        if let Some(mtp) = &mut self.mtp {
            mtp.reset(&self.stream)?;
        }
        self.pos = 0;
        Ok(())
    }

    /// Prefills `tokens` in chunks (and synchronizes MTP KV cache if loaded) and returns the
    /// greedy next token ID for the last position.
    ///
    /// # Errors
    ///
    /// Returns an error if `tokens` is empty, exceeds capacity, or any CUDA kernel fails.
    pub fn prefill(&mut self, tokens: &[u32]) -> anyhow::Result<u32> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            self.pos + tokens.len() <= self.capacity,
            "prompt length {} exceeds capacity {}",
            self.pos + tokens.len(),
            self.capacity
        );

        let chunk = self.scratch.max_chunk;
        let hc_h = self.config.hc_hidden_size();
        let total_chunks = tokens.len().div_ceil(chunk);
        let initial_pos = self.pos;

        for (ci, slice) in tokens.chunks(chunk).enumerate() {
            let is_last = ci + 1 == total_chunks;
            let mut tok_view = self.scratch.token_ids.slice_mut(..slice.len());
            self.stream.memcpy_htod(slice, &mut tok_view)?;
            let pos_i32 = i32::try_from(self.pos)?;
            self.stream
                .memcpy_htod(&[pos_i32], &mut self.scratch.pos_dev)?;
            let run_select = (self.pos + slice.len()) > self.config.indexer_budget;
            self.forward_chunk(slice.len(), is_last, run_select)?;

            // Keep host mirror of PLE's 2-token history updated.
            for &t in slice {
                self.ple_hist_host = [self.ple_hist_host[1], i64::from(t)];
            }

            // Synchronize MTP KV cache with `(H_i, x_{i+1})` pairs from this chunk.
            // Copy chunk's target hyper states BEFORE calling `mtp_forward` (which reuses `scratch.hyper`).
            if self.mtp.is_some() {
                let last_off = (slice.len() - 1) * hc_h;
                let need_bridge = ci > 0 || initial_pos > 0;
                if need_bridge {
                    // Save chunk's `hyper[..slice.len()]`? We only need `hyper[0..slice.len()-1]`
                    // after bridging `last_target_hyper` with `slice[0]`, so stage `hyper[..slice.len()]`
                    // into `scratch.hyper_normed` (unused by `mtp_sync_one_from_last_hyper`? No,
                    // `run_hc` inside MTP uses `scratch.hyper_normed`!). Instead, copy `hyper[0..last_off]`
                    // directly into `mtp.hyper_in` AFTER bridging? No: copy `hyper[0..hc_h]` is overwritten
                    // by `mtp_forward(1)`, so save `hyper[last_off..last_off+hc_h]` and run bridge on a
                    // saved `prev_hyper` -> even cleaner: swap `last_target_hyper` after saving `hyper[..]`
                    // into `mtp.hyper_in[..]` (Wait: `mtp_sync_one_from_last_hyper` writes to `mtp.hyper_in[..hc_h]`,
                    // so copy `slice` hyper `[0..slice.len()-1]` into `mtp.hyper_in[hc_h..slice.len()*hc_h]`!).
                    if slice.len() > 1
                        && let Some(mtp) = &mut self.mtp
                    {
                        // Note `max_chunk` has room for `slice.len()` rows, so `1..slice.len()` fits!
                        self.stream.memcpy_dtod(
                            &self.scratch.hyper.slice(..last_off),
                            &mut mtp.hyper_in.slice_mut(hc_h..slice.len() * hc_h),
                        )?;
                    }
                    // Also save the chunk's final row before `mtp_forward` overwrites `scratch.hyper[..hc_h]`.
                    // (For `slice.len() == 1`, `last_off == 0`, so `scratch.hyper[..hc_h]` WOULD be overwritten!)
                    if let Some(mtp) = &mut self.mtp {
                        self.stream.memcpy_dtod(
                            &self.scratch.hyper.slice(last_off..last_off + hc_h),
                            &mut mtp.hyper_out,
                        )?;
                    }
                    self.mtp_sync_one_from_last_hyper(slice[0])?;
                    if slice.len() > 1 {
                        let mtp_rows = slice.len() - 1;
                        if let Some(mtp) = &mut self.mtp {
                            self.stream.memcpy_dtod(
                                &mtp.hyper_in.slice(hc_h..slice.len() * hc_h),
                                &mut mtp.hyper_proj.slice_mut(..mtp_rows * hc_h),
                            )?;
                            self.stream.memcpy_dtod(
                                &mtp.hyper_proj.slice(..mtp_rows * hc_h),
                                &mut mtp.hyper_in.slice_mut(..mtp_rows * hc_h),
                            )?;
                        }
                        self.mtp_sync_from_hyper_in(&slice[1..])?;
                    }
                    if let Some(mtp) = &mut self.mtp {
                        self.stream
                            .memcpy_dtod(&mtp.hyper_out, &mut mtp.last_target_hyper)?;
                    }
                } else {
                    if let Some(mtp) = &mut self.mtp {
                        self.stream.memcpy_dtod(
                            &self.scratch.hyper.slice(last_off..last_off + hc_h),
                            &mut mtp.last_target_hyper,
                        )?;
                    }
                    if slice.len() > 1 {
                        let mtp_rows = slice.len() - 1;
                        if let Some(mtp) = &mut self.mtp {
                            self.stream.memcpy_dtod(
                                &self.scratch.hyper.slice(..mtp_rows * hc_h),
                                &mut mtp.hyper_in.slice_mut(..mtp_rows * hc_h),
                            )?;
                        }
                        self.mtp_sync_from_hyper_in(&slice[1..])?;
                    }
                }
            }

            self.pos += slice.len();
        }
        let mut out = [0u32; 1];
        self.stream
            .memcpy_dtoh(&self.scratch.next_token, &mut out)?;
        self.stream.synchronize()?;
        Ok(out[0])
    }

    /// Prefills `tokens` in chunks and draws the first next token using `sampling`.
    ///
    /// # Errors
    ///
    /// Returns an error if `tokens` is empty, exceeds capacity, or any CUDA kernel fails.
    pub fn prefill_sampled(&mut self, tokens: &[u32], sampling: Sampling) -> anyhow::Result<u32> {
        let greedy = self.prefill(tokens)?;
        if sampling.is_greedy() {
            return Ok(greedy);
        }
        self.draw_from_logits(sampling, self.pos.saturating_sub(1))
    }

    /// Runs one single-token decode step (using a captured CUDA graph) and draws the next
    /// token using `sampling`.
    ///
    /// # Errors
    ///
    /// Returns an error if sequence capacity is exceeded or any CUDA kernel fails.
    pub fn step_sampled(&mut self, token: u32, sampling: Sampling) -> anyhow::Result<u32> {
        let greedy = self.step(token)?;
        if sampling.is_greedy() {
            return Ok(greedy);
        }
        self.draw_from_logits(sampling, self.pos.saturating_sub(1))
    }

    fn draw_from_logits(&mut self, sampling: Sampling, position: usize) -> anyhow::Result<u32> {
        self.sample_bufs
            .upload(&self.stream, &[(sampling, position)])?;
        self.sample.run_bf16(
            &self.stream,
            &self.scratch.logits,
            self.config.vocab_size,
            self.config.vocab_size,
            0.0,
            &mut self.sample_bufs,
            &mut self.scratch.sample_out,
        )?;
        let mut out = [0i32; 1];
        self.stream
            .memcpy_dtoh(&self.scratch.sample_out, &mut out)?;
        self.stream.synchronize()?;
        Ok(u32::try_from(out[0])?)
    }

    /// Runs one single-token decode step (using a captured CUDA graph) and returns the greedy
    /// next token ID.
    ///
    /// # Errors
    ///
    /// Returns an error if sequence capacity is exceeded or graph capture/launch fails.
    pub fn step(&mut self, token: u32) -> anyhow::Result<u32> {
        ensure!(
            self.pos < self.capacity,
            "sequence position {} reached capacity {}",
            self.pos,
            self.capacity
        );
        let sparse = (self.pos + 1) > self.config.indexer_budget;

        let mut tok_view = self.scratch.token_ids.slice_mut(..1);
        self.stream.memcpy_htod(&[token], &mut tok_view)?;
        let pos_i32 = i32::try_from(self.pos)?;
        self.stream
            .memcpy_htod(&[pos_i32], &mut self.scratch.pos_dev)?;

        if !self.decode_graphs.contains_key(&sparse) {
            let label = if sparse {
                "qwen4_decode_sparse"
            } else {
                "qwen4_decode_dense"
            };
            let stream = Arc::clone(&self.stream);
            let graph = capture_graph(&stream, label, || self.forward_chunk(1, true, sparse))
                .with_context(|| format!("capturing {label}"))?;
            self.decode_graphs.insert(sparse, graph);
        }
        self.decode_graphs.launch(&sparse)?;

        self.ple_hist_host = [self.ple_hist_host[1], i64::from(token)];
        if self.mtp.is_some() {
            if self.pos > 0 {
                self.mtp_sync_one_from_last_hyper(token)?;
            }
            let hc_h = self.config.hc_hidden_size();
            if let Some(mtp) = &mut self.mtp {
                self.stream.memcpy_dtod(
                    &self.scratch.hyper.slice(..hc_h),
                    &mut mtp.last_target_hyper,
                )?;
            }
        }

        self.pos += 1;
        let mut out = [0u32; 1];
        self.stream
            .memcpy_dtoh(&self.scratch.next_token, &mut out)?;
        self.stream.synchronize()?;
        Ok(out[0])
    }

    /// Runs one bundled MTP speculative decode round, drafting `draft_steps` tokens (`1..=4`)
    /// and verifying all `draft_steps + 1` tokens in one target forward pass with exact
    /// Gumbel-max coupled sampling (bit-exact with plain decode for both greedy and sampled).
    ///
    /// # Errors
    ///
    /// Returns an error if sequence capacity is exceeded or any CUDA kernel/graph fails.
    #[expect(
        clippy::too_many_lines,
        reason = "speculative draft, verify, and hybrid-state commit stay explicit in one flow"
    )]
    pub fn spec_step(
        &mut self,
        root_token: u32,
        draft_steps: usize,
        sampling: Sampling,
    ) -> anyhow::Result<SpecStepResult> {
        ensure!(
            self.pos < self.capacity,
            "sequence position {} reached capacity {}",
            self.pos,
            self.capacity
        );

        let k = draft_steps
            .min(MAX_QWEN4_DRAFT)
            .min(self.capacity.saturating_sub(self.pos + 1));
        if k == 0 || self.mtp.is_none() || self.pos == 0 {
            let tok = self.step_sampled(root_token, sampling)?;
            return Ok(SpecStepResult {
                tokens: vec![tok],
                drafted: 0,
                accepted: 0,
            });
        }

        let w = k + 1;
        let hc_h = self.config.hc_hidden_size();
        let vocab = self.config.vocab_size;
        let old_pos = self.pos;
        let base_mtp_pos = self.mtp.as_ref().expect("checked is_some").pos;

        // ------------------------------------------------------------------
        // Phase A: Draft `k` tokens recursively with MTP (captured 1-tok graph)
        // ------------------------------------------------------------------
        if let Some(mtp) = &mut self.mtp {
            self.stream
                .memcpy_dtod(&mtp.last_target_hyper, &mut mtp.hyper_in.slice_mut(..hc_h))?;
        }
        let mut draft = [0u32; MAX_QWEN4_DRAFT];
        let mut cur_tok = root_token;
        for (step_i, draft_slot) in draft.iter_mut().enumerate().take(k) {
            let cur_mtp_pos = base_mtp_pos + step_i;
            let sparse_mtp = (cur_mtp_pos + 1) > self.config.indexer_budget;

            let mut tok_view = self.scratch.token_ids.slice_mut(..1);
            self.stream.memcpy_htod(&[cur_tok], &mut tok_view)?;
            let pos_i32 = i32::try_from(cur_mtp_pos)?;
            if let Some(mtp) = &mut self.mtp {
                self.stream.memcpy_htod(&[pos_i32], &mut mtp.pos_dev)?;
            }

            let need_capture = !self
                .mtp
                .as_ref()
                .expect("checked is_some")
                .draft_graphs
                .contains_key(&sparse_mtp);
            if need_capture {
                let label = if sparse_mtp {
                    "qwen4_mtp_draft_sparse"
                } else {
                    "qwen4_mtp_draft_dense"
                };
                let stream = Arc::clone(&self.stream);
                let graph = capture_graph(&stream, label, || {
                    self.mtp_forward(1, true, sparse_mtp, true)
                })
                .with_context(|| format!("capturing {label}"))?;
                self.mtp
                    .as_mut()
                    .expect("checked is_some")
                    .draft_graphs
                    .insert(sparse_mtp, graph);
            }
            self.mtp
                .as_ref()
                .expect("checked is_some")
                .draft_graphs
                .launch(&sparse_mtp)?;

            if step_i == 0
                && let Some(mtp) = &mut self.mtp
            {
                self.stream
                    .memcpy_dtod(&mtp.state.idx_tail, &mut mtp.idx_tail_post0)?;
            }

            let next_draft = if sampling.is_greedy() {
                let mut out = [0u32; 1];
                self.stream
                    .memcpy_dtoh(&self.scratch.next_token, &mut out)?;
                self.stream.synchronize()?;
                out[0]
            } else {
                // Couple with target verify row `step_i` (target position `old_pos + step_i`).
                self.draw_from_logits(sampling, old_pos + step_i)?
            };
            *draft_slot = next_draft;

            if step_i + 1 < k
                && let Some(mtp) = &mut self.mtp
            {
                self.stream
                    .memcpy_dtod(&mtp.hyper_out, &mut mtp.hyper_in.slice_mut(..hc_h))?;
                cur_tok = next_draft;
            }
        }

        // ------------------------------------------------------------------
        // Phase B: Target verify `w = k + 1` tokens in ONE captured CUDA graph
        // ------------------------------------------------------------------
        let mut verify_tokens = [0u32; MAX_QWEN4_VERIFY];
        verify_tokens[0] = root_token;
        verify_tokens[1..w].copy_from_slice(&draft[..k]);

        let mut tok_view = self.scratch.token_ids.slice_mut(..w);
        self.stream
            .memcpy_htod(&verify_tokens[..w], &mut tok_view)?;
        let pos_i32 = i32::try_from(old_pos)?;
        self.stream
            .memcpy_htod(&[pos_i32], &mut self.scratch.pos_dev)?;

        let sparse_verify = (old_pos + w) > self.config.indexer_budget;
        let vkey = (w, sparse_verify);
        let need_vcapture = !self
            .mtp
            .as_ref()
            .expect("checked is_some")
            .verify_graphs
            .contains_key(&vkey);
        if need_vcapture {
            let label = format!("qwen4_verify_w{w}_{sparse_verify}");
            let stream = Arc::clone(&self.stream);
            let graph = capture_graph(&stream, &label, || self.forward_verify(w, sparse_verify))
                .with_context(|| format!("capturing {label}"))?;
            self.mtp
                .as_mut()
                .expect("checked is_some")
                .verify_graphs
                .insert(vkey, graph);
        }
        self.mtp
            .as_ref()
            .expect("checked is_some")
            .verify_graphs
            .launch(&vkey)?;

        let mut target_preds = [0u32; MAX_QWEN4_VERIFY];
        if sampling.is_greedy() {
            let mtp = self.mtp.as_ref().expect("checked is_some");
            self.stream
                .memcpy_dtoh(&mtp.verify_preds.slice(..w), &mut target_preds[..w])?;
            self.stream.synchronize()?;
        } else {
            let pairs: Vec<(Sampling, usize)> = (0..w).map(|r| (sampling, old_pos + r)).collect();
            self.sample_bufs.upload(&self.stream, &pairs)?;
            let mtp = self.mtp.as_mut().expect("checked is_some");
            self.sample.run_bf16(
                &self.stream,
                &mtp.verify_logits.slice(..w * vocab),
                vocab,
                vocab,
                0.0,
                &mut self.sample_bufs,
                &mut mtp.verify_sample_out.slice_mut(..w),
            )?;
            let mut raw = [0i32; MAX_QWEN4_VERIFY];
            self.stream
                .memcpy_dtoh(&mtp.verify_sample_out.slice(..w), &mut raw[..w])?;
            self.stream.synchronize()?;
            for r in 0..w {
                target_preds[r] = u32::try_from(raw[r])?;
            }
        }

        // ------------------------------------------------------------------
        // Phase C: Exact acceptance check & hybrid state commit (`keep = accepted + 1`)
        // ------------------------------------------------------------------
        let mut accepted = 0usize;
        while accepted < k && target_preds[accepted] == draft[accepted] {
            accepted += 1;
        }
        let keep = accepted + 1;
        let slot = keep - 1;

        self.commit_verify_slot(slot, &verify_tokens[..keep])?;
        self.pos = old_pos + keep;

        // Synchronize MTP state cleanly with real target hidden states.
        if let Some(mtp) = &mut self.mtp {
            self.stream.memcpy_dtod(
                &mtp.verify_hyper.slice(slot * hc_h..(slot + 1) * hc_h),
                &mut mtp.last_target_hyper,
            )?;
            self.stream
                .memcpy_dtod(&mtp.idx_tail_post0, &mut mtp.state.idx_tail)?;
            mtp.pos = base_mtp_pos + 1;
            if keep > 1 {
                let sync_rows = keep - 1;
                self.stream.memcpy_dtod(
                    &mtp.verify_hyper.slice(..sync_rows * hc_h),
                    &mut mtp.hyper_in.slice_mut(..sync_rows * hc_h),
                )?;
            }
        }
        if keep > 1 {
            self.mtp_sync_from_hyper_in(&verify_tokens[1..keep])?;
        }

        let mut tokens = Vec::with_capacity(keep);
        tokens.extend_from_slice(&draft[..accepted]);
        tokens.push(target_preds[accepted]);
        Ok(SpecStepResult {
            tokens,
            drafted: k,
            accepted,
        })
    }

    fn commit_verify_slot(&mut self, slot: usize, committed_tokens: &[u32]) -> anyhow::Result<()> {
        let conv_dim = self.config.linear_conv_dim();
        let gdn_conv_stride = 3 * conv_dim;
        let gdn_state_stride = self.config.linear_num_value_heads * 128 * 128;
        let qsa_tail_stride = 4 * self.config.indexer_head_dim;
        let ple_conv_stride = 9 * self.config.hc_hidden_size();

        let mtp = self.mtp.as_ref().expect("verify requires mtp runtime");
        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;
        for state in &mut self.layers {
            match state {
                LayerState::Linear(g) => {
                    let c_src = &mtp.gdn_conv_hist[gdn_idx];
                    self.stream.memcpy_dtod(
                        &c_src.slice(slot * gdn_conv_stride..(slot + 1) * gdn_conv_stride),
                        &mut g.conv,
                    )?;
                    let s_src = &mtp.gdn_state_hist[gdn_idx];
                    self.stream.memcpy_dtod(
                        &s_src.slice(slot * gdn_state_stride..(slot + 1) * gdn_state_stride),
                        &mut g.recurrent,
                    )?;
                    gdn_idx += 1;
                }
                LayerState::Full(q) => {
                    let t_src = &mtp.qsa_idx_tail_hist[qsa_idx];
                    self.stream.memcpy_dtod(
                        &t_src.slice(slot * qsa_tail_stride..(slot + 1) * qsa_tail_stride),
                        &mut q.idx_tail,
                    )?;
                    qsa_idx += 1;
                }
            }
        }

        for &t in committed_tokens {
            self.ple_hist_host = [self.ple_hist_host[1], i64::from(t)];
        }
        if let Some(ple_hist) = &mtp.ple_conv_hist {
            for ple in self.ple_states.iter_mut().flatten() {
                self.stream.memcpy_dtod(
                    &ple_hist.slice(slot * ple_conv_stride..(slot + 1) * ple_conv_stride),
                    &mut ple.conv,
                )?;
                self.stream
                    .memcpy_htod(&self.ple_hist_host, &mut ple.token_hist)?;
            }
        }
        Ok(())
    }

    /// Reads the last computed BF16 logits (`[vocab_size]`) to the host as F32.
    ///
    /// # Errors
    ///
    /// Returns an error if the device-to-host copy fails.
    pub fn logits_f32(&self) -> anyhow::Result<Vec<f32>> {
        let raw = self.stream.clone_dtoh(&self.scratch.logits)?;
        Ok(raw.into_iter().map(bf16::to_f32).collect())
    }

    fn mtp_sync_one_from_last_hyper(&mut self, token: u32) -> anyhow::Result<()> {
        let hc_h = self.config.hc_hidden_size();
        if let Some(mtp) = &mut self.mtp {
            self.stream
                .memcpy_dtod(&mtp.last_target_hyper, &mut mtp.hyper_in.slice_mut(..hc_h))?;
        }
        self.mtp_sync_from_hyper_in(&[token])
    }

    fn mtp_sync_from_hyper_in(&mut self, tokens: &[u32]) -> anyhow::Result<()> {
        let rows = tokens.len();
        if rows == 0 {
            return Ok(());
        }
        let mut tok_view = self.scratch.token_ids.slice_mut(..rows);
        self.stream.memcpy_htod(tokens, &mut tok_view)?;
        let cur_pos = self.mtp.as_ref().expect("mtp present").pos;
        let pos_i32 = i32::try_from(cur_pos)?;
        if let Some(mtp) = &mut self.mtp {
            self.stream.memcpy_htod(&[pos_i32], &mut mtp.pos_dev)?;
        }
        let run_select = (cur_pos + rows) > self.config.indexer_budget;
        self.mtp_forward(rows, false, run_select, false)?;
        if let Some(mtp) = &mut self.mtp {
            mtp.pos += rows;
        }
        Ok(())
    }

    /// Runs the bundled 1-layer MTP drafter on `mtp.hyper_in[..rows]` and `scratch.token_ids[..rows]`.
    #[expect(
        clippy::too_many_lines,
        reason = "keeps MTP 1-layer forward and CUDA-graph capture order explicit"
    )]
    fn mtp_forward(
        &mut self,
        rows: usize,
        compute_logits: bool,
        run_select: bool,
        save_hyper_out: bool,
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let eps = cfg.rms_norm_eps;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "rope_theta (1e7) fits cleanly in f32"
        )]
        let rope_theta = cfg.rope_parameters.rope_theta as f32;
        let group_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let s_inter = cfg.shared_expert_intermediate_size;

        let mtp_w: &Qwen4MtpWeights = self
            .weights
            .mtp
            .as_ref()
            .context("MTP weights not loaded")?;
        let mtp = self.mtp.as_mut().context("MTP runtime not initialized")?;

        // 1. Dual-stream input fusion (`residual_linear_shared`):
        //    `e = fc_embedding(rms_norm_1p(embed[tok], pre_fc_norm_embedding))`
        //    `h[s] = fc_hidden(rms_norm_1p(hyper_in[s], pre_fc_norm_hidden[s]))`
        //    `hyper = h[s] + e`
        self.ops.embed_only(
            &self.stream,
            self.weights.embed.slice(),
            &self.scratch.token_ids.slice(..rows),
            &mut mtp.embed_in.slice_mut(..rows * h),
            rows,
            h,
        )?;
        self.ops.rms_norm_1p(
            &self.stream,
            &mtp.embed_in.slice(..rows * h),
            &mtp_w.pre_fc_norm_embedding,
            &mut mtp.embed_norm.slice_mut(..rows * h),
            rows,
            h,
            eps,
        )?;
        self.ops.rms_norm_1p(
            &self.stream,
            &mtp.hyper_in.slice(..rows * hc_h),
            &mtp_w.pre_fc_norm_hidden,
            &mut mtp.hyper_norm.slice_mut(..rows * hc_h),
            rows * cfg.hc_count,
            h,
            eps,
        )?;

        let (embed_fc_fp8, hidden_fc_fp8) = mtp_w
            .fc_fp8
            .as_ref()
            .map_or((None, None), |(e, hf)| (Some(e), Some(hf)));
        dense_proj(
            &self.linear,
            &self.ops,
            &self.stream,
            &mtp_w.fc_embedding,
            embed_fc_fp8,
            &mtp.embed_norm.slice(..rows * h),
            &mut mtp.embed_proj.slice_mut(..rows * h),
            rows,
            h,
            h,
        )?;
        dense_proj(
            &self.linear,
            &self.ops,
            &self.stream,
            &mtp_w.fc_hidden,
            hidden_fc_fp8,
            &mtp.hyper_norm.slice(..rows * hc_h),
            &mut mtp.hyper_proj.slice_mut(..rows * hc_h),
            rows * cfg.hc_count,
            h,
            h,
        )?;
        self.ops.mtp_fuse_add(
            &self.stream,
            &mtp.hyper_proj.slice(..rows * hc_h),
            &mtp.embed_proj.slice(..rows * h),
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            rows,
            h,
            cfg.hc_count,
        )?;

        // 2. Attention HC pre-mix + QSA layer 0 + HC inject.
        Self::run_hc(
            &self.linear,
            &self.ops,
            &self.stream,
            cfg,
            &mtp_w.attn_hc,
            &mut self.scratch,
            rows,
        )?;

        let qsa = &mtp_w.attn;
        {
            let x = self.scratch.mixed.slice(..rows * h);
            let mut qp_out = self.scratch.qkv.slice_mut(..rows * q_dim * 2);
            let mut kp_out = self.scratch.k_proj.slice_mut(..rows * kv_dim);
            let mut vp_out = self.scratch.v_proj.slice_mut(..rows * kv_dim);
            let mut iq_out = self.scratch.idx_qk.slice_mut(..rows * idx_dim);
            if rows <= 8
                && let Some((qf, kf, vf, _, iqf)) = &qsa.fp8
            {
                dense_proj(
                    &self.linear,
                    &self.ops,
                    &self.stream,
                    &qsa.q_proj,
                    Some(qf),
                    &x,
                    &mut qp_out,
                    rows,
                    q_dim * 2,
                    h,
                )?;
                dense_proj(
                    &self.linear,
                    &self.ops,
                    &self.stream,
                    &qsa.k_proj,
                    Some(kf),
                    &x,
                    &mut kp_out,
                    rows,
                    kv_dim,
                    h,
                )?;
                dense_proj(
                    &self.linear,
                    &self.ops,
                    &self.stream,
                    &qsa.v_proj,
                    Some(vf),
                    &x,
                    &mut vp_out,
                    rows,
                    kv_dim,
                    h,
                )?;
                dense_proj(
                    &self.linear,
                    &self.ops,
                    &self.stream,
                    &qsa.idx_qk_proj,
                    Some(iqf),
                    &x,
                    &mut iq_out,
                    rows,
                    idx_dim,
                    h,
                )?;
            } else {
                self.linear.gemm_bf16(
                    &self.stream,
                    &mut [
                        Gemm::new(&qsa.q_proj, &x, &mut qp_out),
                        Gemm::new(&qsa.k_proj, &x, &mut kp_out),
                        Gemm::new(&qsa.v_proj, &x, &mut vp_out),
                        Gemm::new(&qsa.idx_qk_proj, &x, &mut iq_out),
                    ],
                    rows,
                )?;
            }
        }

        self.ops.qsa_prep_kv(
            &self.stream,
            &self.scratch.qkv.slice(..rows * q_dim * 2),
            &self.scratch.k_proj.slice(..rows * kv_dim),
            &self.scratch.v_proj.slice(..rows * kv_dim),
            &qsa.q_norm,
            &qsa.k_norm,
            &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
            &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
            &mut mtp.state.k_cache,
            &mut mtp.state.v_cache,
            &mtp.pos_dev,
            rows,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            eps,
            rope_theta,
        )?;
        self.ops.qsa_indexer(
            &self.stream,
            &self.scratch.idx_qk.slice(..rows * idx_dim),
            &qsa.idx_q_norm,
            &qsa.idx_k_norm,
            &mut self.scratch.q_idx,
            &mut mtp.state.idx_tail,
            &mut mtp.state.k_comp_cache,
            &mut self.scratch.selected_groups,
            &mut self.scratch.idx_scores,
            &mtp.pos_dev,
            rows,
            group_budget,
            self.scratch.max_groups,
            eps,
            rope_theta,
            run_select,
        )?;
        self.ops.qsa_attention(
            &self.stream,
            &self.scratch.z_or_q.slice(..rows * q_dim),
            &self.scratch.core_or_gate.slice(..rows * q_dim),
            &mtp.state.k_cache,
            &mtp.state.v_cache,
            &self.scratch.selected_groups,
            &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
            &mtp.pos_dev,
            rows,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            group_budget,
        )?;

        dense_proj(
            &self.linear,
            &self.ops,
            &self.stream,
            &qsa.o_proj,
            qsa.fp8.as_ref().map(|t| &t.3),
            &self.scratch.normed_or_attn.slice(..rows * q_dim),
            &mut self.scratch.block_out.slice_mut(..rows * h),
            rows,
            h,
            q_dim,
        )?;

        self.ops.hc_inject(
            &self.stream,
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            &self.scratch.block_out.slice(..rows * h),
            &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
            rows,
            h,
            cfg.hc_count,
        )?;

        // 3. MLP HC pre-mix + FP8 routed MoE + HC inject.
        Self::run_hc(
            &self.linear,
            &self.ops,
            &self.stream,
            cfg,
            &mtp_w.mlp_hc,
            &mut self.scratch,
            rows,
        )?;

        let moe = &mtp_w.moe;
        {
            let x = self.scratch.mixed.slice(..rows * h);
            let mut router_out = self
                .scratch
                .router_logits
                .slice_mut(..rows * cfg.num_experts);
            let mut gate_out = self.scratch.shared_gate_proj.slice_mut(..rows * s_inter);
            let mut up_out = self.scratch.shared_up_proj.slice_mut(..rows * s_inter);
            let mut scalar_gate_out = self.scratch.shared_gate.slice_mut(..rows);
            if rows <= 8
                && let Some((rf, sgf, suf, _)) = &moe.fp8
            {
                dense_proj(
                    &self.linear,
                    &self.ops,
                    &self.stream,
                    &moe.gate,
                    Some(rf),
                    &x,
                    &mut router_out,
                    rows,
                    cfg.num_experts,
                    h,
                )?;
                dense_proj(
                    &self.linear,
                    &self.ops,
                    &self.stream,
                    &moe.shared_gate_proj,
                    Some(sgf),
                    &x,
                    &mut gate_out,
                    rows,
                    s_inter,
                    h,
                )?;
                dense_proj(
                    &self.linear,
                    &self.ops,
                    &self.stream,
                    &moe.shared_up_proj,
                    Some(suf),
                    &x,
                    &mut up_out,
                    rows,
                    s_inter,
                    h,
                )?;
                self.ops.tiny_gemv_bf16_rows(
                    &self.stream,
                    &moe.shared_expert_gate,
                    &x,
                    &mut scalar_gate_out,
                    rows,
                    1,
                    h,
                )?;
            } else {
                self.linear.gemm_bf16(
                    &self.stream,
                    &mut [
                        Gemm::new(&moe.gate, &x, &mut router_out),
                        Gemm::new(&moe.shared_gate_proj, &x, &mut gate_out),
                        Gemm::new(&moe.shared_up_proj, &x, &mut up_out),
                        Gemm::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                    ],
                    rows,
                )?;
            }
        }

        self.ops.moe_router(
            &self.stream,
            &self.scratch.router_logits.slice(..rows * cfg.num_experts),
            &mut self.scratch.topk_ids,
            &mut self.scratch.topk_weights,
            rows,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.norm_topk_prob,
        )?;
        self.ops.swiglu(
            &self.stream,
            &self.scratch.shared_gate_proj.slice(..rows * s_inter),
            &self.scratch.shared_up_proj.slice(..rows * s_inter),
            &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
            rows * s_inter,
        )?;
        dense_proj(
            &self.linear,
            &self.ops,
            &self.stream,
            &moe.shared_down_proj,
            moe.fp8.as_ref().map(|t| &t.3),
            &self.scratch.shared_act.slice(..rows * s_inter),
            &mut self.scratch.shared_out.slice_mut(..rows * h),
            rows,
            h,
            s_inter,
        )?;
        self.ops.mtp_experts_fp8(
            &self.stream,
            &self.scratch.mixed.slice(..rows * h),
            &self.scratch.topk_ids,
            &self.scratch.topk_weights,
            &moe.gate_q,
            &moe.gate_s,
            &moe.up_q,
            &moe.up_s,
            &moe.down_q,
            &moe.down_s,
            &mut self.scratch.expert_mid,
            &self.scratch.shared_out.slice(..rows * h),
            &self.scratch.shared_gate.slice(..rows),
            &mut self.scratch.block_out.slice_mut(..rows * h),
            rows,
            cfg.num_experts_per_tok,
            cfg.moe_intermediate_size,
            h,
        )?;
        self.ops.hc_inject(
            &self.stream,
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            &self.scratch.block_out.slice(..rows * h),
            &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
            rows,
            h,
            cfg.hc_count,
        )?;

        if save_hyper_out {
            self.stream
                .memcpy_dtod(&self.scratch.hyper.slice(..hc_h), &mut mtp.hyper_out)?;
        }

        // 4. Final MTP HC mixer + shared `lm_head` + greedy argmax.
        if compute_logits {
            Self::run_hc(
                &self.linear,
                &self.ops,
                &self.stream,
                cfg,
                &mtp_w.final_hc,
                &mut self.scratch,
                rows,
            )?;
            let last_start = (rows - 1) * h;
            let last_hidden = self.scratch.mixed.slice(last_start..last_start + h);
            if let Some(lm_fp8) = &self.weights.lm_head_fp8 {
                self.ops.gemv_fp8(
                    &self.stream,
                    &lm_fp8.q,
                    &lm_fp8.scale,
                    &last_hidden,
                    &mut self.scratch.logits,
                    cfg.vocab_size,
                    h,
                )?;
            } else if let Some(lm_head) = &self.weights.lm_head {
                self.linear.gemm_bf16(
                    &self.stream,
                    &mut [Gemm::new(lm_head, &last_hidden, &mut self.scratch.logits)],
                    1,
                )?;
            }
            self.ops.argmax_bf16(
                &self.stream,
                &self.scratch.logits,
                &mut self.scratch.next_token,
                cfg.vocab_size,
            )?;
        }

        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "handles both BF16 and FP8 small-batch paths for hyper-connections inline"
    )]
    fn run_hc(
        linear: &Linear,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        cfg: &Qwen4Config,
        hc: &HyperConnectionWeights,
        scratch: &mut Scratch,
        rows: usize,
    ) -> anyhow::Result<()> {
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let lr = cfg.hc_lowrank;

        ops.rms_norm_1p(
            stream,
            &scratch.hyper.slice(..rows * hc_h),
            &hc.hc_norm,
            &mut scratch.hyper_normed.slice_mut(..rows * hc_h),
            rows * cfg.hc_count,
            h,
            cfg.rms_norm_eps,
        )?;

        let hn = scratch.hyper_normed.slice(..rows * hc_h);
        if rows <= 8
            && let Some((down_fp8, _)) = &hc.fp8
        {
            dense_proj(
                linear,
                ops,
                stream,
                &hc.input_mix_down,
                Some(down_fp8),
                &hn,
                &mut scratch.hc_down.slice_mut(..rows * lr),
                rows,
                lr,
                hc_h,
            )?;
            if let Some(inject) = &hc.block_inject {
                let mut inj_v = scratch.hc_inj_logits.slice_mut(..rows * cfg.hc_count);
                ops.tiny_gemv_bf16_rows(stream, inject, &hn, &mut inj_v, rows, cfg.hc_count, hc_h)?;
                ops.hc_silu_div(
                    stream,
                    &mut scratch.hc_down.slice_mut(..rows * lr),
                    Some(&scratch.hc_inj_logits),
                    Some(&mut scratch.hc_inj_w),
                    rows,
                    lr,
                    cfg.hc_count,
                )?;
            } else {
                ops.hc_silu_div(
                    stream,
                    &mut scratch.hc_down.slice_mut(..rows * lr),
                    None,
                    None,
                    rows,
                    lr,
                    cfg.hc_count,
                )?;
            }
        } else if let Some(inject) = &hc.block_inject {
            let mut down_v = scratch.hc_down.slice_mut(..rows * lr);
            let mut inj_v = scratch.hc_inj_logits.slice_mut(..rows * cfg.hc_count);
            linear.gemm_bf16(
                stream,
                &mut [
                    Gemm::new(&hc.input_mix_down, &hn, &mut down_v),
                    Gemm::new(inject, &hn, &mut inj_v),
                ],
                rows,
            )?;
            ops.hc_silu_div(
                stream,
                &mut scratch.hc_down.slice_mut(..rows * lr),
                Some(&scratch.hc_inj_logits),
                Some(&mut scratch.hc_inj_w),
                rows,
                lr,
                cfg.hc_count,
            )?;
        } else {
            let mut down_v = scratch.hc_down.slice_mut(..rows * lr);
            linear.gemm_bf16(
                stream,
                &mut [Gemm::new(&hc.input_mix_down, &hn, &mut down_v)],
                rows,
            )?;
            ops.hc_silu_div(
                stream,
                &mut scratch.hc_down.slice_mut(..rows * lr),
                None,
                None,
                rows,
                lr,
                cfg.hc_count,
            )?;
        }

        let down_in = scratch.hc_down.slice(..rows * lr);
        let mut up_out = scratch.hc_up.slice_mut(..rows * hc_h);
        dense_proj(
            linear,
            ops,
            stream,
            &hc.input_mix_up,
            hc.fp8.as_ref().map(|(_, u)| u),
            &down_in,
            &mut up_out,
            rows,
            hc_h,
            lr,
        )?;

        ops.hc_mix(
            stream,
            &scratch.hc_up.slice(..rows * hc_h),
            &scratch.hyper_normed.slice(..rows * hc_h),
            &mut scratch.mixed.slice_mut(..rows * h),
            rows,
            h,
            cfg.hc_count,
        )?;
        Ok(())
    }

    /// Read-only target verify forward pass over `rows` (`2..=MAX_QWEN4_VERIFY`) tokens:
    /// leaves live GDN/PLE/QSA-tail states untouched, saves per-token snapshots into `mtp.*_hist`,
    /// saves pre-mixer 4-stream hidden states to `mtp.verify_hyper`, and computes logits + argmax
    /// for every verify row.
    #[expect(
        clippy::too_many_lines,
        reason = "single-pass verify layer sequence keeps CUDA graph capture order explicit"
    )]
    fn forward_verify(&mut self, rows: usize, run_select: bool) -> anyhow::Result<()> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let eps = cfg.rms_norm_eps;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "rope_theta (1e7) fits cleanly in f32"
        )]
        let rope_theta = cfg.rope_parameters.rope_theta as f32;
        let group_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;
        let conv_dim = cfg.linear_conv_dim();
        let v_dim = cfg.linear_value_dim();
        let nv = cfg.linear_num_value_heads;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let s_inter = cfg.shared_expert_intermediate_size;
        let eos_i64 = i64::from(cfg.primary_eos_id());
        let mtp = self
            .mtp
            .as_mut()
            .context("MTP runtime required for verify")?;

        self.ops.embed_repeat(
            &self.stream,
            self.weights.embed.slice(),
            &self.scratch.token_ids.slice(..rows),
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            rows,
            h,
            cfg.hc_count,
        )?;

        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;
        for l in 0..cfg.num_hidden_layers {
            let lw = &self.weights.layers[l];

            if let (Some(ple_w), Some(ple_s), Some(ple_hist)) =
                (&lw.ple, &self.ple_states[l], &mut mtp.ple_conv_hist)
            {
                self.ops.ple_gather_fp8_readonly(
                    &self.stream,
                    ple_w.ngram_table.slice(),
                    ple_w.weight_scale,
                    &self.scratch.token_ids.slice(..rows),
                    &ple_s.token_hist,
                    &ple_w.layer_multipliers,
                    &ple_w.head_vocab_sizes,
                    &ple_w.head_offsets,
                    &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                    rows,
                    cfg.heads_per_ngram,
                    cfg.ple_head_dim(),
                    eos_i64,
                )?;
                let ple_in = self.scratch.ple_embed.slice(..rows * cfg.ple_dim());
                let mut key_out = self.scratch.qkv.slice_mut(..rows * hc_h);
                let mut val_out = self.scratch.ple_val.slice_mut(..rows * h);
                if rows <= 8
                    && let Some((kf, vf)) = &ple_w.fp8
                {
                    dense_proj(
                        &self.linear,
                        &self.ops,
                        &self.stream,
                        &ple_w.key_proj,
                        Some(kf),
                        &ple_in,
                        &mut key_out,
                        rows,
                        hc_h,
                        cfg.ple_dim(),
                    )?;
                    dense_proj(
                        &self.linear,
                        &self.ops,
                        &self.stream,
                        &ple_w.value_proj,
                        Some(vf),
                        &ple_in,
                        &mut val_out,
                        rows,
                        h,
                        cfg.ple_dim(),
                    )?;
                } else {
                    self.linear.gemm_bf16(
                        &self.stream,
                        &mut [
                            Gemm::new(&ple_w.key_proj, &ple_in, &mut key_out),
                            Gemm::new(&ple_w.value_proj, &ple_in, &mut val_out),
                        ],
                        rows,
                    )?;
                }
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.qkv.slice(..rows * hc_h),
                    &ple_w.norm_key,
                    &mut self.scratch.hc_up.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.hyper.slice(..rows * hc_h),
                    &ple_w.norm_query,
                    &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.ple_gate(
                    &self.stream,
                    &self.scratch.hc_up.slice(..rows * hc_h),
                    &self.scratch.hyper_normed.slice(..rows * hc_h),
                    &self.scratch.ple_val.slice(..rows * h),
                    &mut self.scratch.conv_qkv.slice_mut(..rows * hc_h),
                    rows,
                    h,
                    cfg.hc_count,
                )?;
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.conv_qkv.slice(..rows * hc_h),
                    &ple_w.norm_conv,
                    &mut self.scratch.hc_up.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.ple_dilated_conv_add_verify(
                    &self.stream,
                    &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                    &self.scratch.conv_qkv.slice(..rows * hc_h),
                    &self.scratch.hc_up.slice(..rows * hc_h),
                    &ple_w.conv1d,
                    &ple_s.conv,
                    ple_hist,
                    rows,
                    hc_h,
                )?;
            }

            Self::run_hc(
                &self.linear,
                &self.ops,
                &self.stream,
                cfg,
                &lw.attn_hc,
                &mut self.scratch,
                rows,
            )?;

            match (&lw.attn, &mut self.layers[l]) {
                (Qwen4AttnWeights::Linear(gdn), LayerState::Linear(st)) => {
                    let x = self.scratch.mixed.slice(..rows * h);
                    let mut qkv_out = self.scratch.qkv.slice_mut(..rows * conv_dim);
                    let mut z_out = self.scratch.z_or_q.slice_mut(..rows * v_dim);
                    let mut b_out = self.scratch.b_in.slice_mut(..rows * nv);
                    let mut a_out = self.scratch.a_in.slice_mut(..rows * nv);
                    if let Some((qkv_f, z_f, _)) = &gdn.fp8 {
                        dense_proj(
                            &self.linear,
                            &self.ops,
                            &self.stream,
                            &gdn.in_proj_qkv,
                            Some(qkv_f),
                            &x,
                            &mut qkv_out,
                            rows,
                            conv_dim,
                            h,
                        )?;
                        dense_proj(
                            &self.linear,
                            &self.ops,
                            &self.stream,
                            &gdn.in_proj_z,
                            Some(z_f),
                            &x,
                            &mut z_out,
                            rows,
                            v_dim,
                            h,
                        )?;
                        self.ops.tiny_gemv_bf16_rows(
                            &self.stream,
                            &gdn.in_proj_b,
                            &x,
                            &mut b_out,
                            rows,
                            nv,
                            h,
                        )?;
                        self.ops.tiny_gemv_bf16_rows(
                            &self.stream,
                            &gdn.in_proj_a,
                            &x,
                            &mut a_out,
                            rows,
                            nv,
                            h,
                        )?;
                    } else {
                        self.linear.gemm_bf16(
                            &self.stream,
                            &mut [
                                Gemm::new(&gdn.in_proj_qkv, &x, &mut qkv_out),
                                Gemm::new(&gdn.in_proj_z, &x, &mut z_out),
                                Gemm::new(&gdn.in_proj_b, &x, &mut b_out),
                                Gemm::new(&gdn.in_proj_a, &x, &mut a_out),
                            ],
                            rows,
                        )?;
                    }

                    self.ops.gdn_conv1d_silu_verify(
                        &self.stream,
                        &self.scratch.qkv.slice(..rows * conv_dim),
                        &gdn.conv1d,
                        &st.conv,
                        &mut mtp.gdn_conv_hist[gdn_idx],
                        &mut self.scratch.conv_qkv.slice_mut(..rows * conv_dim),
                        rows,
                        conv_dim,
                    )?;
                    self.ops.gdn_recurrence_verify(
                        &self.stream,
                        &self.scratch.conv_qkv.slice(..rows * conv_dim),
                        &self.scratch.b_in.slice(..rows * nv),
                        &self.scratch.a_in.slice(..rows * nv),
                        &gdn.a_log,
                        &gdn.dt_bias,
                        &st.recurrent,
                        &mut mtp.gdn_state_hist[gdn_idx],
                        &mut self.scratch.core_or_gate.slice_mut(..rows * v_dim),
                        rows,
                        cfg.linear_num_key_heads,
                        nv,
                    )?;
                    gdn_idx += 1;

                    self.ops.rms_norm_gated(
                        &self.stream,
                        &self.scratch.core_or_gate.slice(..rows * v_dim),
                        &self.scratch.z_or_q.slice(..rows * v_dim),
                        &gdn.norm,
                        &mut self.scratch.normed_or_attn.slice_mut(..rows * v_dim),
                        rows * nv,
                        eps,
                        cfg.linear_gate_is_sigmoid(),
                    )?;
                    dense_proj(
                        &self.linear,
                        &self.ops,
                        &self.stream,
                        &gdn.out_proj,
                        gdn.fp8.as_ref().map(|t| &t.2),
                        &self.scratch.normed_or_attn.slice(..rows * v_dim),
                        &mut self.scratch.block_out.slice_mut(..rows * h),
                        rows,
                        h,
                        v_dim,
                    )?;
                }
                (Qwen4AttnWeights::Full(qsa), LayerState::Full(st)) => {
                    let x = self.scratch.mixed.slice(..rows * h);
                    let mut qp_out = self.scratch.qkv.slice_mut(..rows * q_dim * 2);
                    let mut kp_out = self.scratch.k_proj.slice_mut(..rows * kv_dim);
                    let mut vp_out = self.scratch.v_proj.slice_mut(..rows * kv_dim);
                    let mut iq_out = self.scratch.idx_qk.slice_mut(..rows * idx_dim);
                    if let Some((qf, kf, vf, _, iqf)) = &qsa.fp8 {
                        dense_proj(
                            &self.linear,
                            &self.ops,
                            &self.stream,
                            &qsa.q_proj,
                            Some(qf),
                            &x,
                            &mut qp_out,
                            rows,
                            q_dim * 2,
                            h,
                        )?;
                        dense_proj(
                            &self.linear,
                            &self.ops,
                            &self.stream,
                            &qsa.k_proj,
                            Some(kf),
                            &x,
                            &mut kp_out,
                            rows,
                            kv_dim,
                            h,
                        )?;
                        dense_proj(
                            &self.linear,
                            &self.ops,
                            &self.stream,
                            &qsa.v_proj,
                            Some(vf),
                            &x,
                            &mut vp_out,
                            rows,
                            kv_dim,
                            h,
                        )?;
                        dense_proj(
                            &self.linear,
                            &self.ops,
                            &self.stream,
                            &qsa.idx_qk_proj,
                            Some(iqf),
                            &x,
                            &mut iq_out,
                            rows,
                            idx_dim,
                            h,
                        )?;
                    } else {
                        self.linear.gemm_bf16(
                            &self.stream,
                            &mut [
                                Gemm::new(&qsa.q_proj, &x, &mut qp_out),
                                Gemm::new(&qsa.k_proj, &x, &mut kp_out),
                                Gemm::new(&qsa.v_proj, &x, &mut vp_out),
                                Gemm::new(&qsa.idx_qk_proj, &x, &mut iq_out),
                            ],
                            rows,
                        )?;
                    }

                    self.ops.qsa_prep_kv(
                        &self.stream,
                        &self.scratch.qkv.slice(..rows * q_dim * 2),
                        &self.scratch.k_proj.slice(..rows * kv_dim),
                        &self.scratch.v_proj.slice(..rows * kv_dim),
                        &qsa.q_norm,
                        &qsa.k_norm,
                        &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                        &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                        &mut st.k_cache,
                        &mut st.v_cache,
                        &self.scratch.pos_dev,
                        rows,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        eps,
                        rope_theta,
                    )?;
                    self.ops.qsa_indexer_verify(
                        &self.stream,
                        &self.scratch.idx_qk.slice(..rows * idx_dim),
                        &qsa.idx_q_norm,
                        &qsa.idx_k_norm,
                        &mut self.scratch.q_idx,
                        &st.idx_tail,
                        &mut mtp.qsa_idx_tail_hist[qsa_idx],
                        &mut st.k_comp_cache,
                        &mut self.scratch.selected_groups,
                        &mut self.scratch.idx_scores,
                        &self.scratch.pos_dev,
                        rows,
                        group_budget,
                        self.scratch.max_groups,
                        eps,
                        rope_theta,
                        run_select,
                    )?;
                    qsa_idx += 1;

                    self.ops.qsa_attention(
                        &self.stream,
                        &self.scratch.z_or_q.slice(..rows * q_dim),
                        &self.scratch.core_or_gate.slice(..rows * q_dim),
                        &st.k_cache,
                        &st.v_cache,
                        &self.scratch.selected_groups,
                        &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
                        &self.scratch.pos_dev,
                        rows,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        group_budget,
                    )?;
                    dense_proj(
                        &self.linear,
                        &self.ops,
                        &self.stream,
                        &qsa.o_proj,
                        qsa.fp8.as_ref().map(|t| &t.3),
                        &self.scratch.normed_or_attn.slice(..rows * q_dim),
                        &mut self.scratch.block_out.slice_mut(..rows * h),
                        rows,
                        h,
                        q_dim,
                    )?;
                }
                _ => unreachable!("layer weight and state types always match"),
            }

            self.ops.hc_inject(
                &self.stream,
                &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                &self.scratch.block_out.slice(..rows * h),
                &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                rows,
                h,
                cfg.hc_count,
            )?;

            Self::run_hc(
                &self.linear,
                &self.ops,
                &self.stream,
                cfg,
                &lw.mlp_hc,
                &mut self.scratch,
                rows,
            )?;

            let moe = &lw.moe;
            {
                let x = self.scratch.mixed.slice(..rows * h);
                let mut router_out = self
                    .scratch
                    .router_logits
                    .slice_mut(..rows * cfg.num_experts);
                let mut gate_out = self.scratch.shared_gate_proj.slice_mut(..rows * s_inter);
                let mut up_out = self.scratch.shared_up_proj.slice_mut(..rows * s_inter);
                let mut scalar_gate_out = self.scratch.shared_gate.slice_mut(..rows);
                if let Some((rf, sgf, suf, _)) = &moe.fp8 {
                    dense_proj(
                        &self.linear,
                        &self.ops,
                        &self.stream,
                        &moe.gate,
                        Some(rf),
                        &x,
                        &mut router_out,
                        rows,
                        cfg.num_experts,
                        h,
                    )?;
                    dense_proj(
                        &self.linear,
                        &self.ops,
                        &self.stream,
                        &moe.shared_gate_proj,
                        Some(sgf),
                        &x,
                        &mut gate_out,
                        rows,
                        s_inter,
                        h,
                    )?;
                    dense_proj(
                        &self.linear,
                        &self.ops,
                        &self.stream,
                        &moe.shared_up_proj,
                        Some(suf),
                        &x,
                        &mut up_out,
                        rows,
                        s_inter,
                        h,
                    )?;
                    self.ops.tiny_gemv_bf16_rows(
                        &self.stream,
                        &moe.shared_expert_gate,
                        &x,
                        &mut scalar_gate_out,
                        rows,
                        1,
                        h,
                    )?;
                } else {
                    self.linear.gemm_bf16(
                        &self.stream,
                        &mut [
                            Gemm::new(&moe.gate, &x, &mut router_out),
                            Gemm::new(&moe.shared_gate_proj, &x, &mut gate_out),
                            Gemm::new(&moe.shared_up_proj, &x, &mut up_out),
                            Gemm::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                        ],
                        rows,
                    )?;
                }
            }

            self.ops.moe_router(
                &self.stream,
                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                &mut self.scratch.topk_ids,
                &mut self.scratch.topk_weights,
                rows,
                cfg.num_experts,
                cfg.num_experts_per_tok,
                cfg.norm_topk_prob,
            )?;
            self.ops.swiglu(
                &self.stream,
                &self.scratch.shared_gate_proj.slice(..rows * s_inter),
                &self.scratch.shared_up_proj.slice(..rows * s_inter),
                &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                rows * s_inter,
            )?;
            dense_proj(
                &self.linear,
                &self.ops,
                &self.stream,
                &moe.shared_down_proj,
                moe.fp8.as_ref().map(|t| &t.3),
                &self.scratch.shared_act.slice(..rows * s_inter),
                &mut self.scratch.shared_out.slice_mut(..rows * h),
                rows,
                h,
                s_inter,
            )?;
            self.ops.experts_nvfp4(
                &self.stream,
                &self.scratch.mixed.slice(..rows * h),
                &self.scratch.topk_ids,
                &self.scratch.topk_weights,
                &moe.gate_w,
                &moe.gate_s,
                &moe.gate_s2,
                &moe.up_w,
                &moe.up_s,
                &moe.up_s2,
                &moe.down_w,
                &moe.down_s,
                &moe.down_s2,
                &mut self.scratch.expert_mid,
                &self.scratch.shared_out.slice(..rows * h),
                &self.scratch.shared_gate.slice(..rows),
                &mut self.scratch.block_out.slice_mut(..rows * h),
                rows,
                cfg.num_experts_per_tok,
                cfg.moe_intermediate_size,
                h,
            )?;
            self.ops.hc_inject(
                &self.stream,
                &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                &self.scratch.block_out.slice(..rows * h),
                &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                rows,
                h,
                cfg.hc_count,
            )?;
        }

        // Save pre-mixer 4-stream hidden states for MTP sync after acceptance.
        self.stream.memcpy_dtod(
            &self.scratch.hyper.slice(..rows * hc_h),
            &mut mtp.verify_hyper.slice_mut(..rows * hc_h),
        )?;

        // Final HC mixer + batched `lm_head` + batched argmax for all `rows`.
        Self::run_hc(
            &self.linear,
            &self.ops,
            &self.stream,
            cfg,
            &self.weights.final_hc,
            &mut self.scratch,
            rows,
        )?;
        let hidden_all = self.scratch.mixed.slice(..rows * h);
        let mut logits_all = mtp.verify_logits.slice_mut(..rows * cfg.vocab_size);
        if let Some(lm_fp8) = &self.weights.lm_head_fp8 {
            self.ops.gemv_fp8_rows(
                &self.stream,
                &lm_fp8.q,
                &lm_fp8.scale,
                &hidden_all,
                &mut logits_all,
                rows,
                cfg.vocab_size,
                h,
            )?;
        } else if let Some(lm_head) = &self.weights.lm_head {
            self.linear.gemm_bf16(
                &self.stream,
                &mut [Gemm::new(lm_head, &hidden_all, &mut logits_all)],
                rows,
            )?;
        }
        self.ops.argmax_bf16_rows(
            &self.stream,
            &mtp.verify_logits.slice(..rows * cfg.vocab_size),
            &mut mtp.verify_preds.slice_mut(..rows),
            rows,
            cfg.vocab_size,
        )?;
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single-pass layer sequence keeps CUDA graph capture order explicit"
    )]
    fn forward_chunk(
        &mut self,
        rows: usize,
        compute_logits: bool,
        run_select: bool,
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let eps = cfg.rms_norm_eps;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "rope_theta (1e7) fits cleanly in f32"
        )]
        let rope_theta = cfg.rope_parameters.rope_theta as f32;
        let group_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;
        let conv_dim = cfg.linear_conv_dim();
        let v_dim = cfg.linear_value_dim();
        let nv = cfg.linear_num_value_heads;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let s_inter = cfg.shared_expert_intermediate_size;
        let eos_i64 = i64::from(cfg.primary_eos_id());

        // 1. Token embedding + 4-stream expansion into `scratch.hyper`.
        self.ops.embed_repeat(
            &self.stream,
            self.weights.embed.slice(),
            &self.scratch.token_ids.slice(..rows),
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            rows,
            h,
            cfg.hc_count,
        )?;

        // 2. 40 decoder layers.
        for l in 0..cfg.num_hidden_layers {
            let lw = &self.weights.layers[l];

            // Optional PLE layer (layer 1).
            if let (Some(ple_w), Some(ple_s)) = (&lw.ple, &mut self.ple_states[l]) {
                self.ops.ple_gather_fp8(
                    &self.stream,
                    ple_w.ngram_table.slice(),
                    ple_w.weight_scale,
                    &self.scratch.token_ids.slice(..rows),
                    &mut ple_s.token_hist,
                    &ple_w.layer_multipliers,
                    &ple_w.head_vocab_sizes,
                    &ple_w.head_offsets,
                    &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                    rows,
                    cfg.heads_per_ngram,
                    cfg.ple_head_dim(),
                    eos_i64,
                )?;

                let ple_in = self.scratch.ple_embed.slice(..rows * cfg.ple_dim());
                let mut key_out = self.scratch.qkv.slice_mut(..rows * hc_h);
                let mut val_out = self.scratch.ple_val.slice_mut(..rows * h);
                if rows <= 8
                    && let Some((kf, vf)) = &ple_w.fp8
                {
                    dense_proj(
                        &self.linear,
                        &self.ops,
                        &self.stream,
                        &ple_w.key_proj,
                        Some(kf),
                        &ple_in,
                        &mut key_out,
                        rows,
                        hc_h,
                        cfg.ple_dim(),
                    )?;
                    dense_proj(
                        &self.linear,
                        &self.ops,
                        &self.stream,
                        &ple_w.value_proj,
                        Some(vf),
                        &ple_in,
                        &mut val_out,
                        rows,
                        h,
                        cfg.ple_dim(),
                    )?;
                } else {
                    self.linear.gemm_bf16(
                        &self.stream,
                        &mut [
                            Gemm::new(&ple_w.key_proj, &ple_in, &mut key_out),
                            Gemm::new(&ple_w.value_proj, &ple_in, &mut val_out),
                        ],
                        rows,
                    )?;
                }

                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.qkv.slice(..rows * hc_h),
                    &ple_w.norm_key,
                    &mut self.scratch.hc_up.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.hyper.slice(..rows * hc_h),
                    &ple_w.norm_query,
                    &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.ple_gate(
                    &self.stream,
                    &self.scratch.hc_up.slice(..rows * hc_h),
                    &self.scratch.hyper_normed.slice(..rows * hc_h),
                    &self.scratch.ple_val.slice(..rows * h),
                    &mut self.scratch.conv_qkv.slice_mut(..rows * hc_h),
                    rows,
                    h,
                    cfg.hc_count,
                )?;
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.conv_qkv.slice(..rows * hc_h),
                    &ple_w.norm_conv,
                    &mut self.scratch.hc_up.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.ple_dilated_conv_add(
                    &self.stream,
                    &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                    &self.scratch.conv_qkv.slice(..rows * hc_h),
                    &self.scratch.hc_up.slice(..rows * hc_h),
                    &ple_w.conv1d,
                    &mut ple_s.conv,
                    rows,
                    hc_h,
                )?;
            }

            // Attention Hyper-Connection pre-mix.
            Self::run_hc(
                &self.linear,
                &self.ops,
                &self.stream,
                cfg,
                &lw.attn_hc,
                &mut self.scratch,
                rows,
            )?;

            // Attention block: Gated DeltaNet or Qwen Sparse Attention.
            match (&lw.attn, &mut self.layers[l]) {
                (Qwen4AttnWeights::Linear(gdn), LayerState::Linear(st)) => {
                    let x = self.scratch.mixed.slice(..rows * h);
                    let mut qkv_out = self.scratch.qkv.slice_mut(..rows * conv_dim);
                    let mut z_out = self.scratch.z_or_q.slice_mut(..rows * v_dim);
                    let mut b_out = self.scratch.b_in.slice_mut(..rows * nv);
                    let mut a_out = self.scratch.a_in.slice_mut(..rows * nv);
                    if rows <= 8
                        && let Some((qkv_f, z_f, _)) = &gdn.fp8
                    {
                        dense_proj(
                            &self.linear,
                            &self.ops,
                            &self.stream,
                            &gdn.in_proj_qkv,
                            Some(qkv_f),
                            &x,
                            &mut qkv_out,
                            rows,
                            conv_dim,
                            h,
                        )?;
                        dense_proj(
                            &self.linear,
                            &self.ops,
                            &self.stream,
                            &gdn.in_proj_z,
                            Some(z_f),
                            &x,
                            &mut z_out,
                            rows,
                            v_dim,
                            h,
                        )?;
                        self.ops.tiny_gemv_bf16_rows(
                            &self.stream,
                            &gdn.in_proj_b,
                            &x,
                            &mut b_out,
                            rows,
                            nv,
                            h,
                        )?;
                        self.ops.tiny_gemv_bf16_rows(
                            &self.stream,
                            &gdn.in_proj_a,
                            &x,
                            &mut a_out,
                            rows,
                            nv,
                            h,
                        )?;
                    } else {
                        self.linear.gemm_bf16(
                            &self.stream,
                            &mut [
                                Gemm::new(&gdn.in_proj_qkv, &x, &mut qkv_out),
                                Gemm::new(&gdn.in_proj_z, &x, &mut z_out),
                                Gemm::new(&gdn.in_proj_b, &x, &mut b_out),
                                Gemm::new(&gdn.in_proj_a, &x, &mut a_out),
                            ],
                            rows,
                        )?;
                    }

                    self.ops.gdn_conv1d_silu(
                        &self.stream,
                        &self.scratch.qkv.slice(..rows * conv_dim),
                        &gdn.conv1d,
                        &mut st.conv,
                        &mut self.scratch.conv_qkv.slice_mut(..rows * conv_dim),
                        rows,
                        conv_dim,
                    )?;
                    self.ops.gdn_recurrence(
                        &self.stream,
                        &self.scratch.conv_qkv.slice(..rows * conv_dim),
                        &self.scratch.b_in.slice(..rows * nv),
                        &self.scratch.a_in.slice(..rows * nv),
                        &gdn.a_log,
                        &gdn.dt_bias,
                        &mut st.recurrent,
                        &mut self.scratch.core_or_gate.slice_mut(..rows * v_dim),
                        rows,
                        cfg.linear_num_key_heads,
                        nv,
                    )?;
                    self.ops.rms_norm_gated(
                        &self.stream,
                        &self.scratch.core_or_gate.slice(..rows * v_dim),
                        &self.scratch.z_or_q.slice(..rows * v_dim),
                        &gdn.norm,
                        &mut self.scratch.normed_or_attn.slice_mut(..rows * v_dim),
                        rows * nv,
                        eps,
                        cfg.linear_gate_is_sigmoid(),
                    )?;
                    dense_proj(
                        &self.linear,
                        &self.ops,
                        &self.stream,
                        &gdn.out_proj,
                        gdn.fp8.as_ref().map(|t| &t.2),
                        &self.scratch.normed_or_attn.slice(..rows * v_dim),
                        &mut self.scratch.block_out.slice_mut(..rows * h),
                        rows,
                        h,
                        v_dim,
                    )?;
                }
                (Qwen4AttnWeights::Full(qsa), LayerState::Full(st)) => {
                    let x = self.scratch.mixed.slice(..rows * h);
                    let mut qp_out = self.scratch.qkv.slice_mut(..rows * q_dim * 2);
                    let mut kp_out = self.scratch.k_proj.slice_mut(..rows * kv_dim);
                    let mut vp_out = self.scratch.v_proj.slice_mut(..rows * kv_dim);
                    let mut iq_out = self.scratch.idx_qk.slice_mut(..rows * idx_dim);
                    if rows <= 8
                        && let Some((qf, kf, vf, _, iqf)) = &qsa.fp8
                    {
                        dense_proj(
                            &self.linear,
                            &self.ops,
                            &self.stream,
                            &qsa.q_proj,
                            Some(qf),
                            &x,
                            &mut qp_out,
                            rows,
                            q_dim * 2,
                            h,
                        )?;
                        dense_proj(
                            &self.linear,
                            &self.ops,
                            &self.stream,
                            &qsa.k_proj,
                            Some(kf),
                            &x,
                            &mut kp_out,
                            rows,
                            kv_dim,
                            h,
                        )?;
                        dense_proj(
                            &self.linear,
                            &self.ops,
                            &self.stream,
                            &qsa.v_proj,
                            Some(vf),
                            &x,
                            &mut vp_out,
                            rows,
                            kv_dim,
                            h,
                        )?;
                        dense_proj(
                            &self.linear,
                            &self.ops,
                            &self.stream,
                            &qsa.idx_qk_proj,
                            Some(iqf),
                            &x,
                            &mut iq_out,
                            rows,
                            idx_dim,
                            h,
                        )?;
                    } else {
                        self.linear.gemm_bf16(
                            &self.stream,
                            &mut [
                                Gemm::new(&qsa.q_proj, &x, &mut qp_out),
                                Gemm::new(&qsa.k_proj, &x, &mut kp_out),
                                Gemm::new(&qsa.v_proj, &x, &mut vp_out),
                                Gemm::new(&qsa.idx_qk_proj, &x, &mut iq_out),
                            ],
                            rows,
                        )?;
                    }

                    self.ops.qsa_prep_kv(
                        &self.stream,
                        &self.scratch.qkv.slice(..rows * q_dim * 2),
                        &self.scratch.k_proj.slice(..rows * kv_dim),
                        &self.scratch.v_proj.slice(..rows * kv_dim),
                        &qsa.q_norm,
                        &qsa.k_norm,
                        &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                        &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                        &mut st.k_cache,
                        &mut st.v_cache,
                        &self.scratch.pos_dev,
                        rows,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        eps,
                        rope_theta,
                    )?;
                    self.ops.qsa_indexer(
                        &self.stream,
                        &self.scratch.idx_qk.slice(..rows * idx_dim),
                        &qsa.idx_q_norm,
                        &qsa.idx_k_norm,
                        &mut self.scratch.q_idx,
                        &mut st.idx_tail,
                        &mut st.k_comp_cache,
                        &mut self.scratch.selected_groups,
                        &mut self.scratch.idx_scores,
                        &self.scratch.pos_dev,
                        rows,
                        group_budget,
                        self.scratch.max_groups,
                        eps,
                        rope_theta,
                        run_select,
                    )?;
                    self.ops.qsa_attention(
                        &self.stream,
                        &self.scratch.z_or_q.slice(..rows * q_dim),
                        &self.scratch.core_or_gate.slice(..rows * q_dim),
                        &st.k_cache,
                        &st.v_cache,
                        &self.scratch.selected_groups,
                        &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
                        &self.scratch.pos_dev,
                        rows,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        group_budget,
                    )?;
                    dense_proj(
                        &self.linear,
                        &self.ops,
                        &self.stream,
                        &qsa.o_proj,
                        qsa.fp8.as_ref().map(|t| &t.3),
                        &self.scratch.normed_or_attn.slice(..rows * q_dim),
                        &mut self.scratch.block_out.slice_mut(..rows * h),
                        rows,
                        h,
                        q_dim,
                    )?;
                }
                _ => unreachable!("layer weight and state types always match"),
            }

            // Attention Hyper-Connection residual injection.
            self.ops.hc_inject(
                &self.stream,
                &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                &self.scratch.block_out.slice(..rows * h),
                &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                rows,
                h,
                cfg.hc_count,
            )?;

            // MLP Hyper-Connection pre-mix.
            Self::run_hc(
                &self.linear,
                &self.ops,
                &self.stream,
                cfg,
                &lw.mlp_hc,
                &mut self.scratch,
                rows,
            )?;

            // MoE: router + shared expert + NVFP4 routed experts.
            let moe = &lw.moe;
            {
                let x = self.scratch.mixed.slice(..rows * h);
                let mut router_out = self
                    .scratch
                    .router_logits
                    .slice_mut(..rows * cfg.num_experts);
                let mut gate_out = self.scratch.shared_gate_proj.slice_mut(..rows * s_inter);
                let mut up_out = self.scratch.shared_up_proj.slice_mut(..rows * s_inter);
                let mut scalar_gate_out = self.scratch.shared_gate.slice_mut(..rows);
                if rows <= 8
                    && let Some((rf, sgf, suf, _)) = &moe.fp8
                {
                    dense_proj(
                        &self.linear,
                        &self.ops,
                        &self.stream,
                        &moe.gate,
                        Some(rf),
                        &x,
                        &mut router_out,
                        rows,
                        cfg.num_experts,
                        h,
                    )?;
                    dense_proj(
                        &self.linear,
                        &self.ops,
                        &self.stream,
                        &moe.shared_gate_proj,
                        Some(sgf),
                        &x,
                        &mut gate_out,
                        rows,
                        s_inter,
                        h,
                    )?;
                    dense_proj(
                        &self.linear,
                        &self.ops,
                        &self.stream,
                        &moe.shared_up_proj,
                        Some(suf),
                        &x,
                        &mut up_out,
                        rows,
                        s_inter,
                        h,
                    )?;
                    self.ops.tiny_gemv_bf16_rows(
                        &self.stream,
                        &moe.shared_expert_gate,
                        &x,
                        &mut scalar_gate_out,
                        rows,
                        1,
                        h,
                    )?;
                } else {
                    self.linear.gemm_bf16(
                        &self.stream,
                        &mut [
                            Gemm::new(&moe.gate, &x, &mut router_out),
                            Gemm::new(&moe.shared_gate_proj, &x, &mut gate_out),
                            Gemm::new(&moe.shared_up_proj, &x, &mut up_out),
                            Gemm::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                        ],
                        rows,
                    )?;
                }
            }

            self.ops.moe_router(
                &self.stream,
                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                &mut self.scratch.topk_ids,
                &mut self.scratch.topk_weights,
                rows,
                cfg.num_experts,
                cfg.num_experts_per_tok,
                cfg.norm_topk_prob,
            )?;
            self.ops.swiglu(
                &self.stream,
                &self.scratch.shared_gate_proj.slice(..rows * s_inter),
                &self.scratch.shared_up_proj.slice(..rows * s_inter),
                &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                rows * s_inter,
            )?;
            dense_proj(
                &self.linear,
                &self.ops,
                &self.stream,
                &moe.shared_down_proj,
                moe.fp8.as_ref().map(|t| &t.3),
                &self.scratch.shared_act.slice(..rows * s_inter),
                &mut self.scratch.shared_out.slice_mut(..rows * h),
                rows,
                h,
                s_inter,
            )?;
            self.ops.experts_nvfp4(
                &self.stream,
                &self.scratch.mixed.slice(..rows * h),
                &self.scratch.topk_ids,
                &self.scratch.topk_weights,
                &moe.gate_w,
                &moe.gate_s,
                &moe.gate_s2,
                &moe.up_w,
                &moe.up_s,
                &moe.up_s2,
                &moe.down_w,
                &moe.down_s,
                &moe.down_s2,
                &mut self.scratch.expert_mid,
                &self.scratch.shared_out.slice(..rows * h),
                &self.scratch.shared_gate.slice(..rows),
                &mut self.scratch.block_out.slice_mut(..rows * h),
                rows,
                cfg.num_experts_per_tok,
                cfg.moe_intermediate_size,
                h,
            )?;

            // MLP Hyper-Connection residual injection.
            self.ops.hc_inject(
                &self.stream,
                &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                &self.scratch.block_out.slice(..rows * h),
                &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                rows,
                h,
                cfg.hc_count,
            )?;
        }

        // 3. Final hyper-connection mixer + LM head on the last row when requested.
        if compute_logits {
            Self::run_hc(
                &self.linear,
                &self.ops,
                &self.stream,
                cfg,
                &self.weights.final_hc,
                &mut self.scratch,
                rows,
            )?;
            let last_start = (rows - 1) * h;
            let last_hidden = self.scratch.mixed.slice(last_start..last_start + h);
            if let Some(lm_fp8) = &self.weights.lm_head_fp8 {
                self.ops.gemv_fp8(
                    &self.stream,
                    &lm_fp8.q,
                    &lm_fp8.scale,
                    &last_hidden,
                    &mut self.scratch.logits,
                    cfg.vocab_size,
                    h,
                )?;
            } else if let Some(lm_head) = &self.weights.lm_head {
                self.linear.gemm_bf16(
                    &self.stream,
                    &mut [Gemm::new(lm_head, &last_hidden, &mut self.scratch.logits)],
                    1,
                )?;
            }
            self.ops.argmax_bf16(
                &self.stream,
                &self.scratch.logits,
                &mut self.scratch.next_token,
                cfg.vocab_size,
            )?;
        }

        // Advance device position counter.
        self.ops.add_i32(
            &self.stream,
            &mut self.scratch.pos_dev,
            i32::try_from(rows)?,
        )?;
        Ok(())
    }
}
