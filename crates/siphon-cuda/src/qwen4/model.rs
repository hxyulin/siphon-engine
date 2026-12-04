//! Single-stream prefill and CUDA-graph decode runner for Qwen 4 MoE (`qwen4_moe`).

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{CudaSlice, CudaStream};
use half::bf16;
use siphon::Qwen4Config;

use crate::{
    Gpu,
    gpu::{Cubins, GraphCache, capture_graph},
    ops::{
        linear::{Gemm, Linear},
        qwen4::Qwen4Ops,
        sample::{Sample, SampleBuffers, Sampling},
    },
    qwen4::weights::{HyperConnectionWeights, Qwen4AttnWeights, Qwen4Weights},
};

/// Default chunk size for Qwen 4 prompt prefill.
pub const DEFAULT_QWEN4_CHUNK: usize = 256;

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

/// Single-stream Qwen 4 MoE inference model on CUDA.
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
    scratch: Scratch,
    capacity: usize,
    pos: usize,
    decode_graphs: GraphCache<bool>,
}

impl std::fmt::Debug for Qwen4Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Model")
            .field("capacity", &self.capacity)
            .field("pos", &self.pos)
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
        let sample_bufs = SampleBuffers::new(&stream, 1)?;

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

        let max_chunk = DEFAULT_QWEN4_CHUNK.min(capacity);
        let scratch = Scratch::new(&stream, &config, max_chunk, max_groups)?;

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
            scratch,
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

    /// Resets all recurrent, conv, PLE, and KV states back to position 0.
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
        self.pos = 0;
        Ok(())
    }

    /// Prefills `tokens` in chunks and returns the greedy next token ID for the last position.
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
        let total_chunks = tokens.len().div_ceil(chunk);
        for (ci, slice) in tokens.chunks(chunk).enumerate() {
            let is_last = ci + 1 == total_chunks;
            let mut tok_view = self.scratch.token_ids.slice_mut(..slice.len());
            self.stream.memcpy_htod(slice, &mut tok_view)?;
            let pos_i32 = i32::try_from(self.pos)?;
            self.stream
                .memcpy_htod(&[pos_i32], &mut self.scratch.pos_dev)?;
            let run_select = (self.pos + slice.len()) > self.config.indexer_budget;
            self.forward_chunk(slice.len(), is_last, run_select)?;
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
        self.draw_from_logits(sampling)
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
        self.draw_from_logits(sampling)
    }

    fn draw_from_logits(&mut self, sampling: Sampling) -> anyhow::Result<u32> {
        let pos = self.pos.saturating_sub(1);
        self.sample_bufs.upload(&self.stream, &[(sampling, pos)])?;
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

        self.pos += 1;
        let mut out = [0u32; 1];
        self.stream
            .memcpy_dtoh(&self.scratch.next_token, &mut out)?;
        self.stream.synchronize()?;
        Ok(out[0])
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

    #[expect(
        clippy::too_many_lines,
        reason = "handles both BF16 and FP8 decode paths for hyper-connections inline"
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
        if rows == 1
            && let Some((down_fp8, _)) = &hc.fp8
        {
            ops.gemv_fp8(
                stream,
                &down_fp8.q,
                &down_fp8.scale,
                &hn,
                &mut scratch.hc_down.slice_mut(..lr),
                lr,
                hc_h,
            )?;
            if let Some(inject) = &hc.block_inject {
                let mut inj_v = scratch.hc_inj_logits.slice_mut(..cfg.hc_count);
                linear.gemm_bf16(stream, &mut [Gemm::new(inject, &hn, &mut inj_v)], 1)?;
                ops.hc_silu_div(
                    stream,
                    &mut scratch.hc_down.slice_mut(..lr),
                    Some(&scratch.hc_inj_logits),
                    Some(&mut scratch.hc_inj_w),
                    1,
                    lr,
                    cfg.hc_count,
                )?;
            } else {
                ops.hc_silu_div(
                    stream,
                    &mut scratch.hc_down.slice_mut(..lr),
                    None,
                    None,
                    1,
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
        if rows == 1
            && let Some((_, up_fp8)) = &hc.fp8
        {
            ops.gemv_fp8(
                stream,
                &up_fp8.q,
                &up_fp8.scale,
                &down_in,
                &mut up_out,
                hc_h,
                lr,
            )?;
        } else {
            linear.gemm_bf16(
                stream,
                &mut [Gemm::new(&hc.input_mix_up, &down_in, &mut up_out)],
                rows,
            )?;
        }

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
                self.linear.gemm_bf16(
                    &self.stream,
                    &mut [
                        Gemm::new(&ple_w.key_proj, &ple_in, &mut key_out),
                        Gemm::new(&ple_w.value_proj, &ple_in, &mut val_out),
                    ],
                    rows,
                )?;

                // Norm key into `hc_up`, norm query (`hyper`) into `hyper_normed`.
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
                // `gated_value` -> `conv_qkv`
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
                // `gated_value_normed` -> `hc_up`
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.conv_qkv.slice(..rows * hc_h),
                    &ple_w.norm_conv,
                    &mut self.scratch.hc_up.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                // `hyper += gated_value + silu(dilated_conv(gated_value_normed))`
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
                    if rows == 1
                        && let Some((qkv_f, z_f, _)) = &gdn.fp8
                    {
                        self.ops.gemv_fp8(
                            &self.stream,
                            &qkv_f.q,
                            &qkv_f.scale,
                            &x,
                            &mut qkv_out,
                            conv_dim,
                            h,
                        )?;
                        self.ops.gemv_fp8(
                            &self.stream,
                            &z_f.q,
                            &z_f.scale,
                            &x,
                            &mut z_out,
                            v_dim,
                            h,
                        )?;
                        self.linear.gemm_bf16(
                            &self.stream,
                            &mut [
                                Gemm::new(&gdn.in_proj_b, &x, &mut b_out),
                                Gemm::new(&gdn.in_proj_a, &x, &mut a_out),
                            ],
                            1,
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

                    let norm_in = self.scratch.normed_or_attn.slice(..rows * v_dim);
                    let mut blk_out = self.scratch.block_out.slice_mut(..rows * h);
                    if rows == 1
                        && let Some((_, _, o_f)) = &gdn.fp8
                    {
                        self.ops.gemv_fp8(
                            &self.stream,
                            &o_f.q,
                            &o_f.scale,
                            &norm_in,
                            &mut blk_out,
                            h,
                            v_dim,
                        )?;
                    } else {
                        self.linear.gemm_bf16(
                            &self.stream,
                            &mut [Gemm::new(&gdn.out_proj, &norm_in, &mut blk_out)],
                            rows,
                        )?;
                    }
                }
                (Qwen4AttnWeights::Full(qsa), LayerState::Full(st)) => {
                    let x = self.scratch.mixed.slice(..rows * h);
                    let mut qp_out = self.scratch.qkv.slice_mut(..rows * q_dim * 2);
                    let mut kp_out = self.scratch.k_proj.slice_mut(..rows * kv_dim);
                    let mut vp_out = self.scratch.v_proj.slice_mut(..rows * kv_dim);
                    let mut iq_out = self.scratch.idx_qk.slice_mut(..rows * idx_dim);
                    if rows == 1
                        && let Some((qf, kf, vf, _, iqf)) = &qsa.fp8
                    {
                        self.ops.gemv_fp8(
                            &self.stream,
                            &qf.q,
                            &qf.scale,
                            &x,
                            &mut qp_out,
                            q_dim * 2,
                            h,
                        )?;
                        self.ops.gemv_fp8(
                            &self.stream,
                            &kf.q,
                            &kf.scale,
                            &x,
                            &mut kp_out,
                            kv_dim,
                            h,
                        )?;
                        self.ops.gemv_fp8(
                            &self.stream,
                            &vf.q,
                            &vf.scale,
                            &x,
                            &mut vp_out,
                            kv_dim,
                            h,
                        )?;
                        self.ops.gemv_fp8(
                            &self.stream,
                            &iqf.q,
                            &iqf.scale,
                            &x,
                            &mut iq_out,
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

                    let attn_in = self.scratch.normed_or_attn.slice(..rows * q_dim);
                    let mut blk_out = self.scratch.block_out.slice_mut(..rows * h);
                    if rows == 1
                        && let Some((_, _, _, of, _)) = &qsa.fp8
                    {
                        self.ops.gemv_fp8(
                            &self.stream,
                            &of.q,
                            &of.scale,
                            &attn_in,
                            &mut blk_out,
                            h,
                            q_dim,
                        )?;
                    } else {
                        self.linear.gemm_bf16(
                            &self.stream,
                            &mut [Gemm::new(&qsa.o_proj, &attn_in, &mut blk_out)],
                            rows,
                        )?;
                    }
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
                if rows == 1
                    && let Some((rf, sgf, suf, _)) = &moe.fp8
                {
                    self.ops.gemv_fp8(
                        &self.stream,
                        &rf.q,
                        &rf.scale,
                        &x,
                        &mut router_out,
                        cfg.num_experts,
                        h,
                    )?;
                    self.ops.gemv_fp8(
                        &self.stream,
                        &sgf.q,
                        &sgf.scale,
                        &x,
                        &mut gate_out,
                        s_inter,
                        h,
                    )?;
                    self.ops.gemv_fp8(
                        &self.stream,
                        &suf.q,
                        &suf.scale,
                        &x,
                        &mut up_out,
                        s_inter,
                        h,
                    )?;
                    self.linear.gemm_bf16(
                        &self.stream,
                        &mut [Gemm::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out)],
                        1,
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

            {
                let sa = self.scratch.shared_act.slice(..rows * s_inter);
                let mut so = self.scratch.shared_out.slice_mut(..rows * h);
                if rows == 1
                    && let Some((_, _, _, sdf)) = &moe.fp8
                {
                    self.ops.gemv_fp8(
                        &self.stream,
                        &sdf.q,
                        &sdf.scale,
                        &sa,
                        &mut so,
                        h,
                        s_inter,
                    )?;
                } else {
                    self.linear.gemm_bf16(
                        &self.stream,
                        &mut [Gemm::new(&moe.shared_down_proj, &sa, &mut so)],
                        rows,
                    )?;
                }
            }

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
