//! Multi-device and multi-machine pipeline-parallel decoder backend ([`PipelineDecoderBackend`])
//! and engine ([`PipelineDecoderEngine`]).
//!
//! Chains `N >= 1` contiguous [`StageRange`] workers behind any [`StageTransport`] implementation
//! (in-process [`LocalChannelTransport`] for same-node multi-GPU or [`TcpStageTransport`] for
//! multi-machine LAN clusters) while presenting the exact same [`DecoderBackend`] and
//! [`siphon::BatchModel`] API as single-device backends.

use std::sync::Arc;

use anyhow::{Context as _, Result, bail, ensure};
use siphon::{DecoderArchSpec, DecoderKvMode};

use crate::{
    decoder_engine::{
        DEFAULT_DECODER_PREFILL_CHUNK, DecoderBackend, DecoderKvAddressing, GenericDecoderEngine,
        StageRange,
        transport::{
            ActivationWireFormat, LocalChannelTransport, OwnedKvAddressing, StageForwardInput,
            StageForwardOutput, StageHandshake, StageTransport,
        },
    },
    kv_pool::SwaPrefixSnapshot,
};

/// Pipeline-parallel [`DecoderBackend`] coordinating `N` sequential [`StageTransport`] workers.
pub struct PipelineDecoderBackend {
    spec: DecoderArchSpec,
    stages: Vec<Box<dyn StageTransport>>,
    wire_fmt: ActivationWireFormat,
    total_weight_bytes: usize,
    max_batch_limit: usize,
    kv_mode: DecoderKvMode,
    has_any_snapshots: bool,
    next_snap_id: u64,
    last_logits: Vec<f32>,
    last_argmax: Vec<u32>,
}

/// Complete pipeline-parallel decoder runtime with shared global KV pooling, multi-turn prefix
/// snapshot coordination across workers, chunked prefill, and `BatchModel` continuous batching.
pub type PipelineDecoderEngine = GenericDecoderEngine<PipelineDecoderBackend>;

impl PipelineDecoderBackend {
    /// Validates and wraps an ordered list of contiguous stage transports covering
    /// `0..spec.layers.len()`.
    pub fn from_stages(
        spec: DecoderArchSpec,
        stages: Vec<Box<dyn StageTransport>>,
        wire_fmt: ActivationWireFormat,
    ) -> Result<Self> {
        spec.validate()?;
        ensure!(
            !stages.is_empty(),
            "PipelineDecoderBackend requires at least 1 stage"
        );
        let total_layers = spec.layers.len();
        let last_idx = stages.len() - 1;
        let mut expected_start = 0usize;
        let mut total_weight_bytes = 0usize;
        let mut max_batch_limit = usize::MAX;
        let mut any_nvfp4_kv = false;
        let mut has_any_snapshots = false;

        for (i, stage) in stages.iter().enumerate() {
            let hs = stage.handshake();
            hs.stage.validate()?;
            ensure!(
                hs.stage.total_layers == total_layers,
                "stage {i} total_layers ({}) != spec layers ({total_layers})",
                hs.stage.total_layers
            );
            ensure!(
                hs.arch_name == spec.arch_name,
                "stage {i} arch_name `{}` != spec `{}`",
                hs.arch_name,
                spec.arch_name
            );
            ensure!(
                hs.hidden == spec.hidden,
                "stage {i} hidden ({}) != spec ({})",
                hs.hidden,
                spec.hidden
            );
            ensure!(
                hs.vocab == spec.vocab,
                "stage {i} vocab ({}) != spec ({})",
                hs.vocab,
                spec.vocab
            );
            ensure!(
                hs.stage.start_layer == expected_start,
                "stage {i} start_layer ({}) is not contiguous with expected {expected_start}",
                hs.stage.start_layer
            );
            ensure!(
                hs.stage.has_embed == (i == 0),
                "stage {i} has_embed={} (must be true only for stage 0)",
                hs.stage.has_embed
            );
            ensure!(
                hs.stage.has_lm_head == (i == last_idx),
                "stage {i} has_lm_head={} (must be true only for tail stage {last_idx})",
                hs.stage.has_lm_head
            );
            expected_start = hs.stage.end_layer;
            total_weight_bytes = total_weight_bytes.saturating_add(hs.total_weight_bytes);
            max_batch_limit = max_batch_limit.min(hs.max_batch_limit.max(1));
            if hs.kv_mode == DecoderKvMode::Nvfp4 {
                any_nvfp4_kv = true;
            }
            if hs.has_snapshots {
                has_any_snapshots = true;
            }
        }
        ensure!(
            expected_start == total_layers,
            "pipeline stages end at layer {expected_start}, expected {total_layers}"
        );

        Ok(Self {
            spec,
            stages,
            wire_fmt,
            total_weight_bytes,
            max_batch_limit,
            kv_mode: if any_nvfp4_kv {
                DecoderKvMode::Nvfp4
            } else {
                DecoderKvMode::Bf16
            },
            has_any_snapshots,
            next_snap_id: 1,
            last_logits: Vec::new(),
            last_argmax: Vec::new(),
        })
    }

    /// Number of pipeline stages.
    #[inline]
    #[must_use]
    pub fn num_stages(&self) -> usize {
        self.stages.len()
    }

    /// Inter-stage activation wire encoding format.
    #[inline]
    #[must_use]
    pub const fn wire_format(&self) -> ActivationWireFormat {
        self.wire_fmt
    }

    /// Handshake metadata for each stage in pipeline order.
    #[must_use]
    pub fn stage_handshakes(&self) -> Vec<&StageHandshake> {
        self.stages.iter().map(|s| s.handshake()).collect()
    }
}

impl Drop for PipelineDecoderBackend {
    fn drop(&mut self) {
        for stage in &mut self.stages {
            let _ = stage.shutdown();
        }
    }
}

impl DecoderBackend for PipelineDecoderBackend {
    type VisionSpan = ();

    fn backend_name(&self) -> &'static str {
        "generic_decoder_pipeline"
    }

    fn device_name(&self) -> String {
        let parts: Vec<String> = self
            .stages
            .iter()
            .map(|s| {
                let hs = s.handshake();
                format!(
                    "{}[{}..{}]",
                    hs.device_name, hs.stage.start_layer, hs.stage.end_layer
                )
            })
            .collect();
        format!("Pipeline({})", parts.join(" -> "))
    }

    fn arch_spec(&self) -> &DecoderArchSpec {
        &self.spec
    }

    fn total_weight_bytes(&self) -> usize {
        self.total_weight_bytes
    }

    fn max_batch_limit(&self) -> usize {
        self.max_batch_limit
    }

    fn kv_mode(&self) -> DecoderKvMode {
        self.kv_mode
    }

    fn stage_range(&self) -> StageRange {
        StageRange::full(self.spec.layers.len())
    }

    fn has_remote_snapshots(&self) -> bool {
        self.has_any_snapshots
    }

    fn on_slot_reset(&mut self, slot: usize) {
        for stage in &mut self.stages {
            let _ = stage.reset_slot(slot);
        }
    }

    fn on_snapshot_evicted(&mut self, slot: usize, snap_id: u64) {
        if snap_id == 0 || !self.has_any_snapshots {
            return;
        }
        for stage in &mut self.stages {
            if stage.handshake().has_snapshots {
                let _ = stage.evict_snapshot(slot, snap_id);
            }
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
        let n_toks = tokens.len();
        let owned_kv = OwnedKvAddressing::from_borrowed(kv_mode);
        let n_stages = self.stages.len();
        let mut cur_input = StageForwardInput::Tokens(tokens.to_vec());

        for (idx, stage) in self.stages.iter_mut().enumerate() {
            let is_last = idx + 1 == n_stages;
            let out = stage
                .forward_chunk(
                    cur_input,
                    n_toks,
                    &owned_kv,
                    compute_logits && is_last,
                    all_rows_logits,
                    run_argmax && is_last,
                    self.wire_fmt,
                )
                .with_context(|| format!("pipeline stage {idx} forward_chunk failed"))?;

            if is_last {
                match out {
                    StageForwardOutput::LogitsF32(logits) => {
                        self.last_logits = logits;
                        self.last_argmax.clear();
                    }
                    StageForwardOutput::ArgmaxU32(ids) => {
                        self.last_argmax = ids;
                        self.last_logits.clear();
                    }
                    StageForwardOutput::Done => {}
                    StageForwardOutput::Hidden { .. } => {
                        bail!("tail pipeline stage {idx} returned Hidden instead of logits/argmax")
                    }
                }
                return Ok(());
            }

            match out {
                StageForwardOutput::Hidden { format, data } => {
                    cur_input = StageForwardInput::Hidden { format, data };
                }
                other => {
                    bail!(
                        "intermediate pipeline stage {idx} returned {other:?} instead of Hidden activations"
                    )
                }
            }
        }
        Ok(())
    }

    fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
        let need = rows * self.spec.vocab;
        ensure!(
            self.last_logits.len() >= need,
            "pipeline cached logits len {} < requested {need}",
            self.last_logits.len()
        );
        Ok(self.last_logits[..need].to_vec())
    }

    fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
        ensure!(
            self.last_argmax.len() >= rows,
            "pipeline cached argmax len {} < requested {rows}",
            self.last_argmax.len()
        );
        Ok(self.last_argmax[..rows].to_vec())
    }

    fn read_argmax_one(&self) -> Result<u32> {
        self.last_argmax
            .first()
            .copied()
            .context("pipeline cached argmax is empty")
    }

    fn copy_swa_snapshot_to_host(
        &mut self,
        slot: usize,
        snap: &mut SwaPrefixSnapshot,
    ) -> Result<()> {
        if !self.has_any_snapshots {
            return Ok(());
        }
        let snap_id = self.next_snap_id;
        self.next_snap_id = self.next_snap_id.wrapping_add(1).max(1);
        for (idx, stage) in self.stages.iter_mut().enumerate() {
            if stage.handshake().has_snapshots {
                stage
                    .save_snapshot(slot, snap_id)
                    .with_context(|| format!("saving remote snapshot on pipeline stage {idx}"))?;
            }
        }
        snap.remote_snap_id = snap_id;
        Ok(())
    }

    fn restore_swa_snapshot_from_host(
        &mut self,
        slot: usize,
        snap: &SwaPrefixSnapshot,
    ) -> Result<()> {
        if !self.has_any_snapshots {
            return Ok(());
        }
        ensure!(
            snap.remote_snap_id != 0,
            "cannot restore pipeline prefix snapshot with remote_snap_id == 0"
        );
        for (idx, stage) in self.stages.iter_mut().enumerate() {
            if stage.handshake().has_snapshots {
                stage
                    .restore_snapshot(slot, snap.remote_snap_id)
                    .with_context(|| {
                        format!(
                            "restoring remote snapshot {} on pipeline stage {idx}",
                            snap.remote_snap_id
                        )
                    })?;
            }
        }
        Ok(())
    }
}

impl PipelineDecoderEngine {
    /// Wraps pre-connected [`StageTransport`] workers (local channels, TCP sockets, or a mix)
    /// into a ready-to-run [`PipelineDecoderEngine`].
    pub fn from_stages(
        spec: DecoderArchSpec,
        stages: Vec<Box<dyn StageTransport>>,
        wire_fmt: ActivationWireFormat,
        capacity: usize,
        max_batch: usize,
    ) -> Result<Self> {
        let backend = PipelineDecoderBackend::from_stages(spec, stages, wire_fmt)?;
        Self::from_backend(backend, capacity, max_batch, DEFAULT_DECODER_PREFILL_CHUNK)
    }

    /// Concurrently spawns one local worker thread per `(stage_range, device_ordinal)` pair using
    /// `loader`, waits for all stages to load weights in parallel, and constructs a ready-to-run
    /// [`PipelineDecoderEngine`].
    pub fn load_local_multi_device<B, F>(
        spec: DecoderArchSpec,
        stage_ranges: &[StageRange],
        device_ordinals: &[usize],
        wire_fmt: ActivationWireFormat,
        capacity: usize,
        max_batch: usize,
        loader: F,
    ) -> Result<Self>
    where
        B: DecoderBackend + 'static,
        F: Fn(StageRange, usize) -> Result<B> + Send + Sync + 'static,
    {
        ensure!(
            !stage_ranges.is_empty(),
            "load_local_multi_device requires at least one stage"
        );
        ensure!(
            stage_ranges.len() == device_ordinals.len(),
            "stage_ranges len ({}) != device_ordinals len ({})",
            stage_ranges.len(),
            device_ordinals.len()
        );

        let loader = Arc::new(loader);
        let mut pending = Vec::with_capacity(stage_ranges.len());
        for (idx, (&stage, &dev_ord)) in stage_ranges.iter().zip(device_ordinals.iter()).enumerate()
        {
            let loader_clone = Arc::clone(&loader);
            let name = format!("stage{idx}-dev{dev_ord}");
            pending.push(LocalChannelTransport::spawn_async(
                name,
                move || loader_clone(stage, dev_ord),
                wire_fmt,
            )?);
        }

        let mut stages: Vec<Box<dyn StageTransport>> = Vec::with_capacity(pending.len());
        for p in pending {
            stages.push(Box::new(p.wait_ready()?));
        }

        Self::from_stages(spec, stages, wire_fmt, capacity, max_batch)
    }
}

#[cfg(test)]
mod tests {
    use std::{net::TcpListener, path::Path, thread};

    use laminar_runtime::cpu_rust::f32_to_bf16;
    use safetensors::{Dtype, tensor::TensorView};
    use siphon::{BatchModel as _, SamplingParams};

    use super::*;
    use crate::{
        decoder_engine::{
            CpuDecoderBackend, DecoderLoadOptions, GenericCpuDecoderModel,
            transport::{TcpStageTransport, serve_tcp_stage_worker},
        },
        host_sampling::argmax_f32,
        kv_pool::MAX_SWA_SNAPSHOTS,
    };

    struct Rng(u64);
    impl Rng {
        const fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_f32(&mut self, scale: f32) -> f32 {
            let u = (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32;
            (u * 2.0 - 1.0) * scale
        }
    }

    fn rand_bf16_matrix(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * cols * 2);
        for _ in 0..rows * cols {
            out.extend_from_slice(&f32_to_bf16(rng.next_f32(scale)).to_le_bytes());
        }
        out
    }

    fn write_safetensors(dir: &Path, tensors: &[(String, Dtype, Vec<usize>, Vec<u8>)]) {
        let views: Vec<(&str, TensorView<'_>)> = tensors
            .iter()
            .map(|(name, dtype, shape, bytes)| {
                (
                    name.as_str(),
                    TensorView::new(*dtype, shape.clone(), bytes).expect("TensorView"),
                )
            })
            .collect();
        let raw = safetensors::serialize(views, None).expect("serialize safetensors");
        std::fs::write(dir.join("model.safetensors"), raw).expect("write model.safetensors");
    }

    #[expect(
        clippy::too_many_lines,
        reason = "constructs a complete synthetic Llama 3 safetensors fixture"
    )]
    fn build_synthetic_llama3_ckpt(dir: &Path, num_layers: usize) {
        let h = 64usize;
        let inter = 128usize;
        let n_q = 4usize;
        let n_kv = 2usize;
        let head_dim = 16usize;
        let q_w = n_q * head_dim;
        let kv_w = n_kv * head_dim;
        let vocab = 48usize;

        let cfg = format!(
            r#"{{
                "model_type": "llama",
                "hidden_size": {h},
                "intermediate_size": {inter},
                "num_hidden_layers": {num_layers},
                "num_attention_heads": {n_q},
                "num_key_value_heads": {n_kv},
                "vocab_size": {vocab},
                "rms_norm_eps": 1e-5,
                "rope_theta": 500000.0,
                "tie_word_embeddings": false
            }}"#
        );
        std::fs::write(dir.join("config.json"), cfg).unwrap();

        let mut rng = Rng(0x11A0_A300_CAFE_BABE);
        let mut tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        tensors.push((
            "model.embed_tokens.weight".to_owned(),
            Dtype::BF16,
            vec![vocab, h],
            rand_bf16_matrix(&mut rng, vocab, h, 0.25),
        ));
        for l in 0..num_layers {
            let p = format!("model.layers.{l}.");
            tensors.push((
                format!("{p}input_layernorm.weight"),
                Dtype::BF16,
                vec![h],
                rand_bf16_matrix(&mut rng, 1, h, 0.2),
            ));
            tensors.push((
                format!("{p}post_attention_layernorm.weight"),
                Dtype::BF16,
                vec![h],
                rand_bf16_matrix(&mut rng, 1, h, 0.2),
            ));
            tensors.push((
                format!("{p}self_attn.q_proj.weight"),
                Dtype::BF16,
                vec![q_w, h],
                rand_bf16_matrix(&mut rng, q_w, h, 0.12),
            ));
            tensors.push((
                format!("{p}self_attn.k_proj.weight"),
                Dtype::BF16,
                vec![kv_w, h],
                rand_bf16_matrix(&mut rng, kv_w, h, 0.12),
            ));
            tensors.push((
                format!("{p}self_attn.v_proj.weight"),
                Dtype::BF16,
                vec![kv_w, h],
                rand_bf16_matrix(&mut rng, kv_w, h, 0.12),
            ));
            tensors.push((
                format!("{p}self_attn.o_proj.weight"),
                Dtype::BF16,
                vec![h, q_w],
                rand_bf16_matrix(&mut rng, h, q_w, 0.12),
            ));
            tensors.push((
                format!("{p}mlp.gate_proj.weight"),
                Dtype::BF16,
                vec![inter, h],
                rand_bf16_matrix(&mut rng, inter, h, 0.12),
            ));
            tensors.push((
                format!("{p}mlp.up_proj.weight"),
                Dtype::BF16,
                vec![inter, h],
                rand_bf16_matrix(&mut rng, inter, h, 0.12),
            ));
            tensors.push((
                format!("{p}mlp.down_proj.weight"),
                Dtype::BF16,
                vec![h, inter],
                rand_bf16_matrix(&mut rng, h, inter, 0.12),
            ));
        }
        tensors.push((
            "model.norm.weight".to_owned(),
            Dtype::BF16,
            vec![h],
            rand_bf16_matrix(&mut rng, 1, h, 0.2),
        ));
        tensors.push((
            "lm_head.weight".to_owned(),
            Dtype::BF16,
            vec![vocab, h],
            rand_bf16_matrix(&mut rng, vocab, h, 0.2),
        ));
        write_safetensors(dir, &tensors);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "constructs a complete synthetic Gemma 3 safetensors fixture"
    )]
    fn build_synthetic_gemma3_ckpt(dir: &Path, num_layers: usize) {
        let h = 64usize;
        let inter = 128usize;
        let n_q = 4usize;
        let n_kv = 2usize;
        let head_dim = 16usize;
        let q_w = n_q * head_dim;
        let kv_w = n_kv * head_dim;
        let vocab = 48usize;

        let cfg = format!(
            r#"{{
                "model_type": "gemma3_text",
                "hidden_size": {h},
                "intermediate_size": {inter},
                "num_hidden_layers": {num_layers},
                "num_attention_heads": {n_q},
                "num_key_value_heads": {n_kv},
                "head_dim": {head_dim},
                "vocab_size": {vocab},
                "sliding_window": 4,
                "sliding_window_pattern": 3,
                "final_logit_softcapping": 30.0,
                "tie_word_embeddings": true
            }}"#
        );
        std::fs::write(dir.join("config.json"), cfg).unwrap();

        let mut rng = Rng(0x6E33_A300_DEAD_BEEF);
        let mut tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        tensors.push((
            "model.embed_tokens.weight".to_owned(),
            Dtype::BF16,
            vec![vocab, h],
            rand_bf16_matrix(&mut rng, vocab, h, 0.25),
        ));
        for l in 0..num_layers {
            let p = format!("model.layers.{l}.");
            for norm in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            ] {
                tensors.push((
                    format!("{p}{norm}"),
                    Dtype::BF16,
                    vec![h],
                    rand_bf16_matrix(&mut rng, 1, h, 0.15),
                ));
            }
            for qkn in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
                tensors.push((
                    format!("{p}{qkn}"),
                    Dtype::BF16,
                    vec![head_dim],
                    rand_bf16_matrix(&mut rng, 1, head_dim, 0.15),
                ));
            }
            tensors.push((
                format!("{p}self_attn.q_proj.weight"),
                Dtype::BF16,
                vec![q_w, h],
                rand_bf16_matrix(&mut rng, q_w, h, 0.1),
            ));
            tensors.push((
                format!("{p}self_attn.k_proj.weight"),
                Dtype::BF16,
                vec![kv_w, h],
                rand_bf16_matrix(&mut rng, kv_w, h, 0.1),
            ));
            tensors.push((
                format!("{p}self_attn.v_proj.weight"),
                Dtype::BF16,
                vec![kv_w, h],
                rand_bf16_matrix(&mut rng, kv_w, h, 0.1),
            ));
            tensors.push((
                format!("{p}self_attn.o_proj.weight"),
                Dtype::BF16,
                vec![h, q_w],
                rand_bf16_matrix(&mut rng, h, q_w, 0.1),
            ));
            tensors.push((
                format!("{p}mlp.gate_proj.weight"),
                Dtype::BF16,
                vec![inter, h],
                rand_bf16_matrix(&mut rng, inter, h, 0.1),
            ));
            tensors.push((
                format!("{p}mlp.up_proj.weight"),
                Dtype::BF16,
                vec![inter, h],
                rand_bf16_matrix(&mut rng, inter, h, 0.1),
            ));
            tensors.push((
                format!("{p}mlp.down_proj.weight"),
                Dtype::BF16,
                vec![h, inter],
                rand_bf16_matrix(&mut rng, h, inter, 0.1),
            ));
        }
        tensors.push((
            "model.norm.weight".to_owned(),
            Dtype::BF16,
            vec![h],
            rand_bf16_matrix(&mut rng, 1, h, 0.15),
        ));
        write_safetensors(dir, &tensors);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "constructs a complete 6-layer ME*ME* Nemotron-H safetensors fixture"
    )]
    fn build_synthetic_nemotron_h_6l_ckpt(dir: &Path) {
        let h = 32usize;
        let vocab = 32usize;
        let n_q = 4usize;
        let n_kv = 2usize;
        let attn_hd = 8usize;
        let m_heads = 4usize;
        let m_hd = 8usize;
        let d_inner = m_heads * m_hd;
        let d_state = 8usize;
        let n_groups = 2usize;
        let conv_kernel = 4usize;
        let conv_dim = d_inner + 2 * n_groups * d_state;
        let in_proj_dim = d_inner + conv_dim + m_heads;
        let n_experts = 8usize;
        let top_k = 2usize;
        let moe_inter = 16usize;
        let shared_inter = 16usize;
        let pattern = "ME*ME*";

        let cfg = format!(
            r#"{{
                "model_type": "nemotron_h",
                "architectures": ["NemotronHForCausalLM"],
                "hidden_size": {h},
                "vocab_size": {vocab},
                "num_hidden_layers": {},
                "hybrid_override_pattern": "{pattern}",
                "num_attention_heads": {n_q},
                "num_key_value_heads": {n_kv},
                "head_dim": {attn_hd},
                "mamba_num_heads": {m_heads},
                "mamba_head_dim": {m_hd},
                "ssm_state_size": {d_state},
                "n_groups": {n_groups},
                "conv_kernel": {conv_kernel},
                "use_conv_bias": true,
                "n_routed_experts": {n_experts},
                "num_experts_per_tok": {top_k},
                "moe_intermediate_size": {moe_inter},
                "moe_shared_expert_intermediate_size": {shared_inter},
                "n_shared_experts": 1,
                "n_group": 1,
                "topk_group": 1,
                "norm_topk_prob": true,
                "routed_scaling_factor": 2.5,
                "layer_norm_epsilon": 1e-5,
                "tie_word_embeddings": false
            }}"#,
            pattern.len()
        );
        std::fs::write(dir.join("config.json"), cfg).unwrap();

        let mut rng = Rng(0x4E45_4D4F_5050_2026);
        let mut tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        tensors.push((
            "backbone.embeddings.weight".to_owned(),
            Dtype::BF16,
            vec![vocab, h],
            rand_bf16_matrix(&mut rng, vocab, h, 0.25),
        ));
        tensors.push((
            "backbone.norm_f.weight".to_owned(),
            Dtype::BF16,
            vec![h],
            rand_bf16_matrix(&mut rng, 1, h, 0.2),
        ));
        tensors.push((
            "lm_head.weight".to_owned(),
            Dtype::BF16,
            vec![vocab, h],
            rand_bf16_matrix(&mut rng, vocab, h, 0.2),
        ));

        let q_w = n_q * attn_hd;
        let kv_w = n_kv * attn_hd;
        for (l, ch) in pattern.chars().enumerate() {
            tensors.push((
                format!("backbone.layers.{l}.norm.weight"),
                Dtype::BF16,
                vec![h],
                rand_bf16_matrix(&mut rng, 1, h, 0.2),
            ));
            match ch {
                'M' => {
                    tensors.push((
                        format!("backbone.layers.{l}.mixer.in_proj.weight"),
                        Dtype::BF16,
                        vec![in_proj_dim, h],
                        rand_bf16_matrix(&mut rng, in_proj_dim, h, 0.12),
                    ));
                    tensors.push((
                        format!("backbone.layers.{l}.mixer.out_proj.weight"),
                        Dtype::BF16,
                        vec![h, d_inner],
                        rand_bf16_matrix(&mut rng, h, d_inner, 0.12),
                    ));
                    tensors.push((
                        format!("backbone.layers.{l}.mixer.conv1d.weight"),
                        Dtype::BF16,
                        vec![conv_dim, 1, conv_kernel],
                        rand_bf16_matrix(&mut rng, conv_dim, conv_kernel, 0.15),
                    ));
                    tensors.push((
                        format!("backbone.layers.{l}.mixer.conv1d.bias"),
                        Dtype::BF16,
                        vec![conv_dim],
                        rand_bf16_matrix(&mut rng, 1, conv_dim, 0.05),
                    ));
                    tensors.push((
                        format!("backbone.layers.{l}.mixer.dt_bias"),
                        Dtype::BF16,
                        vec![m_heads],
                        rand_bf16_matrix(&mut rng, 1, m_heads, 0.2),
                    ));
                    tensors.push((
                        format!("backbone.layers.{l}.mixer.A_log"),
                        Dtype::BF16,
                        vec![m_heads],
                        rand_bf16_matrix(&mut rng, 1, m_heads, 0.3),
                    ));
                    tensors.push((
                        format!("backbone.layers.{l}.mixer.D"),
                        Dtype::BF16,
                        vec![m_heads],
                        rand_bf16_matrix(&mut rng, 1, m_heads, 0.3),
                    ));
                    tensors.push((
                        format!("backbone.layers.{l}.mixer.norm.weight"),
                        Dtype::BF16,
                        vec![d_inner],
                        rand_bf16_matrix(&mut rng, 1, d_inner, 0.2),
                    ));
                }
                'E' => {
                    tensors.push((
                        format!("backbone.layers.{l}.mixer.gate.weight"),
                        Dtype::BF16,
                        vec![n_experts, h],
                        rand_bf16_matrix(&mut rng, n_experts, h, 0.25),
                    ));
                    let bias_bytes: Vec<u8> = (0..n_experts)
                        .flat_map(|i| ((i as f32 - 3.5) * 0.03_f32).to_le_bytes())
                        .collect();
                    tensors.push((
                        format!("backbone.layers.{l}.mixer.gate.e_score_correction_bias"),
                        Dtype::F32,
                        vec![n_experts],
                        bias_bytes,
                    ));
                    for e in 0..n_experts {
                        tensors.push((
                            format!("backbone.layers.{l}.mixer.experts.{e}.up_proj.weight"),
                            Dtype::BF16,
                            vec![moe_inter, h],
                            rand_bf16_matrix(&mut rng, moe_inter, h, 0.15),
                        ));
                        tensors.push((
                            format!("backbone.layers.{l}.mixer.experts.{e}.down_proj.weight"),
                            Dtype::BF16,
                            vec![h, moe_inter],
                            rand_bf16_matrix(&mut rng, h, moe_inter, 0.15),
                        ));
                    }
                    tensors.push((
                        format!("backbone.layers.{l}.mixer.shared_experts.up_proj.weight"),
                        Dtype::BF16,
                        vec![shared_inter, h],
                        rand_bf16_matrix(&mut rng, shared_inter, h, 0.15),
                    ));
                    tensors.push((
                        format!("backbone.layers.{l}.mixer.shared_experts.down_proj.weight"),
                        Dtype::BF16,
                        vec![h, shared_inter],
                        rand_bf16_matrix(&mut rng, h, shared_inter, 0.15),
                    ));
                }
                '*' => {
                    tensors.push((
                        format!("backbone.layers.{l}.mixer.q_proj.weight"),
                        Dtype::BF16,
                        vec![q_w, h],
                        rand_bf16_matrix(&mut rng, q_w, h, 0.15),
                    ));
                    tensors.push((
                        format!("backbone.layers.{l}.mixer.k_proj.weight"),
                        Dtype::BF16,
                        vec![kv_w, h],
                        rand_bf16_matrix(&mut rng, kv_w, h, 0.15),
                    ));
                    tensors.push((
                        format!("backbone.layers.{l}.mixer.v_proj.weight"),
                        Dtype::BF16,
                        vec![kv_w, h],
                        rand_bf16_matrix(&mut rng, kv_w, h, 0.15),
                    ));
                    tensors.push((
                        format!("backbone.layers.{l}.mixer.o_proj.weight"),
                        Dtype::BF16,
                        vec![h, q_w],
                        rand_bf16_matrix(&mut rng, h, q_w, 0.15),
                    ));
                }
                _ => unreachable!(),
            }
        }
        write_safetensors(dir, &tensors);
    }

    fn assert_bit_exact_f32(label: &str, a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len(), "[{label}] length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "[{label}] bit mismatch at idx {i}: single={x} (0x{:08X}) vs pp={y} (0x{:08X})",
                x.to_bits(),
                y.to_bits()
            );
        }
    }

    fn verify_bit_exact_pipeline_vs_single<BRef: DecoderBackend>(
        label: &str,
        ref_eng: &mut GenericDecoderEngine<BRef>,
        pp_eng: &mut PipelineDecoderEngine,
        prompt: &[u32],
        savepoint: Option<usize>,
    ) {
        let greedy = SamplingParams::GREEDY;

        // 1. Prefill + multi-step logits + greedy decode (`step` AND `step_greedy` ArgmaxU32 path)
        let ref_pre = ref_eng.prefill(prompt).unwrap();
        let pp_pre = pp_eng.prefill(prompt).unwrap();
        assert_bit_exact_f32(&format!("{label}:prefill"), &ref_pre, &pp_pre);

        let mut cur = argmax_f32(&ref_pre);
        for step_idx in 0..3 {
            let ref_l = ref_eng.step(cur).unwrap();
            let pp_l = pp_eng.step(cur).unwrap();
            assert_bit_exact_f32(&format!("{label}:step{step_idx}"), &ref_l, &pp_l);
            cur = argmax_f32(&ref_l);
        }
        // Exercise compact ArgmaxU32 path on tail worker!
        let ref_g = ref_eng.step_greedy(cur).unwrap();
        let pp_g = pp_eng.step_greedy(cur).unwrap();
        assert_eq!(ref_g, pp_g, "[{label}] step_greedy token mismatch");

        // 2. Multi-slot batched decode parity
        ref_eng.reset_slot(0);
        ref_eng.reset_slot(1);
        pp_eng.reset_slot(0);
        pp_eng.reset_slot(1);

        let s0 = &prompt[..prompt.len().min(6)];
        let s1 = &prompt[1..prompt.len().min(5)];
        let rt0 = ref_eng.prefill_slot(0, s0, greedy).unwrap();
        let rt1 = ref_eng.prefill_slot(1, s1, greedy).unwrap();
        let pt0 = pp_eng.prefill_slot(0, s0, greedy).unwrap();
        let pt1 = pp_eng.prefill_slot(1, s1, greedy).unwrap();
        assert_eq!([rt0, rt1], [pt0, pt1], "[{label}] batch prefill mismatch");

        let mut bt = vec![rt0, rt1];
        for bstep in 0..3 {
            let r_next = ref_eng
                .step_batch_tokens(&[0, 1], &bt, &[greedy, greedy])
                .unwrap();
            let p_next = pp_eng
                .step_batch_tokens(&[0, 1], &bt, &[greedy, greedy])
                .unwrap();
            assert_eq!(r_next, p_next, "[{label}] batch step {bstep} mismatch");
            bt = r_next;
        }

        // 3. Multi-turn prefix snapshot save / restore / LRU eviction parity
        if let Some(sp) = savepoint {
            ref_eng.reset_slot(0);
            pp_eng.reset_slot(0);
            let r1 = ref_eng
                .prefill_slot_cached(0, prompt, prompt, &[], &[sp], greedy)
                .unwrap();
            let p1 = pp_eng
                .prefill_slot_cached(0, prompt, prompt, &[], &[sp], greedy)
                .unwrap();
            assert_eq!(r1.cached_tokens, 0);
            assert_eq!(p1.cached_tokens, 0);
            assert_eq!(r1.first_token, p1.first_token);

            // Fork at savepoint -> restores remote snapshot across all stateful stages!
            let mut fork = prompt[..sp].to_vec();
            fork.extend([13, 19]);
            let r2 = ref_eng
                .prefill_slot_cached(0, &fork, &fork, &[], &[], greedy)
                .unwrap();
            let p2 = pp_eng
                .prefill_slot_cached(0, &fork, &fork, &[], &[], greedy)
                .unwrap();
            assert_eq!(r2.cached_tokens, sp);
            assert_eq!(
                p2.cached_tokens, sp,
                "[{label}] expected remote snapshot hit at {sp}"
            );
            assert_eq!(
                r2.first_token, p2.first_token,
                "[{label}] snapshot-restored token mismatch"
            );

            // Continue decoding after snapshot restore to prove recurrent/SWA states are bit-exact.
            let mut tok = r2.first_token;
            for d in 0..3 {
                let rl = ref_eng.step(tok).unwrap();
                let pl = pp_eng.step(tok).unwrap();
                assert_bit_exact_f32(&format!("{label}:post_snap_step{d}"), &rl, &pl);
                tok = argmax_f32(&rl);
            }

            // Trigger LRU snapshot eviction (> MAX_SWA_SNAPSHOTS) to exercise `on_snapshot_evicted`.
            for k in 0..(MAX_SWA_SNAPSHOTS + 2) {
                let mut pk = prompt[..sp].to_vec();
                pk.extend([((20 + k) % 30) as u32, ((21 + k) % 30) as u32]);
                let rk = ref_eng
                    .prefill_slot_cached(0, &pk, &pk, &[], &[], greedy)
                    .unwrap();
                let pk_res = pp_eng
                    .prefill_slot_cached(0, &pk, &pk, &[], &[], greedy)
                    .unwrap();
                assert_eq!(rk.first_token, pk_res.first_token);
            }
        }
    }

    fn spawn_local_cpu_pp(
        dir: &Path,
        stage_ranges: &[StageRange],
        wire_fmt: ActivationWireFormat,
    ) -> PipelineDecoderEngine {
        let spec = DecoderArchSpec::from_hf_config_json(dir).unwrap();
        let dir_buf = dir.to_path_buf();
        let ordinals = vec![0usize; stage_ranges.len()];
        PipelineDecoderEngine::load_local_multi_device(
            spec,
            stage_ranges,
            &ordinals,
            wire_fmt,
            128,
            2,
            move |stage, _dev| {
                CpuDecoderBackend::load_with_options(
                    &dir_buf,
                    DecoderLoadOptions::bf16(128, 2).with_stage(stage),
                )
            },
        )
        .unwrap()
    }

    fn spawn_tcp_cpu_pp(
        dir: &Path,
        stage_ranges: &[StageRange],
        wire_fmt: ActivationWireFormat,
    ) -> (PipelineDecoderEngine, Vec<thread::JoinHandle<()>>) {
        let spec = DecoderArchSpec::from_hf_config_json(dir).unwrap();
        let mut transports: Vec<Box<dyn StageTransport>> = Vec::with_capacity(stage_ranges.len());
        let mut servers = Vec::with_capacity(stage_ranges.len());

        for &stage in stage_ranges {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let dir_buf = dir.to_path_buf();
            let handle = thread::spawn(move || {
                let backend = CpuDecoderBackend::load_with_options(
                    &dir_buf,
                    DecoderLoadOptions::bf16(128, 2).with_stage(stage),
                )
                .unwrap();
                serve_tcp_stage_worker(listener, backend).unwrap();
            });
            let transport = TcpStageTransport::connect(addr).unwrap();
            transports.push(Box::new(transport));
            servers.push(handle);
        }

        let engine =
            PipelineDecoderEngine::from_stages(spec, transports, wire_fmt, 128, 2).unwrap();
        (engine, servers)
    }

    #[test]
    fn stage_range_splits_and_validation() {
        let full = StageRange::full(52);
        assert!(full.is_full());
        assert_eq!(full.len(), 52);
        assert!(!full.is_empty());
        full.validate().unwrap();

        let even3 = StageRange::split_even(52, 3).unwrap();
        assert_eq!(even3.len(), 3);
        assert_eq!(
            even3
                .iter()
                .map(|s| (s.start_layer, s.end_layer))
                .collect::<Vec<_>>(),
            vec![(0, 18), (18, 35), (35, 52)]
        );
        assert!(even3[0].has_embed && !even3[0].has_lm_head);
        assert!(!even3[1].has_embed && !even3[1].has_lm_head);
        assert!(!even3[2].has_embed && even3[2].has_lm_head);

        let weighted = StageRange::split_by_counts(&[20, 32]).unwrap();
        assert_eq!(weighted[0].len(), 20);
        assert_eq!(weighted[1].len(), 32);
        assert_eq!(weighted[1].start_layer, 20);
        assert_eq!(weighted[1].end_layer, 52);

        assert!(StageRange::split_even(4, 0).is_err());
        assert!(StageRange::split_even(4, 5).is_err());
        assert!(StageRange::split_by_counts(&[]).is_err());
        assert!(StageRange::split_by_counts(&[2, 0, 2]).is_err());
    }

    #[test]
    fn local_channel_pp_2stage_and_3stage_bit_exact_on_llama3_gemma3_and_nemotron_h() {
        // 1. Llama 3 (6L): 2-stage weighted [2, 4] + 3-stage [2, 2, 2]
        let llama_dir = tempfile::tempdir().unwrap();
        build_synthetic_llama3_ckpt(llama_dir.path(), 6);
        let llama_prompt = [2u32, 7, 15, 23, 31, 40, 5, 11];
        for splits in [
            StageRange::split_by_counts(&[2, 4]).unwrap(),
            StageRange::split_even(6, 3).unwrap(),
        ] {
            let mut single = GenericCpuDecoderModel::load(llama_dir.path(), 128, 2).unwrap();
            let mut pp = spawn_local_cpu_pp(llama_dir.path(), &splits, ActivationWireFormat::Bf16);
            verify_bit_exact_pipeline_vs_single(
                &format!("llama3_local_{}s", splits.len()),
                &mut single,
                &mut pp,
                &llama_prompt,
                None,
            );
        }

        // 2. Gemma 3 (6L hybrid SWA+Global + 4-norm OnePlusW + softcap): 2-stage + 3-stage + snapshots!
        let gemma_dir = tempfile::tempdir().unwrap();
        build_synthetic_gemma3_ckpt(gemma_dir.path(), 6);
        let gemma_prompt = [1u32, 3, 5, 7, 9, 11, 13, 15, 17, 19]; // > swa_window(4)
        for splits in [
            StageRange::split_by_counts(&[2, 4]).unwrap(),
            StageRange::split_by_counts(&[1, 2, 3]).unwrap(),
        ] {
            let mut single = GenericCpuDecoderModel::load(gemma_dir.path(), 128, 2).unwrap();
            let mut pp = spawn_local_cpu_pp(gemma_dir.path(), &splits, ActivationWireFormat::Bf16);
            assert!(pp.backend().has_remote_snapshots());
            verify_bit_exact_pipeline_vs_single(
                &format!("gemma3_local_{}s", splits.len()),
                &mut single,
                &mut pp,
                &gemma_prompt,
                Some(5),
            );
        }

        // 3. Nemotron-H (6L ME*ME* Mamba-2 + MoE + NoPE GQA): 2-stage + 3-stage + Mamba-2 snapshots!
        let nemo_dir = tempfile::tempdir().unwrap();
        build_synthetic_nemotron_h_6l_ckpt(nemo_dir.path());
        let nemo_prompt = [1u32, 4, 8, 12, 16, 20, 24, 28];
        for splits in [
            StageRange::split_even(6, 2).unwrap(),
            StageRange::split_even(6, 3).unwrap(),
        ] {
            let mut single = GenericCpuDecoderModel::load(nemo_dir.path(), 128, 2).unwrap();
            let mut pp = spawn_local_cpu_pp(nemo_dir.path(), &splits, ActivationWireFormat::Bf16);
            assert!(pp.backend().has_remote_snapshots());
            verify_bit_exact_pipeline_vs_single(
                &format!("nemotron_h_local_{}s", splits.len()),
                &mut single,
                &mut pp,
                &nemo_prompt,
                Some(4),
            );
        }
    }

    #[test]
    fn tcp_loopback_pp_2stage_and_3stage_bf16_bit_exact_and_fp8_parity() {
        // 1. Live loopback TCP BF16 2-stage & 3-stage on Gemma 3 (SWA+Global + remote snapshots)
        let gemma_dir = tempfile::tempdir().unwrap();
        build_synthetic_gemma3_ckpt(gemma_dir.path(), 6);
        let gemma_prompt = [1u32, 3, 5, 7, 9, 11, 13, 15, 17, 19];
        for splits in [
            StageRange::split_even(6, 2).unwrap(),
            StageRange::split_even(6, 3).unwrap(),
        ] {
            let mut single = GenericCpuDecoderModel::load(gemma_dir.path(), 128, 2).unwrap();
            let (mut pp, servers) =
                spawn_tcp_cpu_pp(gemma_dir.path(), &splits, ActivationWireFormat::Bf16);
            verify_bit_exact_pipeline_vs_single(
                &format!("gemma3_tcp_bf16_{}s", splits.len()),
                &mut single,
                &mut pp,
                &gemma_prompt,
                Some(5),
            );
            drop(pp);
            for h in servers {
                h.join().unwrap();
            }
        }

        // 2. Live loopback TCP BF16 3-stage on Nemotron-H (Mamba-2 + MoE + remote snapshots)
        let nemo_dir = tempfile::tempdir().unwrap();
        build_synthetic_nemotron_h_6l_ckpt(nemo_dir.path());
        let nemo_prompt = [1u32, 4, 8, 12, 16, 20, 24, 28];
        {
            let splits = StageRange::split_even(6, 3).unwrap();
            let mut single = GenericCpuDecoderModel::load(nemo_dir.path(), 128, 2).unwrap();
            let (mut pp, servers) =
                spawn_tcp_cpu_pp(nemo_dir.path(), &splits, ActivationWireFormat::Bf16);
            verify_bit_exact_pipeline_vs_single(
                "nemotron_h_tcp_bf16_3s",
                &mut single,
                &mut pp,
                &nemo_prompt,
                Some(4),
            );
            drop(pp);
            for h in servers {
                h.join().unwrap();
            }
        }

        // 3. Live loopback TCP FP8 E4M3 2-stage on Llama 3 -> tight numerical & greedy token parity
        let llama_dir = tempfile::tempdir().unwrap();
        build_synthetic_llama3_ckpt(llama_dir.path(), 6);
        let llama_prompt = [2u32, 7, 15, 23, 31, 40, 5, 11];
        {
            let splits = StageRange::split_even(6, 2).unwrap();
            let mut single = GenericCpuDecoderModel::load(llama_dir.path(), 128, 2).unwrap();
            let (mut pp, servers) =
                spawn_tcp_cpu_pp(llama_dir.path(), &splits, ActivationWireFormat::Fp8E4m3);

            let ref_pre = single.prefill(&llama_prompt).unwrap();
            let pp_pre = pp.prefill(&llama_prompt).unwrap();
            let pre_diff = ref_pre
                .iter()
                .zip(&pp_pre)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                pre_diff < 5e-2,
                "TCP FP8 prefill max_abs_logit_diff {pre_diff:.5} too large"
            );
            assert_eq!(
                argmax_f32(&ref_pre),
                argmax_f32(&pp_pre),
                "TCP FP8 prefill greedy token mismatch"
            );

            let mut cur = argmax_f32(&ref_pre);
            for s in 0..4 {
                let rl = single.step(cur).unwrap();
                let pl = pp.step(cur).unwrap();
                let diff = rl
                    .iter()
                    .zip(&pl)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    diff < 5e-2,
                    "TCP FP8 decode step {s} max_abs_logit_diff {diff:.5} too large"
                );
                assert_eq!(
                    argmax_f32(&rl),
                    argmax_f32(&pl),
                    "TCP FP8 decode step {s} greedy token mismatch"
                );
                cur = argmax_f32(&rl);
            }

            drop(pp);
            for h in servers {
                h.join().unwrap();
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_2stage_pp_bit_exact_vs_single_stage_metal() {
        use crate::decoder_engine::{GenericMetalDecoderModel, MetalDecoderBackend};

        // Test Gemma 3 (4-norm OnePlusW -> exercises fused `post_norm_add_rmsnorm` stage boundary!)
        // AND Llama 3 on Apple Silicon Metal!
        let gemma_dir = tempfile::tempdir().unwrap();
        build_synthetic_gemma3_ckpt(gemma_dir.path(), 6);
        let gemma_prompt = [1u32, 3, 5, 7, 9, 11, 13, 15, 17, 19];

        let spec = DecoderArchSpec::from_hf_config_json(gemma_dir.path()).unwrap();
        let splits = StageRange::split_even(6, 2).unwrap();
        let mut single_metal = GenericMetalDecoderModel::load(gemma_dir.path(), 128, 2).unwrap();
        let dir_buf = gemma_dir.path().to_path_buf();
        let mut pp_metal = PipelineDecoderEngine::load_local_multi_device(
            spec,
            &splits,
            &[0, 0],
            ActivationWireFormat::Bf16,
            128,
            2,
            move |stage, dev| {
                MetalDecoderBackend::load_with_options(
                    &dir_buf,
                    DecoderLoadOptions::bf16(128, 2)
                        .with_device(dev)
                        .with_stage(stage),
                )
            },
        )
        .unwrap();

        verify_bit_exact_pipeline_vs_single(
            "gemma3_metal_2s",
            &mut single_metal,
            &mut pp_metal,
            &gemma_prompt,
            Some(5),
        );
    }
}
