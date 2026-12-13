//! Native Apple Silicon Metal decoder-only Transformer implementing [`siphon::BatchModel`].
//!
//! Encodes an entire forward pass (`embed -> [rmsnorm -> q/k/v -> rope+kv_write -> gqa_attn ->
//! o_proj+res -> rmsnorm -> gate_up_silu -> down+res] x L -> final_norm -> lm_head`) into a
//! single `MTLCommandBuffer` + `MTLComputeCommandEncoder` over unified memory (`F16` or on-the-fly
//! block-32 `Q4` weights + `F16` KV cache).

use std::cmp::Ordering;

use anyhow::ensure;
use siphon::SamplingParams;

use crate::loader::MetalWeightFormat;

/// Options controlling unified-memory allocation and weight precision for [`MetalTransformerModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalLoadOptions {
    /// Maximum concurrent request slots (`>= 1`).
    pub max_batch: usize,
    /// Maximum context length per slot in tokens (`>= 1`).
    pub capacity: usize,
    /// Linear projection storage precision (`Fp16` or on-the-fly `Q4`).
    pub weight_format: MetalWeightFormat,
}

impl Default for MetalLoadOptions {
    fn default() -> Self {
        Self {
            max_batch: 1,
            capacity: 4096,
            weight_format: MetalWeightFormat::Q4,
        }
    }
}

/// Validates request-level [`SamplingParams`].
pub fn validate_sampling(sampling: SamplingParams) -> anyhow::Result<SamplingParams> {
    ensure!(
        sampling.temperature.is_finite() && sampling.temperature >= 0.0,
        "temperature must be finite and non-negative (got {})",
        sampling.temperature
    );
    ensure!(
        sampling.top_p.is_finite() && sampling.top_p > 0.0 && sampling.top_p <= 1.0,
        "top_p must be in (0, 1] (got {})",
        sampling.top_p
    );
    ensure!(
        sampling.min_p.is_finite() && sampling.min_p >= 0.0 && sampling.min_p <= 1.0,
        "min_p must be in [0, 1] (got {})",
        sampling.min_p
    );
    Ok(sampling)
}

/// Deterministic greedy or seeded temperature / top-k / top-p / min-p sampling over `logits`.
///
/// Uses Siphon's SplitMix64 exponential race ([`siphon::race`]) so sampling is deterministic per
/// `(seed, position)` and independent of batching.
pub fn sample_from_logits(
    logits: &[f32],
    sampling: SamplingParams,
    position: u32,
) -> anyhow::Result<u32> {
    ensure!(!logits.is_empty(), "cannot sample from empty logits");
    if sampling.is_greedy() {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_nan() {
                continue;
            }
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return Ok(u32::try_from(best_idx)?);
    }

    let key = siphon::race::draw_key(sampling.seed, position);
    if sampling.top_k == 0 && sampling.top_p >= 1.0 && sampling.min_p <= 0.0 {
        let picked = siphon::race::pick(logits, 0..logits.len(), sampling.temperature, key)
            .ok_or_else(|| anyhow::anyhow!("all logits were NaN during sampling"))?;
        return Ok(u32::try_from(picked)?);
    }

    let mut cands: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (!v.is_nan()).then_some((i, v)))
        .collect();
    ensure!(!cands.is_empty(), "all logits were NaN during sampling");

    let cmp_desc = |a: &(usize, f32), b: &(usize, f32)| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    };

    if sampling.top_k > 0 {
        let k = (sampling.top_k as usize).min(cands.len());
        if k < cands.len() {
            cands.select_nth_unstable_by(k - 1, cmp_desc);
            cands.truncate(k);
        }
    }
    cands.sort_unstable_by(cmp_desc);

    let inv_t = 1.0 / sampling.temperature;
    let max_l = cands[0].1;
    let mut probs = Vec::with_capacity(cands.len());
    let mut sum = 0.0_f64;
    for &(_, l) in &cands {
        let w = f64::from(((l - max_l) * inv_t).exp());
        probs.push(w);
        sum += w;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return Ok(u32::try_from(cands[0].0)?);
    }
    let inv_sum = 1.0 / sum;
    for p in &mut probs {
        *p *= inv_sum;
    }

    let mut keep = cands.len();
    if sampling.top_p < 1.0 {
        let target = f64::from(sampling.top_p);
        let mut cum = 0.0_f64;
        keep = 0;
        for &p in &probs {
            cum += p;
            keep += 1;
            if cum >= target {
                break;
            }
        }
        keep = keep.max(1);
    }

    if sampling.min_p > 0.0 {
        let thresh = f64::from(sampling.min_p) * probs[0];
        let mut min_p_keep = 1usize;
        for &p in probs.iter().take(keep).skip(1) {
            if p >= thresh {
                min_p_keep += 1;
            } else {
                break;
            }
        }
        keep = min_p_keep;
    }

    let picked = siphon::race::pick(
        logits,
        cands.iter().take(keep).map(|&(idx, _)| idx),
        sampling.temperature,
        key,
    )
    .ok_or_else(|| anyhow::anyhow!("sampling failed over filtered candidates"))?;
    Ok(u32::try_from(picked)?)
}

#[cfg(target_os = "macos")]
mod macos_impl {
    use std::{collections::HashMap, ffi::c_void, path::Path};

    use anyhow::{Context as _, bail, ensure};
    use siphon::{BatchModel, SamplingParams, SpecStepOutput, TransformerConfig};

    use super::{MetalLoadOptions, sample_from_logits, validate_sampling};
    use crate::{
        MetalDeviceInfo,
        ffi::{
            MetalBuffer, MetalCommandBatch, MetalCommandQueue, MetalDevice, MetalLibrary,
            MetalPipeline,
        },
        kv::{KvCacheLayout, MetalKvCache},
        loader::{
            LmHeadWeight, MetalLinearWeight, MetalLoadSummary, MetalModelWeights, MetalWeightFormat,
        },
    };

    const EMBEDDED_MSL: &str = include_str!("kernels.metal");
    const DEFAULT_PREFILL_CHUNK: usize = 256;
    const MAX_KV_SPLITS: usize = 64;
    const SPLIT_KV_MIN_SEQ: usize = 256;
    const ARGMAX_PARTS: usize = 128;

    const TRANSFORMER_KERNELS: &[&str] = &[
        "siphon_embed_f16_to_f32",
        "siphon_embed_batch_f16_to_f32",
        "siphon_rmsnorm_f32",
        "siphon_rmsnorm_batch_f32",
        "siphon_fused_add_rmsnorm_batch_f32",
        "siphon_linear_f16_f32",
        "siphon_linear_q4_ext_f32",
        "siphon_linear_q4_g64_ext_f32",
        "siphon_linear_q4_g64_1row_f32",
        "siphon_linear_q4_g64_2row_u4_f32",
        "siphon_gemm_f16_f32",
        "siphon_gemm_q4_f32",
        "siphon_gemm_q4_g64_f32",
        "siphon_fused_gate_up_silu_f16",
        "siphon_fused_gate_up_silu_q4",
        "siphon_fused_gate_up_silu_q4_g64",
        "siphon_fused_gate_up_silu_batch_f16",
        "siphon_fused_gate_up_silu_batch_q4",
        "siphon_fused_gate_up_silu_batch_q4_g64",
        "siphon_rope_kv_write_qkv_f16",
        "siphon_rope_kv_write_qkv_128_f16",
        "siphon_gqa_decode_attn_1sg_f16",
        "siphon_gqa_decode_attn_f16",
        "siphon_gqa_decode_splitkv_part_f16",
        "siphon_gqa_decode_splitkv_gqa4_part_f16",
        "siphon_gqa_decode_splitkv_reduce_f32",
        "siphon_gqa_prefill_attn_f16",
        "siphon_sample_argmax_f32",
        "siphon_argmax_part_f32",
        "siphon_argmax_reduce_f32",
    ];

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct EmbedF16Params {
        rows: u32,
        vocab_size: u32,
        hidden_size: u32,
        scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RmsNormParams {
        rows: u32,
        cols: u32,
        eps: f32,
        one_plus_weight: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LinearF16Params {
        rows: u32,
        in_features: u32,
        out_features: u32,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4LinearExtParams {
        rows: u32,
        in_features: u32,
        out_features: u32,
        blocks_per_row: u32,
        flags: u32,
        _p0: u32,
        _p1: u32,
        _p2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GateUpParams {
        rows: u32,
        in_features: u32,
        intermediate_size: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GateUpQ4Params {
        rows: u32,
        in_features: u32,
        intermediate_size: u32,
        blocks_per_row: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4G64LinearExtParams {
        rows: u32,
        in_features: u32,
        out_features: u32,
        groups_per_row: u32,
        flags: u32,
        _p0: u32,
        _p1: u32,
        _p2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GateUpQ4G64Params {
        rows: u32,
        in_features: u32,
        intermediate_size: u32,
        groups_per_row: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GqaSplitKvParams {
        rows: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        num_layers: u32,
        layer_idx: u32,
        capacity: u32,
        num_splits: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GqaPrefillParams {
        rows: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        num_layers: u32,
        layer_idx: u32,
        capacity: u32,
        slot: u32,
        pos0: u32,
        _p0: u32,
        _p1: u32,
        _p2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RopeKvParams {
        rows: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        num_layers: u32,
        layer_idx: u32,
        capacity: u32,
        flags: u32,
        rope_theta: f32,
        rms_eps: f32,
        _p0: u32,
        _p1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GqaDecodeParams {
        rows: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        num_layers: u32,
        layer_idx: u32,
        capacity: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SampleParams {
        rows: u32,
        vocab_size: u32,
        _p0: u32,
        _p1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ArgmaxPartParams {
        rows: u32,
        vocab_size: u32,
        num_parts: u32,
        _pad: u32,
    }

    struct FusedLayerWeights {
        input_layernorm: MetalBuffer,
        qkv_proj: MetalLinearWeight,
        qkv_bias: Option<MetalBuffer>,
        q_norm: Option<MetalBuffer>,
        k_norm: Option<MetalBuffer>,
        o_proj: MetalLinearWeight,
        o_bias: Option<MetalBuffer>,
        post_attention_layernorm: MetalBuffer,
        gate_proj: MetalLinearWeight,
        up_proj: MetalLinearWeight,
        down_proj: MetalLinearWeight,
    }

    #[expect(
        clippy::too_many_lines,
        reason = "concatenates Q/K/V unified-memory weight buffers across Fp16, Q4, and Q4G64"
    )]
    fn fuse_qkv_weights(
        device: &MetalDevice,
        q: &MetalLinearWeight,
        k: &MetalLinearWeight,
        v: &MetalLinearWeight,
    ) -> anyhow::Result<MetalLinearWeight> {
        match (q, k, v) {
            (
                MetalLinearWeight::Fp16 {
                    buf: qb,
                    in_features: qi,
                    out_features: qo,
                },
                MetalLinearWeight::Fp16 {
                    buf: kb,
                    in_features: ki,
                    out_features: ko,
                },
                MetalLinearWeight::Fp16 {
                    buf: vb,
                    in_features: vi,
                    out_features: vo,
                },
            ) => {
                ensure!(qi == ki && qi == vi, "QKV in_features mismatch");
                let total = qb.byte_len() + kb.byte_len() + vb.byte_len();
                let mut buf = device.new_shared_buffer(total)?;
                buf.write_slice_at(0, qb.as_bytes())?;
                buf.write_slice_at(qb.byte_len(), kb.as_bytes())?;
                buf.write_slice_at(qb.byte_len() + kb.byte_len(), vb.as_bytes())?;
                Ok(MetalLinearWeight::Fp16 {
                    buf,
                    in_features: *qi,
                    out_features: qo + ko + vo,
                })
            }
            (
                MetalLinearWeight::Q4 {
                    buf: qb,
                    in_features: qi,
                    out_features: qo,
                    blocks_per_row: q_bpr,
                },
                MetalLinearWeight::Q4 {
                    buf: kb,
                    in_features: ki,
                    out_features: ko,
                    ..
                },
                MetalLinearWeight::Q4 {
                    buf: vb,
                    in_features: vi,
                    out_features: vo,
                    ..
                },
            ) => {
                ensure!(qi == ki && qi == vi, "QKV in_features mismatch");
                let total = qb.byte_len() + kb.byte_len() + vb.byte_len();
                let mut buf = device.new_shared_buffer(total)?;
                buf.write_slice_at(0, qb.as_bytes())?;
                buf.write_slice_at(qb.byte_len(), kb.as_bytes())?;
                buf.write_slice_at(qb.byte_len() + kb.byte_len(), vb.as_bytes())?;
                Ok(MetalLinearWeight::Q4 {
                    buf,
                    in_features: *qi,
                    out_features: qo + ko + vo,
                    blocks_per_row: *q_bpr,
                })
            }
            (
                MetalLinearWeight::Q4G64 {
                    qs_buf: q_qs,
                    sb_buf: q_sb,
                    in_features: qi,
                    out_features: qo,
                    groups_per_row: q_gpr,
                },
                MetalLinearWeight::Q4G64 {
                    qs_buf: k_qs,
                    sb_buf: k_sb,
                    in_features: ki,
                    out_features: ko,
                    ..
                },
                MetalLinearWeight::Q4G64 {
                    qs_buf: v_qs,
                    sb_buf: v_sb,
                    in_features: vi,
                    out_features: vo,
                    ..
                },
            ) => {
                ensure!(qi == ki && qi == vi, "QKV in_features mismatch");
                let total_qs = q_qs.byte_len() + k_qs.byte_len() + v_qs.byte_len();
                let mut qs_buf = device.new_shared_buffer(total_qs)?;
                qs_buf.write_slice_at(0, q_qs.as_bytes())?;
                qs_buf.write_slice_at(q_qs.byte_len(), k_qs.as_bytes())?;
                qs_buf.write_slice_at(q_qs.byte_len() + k_qs.byte_len(), v_qs.as_bytes())?;

                let total_sb = q_sb.byte_len() + k_sb.byte_len() + v_sb.byte_len();
                let mut sb_buf = device.new_shared_buffer(total_sb)?;
                sb_buf.write_slice_at(0, q_sb.as_bytes())?;
                sb_buf.write_slice_at(q_sb.byte_len(), k_sb.as_bytes())?;
                sb_buf.write_slice_at(q_sb.byte_len() + k_sb.byte_len(), v_sb.as_bytes())?;

                Ok(MetalLinearWeight::Q4G64 {
                    qs_buf,
                    sb_buf,
                    in_features: *qi,
                    out_features: qo + ko + vo,
                    groups_per_row: *q_gpr,
                })
            }
            _ => bail!("mismatched Q/K/V weight storage formats"),
        }
    }

    fn fuse_qkv_bias(
        device: &MetalDevice,
        q_bias: Option<&MetalBuffer>,
        k_bias: Option<&MetalBuffer>,
        v_bias: Option<&MetalBuffer>,
        q_dim: usize,
        kv_dim: usize,
    ) -> anyhow::Result<Option<MetalBuffer>> {
        if q_bias.is_none() && k_bias.is_none() && v_bias.is_none() {
            return Ok(None);
        }
        let mut buf = device.new_shared_buffer((q_dim + 2 * kv_dim) * 4)?;
        buf.zero_fill();
        if let Some(qb) = q_bias {
            buf.write_slice_at(0, qb.as_bytes())?;
        }
        if let Some(kb) = k_bias {
            buf.write_slice_at(q_dim * 4, kb.as_bytes())?;
        }
        if let Some(vb) = v_bias {
            buf.write_slice_at((q_dim + kv_dim) * 4, vb.as_bytes())?;
        }
        Ok(Some(buf))
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum LogitMode {
        None,
        LastRowOnly,
        AllRows,
    }

    struct ScratchBuffers {
        max_rows: usize,
        tokens: MetalBuffer,
        slot_pos: MetalBuffer,
        h: MetalBuffer,
        norm: MetalBuffer,
        qkv: MetalBuffer,
        q: MetalBuffer,
        attn_out: MetalBuffer,
        splitkv_out: MetalBuffer,
        splitkv_lse: MetalBuffer,
        mlp: MetalBuffer,
        logits: MetalBuffer,
        argmax: MetalBuffer,
        argmax_vals: MetalBuffer,
        argmax_idxs: MetalBuffer,
        dummy: MetalBuffer,
    }

    impl ScratchBuffers {
        #[expect(
            clippy::too_many_arguments,
            reason = "allocates all transformer activation and FlashDecoding split-KV scratch buffers"
        )]
        fn new(
            device: &MetalDevice,
            max_batch: usize,
            hidden: usize,
            num_q_heads: usize,
            head_dim: usize,
            kv_dim: usize,
            intermediate: usize,
            vocab: usize,
        ) -> anyhow::Result<Self> {
            let max_rows = max_batch.max(DEFAULT_PREFILL_CHUNK);
            let q_dim = num_q_heads * head_dim;
            let splitkv_heads = max_batch * num_q_heads * MAX_KV_SPLITS;
            Ok(Self {
                max_rows,
                tokens: device.new_shared_buffer(max_rows * 4)?,
                slot_pos: device.new_shared_buffer(max_rows * 8)?,
                h: device.new_shared_buffer(max_rows * hidden * 4)?,
                norm: device.new_shared_buffer(max_rows * hidden * 4)?,
                qkv: device.new_shared_buffer(max_rows * (q_dim + 2 * kv_dim) * 4)?,
                q: device.new_shared_buffer(max_rows * q_dim * 4)?,
                attn_out: device.new_shared_buffer(max_rows * q_dim * 4)?,
                splitkv_out: device.new_shared_buffer(splitkv_heads * head_dim * 4)?,
                splitkv_lse: device.new_shared_buffer(splitkv_heads * 8)?,
                mlp: device.new_shared_buffer(max_rows * intermediate * 4)?,
                logits: device.new_shared_buffer(max_batch * vocab * 4)?,
                argmax: device.new_shared_buffer(max_batch * 4)?,
                argmax_vals: device.new_shared_buffer(max_batch * ARGMAX_PARTS * 4)?,
                argmax_idxs: device.new_shared_buffer(max_batch * ARGMAX_PARTS * 4)?,
                dummy: device.new_shared_buffer(64)?,
            })
        }
    }

    /// Native Apple Silicon Metal Transformer engine implementing [`BatchModel`].
    pub struct MetalTransformerModel {
        _device: MetalDevice,
        info: MetalDeviceInfo,
        queue: MetalCommandQueue,
        _library: MetalLibrary,
        pipelines: HashMap<&'static str, MetalPipeline>,
        config: TransformerConfig,
        one_plus_weight: bool,
        embed_scale: f32,
        embed_tokens: MetalBuffer,
        layers: Vec<FusedLayerWeights>,
        final_norm: MetalBuffer,
        lm_head: LmHeadWeight,
        summary: MetalLoadSummary,
        kv: MetalKvCache,
        scratch: ScratchBuffers,
        max_batch: usize,
        capacity: usize,
        split_kv_enabled: bool,
        last_gpu_time_secs: f64,
    }

    impl MetalTransformerModel {
        /// Loads a Hugging Face dense transformer checkpoint (`config.json` + `*.safetensors`)
        /// onto Apple Silicon unified memory.
        pub fn load(model_dir: impl AsRef<Path>, opts: MetalLoadOptions) -> anyhow::Result<Self> {
            let device = MetalDevice::system_default()?;
            let weights =
                MetalModelWeights::load_from_dir(&device, model_dir.as_ref(), opts.weight_format)?;
            Self::from_weights(device, weights, opts)
        }

        /// Builds a synthetic [`MetalTransformerModel`] directly in unified memory for
        /// benchmarking real-world dimensions without writing multi-GB temporary files.
        pub fn new_synthetic(
            config: TransformerConfig,
            opts: MetalLoadOptions,
        ) -> anyhow::Result<Self> {
            let device = MetalDevice::system_default()?;
            let weights = MetalModelWeights::new_synthetic(&device, config, opts.weight_format)?;
            Self::from_weights(device, weights, opts)
        }

        fn from_weights(
            device: MetalDevice,
            weights: MetalModelWeights,
            opts: MetalLoadOptions,
        ) -> anyhow::Result<Self> {
            ensure!(opts.max_batch > 0, "max_batch must be positive");
            ensure!(opts.capacity > 0, "capacity must be positive");
            ensure!(
                opts.capacity <= weights.config.max_position_embeddings,
                "requested capacity {} exceeds model max_position_embeddings {}",
                opts.capacity,
                weights.config.max_position_embeddings
            );

            let info = device.info()?;
            let queue = device.new_command_queue()?;
            let library = device.compile_library(EMBEDDED_MSL)?;
            let mut pipelines = HashMap::with_capacity(TRANSFORMER_KERNELS.len());
            for &name in TRANSFORMER_KERNELS {
                let pso = device.new_pipeline(&library, name)?;
                pipelines.insert(name, pso);
            }

            let cfg = &weights.config;
            let head_dim = cfg.head_dim();
            let q_dim = cfg.num_attention_heads * head_dim;
            let kv_dim = cfg.kv_heads() * head_dim;
            let kv_layout = KvCacheLayout::new(
                opts.max_batch,
                cfg.num_hidden_layers,
                opts.capacity,
                cfg.kv_heads(),
                head_dim,
            )?;
            let kv = MetalKvCache::new(&device, kv_layout)?;
            let scratch = ScratchBuffers::new(
                &device,
                opts.max_batch,
                cfg.hidden_size,
                cfg.num_attention_heads,
                head_dim,
                kv_dim,
                weights.intermediate_size,
                cfg.vocab_size,
            )?;

            let MetalModelWeights {
                config,
                one_plus_weight,
                embed_scale,
                embed_tokens,
                layers: raw_layers,
                final_norm,
                lm_head,
                summary,
                ..
            } = weights;
            let mut layers = Vec::with_capacity(raw_layers.len());
            for layer in raw_layers {
                let qkv_proj =
                    fuse_qkv_weights(&device, &layer.q_proj, &layer.k_proj, &layer.v_proj)?;
                let qkv_bias = fuse_qkv_bias(
                    &device,
                    layer.q_bias.as_ref(),
                    layer.k_bias.as_ref(),
                    layer.v_bias.as_ref(),
                    q_dim,
                    kv_dim,
                )?;
                layers.push(FusedLayerWeights {
                    input_layernorm: layer.input_layernorm,
                    qkv_proj,
                    qkv_bias,
                    q_norm: layer.q_norm,
                    k_norm: layer.k_norm,
                    o_proj: layer.o_proj,
                    o_bias: layer.o_bias,
                    post_attention_layernorm: layer.post_attention_layernorm,
                    gate_proj: layer.gate_proj,
                    up_proj: layer.up_proj,
                    down_proj: layer.down_proj,
                });
            }

            Ok(Self {
                _device: device,
                info,
                queue,
                _library: library,
                pipelines,
                config,
                one_plus_weight,
                embed_scale,
                embed_tokens,
                layers,
                final_norm,
                lm_head,
                summary,
                kv,
                scratch,
                max_batch: opts.max_batch,
                capacity: opts.capacity,
                split_kv_enabled: true,
                last_gpu_time_secs: 0.0,
            })
        }

        /// Hardware properties of the active Apple Silicon GPU.
        #[must_use]
        pub const fn device_info(&self) -> &MetalDeviceInfo {
            &self.info
        }

        /// Summary of loaded weights (layer count, weight bytes, format, tied head, QK-norm).
        #[must_use]
        pub const fn load_summary(&self) -> &MetalLoadSummary {
            &self.summary
        }

        /// Total unified-memory bytes allocated for the FP16 KV cache (`k_cache + v_cache`).
        #[must_use]
        pub const fn kv_cache_bytes(&self) -> usize {
            self.kv.total_bytes()
        }

        /// Parsed transformer hyperparameters.
        #[must_use]
        pub const fn config(&self) -> &TransformerConfig {
            &self.config
        }

        /// Weight format used by this loaded model.
        #[must_use]
        pub const fn weight_format(&self) -> MetalWeightFormat {
            self.summary.format
        }

        /// GPU execution duration (seconds) of the most recent forward step.
        #[must_use]
        pub const fn last_gpu_time_secs(&self) -> f64 {
            self.last_gpu_time_secs
        }

        /// Weight bytes streamed from unified memory during a single-token decode step
        /// (1 embedding row + all decoder layer weights + final norm + `lm_head`).
        #[must_use]
        pub fn active_decode_weight_bytes(&self) -> usize {
            let embed_row = self.config.hidden_size * 2;
            let lm_head_bytes = match &self.lm_head {
                LmHeadWeight::TiedEmbedFp16 => self.embed_tokens.byte_len(),
                LmHeadWeight::Owned(w) => w.byte_len(),
            };
            let non_embed = self
                .summary
                .weight_bytes
                .saturating_sub(self.embed_tokens.byte_len());
            match &self.lm_head {
                LmHeadWeight::TiedEmbedFp16 => embed_row + non_embed + lm_head_bytes,
                LmHeadWeight::Owned(_) => embed_row + non_embed,
            }
        }

        /// Prefills `prompt` into `slot` and returns the final position's raw `f32` logits.
        pub fn prefill_slot_logits(
            &mut self,
            slot: usize,
            prompt: &[u32],
        ) -> anyhow::Result<Vec<f32>> {
            self.run_prefill(slot, prompt, false)?;
            self.scratch.logits.read_f32_at(0, self.config.vocab_size)
        }

        /// Advances `slots` by one token each and returns each slot's raw `f32` logits.
        pub fn step_batch_logits(
            &mut self,
            slots: &[usize],
            tokens: &[u32],
        ) -> anyhow::Result<Vec<Vec<f32>>> {
            let positions = self.validate_and_collect_positions(slots, tokens)?;
            self.forward_rows(slots, &positions, tokens, LogitMode::AllRows, false, None)?;
            for (&slot, &pos) in slots.iter().zip(&positions) {
                self.kv.set_position(slot, pos + 1);
            }
            let vocab = self.config.vocab_size;
            let mut out = Vec::with_capacity(slots.len());
            for r in 0..slots.len() {
                out.push(self.scratch.logits.read_f32_at(r * vocab * 4, vocab)?);
            }
            Ok(out)
        }

        /// Enables or disables 2-stage FlashDecoding Split-KV attention (enabled by default for
        /// `kv_len >= 256`; toggling is useful for parity testing and ablation benchmarks).
        pub const fn set_split_kv_enabled(&mut self, enabled: bool) {
            self.split_kv_enabled = enabled;
        }

        /// Forces a slot's KV position to `pos` (for benchmarking decode latency at long contexts
        /// after pre-populating or zero-initializing cache memory).
        pub fn set_slot_position_for_bench(
            &mut self,
            slot: usize,
            pos: usize,
        ) -> anyhow::Result<()> {
            ensure!(slot < self.max_batch, "slot {slot} out of range");
            ensure!(
                pos < self.capacity,
                "position {pos} must be < capacity {}",
                self.capacity
            );
            self.kv.set_position(slot, pos);
            Ok(())
        }

        fn validate_and_collect_positions(
            &self,
            slots: &[usize],
            tokens: &[u32],
        ) -> anyhow::Result<Vec<usize>> {
            ensure!(!slots.is_empty(), "step_batch requires at least one slot");
            ensure!(
                slots.len() == tokens.len(),
                "slots len ({}) != tokens len ({})",
                slots.len(),
                tokens.len()
            );
            ensure!(
                slots.len() <= self.max_batch,
                "batch size {} exceeds max_batch {}",
                slots.len(),
                self.max_batch
            );
            let mut positions = Vec::with_capacity(slots.len());
            for (i, &slot) in slots.iter().enumerate() {
                ensure!(
                    slot < self.max_batch,
                    "slot {slot} exceeds max_batch {}",
                    self.max_batch
                );
                ensure!(
                    !slots[..i].contains(&slot),
                    "duplicate slot {slot} in step_batch"
                );
                let pos = self.kv.position(slot);
                ensure!(
                    pos < self.capacity,
                    "slot {slot} reached KV capacity {}",
                    self.capacity
                );
                positions.push(pos);
            }
            Ok(positions)
        }

        fn run_prefill(
            &mut self,
            slot: usize,
            prompt: &[u32],
            gpu_argmax: bool,
        ) -> anyhow::Result<()> {
            ensure!(
                slot < self.max_batch,
                "slot {slot} exceeds max_batch {}",
                self.max_batch
            );
            ensure!(!prompt.is_empty(), "prefill prompt must not be empty");
            ensure!(
                prompt.len() <= self.capacity,
                "prompt len {} exceeds capacity {}",
                prompt.len(),
                self.capacity
            );
            self.kv.reset_slot(slot);
            let chunk_cap = self.scratch.max_rows;
            let mut start = 0usize;
            let mut total_gpu_secs = 0.0_f64;
            while start < prompt.len() {
                let end = (start + chunk_cap).min(prompt.len());
                let chunk_len = end - start;
                let slots = vec![slot; chunk_len];
                let positions: Vec<usize> = (start..end).collect();
                let is_last = end == prompt.len();
                let logit_mode = if is_last {
                    LogitMode::LastRowOnly
                } else {
                    LogitMode::None
                };
                let prefill_span = (chunk_len > 1).then_some((slot, start));
                self.forward_rows(
                    &slots,
                    &positions,
                    &prompt[start..end],
                    logit_mode,
                    is_last && gpu_argmax,
                    prefill_span,
                )?;
                total_gpu_secs += self.last_gpu_time_secs;
                start = end;
            }
            self.kv.set_position(slot, prompt.len());
            self.last_gpu_time_secs = total_gpu_secs;
            Ok(())
        }

        #[expect(
            clippy::too_many_arguments,
            clippy::too_many_lines,
            reason = "explicit Metal buffer bindings across Fp16, Q4, and Q4G64 GEMV/GEMM dispatch"
        )]
        fn dispatch_linear(
            &self,
            cmd: &mut MetalCommandBatch,
            x: (*mut c_void, usize),
            weight: &MetalLinearWeight,
            bias: Option<&MetalBuffer>,
            residual: Option<(*mut c_void, usize)>,
            out: (*mut c_void, usize),
            rows: u32,
        ) -> anyhow::Result<()> {
            let dummy = (self.scratch.dummy.raw_handle(), 0);
            let b_bias = bias.map_or(dummy, |b| (b.raw_handle(), 0));
            let b_res = residual.unwrap_or(dummy);
            let flags = u32::from(bias.is_some()) | (u32::from(residual.is_some()) << 1);

            match weight {
                MetalLinearWeight::Fp16 {
                    buf,
                    in_features,
                    out_features,
                } => {
                    let params = LinearF16Params {
                        rows,
                        in_features: u32::try_from(*in_features)?,
                        out_features: u32::try_from(*out_features)?,
                        flags,
                    };
                    if rows > 1 {
                        cmd.dispatch(
                            &self.pipelines["siphon_gemm_f16_f32"],
                            &[x, (buf.raw_handle(), 0), b_bias, b_res, out],
                            &params,
                            (
                                u32::try_from(out_features.div_ceil(64))?,
                                rows.div_ceil(64),
                                1,
                            ),
                            (128, 1, 1),
                        )
                    } else {
                        cmd.dispatch(
                            &self.pipelines["siphon_linear_f16_f32"],
                            &[x, (buf.raw_handle(), 0), b_bias, b_res, out],
                            &params,
                            (u32::try_from(out_features.div_ceil(16))?, rows, 1),
                            (32, 8, 1),
                        )
                    }
                }
                MetalLinearWeight::Q4 {
                    buf,
                    in_features,
                    out_features,
                    blocks_per_row,
                } => {
                    let params = Q4LinearExtParams {
                        rows,
                        in_features: u32::try_from(*in_features)?,
                        out_features: u32::try_from(*out_features)?,
                        blocks_per_row: u32::try_from(*blocks_per_row)?,
                        flags,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    if rows > 1 {
                        cmd.dispatch(
                            &self.pipelines["siphon_gemm_q4_f32"],
                            &[x, (buf.raw_handle(), 0), b_bias, b_res, out],
                            &params,
                            (
                                u32::try_from(out_features.div_ceil(64))?,
                                rows.div_ceil(64),
                                1,
                            ),
                            (128, 1, 1),
                        )
                    } else {
                        cmd.dispatch(
                            &self.pipelines["siphon_linear_q4_ext_f32"],
                            &[x, (buf.raw_handle(), 0), b_bias, b_res, out],
                            &params,
                            (u32::try_from(out_features.div_ceil(16))?, rows, 1),
                            (32, 8, 1),
                        )
                    }
                }
                MetalLinearWeight::Q4G64 {
                    qs_buf,
                    sb_buf,
                    in_features,
                    out_features,
                    groups_per_row,
                } => {
                    let params = Q4G64LinearExtParams {
                        rows,
                        in_features: u32::try_from(*in_features)?,
                        out_features: u32::try_from(*out_features)?,
                        groups_per_row: u32::try_from(*groups_per_row)?,
                        flags,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    if rows > 1 {
                        cmd.dispatch(
                            &self.pipelines["siphon_gemm_q4_g64_f32"],
                            &[
                                x,
                                (qs_buf.raw_handle(), 0),
                                (sb_buf.raw_handle(), 0),
                                b_bias,
                                b_res,
                                out,
                            ],
                            &params,
                            (
                                u32::try_from(out_features.div_ceil(64))?,
                                rows.div_ceil(64),
                                1,
                            ),
                            (128, 1, 1),
                        )
                    } else if *out_features <= 2048 {
                        cmd.dispatch(
                            &self.pipelines["siphon_linear_q4_g64_2row_u4_f32"],
                            &[
                                x,
                                (qs_buf.raw_handle(), 0),
                                (sb_buf.raw_handle(), 0),
                                b_bias,
                                b_res,
                                out,
                            ],
                            &params,
                            (u32::try_from(out_features.div_ceil(4))?, rows, 1),
                            (32, 2, 1),
                        )
                    } else {
                        cmd.dispatch(
                            &self.pipelines["siphon_linear_q4_g64_ext_f32"],
                            &[
                                x,
                                (qs_buf.raw_handle(), 0),
                                (sb_buf.raw_handle(), 0),
                                b_bias,
                                b_res,
                                out,
                            ],
                            &params,
                            (u32::try_from(out_features.div_ceil(16))?, rows, 1),
                            (32, 8, 1),
                        )
                    }
                }
            }
        }

        #[expect(
            clippy::too_many_lines,
            reason = "dispatches fused SwiGLU gate+up+SiLU across Fp16, Q4, and Q4G64 GEMV/GEMM"
        )]
        fn dispatch_gate_up_silu(
            &self,
            cmd: &mut MetalCommandBatch,
            x: (*mut c_void, usize),
            gate: &MetalLinearWeight,
            up: &MetalLinearWeight,
            out: (*mut c_void, usize),
            rows: u32,
        ) -> anyhow::Result<()> {
            match (gate, up) {
                (
                    MetalLinearWeight::Fp16 {
                        buf: g_buf,
                        in_features,
                        out_features,
                    },
                    MetalLinearWeight::Fp16 { buf: u_buf, .. },
                ) => {
                    let params = GateUpParams {
                        rows,
                        in_features: u32::try_from(*in_features)?,
                        intermediate_size: u32::try_from(*out_features)?,
                        _pad: 0,
                    };
                    if rows > 1 {
                        cmd.dispatch(
                            &self.pipelines["siphon_fused_gate_up_silu_batch_f16"],
                            &[x, (g_buf.raw_handle(), 0), (u_buf.raw_handle(), 0), out],
                            &params,
                            (
                                u32::try_from(out_features.div_ceil(32))?,
                                rows.div_ceil(64),
                                1,
                            ),
                            (128, 1, 1),
                        )
                    } else {
                        cmd.dispatch(
                            &self.pipelines["siphon_fused_gate_up_silu_f16"],
                            &[x, (g_buf.raw_handle(), 0), (u_buf.raw_handle(), 0), out],
                            &params,
                            (u32::try_from(out_features.div_ceil(8))?, rows, 1),
                            (32, 8, 1),
                        )
                    }
                }
                (
                    MetalLinearWeight::Q4 {
                        buf: g_buf,
                        in_features,
                        out_features,
                        blocks_per_row,
                    },
                    MetalLinearWeight::Q4 { buf: u_buf, .. },
                ) => {
                    let params = GateUpQ4Params {
                        rows,
                        in_features: u32::try_from(*in_features)?,
                        intermediate_size: u32::try_from(*out_features)?,
                        blocks_per_row: u32::try_from(*blocks_per_row)?,
                    };
                    if rows > 1 {
                        cmd.dispatch(
                            &self.pipelines["siphon_fused_gate_up_silu_batch_q4"],
                            &[x, (g_buf.raw_handle(), 0), (u_buf.raw_handle(), 0), out],
                            &params,
                            (
                                u32::try_from(out_features.div_ceil(32))?,
                                rows.div_ceil(64),
                                1,
                            ),
                            (128, 1, 1),
                        )
                    } else {
                        cmd.dispatch(
                            &self.pipelines["siphon_fused_gate_up_silu_q4"],
                            &[x, (g_buf.raw_handle(), 0), (u_buf.raw_handle(), 0), out],
                            &params,
                            (u32::try_from(out_features.div_ceil(8))?, rows, 1),
                            (32, 8, 1),
                        )
                    }
                }
                (
                    MetalLinearWeight::Q4G64 {
                        qs_buf: g_qs,
                        sb_buf: g_sb,
                        in_features,
                        out_features,
                        groups_per_row,
                    },
                    MetalLinearWeight::Q4G64 {
                        qs_buf: u_qs,
                        sb_buf: u_sb,
                        ..
                    },
                ) => {
                    let params = GateUpQ4G64Params {
                        rows,
                        in_features: u32::try_from(*in_features)?,
                        intermediate_size: u32::try_from(*out_features)?,
                        groups_per_row: u32::try_from(*groups_per_row)?,
                    };
                    if rows > 1 {
                        cmd.dispatch(
                            &self.pipelines["siphon_fused_gate_up_silu_batch_q4_g64"],
                            &[
                                x,
                                (g_qs.raw_handle(), 0),
                                (g_sb.raw_handle(), 0),
                                (u_qs.raw_handle(), 0),
                                (u_sb.raw_handle(), 0),
                                out,
                            ],
                            &params,
                            (
                                u32::try_from(out_features.div_ceil(32))?,
                                rows.div_ceil(64),
                                1,
                            ),
                            (128, 1, 1),
                        )
                    } else {
                        cmd.dispatch(
                            &self.pipelines["siphon_fused_gate_up_silu_q4_g64"],
                            &[
                                x,
                                (g_qs.raw_handle(), 0),
                                (g_sb.raw_handle(), 0),
                                (u_qs.raw_handle(), 0),
                                (u_sb.raw_handle(), 0),
                                out,
                            ],
                            &params,
                            (u32::try_from(out_features.div_ceil(8))?, rows, 1),
                            (32, 8, 1),
                        )
                    }
                }
                _ => bail!("mismatched gate_proj / up_proj weight storage formats"),
            }
        }

        #[expect(
            clippy::too_many_lines,
            reason = "single-command-buffer transformer forward pass across all decoder layers"
        )]
        fn forward_rows(
            &mut self,
            slots: &[usize],
            positions: &[usize],
            tokens: &[u32],
            logit_mode: LogitMode,
            gpu_argmax: bool,
            prefill_span: Option<(usize, usize)>,
        ) -> anyhow::Result<()> {
            let rows = tokens.len();
            ensure!(rows > 0 && rows <= self.scratch.max_rows);
            let rows_u32 = u32::try_from(rows)?;
            let is_batched_prefill = prefill_span.is_some() && rows > 1;
            let max_kv_len = positions.iter().copied().max().unwrap_or(0) + 1;
            let use_split_kv = prefill_span.is_none()
                && self.split_kv_enabled
                && max_kv_len >= SPLIT_KV_MIN_SEQ
                && rows <= self.max_batch;
            let split_kv_splits = if use_split_kv {
                (max_kv_len / 64).clamp(2, MAX_KV_SPLITS)
            } else {
                1
            };

            // Upload token IDs and packed (slot, pos) pairs directly into unified memory.
            self.scratch.tokens.write_slice(tokens)?;
            let mut slot_pos_packed = Vec::with_capacity(rows * 2);
            for (&s, &p) in slots.iter().zip(positions) {
                slot_pos_packed.push(u32::try_from(s)?);
                slot_pos_packed.push(u32::try_from(p)?);
            }
            self.scratch.slot_pos.write_slice(&slot_pos_packed)?;

            let cfg = &self.config;
            let hidden = cfg.hidden_size;
            let hidden_u32 = u32::try_from(hidden)?;
            let vocab = cfg.vocab_size;
            let vocab_u32 = u32::try_from(vocab)?;
            let num_q_heads_u32 = u32::try_from(cfg.num_attention_heads)?;
            let num_kv_heads_u32 = u32::try_from(cfg.kv_heads())?;
            let head_dim_u32 = u32::try_from(cfg.head_dim())?;
            let num_layers_u32 = u32::try_from(cfg.num_hidden_layers)?;
            let capacity_u32 = u32::try_from(self.capacity)?;
            let one_plus = u32::from(self.one_plus_weight);

            let b_tok = (self.scratch.tokens.raw_handle(), 0);
            let b_slot_pos = (self.scratch.slot_pos.raw_handle(), 0);
            let b_h = (self.scratch.h.raw_handle(), 0);
            let b_norm = (self.scratch.norm.raw_handle(), 0);
            let b_qkv = (self.scratch.qkv.raw_handle(), 0);
            let b_q = (self.scratch.q.raw_handle(), 0);
            let b_attn = (self.scratch.attn_out.raw_handle(), 0);
            let b_splitkv_out = (self.scratch.splitkv_out.raw_handle(), 0);
            let b_splitkv_lse = (self.scratch.splitkv_lse.raw_handle(), 0);
            let b_mlp = (self.scratch.mlp.raw_handle(), 0);
            let b_logits = (self.scratch.logits.raw_handle(), 0);
            let b_argmax = (self.scratch.argmax.raw_handle(), 0);
            let b_argmax_vals = (self.scratch.argmax_vals.raw_handle(), 0);
            let b_argmax_idxs = (self.scratch.argmax_idxs.raw_handle(), 0);
            let b_dummy = (self.scratch.dummy.raw_handle(), 0);
            let key_cache = (self.kv.k_handle(), 0);
            let val_cache = (self.kv.v_handle(), 0);

            let mut cmd = self.queue.begin_batch()?;

            // 1. Token embedding lookup (F16 -> F32)
            let embed_params = EmbedF16Params {
                rows: rows_u32,
                vocab_size: vocab_u32,
                hidden_size: hidden_u32,
                scale: self.embed_scale,
            };
            if is_batched_prefill {
                let embed_grid_x = if hidden.is_multiple_of(4) {
                    (hidden / 4).div_ceil(256)
                } else {
                    hidden.div_ceil(256)
                };
                cmd.dispatch(
                    &self.pipelines["siphon_embed_batch_f16_to_f32"],
                    &[b_tok, (self.embed_tokens.raw_handle(), 0), b_h],
                    &embed_params,
                    (u32::try_from(embed_grid_x)?, rows_u32, 1),
                    (256, 1, 1),
                )?;
            } else {
                cmd.dispatch(
                    &self.pipelines["siphon_embed_f16_to_f32"],
                    &[b_tok, (self.embed_tokens.raw_handle(), 0), b_h],
                    &embed_params,
                    (u32::try_from(hidden.div_ceil(256))?, rows_u32, 1),
                    (256, 1, 1),
                )?;
            }

            let rms_params = RmsNormParams {
                rows: rows_u32,
                cols: hidden_u32,
                eps: cfg.rms_norm_eps,
                one_plus_weight: one_plus,
            };
            let rms_kernel = if is_batched_prefill {
                "siphon_rmsnorm_batch_f32"
            } else {
                "siphon_rmsnorm_f32"
            };

            // 2. All decoder layers in one command buffer + concurrent compute encoder
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                // Input RMSNorm
                cmd.barrier()?;
                cmd.dispatch(
                    &self.pipelines[rms_kernel],
                    &[b_h, (layer.input_layernorm.raw_handle(), 0), b_norm],
                    &rms_params,
                    (rows_u32, 1, 1),
                    (256, 1, 1),
                )?;

                // Horizontally fused Q || K || V projection (1 dispatch instead of 3!)
                cmd.barrier()?;
                self.dispatch_linear(
                    &mut cmd,
                    b_norm,
                    &layer.qkv_proj,
                    layer.qkv_bias.as_ref(),
                    None,
                    b_qkv,
                    rows_u32,
                )?;

                // Optional QK-RMSNorm + NeoX RoPE + F16 KV Cache Write directly from fused `qkv`
                cmd.barrier()?;
                let has_qk_norm = layer.q_norm.is_some() && layer.k_norm.is_some();
                let q_norm_buf = layer
                    .q_norm
                    .as_ref()
                    .map_or(b_dummy, |b| (b.raw_handle(), 0));
                let k_norm_buf = layer
                    .k_norm
                    .as_ref()
                    .map_or(b_dummy, |b| (b.raw_handle(), 0));
                let rope_params = RopeKvParams {
                    rows: rows_u32,
                    num_q_heads: num_q_heads_u32,
                    num_kv_heads: num_kv_heads_u32,
                    head_dim: head_dim_u32,
                    num_layers: num_layers_u32,
                    layer_idx: u32::try_from(layer_idx)?,
                    capacity: capacity_u32,
                    flags: u32::from(has_qk_norm) | (one_plus << 1),
                    rope_theta: cfg.rope_theta as f32,
                    rms_eps: cfg.rms_norm_eps,
                    _p0: 0,
                    _p1: 0,
                };
                let rope_kernel = if head_dim_u32 == 128 {
                    "siphon_rope_kv_write_qkv_128_f16"
                } else {
                    "siphon_rope_kv_write_qkv_f16"
                };
                cmd.dispatch(
                    &self.pipelines[rope_kernel],
                    &[
                        b_qkv, b_q, q_norm_buf, k_norm_buf, key_cache, val_cache, b_slot_pos,
                    ],
                    &rope_params,
                    (num_q_heads_u32 + num_kv_heads_u32, rows_u32, 1),
                    (32, 1, 1),
                )?;

                // GQA attention reading F16 KV cache (tiled causal prefill, 2-stage FlashDecoding
                // Split-KV for long contexts, 1-SG zero-TG-barrier fast path for short ctx < 32,
                // or 8-SG online-softmax decode)
                cmd.barrier()?;
                if let Some((slot, pos0)) = prefill_span.filter(|_| rows > 1) {
                    let prefill_params = GqaPrefillParams {
                        rows: rows_u32,
                        num_q_heads: num_q_heads_u32,
                        num_kv_heads: num_kv_heads_u32,
                        head_dim: head_dim_u32,
                        num_layers: num_layers_u32,
                        layer_idx: u32::try_from(layer_idx)?,
                        capacity: capacity_u32,
                        slot: u32::try_from(slot)?,
                        pos0: u32::try_from(pos0)?,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    cmd.dispatch(
                        &self.pipelines["siphon_gqa_prefill_attn_f16"],
                        &[b_q, key_cache, val_cache, b_attn],
                        &prefill_params,
                        (num_q_heads_u32, rows_u32.div_ceil(4), 1),
                        (32, 4, 1),
                    )?;
                } else if use_split_kv {
                    let splits_u32 = u32::try_from(split_kv_splits)?;
                    let split_params = GqaSplitKvParams {
                        rows: rows_u32,
                        num_q_heads: num_q_heads_u32,
                        num_kv_heads: num_kv_heads_u32,
                        head_dim: head_dim_u32,
                        num_layers: num_layers_u32,
                        layer_idx: u32::try_from(layer_idx)?,
                        capacity: capacity_u32,
                        num_splits: splits_u32,
                    };
                    let use_gqa4 = num_q_heads_u32 == num_kv_heads_u32 * 4
                        && head_dim_u32 <= 128
                        && head_dim_u32.is_multiple_of(4);
                    if use_gqa4 {
                        cmd.dispatch(
                            &self.pipelines["siphon_gqa_decode_splitkv_gqa4_part_f16"],
                            &[
                                b_q,
                                key_cache,
                                val_cache,
                                b_slot_pos,
                                b_splitkv_out,
                                b_splitkv_lse,
                            ],
                            &split_params,
                            (num_kv_heads_u32, splits_u32, rows_u32),
                            (32, 1, 1),
                        )?;
                    } else {
                        cmd.dispatch(
                            &self.pipelines["siphon_gqa_decode_splitkv_part_f16"],
                            &[
                                b_q,
                                key_cache,
                                val_cache,
                                b_slot_pos,
                                b_splitkv_out,
                                b_splitkv_lse,
                            ],
                            &split_params,
                            (num_q_heads_u32, splits_u32, rows_u32),
                            (32, 1, 1),
                        )?;
                    }
                    cmd.barrier()?;
                    cmd.dispatch(
                        &self.pipelines["siphon_gqa_decode_splitkv_reduce_f32"],
                        &[b_splitkv_out, b_splitkv_lse, b_attn],
                        &split_params,
                        (num_q_heads_u32, rows_u32, 1),
                        (32, 1, 1),
                    )?;
                } else {
                    let attn_params = GqaDecodeParams {
                        rows: rows_u32,
                        num_q_heads: num_q_heads_u32,
                        num_kv_heads: num_kv_heads_u32,
                        head_dim: head_dim_u32,
                        num_layers: num_layers_u32,
                        layer_idx: u32::try_from(layer_idx)?,
                        capacity: capacity_u32,
                        _pad: 0,
                    };
                    if max_kv_len < 32 {
                        cmd.dispatch(
                            &self.pipelines["siphon_gqa_decode_attn_1sg_f16"],
                            &[b_q, key_cache, val_cache, b_slot_pos, b_attn],
                            &attn_params,
                            (num_q_heads_u32, rows_u32, 1),
                            (32, 1, 1),
                        )?;
                    } else {
                        cmd.dispatch(
                            &self.pipelines["siphon_gqa_decode_attn_f16"],
                            &[b_q, key_cache, val_cache, b_slot_pos, b_attn],
                            &attn_params,
                            (num_q_heads_u32, rows_u32, 1),
                            (32, 8, 1),
                        )?;
                    }
                }

                // Fused O-proj + residual add (in-place onto h)
                cmd.barrier()?;
                self.dispatch_linear(
                    &mut cmd,
                    b_attn,
                    &layer.o_proj,
                    layer.o_bias.as_ref(),
                    Some(b_h),
                    b_h,
                    rows_u32,
                )?;

                // Post-attention RMSNorm
                cmd.barrier()?;
                cmd.dispatch(
                    &self.pipelines[rms_kernel],
                    &[
                        b_h,
                        (layer.post_attention_layernorm.raw_handle(), 0),
                        b_norm,
                    ],
                    &rms_params,
                    (rows_u32, 1, 1),
                    (256, 1, 1),
                )?;

                // Fused SwiGLU gate + up + SiLU*Mul
                cmd.barrier()?;
                self.dispatch_gate_up_silu(
                    &mut cmd,
                    b_norm,
                    &layer.gate_proj,
                    &layer.up_proj,
                    b_mlp,
                    rows_u32,
                )?;

                // Fused down-proj + residual add (in-place onto h)
                cmd.barrier()?;
                self.dispatch_linear(
                    &mut cmd,
                    b_mlp,
                    &layer.down_proj,
                    None,
                    Some(b_h),
                    b_h,
                    rows_u32,
                )?;
            }

            // 3. Final RMSNorm + LM Head (+ optional parallel GPU argmax)
            let (logit_rows, h_offset) = match logit_mode {
                LogitMode::None => (0u32, 0usize),
                LogitMode::LastRowOnly => (1u32, (rows - 1) * hidden * 4),
                LogitMode::AllRows => (rows_u32, 0usize),
            };
            if logit_rows > 0 {
                cmd.barrier()?;
                let final_rms_params = RmsNormParams {
                    rows: logit_rows,
                    cols: hidden_u32,
                    eps: cfg.rms_norm_eps,
                    one_plus_weight: one_plus,
                };
                cmd.dispatch(
                    &self.pipelines["siphon_rmsnorm_f32"],
                    &[
                        (self.scratch.h.raw_handle(), h_offset),
                        (self.final_norm.raw_handle(), 0),
                        b_norm,
                    ],
                    &final_rms_params,
                    (logit_rows, 1, 1),
                    (256, 1, 1),
                )?;

                cmd.barrier()?;
                match &self.lm_head {
                    LmHeadWeight::TiedEmbedFp16 => {
                        let lm_params = LinearF16Params {
                            rows: logit_rows,
                            in_features: hidden_u32,
                            out_features: vocab_u32,
                            flags: 0,
                        };
                        if logit_rows > 1 {
                            cmd.dispatch(
                                &self.pipelines["siphon_gemm_f16_f32"],
                                &[
                                    b_norm,
                                    (self.embed_tokens.raw_handle(), 0),
                                    b_dummy,
                                    b_dummy,
                                    b_logits,
                                ],
                                &lm_params,
                                (
                                    u32::try_from(vocab.div_ceil(64))?,
                                    logit_rows.div_ceil(64),
                                    1,
                                ),
                                (128, 1, 1),
                            )?;
                        } else {
                            cmd.dispatch(
                                &self.pipelines["siphon_linear_f16_f32"],
                                &[
                                    b_norm,
                                    (self.embed_tokens.raw_handle(), 0),
                                    b_dummy,
                                    b_dummy,
                                    b_logits,
                                ],
                                &lm_params,
                                (u32::try_from(vocab.div_ceil(16))?, logit_rows, 1),
                                (32, 8, 1),
                            )?;
                        }
                    }
                    LmHeadWeight::Owned(w) => {
                        self.dispatch_linear(
                            &mut cmd, b_norm, w, None, None, b_logits, logit_rows,
                        )?;
                    }
                }

                if gpu_argmax {
                    cmd.barrier()?;
                    if vocab > 4096 {
                        let ap = ArgmaxPartParams {
                            rows: logit_rows,
                            vocab_size: vocab_u32,
                            num_parts: u32::try_from(ARGMAX_PARTS)?,
                            _pad: 0,
                        };
                        cmd.dispatch(
                            &self.pipelines["siphon_argmax_part_f32"],
                            &[b_logits, b_argmax_vals, b_argmax_idxs],
                            &ap,
                            (u32::try_from(ARGMAX_PARTS)?, logit_rows, 1),
                            (256, 1, 1),
                        )?;
                        cmd.barrier()?;
                        cmd.dispatch(
                            &self.pipelines["siphon_argmax_reduce_f32"],
                            &[b_argmax_vals, b_argmax_idxs, b_argmax],
                            &ap,
                            (logit_rows, 1, 1),
                            (128, 1, 1),
                        )?;
                    } else {
                        let sample_params = SampleParams {
                            rows: logit_rows,
                            vocab_size: vocab_u32,
                            _p0: 0,
                            _p1: 0,
                        };
                        cmd.dispatch(
                            &self.pipelines["siphon_sample_argmax_f32"],
                            &[b_logits, b_argmax],
                            &sample_params,
                            (logit_rows, 1, 1),
                            (256, 1, 1),
                        )?;
                    }
                }
            }

            self.last_gpu_time_secs = cmd
                .commit_and_wait()
                .context("Metal transformer forward pass failed")?;
            Ok(())
        }
    }

    impl BatchModel for MetalTransformerModel {
        type Sampling = SamplingParams;

        fn name(&self) -> &'static str {
            "metal-transformer"
        }

        fn max_batch(&self) -> usize {
            self.max_batch
        }

        fn capacity(&self) -> usize {
            self.capacity
        }

        fn has_spec(&self) -> bool {
            false
        }

        fn make_sampling(&self, sampling: SamplingParams) -> anyhow::Result<Self::Sampling> {
            validate_sampling(sampling)
        }

        fn prefill_slot(
            &mut self,
            slot: usize,
            prompt: &[u32],
            sampling: Self::Sampling,
        ) -> anyhow::Result<u32> {
            let gpu_argmax = sampling.is_greedy();
            self.run_prefill(slot, prompt, gpu_argmax)?;
            if gpu_argmax {
                Ok(self.scratch.argmax.read_u32_at(0, 1)?[0])
            } else {
                let logits = self.scratch.logits.read_f32_at(0, self.config.vocab_size)?;
                sample_from_logits(&logits, sampling, u32::try_from(prompt.len())?)
            }
        }

        fn slot_position(&self, slot: usize) -> usize {
            self.kv.position(slot)
        }

        fn spec_step_slot0(
            &mut self,
            _token: u32,
            _max_remaining: usize,
            _sampling: Self::Sampling,
        ) -> anyhow::Result<SpecStepOutput> {
            bail!("speculative decoding is not supported by the metal-transformer backend")
        }

        fn step_batch(
            &mut self,
            slots: &[usize],
            tokens: &[u32],
            samplings: &[Self::Sampling],
        ) -> anyhow::Result<Vec<u32>> {
            ensure!(
                slots.len() == samplings.len(),
                "slots len ({}) != samplings len ({})",
                slots.len(),
                samplings.len()
            );
            let positions = self.validate_and_collect_positions(slots, tokens)?;
            let all_greedy = samplings.iter().all(|s| s.is_greedy());
            self.forward_rows(
                slots,
                &positions,
                tokens,
                LogitMode::AllRows,
                all_greedy,
                None,
            )?;

            let next_tokens = if all_greedy {
                self.scratch.argmax.read_u32_at(0, slots.len())?
            } else {
                let vocab = self.config.vocab_size;
                let mut out = Vec::with_capacity(slots.len());
                for (r, (&pos, &sampling)) in positions.iter().zip(samplings).enumerate() {
                    let logits = self.scratch.logits.read_f32_at(r * vocab * 4, vocab)?;
                    out.push(sample_from_logits(
                        &logits,
                        sampling,
                        u32::try_from(pos + 1)?,
                    )?);
                }
                out
            };

            for (&slot, &pos) in slots.iter().zip(&positions) {
                self.kv.set_position(slot, pos + 1);
            }
            Ok(next_tokens)
        }

        fn release_slot(&mut self, slot: usize) {
            self.kv.reset_slot(slot);
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod stub_impl {
    use std::path::Path;

    use anyhow::bail;
    use siphon::{BatchModel, SamplingParams, SpecStepOutput, TransformerConfig};

    use super::{MetalLoadOptions, validate_sampling};

    const UNSUPPORTED_MSG: &str = "siphon-metal requires Apple Silicon macOS";

    /// Non-macOS stub for [`MetalTransformerModel`].
    pub struct MetalTransformerModel {
        _private: (),
    }

    impl MetalTransformerModel {
        /// Always returns an informative error on non-macOS targets.
        pub fn load(_model_dir: impl AsRef<Path>, _opts: MetalLoadOptions) -> anyhow::Result<Self> {
            bail!("{UNSUPPORTED_MSG}");
        }

        /// Always returns an informative error on non-macOS targets.
        pub fn new_synthetic(
            _config: TransformerConfig,
            _opts: MetalLoadOptions,
        ) -> anyhow::Result<Self> {
            bail!("{UNSUPPORTED_MSG}");
        }
    }

    impl BatchModel for MetalTransformerModel {
        type Sampling = SamplingParams;

        fn name(&self) -> &'static str {
            "metal-transformer"
        }

        fn max_batch(&self) -> usize {
            0
        }

        fn capacity(&self) -> usize {
            0
        }

        fn has_spec(&self) -> bool {
            false
        }

        fn make_sampling(&self, sampling: SamplingParams) -> anyhow::Result<Self::Sampling> {
            validate_sampling(sampling)
        }

        fn prefill_slot(
            &mut self,
            _slot: usize,
            _prompt: &[u32],
            _sampling: Self::Sampling,
        ) -> anyhow::Result<u32> {
            bail!("{UNSUPPORTED_MSG}");
        }

        fn slot_position(&self, _slot: usize) -> usize {
            0
        }

        fn spec_step_slot0(
            &mut self,
            _token: u32,
            _max_remaining: usize,
            _sampling: Self::Sampling,
        ) -> anyhow::Result<SpecStepOutput> {
            bail!("{UNSUPPORTED_MSG}");
        }

        fn step_batch(
            &mut self,
            _slots: &[usize],
            _tokens: &[u32],
            _samplings: &[Self::Sampling],
        ) -> anyhow::Result<Vec<u32>> {
            bail!("{UNSUPPORTED_MSG}");
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos_impl::MetalTransformerModel;

#[cfg(not(target_os = "macos"))]
pub use stub_impl::MetalTransformerModel;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_greedy_and_seeded_determinism() {
        let logits = vec![-1.0_f32, 2.5, 2.5, 0.5, 1.2];
        // Greedy breaks ties to the smaller token ID.
        assert_eq!(
            sample_from_logits(&logits, SamplingParams::GREEDY, 0).unwrap(),
            1
        );

        let params = SamplingParams {
            temperature: 0.8,
            top_k: 3,
            top_p: 0.9,
            min_p: 0.05,
            seed: 42,
        };
        let a = sample_from_logits(&logits, params, 7).unwrap();
        let b = sample_from_logits(&logits, params, 7).unwrap();
        assert_eq!(a, b);
        assert!(matches!(a, 1 | 2 | 4));
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn non_macos_model_stub_errors_cleanly() {
        let err = MetalTransformerModel::load("/tmp/nonexistent", MetalLoadOptions::default())
            .err()
            .expect("stub must error");
        assert!(err.to_string().contains("Apple Silicon macOS"));
    }

    #[cfg(target_os = "macos")]
    mod macos_e2e_tests {
        use std::{
            collections::BTreeMap,
            fs,
            path::{Path, PathBuf},
        };

        use half::{bf16, f16};
        use safetensors::{Dtype, tensor::TensorView};
        use siphon::{BatchModel, SamplingParams, TransformerConfig};

        use super::*;

        struct CpuLayer {
            in_norm: Vec<f32>,
            q_w: Vec<f32>,
            q_b: Option<Vec<f32>>,
            k_w: Vec<f32>,
            k_b: Option<Vec<f32>>,
            v_w: Vec<f32>,
            v_b: Option<Vec<f32>>,
            q_norm: Option<Vec<f32>>,
            k_norm: Option<Vec<f32>>,
            o_w: Vec<f32>,
            o_b: Option<Vec<f32>>,
            post_norm: Vec<f32>,
            gate_w: Vec<f32>,
            up_w: Vec<f32>,
            down_w: Vec<f32>,
        }

        struct CpuRefTransformer {
            cfg: TransformerConfig,
            embed: Vec<f32>,
            layers: Vec<CpuLayer>,
            final_norm: Vec<f32>,
            lm_head: Vec<f32>,
            // [slot][layer][pos][kv_head * head_dim]
            k_cache: Vec<Vec<Vec<Vec<f32>>>>,
            v_cache: Vec<Vec<Vec<Vec<f32>>>>,
        }

        impl CpuRefTransformer {
            fn new(
                cfg: TransformerConfig,
                max_batch: usize,
                embed: Vec<f32>,
                layers: Vec<CpuLayer>,
                final_norm: Vec<f32>,
                lm_head: Vec<f32>,
            ) -> Self {
                let num_layers = cfg.num_hidden_layers;
                let k_cache = (0..max_batch)
                    .map(|_| (0..num_layers).map(|_| Vec::new()).collect())
                    .collect();
                let v_cache = (0..max_batch)
                    .map(|_| (0..num_layers).map(|_| Vec::new()).collect())
                    .collect();
                Self {
                    cfg,
                    embed,
                    layers,
                    final_norm,
                    lm_head,
                    k_cache,
                    v_cache,
                }
            }

            fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
                let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
                let inv = 1.0 / (mean_sq + eps).sqrt();
                x.iter().zip(w).map(|(&xi, &wi)| xi * inv * wi).collect()
            }

            fn linear(x: &[f32], w: &[f32], bias: Option<&[f32]>, out_dim: usize) -> Vec<f32> {
                let in_dim = x.len();
                let mut out = vec![0.0_f32; out_dim];
                for o in 0..out_dim {
                    let row = &w[o * in_dim..(o + 1) * in_dim];
                    let mut sum = 0.0_f32;
                    for i in 0..in_dim {
                        sum += x[i] * row[i];
                    }
                    if let Some(b) = bias {
                        sum += b[o];
                    }
                    out[o] = sum;
                }
                out
            }

            fn apply_rope_neox(vec: &mut [f32], pos: usize, head_dim: usize, rope_theta: f64) {
                let half = head_dim / 2;
                for h in 0..(vec.len() / head_dim) {
                    let base = h * head_dim;
                    for i in 0..half {
                        let freq = rope_theta.powf(-2.0 * (i as f64) / (head_dim as f64));
                        let angle = (pos as f64) * freq;
                        let (sin_a, cos_a) = (angle.sin() as f32, angle.cos() as f32);
                        let x0 = vec[base + i];
                        let x1 = vec[base + i + half];
                        vec[base + i] = x0 * cos_a - x1 * sin_a;
                        vec[base + i + half] = x0 * sin_a + x1 * cos_a;
                    }
                }
            }

            fn step_token(&mut self, slot: usize, token: u32) -> Vec<f32> {
                let h_dim = self.cfg.hidden_size;
                let n_q = self.cfg.num_attention_heads;
                let n_kv = self.cfg.kv_heads();
                let hd = self.cfg.head_dim();
                let inter = self.cfg.intermediate_size.unwrap();
                let eps = self.cfg.rms_norm_eps;
                let pos = self.k_cache[slot][0].len();

                let mut hidden_state =
                    self.embed[token as usize * h_dim..(token as usize + 1) * h_dim].to_vec();

                for (l, layer) in self.layers.iter().enumerate() {
                    let norm = Self::rmsnorm(&hidden_state, &layer.in_norm, eps);
                    let mut q_buf = Self::linear(&norm, &layer.q_w, layer.q_b.as_deref(), n_q * hd);
                    let mut k_buf =
                        Self::linear(&norm, &layer.k_w, layer.k_b.as_deref(), n_kv * hd);
                    let v_buf = Self::linear(&norm, &layer.v_w, layer.v_b.as_deref(), n_kv * hd);

                    if let (Some(qn), Some(kn)) = (&layer.q_norm, &layer.k_norm) {
                        for head in 0..n_q {
                            let normed = Self::rmsnorm(&q_buf[head * hd..(head + 1) * hd], qn, eps);
                            q_buf[head * hd..(head + 1) * hd].copy_from_slice(&normed);
                        }
                        for head in 0..n_kv {
                            let normed = Self::rmsnorm(&k_buf[head * hd..(head + 1) * hd], kn, eps);
                            k_buf[head * hd..(head + 1) * hd].copy_from_slice(&normed);
                        }
                    }

                    Self::apply_rope_neox(&mut q_buf, pos, hd, self.cfg.rope_theta);
                    Self::apply_rope_neox(&mut k_buf, pos, hd, self.cfg.rope_theta);

                    self.k_cache[slot][l].push(k_buf);
                    self.v_cache[slot][l].push(v_buf);

                    let group = n_q / n_kv;
                    let scale = 1.0 / (hd as f32).sqrt();
                    let kv_len = self.k_cache[slot][l].len();
                    let mut attn_out = vec![0.0_f32; n_q * hd];

                    for qh in 0..n_q {
                        let kvh = qh / group;
                        let q_vec = &q_buf[qh * hd..(qh + 1) * hd];
                        let mut scores = Vec::with_capacity(kv_len);
                        let mut max_s = f32::NEG_INFINITY;
                        for k_row in &self.k_cache[slot][l] {
                            let k_vec = &k_row[kvh * hd..(kvh + 1) * hd];
                            let dot: f32 = q_vec.iter().zip(k_vec).map(|(&a, &b)| a * b).sum();
                            let score = dot * scale;
                            max_s = max_s.max(score);
                            scores.push(score);
                        }
                        let mut denom = 0.0_f32;
                        for score in &mut scores {
                            *score = (*score - max_s).exp();
                            denom += *score;
                        }
                        for (t, &prob) in scores.iter().enumerate() {
                            let weight = prob / denom;
                            let v_vec = &self.v_cache[slot][l][t][kvh * hd..(kvh + 1) * hd];
                            for d in 0..hd {
                                attn_out[qh * hd + d] += weight * v_vec[d];
                            }
                        }
                    }

                    let o_proj = Self::linear(&attn_out, &layer.o_w, layer.o_b.as_deref(), h_dim);
                    for i in 0..h_dim {
                        hidden_state[i] += o_proj[i];
                    }

                    let norm2 = Self::rmsnorm(&hidden_state, &layer.post_norm, eps);
                    let gate = Self::linear(&norm2, &layer.gate_w, None, inter);
                    let up = Self::linear(&norm2, &layer.up_w, None, inter);
                    let mlp_mid: Vec<f32> = gate
                        .iter()
                        .zip(&up)
                        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                        .collect();
                    let down = Self::linear(&mlp_mid, &layer.down_w, None, h_dim);
                    for i in 0..h_dim {
                        hidden_state[i] += down[i];
                    }
                }

                let final_h = Self::rmsnorm(&hidden_state, &self.final_norm, eps);
                Self::linear(&final_h, &self.lm_head, None, self.cfg.vocab_size)
            }

            fn prefill(&mut self, slot: usize, prompt: &[u32]) -> Vec<f32> {
                for l in 0..self.cfg.num_hidden_layers {
                    self.k_cache[slot][l].clear();
                    self.v_cache[slot][l].clear();
                }
                let mut logits = Vec::new();
                for &tok in prompt {
                    logits = self.step_token(slot, tok);
                }
                logits
            }
        }

        struct DetRng(u64);
        impl DetRng {
            fn next_f32(&mut self, scale: f32) -> f32 {
                self.0 = self
                    .0
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((self.0 >> 40) as u32) as f32 / ((1u32 << 24) as f32);
                (u - 0.5) * 2.0 * scale
            }
        }

        fn encode_storage(vals: &[f32], dtype: Dtype) -> (Vec<u8>, Vec<f32>) {
            match dtype {
                Dtype::BF16 => {
                    let mut bytes = Vec::with_capacity(vals.len() * 2);
                    let mut rounded = Vec::with_capacity(vals.len());
                    for &v in vals {
                        let b = bf16::from_f32(v);
                        bytes.extend_from_slice(&b.to_le_bytes());
                        rounded.push(b.to_f32());
                    }
                    (bytes, rounded)
                }
                Dtype::F16 => {
                    let mut bytes = Vec::with_capacity(vals.len() * 2);
                    let mut rounded = Vec::with_capacity(vals.len());
                    for &v in vals {
                        let h = f16::from_f32(v);
                        bytes.extend_from_slice(&h.to_le_bytes());
                        rounded.push(h.to_f32());
                    }
                    (bytes, rounded)
                }
                Dtype::F32 => {
                    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                    (bytes, vals.to_vec())
                }
                _ => unreachable!(),
            }
        }

        fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
            let mut dot = 0.0_f64;
            let mut na = 0.0_f64;
            let mut nb = 0.0_f64;
            for (&x, &y) in a.iter().zip(b) {
                dot += f64::from(x) * f64::from(y);
                na += f64::from(x) * f64::from(x);
                nb += f64::from(y) * f64::from(y);
            }
            (dot / (na.sqrt() * nb.sqrt())) as f32
        }

        fn argmax(logits: &[f32]) -> u32 {
            logits
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                    if v > bv { (i, v) } else { (bi, bv) }
                })
                .0 as u32
        }

        #[expect(
            clippy::too_many_lines,
            reason = "generates a complete multi-layer HF safetensors + config.json checkpoint for tests"
        )]
        fn write_test_checkpoint(
            dir: &Path,
            cfg: &TransformerConfig,
            dtype: Dtype,
            with_qk_norm: bool,
            with_qkv_bias: bool,
            seed: u64,
        ) -> CpuRefTransformer {
            let _ = fs::remove_dir_all(dir);
            fs::create_dir_all(dir).unwrap();

            let cfg_json = serde_json::json!({
                "model_type": cfg.model_type,
                "hidden_size": cfg.hidden_size,
                "num_hidden_layers": cfg.num_hidden_layers,
                "vocab_size": cfg.vocab_size,
                "num_attention_heads": cfg.num_attention_heads,
                "num_key_value_heads": cfg.num_key_value_heads,
                "head_dim": cfg.head_dim,
                "intermediate_size": cfg.intermediate_size,
                "max_position_embeddings": cfg.max_position_embeddings,
                "rms_norm_eps": cfg.rms_norm_eps,
                "rope_theta": cfg.rope_theta,
                "tie_word_embeddings": cfg.tie_word_embeddings,
            });
            fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();

            let mut rng = DetRng(seed);
            let mut raw_tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();

            let h = cfg.hidden_size;
            let n_q = cfg.num_attention_heads;
            let n_kv = cfg.kv_heads();
            let hd = cfg.head_dim();
            let q_dim = n_q * hd;
            let kv_dim = n_kv * hd;
            let inter = cfg.intermediate_size.unwrap();
            let vocab = cfg.vocab_size;

            let mut add = |name: String, shape: Vec<usize>, vals: Vec<f32>| -> Vec<f32> {
                let (bytes, rounded) = encode_storage(&vals, dtype);
                raw_tensors.insert(name, (shape, bytes));
                rounded
            };

            let embed_raw: Vec<f32> = (0..vocab * h).map(|_| rng.next_f32(0.5)).collect();
            let embed = add(
                "model.embed_tokens.weight".to_owned(),
                vec![vocab, h],
                embed_raw,
            );

            // Standard Transformer / Xavier-like weight scaling so residual branches stay well-conditioned.
            let proj_scale = 0.08_f32;
            let res_scale = 0.04_f32;
            let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
            for i in 0..cfg.num_hidden_layers {
                let pfx = format!("model.layers.{i}");
                let in_norm = add(
                    format!("{pfx}.input_layernorm.weight"),
                    vec![h],
                    (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect(),
                );
                let q_w = add(
                    format!("{pfx}.self_attn.q_proj.weight"),
                    vec![q_dim, h],
                    (0..q_dim * h).map(|_| rng.next_f32(proj_scale)).collect(),
                );
                let k_w = add(
                    format!("{pfx}.self_attn.k_proj.weight"),
                    vec![kv_dim, h],
                    (0..kv_dim * h).map(|_| rng.next_f32(proj_scale)).collect(),
                );
                let v_w = add(
                    format!("{pfx}.self_attn.v_proj.weight"),
                    vec![kv_dim, h],
                    (0..kv_dim * h).map(|_| rng.next_f32(proj_scale)).collect(),
                );
                let (q_b, k_b, v_b) = if with_qkv_bias {
                    (
                        Some(add(
                            format!("{pfx}.self_attn.q_proj.bias"),
                            vec![q_dim],
                            (0..q_dim).map(|_| rng.next_f32(0.02)).collect(),
                        )),
                        Some(add(
                            format!("{pfx}.self_attn.k_proj.bias"),
                            vec![kv_dim],
                            (0..kv_dim).map(|_| rng.next_f32(0.02)).collect(),
                        )),
                        Some(add(
                            format!("{pfx}.self_attn.v_proj.bias"),
                            vec![kv_dim],
                            (0..kv_dim).map(|_| rng.next_f32(0.02)).collect(),
                        )),
                    )
                } else {
                    (None, None, None)
                };
                let (q_norm, k_norm) = if with_qk_norm {
                    (
                        Some(add(
                            format!("{pfx}.self_attn.q_norm.weight"),
                            vec![hd],
                            (0..hd).map(|_| 1.0 + rng.next_f32(0.1)).collect(),
                        )),
                        Some(add(
                            format!("{pfx}.self_attn.k_norm.weight"),
                            vec![hd],
                            (0..hd).map(|_| 1.0 + rng.next_f32(0.1)).collect(),
                        )),
                    )
                } else {
                    (None, None)
                };
                let o_w = add(
                    format!("{pfx}.self_attn.o_proj.weight"),
                    vec![h, q_dim],
                    (0..h * q_dim).map(|_| rng.next_f32(res_scale)).collect(),
                );
                let post_norm = add(
                    format!("{pfx}.post_attention_layernorm.weight"),
                    vec![h],
                    (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect(),
                );
                let gate_w = add(
                    format!("{pfx}.mlp.gate_proj.weight"),
                    vec![inter, h],
                    (0..inter * h).map(|_| rng.next_f32(proj_scale)).collect(),
                );
                let up_w = add(
                    format!("{pfx}.mlp.up_proj.weight"),
                    vec![inter, h],
                    (0..inter * h).map(|_| rng.next_f32(proj_scale)).collect(),
                );
                let down_w = add(
                    format!("{pfx}.mlp.down_proj.weight"),
                    vec![h, inter],
                    (0..h * inter).map(|_| rng.next_f32(res_scale)).collect(),
                );

                layers.push(CpuLayer {
                    in_norm,
                    q_w,
                    q_b,
                    k_w,
                    k_b,
                    v_w,
                    v_b,
                    q_norm,
                    k_norm,
                    o_w,
                    o_b: None,
                    post_norm,
                    gate_w,
                    up_w,
                    down_w,
                });
            }

            let final_norm = add(
                "model.norm.weight".to_owned(),
                vec![h],
                (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect(),
            );
            let lm_head = if cfg.tie_word_embeddings {
                embed.clone()
            } else {
                add(
                    "lm_head.weight".to_owned(),
                    vec![vocab, h],
                    (0..vocab * h).map(|_| rng.next_f32(0.25)).collect(),
                )
            };

            let views: BTreeMap<&str, TensorView<'_>> = raw_tensors
                .iter()
                .map(|(name, (shape, bytes))| {
                    (
                        name.as_str(),
                        TensorView::new(dtype, shape.clone(), bytes).unwrap(),
                    )
                })
                .collect();
            safetensors::serialize_to_file(&views, None, &dir.join("model.safetensors")).unwrap();

            CpuRefTransformer::new(cfg.clone(), 2, embed, layers, final_norm, lm_head)
        }

        fn temp_ckpt_dir(tag: &str) -> PathBuf {
            std::env::temp_dir().join(format!("siphon_metal_e2e_{tag}_{}", std::process::id()))
        }

        #[test]
        #[expect(
            clippy::too_many_lines,
            reason = "end-to-end FP16 + Q4 + seeded sampling parity verification across two concurrent slots"
        )]
        fn metal_safetensors_e2e_parity_qwen3_untied_fp16_and_q4() {
            let dir = temp_ckpt_dir("qwen3_untied");
            let cfg = TransformerConfig {
                model_type: "qwen3".to_owned(),
                hidden_size: 64,
                num_hidden_layers: 2,
                vocab_size: 64,
                num_attention_heads: 4,
                num_key_value_heads: Some(2),
                head_dim: Some(32), // q_dim = 128 != hidden_size = 64 (Qwen3 geometry!)
                intermediate_size: Some(128),
                moe_intermediate_size: None,
                num_experts: None,
                num_experts_per_tok: None,
                max_position_embeddings: 64,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                tie_word_embeddings: false,
            };

            let mut cpu_ref =
                write_test_checkpoint(&dir, &cfg, Dtype::BF16, true, true, 0xA11C_E551);

            let prompt0 = [1u32, 7, 13, 29, 5];
            let prompt1 = [4u32, 18, 22, 3, 9];

            // Compute CPU reference logits and greedy autoregressive sequence for both slots.
            let ref_prefill0 = cpu_ref.prefill(0, &prompt0);
            let ref_prefill1 = cpu_ref.prefill(1, &prompt1);
            let mut ref_toks0 = vec![argmax(&ref_prefill0)];
            let mut ref_toks1 = vec![argmax(&ref_prefill1)];
            let mut ref_step_logits0 = Vec::new();
            let mut ref_step_logits1 = Vec::new();
            for _ in 0..6 {
                let l0 = cpu_ref.step_token(0, *ref_toks0.last().unwrap());
                let l1 = cpu_ref.step_token(1, *ref_toks1.last().unwrap());
                ref_toks0.push(argmax(&l0));
                ref_toks1.push(argmax(&l1));
                ref_step_logits0.push(l0);
                ref_step_logits1.push(l1);
            }

            // 1. FP16 parity check (exact token match + max_logit_diff < 5e-3)
            let mut metal_fp16 = MetalTransformerModel::load(
                &dir,
                MetalLoadOptions {
                    max_batch: 2,
                    capacity: 32,
                    weight_format: MetalWeightFormat::Fp16,
                },
            )
            .unwrap();
            assert_eq!(metal_fp16.name(), "metal-transformer");
            assert_eq!(metal_fp16.max_batch(), 2);
            assert_eq!(metal_fp16.capacity(), 32);
            assert!(!metal_fp16.has_spec());
            assert!(metal_fp16.load_summary().has_qk_norm);
            assert!(!metal_fp16.load_summary().tied_lm_head);

            let fp16_p0 = metal_fp16.prefill_slot_logits(0, &prompt0).unwrap();
            let fp16_p1 = metal_fp16.prefill_slot_logits(1, &prompt1).unwrap();
            assert_eq!(metal_fp16.slot_position(0), 5);
            assert_eq!(metal_fp16.slot_position(1), 5);

            let mut max_fp16_diff = 0.0_f32;
            for (g, r) in [(&fp16_p0, &ref_prefill0), (&fp16_p1, &ref_prefill1)] {
                let d = g
                    .iter()
                    .zip(r.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                max_fp16_diff = max_fp16_diff.max(d);
            }
            let mut fp16_toks0 = vec![argmax(&fp16_p0)];
            let mut fp16_toks1 = vec![argmax(&fp16_p1)];
            for step in 0..6 {
                let logits = metal_fp16
                    .step_batch_logits(
                        &[0, 1],
                        &[*fp16_toks0.last().unwrap(), *fp16_toks1.last().unwrap()],
                    )
                    .unwrap();
                let d0 = logits[0]
                    .iter()
                    .zip(&ref_step_logits0[step])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                let d1 = logits[1]
                    .iter()
                    .zip(&ref_step_logits1[step])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                max_fp16_diff = max_fp16_diff.max(d0).max(d1);
                fp16_toks0.push(argmax(&logits[0]));
                fp16_toks1.push(argmax(&logits[1]));
            }
            println!(
                "Metal Safetensors Qwen3 (BF16->FP16) parity: max_logit_diff={max_fp16_diff:.3e}, slot0={fp16_toks0:?}, slot1={fp16_toks1:?}"
            );
            assert!(
                max_fp16_diff < 5e-3,
                "FP16 max_logit_diff too large: {max_fp16_diff}"
            );
            assert_eq!(fp16_toks0, ref_toks0, "FP16 slot 0 tokens diverged");
            assert_eq!(fp16_toks1, ref_toks1, "FP16 slot 1 tokens diverged");
            assert_eq!(metal_fp16.slot_position(0), 11);
            assert_eq!(metal_fp16.slot_position(1), 11);

            // Also verify BatchModel::prefill_slot + step_batch (GPU argmax path) produces identical tokens!
            metal_fp16.release_slot(0);
            metal_fp16.release_slot(1);
            assert_eq!(metal_fp16.slot_position(0), 0);
            let greedy = metal_fp16.make_sampling(SamplingParams::GREEDY).unwrap();
            let mut bm_toks0 = vec![metal_fp16.prefill_slot(0, &prompt0, greedy).unwrap()];
            let mut bm_toks1 = vec![metal_fp16.prefill_slot(1, &prompt1, greedy).unwrap()];
            for _ in 0..6 {
                let next = metal_fp16
                    .step_batch(
                        &[0, 1],
                        &[*bm_toks0.last().unwrap(), *bm_toks1.last().unwrap()],
                        &[greedy, greedy],
                    )
                    .unwrap();
                bm_toks0.push(next[0]);
                bm_toks1.push(next[1]);
            }
            assert_eq!(bm_toks0, ref_toks0);
            assert_eq!(bm_toks1, ref_toks1);

            // 2. Q4 parity check (finite logits, cos_sim > 0.99, coherent batched decode)
            let mut metal_q4 = MetalTransformerModel::load(
                &dir,
                MetalLoadOptions {
                    max_batch: 2,
                    capacity: 32,
                    weight_format: MetalWeightFormat::Q4,
                },
            )
            .unwrap();
            assert_eq!(metal_q4.weight_format(), MetalWeightFormat::Q4);
            assert!(
                metal_q4.load_summary().weight_bytes < metal_fp16.load_summary().weight_bytes,
                "Q4 weights ({}) should be smaller than FP16 ({})",
                metal_q4.load_summary().weight_bytes,
                metal_fp16.load_summary().weight_bytes
            );

            let q4_p0 = metal_q4.prefill_slot_logits(0, &prompt0).unwrap();
            let q4_p1 = metal_q4.prefill_slot_logits(1, &prompt1).unwrap();
            assert!(q4_p0.iter().all(|v| v.is_finite()));
            assert!(q4_p1.iter().all(|v| v.is_finite()));
            let mut min_cos = cosine_similarity(&q4_p0, &ref_prefill0)
                .min(cosine_similarity(&q4_p1, &ref_prefill1));

            // Feed exact same reference tokens to measure pure weight-quantization logit cosine similarity.
            for step in 0..6 {
                let logits = metal_q4
                    .step_batch_logits(&[0, 1], &[ref_toks0[step], ref_toks1[step]])
                    .unwrap();
                assert!(logits[0].iter().all(|v| v.is_finite()));
                assert!(logits[1].iter().all(|v| v.is_finite()));
                min_cos = min_cos
                    .min(cosine_similarity(&logits[0], &ref_step_logits0[step]))
                    .min(cosine_similarity(&logits[1], &ref_step_logits1[step]));
            }
            println!(
                "Metal Safetensors Qwen3 (BF16->Q4) parity: min_cos_sim={min_cos:.5}, weight_bytes={} vs fp16={}",
                metal_q4.load_summary().weight_bytes,
                metal_fp16.load_summary().weight_bytes,
            );
            assert!(min_cos > 0.99, "Q4 cosine similarity too low: {min_cos:.5}");

            // Verify Q4 autonomous batched decode with seeded sampling is deterministic.
            let sampled = metal_q4
                .make_sampling(SamplingParams {
                    temperature: 0.7,
                    top_k: 16,
                    top_p: 0.95,
                    min_p: 0.05,
                    seed: 12345,
                })
                .unwrap();
            let run_once = |m: &mut MetalTransformerModel| -> (Vec<u32>, Vec<u32>) {
                let mut t0 = vec![m.prefill_slot(0, &prompt0, sampled).unwrap()];
                let mut t1 = vec![m.prefill_slot(1, &prompt1, sampled).unwrap()];
                for _ in 0..5 {
                    let next = m
                        .step_batch(
                            &[0, 1],
                            &[*t0.last().unwrap(), *t1.last().unwrap()],
                            &[sampled, sampled],
                        )
                        .unwrap();
                    t0.push(next[0]);
                    t1.push(next[1]);
                }
                (t0, t1)
            };
            let (s0_a, s1_a) = run_once(&mut metal_q4);
            let (s0_b, s1_b) = run_once(&mut metal_q4);
            assert_eq!(s0_a, s0_b);
            assert_eq!(s1_a, s1_b);
            assert!(s0_a.iter().all(|&t| (t as usize) < cfg.vocab_size));
            assert!(s1_a.iter().all(|&t| (t as usize) < cfg.vocab_size));

            let _ = fs::remove_dir_all(&dir);
        }

        #[test]
        fn metal_safetensors_e2e_parity_llama_tied_lm_head() {
            let dir = temp_ckpt_dir("llama_tied");
            let cfg = TransformerConfig {
                model_type: "llama".to_owned(),
                hidden_size: 64,
                num_hidden_layers: 2,
                vocab_size: 48,
                num_attention_heads: 4,
                num_key_value_heads: Some(2),
                head_dim: Some(16),
                intermediate_size: Some(96),
                moe_intermediate_size: None,
                num_experts: None,
                num_experts_per_tok: None,
                max_position_embeddings: 64,
                rms_norm_eps: 1e-5,
                rope_theta: 500_000.0,
                tie_word_embeddings: true,
            };

            let mut cpu_ref =
                write_test_checkpoint(&dir, &cfg, Dtype::F16, false, false, 0x5EED_CAFE);
            let prompt = [2u32, 11, 17, 23, 31];
            let ref_p = cpu_ref.prefill(0, &prompt);
            let mut ref_toks = vec![argmax(&ref_p)];
            let mut ref_step = Vec::new();
            for _ in 0..4 {
                let l = cpu_ref.step_token(0, *ref_toks.last().unwrap());
                ref_toks.push(argmax(&l));
                ref_step.push(l);
            }

            // FP16 tied head reuses embed_tokens buffer with zero duplicate storage
            let mut metal_fp16 = MetalTransformerModel::load(
                &dir,
                MetalLoadOptions {
                    max_batch: 1,
                    capacity: 32,
                    weight_format: MetalWeightFormat::Fp16,
                },
            )
            .unwrap();
            assert!(metal_fp16.load_summary().tied_lm_head);
            assert!(!metal_fp16.load_summary().has_qk_norm);

            let p = metal_fp16.prefill_slot_logits(0, &prompt).unwrap();
            let mut max_diff = p
                .iter()
                .zip(&ref_p)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let mut got_toks = vec![argmax(&p)];
            for ref_logits in &ref_step {
                let l = metal_fp16
                    .step_batch_logits(&[0], &[*got_toks.last().unwrap()])
                    .unwrap();
                let d = l[0]
                    .iter()
                    .zip(ref_logits)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                max_diff = max_diff.max(d);
                got_toks.push(argmax(&l[0]));
            }
            println!(
                "Metal Safetensors Llama tied-head (F16) parity: max_logit_diff={max_diff:.3e}, toks={got_toks:?}"
            );
            assert!(max_diff < 5e-3, "tied F16 max_diff too high: {max_diff}");
            assert_eq!(got_toks, ref_toks);

            // Q4 tied head
            let mut metal_q4 = MetalTransformerModel::load(
                &dir,
                MetalLoadOptions {
                    max_batch: 1,
                    capacity: 32,
                    weight_format: MetalWeightFormat::Q4,
                },
            )
            .unwrap();
            assert!(metal_q4.load_summary().tied_lm_head);
            let q4_p = metal_q4.prefill_slot_logits(0, &prompt).unwrap();
            let cos = cosine_similarity(&q4_p, &ref_p);
            println!("Metal Safetensors Llama tied-head (Q4) parity: cos_sim={cos:.5}");
            assert!(cos > 0.99, "tied Q4 cos_sim too low: {cos:.5}");

            let _ = fs::remove_dir_all(&dir);
        }

        #[test]
        #[expect(
            clippy::too_many_lines,
            reason = "verifies batched vs sequential prefill and CPU reference parity across FP16, Q4, and Q4G64"
        )]
        fn metal_batched_prefill_matches_sequential_and_cpu_fp16_q4_q4g64() {
            let dir = temp_ckpt_dir("batched_prefill_parity");
            let cfg = TransformerConfig {
                model_type: "qwen3".to_owned(),
                hidden_size: 128,
                num_hidden_layers: 2,
                vocab_size: 64,
                num_attention_heads: 4,
                num_key_value_heads: Some(1), // group_size = 4 (Qwen3/Llama GQA-4 geometry)
                head_dim: Some(32),
                intermediate_size: Some(128),
                moe_intermediate_size: None,
                num_experts: None,
                num_experts_per_tok: None,
                max_position_embeddings: 128,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                tie_word_embeddings: false,
            };

            let mut cpu_ref =
                write_test_checkpoint(&dir, &cfg, Dtype::F16, true, true, 0xBADC_0FFE);

            // Test both non-multiple-of-32 (17) and exact multiple-of-32 (32) prompt lengths!
            let prompts: [&[u32]; 2] = [
                &[3, 19, 7, 42, 11, 5, 28, 61, 14, 2, 33, 47, 9, 25, 52, 16, 8],
                &[
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                    23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
                ],
            ];

            for fmt in [
                MetalWeightFormat::Fp16,
                MetalWeightFormat::Q4,
                MetalWeightFormat::Q4G64,
            ] {
                let mut model = MetalTransformerModel::load(
                    &dir,
                    MetalLoadOptions {
                        max_batch: 1,
                        capacity: 64,
                        weight_format: fmt,
                    },
                )
                .unwrap();
                assert_eq!(model.weight_format(), fmt);

                for prompt in prompts {
                    // 1. Batched tiled prefill
                    let batched_logits = model.prefill_slot_logits(0, prompt).unwrap();
                    assert_eq!(model.slot_position(0), prompt.len());
                    let batched_next = model
                        .step_batch_logits(&[0], &[argmax(&batched_logits)])
                        .unwrap()[0]
                        .clone();

                    // 2. Sequential token-by-token prefill (1 token per command buffer)
                    model.release_slot(0);
                    let mut seq_logits = Vec::new();
                    for &tok in prompt {
                        seq_logits = model.step_batch_logits(&[0], &[tok]).unwrap()[0].clone();
                    }
                    let seq_next = model
                        .step_batch_logits(&[0], &[argmax(&seq_logits)])
                        .unwrap()[0]
                        .clone();

                    let diff_prefill = batched_logits
                        .iter()
                        .zip(&seq_logits)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    let diff_next = batched_next
                        .iter()
                        .zip(&seq_next)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);

                    let cpu_logits = cpu_ref.prefill(0, prompt);
                    let cpu_cos = cosine_similarity(&batched_logits, &cpu_logits);
                    let cpu_diff = batched_logits
                        .iter()
                        .zip(&cpu_logits)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);

                    println!(
                        "Batched vs Seq prefill ({fmt}, S={}): seq_diff={diff_prefill:.3e}, next_diff={diff_next:.3e}, cpu_diff={cpu_diff:.3e}, cpu_cos={cpu_cos:.5}",
                        prompt.len(),
                    );
                    assert!(
                        diff_prefill < 5e-3,
                        "{fmt} S={} batched vs seq prefill diff too high: {diff_prefill}",
                        prompt.len()
                    );
                    assert!(
                        diff_next < 5e-3,
                        "{fmt} S={} post-prefill decode diff too high: {diff_next}",
                        prompt.len()
                    );
                    assert_eq!(
                        argmax(&batched_logits),
                        argmax(&seq_logits),
                        "{fmt} S={} batched vs seq argmax mismatch",
                        prompt.len()
                    );
                    assert_eq!(
                        argmax(&batched_next),
                        argmax(&seq_next),
                        "{fmt} S={} post-prefill next token mismatch",
                        prompt.len()
                    );

                    if fmt == MetalWeightFormat::Fp16 {
                        assert!(
                            cpu_diff < 5e-3,
                            "FP16 S={} batched prefill vs CPU diff too high: {cpu_diff}",
                            prompt.len()
                        );
                        assert_eq!(
                            argmax(&batched_logits),
                            argmax(&cpu_logits),
                            "FP16 S={} batched prefill vs CPU argmax mismatch",
                            prompt.len()
                        );
                    } else {
                        assert!(
                            cpu_cos > 0.99,
                            "{fmt} S={} batched prefill vs CPU cos_sim too low: {cpu_cos:.5}",
                            prompt.len()
                        );
                    }
                }
            }

            let _ = fs::remove_dir_all(&dir);
        }

        #[test]
        fn metal_flashdecoding_splitkv_exact_parity_at_512_and_2048() {
            // Test BOTH GQA-4 fast path (4q/1kv x 64) and general GQA path (4q/2kv x 32).
            let configs = [
                ("gqa4_hd64", 4usize, 1usize, 64usize),
                ("gqa2_hd32", 4usize, 2usize, 32usize),
            ];

            for (tag, num_q, num_kv, head_dim) in configs {
                let cfg = TransformerConfig {
                    model_type: "qwen3".to_owned(),
                    hidden_size: 128,
                    num_hidden_layers: 2,
                    vocab_size: 64,
                    num_attention_heads: num_q,
                    num_key_value_heads: Some(num_kv),
                    head_dim: Some(head_dim),
                    intermediate_size: Some(128),
                    moe_intermediate_size: None,
                    num_experts: None,
                    num_experts_per_tok: None,
                    max_position_embeddings: 4096,
                    rms_norm_eps: 1e-6,
                    rope_theta: 1_000_000.0,
                    tie_word_embeddings: false,
                };

                let mut model = MetalTransformerModel::new_synthetic(
                    cfg,
                    MetalLoadOptions {
                        max_batch: 1,
                        capacity: 2100,
                        weight_format: MetalWeightFormat::Q4G64,
                    },
                )
                .unwrap();

                // Prefill 2048 real non-zero tokens so the entire KV cache [0..2048) has rich
                // varied K/V entries across all layers!
                let prompt: Vec<u32> = (0u32..2048).map(|i| (i * 13 + 5) % 64).collect();
                let _ = model.prefill_slot_logits(0, &prompt).unwrap();

                for pos in [512usize, 2048usize] {
                    let test_tok = ((pos * 7 + 3) % 64) as u32;

                    // Single-stage online-softmax decode attention
                    model.set_split_kv_enabled(false);
                    model.set_slot_position_for_bench(0, pos).unwrap();
                    let single_logits =
                        model.step_batch_logits(&[0], &[test_tok]).unwrap()[0].clone();

                    // 2-stage FlashDecoding Split-KV attention
                    model.set_split_kv_enabled(true);
                    model.set_slot_position_for_bench(0, pos).unwrap();
                    let split_logits =
                        model.step_batch_logits(&[0], &[test_tok]).unwrap()[0].clone();

                    let max_diff = single_logits
                        .iter()
                        .zip(&split_logits)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    println!(
                        "Split-KV vs Single-Stage ({tag}, pos={pos}): max_diff={max_diff:.3e}"
                    );
                    assert!(
                        max_diff < 1e-4,
                        "Split-KV parity failed ({tag}, pos={pos}): max_diff={max_diff}"
                    );
                    assert_eq!(argmax(&single_logits), argmax(&split_logits));
                }
            }
        }
    }
}
