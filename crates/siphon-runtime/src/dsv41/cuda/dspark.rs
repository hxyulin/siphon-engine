//! 100% GPU-resident built-in DSpark drafter (`mtp.0..2`).

use super::engine::{Dsv41CudaEngine, Dsv41DsparkSource};
use super::graphs::{
    DSparkGraphKey, Dsv41CudaGraphStats, Dsv41DSparkGraphCache, dsv41_cuda_graph_env_enabled,
};
use super::kernels::{Dsv41CudaKernels, GpuMoeCsrScratch};
use super::loader::{
    PinnedStreamUploader, upload_bf16_table_from_reader, upload_draft_layer_from_reader_with_spec,
    upload_head_from_reader, upload_linear_from_reader,
};
use super::weights::{
    GpuHcWeights, GpuHeadWeight, GpuLinearWeight, GpuMoeWeights, upload_bf16_table,
    upload_wo_a_groups,
};
use super::{f32_slice_to_bf16_bits, launch_memcpy_dtod_bytes};
use crate::dsv41::cpu::sigmoid_f32;
use crate::dsv41::quant_manifest::Dsv41QuantManifest;
use crate::dsv41::weights::SafetensorsShardIndex;
use crate::dsv41::{DSparkDraftOutput, Dsv41Config, Dsv41MtpLayerWeights};
use crate::gpu::{GpuArchCaps, capture_graph};
use crate::host_sampling::splitmix64;
use crate::prompt_lookup::DEFAULT_TILE8_MAX_DRAFT;
use anyhow::{Result, ensure};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr as _};
use siphon_kernels::CanonicalBundleSpec;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, RwLock};

// ---------------------------------------------------------------------------
// 6. GPU-Resident Built-in DSpark Drafter (`Dsv41CudaDSpark`)
// ---------------------------------------------------------------------------

pub(super) struct GpuDsparkLayerWeights {
    pub(super) attn_norm: CudaSlice<u16>,
    pub(super) attn_sink: CudaSlice<f32>,
    pub(super) wq_a: GpuLinearWeight,
    pub(super) q_norm: CudaSlice<u16>,
    pub(super) wq_b: GpuLinearWeight,
    pub(super) wkv: GpuLinearWeight,
    pub(super) kv_norm: CudaSlice<u16>,
    pub(super) wo_a_groups: Vec<GpuLinearWeight>,
    pub(super) wo_b: GpuLinearWeight,
    pub(super) ffn_norm: CudaSlice<u16>,
    pub(super) ffn: GpuMoeWeights,
    pub(super) hc_attn: GpuHcWeights,
    pub(super) hc_ffn: GpuHcWeights,
}

impl GpuDsparkLayerWeights {
    pub(super) fn gpu_bytes(&self) -> u64 {
        ((self.attn_norm.len() + self.q_norm.len() + self.kv_norm.len() + self.ffn_norm.len())
            * size_of::<u16>()
            + self.attn_sink.len() * size_of::<f32>()) as u64
            + self.wq_a.gpu_bytes()
            + self.wq_b.gpu_bytes()
            + self.wkv.gpu_bytes()
            + self
                .wo_a_groups
                .iter()
                .map(GpuLinearWeight::gpu_bytes)
                .sum::<u64>()
            + self.wo_b.gpu_bytes()
            + self.ffn.gpu_bytes()
            + self.hc_attn.gpu_bytes()
            + self.hc_ffn.gpu_bytes()
    }
}

/// 100% GPU-resident DeepSeek-V4.1 built-in DSpark drafter (`mtp.0..2`, `block_size = 5`,
/// 128-token SWA rings, 128-expert MXFP4/BF16 MoE, rank-256 Markov head, and confidence head).
///
/// Shares target `embed` (GPU or HostMmap), `head`, `swa_rope`, and canonical `laminar_*` kernels
/// with [`Dsv41CudaEngine`]; supports bit-exact CUDA Graph capture (collapsing ~150+ launches
/// into ONE `cuGraphLaunch`) and optional row-wise INT8 `markov_head` (`33.1 MB` vs `66.2 MB`).
pub struct Dsv41CudaDSpark {
    pub(super) stream: Arc<CudaStream>,
    pub(super) arch_caps: GpuArchCaps,
    pub(super) bundle_spec: CanonicalBundleSpec,
    shared_kernels: Arc<RwLock<Arc<Dsv41CudaKernels>>>,
    main_proj: GpuLinearWeight,
    main_norm: CudaSlice<u16>,
    pub(super) layers: Vec<GpuDsparkLayerWeights>,
    pub(super) final_norm: CudaSlice<u16>,
    markov_embed: CudaSlice<u16>,
    markov_head: GpuHeadWeight,
    conf_proj: CudaSlice<f32>,
    /// Per-MTP-layer SWA ring buffer (`[window_size * head_dim]` BF16) kept 100% on GPU.
    pub(super) window_kv_gpu: Vec<CudaSlice<u16>>,
    pub(super) kv_len: usize,
    max_bsz: usize,
    pub(super) cuda_graph_enabled: bool,
    local_kernel_gen: u64,
    pub(super) graph_cache: Dsv41DSparkGraphCache,
    // Pre-allocated scratch buffers (zero allocations during steady-state rounds!).
    commit_cap: usize,
    commit_proj_raw: CudaSlice<u16>,
    commit_main_x: CudaSlice<u16>,
    commit_mkv_raw: CudaSlice<u16>,
    commit_mkv_normed: CudaSlice<u16>,
    commit_pos_ids: CudaSlice<u32>,
    pub(super) tok_ids_gpu: CudaSlice<u32>,
    pub(super) pos_ids_gpu: CudaSlice<u32>,
    pub(super) h_gpu: CudaSlice<u16>,
    pub(super) h_alt_gpu: CudaSlice<u16>,
    pub(super) h_normed_gpu: CudaSlice<u16>,
    pub(super) pre_mix_gpu: CudaSlice<f32>,
    pub(super) mixes_bf16_gpu: CudaSlice<u16>,
    pub(super) mixes_f32_gpu: CudaSlice<f32>,
    pub(super) attn_pre_gpu: CudaSlice<f32>,
    pub(super) attn_post_gpu: CudaSlice<f32>,
    pub(super) attn_comb_gpu: CudaSlice<f32>,
    pub(super) ffn_pre_gpu: CudaSlice<f32>,
    pub(super) ffn_post_gpu: CudaSlice<f32>,
    pub(super) ffn_comb_gpu: CudaSlice<f32>,
    pub(super) pre_collapsed_gpu: CudaSlice<u16>,
    pub(super) x_in_gpu: CudaSlice<u16>,
    pub(super) sub_out_gpu: CudaSlice<u16>,
    pub(super) qr_raw_gpu: CudaSlice<u16>,
    pub(super) qr_gpu: CudaSlice<u16>,
    pub(super) q_gpu: CudaSlice<u16>,
    pub(super) draft_kv_raw_gpu: CudaSlice<u16>,
    draft_kv_gpu: CudaSlice<u16>,
    pub(super) attn_o_gpu: CudaSlice<u16>,
    pub(super) wo_proj_gpu: CudaSlice<u16>,
    pub(super) wo_g_in_gpu: CudaSlice<u16>,
    pub(super) wo_g_out_gpu: CudaSlice<u16>,
    kv_cat_gpu: CudaSlice<u16>,
    pub(super) idxs_gpu: CudaSlice<i32>,
    pub(super) router_logits_bf16: CudaSlice<u16>,
    pub(super) router_logits_f32: CudaSlice<f32>,
    pub(super) topk_ids_gpu: CudaSlice<u32>,
    pub(super) topk_weights_gpu: CudaSlice<f32>,
    pub(super) csr: GpuMoeCsrScratch,
    pub(super) expert_hidden_gpu: CudaSlice<u16>,
    pub(super) sh_gate_gpu: CudaSlice<u16>,
    pub(super) sh_up_gpu: CudaSlice<u16>,
    pub(super) sh_act_gpu: CudaSlice<u16>,
    pub(super) sh_out_gpu: CudaSlice<u16>,
    x_slots_gpu: CudaSlice<u16>,
    x_normed_gpu: CudaSlice<u16>,
    base_logits_bf16_gpu: CudaSlice<u16>,
    base_logits_f32_gpu: CudaSlice<f32>,
    markov_emb_gpu: CudaSlice<u16>,
    markov_bias_bf16_gpu: CudaSlice<u16>,
    markov_bias_f32_gpu: CudaSlice<f32>,
    pub(super) slot_logits_f32_gpu: CudaSlice<f32>,
    pub(super) draft_toks_gpu: CudaSlice<u32>,
    conf_gpu: CudaSlice<f32>,
    top1_probs_gpu: CudaSlice<f32>,
    top2_toks_gpu: CudaSlice<u32>,
    top2_probs_gpu: CudaSlice<f32>,
    return_stochastic_logits: bool,
}

impl Dsv41CudaDSpark {
    /// Uploads `mtp.0..N` weights onto the same CUDA device as `engine` (streaming 1 MTP layer
    /// at a time from disk when `engine` was created via [`Dsv41CudaEngine::load_dir_streaming`])
    /// and pre-allocates all SWA ring & draft scratch buffers.
    #[expect(
        clippy::too_many_lines,
        reason = "uploads all DSpark mtp layers (streaming or in-memory), Markov/confidence heads, and pre-allocated GPU scratch buffers"
    )]
    pub fn new(engine: &Dsv41CudaEngine) -> Result<Self> {
        let cfg = engine.config();
        let stream = Arc::clone(engine.gpu().stream());
        let dspark_src = engine
            .dspark_source
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Dsv41CudaDSpark requires loaded mtp layers"))?;
        ensure!(
            cfg.dspark_block_size > 0 && cfg.num_nextn_predict_layers > 0,
            "Dsv41CudaDSpark requires dspark_block_size > 0 and num_nextn_predict_layers > 0"
        );
        ensure!(
            engine.embed.is_some() && engine.head.is_some(),
            "Dsv41CudaDSpark requires embed and GPU head on target engine"
        );

        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let win = cfg.sliding_window;
        #[expect(clippy::manual_clamp, reason = "exact tile-8 draft block cap")]
        let bsz = cfg
            .dspark_block_size
            .max(DEFAULT_TILE8_MAX_DRAFT)
            .min(DEFAULT_TILE8_MAX_DRAFT);
        let inter = cfg.moe_intermediate_size;
        let mix_hc = (2 + hc) * hc;
        let mrank = cfg.dspark_markov_rank;
        let vocab = cfg.vocab_size;
        let group_in = (nh / cfg.o_groups) * hd;

        let upload_mtp_layer = |mtp: &Dsv41MtpLayerWeights| -> Result<GpuDsparkLayerWeights> {
            Ok(GpuDsparkLayerWeights {
                attn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&mtp.attn_norm))?,
                attn_sink: stream.clone_htod(&mtp.attn.attn_sink)?,
                wq_a: GpuLinearWeight::upload(&stream, &mtp.attn.wq_a)?,
                q_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&mtp.attn.q_norm))?,
                wq_b: GpuLinearWeight::upload(&stream, &mtp.attn.wq_b)?,
                wkv: GpuLinearWeight::upload(&stream, &mtp.attn.wkv)?,
                kv_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&mtp.attn.kv_norm))?,
                wo_a_groups: upload_wo_a_groups(
                    &stream,
                    &mtp.attn.wo_a,
                    cfg.o_groups,
                    cfg.o_lora_rank,
                )?,
                wo_b: GpuLinearWeight::upload(&stream, &mtp.attn.wo_b)?,
                ffn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&mtp.ffn_norm))?,
                ffn: GpuMoeWeights::upload(&stream, &mtp.ffn)?,
                hc_attn: GpuHcWeights::upload(&stream, &mtp.hc_attn, hc, d)?,
                hc_ffn: GpuHcWeights::upload(&stream, &mtp.hc_ffn, hc, d)?,
            })
        };

        let mut main_proj_opt: Option<GpuLinearWeight> = None;
        let mut main_norm_opt: Option<CudaSlice<u16>> = None;
        let mut final_norm_opt: Option<CudaSlice<u16>> = None;
        let mut markov_embed_opt: Option<CudaSlice<u16>> = None;
        let mut markov_head_opt: Option<GpuHeadWeight> = None;
        let mut conf_proj_opt: Option<CudaSlice<f32>> = None;
        let mut layers: Vec<GpuDsparkLayerWeights> = Vec::new();
        let mut window_kv_gpu: Vec<CudaSlice<u16>> = Vec::new();
        let int8_markov = engine.options.int8_lm_head;

        let mut ingest_mtp = |mtp: &Dsv41MtpLayerWeights, m: usize, n_mtp: usize| -> Result<()> {
            if m == 0 {
                main_proj_opt = Some(GpuLinearWeight::upload(
                    &stream,
                    mtp.main_proj
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("mtp.0 missing main_proj"))?,
                )?);
                main_norm_opt = Some(
                    stream.clone_htod(&f32_slice_to_bf16_bits(
                        mtp.main_norm
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("mtp.0 missing main_norm"))?,
                    ))?,
                );
            }
            layers.push(upload_mtp_layer(mtp)?);
            window_kv_gpu.push(stream.alloc_zeros::<u16>(win * hd)?);
            if m + 1 == n_mtp {
                final_norm_opt = Some(
                    stream.clone_htod(&f32_slice_to_bf16_bits(
                        mtp.final_norm
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("last mtp layer missing norm"))?,
                    ))?,
                );
                let markov = mtp
                    .markov_head
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("last mtp layer missing markov_head"))?;
                markov_embed_opt = Some(upload_bf16_table(&stream, &markov.embed)?);
                markov_head_opt = Some(GpuHeadWeight::upload(&stream, &markov.head, int8_markov)?);
                let conf_head = mtp
                    .confidence_head
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("last mtp layer missing confidence_head"))?;
                conf_proj_opt = Some(stream.clone_htod(&conf_head.proj)?);
            }
            Ok(())
        };

        match dspark_src {
            Dsv41DsparkSource::InMemory(mtps) => {
                let n_mtp = mtps.len();
                for (m, mtp) in mtps.iter().enumerate() {
                    ingest_mtp(mtp, m, n_mtp)?;
                }
            }
            Dsv41DsparkSource::StreamingDir(dir) => {
                let mut reader = SafetensorsShardIndex::open(dir)?;
                let manifest = Dsv41QuantManifest::load_optional(dir)?;
                let mut uploader = PinnedStreamUploader::new(&stream)?;
                let n_mtp = cfg.num_nextn_predict_layers;
                for m in 0..n_mtp {
                    let p = format!("mtp.{m}");
                    let (n_exp_m, _) = cfg.moe_counts_for_layer(cfg.num_hidden_layers + m);
                    let mtp_spec = manifest.as_ref().and_then(|mf| mf.mtp_layers.get(&m));
                    if m == 0 {
                        main_proj_opt = Some(upload_linear_from_reader(
                            &stream,
                            &mut uploader,
                            &mut reader,
                            &format!("{p}.main_proj"),
                        )?);
                        main_norm_opt = Some(stream.clone_htod(&f32_slice_to_bf16_bits(
                            &reader.load_f32_vec(&format!("{p}.main_norm.weight"))?,
                        ))?);
                    }
                    layers.push(upload_draft_layer_from_reader_with_spec(
                        &stream,
                        &mut uploader,
                        &mut reader,
                        &p,
                        n_exp_m,
                        cfg.o_groups,
                        cfg.o_lora_rank,
                        hc,
                        d,
                        mtp_spec,
                    )?);
                    window_kv_gpu.push(stream.alloc_zeros::<u16>(win * hd)?);
                    if m + 1 == n_mtp {
                        final_norm_opt = Some(stream.clone_htod(&f32_slice_to_bf16_bits(
                            &reader.load_f32_vec(&format!("{p}.norm.weight"))?,
                        ))?);
                        markov_embed_opt = Some(upload_bf16_table_from_reader(
                            &stream,
                            &mut uploader,
                            &mut reader,
                            &format!("{p}.markov_head.embed"),
                        )?);
                        markov_head_opt = Some(upload_head_from_reader(
                            &stream,
                            &mut uploader,
                            &mut reader,
                            &format!("{p}.markov_head.head"),
                            int8_markov,
                        )?);
                        conf_proj_opt = Some(stream.clone_htod(
                            &reader.load_f32_vec(&format!("{p}.confidence_head.proj.weight"))?,
                        )?);
                    }
                }
                uploader.flush()?;
                drop(uploader);
                stream.synchronize()?;
                reader.evict_all_shard_files();
            }
        }

        let main_proj = main_proj_opt.ok_or_else(|| anyhow::anyhow!("missing mtp.0 main_proj"))?;
        let main_norm = main_norm_opt.ok_or_else(|| anyhow::anyhow!("missing mtp.0 main_norm"))?;
        let final_norm =
            final_norm_opt.ok_or_else(|| anyhow::anyhow!("missing last mtp final_norm"))?;
        let markov_embed =
            markov_embed_opt.ok_or_else(|| anyhow::anyhow!("missing last mtp markov_embed"))?;
        let markov_head =
            markov_head_opt.ok_or_else(|| anyhow::anyhow!("missing last mtp markov_head"))?;
        let conf_proj =
            conf_proj_opt.ok_or_else(|| anyhow::anyhow!("missing last mtp conf_proj"))?;

        let (n_exp, topk_exp) = cfg.moe_counts_for_layer(cfg.num_hidden_layers);
        let commit_cap = bsz.max(16);
        let init_kgen = engine.kernel_generation.load(Ordering::Acquire);
        let markov_bias_f32_len = if matches!(markov_head, GpuHeadWeight::Int8Rowwise { .. }) {
            vocab
        } else {
            1
        };

        Ok(Self {
            main_proj,
            main_norm,
            layers,
            final_norm,
            markov_embed,
            markov_head,
            conf_proj,
            window_kv_gpu,
            kv_len: 0,
            max_bsz: bsz,
            cuda_graph_enabled: dsv41_cuda_graph_env_enabled(),
            local_kernel_gen: 0,
            graph_cache: Dsv41DSparkGraphCache::new(init_kgen),
            commit_cap,
            commit_proj_raw: stream.alloc_zeros::<u16>(commit_cap * d)?,
            commit_main_x: stream.alloc_zeros::<u16>(commit_cap * d)?,
            commit_mkv_raw: stream.alloc_zeros::<u16>(commit_cap * hd)?,
            commit_mkv_normed: stream.alloc_zeros::<u16>(commit_cap * hd)?,
            commit_pos_ids: stream.alloc_zeros::<u32>(commit_cap)?,
            tok_ids_gpu: stream.alloc_zeros::<u32>(bsz)?,
            pos_ids_gpu: stream.alloc_zeros::<u32>(bsz + 1)?,
            h_gpu: stream.alloc_zeros::<u16>(bsz * hc * d)?,
            h_alt_gpu: stream.alloc_zeros::<u16>(bsz * hc * d)?,
            h_normed_gpu: stream.alloc_zeros::<u16>(bsz * hc * d)?,
            pre_mix_gpu: stream.alloc_zeros::<f32>(bsz * hc)?,
            mixes_bf16_gpu: stream.alloc_zeros::<u16>(bsz * mix_hc)?,
            mixes_f32_gpu: stream.alloc_zeros::<f32>(bsz * mix_hc)?,
            attn_pre_gpu: stream.alloc_zeros::<f32>(bsz * hc)?,
            attn_post_gpu: stream.alloc_zeros::<f32>(bsz * hc)?,
            attn_comb_gpu: stream.alloc_zeros::<f32>(bsz * hc * hc)?,
            ffn_pre_gpu: stream.alloc_zeros::<f32>(bsz * hc)?,
            ffn_post_gpu: stream.alloc_zeros::<f32>(bsz * hc)?,
            ffn_comb_gpu: stream.alloc_zeros::<f32>(bsz * hc * hc)?,
            pre_collapsed_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            x_in_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            sub_out_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            qr_raw_gpu: stream.alloc_zeros::<u16>(bsz * cfg.q_lora_rank)?,
            qr_gpu: stream.alloc_zeros::<u16>(bsz * cfg.q_lora_rank)?,
            q_gpu: stream.alloc_zeros::<u16>(bsz * nh * hd)?,
            draft_kv_raw_gpu: stream.alloc_zeros::<u16>(bsz * hd)?,
            draft_kv_gpu: stream.alloc_zeros::<u16>(bsz * hd)?,
            attn_o_gpu: stream.alloc_zeros::<u16>(bsz * nh * hd)?,
            wo_proj_gpu: stream.alloc_zeros::<u16>(bsz * cfg.o_groups * cfg.o_lora_rank)?,
            wo_g_in_gpu: stream.alloc_zeros::<u16>(bsz * group_in)?,
            wo_g_out_gpu: stream.alloc_zeros::<u16>(bsz * cfg.o_lora_rank)?,
            kv_cat_gpu: stream.alloc_zeros::<u16>((win + bsz) * hd)?,
            idxs_gpu: stream.alloc_zeros::<i32>(bsz * (win + bsz))?,
            router_logits_bf16: stream.alloc_zeros::<u16>(bsz * n_exp.max(1))?,
            router_logits_f32: stream.alloc_zeros::<f32>(bsz * n_exp.max(1))?,
            topk_ids_gpu: stream.alloc_zeros::<u32>(bsz * topk_exp.max(1))?,
            topk_weights_gpu: stream.alloc_zeros::<f32>(bsz * topk_exp.max(1))?,
            csr: GpuMoeCsrScratch::new(&stream, bsz, topk_exp.max(1), d, inter)?,
            expert_hidden_gpu: stream.alloc_zeros::<u16>(bsz * topk_exp.max(1) * inter)?,
            sh_gate_gpu: stream.alloc_zeros::<u16>(bsz * inter)?,
            sh_up_gpu: stream.alloc_zeros::<u16>(bsz * inter)?,
            sh_act_gpu: stream.alloc_zeros::<u16>(bsz * inter)?,
            sh_out_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            x_slots_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            x_normed_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            base_logits_bf16_gpu: stream.alloc_zeros::<u16>(bsz * vocab)?,
            base_logits_f32_gpu: stream.alloc_zeros::<f32>(bsz * vocab)?,
            markov_emb_gpu: stream.alloc_zeros::<u16>(mrank.max(1))?,
            markov_bias_bf16_gpu: stream.alloc_zeros::<u16>(vocab)?,
            markov_bias_f32_gpu: stream.alloc_zeros::<f32>(markov_bias_f32_len)?,
            slot_logits_f32_gpu: stream.alloc_zeros::<f32>(vocab)?,
            draft_toks_gpu: stream.alloc_zeros::<u32>(bsz + 1)?,
            conf_gpu: stream.alloc_zeros::<f32>(bsz)?,
            top1_probs_gpu: stream.alloc_zeros::<f32>(bsz)?,
            top2_toks_gpu: stream.alloc_zeros::<u32>(bsz)?,
            top2_probs_gpu: stream.alloc_zeros::<f32>(bsz)?,
            return_stochastic_logits: true,
            arch_caps: engine.gpu().arch_caps(),
            bundle_spec: engine.bundle_spec.clone(),
            shared_kernels: Arc::clone(&engine.kernels),
            stream,
        })
    }

    /// Returns `true` when `markov_head` is quantized to row-wise INT8 (`2x` lower DRAM bandwidth).
    #[must_use]
    pub const fn is_markov_head_int8(&self) -> bool {
        matches!(self.markov_head, GpuHeadWeight::Int8Rowwise { .. })
    }

    /// GPU bytes occupied by `markov_head` weights alone (BF16 or row-wise INT8).
    #[must_use]
    pub fn markov_head_gpu_bytes(&self) -> u64 {
        self.markov_head.gpu_bytes()
    }

    /// Returns whether CUDA Graph capture & replay is enabled on this DSpark drafter.
    #[must_use]
    pub const fn cuda_graph_enabled(&self) -> bool {
        self.cuda_graph_enabled
    }

    /// Enables or disables CUDA Graph capture & replay on this DSpark drafter.
    pub fn set_cuda_graph_enabled(&mut self, enabled: bool) {
        self.cuda_graph_enabled = enabled;
    }

    /// Controls whether stochastic (`temperature > 0`) drafting copies per-slot FP32 logits back
    /// to host memory in [`DSparkDraftOutput::logits`].
    ///
    /// Enabled (`true`) by default for exact coupled verification; disabling it (`false`) skips
    /// both the per-slot DtoD copy and the `bsz * vocab * 4 B` DtoH readback.
    pub fn set_return_stochastic_logits(&mut self, enabled: bool) {
        self.return_stochastic_logits = enabled;
    }

    /// Returns whether stochastic drafting copies per-slot FP32 logits back to host memory.
    #[must_use]
    pub const fn return_stochastic_logits(&self) -> bool {
        self.return_stochastic_logits
    }

    /// Clears all cached CUDA graphs on this DSpark drafter.
    pub fn clear_cuda_graphs(&mut self) {
        let kgen = self.graph_cache.kernel_generation;
        let rgen = self.graph_cache.swa_rope_gen;
        self.graph_cache.clear(kgen, rgen);
    }

    /// Returns cumulative CUDA Graph capture & replay statistics for this DSpark drafter.
    #[must_use]
    pub const fn cuda_graph_stats(&self) -> Dsv41CudaGraphStats {
        self.graph_cache.stats
    }

    /// Hot-reloads the shared Laminar CUDA kernels via `cuModuleLoadData` without touching any
    /// resident weights, invalidating all cached DSpark CUDA graphs cleanly.
    pub fn reload_kernels(&mut self, jit_dir: Option<&Path>) -> Result<()> {
        self.clear_cuda_graphs();
        self.stream.synchronize()?;
        let existing_glue = Arc::clone(&self.shared_kernels.read().expect("kernels rwlock").glue);
        let new_kernels = Dsv41CudaKernels::compile_and_load_with_dir(
            self.stream.context(),
            &self.arch_caps,
            &self.bundle_spec,
            jit_dir,
            Some(&existing_glue),
        )?;
        let mut guard = self.shared_kernels.write().expect("kernels rwlock");
        let _old = std::mem::replace(&mut *guard, Arc::new(new_kernels));
        self.local_kernel_gen = self.local_kernel_gen.wrapping_add(1);
        Ok(())
    }

    /// Total GPU VRAM bytes occupied by DSpark weights, SWA rings, and scratch buffers.
    #[must_use]
    pub fn gpu_bytes(&self) -> u64 {
        let weights = self.main_proj.gpu_bytes()
            + self.markov_head.gpu_bytes()
            + ((self.main_norm.len() + self.final_norm.len() + self.markov_embed.len())
                * size_of::<u16>()
                + self.conf_proj.len() * size_of::<f32>()) as u64
            + self
                .layers
                .iter()
                .map(GpuDsparkLayerWeights::gpu_bytes)
                .sum::<u64>();
        let rings: u64 = self
            .window_kv_gpu
            .iter()
            .map(|b| (b.len() * size_of::<u16>()) as u64)
            .sum();
        let scratch_u16 = ((self.commit_proj_raw.len()
            + self.commit_main_x.len()
            + self.commit_mkv_raw.len()
            + self.commit_mkv_normed.len()
            + self.h_gpu.len()
            + self.h_alt_gpu.len()
            + self.h_normed_gpu.len()
            + self.mixes_bf16_gpu.len()
            + self.pre_collapsed_gpu.len()
            + self.x_in_gpu.len()
            + self.sub_out_gpu.len()
            + self.qr_raw_gpu.len()
            + self.qr_gpu.len()
            + self.q_gpu.len()
            + self.draft_kv_raw_gpu.len()
            + self.draft_kv_gpu.len()
            + self.attn_o_gpu.len()
            + self.wo_proj_gpu.len()
            + self.wo_g_in_gpu.len()
            + self.wo_g_out_gpu.len()
            + self.kv_cat_gpu.len()
            + self.router_logits_bf16.len()
            + self.expert_hidden_gpu.len()
            + self.sh_gate_gpu.len()
            + self.sh_up_gpu.len()
            + self.sh_act_gpu.len()
            + self.sh_out_gpu.len()
            + self.x_slots_gpu.len()
            + self.x_normed_gpu.len()
            + self.base_logits_bf16_gpu.len()
            + self.markov_emb_gpu.len()
            + self.markov_bias_bf16_gpu.len())
            * size_of::<u16>()) as u64;
        let scratch_u32 = ((self.commit_pos_ids.len()
            + self.tok_ids_gpu.len()
            + self.pos_ids_gpu.len()
            + self.pre_mix_gpu.len()
            + self.mixes_f32_gpu.len()
            + self.attn_pre_gpu.len()
            + self.attn_post_gpu.len()
            + self.attn_comb_gpu.len()
            + self.ffn_pre_gpu.len()
            + self.ffn_post_gpu.len()
            + self.ffn_comb_gpu.len()
            + self.idxs_gpu.len()
            + self.router_logits_f32.len()
            + self.topk_ids_gpu.len()
            + self.topk_weights_gpu.len()
            + self.base_logits_f32_gpu.len()
            + self.markov_bias_f32_gpu.len()
            + self.slot_logits_f32_gpu.len()
            + self.draft_toks_gpu.len()
            + self.conf_gpu.len()
            + self.top1_probs_gpu.len()
            + self.top2_toks_gpu.len()
            + self.top2_probs_gpu.len())
            * size_of::<u32>()) as u64;
        weights + rings + scratch_u16 + scratch_u32 + self.csr.gpu_bytes()
    }

    #[must_use]
    pub const fn kv_len(&self) -> usize {
        self.kv_len
    }

    /// Resets all GPU SWA ring buffers for a new sequence (zero host allocs).
    pub fn reset(&mut self) -> Result<()> {
        for buf in &mut self.window_kv_gpu {
            self.stream.memset_zeros(buf)?;
        }
        self.kv_len = 0;
        Ok(())
    }

    fn ensure_commit_cap(&mut self, cfg: &Dsv41Config, n_rows: usize) -> Result<()> {
        if n_rows <= self.commit_cap {
            return Ok(());
        }
        let next = n_rows.next_power_of_two().max(self.commit_cap * 2);
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        self.commit_proj_raw = self.stream.alloc_zeros::<u16>(next * d)?;
        self.commit_main_x = self.stream.alloc_zeros::<u16>(next * d)?;
        self.commit_mkv_raw = self.stream.alloc_zeros::<u16>(next * hd)?;
        self.commit_mkv_normed = self.stream.alloc_zeros::<u16>(next * hd)?;
        self.commit_pos_ids = self.stream.alloc_zeros::<u32>(next)?;
        self.commit_cap = next;
        Ok(())
    }

    /// Seeds all GPU `mtp` SWA rings from prefill target taps (`[seq_len, n_targets * d]` BF16).
    pub fn seed_prefill_gpu(
        &mut self,
        engine: &Dsv41CudaEngine,
        main_hidden_gpu: &CudaSlice<u16>,
        seq_len: usize,
    ) -> Result<()> {
        self.reset()?;
        self.commit_accepted_gpu(engine, main_hidden_gpu, seq_len, 0)
    }

    /// Batched O(1)-launch multi-token commit directly from GPU target tap buffer
    /// (`[n_accepted, n_targets * d]` BF16) into every `mtp` SWA ring on GPU (ZERO DtoH!).
    pub fn commit_accepted_gpu(
        &mut self,
        engine: &Dsv41CudaEngine,
        accepted_main_hiddens_gpu: &CudaSlice<u16>,
        n_accepted: usize,
        start_pos: usize,
    ) -> Result<()> {
        if n_accepted == 0 {
            return Ok(());
        }
        let cfg = engine.config();
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let win = cfg.sliding_window;
        let rope_dim = cfg.qk_rope_head_dim;
        let kernels = engine.kernels();

        // DSpark only retains a `win`-row SWA ring; when `n_accepted > win` (large hybrid prefill
        // chunks), projecting and committing only the final `win` rows avoids ring overwrite races
        // and redundant projection compute while producing the exact same final SWA state.
        let tail = n_accepted.saturating_sub(win);
        let eff_n = n_accepted - tail;
        let eff_start_pos = start_pos + tail;
        let row_dim = cfg.dspark_target_layer_ids.len() * d;

        self.ensure_commit_cap(cfg, eff_n)?;
        let stream = &self.stream;
        let hiddens_ptr = accepted_main_hiddens_gpu.device_ptr(stream).0
            + (tail * row_dim * size_of::<u16>()) as u64;
        engine
            .swa_rope
            .lock()
            .expect("swa_rope lock")
            .ensure_len(stream, start_pos + n_accepted + 1)?;
        let (cos_ptr, sin_ptr) = {
            let guard = engine.swa_rope.lock().expect("swa_rope lock");
            (
                guard.cos.device_ptr(stream).0,
                guard.sin.device_ptr(stream).0,
            )
        };

        let pos_ids: Vec<u32> = (0..eff_n).map(|t| (eff_start_pos + t) as u32).collect();
        stream.memcpy_htod(&pos_ids, &mut self.commit_pos_ids.slice_mut(0..eff_n))?;

        kernels.launch_linear(
            stream,
            &self.main_proj,
            hiddens_ptr,
            self.commit_proj_raw.device_ptr(stream).0,
            eff_n,
        )?;
        kernels.launch_rmsnorm(
            stream,
            self.commit_proj_raw.device_ptr(stream).0,
            self.main_norm.device_ptr(stream).0,
            self.commit_main_x.device_ptr(stream).0,
            cfg.rms_norm_eps,
            d,
            eff_n,
        )?;

        for (m, layer) in self.layers.iter().enumerate() {
            kernels.launch_linear(
                stream,
                &layer.wkv,
                self.commit_main_x.device_ptr(stream).0,
                self.commit_mkv_raw.device_ptr(stream).0,
                eff_n,
            )?;
            kernels.launch_rmsnorm(
                stream,
                self.commit_mkv_raw.device_ptr(stream).0,
                layer.kv_norm.device_ptr(stream).0,
                self.commit_mkv_normed.device_ptr(stream).0,
                cfg.rms_norm_eps,
                hd,
                eff_n,
            )?;
            kernels.launch_rope_partial(
                stream,
                self.commit_mkv_normed.device_ptr(stream).0,
                cos_ptr,
                sin_ptr,
                self.commit_pos_ids.device_ptr(stream).0,
                eff_n,
                1,
                hd,
                rope_dim,
                false,
            )?;
            kernels.launch_write_swa_ring_bf16(
                stream,
                self.commit_mkv_normed.device_ptr(stream).0,
                self.window_kv_gpu[m].device_ptr(stream).0,
                eff_start_pos,
                eff_n,
                win,
                hd,
            )?;
        }
        self.kv_len = self.kv_len.max(start_pos + n_accepted);
        Ok(())
    }

    /// Runs one full DSpark parallel block draft round 100% on GPU (`mtp.0..N`, base LM head,
    /// rank-256 autoregressive Markov head, and confidence head).
    ///
    /// When `temperature <= 0.0` (greedy), runs `laminar_argmax_f32` on GPU across all `block_size`
    /// slots with ZERO intermediate host syncs and downloads ONLY `block_size * 4 B` tokens +
    /// `block_size * 4 B` confidence scores (**40 bytes total** for `block_size = 5`!).
    #[expect(
        clippy::too_many_arguments,
        reason = "full 100% GPU-resident DSpark forward: main_proj -> mtp layers -> base head -> Markov loop -> confidence head"
    )]
    pub fn draft_block_gpu(
        &mut self,
        engine: &Dsv41CudaEngine,
        anchor_tok: u32,
        anchor_main_hidden_gpu: &CudaSlice<u16>,
        last_pos: usize,
        temperature: f32,
        adaptive_conf_threshold: Option<f32>,
        rng: &mut u64,
    ) -> Result<DSparkDraftOutput> {
        self.draft_block_gpu_with_len(
            engine,
            anchor_tok,
            anchor_main_hidden_gpu,
            last_pos,
            engine.config().dspark_block_size,
            temperature,
            adaptive_conf_threshold,
            rng,
        )
    }

    fn enqueue_markov_bias_add_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        base_slot_ptr: u64,
        vocab: usize,
    ) -> Result<usize> {
        let stream = &self.stream;
        match &self.markov_head {
            GpuHeadWeight::Linear(lin) => {
                kernels.launch_linear(
                    stream,
                    lin,
                    self.markov_emb_gpu.device_ptr(stream).0,
                    self.markov_bias_bf16_gpu.device_ptr(stream).0,
                    1,
                )?;
                kernels.launch_add_f32_bf16_to_f32(
                    stream,
                    base_slot_ptr,
                    self.markov_bias_bf16_gpu.device_ptr(stream).0,
                    self.slot_logits_f32_gpu.device_ptr(stream).0,
                    vocab,
                )?;
                Ok(2)
            }
            GpuHeadWeight::Int8Rowwise {
                weight,
                scale,
                out_dim,
                in_dim,
            } => {
                kernels.launch_gemv_int8_rowwise_f32(
                    stream,
                    self.markov_emb_gpu.device_ptr(stream).0,
                    weight.device_ptr(stream).0,
                    scale.device_ptr(stream).0,
                    self.markov_bias_f32_gpu.device_ptr(stream).0,
                    1,
                    *out_dim,
                    *in_dim,
                )?;
                kernels.launch_add_f32_f32_to_f32(
                    stream,
                    base_slot_ptr,
                    self.markov_bias_f32_gpu.device_ptr(stream).0,
                    self.slot_logits_f32_gpu.device_ptr(stream).0,
                    vocab,
                )?;
                Ok(2)
            }
        }
    }

    /// Graph-capturable DSpark execution body (`main_proj` -> all MTP layers -> `final_norm` ->
    /// base `lm_head` -> optional greedy autoregressive Markov walk + top2 + confidence head).
    ///
    /// Uses device-side `last_pos_ptr` (`launch_write_swa_ring_one_pos_bf16`) and explicit
    /// ping-pong `pre_mix` slices with zero host syncs so the ENTIRE ~150+ kernel sequence
    /// captures into ONE single `CUgraphExec` with bit-exact parity (`max_abs_diff == 0.0`).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "single graph-capturable DSpark body shared identically between eager and CUDA Graph capture"
    )]
    fn enqueue_draft_body_gpu(
        &self,
        engine: &Dsv41CudaEngine,
        kernels: &Dsv41CudaKernels,
        head_gpu: &GpuHeadWeight,
        cos_ptr: u64,
        sin_ptr: u64,
        anchor_main_hidden_ptr: u64,
        bsz: usize,
        valid_ring: usize,
        greedy_markov: bool,
    ) -> Result<usize> {
        let cfg = engine.config();
        let stream = &self.stream;
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let qr_dim = cfg.q_lora_rank;
        let rope_dim = cfg.qk_rope_head_dim;
        let hc = cfg.hc_mult;
        let win = cfg.sliding_window;
        let inter = cfg.moe_intermediate_size;
        let vocab = cfg.vocab_size;
        let mrank = cfg.dspark_markov_rank;
        let scale = 1.0 / (hd as f32).sqrt();
        let last_pos_ptr = self.pos_ids_gpu.device_ptr(stream).0;
        let draft_pos_ptr = last_pos_ptr + size_of::<u32>() as u64;
        let total_kv = valid_ring + bsz;
        let mut nodes = 0usize;

        // 1. Project anchor target tap -> `main_x` (`[1, d]`) & init `pre_mix` + dense KV indices.
        kernels.launch_linear(
            stream,
            &self.main_proj,
            anchor_main_hidden_ptr,
            self.commit_proj_raw.device_ptr(stream).0,
            1,
        )?;
        kernels.launch_rmsnorm(
            stream,
            self.commit_proj_raw.device_ptr(stream).0,
            self.main_norm.device_ptr(stream).0,
            self.commit_main_x.device_ptr(stream).0,
            cfg.rms_norm_eps,
            d,
            1,
        )?;
        kernels.launch_init_pre_mix_f32(stream, self.pre_mix_gpu.device_ptr(stream).0, bsz, hc)?;
        kernels.launch_fill_dense_kv_idxs(
            stream,
            self.idxs_gpu.device_ptr(stream).0,
            bsz,
            total_kv,
            total_kv,
            false,
        )?;
        nodes += 4;

        // 2. All MTP layers with bidirectional `[ring_window, draft_block]` SWA + MoE.
        //    `h_gpu -> h_alt_gpu -> h_gpu` every layer; `pre_mix` ping-pongs cleanly on `m % 2`.
        for (m, layer) in self.layers.iter().enumerate() {
            let (cur_pm, next_pm) = if m.is_multiple_of(2) {
                (&self.pre_mix_gpu, &self.ffn_pre_gpu)
            } else {
                (&self.ffn_pre_gpu, &self.pre_mix_gpu)
            };

            kernels.launch_linear(
                stream,
                &layer.wkv,
                self.commit_main_x.device_ptr(stream).0,
                self.commit_mkv_raw.device_ptr(stream).0,
                1,
            )?;
            kernels.launch_rmsnorm(
                stream,
                self.commit_mkv_raw.device_ptr(stream).0,
                layer.kv_norm.device_ptr(stream).0,
                self.commit_mkv_normed.device_ptr(stream).0,
                cfg.rms_norm_eps,
                hd,
                1,
            )?;
            kernels.launch_rope_partial(
                stream,
                self.commit_mkv_normed.device_ptr(stream).0,
                cos_ptr,
                sin_ptr,
                last_pos_ptr,
                1,
                1,
                hd,
                rope_dim,
                false,
            )?;
            kernels.launch_write_swa_ring_one_pos_bf16(
                stream,
                self.commit_mkv_normed.device_ptr(stream).0,
                self.window_kv_gpu[m].device_ptr(stream).0,
                last_pos_ptr,
                win,
                hd,
            )?;
            nodes += 4;

            kernels.run_hc_mixes_gpu(
                stream,
                &engine.ones_hc_dim,
                &self.h_gpu,
                &layer.hc_attn,
                &self.h_normed_gpu,
                &self.mixes_bf16_gpu,
                &self.mixes_f32_gpu,
                &self.attn_pre_gpu,
                &self.attn_post_gpu,
                &self.attn_comb_gpu,
                bsz,
                hc,
                d,
                cfg.hc_sinkhorn_iters,
                cfg.hc_eps,
                cfg.rms_norm_eps,
            )?;
            let _ = kernels.launch_mhc_pre_rmsnorm(
                stream,
                self.h_gpu.device_ptr(stream).0,
                cur_pm.device_ptr(stream).0,
                layer.attn_norm.device_ptr(stream).0,
                self.pre_collapsed_gpu.device_ptr(stream).0,
                self.x_in_gpu.device_ptr(stream).0,
                bsz,
                hc,
                d,
                cfg.rms_norm_eps,
            )?;
            kernels.launch_linear(
                stream,
                &layer.wq_a,
                self.x_in_gpu.device_ptr(stream).0,
                self.qr_raw_gpu.device_ptr(stream).0,
                bsz,
            )?;
            kernels.launch_rmsnorm(
                stream,
                self.qr_raw_gpu.device_ptr(stream).0,
                layer.q_norm.device_ptr(stream).0,
                self.qr_gpu.device_ptr(stream).0,
                cfg.rms_norm_eps,
                qr_dim,
                bsz,
            )?;
            kernels.launch_linear(
                stream,
                &layer.wq_b,
                self.qr_gpu.device_ptr(stream).0,
                self.q_gpu.device_ptr(stream).0,
                bsz,
            )?;
            kernels.launch_rope_partial(
                stream,
                self.q_gpu.device_ptr(stream).0,
                cos_ptr,
                sin_ptr,
                draft_pos_ptr,
                bsz,
                nh,
                hd,
                rope_dim,
                false,
            )?;
            kernels.launch_linear(
                stream,
                &layer.wkv,
                self.x_in_gpu.device_ptr(stream).0,
                self.draft_kv_raw_gpu.device_ptr(stream).0,
                bsz,
            )?;
            kernels.launch_rmsnorm(
                stream,
                self.draft_kv_raw_gpu.device_ptr(stream).0,
                layer.kv_norm.device_ptr(stream).0,
                self.draft_kv_gpu.device_ptr(stream).0,
                cfg.rms_norm_eps,
                hd,
                bsz,
            )?;
            kernels.launch_rope_partial(
                stream,
                self.draft_kv_gpu.device_ptr(stream).0,
                cos_ptr,
                sin_ptr,
                draft_pos_ptr,
                bsz,
                1,
                hd,
                rope_dim,
                false,
            )?;
            launch_memcpy_dtod_bytes(
                stream,
                self.kv_cat_gpu.device_ptr(stream).0,
                self.window_kv_gpu[m].device_ptr(stream).0,
                valid_ring * hd * size_of::<u16>(),
            )?;
            launch_memcpy_dtod_bytes(
                stream,
                self.kv_cat_gpu.device_ptr(stream).0 + (valid_ring * hd * size_of::<u16>()) as u64,
                self.draft_kv_gpu.device_ptr(stream).0,
                bsz * hd * size_of::<u16>(),
            )?;
            kernels.launch_sparse_kv_attn_sink(
                stream,
                self.q_gpu.device_ptr(stream).0,
                self.kv_cat_gpu.device_ptr(stream).0,
                self.idxs_gpu.device_ptr(stream).0,
                layer.attn_sink.device_ptr(stream).0,
                self.attn_o_gpu.device_ptr(stream).0,
                bsz,
                nh,
                hd,
                total_kv,
                total_kv,
                scale,
            )?;
            kernels.launch_rope_partial(
                stream,
                self.attn_o_gpu.device_ptr(stream).0,
                cos_ptr,
                sin_ptr,
                draft_pos_ptr,
                bsz,
                nh,
                hd,
                rope_dim,
                true,
            )?;
            kernels.run_grouped_wo_gpu(
                stream,
                &layer.wo_a_groups,
                &layer.wo_b,
                &self.attn_o_gpu,
                &self.wo_proj_gpu,
                &self.wo_g_in_gpu,
                &self.wo_g_out_gpu,
                &self.sub_out_gpu,
                bsz,
                nh,
                hd,
                cfg.o_groups,
                cfg.o_lora_rank,
            )?;
            kernels.launch_mhc_post(
                stream,
                self.h_gpu.device_ptr(stream).0,
                self.sub_out_gpu.device_ptr(stream).0,
                self.attn_post_gpu.device_ptr(stream).0,
                self.attn_comb_gpu.device_ptr(stream).0,
                self.h_alt_gpu.device_ptr(stream).0,
                bsz,
                hc,
                d,
            )?;
            nodes += 20 + cfg.o_groups * 3;

            // FFN/MoE sub-block (`h_alt_gpu -> h_gpu`).
            kernels.run_hc_mixes_gpu(
                stream,
                &engine.ones_hc_dim,
                &self.h_alt_gpu,
                &layer.hc_ffn,
                &self.h_normed_gpu,
                &self.mixes_bf16_gpu,
                &self.mixes_f32_gpu,
                next_pm,
                &self.ffn_post_gpu,
                &self.ffn_comb_gpu,
                bsz,
                hc,
                d,
                cfg.hc_sinkhorn_iters,
                cfg.hc_eps,
                cfg.rms_norm_eps,
            )?;
            let _ = kernels.launch_mhc_pre_rmsnorm(
                stream,
                self.h_alt_gpu.device_ptr(stream).0,
                self.attn_pre_gpu.device_ptr(stream).0,
                layer.ffn_norm.device_ptr(stream).0,
                self.pre_collapsed_gpu.device_ptr(stream).0,
                self.x_in_gpu.device_ptr(stream).0,
                bsz,
                hc,
                d,
                cfg.rms_norm_eps,
            )?;
            let (_, topk_exp) = cfg.moe_counts_for_layer(cfg.num_hidden_layers + m);
            kernels.run_moe_gpu(
                stream,
                &layer.ffn,
                &engine.absvq_cbs,
                &self.x_in_gpu,
                &self.router_logits_bf16,
                &self.router_logits_f32,
                &self.topk_ids_gpu,
                &self.topk_weights_gpu,
                &self.csr,
                &self.expert_hidden_gpu,
                &self.sh_gate_gpu,
                &self.sh_up_gpu,
                &self.sh_act_gpu,
                &self.sh_out_gpu,
                &self.sub_out_gpu,
                bsz,
                d,
                inter,
                topk_exp,
                cfg.scoring_func,
                cfg.gate_temp,
                cfg.norm_topk_prob,
                cfg.routed_scaling_factor,
                cfg.swiglu_limit,
            )?;
            kernels.launch_mhc_post(
                stream,
                self.h_alt_gpu.device_ptr(stream).0,
                self.sub_out_gpu.device_ptr(stream).0,
                self.ffn_post_gpu.device_ptr(stream).0,
                self.ffn_comb_gpu.device_ptr(stream).0,
                self.h_gpu.device_ptr(stream).0,
                bsz,
                hc,
                d,
            )?;
            nodes += 16;
        }

        // 3. Final collapse (`x_slots_gpu`, unnormed — required by `confidence_head`!) + norm +
        //    batched base LM head (`[bsz, vocab]`). Must NOT use fused `launch_mhc_pre_rmsnorm`
        //    here because the fused kernel skips materializing `x_slots_gpu`.
        let final_pm = if self.layers.len().is_multiple_of(2) {
            &self.pre_mix_gpu
        } else {
            &self.ffn_pre_gpu
        };
        kernels.launch_mhc_pre(
            stream,
            self.h_gpu.device_ptr(stream).0,
            final_pm.device_ptr(stream).0,
            self.x_slots_gpu.device_ptr(stream).0,
            bsz,
            hc,
            d,
        )?;
        kernels.launch_rmsnorm(
            stream,
            self.x_slots_gpu.device_ptr(stream).0,
            self.final_norm.device_ptr(stream).0,
            self.x_normed_gpu.device_ptr(stream).0,
            cfg.rms_norm_eps,
            d,
            bsz,
        )?;
        kernels.launch_head_to_f32(
            stream,
            head_gpu,
            self.x_normed_gpu.device_ptr(stream).0,
            self.base_logits_bf16_gpu.device_ptr(stream).0,
            self.base_logits_f32_gpu.device_ptr(stream).0,
            bsz,
        )?;
        nodes += 4;

        // 4. Greedy autoregressive Markov walk + argmax + top2_softmax_probs + confidence head
        //    (captured inside the SAME CUDA Graph!).
        if greedy_markov {
            let draft_toks_base = self.draft_toks_gpu.device_ptr(stream).0;
            let base_logits_f32_base = self.base_logits_f32_gpu.device_ptr(stream).0;
            let x_slots_base = self.x_slots_gpu.device_ptr(stream).0;
            for s in 0..bsz {
                let prev_tok_ptr = draft_toks_base + (s * size_of::<u32>()) as u64;
                let next_tok_ptr = draft_toks_base + ((s + 1) * size_of::<u32>()) as u64;
                let base_slot_ptr = base_logits_f32_base + (s * vocab * size_of::<f32>()) as u64;
                let x_slot_ptr = x_slots_base + (s * d * size_of::<u16>()) as u64;

                kernels.launch_embed_gather_expand_bf16(
                    stream,
                    self.markov_embed.device_ptr(stream).0,
                    prev_tok_ptr,
                    self.markov_emb_gpu.device_ptr(stream).0,
                    1,
                    1,
                    mrank,
                )?;
                nodes += 1 + self.enqueue_markov_bias_add_gpu(kernels, base_slot_ptr, vocab)?;
                kernels.launch_argmax_f32(
                    stream,
                    self.slot_logits_f32_gpu.device_ptr(stream).0,
                    next_tok_ptr,
                    1,
                    vocab,
                )?;
                kernels.launch_top2_softmax_probs_f32(
                    stream,
                    self.slot_logits_f32_gpu.device_ptr(stream).0,
                    self.top1_probs_gpu.device_ptr(stream).0,
                    self.top2_toks_gpu.device_ptr(stream).0,
                    self.top2_probs_gpu.device_ptr(stream).0,
                    vocab,
                    s,
                )?;
                kernels.launch_dspark_confidence_dot(
                    stream,
                    x_slot_ptr,
                    self.markov_emb_gpu.device_ptr(stream).0,
                    self.conf_proj.device_ptr(stream).0,
                    self.conf_gpu.device_ptr(stream).0,
                    d,
                    mrank,
                    s,
                )?;
                nodes += 3;
            }
        }

        Ok(nodes)
    }

    /// Runs one GPU-resident DSpark draft round proposing `draft_len` parallel slots (`1..=max_bsz`,
    /// supporting adaptive `T_TILE=8` draft lengths up to `K = 6`, bit-exact CUDA Graph capture,
    /// optional row-wise INT8 `markov_head`, and exact per-slot `top1`/`top2` probabilities).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "full 100% GPU-resident DSpark forward with CUDA Graph capture/replay, INT8 markov_head, and top1/top2 extraction"
    )]
    pub fn draft_block_gpu_with_len(
        &mut self,
        engine: &Dsv41CudaEngine,
        anchor_tok: u32,
        anchor_main_hidden_gpu: &CudaSlice<u16>,
        last_pos: usize,
        draft_len: usize,
        temperature: f32,
        adaptive_conf_threshold: Option<f32>,
        rng: &mut u64,
    ) -> Result<DSparkDraftOutput> {
        let cfg = engine.config();
        let stream = &self.stream;
        let kernels = engine.kernels();
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let win = cfg.sliding_window;
        let bsz = draft_len.clamp(1, self.max_bsz);
        let vocab = cfg.vocab_size;
        let mrank = cfg.dspark_markov_rank;
        let is_greedy = temperature <= 0.0;

        let embed = engine
            .embed
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Dsv41CudaDSpark requires embed"))?;
        let head_gpu = engine
            .head
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Dsv41CudaDSpark requires GPU head"))?;

        let (cos_ptr, sin_ptr, swa_rope_gen) = {
            let mut guard = engine.swa_rope.lock().expect("swa_rope lock");
            guard.ensure_len(stream, last_pos + bsz + 2)?;
            (
                guard.cos.device_ptr(stream).0,
                guard.sin.device_ptr(stream).0,
                guard.generation,
            )
        };

        // Canonicalize double-buffered scratch pointers so graph keys remain invariant.
        if self.h_gpu.device_ptr(stream).0 > self.h_alt_gpu.device_ptr(stream).0 {
            std::mem::swap(&mut self.h_gpu, &mut self.h_alt_gpu);
        }
        if self.pre_mix_gpu.device_ptr(stream).0 > self.ffn_pre_gpu.device_ptr(stream).0 {
            std::mem::swap(&mut self.pre_mix_gpu, &mut self.ffn_pre_gpu);
        }

        // Pre-graph tiny HtoD inputs: embed `[anchor_tok, noise, ...]`, `pos_ids`, `draft_toks[0]`.
        let mut tok_ids_h = vec![cfg.dspark_noise_token_id; bsz];
        tok_ids_h[0] = anchor_tok;
        embed.gather_expand_to_gpu(
            &kernels,
            stream,
            &tok_ids_h,
            &mut self.tok_ids_gpu,
            Some(&mut self.x_in_gpu),
            &mut self.h_gpu,
            hc,
            d,
        )?;
        let pos_ids_h: Vec<u32> = (0..=bsz).map(|s| (last_pos + s) as u32).collect();
        stream.memcpy_htod(&pos_ids_h, &mut self.pos_ids_gpu.slice_mut(0..=bsz))?;
        stream.memcpy_htod(&[anchor_tok], &mut self.draft_toks_gpu.slice_mut(0..1))?;

        let valid_ring = (last_pos + 1).min(win);
        let anchor_ptr = anchor_main_hidden_gpu.device_ptr(stream).0;
        let kgen = engine
            .kernel_generation
            .load(Ordering::Acquire)
            .wrapping_add(self.local_kernel_gen);
        if self.graph_cache.kernel_generation != kgen
            || self.graph_cache.swa_rope_gen != swa_rope_gen
        {
            self.graph_cache.clear(kgen, swa_rope_gen);
        }

        let can_graph = self.cuda_graph_enabled && valid_ring == win;
        if can_graph {
            self.graph_cache
                .sync_generations(kgen, swa_rope_gen, &kernels);
            let gkey = DSparkGraphKey {
                bsz,
                anchor_ptr,
                greedy: is_greedy,
                h_ptr: self.h_gpu.device_ptr(stream).0,
                pre_mix_ptr: self.pre_mix_gpu.device_ptr(stream).0,
            };
            if !self.graph_cache.graphs.contains_key(&gkey) {
                let label = format!("dsv41_dspark_k{bsz}_g{}", usize::from(is_greedy));
                let mut n_nodes = 0usize;
                let graph = capture_graph(stream, &label, || {
                    n_nodes = self.enqueue_draft_body_gpu(
                        engine, &kernels, head_gpu, cos_ptr, sin_ptr, anchor_ptr, bsz, valid_ring,
                        is_greedy,
                    )?;
                    Ok(())
                })?;
                self.graph_cache.graphs.insert(gkey, graph);
                self.graph_cache.nodes.insert(gkey, n_nodes);
                self.graph_cache.record_capture(n_nodes);
            }
            self.graph_cache.graphs.launch(&gkey)?;
            let n_nodes = self.graph_cache.nodes[&gkey];
            self.graph_cache.record_launch(n_nodes);
        } else {
            self.enqueue_draft_body_gpu(
                engine, &kernels, head_gpu, cos_ptr, sin_ptr, anchor_ptr, bsz, valid_ring,
                is_greedy,
            )?;
        }
        self.kv_len = self.kv_len.max(last_pos + 1);

        let (
            mut tokens,
            mut logits_out,
            confidence,
            mut top1_probs,
            mut top2_tokens,
            mut top2_probs,
        ) = if is_greedy {
            let toks = stream.clone_dtoh(&self.draft_toks_gpu.slice(1..=bsz))?;
            let conf = stream.clone_dtoh(&self.conf_gpu.slice(0..bsz))?;
            let p1 = stream.clone_dtoh(&self.top1_probs_gpu.slice(0..bsz))?;
            let t2 = stream.clone_dtoh(&self.top2_toks_gpu.slice(0..bsz))?;
            let p2 = stream.clone_dtoh(&self.top2_probs_gpu.slice(0..bsz))?;
            (toks, Vec::new(), conf, p1, t2, p2)
        } else {
            let draft_toks_base = self.draft_toks_gpu.device_ptr(stream).0;
            let base_logits_f32_base = self.base_logits_f32_gpu.device_ptr(stream).0;
            let x_slots_base = self.x_slots_gpu.device_ptr(stream).0;
            let slot_bytes = vocab * size_of::<f32>();
            let inv_temp = 1.0_f32 / temperature.max(1e-6);
            let seed = splitmix64(rng);
            let seed_lo = seed as u32;
            let seed_hi = (seed >> 32) as u32;
            let need_logits = self.return_stochastic_logits;

            // Zero-sync GPU Gumbel-Max stochastic Markov walk across all `bsz` slots.
            for s in 0..bsz {
                let prev_tok_ptr = draft_toks_base + (s * size_of::<u32>()) as u64;
                let next_tok_ptr = draft_toks_base + ((s + 1) * size_of::<u32>()) as u64;
                let base_slot_ptr = base_logits_f32_base + (s * slot_bytes) as u64;
                let x_slot_ptr = x_slots_base + (s * d * size_of::<u16>()) as u64;

                kernels.launch_embed_gather_expand_bf16(
                    stream,
                    self.markov_embed.device_ptr(stream).0,
                    prev_tok_ptr,
                    self.markov_emb_gpu.device_ptr(stream).0,
                    1,
                    1,
                    mrank,
                )?;
                let _ = self.enqueue_markov_bias_add_gpu(&kernels, base_slot_ptr, vocab)?;
                kernels.launch_gumbel_sample_softmax_prob_f32(
                    stream,
                    self.slot_logits_f32_gpu.device_ptr(stream).0,
                    next_tok_ptr,
                    self.top1_probs_gpu.device_ptr(stream).0,
                    vocab,
                    s,
                    inv_temp,
                    seed_lo,
                    seed_hi,
                )?;
                kernels.launch_dspark_confidence_dot(
                    stream,
                    x_slot_ptr,
                    self.markov_emb_gpu.device_ptr(stream).0,
                    self.conf_proj.device_ptr(stream).0,
                    self.conf_gpu.device_ptr(stream).0,
                    d,
                    mrank,
                    s,
                )?;
                if need_logits {
                    // Reuse the already-consumed `base_logits_f32_gpu[s]` row so all `bsz`
                    // final slot logits are read back in a single contiguous DtoH copy.
                    launch_memcpy_dtod_bytes(
                        stream,
                        base_slot_ptr,
                        self.slot_logits_f32_gpu.device_ptr(stream).0,
                        slot_bytes,
                    )?;
                }
            }
            let toks = stream.clone_dtoh(&self.draft_toks_gpu.slice(1..=bsz))?;
            let conf = stream.clone_dtoh(&self.conf_gpu.slice(0..bsz))?;
            let p1 = stream.clone_dtoh(&self.top1_probs_gpu.slice(0..bsz))?;
            let logits_rows = if need_logits {
                let all = stream.clone_dtoh(&self.base_logits_f32_gpu.slice(0..bsz * vocab))?;
                (0..bsz)
                    .map(|s| all[s * vocab..(s + 1) * vocab].to_vec())
                    .collect()
            } else {
                Vec::new()
            };
            (toks, logits_rows, conf, p1, Vec::new(), Vec::new())
        };

        if let Some(thresh) = adaptive_conf_threshold {
            let mut keep = 1usize;
            while keep < tokens.len() && sigmoid_f32(confidence[keep]) >= thresh {
                keep += 1;
            }
            tokens.truncate(keep);
            if !logits_out.is_empty() {
                logits_out.truncate(keep);
            }
            top1_probs.truncate(keep);
            top2_tokens.truncate(keep);
            top2_probs.truncate(keep);
        }

        Ok(DSparkDraftOutput {
            tokens,
            logits: logits_out,
            confidence,
            top1_probs,
            top2_tokens,
            top2_probs,
        })
    }

    /// Copies the pre-`mtp.2.norm` BF16 slot hidden states (`[n_slots * hidden_size]`) produced by
    /// the most recent [`Self::draft_block_gpu_with_len`] call to host memory.
    ///
    /// Used exclusively by offline quant-aligned DSpark distillation capture (zero overhead during
    /// normal inference).
    pub fn copy_last_x_slots_bf16(&self, n_slots: usize, hidden_size: usize) -> Result<Vec<u16>> {
        let n_elems = n_slots.saturating_mul(hidden_size);
        ensure!(
            n_elems <= self.x_slots_gpu.len(),
            "requested x_slots_bf16 ({n_elems}) exceeds buffer ({})",
            self.x_slots_gpu.len()
        );
        Ok(self
            .stream
            .clone_dtoh(&self.x_slots_gpu.slice(0..n_elems))?)
    }
}
