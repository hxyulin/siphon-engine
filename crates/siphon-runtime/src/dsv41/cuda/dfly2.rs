//! 100% GPU-resident zero-KV-cache DFly-2 drafter.

use super::dspark::GpuDsparkLayerWeights;
use super::engine::Dsv41CudaEngine;
use super::f32_slice_to_bf16_bits;
use super::kernels::{Dsv41CudaKernels, GpuMoeCsrScratch};
use super::loader::{
    PinnedStreamUploader, RopeTableGpu, upload_draft_layer_from_reader, upload_linear_from_reader,
    upload_wo_a_groups_from_reader,
};
use super::state::Dsv41CudaState;
use super::weights::{GpuHcWeights, GpuLinearWeight, GpuMoeWeights, upload_wo_a_groups};
use crate::dsv41::cpu::precompute_rope_inv_freq;
use crate::dsv41::{
    Dfly2AttentiveCorrectionConfig, Dfly2Config, Dfly2DraftOutput, Dfly2Weights, Dsv41ExpertWeight,
};
use crate::gpu::GpuArchCaps;
use crate::host_sampling::sample_logits_host;
use anyhow::{Result, ensure};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr as _};
use half::bf16;
use siphon::SamplingParams;
use siphon_kernels::{CanonicalBundleSpec, CanonicalMoeKind, canonical_bundle_spec_for_dsv41};
use std::path::Path;
use std::sync::{Arc, Mutex};

// ---------------------------------------------------------------------------
// 7. GPU-Resident Zero-KV-Cache DFly-2 Drafter (`Dsv41CudaDfly2`)
// ---------------------------------------------------------------------------

struct GpuDfly2MtpFusionWeights {
    pub(super) mode: u32,
    enorm: CudaSlice<u16>,
    hnorm: CudaSlice<u16>,
    eh_proj: GpuLinearWeight,
    gate: CudaSlice<f32>,
    mask_gate: Option<CudaSlice<f32>>,
}

impl GpuDfly2MtpFusionWeights {
    pub(super) fn gpu_bytes(&self) -> u64 {
        ((self.enorm.len() + self.hnorm.len()) * size_of::<u16>()
            + (self.gate.len() + self.mask_gate.as_ref().map_or(0, CudaSlice::len))
                * size_of::<f32>()) as u64
            + self.eh_proj.gpu_bytes()
    }
}

struct GpuDfly2AttentiveCorrectionWeights {
    pub(super) cfg: Dfly2AttentiveCorrectionConfig,
    q_in: GpuLinearWeight,
    pub(super) q_norm: CudaSlice<u16>,
    pub(super) wq_b: GpuLinearWeight,
    pub(super) attn_sink: CudaSlice<f32>,
    pub(super) wo_a_groups: Vec<GpuLinearWeight>,
    pub(super) wo_b: GpuLinearWeight,
    kv_in: Option<GpuLinearWeight>,
    pub(super) kv_norm: Option<CudaSlice<u16>>,
    block_sink: Option<CudaSlice<f32>>,
    block_rel_bias: Option<CudaSlice<f32>>,
    block_gate: Option<GpuLinearWeight>,
    block_gate_bias: Option<CudaSlice<f32>>,
}

impl GpuDfly2AttentiveCorrectionWeights {
    pub(super) fn gpu_bytes(&self) -> u64 {
        let u16_b = (self.q_norm.len() + self.kv_norm.as_ref().map_or(0, CudaSlice::len))
            * size_of::<u16>();
        let f32_b = (self.attn_sink.len()
            + self.block_sink.as_ref().map_or(0, CudaSlice::len)
            + self.block_rel_bias.as_ref().map_or(0, CudaSlice::len)
            + self.block_gate_bias.as_ref().map_or(0, CudaSlice::len))
            * size_of::<f32>();
        (u16_b + f32_b) as u64
            + self.q_in.gpu_bytes()
            + self.wq_b.gpu_bytes()
            + self
                .wo_a_groups
                .iter()
                .map(GpuLinearWeight::gpu_bytes)
                .sum::<u64>()
            + self.wo_b.gpu_bytes()
            + self.kv_in.as_ref().map_or(0, GpuLinearWeight::gpu_bytes)
            + self
                .block_gate
                .as_ref()
                .map_or(0, GpuLinearWeight::gpu_bytes)
    }
}

struct GpuDfly2HiddenCorrectionWeights {
    hidden_norm: CudaSlice<u16>,
    embed_norm: CudaSlice<u16>,
    gate_proj: GpuLinearWeight,
    up_proj: GpuLinearWeight,
    down_proj: GpuLinearWeight,
    attention: Option<GpuDfly2AttentiveCorrectionWeights>,
}

impl GpuDfly2HiddenCorrectionWeights {
    pub(super) fn gpu_bytes(&self) -> u64 {
        ((self.hidden_norm.len() + self.embed_norm.len()) * size_of::<u16>()) as u64
            + self.gate_proj.gpu_bytes()
            + self.up_proj.gpu_bytes()
            + self.down_proj.gpu_bytes()
            + self
                .attention
                .as_ref()
                .map_or(0, GpuDfly2AttentiveCorrectionWeights::gpu_bytes)
    }
}

/// 100% GPU-resident zero-KV-cache DFly-2 drafter (`AngelSlim/DS-V4.1-Flash-DFly2-B6`).
///
/// Reads target layers' already-resident GPU KV caches (`window_kv_gpu`, `compress_kv_gpu`),
/// cached `topk_idxs`, and post-`final_norm` hidden state directly on GPU (ZERO target KV
/// download to host!), runs `mtp_fusion`, all draft mHC + CSA2 + MoE layers, `final_norm`,
/// `hidden_correction`, gated `attentive_correction`, and shared GPU `head` + `laminar_argmax_f32`
/// — downloading only `block_size - 1` `u32` draft tokens (`20–24 bytes` DtoH!).
pub struct Dsv41CudaDfly2 {
    pub(super) stream: Arc<CudaStream>,
    pub(super) arch_caps: GpuArchCaps,
    pub(super) bundle_spec: CanonicalBundleSpec,
    pub(super) shares_engine_kernels: bool,
    pub(super) config: Dfly2Config,
    pub(super) kernels: Arc<Dsv41CudaKernels>,
    rope: Mutex<RopeTableGpu>,
    mtp_fusion: Option<GpuDfly2MtpFusionWeights>,
    pub(super) layers: Vec<GpuDsparkLayerWeights>,
    pub(super) final_norm: CudaSlice<u16>,
    hidden_correction: Option<GpuDfly2HiddenCorrectionWeights>,
    pub(super) ones_hc_dim: CudaSlice<u16>,
    // Pre-allocated GPU scratch arena.
    pub(super) tok_ids_gpu: CudaSlice<u32>,
    pub(super) pos_ids_gpu: CudaSlice<u32>,
    draft_hidden_gpu: CudaSlice<u16>,
    eh_cat_gpu: CudaSlice<u16>,
    eh_fused_gpu: CudaSlice<u16>,
    pub(super) h_gpu: CudaSlice<u16>,
    pub(super) h_alt_gpu: CudaSlice<u16>,
    pub(super) h_normed_gpu: CudaSlice<u16>,
    collapsed_gpu: CudaSlice<u16>,
    pub(super) mixes_bf16_gpu: CudaSlice<u16>,
    pub(super) mixes_f32_gpu: CudaSlice<f32>,
    pub(super) attn_pre_gpu: CudaSlice<f32>,
    pub(super) attn_post_gpu: CudaSlice<f32>,
    pub(super) attn_comb_gpu: CudaSlice<f32>,
    pub(super) ffn_pre_gpu: CudaSlice<f32>,
    pub(super) ffn_post_gpu: CudaSlice<f32>,
    pub(super) ffn_comb_gpu: CudaSlice<f32>,
    norm_tmp_gpu: CudaSlice<u16>,
    pub(super) x_in_gpu: CudaSlice<u16>,
    pub(super) sub_out_gpu: CudaSlice<u16>,
    pub(super) qr_raw_gpu: CudaSlice<u16>,
    pub(super) qr_gpu: CudaSlice<u16>,
    pub(super) q_gpu: CudaSlice<u16>,
    pub(super) draft_kv_raw_gpu: CudaSlice<u16>,
    draft_latents_gpu: CudaSlice<u16>,
    pub(super) attn_o_gpu: CudaSlice<u16>,
    pub(super) wo_proj_gpu: CudaSlice<u16>,
    pub(super) wo_g_in_gpu: CudaSlice<u16>,
    pub(super) wo_g_out_gpu: CudaSlice<u16>,
    target_kv_bufs: Vec<CudaSlice<u16>>,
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
    hidden_final_gpu: CudaSlice<u16>,
    // Hidden-correction & attentive-correction scratch (`m = 1`).
    hc_prev_embed_gpu: CudaSlice<u16>,
    hc_inputs_gpu: CudaSlice<u16>,
    hc_gate_gpu: CudaSlice<u16>,
    hc_up_gpu: CudaSlice<u16>,
    hc_act_gpu: CudaSlice<u16>,
    hc_delta_gpu: CudaSlice<u16>,
    h_corr_gpu: CudaSlice<u16>,
    ac_qr_raw_gpu: CudaSlice<u16>,
    ac_qr_gpu: CudaSlice<u16>,
    ac_q_gpu: CudaSlice<u16>,
    ac_bk_raw_gpu: CudaSlice<u16>,
    ac_block_keys_gpu: CudaSlice<u16>,
    ac_read_gpu: CudaSlice<u16>,
    ac_gate_lin_gpu: CudaSlice<u16>,
    ac_wo_proj_gpu: CudaSlice<u16>,
    ac_out_gpu: CudaSlice<u16>,
    slot_logits_bf16_gpu: CudaSlice<u16>,
    pub(super) slot_logits_f32_gpu: CudaSlice<f32>,
    pub(super) draft_toks_gpu: CudaSlice<u32>,
}

impl Dsv41CudaDfly2 {
    /// Streams a DFly-2 checkpoint directory (`AngelSlim/DS-V4.1-Flash-DFly2-B6`) **1 draft layer
    /// at a time** onto `engine`'s CUDA device, dropping each host draft layer immediately after
    /// GPU upload (zero host `Vec<u8>` retention!).
    #[expect(
        clippy::too_many_lines,
        reason = "zero-copy mmap -> CUDA streaming upload of DFly-2 mtp_fusion, draft layers, final_norm, and hidden_correction"
    )]
    pub fn load_dir_streaming(engine: &Dsv41CudaEngine, dir: &Path) -> Result<Self> {
        let (cfg, mut reader) = Dfly2Weights::open_streaming_reader(dir)?;
        let stream = Arc::clone(engine.gpu().stream());
        let mut uploader = PinnedStreamUploader::new(&stream)?;
        ensure!(
            engine.embed.is_some() && engine.head.is_some(),
            "Dsv41CudaDfly2 requires embed and GPU head on target engine"
        );
        ensure!(
            cfg.block_size >= 2,
            "DFly-2 block_size ({}) must be >= 2",
            cfg.block_size
        );

        let mut has_bf16 = false;
        let mut has_mxfp4 = false;
        let mut has_nvfp4 = false;
        for l in 0..cfg.num_draft_layers {
            if reader.contains(&format!("model.layers.{l}.ffn.experts.0.w1.weight_scale")) {
                has_nvfp4 = true;
            } else if reader.contains(&format!("model.layers.{l}.ffn.experts.0.w1.scale")) {
                has_mxfp4 = true;
            } else {
                has_bf16 = true;
            }
        }
        let eng_kernels = engine.kernels();
        let (kernels, bundle_spec, shares_engine_kernels) =
            if eng_kernels.supports_moe_families(has_bf16, false, has_mxfp4, has_nvfp4) {
                (eng_kernels, engine.bundle_spec.clone(), true)
            } else {
                let mut spec = canonical_bundle_spec_for_dsv41(false, has_mxfp4, has_nvfp4);
                if has_bf16 && (has_mxfp4 || has_nvfp4) {
                    spec.moe = CanonicalMoeKind::All;
                }
                let k = Arc::new(Dsv41CudaKernels::compile_and_load(engine.gpu(), &spec)?);
                (k, spec, false)
            };

        let mtp_fusion = if let Some(ref mode_str) = cfg.mtp_fusion {
            let p = "model.mtp_fusion";
            let mode = match mode_str.as_str() {
                "slot0" => 0,
                "slot1" => 1,
                "broadcast" => 2,
                _ => 3,
            };
            Some(GpuDfly2MtpFusionWeights {
                mode,
                enorm: stream.clone_htod(&f32_slice_to_bf16_bits(
                    &reader.load_f32_vec(&format!("{p}.enorm.weight"))?,
                ))?,
                hnorm: stream.clone_htod(&f32_slice_to_bf16_bits(
                    &reader.load_f32_vec(&format!("{p}.hnorm.weight"))?,
                ))?,
                eh_proj: upload_linear_from_reader(
                    &stream,
                    &mut uploader,
                    &mut reader,
                    &format!("{p}.eh_proj"),
                )?,
                gate: stream.clone_htod(&reader.load_f32_vec(&format!("{p}.gate"))?)?,
                mask_gate: if reader.contains(&format!("{p}.mask_gate")) {
                    Some(stream.clone_htod(&reader.load_f32_vec(&format!("{p}.mask_gate"))?)?)
                } else {
                    None
                },
            })
        } else {
            None
        };

        let init_kv_rows = engine.config().sliding_window + cfg.index_topk + cfg.block_size + 8;
        let mut layers = Vec::with_capacity(cfg.num_draft_layers);
        let mut target_kv_bufs = Vec::with_capacity(cfg.num_draft_layers);
        for l in 0..cfg.num_draft_layers {
            layers.push(upload_draft_layer_from_reader(
                &stream,
                &mut uploader,
                &mut reader,
                &format!("model.layers.{l}"),
                cfg.n_routed_experts,
                cfg.o_groups,
                cfg.o_lora_rank,
                cfg.hc_mult,
                cfg.hidden_size,
            )?);
            target_kv_bufs.push(stream.alloc_zeros::<u16>(init_kv_rows * cfg.head_dim)?);
        }

        let final_norm = stream.clone_htod(&f32_slice_to_bf16_bits(
            &reader.load_f32_vec("model.final_norm.weight")?,
        ))?;

        let (hidden_correction, hc_inter) =
            if cfg.hidden_correction_intermediate_size.is_some()
                && reader.contains("model.hidden_correction.gate_proj.weight")
            {
                let hp = "model.hidden_correction";
                let gate_proj = upload_linear_from_reader(
                    &stream,
                    &mut uploader,
                    &mut reader,
                    &format!("{hp}.gate_proj"),
                )?;
                let hc_inter_dim = gate_proj.out_dim();
                let attention =
                    if let Some(ref ac_cfg) = cfg.attentive_correction {
                        let ap = format!("{hp}.attention");
                        let gated = ac_cfg.block_keys && ac_cfg.block_mode == "gated";
                        Some(GpuDfly2AttentiveCorrectionWeights {
                            cfg: ac_cfg.clone(),
                            q_in: upload_linear_from_reader(
                                &stream,
                                &mut uploader,
                                &mut reader,
                                &format!("{ap}.q_in"),
                            )?,
                            q_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
                                &reader.load_f32_vec(&format!("{ap}.q_norm.weight"))?,
                            ))?,
                            wq_b: upload_linear_from_reader(
                                &stream,
                                &mut uploader,
                                &mut reader,
                                &format!("{ap}.wq_b"),
                            )?,
                            attn_sink: stream
                                .clone_htod(&reader.load_f32_vec(&format!("{ap}.attn_sink"))?)?,
                            wo_a_groups: upload_wo_a_groups_from_reader(
                                &stream,
                                &mut uploader,
                                &mut reader,
                                &format!("{ap}.wo_a"),
                                cfg.o_groups,
                                cfg.o_lora_rank,
                            )?,
                            wo_b: upload_linear_from_reader(
                                &stream,
                                &mut uploader,
                                &mut reader,
                                &format!("{ap}.wo_b"),
                            )?,
                            kv_in: if ac_cfg.block_keys {
                                Some(upload_linear_from_reader(
                                    &stream,
                                    &mut uploader,
                                    &mut reader,
                                    &format!("{ap}.kv_in"),
                                )?)
                            } else {
                                None
                            },
                            kv_norm: if ac_cfg.block_keys {
                                Some(stream.clone_htod(&f32_slice_to_bf16_bits(
                                    &reader.load_f32_vec(&format!("{ap}.kv_norm.weight"))?,
                                ))?)
                            } else {
                                None
                            },
                            block_sink: if gated {
                                Some(stream.clone_htod(
                                    &reader.load_f32_vec(&format!("{ap}.block_sink"))?,
                                )?)
                            } else {
                                None
                            },
                            block_rel_bias: if gated {
                                Some(stream.clone_htod(
                                    &reader.load_f32_vec(&format!("{ap}.block_rel_bias"))?,
                                )?)
                            } else {
                                None
                            },
                            block_gate: if gated {
                                Some(upload_linear_from_reader(
                                    &stream,
                                    &mut uploader,
                                    &mut reader,
                                    &format!("{ap}.block_gate"),
                                )?)
                            } else {
                                None
                            },
                            block_gate_bias: if gated {
                                Some(stream.clone_htod(
                                    &reader.load_f32_vec(&format!("{ap}.block_gate_bias"))?,
                                )?)
                            } else {
                                None
                            },
                        })
                    } else {
                        None
                    };
                (
                    Some(GpuDfly2HiddenCorrectionWeights {
                        hidden_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
                            &reader.load_f32_vec(&format!("{hp}.hidden_norm.weight"))?,
                        ))?,
                        embed_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
                            &reader.load_f32_vec(&format!("{hp}.embed_norm.weight"))?,
                        ))?,
                        gate_proj,
                        up_proj: upload_linear_from_reader(
                            &stream,
                            &mut uploader,
                            &mut reader,
                            &format!("{hp}.up_proj"),
                        )?,
                        down_proj: upload_linear_from_reader(
                            &stream,
                            &mut uploader,
                            &mut reader,
                            &format!("{hp}.down_proj"),
                        )?,
                        attention,
                    }),
                    hc_inter_dim,
                )
            } else {
                (None, 1)
            };
        uploader.flush()?;
        drop(uploader);
        stream.synchronize()?;
        reader.evict_all_shard_files();

        Self::finish_init(
            engine,
            stream,
            &cfg,
            kernels,
            bundle_spec,
            shares_engine_kernels,
            mtp_fusion,
            layers,
            final_norm,
            hidden_correction,
            hc_inter,
            target_kv_bufs,
            init_kv_rows,
        )
    }

    /// Uploads `weights` onto `engine`'s CUDA device, sharing `engine.kernels` whenever all
    /// required expert formats are already compiled.
    pub fn new(engine: &Dsv41CudaEngine, weights: &Dfly2Weights) -> Result<Self> {
        let cfg = &weights.config;
        let stream = Arc::clone(engine.gpu().stream());
        ensure!(
            engine.embed.is_some() && engine.head.is_some(),
            "Dsv41CudaDfly2 requires embed and GPU head on target engine"
        );
        ensure!(
            cfg.block_size >= 2,
            "DFly-2 block_size ({}) must be >= 2",
            cfg.block_size
        );

        let eng_kernels = engine.kernels();
        let need_compile = weights.layers.iter().any(|l| {
            !eng_kernels.supports_expert(&l.ffn.experts_w1)
                || !eng_kernels.supports_expert(&l.ffn.experts_w2)
                || !eng_kernels.supports_expert(&l.ffn.experts_w3)
        });
        let (kernels, bundle_spec, shares_engine_kernels) = if need_compile {
            let mut has_bf16 = false;
            let mut has_absvq = false;
            let mut has_mxfp4 = false;
            let mut has_nvfp4 = false;
            for l in &weights.layers {
                for ew in [&l.ffn.experts_w1, &l.ffn.experts_w2, &l.ffn.experts_w3] {
                    match ew {
                        Dsv41ExpertWeight::Bf16 { .. } => has_bf16 = true,
                        Dsv41ExpertWeight::AbsVq4d256 { .. }
                        | Dsv41ExpertWeight::AbsVq4096 { .. }
                        | Dsv41ExpertWeight::AbsVq8d256 { .. }
                        | Dsv41ExpertWeight::AbsVq8d16 { .. }
                        | Dsv41ExpertWeight::QtipV2K3 { .. }
                        | Dsv41ExpertWeight::QtipV2K4 { .. }
                        | Dsv41ExpertWeight::QtipV2K5 { .. }
                        | Dsv41ExpertWeight::QtipV2K6 { .. }
                        | Dsv41ExpertWeight::QtipV2K7 { .. }
                        | Dsv41ExpertWeight::T16K2 { .. }
                        | Dsv41ExpertWeight::T16K3 { .. }
                        | Dsv41ExpertWeight::T16K4 { .. }
                        | Dsv41ExpertWeight::T16K5 { .. }
                        | Dsv41ExpertWeight::T16K6 { .. }
                        | Dsv41ExpertWeight::T16K7 { .. }
                        | Dsv41ExpertWeight::T16K8 { .. } => has_absvq = true,
                        Dsv41ExpertWeight::Mxfp4 { .. } => has_mxfp4 = true,
                        Dsv41ExpertWeight::Nvfp4 { .. } => has_nvfp4 = true,
                    }
                }
            }
            let mut spec = canonical_bundle_spec_for_dsv41(has_absvq, has_mxfp4, has_nvfp4);
            if has_bf16 && (has_absvq || has_mxfp4 || has_nvfp4) {
                spec.moe = CanonicalMoeKind::All;
            }
            let k = Arc::new(Dsv41CudaKernels::compile_and_load(engine.gpu(), &spec)?);
            (k, spec, false)
        } else {
            (eng_kernels, engine.bundle_spec.clone(), true)
        };

        let mtp_fusion = weights
            .mtp_fusion
            .as_ref()
            .map(|mf| Self::upload_mtp_fusion(&stream, mf))
            .transpose()?;

        let init_kv_rows = engine.config().sliding_window + cfg.index_topk + cfg.block_size + 8;
        let mut layers = Vec::with_capacity(weights.layers.len());
        let mut target_kv_bufs = Vec::with_capacity(weights.layers.len());
        for lw in &weights.layers {
            layers.push(Self::upload_draft_layer(&stream, cfg, lw)?);
            target_kv_bufs.push(stream.alloc_zeros::<u16>(init_kv_rows * cfg.head_dim)?);
        }

        let final_norm = stream.clone_htod(&f32_slice_to_bf16_bits(&weights.final_norm))?;
        let hc_inter = weights
            .hidden_correction
            .as_ref()
            .map_or(1, |h| h.gate_proj.out_dim());
        let hidden_correction = weights
            .hidden_correction
            .as_ref()
            .map(|hc_mod| Self::upload_hidden_correction(&stream, cfg, hc_mod))
            .transpose()?;

        Self::finish_init(
            engine,
            stream,
            cfg,
            kernels,
            bundle_spec,
            shares_engine_kernels,
            mtp_fusion,
            layers,
            final_norm,
            hidden_correction,
            hc_inter,
            target_kv_bufs,
            init_kv_rows,
        )
    }

    fn upload_mtp_fusion(
        stream: &Arc<CudaStream>,
        mf: &crate::dsv41::dfly2::Dfly2MtpFusionWeights,
    ) -> Result<GpuDfly2MtpFusionWeights> {
        let mode = match mf.mode.as_str() {
            "slot0" => 0,
            "slot1" => 1,
            "broadcast" => 2,
            _ => 3,
        };
        Ok(GpuDfly2MtpFusionWeights {
            mode,
            enorm: stream.clone_htod(&f32_slice_to_bf16_bits(&mf.enorm))?,
            hnorm: stream.clone_htod(&f32_slice_to_bf16_bits(&mf.hnorm))?,
            eh_proj: GpuLinearWeight::upload(stream, &mf.eh_proj)?,
            gate: stream.clone_htod(&mf.gate)?,
            mask_gate: mf
                .mask_gate
                .as_ref()
                .map(|mg| stream.clone_htod(mg))
                .transpose()?,
        })
    }

    fn upload_draft_layer(
        stream: &Arc<CudaStream>,
        cfg: &Dfly2Config,
        lw: &crate::dsv41::dfly2::Dfly2LayerWeights,
    ) -> Result<GpuDsparkLayerWeights> {
        Ok(GpuDsparkLayerWeights {
            attn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn_norm))?,
            attn_sink: stream.clone_htod(&lw.attn.attn_sink)?,
            wq_a: GpuLinearWeight::upload(stream, &lw.attn.wq_a)?,
            q_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn.q_norm))?,
            wq_b: GpuLinearWeight::upload(stream, &lw.attn.wq_b)?,
            wkv: GpuLinearWeight::upload(stream, &lw.attn.wkv)?,
            kv_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn.kv_norm))?,
            wo_a_groups: upload_wo_a_groups(stream, &lw.attn.wo_a, cfg.o_groups, cfg.o_lora_rank)?,
            wo_b: GpuLinearWeight::upload(stream, &lw.attn.wo_b)?,
            ffn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.ffn_norm))?,
            ffn: GpuMoeWeights::upload(stream, &lw.ffn)?,
            hc_attn: GpuHcWeights::upload(stream, &lw.hc_attn, cfg.hc_mult, cfg.hidden_size)?,
            hc_ffn: GpuHcWeights::upload(stream, &lw.hc_ffn, cfg.hc_mult, cfg.hidden_size)?,
        })
    }

    fn upload_hidden_correction(
        stream: &Arc<CudaStream>,
        cfg: &Dfly2Config,
        hc_mod: &crate::dsv41::dfly2::Dfly2HiddenCorrectionWeights,
    ) -> Result<GpuDfly2HiddenCorrectionWeights> {
        let attention = if let Some(ref ac) = hc_mod.attention {
            Some(GpuDfly2AttentiveCorrectionWeights {
                cfg: ac.cfg.clone(),
                q_in: GpuLinearWeight::upload(stream, &ac.q_in)?,
                q_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&ac.q_norm))?,
                wq_b: GpuLinearWeight::upload(stream, &ac.wq_b)?,
                attn_sink: stream.clone_htod(&ac.attn_sink)?,
                wo_a_groups: upload_wo_a_groups(stream, &ac.wo_a, cfg.o_groups, cfg.o_lora_rank)?,
                wo_b: GpuLinearWeight::upload(stream, &ac.wo_b)?,
                kv_in: ac
                    .kv_in
                    .as_ref()
                    .map(|w| GpuLinearWeight::upload(stream, w))
                    .transpose()?,
                kv_norm: ac
                    .kv_norm
                    .as_ref()
                    .map(|n| stream.clone_htod(&f32_slice_to_bf16_bits(n)))
                    .transpose()?,
                block_sink: ac
                    .block_sink
                    .as_ref()
                    .map(|v| stream.clone_htod(v))
                    .transpose()?,
                block_rel_bias: ac
                    .block_rel_bias
                    .as_ref()
                    .map(|v| stream.clone_htod(v))
                    .transpose()?,
                block_gate: ac
                    .block_gate
                    .as_ref()
                    .map(|w| GpuLinearWeight::upload(stream, w))
                    .transpose()?,
                block_gate_bias: ac
                    .block_gate_bias
                    .as_ref()
                    .map(|v| stream.clone_htod(v))
                    .transpose()?,
            })
        } else {
            None
        };
        Ok(GpuDfly2HiddenCorrectionWeights {
            hidden_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&hc_mod.hidden_norm))?,
            embed_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&hc_mod.embed_norm))?,
            gate_proj: GpuLinearWeight::upload(stream, &hc_mod.gate_proj)?,
            up_proj: GpuLinearWeight::upload(stream, &hc_mod.up_proj)?,
            down_proj: GpuLinearWeight::upload(stream, &hc_mod.down_proj)?,
            attention,
        })
    }

    #[expect(clippy::too_many_arguments, reason = "shared DFly-2 GPU finalizer")]
    fn finish_init(
        engine: &Dsv41CudaEngine,
        stream: Arc<CudaStream>,
        cfg: &Dfly2Config,
        kernels: Arc<Dsv41CudaKernels>,
        bundle_spec: CanonicalBundleSpec,
        shares_engine_kernels: bool,
        mtp_fusion: Option<GpuDfly2MtpFusionWeights>,
        layers: Vec<GpuDsparkLayerWeights>,
        final_norm: CudaSlice<u16>,
        hidden_correction: Option<GpuDfly2HiddenCorrectionWeights>,
        hc_inter: usize,
        target_kv_bufs: Vec<CudaSlice<u16>>,
        init_kv_rows: usize,
    ) -> Result<Self> {
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let bsz = cfg.block_size;
        let n_draft = bsz - 1;
        let inter = cfg.moe_intermediate_size;
        let mix_hc = (2 + hc) * hc;
        let vocab = cfg.vocab_size;
        let group_in = (nh / cfg.o_groups) * hd;

        let r = cfg.rope;
        let inv_freq = precompute_rope_inv_freq(
            cfg.qk_rope_head_dim,
            r.theta,
            r.original_seq_len,
            r.factor,
            r.beta_fast,
            r.beta_slow,
        );
        let init_rope = engine.config().max_position_embeddings.clamp(256, 4096);
        let rope = RopeTableGpu::new(&stream, inv_freq, init_rope)?;
        let ones_hc_dim = stream.clone_htod(&vec![bf16::ONE.to_bits(); hc * d])?;

        Ok(Self {
            arch_caps: engine.gpu().arch_caps(),
            bundle_spec,
            shares_engine_kernels,
            config: cfg.clone(),
            kernels,
            rope: Mutex::new(rope),
            mtp_fusion,
            layers,
            final_norm,
            hidden_correction,
            ones_hc_dim,
            tok_ids_gpu: stream.alloc_zeros::<u32>(bsz)?,
            pos_ids_gpu: stream.alloc_zeros::<u32>(bsz)?,
            draft_hidden_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            eh_cat_gpu: stream.alloc_zeros::<u16>(2 * d)?,
            eh_fused_gpu: stream.alloc_zeros::<u16>(d)?,
            h_gpu: stream.alloc_zeros::<u16>(bsz * hc * d)?,
            h_alt_gpu: stream.alloc_zeros::<u16>(bsz * hc * d)?,
            h_normed_gpu: stream.alloc_zeros::<u16>(bsz * hc * d)?,
            collapsed_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            mixes_bf16_gpu: stream.alloc_zeros::<u16>(bsz * mix_hc)?,
            mixes_f32_gpu: stream.alloc_zeros::<f32>(bsz * mix_hc)?,
            attn_pre_gpu: stream.alloc_zeros::<f32>(bsz * hc)?,
            attn_post_gpu: stream.alloc_zeros::<f32>(bsz * hc)?,
            attn_comb_gpu: stream.alloc_zeros::<f32>(bsz * hc * hc)?,
            ffn_pre_gpu: stream.alloc_zeros::<f32>(bsz * hc)?,
            ffn_post_gpu: stream.alloc_zeros::<f32>(bsz * hc)?,
            ffn_comb_gpu: stream.alloc_zeros::<f32>(bsz * hc * hc)?,
            norm_tmp_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            x_in_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            sub_out_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            qr_raw_gpu: stream.alloc_zeros::<u16>(bsz * cfg.q_lora_rank)?,
            qr_gpu: stream.alloc_zeros::<u16>(bsz * cfg.q_lora_rank)?,
            q_gpu: stream.alloc_zeros::<u16>(bsz * nh * hd)?,
            draft_kv_raw_gpu: stream.alloc_zeros::<u16>(bsz * hd)?,
            draft_latents_gpu: stream.alloc_zeros::<u16>(bsz * hd)?,
            attn_o_gpu: stream.alloc_zeros::<u16>(bsz * nh * hd)?,
            wo_proj_gpu: stream.alloc_zeros::<u16>(bsz * cfg.o_groups * cfg.o_lora_rank)?,
            wo_g_in_gpu: stream.alloc_zeros::<u16>(bsz * group_in)?,
            wo_g_out_gpu: stream.alloc_zeros::<u16>(bsz * cfg.o_lora_rank)?,
            target_kv_bufs,
            idxs_gpu: stream.alloc_zeros::<i32>(bsz * init_kv_rows)?,
            router_logits_bf16: stream.alloc_zeros::<u16>(bsz * cfg.n_routed_experts.max(1))?,
            router_logits_f32: stream.alloc_zeros::<f32>(bsz * cfg.n_routed_experts.max(1))?,
            topk_ids_gpu: stream.alloc_zeros::<u32>(bsz * cfg.num_experts_per_tok.max(1))?,
            topk_weights_gpu: stream.alloc_zeros::<f32>(bsz * cfg.num_experts_per_tok.max(1))?,
            csr: GpuMoeCsrScratch::new(&stream, bsz, cfg.num_experts_per_tok.max(1), d, inter)?,
            expert_hidden_gpu: stream
                .alloc_zeros::<u16>(bsz * cfg.num_experts_per_tok.max(1) * inter)?,
            sh_gate_gpu: stream.alloc_zeros::<u16>(bsz * inter)?,
            sh_up_gpu: stream.alloc_zeros::<u16>(bsz * inter)?,
            sh_act_gpu: stream.alloc_zeros::<u16>(bsz * inter)?,
            sh_out_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            hidden_final_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            hc_prev_embed_gpu: stream.alloc_zeros::<u16>(d)?,
            hc_inputs_gpu: stream.alloc_zeros::<u16>(2 * d)?,
            hc_gate_gpu: stream.alloc_zeros::<u16>(hc_inter)?,
            hc_up_gpu: stream.alloc_zeros::<u16>(hc_inter)?,
            hc_act_gpu: stream.alloc_zeros::<u16>(hc_inter)?,
            hc_delta_gpu: stream.alloc_zeros::<u16>(d)?,
            h_corr_gpu: stream.alloc_zeros::<u16>(d)?,
            ac_qr_raw_gpu: stream.alloc_zeros::<u16>(cfg.q_lora_rank)?,
            ac_qr_gpu: stream.alloc_zeros::<u16>(cfg.q_lora_rank)?,
            ac_q_gpu: stream.alloc_zeros::<u16>(nh * hd)?,
            ac_bk_raw_gpu: stream.alloc_zeros::<u16>(hd)?,
            ac_block_keys_gpu: stream.alloc_zeros::<u16>(n_draft * hd)?,
            ac_read_gpu: stream.alloc_zeros::<u16>(nh * hd)?,
            ac_gate_lin_gpu: stream.alloc_zeros::<u16>(nh)?,
            ac_wo_proj_gpu: stream.alloc_zeros::<u16>(cfg.o_groups * cfg.o_lora_rank)?,
            ac_out_gpu: stream.alloc_zeros::<u16>(d)?,
            slot_logits_bf16_gpu: stream.alloc_zeros::<u16>(vocab)?,
            slot_logits_f32_gpu: stream.alloc_zeros::<f32>(vocab)?,
            draft_toks_gpu: stream.alloc_zeros::<u32>(bsz)?,
            stream,
        })
    }

    #[must_use]
    pub const fn config(&self) -> &Dfly2Config {
        &self.config
    }

    /// Hot-reloads DFly-2's Laminar CUDA kernels via `cuModuleLoadData` while keeping 100% of
    /// DFly-2 GPU weights resident.
    pub fn reload_kernels(&mut self, jit_dir: Option<&Path>) -> Result<()> {
        self.stream.synchronize()?;
        let existing_glue = Arc::clone(&self.kernels.glue);
        let new_kernels = Dsv41CudaKernels::compile_and_load_with_dir(
            self.stream.context(),
            &self.arch_caps,
            &self.bundle_spec,
            jit_dir,
            Some(&existing_glue),
        )?;
        let _old = std::mem::replace(&mut self.kernels, Arc::new(new_kernels));
        Ok(())
    }

    pub(super) fn rebind_kernels(&mut self, kernels: Arc<Dsv41CudaKernels>) {
        self.kernels = kernels;
    }

    /// Total GPU VRAM bytes occupied by DFly-2 weights, target-KV staging buffers, and scratch.
    #[must_use]
    pub fn gpu_bytes(&self) -> u64 {
        let weights = self
            .mtp_fusion
            .as_ref()
            .map_or(0, GpuDfly2MtpFusionWeights::gpu_bytes)
            + self
                .layers
                .iter()
                .map(GpuDsparkLayerWeights::gpu_bytes)
                .sum::<u64>()
            + ((self.final_norm.len() + self.ones_hc_dim.len()) * size_of::<u16>()) as u64
            + self
                .hidden_correction
                .as_ref()
                .map_or(0, GpuDfly2HiddenCorrectionWeights::gpu_bytes)
            + self.rope.lock().expect("dfly2 rope lock").gpu_bytes();
        let kv_stage: u64 = self
            .target_kv_bufs
            .iter()
            .map(|b| (b.len() * size_of::<u16>()) as u64)
            .sum();
        let scratch_u16 = ((self.draft_hidden_gpu.len()
            + self.eh_cat_gpu.len()
            + self.eh_fused_gpu.len()
            + self.h_gpu.len()
            + self.h_alt_gpu.len()
            + self.h_normed_gpu.len()
            + self.collapsed_gpu.len()
            + self.mixes_bf16_gpu.len()
            + self.norm_tmp_gpu.len()
            + self.x_in_gpu.len()
            + self.sub_out_gpu.len()
            + self.qr_raw_gpu.len()
            + self.qr_gpu.len()
            + self.q_gpu.len()
            + self.draft_kv_raw_gpu.len()
            + self.draft_latents_gpu.len()
            + self.attn_o_gpu.len()
            + self.wo_proj_gpu.len()
            + self.wo_g_in_gpu.len()
            + self.wo_g_out_gpu.len()
            + self.router_logits_bf16.len()
            + self.expert_hidden_gpu.len()
            + self.sh_gate_gpu.len()
            + self.sh_up_gpu.len()
            + self.sh_act_gpu.len()
            + self.sh_out_gpu.len()
            + self.hidden_final_gpu.len()
            + self.hc_prev_embed_gpu.len()
            + self.hc_inputs_gpu.len()
            + self.hc_gate_gpu.len()
            + self.hc_up_gpu.len()
            + self.hc_act_gpu.len()
            + self.hc_delta_gpu.len()
            + self.h_corr_gpu.len()
            + self.ac_qr_raw_gpu.len()
            + self.ac_qr_gpu.len()
            + self.ac_q_gpu.len()
            + self.ac_bk_raw_gpu.len()
            + self.ac_block_keys_gpu.len()
            + self.ac_read_gpu.len()
            + self.ac_gate_lin_gpu.len()
            + self.ac_wo_proj_gpu.len()
            + self.ac_out_gpu.len()
            + self.slot_logits_bf16_gpu.len())
            * size_of::<u16>()) as u64;
        let scratch_u32 = ((self.tok_ids_gpu.len()
            + self.pos_ids_gpu.len()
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
            + self.slot_logits_f32_gpu.len()
            + self.draft_toks_gpu.len())
            * size_of::<u32>()) as u64;
        weights + kv_stage + scratch_u16 + scratch_u32 + self.csr.gpu_bytes()
    }

    /// Runs one full DFly-2 draft round 100% on GPU, reading `target_state`'s already-resident
    /// `window_kv_gpu`, `compress_kv_gpu`, `dfly2_last_topk_idxs_gpu`, and `last_final_norm_gpu`
    /// directly on GPU (**0 bytes** target KV download to host!).
    ///
    /// When `temperature <= 0.0` (greedy), runs `laminar_argmax_f32` per slot directly on GPU
    /// with ZERO host sync between slots and downloads ONLY `(block_size - 1) * 4` bytes!
    #[expect(
        clippy::too_many_lines,
        reason = "100% GPU-resident DFly-2 forward: GPU target KV gather -> mtp_fusion -> draft layers -> final_norm -> hidden_correction + gated attentive_correction -> GPU argmax"
    )]
    pub fn draft_block_gpu(
        &mut self,
        engine: &Dsv41CudaEngine,
        target_state: &Dsv41CudaState,
        anchor_tok: u32,
        anchor_pos: usize,
        temperature: f32,
        rng: &mut u64,
    ) -> Result<Dfly2DraftOutput> {
        let cfg = &self.config;
        let t_cfg = engine.config();
        let stream = &self.stream;
        let kernels = &self.kernels;
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let qr_dim = cfg.q_lora_rank;
        let rope_dim = cfg.qk_rope_head_dim;
        let hc = cfg.hc_mult;
        let bsz = cfg.block_size;
        let n_draft = bsz - 1;
        let inter = cfg.moe_intermediate_size;
        let vocab = cfg.vocab_size;
        let scale = 1.0 / (hd as f32).sqrt();

        let embed = engine
            .embed
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Dsv41CudaDfly2 requires embed"))?;
        let head_gpu = engine
            .head
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Dsv41CudaDfly2 requires GPU head"))?;

        ensure!(
            cfg.target_kv_layers.len() == self.layers.len()
                && cfg.target_index_layers.len() == self.layers.len(),
            "DFly-2 target_kv_layers / target_index_layers len mismatch"
        );

        self.rope
            .lock()
            .expect("dfly2 rope lock")
            .ensure_len(stream, anchor_pos + bsz + 2)?;
        let (cos_ptr, sin_ptr) = {
            let guard = self.rope.lock().expect("dfly2 rope lock");
            (
                guard.cos.device_ptr(stream).0,
                guard.sin.device_ptr(stream).0,
            )
        };

        // 0. Gather each target layer's `[ordered_win_kv, selected_compress_kv]` 100% on GPU
        //    (supporting both BF16 and packed NVFP4 target `compress_kv` with 0 host syncs!).
        //    Stores `(win_len, n_comp_slots, comp_len, topk_i32_ptr)` per draft layer.
        let mut target_kv_meta: Vec<(usize, usize, usize, u64)> =
            Vec::with_capacity(self.layers.len());
        for (l_idx, (&kv_layer, &idx_layer)) in cfg
            .target_kv_layers
            .iter()
            .zip(&cfg.target_index_layers)
            .enumerate()
        {
            ensure!(
                kv_layer >= target_state.stage_start && kv_layer < target_state.stage_end,
                "DFly-2 target_kv_layer {kv_layer} outside stage [{}..{})",
                target_state.stage_start,
                target_state.stage_end
            );
            let local_kv = kv_layer - target_state.stage_start;
            let ls = &target_state.layers[local_kv];
            let win_len = target_state.seq_len.min(ls.window_size);

            let (comp_src_opt, n_comp, comp_len, topk_ptr) = if let Some(kv_src_id) =
                t_cfg.kv_source_for_layer(kv_layer)
                && let Some((idx_buf, n_idx)) =
                    target_state.dfly2_last_topk_idxs_gpu.get(&idx_layer)
                && *n_idx > 0
            {
                let src_local = kv_src_id - target_state.stage_start;
                let src_ls = &target_state.layers[src_local];
                if src_ls.compress_len > 0 {
                    let ptr = idx_buf.device_ptr(stream).0;
                    (Some((src_ls, ptr)), *n_idx, src_ls.compress_len, ptr)
                } else {
                    (None, 0, 0, 0u64)
                }
            } else {
                (None, 0, 0, 0u64)
            };

            let nk = win_len + n_comp;
            let needed_rows = nk + bsz;
            if needed_rows * hd > self.target_kv_bufs[l_idx].len() {
                let next = (needed_rows * hd).next_power_of_two();
                self.target_kv_bufs[l_idx] = stream.alloc_zeros::<u16>(next)?;
            }
            kernels.launch_copy_swa_ring_ordered_bf16(
                stream,
                ls.window_kv_gpu.device_ptr(stream).0,
                self.target_kv_bufs[l_idx].device_ptr(stream).0,
                target_state.seq_len,
                ls.window_size,
                hd,
            )?;
            if let Some((src_ls, idx_ptr)) = comp_src_opt {
                if src_ls.kv_nvfp4 {
                    kernels.launch_gather_dequant_nvfp4_i32_bf16(
                        stream,
                        src_ls.compress_kv_q_gpu.device_ptr(stream).0,
                        src_ls.compress_kv_s_gpu.device_ptr(stream).0,
                        idx_ptr,
                        self.target_kv_bufs[l_idx].device_ptr(stream).0,
                        n_comp,
                        hd,
                        win_len,
                        comp_len,
                    )?;
                } else {
                    kernels.launch_gather_rows_i32_bf16(
                        stream,
                        src_ls.compress_kv_gpu.device_ptr(stream).0,
                        idx_ptr,
                        self.target_kv_bufs[l_idx].device_ptr(stream).0,
                        n_comp,
                        hd,
                        win_len,
                        comp_len,
                    )?;
                }
            }
            target_kv_meta.push((win_len, n_comp, comp_len, topk_ptr));
        }

        // 1. Embed `[anchor_tok, mask, mask, ...]` -> `draft_hidden` (`[bsz, d]`).
        let mut tok_ids_h = vec![cfg.mask_token_id; bsz];
        tok_ids_h[0] = anchor_tok;
        embed.gather_expand_to_gpu(
            kernels,
            stream,
            &tok_ids_h,
            &mut self.tok_ids_gpu,
            None,
            &mut self.draft_hidden_gpu,
            1,
            d,
        )?;

        // 2. Apply MTPFusion using `target_state.last_final_norm_gpu` (100% GPU!).
        if let Some(ref mf) = self.mtp_fusion {
            let eh_cat_ptr = self.eh_cat_gpu.device_ptr(stream).0;
            kernels.launch_rmsnorm(
                stream,
                self.draft_hidden_gpu.device_ptr(stream).0,
                mf.enorm.device_ptr(stream).0,
                eh_cat_ptr,
                cfg.rms_norm_eps,
                d,
                1,
            )?;
            kernels.launch_rmsnorm(
                stream,
                target_state.last_final_norm_gpu.device_ptr(stream).0,
                mf.hnorm.device_ptr(stream).0,
                eh_cat_ptr + (d * size_of::<u16>()) as u64,
                cfg.rms_norm_eps,
                d,
                1,
            )?;
            kernels.launch_linear(
                stream,
                &mf.eh_proj,
                eh_cat_ptr,
                self.eh_fused_gpu.device_ptr(stream).0,
                1,
            )?;
            let mg_ptr = mf
                .mask_gate
                .as_ref()
                .map_or(0u64, |mg| mg.device_ptr(stream).0);
            kernels.launch_dfly2_mtp_fusion(
                stream,
                self.draft_hidden_gpu.device_ptr(stream).0,
                self.eh_fused_gpu.device_ptr(stream).0,
                mf.gate.device_ptr(stream).0,
                mg_ptr,
                bsz,
                d,
                mf.mode,
            )?;
        }

        // 3. Expand `draft_hidden` -> `h` (`[bsz, hc, d]`), copy `draft_hidden` -> `collapsed`.
        kernels.launch_expand_hc_bf16(
            stream,
            self.draft_hidden_gpu.device_ptr(stream).0,
            self.h_gpu.device_ptr(stream).0,
            bsz,
            hc,
            d,
        )?;
        stream.memcpy_dtod(
            &self.draft_hidden_gpu.slice(0..bsz * d),
            &mut self.collapsed_gpu.slice_mut(0..bsz * d),
        )?;

        let pos_ids_h: Vec<u32> = (0..bsz).map(|s| (anchor_pos + s) as u32).collect();
        stream.memcpy_htod(&pos_ids_h, &mut self.pos_ids_gpu.slice_mut(0..bsz))?;

        // 4. Draft transformer stack (`mHC + DSV41DraftAttention + MoE`) 100% on GPU.
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let (win_len, n_comp, comp_len, topk_ptr) = target_kv_meta[l_idx];
            let nk = win_len + n_comp;
            let total_kv = nk + bsz;

            kernels.run_hc_mixes_gpu(
                stream,
                &self.ones_hc_dim,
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
            kernels.launch_rmsnorm(
                stream,
                self.collapsed_gpu.device_ptr(stream).0,
                layer.attn_norm.device_ptr(stream).0,
                self.x_in_gpu.device_ptr(stream).0,
                cfg.rms_norm_eps,
                d,
                bsz,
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
                self.pos_ids_gpu.device_ptr(stream).0,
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
                self.draft_latents_gpu.device_ptr(stream).0,
                cfg.rms_norm_eps,
                hd,
                bsz,
            )?;
            kernels.launch_rope_partial(
                stream,
                self.draft_latents_gpu.device_ptr(stream).0,
                cos_ptr,
                sin_ptr,
                self.pos_ids_gpu.device_ptr(stream).0,
                bsz,
                1,
                hd,
                rope_dim,
                false,
            )?;

            // Append `draft_latents` right after target KV context in `target_kv_bufs[l_idx]`.
            stream.memcpy_dtod(
                &self.draft_latents_gpu.slice(0..bsz * hd),
                &mut self.target_kv_bufs[l_idx].slice_mut(nk * hd..total_kv * hd),
            )?;
            if bsz * total_kv > self.idxs_gpu.len() {
                let next = (bsz * total_kv).next_power_of_two();
                self.idxs_gpu = stream.alloc_zeros::<i32>(next)?;
            }
            let extra_base_valid = if cfg.causal_block { 1 } else { bsz };
            kernels.launch_build_dfly2_kv_idxs_i32(
                stream,
                topk_ptr,
                self.idxs_gpu.device_ptr(stream).0,
                bsz,
                win_len,
                n_comp,
                comp_len,
                extra_base_valid,
                bsz,
                cfg.causal_block,
            )?;
            kernels.launch_sparse_kv_attn_sink(
                stream,
                self.q_gpu.device_ptr(stream).0,
                self.target_kv_bufs[l_idx].device_ptr(stream).0,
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
                self.pos_ids_gpu.device_ptr(stream).0,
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
            std::mem::swap(&mut self.h_gpu, &mut self.h_alt_gpu);

            // FFN/MoE sub-block.
            kernels.run_hc_mixes_gpu(
                stream,
                &self.ones_hc_dim,
                &self.h_gpu,
                &layer.hc_ffn,
                &self.h_normed_gpu,
                &self.mixes_bf16_gpu,
                &self.mixes_f32_gpu,
                &self.ffn_pre_gpu,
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
                self.h_gpu.device_ptr(stream).0,
                self.attn_pre_gpu.device_ptr(stream).0,
                layer.ffn_norm.device_ptr(stream).0,
                self.norm_tmp_gpu.device_ptr(stream).0,
                self.x_in_gpu.device_ptr(stream).0,
                bsz,
                hc,
                d,
                cfg.rms_norm_eps,
            )?;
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
                cfg.num_experts_per_tok,
                cfg.scoring_func,
                1.0,
                cfg.norm_topk_prob,
                cfg.routed_scaling_factor,
                cfg.swiglu_limit,
            )?;
            kernels.launch_mhc_post(
                stream,
                self.h_gpu.device_ptr(stream).0,
                self.sub_out_gpu.device_ptr(stream).0,
                self.ffn_post_gpu.device_ptr(stream).0,
                self.ffn_comb_gpu.device_ptr(stream).0,
                self.h_alt_gpu.device_ptr(stream).0,
                bsz,
                hc,
                d,
            )?;
            kernels.launch_mhc_pre(
                stream,
                self.h_alt_gpu.device_ptr(stream).0,
                self.ffn_pre_gpu.device_ptr(stream).0,
                self.collapsed_gpu.device_ptr(stream).0,
                bsz,
                hc,
                d,
            )?;
            std::mem::swap(&mut self.h_gpu, &mut self.h_alt_gpu);
        }

        // 5. Final RMSNorm -> `hidden_final_gpu` (`[bsz, d]`).
        kernels.launch_rmsnorm(
            stream,
            self.collapsed_gpu.device_ptr(stream).0,
            self.final_norm.device_ptr(stream).0,
            self.hidden_final_gpu.device_ptr(stream).0,
            cfg.rms_norm_eps,
            d,
            bsz,
        )?;

        // 6. Slot-by-slot `hidden_correction` + gated `attentive_correction` + shared GPU `head`
        //    + `laminar_argmax_f32` (ZERO host sync between slots in greedy mode!).
        stream.memcpy_htod(&[anchor_tok], &mut self.draft_toks_gpu.slice_mut(0..1))?;
        let draft_toks_base = self.draft_toks_gpu.device_ptr(stream).0;
        let pos_ids_base = self.pos_ids_gpu.device_ptr(stream).0;
        let hidden_final_base = self.hidden_final_gpu.device_ptr(stream).0;
        let sampling = SamplingParams {
            temperature,
            ..SamplingParams::default()
        };
        let mut stoch_tokens = Vec::new();
        let mut stoch_logits = Vec::new();
        if temperature > 0.0 {
            stoch_tokens.reserve(n_draft);
            stoch_logits.reserve(n_draft);
        }

        for s in 0..n_draft {
            let slot_pos_ptr = pos_ids_base + ((s + 1) * size_of::<u32>()) as u64;
            let prev_tok_ptr = draft_toks_base + (s * size_of::<u32>()) as u64;
            let next_tok_ptr = draft_toks_base + ((s + 1) * size_of::<u32>()) as u64;
            let base_h_ptr = hidden_final_base + ((s + 1) * d * size_of::<u16>()) as u64;

            stream.memcpy_dtod(
                &self.hidden_final_gpu.slice((s + 1) * d..(s + 2) * d),
                &mut self.h_corr_gpu.slice_mut(0..d),
            )?;

            if let Some(ref hc_mod) = self.hidden_correction {
                let known_prev_tok = if s == 0 {
                    Some(anchor_tok)
                } else if temperature > 0.0 {
                    stoch_tokens.get(s - 1).copied()
                } else {
                    None
                };
                embed.gather_single_row_to_gpu(
                    kernels,
                    stream,
                    known_prev_tok,
                    &self.draft_toks_gpu.slice(s..=s),
                    prev_tok_ptr,
                    &mut self.hc_prev_embed_gpu,
                    d,
                )?;
                let hc_inputs_ptr = self.hc_inputs_gpu.device_ptr(stream).0;
                kernels.launch_rmsnorm(
                    stream,
                    base_h_ptr,
                    hc_mod.hidden_norm.device_ptr(stream).0,
                    hc_inputs_ptr,
                    cfg.rms_norm_eps,
                    d,
                    1,
                )?;
                kernels.launch_rmsnorm(
                    stream,
                    self.hc_prev_embed_gpu.device_ptr(stream).0,
                    hc_mod.embed_norm.device_ptr(stream).0,
                    hc_inputs_ptr + (d * size_of::<u16>()) as u64,
                    cfg.rms_norm_eps,
                    d,
                    1,
                )?;
                let hc_inter = hc_mod.gate_proj.out_dim();
                kernels.launch_linear(
                    stream,
                    &hc_mod.gate_proj,
                    hc_inputs_ptr,
                    self.hc_gate_gpu.device_ptr(stream).0,
                    1,
                )?;
                kernels.launch_linear(
                    stream,
                    &hc_mod.up_proj,
                    hc_inputs_ptr,
                    self.hc_up_gpu.device_ptr(stream).0,
                    1,
                )?;
                kernels.launch_swiglu(
                    stream,
                    self.hc_gate_gpu.device_ptr(stream).0,
                    self.hc_up_gpu.device_ptr(stream).0,
                    self.hc_act_gpu.device_ptr(stream).0,
                    hc_inter,
                )?;
                kernels.launch_linear(
                    stream,
                    &hc_mod.down_proj,
                    self.hc_act_gpu.device_ptr(stream).0,
                    self.hc_delta_gpu.device_ptr(stream).0,
                    1,
                )?;

                if let Some(ref ac) = hc_mod.attention {
                    let src_idx = if ac.cfg.source_layer < 0 {
                        (self.layers.len().cast_signed() + ac.cfg.source_layer).cast_unsigned()
                    } else {
                        ac.cfg.source_layer.cast_unsigned()
                    };
                    let (src_win, src_n_comp, src_comp_len, src_topk_ptr) = target_kv_meta[src_idx];
                    let src_nk = src_win + src_n_comp;

                    kernels.launch_linear(
                        stream,
                        &ac.q_in,
                        hc_inputs_ptr,
                        self.ac_qr_raw_gpu.device_ptr(stream).0,
                        1,
                    )?;
                    kernels.launch_rmsnorm(
                        stream,
                        self.ac_qr_raw_gpu.device_ptr(stream).0,
                        ac.q_norm.device_ptr(stream).0,
                        self.ac_qr_gpu.device_ptr(stream).0,
                        cfg.rms_norm_eps,
                        qr_dim,
                        1,
                    )?;
                    kernels.launch_linear(
                        stream,
                        &ac.wq_b,
                        self.ac_qr_gpu.device_ptr(stream).0,
                        self.ac_q_gpu.device_ptr(stream).0,
                        1,
                    )?;
                    kernels.launch_rope_partial(
                        stream,
                        self.ac_q_gpu.device_ptr(stream).0,
                        cos_ptr,
                        sin_ptr,
                        slot_pos_ptr,
                        1,
                        nh,
                        hd,
                        rope_dim,
                        false,
                    )?;

                    let gated = ac.cfg.block_keys && ac.cfg.block_mode == "gated";
                    if ac.cfg.block_keys {
                        let kv_in = ac.kv_in.as_ref().expect("kv_in");
                        let kv_norm = ac.kv_norm.as_ref().expect("kv_norm");
                        let bk_dst_ptr = self.ac_block_keys_gpu.device_ptr(stream).0
                            + (s * hd * size_of::<u16>()) as u64;
                        // Both `"hidden_embed"` (`2*d`) and `"hidden"` (`d`) start at `hc_inputs_ptr`!
                        kernels.launch_linear(
                            stream,
                            kv_in,
                            hc_inputs_ptr,
                            self.ac_bk_raw_gpu.device_ptr(stream).0,
                            1,
                        )?;
                        kernels.launch_rmsnorm(
                            stream,
                            self.ac_bk_raw_gpu.device_ptr(stream).0,
                            kv_norm.device_ptr(stream).0,
                            bk_dst_ptr,
                            cfg.rms_norm_eps,
                            hd,
                            1,
                        )?;
                        kernels.launch_rope_partial(
                            stream,
                            bk_dst_ptr,
                            cos_ptr,
                            sin_ptr,
                            slot_pos_ptr,
                            1,
                            1,
                            hd,
                            rope_dim,
                            false,
                        )?;
                    }

                    // Attend over target KV context (and shared block keys if `!gated`).
                    let ac_extra = if ac.cfg.block_keys && !gated {
                        // Reuse slots `src_nk + s` after draft layers finished (zero extra alloc!).
                        stream.memcpy_dtod(
                            &self.ac_block_keys_gpu.slice(s * hd..(s + 1) * hd),
                            &mut self.target_kv_bufs[src_idx]
                                .slice_mut((src_nk + s) * hd..(src_nk + s + 1) * hd),
                        )?;
                        s + 1
                    } else {
                        0
                    };
                    let ac_kv_len = src_nk + ac_extra;
                    if ac_kv_len > self.idxs_gpu.len() {
                        self.idxs_gpu = stream.alloc_zeros::<i32>(ac_kv_len.next_power_of_two())?;
                    }
                    kernels.launch_build_dfly2_kv_idxs_i32(
                        stream,
                        src_topk_ptr,
                        self.idxs_gpu.device_ptr(stream).0,
                        1,
                        src_win,
                        src_n_comp,
                        src_comp_len,
                        ac_extra,
                        ac_extra,
                        false,
                    )?;
                    kernels.launch_sparse_kv_attn_sink(
                        stream,
                        self.ac_q_gpu.device_ptr(stream).0,
                        self.target_kv_bufs[src_idx].device_ptr(stream).0,
                        self.idxs_gpu.device_ptr(stream).0,
                        ac.attn_sink.device_ptr(stream).0,
                        self.ac_read_gpu.device_ptr(stream).0,
                        1,
                        nh,
                        hd,
                        ac_kv_len,
                        ac_kv_len.max(1),
                        scale,
                    )?;

                    if gated {
                        let block_sink = ac.block_sink.as_ref().expect("block_sink");
                        let rel_bias = ac.block_rel_bias.as_ref().expect("block_rel_bias");
                        let block_gate = ac.block_gate.as_ref().expect("block_gate");
                        let gate_bias = ac.block_gate_bias.as_ref().expect("block_gate_bias");
                        kernels.launch_linear(
                            stream,
                            block_gate,
                            hc_inputs_ptr,
                            self.ac_gate_lin_gpu.device_ptr(stream).0,
                            1,
                        )?;
                        kernels.launch_dfly2_gated_block_attn(
                            stream,
                            self.ac_q_gpu.device_ptr(stream).0,
                            self.ac_block_keys_gpu.device_ptr(stream).0,
                            block_sink.device_ptr(stream).0,
                            rel_bias.device_ptr(stream).0,
                            self.ac_gate_lin_gpu.device_ptr(stream).0,
                            gate_bias.device_ptr(stream).0,
                            self.ac_read_gpu.device_ptr(stream).0,
                            nh,
                            hd,
                            s + 1,
                            s,
                            ac.cfg.max_block_slots,
                            scale,
                        )?;
                    }

                    kernels.launch_rope_partial(
                        stream,
                        self.ac_read_gpu.device_ptr(stream).0,
                        cos_ptr,
                        sin_ptr,
                        slot_pos_ptr,
                        1,
                        nh,
                        hd,
                        rope_dim,
                        true,
                    )?;
                    kernels.run_grouped_wo_gpu(
                        stream,
                        &ac.wo_a_groups,
                        &ac.wo_b,
                        &self.ac_read_gpu,
                        &self.ac_wo_proj_gpu,
                        &self.wo_g_in_gpu,
                        &self.wo_g_out_gpu,
                        &self.ac_out_gpu,
                        1,
                        nh,
                        hd,
                        cfg.o_groups,
                        cfg.o_lora_rank,
                    )?;
                    kernels.launch_add_inplace(
                        stream,
                        self.hc_delta_gpu.device_ptr(stream).0,
                        self.ac_out_gpu.device_ptr(stream).0,
                        d,
                    )?;
                }

                kernels.launch_add_inplace(
                    stream,
                    self.h_corr_gpu.device_ptr(stream).0,
                    self.hc_delta_gpu.device_ptr(stream).0,
                    d,
                )?;
            }

            // Shared target LM head on GPU (supports both BF16/FP8 and fast row-wise INT8).
            kernels.launch_head_to_f32(
                stream,
                head_gpu,
                self.h_corr_gpu.device_ptr(stream).0,
                self.slot_logits_bf16_gpu.device_ptr(stream).0,
                self.slot_logits_f32_gpu.device_ptr(stream).0,
                1,
            )?;
            if temperature <= 0.0 {
                kernels.launch_argmax_f32(
                    stream,
                    self.slot_logits_f32_gpu.device_ptr(stream).0,
                    next_tok_ptr,
                    1,
                    vocab,
                )?;
            } else {
                let slot_logits = stream.clone_dtoh(&self.slot_logits_f32_gpu.slice(0..vocab))?;
                let tok = sample_logits_host(&slot_logits, &sampling, rng);
                stream.memcpy_htod(&[tok], &mut self.draft_toks_gpu.slice_mut(s + 1..s + 2))?;
                stoch_tokens.push(tok);
                stoch_logits.push(slot_logits);
            }
        }

        if temperature <= 0.0 {
            // Download ONLY `n_draft * 4` bytes (`20 B` for `block_size = 6`)!
            let tokens = stream.clone_dtoh(&self.draft_toks_gpu.slice(1..bsz))?;
            Ok(Dfly2DraftOutput {
                tokens,
                logits: Vec::new(),
            })
        } else {
            Ok(Dfly2DraftOutput {
                tokens: stoch_tokens,
                logits: stoch_logits,
            })
        }
    }
}
