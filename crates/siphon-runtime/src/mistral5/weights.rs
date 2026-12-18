//! Mistral 5 (`NemoChonk`) CUDA weight loading, parallel BF16->OCP MXFP8 dense quantization,
//! and contiguous slab MXFP4 512-expert VRAM upload.

use std::{collections::HashMap, path::Path, sync::Arc, time::Instant};

use anyhow::{Context as _, Result, bail, ensure};
use cudarc::driver::{CudaSlice, CudaStream};
use half::{bf16, f16};
use safetensors::Dtype;
use siphon::{
    Checkpoint, Mistral5Config, Mistral5DsaConfig, Mistral5FfnType, Mistral5MixerType,
    Mistral5MoeConfig, Mistral5MtpConfig, TensorEntry, mistral5::canonicalize_weight_name,
};

use crate::absvq::{
    ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_256_CB, ABSVQ_4096_CB, BlockMoeQuantSpec,
    Mistral5MoePrecision, MoeMatrixFormat, SiphonQuantManifest, quantize_bf16_slices_to_int8_host,
    quantize_mxfp4_slab,
};

/// Dense linear projection storage precision for Mistral 5 CUDA execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mistral5DensePrecision {
    /// Native checkpoint BF16 dense projections and `lm_head`.
    Bf16,
    /// OCP MXFP8 (`e4m3fn` + block-32 `ue8m0` scales) for large dense projections & `lm_head`,
    /// halving dense decode memory traffic (~5.43 GB/tok active vs 9.51 GB/tok in BF16).
    #[default]
    Mxfp8,
    /// Per-row symmetric INT8 (`i8` + `f32` row scale, `8.0 bpw`, `KL ~ 0.0034` — 2.8x lower KL
    /// than MXFP8 with zero per-block scale decode overhead).
    Int8,
}

pub(crate) enum WeightMatrix {
    Bf16(CudaSlice<u8>),
    Mxfp8 { q: CudaSlice<u8>, s: CudaSlice<u8> },
    Int8 { q: CudaSlice<u8>, s: CudaSlice<u8> },
}

impl WeightMatrix {
    pub(crate) fn byte_len(&self) -> usize {
        match self {
            Self::Bf16(b) => b.len(),
            Self::Mxfp8 { q, s } | Self::Int8 { q, s } => q.len() + s.len(),
        }
    }
}

pub(crate) struct WideConnLogits {
    pub read: [f32; 4],
    pub write: [f32; 4],
    pub retention: [f32; 4],
}

pub(crate) struct GdpWeights {
    /// `[q_dim + k_dim + v_dim + out_dim, dim]` (`[18432, 3072]`).
    pub wqkv_gate: WeightMatrix,
    /// `[n_heads * (1 + num_householder), dim]` (`[96, 3072]`) BF16.
    pub w_decay_beta: CudaSlice<u8>,
    /// `[conv_dim, 4]` (`[16896, 4]`) BF16.
    pub conv_w: CudaSlice<u8>,
    /// `[n_heads]` F32.
    pub a_log: CudaSlice<u8>,
    /// `[n_heads]` F32.
    pub dt_bias: CudaSlice<u8>,
    /// `[v_head_dim]` BF16.
    pub o_norm_w: CudaSlice<u8>,
    /// `[dim, out_dim]` (`[3072, 1536]`).
    pub o_proj: WeightMatrix,
}

pub(crate) struct DsaIndexerWeights {
    pub q_input_norm_w: CudaSlice<u8>,
    pub q_input_norm_b: CudaSlice<u8>,
    pub wq_b: WeightMatrix,
    pub wk_weights_proj: CudaSlice<u8>,
    pub k_norm_w: CudaSlice<u8>,
    pub k_norm_b: CudaSlice<u8>,
}

pub(crate) struct DsaWeights {
    pub wqkv: WeightMatrix,
    pub o_proj: WeightMatrix,
    pub indexer: Option<DsaIndexerWeights>,
}

pub(crate) enum MixerWeights {
    Gdp(GdpWeights),
    Dsa(DsaWeights),
}

pub(crate) struct DenseFfnWeights {
    pub w1: WeightMatrix,
    pub w2: WeightMatrix,
}

pub(crate) enum EmbedStorage {
    Gpu(CudaSlice<u8>),
    Host(Vec<u8>),
}

pub(crate) struct AbsVqCodebooks {
    pub k4d_256: CudaSlice<u8>,
    pub k8d_256: CudaSlice<u8>,
    pub k8d_16: CudaSlice<u8>,
    pub k8d_4096: CudaSlice<u8>,
}

impl AbsVqCodebooks {
    pub(crate) fn upload(stream: &Arc<CudaStream>) -> Result<Self> {
        Ok(Self {
            k4d_256: upload_bytes(stream, ABSVQ_4D256_CB)?,
            k8d_256: upload_bytes(stream, ABSVQ_256_CB)?,
            k8d_16: upload_bytes(stream, ABSVQ_8D16_CB)?,
            k8d_4096: upload_bytes(stream, ABSVQ_4096_CB)?,
        })
    }

    pub(crate) fn byte_len(&self) -> usize {
        self.k4d_256.len() + self.k8d_256.len() + self.k8d_16.len() + self.k8d_4096.len()
    }
}

pub(crate) struct MoeFfnWeights {
    pub shortcut_read: [f32; 4],
    pub shortcut_norm_w: CudaSlice<u8>,
    pub gate: CudaSlice<u8>,
    pub router_biases: CudaSlice<u8>,
    pub down_proj: WeightMatrix,
    pub latent_norm_w: CudaSlice<u8>,
    pub up_proj: WeightMatrix,
    pub shared_w1: WeightMatrix,
    pub shared_w2: WeightMatrix,
    pub w1_fmt: MoeMatrixFormat,
    pub w2_fmt: MoeMatrixFormat,
    pub group_shift: u32,
    pub w1_global_scale: f32,
    pub w2_global_scale: f32,
    pub w1_q: CudaSlice<u8>,
    pub w1_s: CudaSlice<u8>,
    pub w2_q: CudaSlice<u8>,
    pub w2_s: CudaSlice<u8>,
}

pub(crate) enum FfnWeights {
    None,
    Dense {
        conn: WideConnLogits,
        norm_w: CudaSlice<u8>,
        dense: Box<DenseFfnWeights>,
    },
    Moe {
        conn: WideConnLogits,
        norm_w: CudaSlice<u8>,
        moe: Box<MoeFfnWeights>,
    },
}

pub(crate) struct BlockWeights {
    pub attn_conn: WideConnLogits,
    pub attn_norm_w: CudaSlice<u8>,
    pub mixer: MixerWeights,
    pub ffn: FfnWeights,
}

pub(crate) struct Mistral5MtpWeights {
    pub depth: usize,
    pub apply_norms: bool,
    pub has_shortcut: bool,
    pub dsa_cfg: Mistral5DsaConfig,
    pub norm_e_w: Option<CudaSlice<u8>>,
    pub norm_h_w: Option<CudaSlice<u8>>,
    pub linear: WeightMatrix,
    pub final_norm_w: CudaSlice<u8>,
    pub attn_norm_w: CudaSlice<u8>,
    pub ffn_norm_w: CudaSlice<u8>,
    pub dsa: DsaWeights,
    pub moe: Option<Box<MoeFfnWeights>>,
    pub dense: Option<DenseFfnWeights>,
}

/// Complete Mistral 5 (`NemoChonk`) weights resident in CUDA VRAM (with optional host-pinned embeddings).
pub struct Mistral5CudaWeights {
    pub(crate) embed_tokens: EmbedStorage,
    pub(crate) final_read_logit: [f32; 4],
    pub(crate) final_norm_w: CudaSlice<u8>,
    pub(crate) lm_head: WeightMatrix,
    pub(crate) blocks: Vec<BlockWeights>,
    pub(crate) mtp: Option<Box<Mistral5MtpWeights>>,
    pub(crate) absvq_cbs: AbsVqCodebooks,
    pub(crate) moe_precision: Mistral5MoePrecision,
    pub(crate) total_bytes: usize,
    pub(crate) precision: Mistral5DensePrecision,
}

impl Mistral5CudaWeights {
    /// Total bytes allocated across all CUDA VRAM weight buffers.
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Active dense linear precision (`Bf16` or `Mxfp8`).
    #[must_use]
    pub const fn precision(&self) -> Mistral5DensePrecision {
        self.precision
    }

    /// Loads all text-decoder weights of a Mistral 5 checkpoint directory into CUDA VRAM.
    ///
    /// # Errors
    ///
    /// Returns an error if required checkpoint tensors are missing or CUDA allocation fails.
    pub fn load(
        stream: &Arc<CudaStream>,
        model_dir: impl AsRef<Path>,
        cfg: &Mistral5Config,
        precision: Mistral5DensePrecision,
    ) -> Result<Self> {
        Self::load_with_moe(
            stream,
            model_dir,
            cfg,
            precision,
            Mistral5MoePrecision::Mxfp4,
        )
    }

    /// Loads all text-decoder weights of a Mistral 5 checkpoint directory with explicit dense
    /// and routed MoE precisions.
    ///
    /// # Errors
    ///
    /// Returns an error if required checkpoint tensors are missing or CUDA allocation fails.
    #[expect(
        clippy::too_many_lines,
        reason = "loads all Mistral 5 block weight variants in one sequential pass over the checkpoint"
    )]
    pub fn load_with_moe(
        stream: &Arc<CudaStream>,
        model_dir: impl AsRef<Path>,
        cfg: &Mistral5Config,
        precision: Mistral5DensePrecision,
        moe_precision: Mistral5MoePrecision,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let quant_manifest = SiphonQuantManifest::load_optional(model_dir.as_ref())?;
        let precision = if let Some(m) = quant_manifest.as_ref()
            && m.dense_precision == "int8"
        {
            Mistral5DensePrecision::Int8
        } else {
            precision
        };
        let ckpt = Checkpoint::open(model_dir.as_ref())?;
        let specs = cfg.block_specs()?;
        let sublayer_blocks = cfg.sublayer_blocks()?;

        let mut by_canon: HashMap<String, String> = HashMap::new();
        for (raw_name, _) in ckpt.tensors() {
            if let Some(canon) = canonicalize_weight_name(raw_name, &sublayer_blocks) {
                by_canon.insert(canon, raw_name.to_owned());
            } else if raw_name.starts_with("mtp_") && !raw_name.ends_with(".qscale_weight") {
                by_canon.insert(raw_name.to_owned(), raw_name.to_owned());
            }
        }

        let total_bytes = std::cell::Cell::new(0usize);
        let track = |buf: CudaSlice<u8>| -> CudaSlice<u8> {
            total_bytes.set(total_bytes.get() + buf.len());
            buf
        };
        let track_wm = |wm: WeightMatrix| -> WeightMatrix {
            total_bytes.set(total_bytes.get() + wm.byte_len());
            wm
        };

        let total_vram = stream.context().mem_get_info().map_or(0, |(_, tot)| tot);
        let use_host_embed = match std::env::var("SIPHON_HOST_EMBED").as_deref() {
            Ok("1" | "true" | "yes") => true,
            Ok("0" | "false" | "no") => false,
            _ => total_vram > 0 && total_vram <= 36 * 1024 * 1024 * 1024,
        };
        let embed_tokens = if use_host_embed {
            let entry = lookup_tensor(&ckpt, &by_canon, "embed_tokens.weight")?;
            ensure!(
                entry.dtype == Dtype::BF16,
                "expected BF16 for `embed_tokens.weight`, got {:?}",
                entry.dtype
            );
            EmbedStorage::Host(ckpt.bytes(entry).to_vec())
        } else {
            EmbedStorage::Gpu(track(load_bf16_buf(
                stream,
                &ckpt,
                &by_canon,
                "embed_tokens.weight",
            )?))
        };
        let final_read_logit = load_logit4(&ckpt, &by_canon, "wide_residual_readout.read_logit")?;
        let final_norm_w = track(load_bf16_buf(stream, &ckpt, &by_canon, "norm.weight")?);
        let lm_head = track_wm(load_weight_matrix(
            stream,
            &ckpt,
            &by_canon,
            "lm_head.weight",
            precision,
        )?);

        let moe_cfg = cfg.moe.as_ref();
        let mut blocks = Vec::with_capacity(specs.len());

        for spec in &specs {
            let b = spec.block_idx;
            let attn_conn = WideConnLogits {
                read: load_logit4(
                    &ckpt,
                    &by_canon,
                    &format!("blocks.{b}.attention_wide_residual.read_logit"),
                )?,
                write: load_logit4(
                    &ckpt,
                    &by_canon,
                    &format!("blocks.{b}.attention_wide_residual.write_logit"),
                )?,
                retention: load_logit4(
                    &ckpt,
                    &by_canon,
                    &format!("blocks.{b}.attention_wide_residual.retention_logit"),
                )?,
            };
            let attn_norm_w = track(load_bf16_buf(
                stream,
                &ckpt,
                &by_canon,
                &format!("blocks.{b}.input_layernorm.weight"),
            )?);

            let mixer = match spec.mixer {
                Mistral5MixerType::LinearAttention => {
                    let wqkv_gate = track_wm(load_concat_weight_matrix(
                        stream,
                        &ckpt,
                        &by_canon,
                        &[
                            &format!("blocks.{b}.self_attn.wq.weight"),
                            &format!("blocks.{b}.self_attn.wk.weight"),
                            &format!("blocks.{b}.self_attn.wv.weight"),
                            &format!("blocks.{b}.self_attn.wo_gate.weight"),
                        ],
                        precision,
                    )?);
                    let w_decay_beta = track(load_concat_bf16_buf(
                        stream,
                        &ckpt,
                        &by_canon,
                        &[
                            &format!("blocks.{b}.self_attn.w_decay.weight"),
                            &format!("blocks.{b}.self_attn.w_beta.weight"),
                        ],
                    )?);
                    let conv_w = track(load_concat_bf16_buf(
                        stream,
                        &ckpt,
                        &by_canon,
                        &[
                            &format!("blocks.{b}.self_attn.q_conv1d.weight"),
                            &format!("blocks.{b}.self_attn.k_conv1d.weight"),
                            &format!("blocks.{b}.self_attn.v_conv1d.weight"),
                        ],
                    )?);
                    let a_log = track(load_f32_buf(
                        stream,
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.self_attn.A_log"),
                    )?);
                    let dt_bias = track(load_f32_buf(
                        stream,
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.self_attn.dt_bias"),
                    )?);
                    let o_norm_w = track(load_bf16_buf(
                        stream,
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.self_attn.o_norm.weight"),
                    )?);
                    let o_proj = track_wm(load_weight_matrix(
                        stream,
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.self_attn.o_proj.weight"),
                        precision,
                    )?);
                    MixerWeights::Gdp(GdpWeights {
                        wqkv_gate,
                        w_decay_beta,
                        conv_w,
                        a_log,
                        dt_bias,
                        o_norm_w,
                        o_proj,
                    })
                }
                Mistral5MixerType::FullAttention => {
                    let wqkv = track_wm(load_concat_weight_matrix(
                        stream,
                        &ckpt,
                        &by_canon,
                        &[
                            &format!("blocks.{b}.self_attn.wq.weight"),
                            &format!("blocks.{b}.self_attn.wk.weight"),
                            &format!("blocks.{b}.self_attn.wv.weight"),
                        ],
                        precision,
                    )?);
                    let o_proj = track_wm(load_weight_matrix(
                        stream,
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.self_attn.o_proj.weight"),
                        precision,
                    )?);
                    let indexer = if spec.has_indexer {
                        Some(DsaIndexerWeights {
                            q_input_norm_w: track(load_bf16_buf(
                                stream,
                                &ckpt,
                                &by_canon,
                                &format!("blocks.{b}.self_attn.indexer.q_input_norm.weight"),
                            )?),
                            q_input_norm_b: track(load_bf16_buf(
                                stream,
                                &ckpt,
                                &by_canon,
                                &format!("blocks.{b}.self_attn.indexer.q_input_norm.bias"),
                            )?),
                            wq_b: track_wm(load_weight_matrix(
                                stream,
                                &ckpt,
                                &by_canon,
                                &format!("blocks.{b}.self_attn.indexer.wq_b.weight"),
                                precision,
                            )?),
                            wk_weights_proj: track(load_concat_bf16_buf(
                                stream,
                                &ckpt,
                                &by_canon,
                                &[
                                    &format!("blocks.{b}.self_attn.indexer.wk.weight"),
                                    &format!("blocks.{b}.self_attn.indexer.weights_proj.weight"),
                                ],
                            )?),
                            k_norm_w: track(load_bf16_buf(
                                stream,
                                &ckpt,
                                &by_canon,
                                &format!("blocks.{b}.self_attn.indexer.k_norm.weight"),
                            )?),
                            k_norm_b: track(load_bf16_buf(
                                stream,
                                &ckpt,
                                &by_canon,
                                &format!("blocks.{b}.self_attn.indexer.k_norm.bias"),
                            )?),
                        })
                    } else {
                        None
                    };
                    MixerWeights::Dsa(DsaWeights {
                        wqkv,
                        o_proj,
                        indexer,
                    })
                }
            };

            let ffn = match spec.ffn {
                Mistral5FfnType::None => FfnWeights::None,
                Mistral5FfnType::Dense => {
                    let conn = WideConnLogits {
                        read: load_logit4(
                            &ckpt,
                            &by_canon,
                            &format!("blocks.{b}.ffn_wide_residual.read_logit"),
                        )?,
                        write: load_logit4(
                            &ckpt,
                            &by_canon,
                            &format!("blocks.{b}.ffn_wide_residual.write_logit"),
                        )?,
                        retention: load_logit4(
                            &ckpt,
                            &by_canon,
                            &format!("blocks.{b}.ffn_wide_residual.retention_logit"),
                        )?,
                    };
                    let norm_w = track(load_bf16_buf(
                        stream,
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.post_attention_layernorm.weight"),
                    )?);
                    let w1 = track_wm(load_weight_matrix(
                        stream,
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.mlp.w1.weight"),
                        precision,
                    )?);
                    let w2 = track_wm(load_weight_matrix(
                        stream,
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.mlp.w2.weight"),
                        precision,
                    )?);
                    FfnWeights::Dense {
                        conn,
                        norm_w,
                        dense: Box::new(DenseFfnWeights { w1, w2 }),
                    }
                }
                Mistral5FfnType::Moe => {
                    let mc = moe_cfg.context("MoE block requires `moe` config in params.json")?;
                    let conn = WideConnLogits {
                        read: load_logit4(
                            &ckpt,
                            &by_canon,
                            &format!("blocks.{b}.ffn_wide_residual.read_logit"),
                        )?,
                        write: load_logit4(
                            &ckpt,
                            &by_canon,
                            &format!("blocks.{b}.ffn_wide_residual.write_logit"),
                        )?,
                        retention: load_logit4(
                            &ckpt,
                            &by_canon,
                            &format!("blocks.{b}.ffn_wide_residual.retention_logit"),
                        )?,
                    };
                    let norm_w = track(load_bf16_buf(
                        stream,
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.post_attention_layernorm.weight"),
                    )?);
                    let shortcut_read = load_logit4(
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.mlp.shortcut_wide_residual.read_logit"),
                    )?;
                    let shortcut_norm_w = track(load_bf16_buf(
                        stream,
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.mlp.shortcut_norm.weight"),
                    )?);
                    let gate = track(load_bf16_buf(
                        stream,
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.mlp.gate.weight"),
                    )?);
                    let router_biases = track(load_f32_buf(
                        stream,
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.mlp.router_biases"),
                    )?);
                    let down_proj = track_wm(load_weight_matrix(
                        stream,
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.mlp.routed_expert_down_proj.weight"),
                        precision,
                    )?);
                    let latent_norm_w = track(load_bf16_buf(
                        stream,
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.mlp.routed_expert_norm.weight"),
                    )?);
                    let up_proj = track_wm(load_weight_matrix(
                        stream,
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.mlp.routed_expert_up_proj.weight"),
                        precision,
                    )?);
                    let shared_w1 = track_wm(load_weight_matrix(
                        stream,
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.mlp.shared_experts.w1.weight"),
                        precision,
                    )?);
                    let shared_w2 = track_wm(load_weight_matrix(
                        stream,
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.mlp.shared_experts.w2.weight"),
                        precision,
                    )?);
                    let loaded = load_stacked_experts_prefixed(
                        stream,
                        &ckpt,
                        &by_canon,
                        &format!("blocks.{b}.mlp.experts"),
                        mc,
                        Some(b),
                        moe_precision,
                        quant_manifest.as_ref().and_then(|m| m.block_spec(Some(b))),
                        quant_manifest.as_ref().map(|m| m.moe_group_shift),
                    )?;
                    FfnWeights::Moe {
                        conn,
                        norm_w,
                        moe: Box::new(MoeFfnWeights {
                            shortcut_read,
                            shortcut_norm_w,
                            gate,
                            router_biases,
                            down_proj,
                            latent_norm_w,
                            up_proj,
                            shared_w1,
                            shared_w2,
                            w1_fmt: loaded.w1_fmt,
                            w2_fmt: loaded.w2_fmt,
                            group_shift: loaded.group_shift,
                            w1_global_scale: loaded.w1_global_scale,
                            w2_global_scale: loaded.w2_global_scale,
                            w1_q: track(loaded.w1_q),
                            w1_s: track(loaded.w1_s),
                            w2_q: track(loaded.w2_q),
                            w2_s: track(loaded.w2_s),
                        }),
                    }
                }
            };

            blocks.push(BlockWeights {
                attn_conn,
                attn_norm_w,
                mixer,
                ffn,
            });
        }

        let mtp = if let Some(mtp_cfg) = cfg.mtp.as_ref()
            && mtp_cfg.n_layers >= 1
            && mtp_cfg.depth >= 1
            && by_canon.contains_key("mtp_linear.weight")
        {
            let (mtp_w, mtp_bytes) = load_mtp_weights(
                stream,
                &ckpt,
                &by_canon,
                cfg,
                mtp_cfg,
                precision,
                moe_precision,
                quant_manifest.as_ref().and_then(|m| m.block_spec(None)),
                quant_manifest.as_ref().map(|m| m.moe_group_shift),
            )?;
            total_bytes.set(total_bytes.get() + mtp_bytes);
            Some(Box::new(mtp_w))
        } else {
            None
        };

        let absvq_cbs = AbsVqCodebooks::upload(stream)?;
        total_bytes.set(total_bytes.get() + absvq_cbs.byte_len());

        stream.synchronize()?;
        drop(ckpt);

        let total_bytes = total_bytes.get();
        #[expect(clippy::cast_precision_loss, reason = "display GiB")]
        let gib = total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let mtp_tag = mtp
            .as_ref()
            .map_or_else(|| "off".to_owned(), |m| format!("depth={}", m.depth));
        let recipe_tag = quant_manifest
            .as_ref()
            .map_or_else(|| format!("{moe_precision:?}"), |m| m.recipe.clone());
        let embed_tag = match &embed_tokens {
            EmbedStorage::Gpu(_) => "vram",
            EmbedStorage::Host(_) => "host",
        };
        eprintln!(
            "[mistral5-cuda] loaded {} blocks ({gib:.2} GiB VRAM, embed={embed_tag}, dense={precision:?}, moe={recipe_tag}, mtp={mtp_tag}) in {:.2}s",
            blocks.len(),
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            embed_tokens,
            final_read_logit,
            final_norm_w,
            lm_head,
            blocks,
            mtp,
            absvq_cbs,
            moe_precision,
            total_bytes,
            precision,
        })
    }
}

#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "loads all MTP layer weights in one sequential pass over the checkpoint"
)]
fn load_mtp_weights(
    stream: &Arc<CudaStream>,
    ckpt: &Checkpoint,
    by_canon: &HashMap<String, String>,
    cfg: &Mistral5Config,
    mtp_cfg: &Mistral5MtpConfig,
    precision: Mistral5DensePrecision,
    moe_precision: Mistral5MoePrecision,
    manifest_spec: Option<&BlockMoeQuantSpec>,
    manifest_group_shift: Option<u32>,
) -> Result<(Mistral5MtpWeights, usize)> {
    let bytes = std::cell::Cell::new(0usize);
    let track = |buf: CudaSlice<u8>| -> CudaSlice<u8> {
        bytes.set(bytes.get() + buf.len());
        buf
    };
    let track_wm = |wm: WeightMatrix| -> WeightMatrix {
        bytes.set(bytes.get() + wm.byte_len());
        wm
    };

    let apply_norms = mtp_cfg.norm_strategy == "megatron";
    let embed_norm_w = if apply_norms {
        Some(track(load_bf16_buf(
            stream,
            ckpt,
            by_canon,
            "mtp_norm_e.weight",
        )?))
    } else {
        None
    };
    let hidden_norm_w = if apply_norms {
        Some(track(load_bf16_buf(
            stream,
            ckpt,
            by_canon,
            "mtp_norm_h.weight",
        )?))
    } else {
        None
    };
    let linear = track_wm(load_weight_matrix(
        stream,
        ckpt,
        by_canon,
        "mtp_linear.weight",
        precision,
    )?);
    let final_norm_w = track(load_bf16_buf(stream, ckpt, by_canon, "mtp_norm.weight")?);
    let attn_norm_w = track(load_bf16_buf(
        stream,
        ckpt,
        by_canon,
        "mtp_layers.0.attention_norm.weight",
    )?);
    let ffn_norm_w = track(load_bf16_buf(
        stream,
        ckpt,
        by_canon,
        "mtp_layers.0.ffn_norm.weight",
    )?);

    let dsa_cfg = mtp_cfg
        .dsa
        .clone()
        .or_else(|| cfg.dsa.clone())
        .context("MTP requires `dsa` configuration")?;
    let wqkv = track_wm(load_concat_weight_matrix(
        stream,
        ckpt,
        by_canon,
        &[
            "mtp_layers.0.attention.wq.weight",
            "mtp_layers.0.attention.wk.weight",
            "mtp_layers.0.attention.wv.weight",
        ],
        precision,
    )?);
    let o_proj = track_wm(load_weight_matrix(
        stream,
        ckpt,
        by_canon,
        "mtp_layers.0.attention.wo.weight",
        precision,
    )?);
    let indexer = Some(DsaIndexerWeights {
        q_input_norm_w: track(load_bf16_buf(
            stream,
            ckpt,
            by_canon,
            "mtp_layers.0.attention.indexer.q_input_norm.weight",
        )?),
        q_input_norm_b: track(load_bf16_buf(
            stream,
            ckpt,
            by_canon,
            "mtp_layers.0.attention.indexer.q_input_norm.bias",
        )?),
        wq_b: track_wm(load_weight_matrix(
            stream,
            ckpt,
            by_canon,
            "mtp_layers.0.attention.indexer.wq_b.weight",
            precision,
        )?),
        wk_weights_proj: track(load_concat_bf16_buf(
            stream,
            ckpt,
            by_canon,
            &[
                "mtp_layers.0.attention.indexer.wk.weight",
                "mtp_layers.0.attention.indexer.weights_proj.weight",
            ],
        )?),
        k_norm_w: track(load_bf16_buf(
            stream,
            ckpt,
            by_canon,
            "mtp_layers.0.attention.indexer.k_norm.weight",
        )?),
        k_norm_b: track(load_bf16_buf(
            stream,
            ckpt,
            by_canon,
            "mtp_layers.0.attention.indexer.k_norm.bias",
        )?),
    });
    let dsa = DsaWeights {
        wqkv,
        o_proj,
        indexer,
    };

    let (moe, dense) = if mtp_cfg.is_moe {
        let mc = cfg
            .moe
            .as_ref()
            .context("MTP MoE requires `moe` config in params.json")?;
        let shortcut_norm_w = if mtp_cfg.shortcut_moe {
            track(load_bf16_buf(
                stream,
                ckpt,
                by_canon,
                "mtp_layers.0.shortcut_moe_pre_norm.weight",
            )?)
        } else {
            track(stream.alloc_zeros::<u8>(cfg.dim * 2)?)
        };
        let gate = track(load_bf16_buf(
            stream,
            ckpt,
            by_canon,
            "mtp_layers.0.gate.weight",
        )?);
        let router_biases = track(load_f32_buf(
            stream,
            ckpt,
            by_canon,
            "mtp_layers.0.router_biases",
        )?);
        let down_proj = track_wm(load_weight_matrix(
            stream,
            ckpt,
            by_canon,
            "mtp_layers.0.routed_expert_down_proj.weight",
            precision,
        )?);
        let latent_norm_w = track(load_bf16_buf(
            stream,
            ckpt,
            by_canon,
            "mtp_layers.0.routed_expert_norm.weight",
        )?);
        let up_proj = track_wm(load_weight_matrix(
            stream,
            ckpt,
            by_canon,
            "mtp_layers.0.routed_expert_up_proj.weight",
            precision,
        )?);
        let shared_w1 = track_wm(load_weight_matrix(
            stream,
            ckpt,
            by_canon,
            "mtp_layers.0.shared_experts.w1.weight",
            precision,
        )?);
        let shared_w2 = track_wm(load_weight_matrix(
            stream,
            ckpt,
            by_canon,
            "mtp_layers.0.shared_experts.w2.weight",
            precision,
        )?);
        let loaded = load_stacked_experts_prefixed(
            stream,
            ckpt,
            by_canon,
            "mtp_layers.0.experts",
            mc,
            None,
            moe_precision,
            manifest_spec,
            manifest_group_shift,
        )?;
        (
            Some(Box::new(MoeFfnWeights {
                shortcut_read: [0.0; 4],
                shortcut_norm_w,
                gate,
                router_biases,
                down_proj,
                latent_norm_w,
                up_proj,
                shared_w1,
                shared_w2,
                w1_fmt: loaded.w1_fmt,
                w2_fmt: loaded.w2_fmt,
                group_shift: loaded.group_shift,
                w1_global_scale: loaded.w1_global_scale,
                w2_global_scale: loaded.w2_global_scale,
                w1_q: track(loaded.w1_q),
                w1_s: track(loaded.w1_s),
                w2_q: track(loaded.w2_q),
                w2_s: track(loaded.w2_s),
            })),
            None,
        )
    } else {
        let w1 = track_wm(load_weight_matrix(
            stream,
            ckpt,
            by_canon,
            "mtp_layers.0.feed_forward.w1.weight",
            precision,
        )?);
        let w2 = track_wm(load_weight_matrix(
            stream,
            ckpt,
            by_canon,
            "mtp_layers.0.feed_forward.w2.weight",
            precision,
        )?);
        (None, Some(DenseFfnWeights { w1, w2 }))
    };

    Ok((
        Mistral5MtpWeights {
            depth: mtp_cfg.depth.min(7),
            apply_norms,
            has_shortcut: mtp_cfg.shortcut_moe,
            dsa_cfg,
            norm_e_w: embed_norm_w,
            norm_h_w: hidden_norm_w,
            linear,
            final_norm_w,
            attn_norm_w,
            ffn_norm_w,
            dsa,
            moe,
            dense,
        },
        bytes.get(),
    ))
}

pub(crate) fn upload_bytes(stream: &Arc<CudaStream>, bytes: &[u8]) -> Result<CudaSlice<u8>> {
    // SAFETY: immediately overwritten by `memcpy_htod` over the full length.
    let mut dst = unsafe { stream.alloc::<u8>(bytes.len())? };
    stream.memcpy_htod(bytes, &mut dst)?;
    Ok(dst)
}

fn lookup_tensor<'a>(
    ckpt: &'a Checkpoint,
    by_canon: &HashMap<String, String>,
    canon: &str,
) -> Result<&'a TensorEntry> {
    let raw = by_canon
        .get(canon)
        .with_context(|| format!("missing Mistral 5 tensor `{canon}`"))?;
    ckpt.get(raw)
        .with_context(|| format!("checkpoint missing raw tensor `{raw}` (for `{canon}`)"))
}

fn load_bf16_buf(
    stream: &Arc<CudaStream>,
    ckpt: &Checkpoint,
    by_canon: &HashMap<String, String>,
    canon: &str,
) -> Result<CudaSlice<u8>> {
    let entry = lookup_tensor(ckpt, by_canon, canon)?;
    ensure!(
        entry.dtype == Dtype::BF16,
        "expected BF16 for `{canon}`, got {:?}",
        entry.dtype
    );
    upload_bytes(stream, ckpt.bytes(entry))
}

fn load_concat_bf16_buf(
    stream: &Arc<CudaStream>,
    ckpt: &Checkpoint,
    by_canon: &HashMap<String, String>,
    canons: &[&str],
) -> Result<CudaSlice<u8>> {
    let mut total = 0usize;
    let mut slices = Vec::with_capacity(canons.len());
    for &c in canons {
        let entry = lookup_tensor(ckpt, by_canon, c)?;
        ensure!(
            entry.dtype == Dtype::BF16,
            "expected BF16 for `{c}`, got {:?}",
            entry.dtype
        );
        let bytes = ckpt.bytes(entry);
        total += bytes.len();
        slices.push(bytes);
    }
    let mut host = Vec::with_capacity(total);
    for s in slices {
        host.extend_from_slice(s);
    }
    upload_bytes(stream, &host)
}

#[inline]
fn f32_to_fp8_e4m3fn(val: f32) -> u8 {
    let clamped = val.clamp(-448.0, 448.0);
    let bits = clamped.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_f = clamped.abs();
    if abs_f == 0.0 {
        return sign;
    }
    let exp_f = ((bits >> 23) & 0xFF).cast_signed() - 127;
    if exp_f < -6 {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped to 0..=8"
        )]
        let m = (abs_f * 512.0).round() as u32;
        if m == 0 {
            return sign;
        }
        if m >= 8 {
            return sign | (1u8 << 3);
        }
        return sign | (m as u8);
    }
    let exp4 = exp_f + 7;
    let frac = bits & 0x7F_FFFF;
    let shifted = frac >> 20;
    let rem = frac & 0xF_FFFF;
    let round_up = u32::from(rem > 0x8_0000 || (rem == 0x8_0000 && (shifted & 1) != 0));
    let mut m3 = shifted + round_up;
    let mut e4 = exp4.cast_unsigned();
    if m3 == 8 {
        m3 = 0;
        e4 += 1;
    }
    if e4 > 15 || (e4 == 15 && m3 >= 7) {
        return sign | 0x7E;
    }
    #[expect(clippy::cast_possible_truncation, reason = "e4 <= 15, m3 <= 7")]
    let body = ((e4 << 3) | m3) as u8;
    sign | body
}

pub(crate) fn quantize_bf16_slices_to_mxfp8(
    stream: &Arc<CudaStream>,
    slices: &[(&[u8], usize)],
) -> Result<WeightMatrix> {
    let mut total_rows = 0usize;
    let mut k_dim = 0usize;
    for &(bytes, k) in slices {
        ensure!(k.is_multiple_of(32), "MXFP8 requires K={k} multiple of 32");
        if k_dim == 0 {
            k_dim = k;
        } else {
            ensure!(
                k_dim == k,
                "mismatched K={k} vs {k_dim} in concatenated matrix"
            );
        }
        total_rows += bytes.len() / (2 * k);
    }
    let blocks_per_row = k_dim / 32;
    let mut q_all = vec![0u8; total_rows * k_dim];
    let mut s_all = vec![0u8; total_rows * blocks_per_row];

    let mut row_jobs: Vec<(&[u8], usize)> = Vec::with_capacity(slices.len());
    let mut row_off = 0usize;
    for &(bytes, k) in slices {
        let rows = bytes.len() / (2 * k);
        row_jobs.push((bytes, row_off));
        row_off += rows;
    }

    let n_threads = std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .min(16);
    for (src_bytes, start_row) in row_jobs {
        let rows = src_bytes.len() / (2 * k_dim);
        let q_dst = &mut q_all[start_row * k_dim..(start_row + rows) * k_dim];
        let s_dst = &mut s_all[start_row * blocks_per_row..(start_row + rows) * blocks_per_row];
        let rows_per_chunk = rows.div_ceil(n_threads).max(1);

        std::thread::scope(|scope| {
            let mut q_chunks = q_dst.chunks_mut(rows_per_chunk * k_dim);
            let mut s_chunks = s_dst.chunks_mut(rows_per_chunk * blocks_per_row);
            let mut src_chunks = src_bytes.chunks(rows_per_chunk * k_dim * 2);
            while let (Some(qc), Some(sc), Some(sb)) =
                (q_chunks.next(), s_chunks.next(), src_chunks.next())
            {
                scope.spawn(move || {
                    for (blk_idx, (src_blk, q_blk)) in sb
                        .as_chunks::<64>()
                        .0
                        .iter()
                        .zip(qc.as_chunks_mut::<32>().0.iter_mut())
                        .enumerate()
                    {
                        let mut vals = [0.0f32; 32];
                        let mut amax = 0.0f32;
                        for (i, pair) in src_blk.as_chunks::<2>().0.iter().enumerate() {
                            let v = bf16::from_le_bytes(*pair).to_f32();
                            vals[i] = v;
                            amax = amax.max(v.abs());
                        }
                        if amax == 0.0 {
                            sc[blk_idx] = 0;
                            q_blk.fill(0);
                            continue;
                        }
                        let raw = (amax / 448.0f32).to_bits();
                        let exp = (raw >> 23) & 0xFF;
                        let mant = raw & 0x7F_FFFF;
                        let round_up = u32::from(mant != 0 && (exp != 0 || mant > 0x40_0000));
                        let e8m0 = (exp + round_up).clamp(1, 254);
                        sc[blk_idx] = u8::try_from(e8m0).unwrap_or(254);
                        let inv_scale = f32::from_bits((254 - e8m0) << 23);
                        for (dst_q, &v) in q_blk.iter_mut().zip(&vals) {
                            *dst_q = f32_to_fp8_e4m3fn(v * inv_scale);
                        }
                    }
                });
            }
        });
    }

    let q_dev = upload_bytes(stream, &q_all)?;
    let s_dev = upload_bytes(stream, &s_all)?;
    Ok(WeightMatrix::Mxfp8 { q: q_dev, s: s_dev })
}

fn int8_scale_canon(weight_canon: &str) -> String {
    if let Some(stem) = weight_canon.strip_suffix(".weight") {
        format!("{stem}.int8_scale")
    } else {
        format!("{weight_canon}.int8_scale")
    }
}

fn load_weight_matrix(
    stream: &Arc<CudaStream>,
    ckpt: &Checkpoint,
    by_canon: &HashMap<String, String>,
    canon: &str,
    precision: Mistral5DensePrecision,
) -> Result<WeightMatrix> {
    let entry = lookup_tensor(ckpt, by_canon, canon)?;
    if entry.dtype == Dtype::I8 {
        let s_canon = int8_scale_canon(canon);
        let s_entry = lookup_tensor(ckpt, by_canon, &s_canon)?;
        let s_vals = decode_vec_f32(ckpt, s_entry, &s_canon)?;
        let s_bytes: Vec<u8> = s_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        return Ok(WeightMatrix::Int8 {
            q: upload_bytes(stream, ckpt.bytes(entry))?,
            s: upload_bytes(stream, &s_bytes)?,
        });
    }
    match precision {
        Mistral5DensePrecision::Bf16 => Ok(WeightMatrix::Bf16(load_bf16_buf(
            stream, ckpt, by_canon, canon,
        )?)),
        Mistral5DensePrecision::Mxfp8 => {
            ensure!(
                entry.dtype == Dtype::BF16 && entry.shape.len() == 2,
                "expected 2D BF16 for `{canon}`, got {:?} {:?}",
                entry.dtype,
                entry.shape
            );
            quantize_bf16_slices_to_mxfp8(stream, &[(ckpt.bytes(entry), entry.shape[1])])
        }
        Mistral5DensePrecision::Int8 => {
            ensure!(
                entry.dtype == Dtype::BF16 && entry.shape.len() == 2,
                "expected 2D BF16 for `{canon}`, got {:?} {:?}",
                entry.dtype,
                entry.shape
            );
            let (q_bytes, s_vec) = quantize_bf16_slices_to_int8_host(
                &[(ckpt.bytes(entry), entry.shape[0])],
                entry.shape[1],
            );
            let s_bytes: Vec<u8> = s_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
            Ok(WeightMatrix::Int8 {
                q: upload_bytes(stream, &q_bytes)?,
                s: upload_bytes(stream, &s_bytes)?,
            })
        }
    }
}

fn load_concat_weight_matrix(
    stream: &Arc<CudaStream>,
    ckpt: &Checkpoint,
    by_canon: &HashMap<String, String>,
    canons: &[&str],
    precision: Mistral5DensePrecision,
) -> Result<WeightMatrix> {
    let first = lookup_tensor(ckpt, by_canon, canons[0])?;
    if first.dtype == Dtype::I8 {
        let mut q_all = Vec::new();
        let mut s_all = Vec::new();
        for &c in canons {
            let e = lookup_tensor(ckpt, by_canon, c)?;
            ensure!(
                e.dtype == Dtype::I8 && e.shape.len() == 2,
                "expected 2D I8 for `{c}`, got {:?} {:?}",
                e.dtype,
                e.shape
            );
            let s_canon = int8_scale_canon(c);
            let se = lookup_tensor(ckpt, by_canon, &s_canon)?;
            q_all.extend_from_slice(ckpt.bytes(e));
            s_all.extend(decode_vec_f32(ckpt, se, &s_canon)?);
        }
        let s_bytes: Vec<u8> = s_all.iter().flat_map(|v| v.to_le_bytes()).collect();
        return Ok(WeightMatrix::Int8 {
            q: upload_bytes(stream, &q_all)?,
            s: upload_bytes(stream, &s_bytes)?,
        });
    }
    match precision {
        Mistral5DensePrecision::Bf16 => Ok(WeightMatrix::Bf16(load_concat_bf16_buf(
            stream, ckpt, by_canon, canons,
        )?)),
        Mistral5DensePrecision::Mxfp8 => {
            let mut slices = Vec::with_capacity(canons.len());
            for &c in canons {
                let entry = lookup_tensor(ckpt, by_canon, c)?;
                ensure!(
                    entry.dtype == Dtype::BF16 && entry.shape.len() == 2,
                    "expected 2D BF16 for `{c}`, got {:?} {:?}",
                    entry.dtype,
                    entry.shape
                );
                slices.push((ckpt.bytes(entry), entry.shape[1]));
            }
            quantize_bf16_slices_to_mxfp8(stream, &slices)
        }
        Mistral5DensePrecision::Int8 => {
            let mut slices = Vec::with_capacity(canons.len());
            let mut cols = 0usize;
            for &c in canons {
                let entry = lookup_tensor(ckpt, by_canon, c)?;
                ensure!(
                    entry.dtype == Dtype::BF16 && entry.shape.len() == 2,
                    "expected 2D BF16 for `{c}`, got {:?} {:?}",
                    entry.dtype,
                    entry.shape
                );
                if cols == 0 {
                    cols = entry.shape[1];
                } else {
                    ensure!(
                        entry.shape[1] == cols,
                        "concat INT8 column mismatch for `{c}`: {} vs {cols}",
                        entry.shape[1]
                    );
                }
                slices.push((ckpt.bytes(entry), entry.shape[0]));
            }
            let (q_bytes, s_vec) = quantize_bf16_slices_to_int8_host(&slices, cols);
            let s_bytes: Vec<u8> = s_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
            Ok(WeightMatrix::Int8 {
                q: upload_bytes(stream, &q_bytes)?,
                s: upload_bytes(stream, &s_bytes)?,
            })
        }
    }
}

fn decode_vec_f32(ckpt: &Checkpoint, entry: &TensorEntry, name: &str) -> Result<Vec<f32>> {
    let bytes = ckpt.bytes(entry);
    match entry.dtype {
        Dtype::F32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        Dtype::BF16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect()),
        Dtype::F16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c).to_f32())
            .collect()),
        other => bail!("unsupported dtype {other:?} for f32 vector `{name}`"),
    }
}

fn load_f32_buf(
    stream: &Arc<CudaStream>,
    ckpt: &Checkpoint,
    by_canon: &HashMap<String, String>,
    canon: &str,
) -> Result<CudaSlice<u8>> {
    let entry = lookup_tensor(ckpt, by_canon, canon)?;
    let vals = decode_vec_f32(ckpt, entry, canon)?;
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    upload_bytes(stream, &bytes)
}

fn load_logit4(
    ckpt: &Checkpoint,
    by_canon: &HashMap<String, String>,
    canon: &str,
) -> Result<[f32; 4]> {
    let entry = lookup_tensor(ckpt, by_canon, canon)?;
    let vals = decode_vec_f32(ckpt, entry, canon)?;
    ensure!(
        vals.len() <= 4,
        "wide residual logit `{canon}` has {} > 4 streams",
        vals.len()
    );
    let mut out = [0.0f32; 4];
    out[..vals.len()].copy_from_slice(&vals);
    Ok(out)
}

struct LoadedExpertSlabs {
    w1_fmt: MoeMatrixFormat,
    w2_fmt: MoeMatrixFormat,
    group_shift: u32,
    w1_global_scale: f32,
    w2_global_scale: f32,
    w1_q: CudaSlice<u8>,
    w1_s: CudaSlice<u8>,
    w2_q: CudaSlice<u8>,
    w2_s: CudaSlice<u8>,
}

fn read_optional_f32_scalar(
    ckpt: &Checkpoint,
    by_canon: &HashMap<String, String>,
    canon: &str,
) -> Result<Option<f32>> {
    if !by_canon.contains_key(canon) {
        return Ok(None);
    }
    let e = lookup_tensor(ckpt, by_canon, canon)?;
    let v = decode_vec_f32(ckpt, e, canon)?;
    Ok(v.first().copied())
}

#[expect(
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "supports pre-packed contiguous slabs, standard per-expert NVFP4, and native MXFP4 with on-the-fly quantization"
)]
fn load_stacked_experts_prefixed(
    stream: &Arc<CudaStream>,
    ckpt: &Checkpoint,
    by_canon: &HashMap<String, String>,
    prefix: &str,
    mc: &Mistral5MoeConfig,
    block_idx: Option<usize>,
    moe_precision: Mistral5MoePrecision,
    manifest_spec: Option<&BlockMoeQuantSpec>,
    manifest_group_shift: Option<u32>,
) -> Result<LoadedExpertSlabs> {
    let (w1_fmt, w2_fmt, group_shift, mut w1_gs, mut w2_gs) = if let Some(spec) = manifest_spec {
        (
            spec.w1,
            spec.w2,
            spec.group_shift
                .or(manifest_group_shift)
                .unwrap_or_else(|| moe_precision.group_shift()),
            spec.w1_global_scale,
            spec.w2_global_scale,
        )
    } else {
        let (f1, f2, gs) = moe_precision.block_formats(block_idx);
        (f1, f2, gs, 1.0f32, 1.0f32)
    };

    // Fast Path A: pre-packed contiguous per-layer slabs (`{prefix}.w{1,2}.weight` + `.scale`|`.weight_scale`).
    let slab_w1_key = format!("{prefix}.w1.weight");
    if by_canon.contains_key(&slab_w1_key) {
        let e_w1q = lookup_tensor(ckpt, by_canon, &slab_w1_key)?;
        let e_w1s = if by_canon.contains_key(&format!("{prefix}.w1.scale")) {
            lookup_tensor(ckpt, by_canon, &format!("{prefix}.w1.scale"))?
        } else {
            lookup_tensor(ckpt, by_canon, &format!("{prefix}.w1.weight_scale"))?
        };
        let e_w2q = lookup_tensor(ckpt, by_canon, &format!("{prefix}.w2.weight"))?;
        let e_w2s = if by_canon.contains_key(&format!("{prefix}.w2.scale")) {
            lookup_tensor(ckpt, by_canon, &format!("{prefix}.w2.scale"))?
        } else {
            lookup_tensor(ckpt, by_canon, &format!("{prefix}.w2.weight_scale"))?
        };
        if let Some(s) =
            read_optional_f32_scalar(ckpt, by_canon, &format!("{prefix}.w1.weight_scale_2"))?
        {
            w1_gs = s;
        }
        if let Some(s) =
            read_optional_f32_scalar(ckpt, by_canon, &format!("{prefix}.w2.weight_scale_2"))?
        {
            w2_gs = s;
        }
        return Ok(LoadedExpertSlabs {
            w1_fmt,
            w2_fmt,
            group_shift,
            w1_global_scale: w1_gs,
            w2_global_scale: w2_gs,
            w1_q: upload_bytes(stream, ckpt.bytes(e_w1q))?,
            w1_s: upload_bytes(stream, ckpt.bytes(e_w1s))?,
            w2_q: upload_bytes(stream, ckpt.bytes(e_w2q))?,
            w2_s: upload_bytes(stream, ckpt.bytes(e_w2s))?,
        });
    }

    let n_exp = mc.num_experts;
    let w1_q_row = mc.expert_hidden_dim * (mc.expert_latent_dim / 2);
    let w2_q_row = mc.expert_latent_dim * (mc.expert_hidden_dim / 2);

    // Fast Path B: standard per-expert NVFP4 (`F8_E4M3` block-16 `weight_scale` + `F32` `weight_scale_2`).
    let e0_w1s = lookup_tensor(ckpt, by_canon, &format!("{prefix}.0.w1.weight_scale"))?;
    if e0_w1s.dtype == Dtype::F8_E4M3 {
        let w1_s_row = mc.expert_hidden_dim * (mc.expert_latent_dim / 16);
        let w2_s_row = mc.expert_latent_dim * (mc.expert_hidden_dim / 16);
        let mut d_w1_q = vec![0u8; n_exp * w1_q_row];
        let mut d_w1_s = vec![0u8; n_exp * w1_s_row];
        let mut d_w2_q = vec![0u8; n_exp * w2_q_row];
        let mut d_w2_s = vec![0u8; n_exp * w2_s_row];
        for e in 0..n_exp {
            let e_w1q = lookup_tensor(ckpt, by_canon, &format!("{prefix}.{e}.w1.weight"))?;
            let e_w1s = lookup_tensor(ckpt, by_canon, &format!("{prefix}.{e}.w1.weight_scale"))?;
            let e_w2q = lookup_tensor(ckpt, by_canon, &format!("{prefix}.{e}.w2.weight"))?;
            let e_w2s = lookup_tensor(ckpt, by_canon, &format!("{prefix}.{e}.w2.weight_scale"))?;
            d_w1_q[e * w1_q_row..(e + 1) * w1_q_row].copy_from_slice(ckpt.bytes(e_w1q));
            d_w1_s[e * w1_s_row..(e + 1) * w1_s_row].copy_from_slice(ckpt.bytes(e_w1s));
            d_w2_q[e * w2_q_row..(e + 1) * w2_q_row].copy_from_slice(ckpt.bytes(e_w2q));
            d_w2_s[e * w2_s_row..(e + 1) * w2_s_row].copy_from_slice(ckpt.bytes(e_w2s));
        }
        if let Some(s) =
            read_optional_f32_scalar(ckpt, by_canon, &format!("{prefix}.0.w1.weight_scale_2"))?.or(
                read_optional_f32_scalar(ckpt, by_canon, &format!("{prefix}.w1.weight_scale_2"))?,
            )
        {
            w1_gs = s;
        }
        if let Some(s) =
            read_optional_f32_scalar(ckpt, by_canon, &format!("{prefix}.0.w2.weight_scale_2"))?.or(
                read_optional_f32_scalar(ckpt, by_canon, &format!("{prefix}.w2.weight_scale_2"))?,
            )
        {
            w2_gs = s;
        }
        return Ok(LoadedExpertSlabs {
            w1_fmt: MoeMatrixFormat::Nvfp4,
            w2_fmt: MoeMatrixFormat::Nvfp4,
            group_shift: 4,
            w1_global_scale: w1_gs,
            w2_global_scale: w2_gs,
            w1_q: upload_bytes(stream, &d_w1_q)?,
            w1_s: upload_bytes(stream, &d_w1_s)?,
            w2_q: upload_bytes(stream, &d_w2_q)?,
            w2_s: upload_bytes(stream, &d_w2_s)?,
        });
    }

    // Path C: native per-expert OCP MXFP4 (`U8` block-32 scales).
    let w1_s_row = mc.expert_hidden_dim * (mc.expert_latent_dim / 32);
    let w2_s_row = mc.expert_latent_dim * (mc.expert_hidden_dim / 32);

    let mut d_w1_q = vec![0u8; n_exp * w1_q_row];
    let mut d_w1_s = vec![0u8; n_exp * w1_s_row];
    let mut d_w2_q = vec![0u8; n_exp * w2_q_row];
    let mut d_w2_s = vec![0u8; n_exp * w2_s_row];

    for e in 0..n_exp {
        let e_w1q = lookup_tensor(ckpt, by_canon, &format!("{prefix}.{e}.w1.weight"))?;
        let e_w1s = lookup_tensor(ckpt, by_canon, &format!("{prefix}.{e}.w1.weight_scale"))?;
        let e_w2q = lookup_tensor(ckpt, by_canon, &format!("{prefix}.{e}.w2.weight"))?;
        let e_w2s = lookup_tensor(ckpt, by_canon, &format!("{prefix}.{e}.w2.weight_scale"))?;
        ensure!(
            e_w1q.byte_len() == w1_q_row,
            "{prefix}.{e} w1.weight size mismatch"
        );
        ensure!(
            e_w1s.byte_len() == w1_s_row,
            "{prefix}.{e} w1.scale size mismatch"
        );
        ensure!(
            e_w2q.byte_len() == w2_q_row,
            "{prefix}.{e} w2.weight size mismatch"
        );
        ensure!(
            e_w2s.byte_len() == w2_s_row,
            "{prefix}.{e} w2.scale size mismatch"
        );

        d_w1_q[e * w1_q_row..(e + 1) * w1_q_row].copy_from_slice(ckpt.bytes(e_w1q));
        d_w1_s[e * w1_s_row..(e + 1) * w1_s_row].copy_from_slice(ckpt.bytes(e_w1s));
        d_w2_q[e * w2_q_row..(e + 1) * w2_q_row].copy_from_slice(ckpt.bytes(e_w2q));
        d_w2_s[e * w2_s_row..(e + 1) * w2_s_row].copy_from_slice(ckpt.bytes(e_w2s));
    }

    if w1_fmt == MoeMatrixFormat::Mxfp4 && w2_fmt == MoeMatrixFormat::Mxfp4 {
        return Ok(LoadedExpertSlabs {
            w1_fmt,
            w2_fmt,
            group_shift,
            w1_global_scale: 1.0,
            w2_global_scale: 1.0,
            w1_q: upload_bytes(stream, &d_w1_q)?,
            w1_s: upload_bytes(stream, &d_w1_s)?,
            w2_q: upload_bytes(stream, &d_w2_q)?,
            w2_s: upload_bytes(stream, &d_w2_s)?,
        });
    }

    let (q1, s1, gs1) = quantize_mxfp4_slab(
        &d_w1_q,
        &d_w1_s,
        n_exp * mc.expert_hidden_dim,
        mc.expert_latent_dim,
        w1_fmt,
        group_shift,
    );
    let (q2, s2, gs2) = quantize_mxfp4_slab(
        &d_w2_q,
        &d_w2_s,
        n_exp * mc.expert_latent_dim,
        mc.expert_hidden_dim,
        w2_fmt,
        group_shift,
    );
    Ok(LoadedExpertSlabs {
        w1_fmt,
        w2_fmt,
        group_shift,
        w1_global_scale: gs1,
        w2_global_scale: gs2,
        w1_q: upload_bytes(stream, &q1)?,
        w1_s: upload_bytes(stream, &s1)?,
        w2_q: upload_bytes(stream, &q2)?,
        w2_s: upload_bytes(stream, &s2)?,
    })
}
