//! Target and DFlash-2 weight structures and CUDA checkpoint loaders for Muse Glimmer 1.5.

use std::{path::Path, sync::Arc, time::Instant};

use anyhow::Result;
use cudarc::driver::{CudaSlice, CudaStream};
use siphon::{Checkpoint, MuseGlimmerConfig, MuseGlimmerDflashConfig};

use crate::nvfp4_host::{HostNvfp4Table, parse_bf16_bytes, parse_bf16_u16, parse_nvfp4_slices};

pub(super) struct Nvfp4Linear {
    pub(super) w_u8: CudaSlice<u8>,
    pub(super) sc_u8: CudaSlice<u8>,
    pub(super) gs2: f32,
    pub(super) out_dim: usize,
    pub(super) in_dim: usize,
}

impl Nvfp4Linear {
    pub(super) fn byte_len(&self) -> usize {
        self.w_u8.len() + self.sc_u8.len()
    }
}

pub(super) enum DflashLinear {
    Nvfp4(Nvfp4Linear),
    Bf16 {
        w: CudaSlice<u8>,
        out_dim: usize,
        in_dim: usize,
    },
}

impl DflashLinear {
    pub(super) fn byte_len(&self) -> usize {
        match self {
            Self::Nvfp4(l) => l.byte_len(),
            Self::Bf16 { w, .. } => w.len(),
        }
    }
}

pub(super) struct TargetLayerWeights {
    pub(super) input_norm: CudaSlice<u8>,
    pub(super) post_attn_norm: CudaSlice<u8>,
    pub(super) pre_ffn_norm: CudaSlice<u8>,
    pub(super) post_ffn_norm: CudaSlice<u8>,
    pub(super) q_proj: Nvfp4Linear,
    pub(super) k_proj: Nvfp4Linear,
    pub(super) v_proj: Nvfp4Linear,
    pub(super) gate_proj: Nvfp4Linear,
    pub(super) o_proj: Nvfp4Linear,
    pub(super) mlp_gate: Nvfp4Linear,
    pub(super) mlp_up: Nvfp4Linear,
    pub(super) mlp_down: Nvfp4Linear,
}

impl TargetLayerWeights {
    pub(super) fn byte_len(&self) -> usize {
        self.input_norm.len()
            + self.post_attn_norm.len()
            + self.pre_ffn_norm.len()
            + self.post_ffn_norm.len()
            + self.q_proj.byte_len()
            + self.k_proj.byte_len()
            + self.v_proj.byte_len()
            + self.gate_proj.byte_len()
            + self.o_proj.byte_len()
            + self.mlp_gate.byte_len()
            + self.mlp_up.byte_len()
            + self.mlp_down.byte_len()
    }
}

pub(super) struct TargetWeights {
    pub(super) embed_tokens: HostNvfp4Table,
    pub(super) layers: Vec<TargetLayerWeights>,
    pub(super) final_norm: CudaSlice<u8>,
    pub(super) lm_head: Nvfp4Linear,
    pub(super) total_bytes: usize,
}

impl TargetWeights {
    pub(super) fn load(
        stream: &Arc<CudaStream>,
        model_dir: &Path,
        cfg: &MuseGlimmerConfig,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let ckpt = Checkpoint::open(model_dir)?;
        let pfx = cfg.weight_prefix();
        let h = cfg.hidden_size;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;

        let embed_tokens =
            HostNvfp4Table::load(&ckpt, &format!("{pfx}embed_tokens"), cfg.vocab_size, h)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("{pfx}layers.{l}.");
            layers.push(TargetLayerWeights {
                input_norm: load_bf16(stream, &ckpt, &format!("{lp}input_layernorm.weight"), &[h])?,
                post_attn_norm: load_bf16(
                    stream,
                    &ckpt,
                    &format!("{lp}post_attention_layernorm.weight"),
                    &[h],
                )?,
                pre_ffn_norm: load_bf16(
                    stream,
                    &ckpt,
                    &format!("{lp}pre_feedforward_layernorm.weight"),
                    &[h],
                )?,
                post_ffn_norm: load_bf16(
                    stream,
                    &ckpt,
                    &format!("{lp}post_feedforward_layernorm.weight"),
                    &[h],
                )?,
                q_proj: load_nvfp4(stream, &ckpt, &format!("{lp}self_attn.q_proj"), q_w, h)?,
                k_proj: load_nvfp4(stream, &ckpt, &format!("{lp}self_attn.k_proj"), kv_w, h)?,
                v_proj: load_nvfp4(stream, &ckpt, &format!("{lp}self_attn.v_proj"), kv_w, h)?,
                gate_proj: load_nvfp4(stream, &ckpt, &format!("{lp}self_attn.gate_proj"), q_w, h)?,
                o_proj: load_nvfp4(stream, &ckpt, &format!("{lp}self_attn.o_proj"), h, q_w)?,
                mlp_gate: load_nvfp4(stream, &ckpt, &format!("{lp}mlp.gate_proj"), inter, h)?,
                mlp_up: load_nvfp4(stream, &ckpt, &format!("{lp}mlp.up_proj"), inter, h)?,
                mlp_down: load_nvfp4(stream, &ckpt, &format!("{lp}mlp.down_proj"), h, inter)?,
            });
        }
        let final_norm = load_bf16(stream, &ckpt, &format!("{pfx}norm.weight"), &[h])?;
        let lm_head = load_nvfp4(stream, &ckpt, "lm_head", cfg.vocab_size, h)?;
        stream.synchronize()?;

        let total_bytes = layers
            .iter()
            .map(TargetLayerWeights::byte_len)
            .sum::<usize>()
            + final_norm.len()
            + lm_head.byte_len();
        eprintln!(
            "[muse-glimmer-cuda] loaded {} layers ({:.2} GiB VRAM W4A16_NVFP4 text weights; {:.1} MiB host embed_tokens) in {:.2}s",
            cfg.num_hidden_layers,
            total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            embed_tokens.host_byte_len() as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );
        Ok(Self {
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            total_bytes,
        })
    }
}

pub(super) struct DflashConvWeights {
    pub(super) base_kernel: CudaSlice<u8>,
    pub(super) kernel_projection: CudaSlice<u8>,
    pub(super) proj_out_dim: usize,
}

pub(super) struct DflashLayerWeights {
    pub(super) input_norm: CudaSlice<u8>,
    pub(super) post_attn_norm: CudaSlice<u8>,
    pub(super) q_norm: CudaSlice<u8>,
    pub(super) k_norm: CudaSlice<u8>,
    pub(super) q_proj: DflashLinear,
    pub(super) k_proj: DflashLinear,
    pub(super) v_proj: DflashLinear,
    pub(super) o_proj: DflashLinear,
    pub(super) mlp_gate: DflashLinear,
    pub(super) mlp_up: DflashLinear,
    pub(super) mlp_down: DflashLinear,
    pub(super) attn_conv: DflashConvWeights,
    pub(super) mlp_conv: DflashConvWeights,
}

pub(super) struct Dflash2CudaState {
    pub(super) cfg: MuseGlimmerDflashConfig,
    pub(super) fc: DflashLinear,
    pub(super) hidden_norm: CudaSlice<u8>,
    pub(super) final_norm: CudaSlice<u8>,
    pub(super) layers: Vec<DflashLayerWeights>,
    pub(super) sel_hidden_proj: CudaSlice<u8>,
    /// Host-resident candidate selector predecessor codebook (`[vocab, 256]` BF16, `98.7 MiB` RAM, `0 B` VRAM).
    pub(super) sel_pred_cb: Vec<u16>,
    /// Host-resident candidate selector successor codebook (`[vocab, 256]` BF16, `98.7 MiB` RAM, `0 B` VRAM).
    pub(super) sel_succ_cb: Vec<u16>,
    pub(super) kv_k: Vec<CudaSlice<u8>>,
    pub(super) kv_v: Vec<CudaSlice<u8>>,
    pub(super) packed_taps: CudaSlice<u8>,
    pub(super) blk_h: CudaSlice<u8>,
    pub(super) blk_norm: CudaSlice<u8>,
    pub(super) blk_conv_delta: CudaSlice<u8>,
    pub(super) blk_conv_in: CudaSlice<u8>,
    pub(super) blk_conv_out: CudaSlice<u8>,
    pub(super) blk_q: CudaSlice<u8>,
    pub(super) blk_k: CudaSlice<u8>,
    pub(super) blk_v: CudaSlice<u8>,
    pub(super) blk_attn_out: CudaSlice<u8>,
    pub(super) blk_o_out: CudaSlice<u8>,
    pub(super) blk_gate: CudaSlice<u8>,
    pub(super) blk_up: CudaSlice<u8>,
    pub(super) blk_swiglu: CudaSlice<u8>,
    pub(super) blk_down: CudaSlice<u8>,
    pub(super) top_ids: CudaSlice<u32>,
    pub(super) top_vals: CudaSlice<f32>,
    pub(super) h_proj: CudaSlice<u8>,
    pub(super) ctx_len: usize,
    pub(super) total_bytes: usize,
}

impl Dflash2CudaState {
    pub(super) fn kv_vram_bytes(&self) -> usize {
        self.kv_k.iter().map(CudaSlice::len).sum::<usize>()
            + self.kv_v.iter().map(CudaSlice::len).sum::<usize>()
    }

    pub(super) fn scratch_vram_bytes(&self) -> usize {
        self.packed_taps.len()
            + self.blk_h.len()
            + self.blk_norm.len()
            + self.blk_conv_delta.len()
            + self.blk_conv_in.len()
            + self.blk_conv_out.len()
            + self.blk_q.len()
            + self.blk_k.len()
            + self.blk_v.len()
            + self.blk_attn_out.len()
            + self.blk_o_out.len()
            + self.blk_gate.len()
            + self.blk_up.len()
            + self.blk_swiglu.len()
            + self.blk_down.len()
            + self.top_ids.len() * 4
            + self.top_vals.len() * 4
            + self.h_proj.len()
    }

    #[expect(
        clippy::too_many_lines,
        reason = "loads all DFlash-2 weights and allocates block + SWA ring GPU buffers"
    )]
    pub(super) fn load(
        stream: &Arc<CudaStream>,
        dir: &Path,
        target_cfg: &MuseGlimmerConfig,
        max_chunk: usize,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let cfg = MuseGlimmerDflashConfig::load(dir, target_cfg)?;
        let ckpt = Checkpoint::open(dir)?;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let num_groups = h / cfg.conv_group_size;
        let conv_coeffs = 2 * cfg.conv_kernel_size * num_groups;

        let fc = load_dflash_linear(stream, &ckpt, "fc", h, 5 * h, cfg.is_nvfp4)?;
        let hidden_norm = load_bf16(stream, &ckpt, "hidden_norm.weight", &[h])?;
        let final_norm = load_bf16(stream, &ckpt, "norm.weight", &[h])?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut w_bytes = fc.byte_len() + hidden_norm.len() + final_norm.len();
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("layers.{l}.");
            let load_conv = |name: &str| -> Result<DflashConvWeights> {
                Ok(DflashConvWeights {
                    base_kernel: load_bf16(
                        stream,
                        &ckpt,
                        &format!("{lp}{name}.base_kernel"),
                        &[2, cfg.conv_kernel_size, h],
                    )?,
                    kernel_projection: load_bf16(
                        stream,
                        &ckpt,
                        &format!("{lp}{name}.kernel_projection.weight"),
                        &[conv_coeffs, h],
                    )?,
                    proj_out_dim: conv_coeffs,
                })
            };
            let layer = DflashLayerWeights {
                input_norm: load_bf16(stream, &ckpt, &format!("{lp}input_layernorm.weight"), &[h])?,
                post_attn_norm: load_bf16(
                    stream,
                    &ckpt,
                    &format!("{lp}post_attention_layernorm.weight"),
                    &[h],
                )?,
                q_norm: load_bf16(
                    stream,
                    &ckpt,
                    &format!("{lp}self_attn.q_norm.weight"),
                    &[cfg.head_dim],
                )?,
                k_norm: load_bf16(
                    stream,
                    &ckpt,
                    &format!("{lp}self_attn.k_norm.weight"),
                    &[cfg.head_dim],
                )?,
                q_proj: load_dflash_linear(
                    stream,
                    &ckpt,
                    &format!("{lp}self_attn.q_proj"),
                    q_w,
                    h,
                    cfg.is_nvfp4,
                )?,
                k_proj: load_dflash_linear(
                    stream,
                    &ckpt,
                    &format!("{lp}self_attn.k_proj"),
                    kv_w,
                    h,
                    cfg.is_nvfp4,
                )?,
                v_proj: load_dflash_linear(
                    stream,
                    &ckpt,
                    &format!("{lp}self_attn.v_proj"),
                    kv_w,
                    h,
                    cfg.is_nvfp4,
                )?,
                o_proj: load_dflash_linear(
                    stream,
                    &ckpt,
                    &format!("{lp}self_attn.o_proj"),
                    h,
                    q_w,
                    cfg.is_nvfp4,
                )?,
                mlp_gate: load_dflash_linear(
                    stream,
                    &ckpt,
                    &format!("{lp}mlp.gate_proj"),
                    inter,
                    h,
                    cfg.is_nvfp4,
                )?,
                mlp_up: load_dflash_linear(
                    stream,
                    &ckpt,
                    &format!("{lp}mlp.up_proj"),
                    inter,
                    h,
                    cfg.is_nvfp4,
                )?,
                mlp_down: load_dflash_linear(
                    stream,
                    &ckpt,
                    &format!("{lp}mlp.down_proj"),
                    h,
                    inter,
                    cfg.is_nvfp4,
                )?,
                attn_conv: load_conv("attention_conv")?,
                mlp_conv: load_conv("mlp_conv")?,
            };
            w_bytes += layer.input_norm.len()
                + layer.post_attn_norm.len()
                + layer.q_norm.len()
                + layer.k_norm.len()
                + layer.q_proj.byte_len()
                + layer.k_proj.byte_len()
                + layer.v_proj.byte_len()
                + layer.o_proj.byte_len()
                + layer.mlp_gate.byte_len()
                + layer.mlp_up.byte_len()
                + layer.mlp_down.byte_len()
                + layer.attn_conv.base_kernel.len()
                + layer.attn_conv.kernel_projection.len()
                + layer.mlp_conv.base_kernel.len()
                + layer.mlp_conv.kernel_projection.len();
            layers.push(layer);
        }

        let sel_hidden_proj = load_bf16(
            stream,
            &ckpt,
            "candidate_selector.hidden_projection.weight",
            &[cfg.selector_rank, h],
        )?;
        let sel_pred_cb = parse_bf16_u16(
            &ckpt,
            "candidate_selector.predecessor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;
        let sel_succ_cb = parse_bf16_u16(
            &ckpt,
            "candidate_selector.successor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;
        w_bytes += sel_hidden_proj.len();
        let host_cb_bytes = (sel_pred_cb.len() + sel_succ_cb.len()) * 2;

        let ring_bytes = cfg.sliding_window * kv_w * 2;
        let mut kv_k = Vec::with_capacity(cfg.num_hidden_layers);
        let mut kv_v = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            kv_k.push(stream.alloc_zeros::<u8>(ring_bytes)?);
            kv_v.push(stream.alloc_zeros::<u8>(ring_bytes)?);
        }
        let b = cfg.block_size;
        let n_slots = cfg.num_draft_tokens();
        let mlp_gate_up_len = if cfg.is_nvfp4 { 1 } else { b * inter * 2 };
        stream.synchronize()?;

        eprintln!(
            "[muse-glimmer-cuda] loaded DFlash-2 drafter ({} layers, {}, block={}, {:.2} GiB VRAM; {:.1} MiB host selector codebooks) in {:.2}s",
            cfg.num_hidden_layers,
            if cfg.is_nvfp4 { "W4A16_NVFP4" } else { "BF16" },
            cfg.block_size,
            w_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            host_cb_bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );

        Ok(Self {
            cfg,
            fc,
            hidden_norm,
            final_norm,
            layers,
            sel_hidden_proj,
            sel_pred_cb,
            sel_succ_cb,
            kv_k,
            kv_v,
            packed_taps: stream.alloc_zeros::<u8>(max_chunk * 5 * h * 2)?,
            blk_h: stream.alloc_zeros::<u8>(b * h * 2)?,
            blk_norm: stream.alloc_zeros::<u8>(b * h * 2)?,
            blk_conv_delta: stream.alloc_zeros::<u8>(b * conv_coeffs * 2)?,
            blk_conv_in: stream.alloc_zeros::<u8>(b * h * 2)?,
            blk_conv_out: stream.alloc_zeros::<u8>(b * h * 2)?,
            blk_q: stream.alloc_zeros::<u8>(b * q_w * 2)?,
            blk_k: stream.alloc_zeros::<u8>(b * kv_w * 2)?,
            blk_v: stream.alloc_zeros::<u8>(b * kv_w * 2)?,
            blk_attn_out: stream.alloc_zeros::<u8>(b * q_w * 2)?,
            blk_o_out: stream.alloc_zeros::<u8>(b * h * 2)?,
            blk_gate: stream.alloc_zeros::<u8>(mlp_gate_up_len)?,
            blk_up: stream.alloc_zeros::<u8>(mlp_gate_up_len)?,
            blk_swiglu: stream.alloc_zeros::<u8>(b * inter * 2)?,
            blk_down: stream.alloc_zeros::<u8>(b * h * 2)?,
            top_ids: stream.alloc_zeros::<u32>(n_slots * 16)?,
            top_vals: stream.alloc_zeros::<f32>(n_slots * 16)?,
            h_proj: stream.alloc_zeros::<u8>(n_slots * 256 * 2)?,
            ctx_len: 0,
            total_bytes: w_bytes,
        })
    }
}

pub(super) fn load_bf16(
    stream: &Arc<CudaStream>,
    ckpt: &Checkpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<CudaSlice<u8>> {
    let bytes = parse_bf16_bytes(ckpt, name, expected_shape)?;
    Ok(stream.clone_htod(bytes)?)
}

pub(super) fn load_nvfp4(
    stream: &Arc<CudaStream>,
    ckpt: &Checkpoint,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<Nvfp4Linear> {
    let raw = parse_nvfp4_slices(ckpt, prefix, out_dim, in_dim)?;
    Ok(Nvfp4Linear {
        w_u8: stream.clone_htod(raw.weight)?,
        sc_u8: stream.clone_htod(raw.scale)?,
        gs2: raw.gs2,
        out_dim,
        in_dim,
    })
}

pub(super) fn load_dflash_linear(
    stream: &Arc<CudaStream>,
    ckpt: &Checkpoint,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    is_nvfp4: bool,
) -> Result<DflashLinear> {
    if is_nvfp4 {
        Ok(DflashLinear::Nvfp4(load_nvfp4(
            stream, ckpt, prefix, out_dim, in_dim,
        )?))
    } else {
        let w = load_bf16(
            stream,
            ckpt,
            &format!("{prefix}.weight"),
            &[out_dim, in_dim],
        )?;
        Ok(DflashLinear::Bf16 { w, out_dim, in_dim })
    }
}
